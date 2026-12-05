/*
 * orchestrator.c — 상태 머신 + 터미널 입력
 *
 * 규칙: 상태(state)를 읽고 바꾸는 것은 orchestrator 스레드(orch_run 을 부른 스레드) 하나뿐
 *   [UDP 수신 스레드] ── EV_DANGER ──────────────────┐
 *   [키보드 스레드]   ── EV_DANGER / EV_RELEASE ─────┼──▶ [이벤트 큐] ──▶ [orchestrator] ── fsm_set() ──▶ state
 *                     ── EV_ESP_CMD / EV_QUIT ───────┘                       └─▶ ESP32(w/e), LCD, 스피커
 *   - 다른 스레드는 상태 · ESP32 · LCD 를 직접 건드리지 않고 이벤트만 넣음
 *   - "상태 바꾸기 + 그 상태에 맞는 명령 전송"이 한 스레드 안에서 차례로 일어나므로
 *     비상 처리('w' 재전송) 도중에 다른 스레드의 'e' 가 끼어들 수 없음
 *
 * ESP32 명령 (serial_bridge 의 명령 큐 + 쓰기 스레드):
 *   - esp_send() 는 큐에 넣고 바로 돌아옴. w / e 의 전송 · 응답 확인 · 재전송은 쓰기 스레드가 처리
 *   - 결과(응답 확인 / 실패 / 재연결)는 EV_ESP_OK · EV_ESP_FAIL · EV_ESP_RECONNECT 이벤트로 돌아옴
 *   - 비상 해제는 ESP32가 해제를 확인한 뒤에만 IDLE 로 (전송 실패 시 piB만 평상시가 되는 일 방지)
 *   - 비상 명령은 ESP32가 확인할 때까지 계속 다시 요청
 *
 * 이벤트 기반 대기 (epoll):
 *   - orchestrator 는 epoll 하나로 [이벤트 큐의 eventfd] + [안내 음성 프로세스의 pidfd] 를 함께 기다림
 *   - 센서도 이벤트로: 마이크 스레드 → EV_LOUD (큰 소리 0.2초 연속), 진동 스레드 → EV_KNOCK (노크 인정)
 *   - 시간으로 하는 일(남은 시간 표시, 확인 시간 끝, 비상 LCD 1초 재출력)은 timerfd 를 "다음 마감 시각"(절대 시각)에 맞춰 둠
 *   - Ctrl+C 도 시그널 핸들러가 eventfd 를 깨워 바로 반응
 *   → 할 일이 없으면 잠들어 있고, 일이 생기는 순간 깨어남 (예전: 0.05초 / 0.2초마다 깨어나 확인)
 */
#include "common.h"
#include "config.h"
#include "orchestrator.h"
#include "audio.h"
#include "knock.h"
#include "receiver.h"
#include "reporter.h"
#include "serial_bridge.h"
#include "voice.h"

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#include <sys/epoll.h>
#include <sys/timerfd.h>

static const char *STATE_NAME[] = {"IDLE", "ALERT", "EMERGENCY"};
enum { CONF_NONE, CONF_VOICE, CONF_KNOCK };

/* 다른 스레드가 큐에 넣는 이벤트 종류 */
enum {
    EV_DANGER,      /* 위험 의심 (piA '1', 키보드 t) */
    EV_RELEASE,     /* 비상 해제 요청 (키보드 e) */
    EV_FORCE_RELEASE, /* ESP32 확인 없이 강제 해제 (키보드 E) — ESP32가 없거나 응답 문장이 다를 때의 비상 수단 */
    EV_ESP_CMD,     /* ESP32로 보낼 수동 명령 (키보드 1~5/u/d/s/r/l/f/c ...) — arg 에 명령 */
    EV_ESP_OK,      /* ESP32가 w / e 처리를 응답함 — arg 에 명령 (serial_bridge 쓰기 스레드가 넣음) */
    EV_ESP_FAIL,    /* w / e 재전송까지 했지만 응답 없음 — arg 에 명령 */
    EV_ESP_RECONNECT, /* ESP32 USB 재연결 (ESP32가 재부팅돼 비상 상태를 잊었을 수 있음) */
    EV_KNOCK,       /* 노크 인정 — arg 에 최근 노크 수 (진동 스레드가 넣음, 확인 단계에서만) */
    EV_LOUD,        /* 큰 소리가 LOUD_HOLD 이상 이어짐 — arg 에 "dB,기준" (마이크 스레드가 넣음, 확인 단계에서만) */
    EV_QUIT,        /* 종료 (키보드 q) */
};

/* epoll 로 기다리는 대상 */
enum { SRC_QUEUE = 1, SRC_VOICE = 2, SRC_TIMER = 4 };

/* 허용되는 상태 전이 (상태도의 화살표와 같음). 이 표에 없는 전이는 fsm_set() 이 거부 */
static const int FSM_ALLOWED[3][3] = {
    /*  다음 →          IDLE  ALERT  EMERGENCY */
    /* IDLE      */    {0,    1,     0},
    /* ALERT     */    {1,    0,     1},
    /* EMERGENCY */    {1,    0,     0},
};

static struct {
    Args a;
    Lcd lcd;
    Esp esp;
    Mic mic;
    Knock *knock;
    double mic_db_voice;
    EvQueue events;             /* 다른 스레드 → orchestrator */
    pthread_t owner;            /* 상태를 바꿀 수 있는 유일한 스레드 */
    int state;                  /* owner 스레드만 읽고 씀 → atomic 불필요 */
    int running;                /* owner 스레드만 읽고 씀 */
    double emerg_t0;            /* 비상 표시 시작 시각 (층 조회 15초 제한용) */
    double next_redraw;         /* 비상 중 다음 LCD 다시 그리기 시각 */
    int w_acked;                /* 이번 비상에서 ESP32가 w 를 확인했는지 */
    int w_inflight;             /* w 요청을 보내고 결과(OK/FAIL)를 기다리는 중 — 중복 요청 방지 */
    int release_pending;        /* e 를 보내고 ESP32 확인을 기다리는 중 (아직 EMERGENCY) */
    int epfd;                   /* epoll — 이벤트 큐(eventfd) + 안내 음성 종료(pidfd) + 마감 시각(timerfd) */
    int tfd;                    /* timerfd (CLOCK_MONOTONIC, 절대 시각으로 설정) */
} A;

/* ---------------- 상태 변경 (유일한 창구) ---------------- */
static int fsm_set(int to, const char *why)
{
    if (!pthread_equal(pthread_self(), A.owner)) {
        log_msg("[상태][버그] orchestrator 스레드가 아닌 곳에서 %s 로 바꾸려 함 — 무시", STATE_NAME[to]);
        return 0;
    }
    int from = A.state;
    if (!FSM_ALLOWED[from][to]) {
        log_msg("[상태][버그] %s → %s 는 허용되지 않는 전이 — 무시 (%s)", STATE_NAME[from], STATE_NAME[to], why);
        return 0;
    }
    A.state = to;
    log_msg("[상태] %s → %s (%s)", STATE_NAME[from], STATE_NAME[to], why);
    return 1;
}

/* ---------------- 다른 스레드: 이벤트만 넣음 ---------------- */
/* receiver 가 0→1 을 보면 불러 주는 콜백 (UDP 수신 스레드에서 실행됨) */
static void on_danger_signal(void) { evq_push(&A.events, EV_DANGER, "piA", NULL); }

/* 진동 스레드: 노크를 인정할 때마다 (확인 단계에서만 등록) */
static void on_knock(int count)
{
    char a[EV_ARG_LEN];
    snprintf(a, sizeof a, "%d", count);
    evq_push(&A.events, EV_KNOCK, "진동센서", a);
}

/* 마이크 스레드: 큰 소리가 LOUD_HOLD 이상 이어졌을 때 한 번 (확인 단계에서만 등록) */
static void on_mic_loud(double db, double thr)
{
    char a[EV_ARG_LEN];
    snprintf(a, sizeof a, "%.1f,%.1f", db, thr);
    evq_push(&A.events, EV_LOUD, "마이크", a);
}

/* serial_bridge 가 w / e 결과, 재연결을 알려 주는 콜백 (ESP32 쓰기 · 읽기 스레드에서 실행됨) */
static void on_esp_note(EspNote what, const char *cmd)
{
    int type = what == ESP_NOTE_ACK_OK ? EV_ESP_OK : what == ESP_NOTE_ACK_FAIL ? EV_ESP_FAIL : EV_ESP_RECONNECT;
    evq_push(&A.events, type, "ESP32", cmd);
}

/* piB 터미널 입력 (키보드 스레드) — 상태 · ESP32 · LCD 를 직접 건드리지 않음 */
static void *keyboard_loop(void *arg)
{
    (void)arg;
    log_raw("명령: 1~5/u/d/s/r/l/f/c → ESP32 전달 | e: 비상 해제 | E: 강제 해제(ESP32 확인 없이) | "
            "t: 위험 감지 수동 발생 | q: 종료\n");
    char buf[256];
    while (fgets(buf, sizeof buf, stdin)) {
        char *cmd = strip(buf);
        if (!*cmd) continue;
        if (strcmp(cmd, "q") == 0) {
            evq_push(&A.events, EV_QUIT, "키보드", NULL);
            return NULL;
        }
        if (strcmp(cmd, "t") == 0)
            evq_push(&A.events, EV_DANGER, "키보드 t", NULL);
        else if (strcmp(cmd, "e") == 0)
            evq_push(&A.events, EV_RELEASE, "키보드", NULL);
        else if (strcmp(cmd, "E") == 0)
            evq_push(&A.events, EV_FORCE_RELEASE, "키보드", NULL);
        else if (strlen(cmd) >= EV_ARG_LEN)
            log_msg("[입력] 명령이 너무 김 (최대 %d글자): %s", EV_ARG_LEN - 1, cmd);
        else
            evq_push(&A.events, EV_ESP_CMD, "키보드", cmd);
    }
    return NULL;
}

/* ---------------- orchestrator 스레드: 이벤트 처리 ---------------- */
static void handle_danger(const char *src);

/* 비상 명령 요청 — 결과가 오기 전엔 다시 넣지 않음 (재전송은 serial_bridge 가 함) */
static void request_emergency(const char *why)
{
    if (A.w_inflight) return;
    A.w_inflight = 1;
    esp_send(&A.esp, "w");
    if (why) log_msg("%s", why);
}

/* "현재 상태 + 들어온 이벤트" → 할 일. 모든 이벤트는 여기 한 곳에서 결정 */
static void handle_event(const EvMsg *ev)
{
    switch (ev->type) {
    case EV_DANGER:
        if (A.state != IDLE)
            log_msg("이미 %s 상태 — 새 감지 무시 (%s)", STATE_NAME[A.state], ev->src);
        else
            handle_danger(ev->src);
        break;

    case EV_RELEASE:
        if (A.state == EMERGENCY) {
            if (A.release_pending) {
                log_msg("이미 비상 해제 요청 중 — ESP32 확인 대기");
                break;
            }
            /* 바로 IDLE 로 가지 않음: ESP32가 해제를 확인(EV_ESP_OK "e")하면 그때 IDLE
             * (ESP32는 비상 층 도착 · 문 열림 뒤에만 해제하므로, 그 전엔 e 를 무시할 수 있음) */
            A.release_pending = 1;
            esp_send(&A.esp, "e");
            log_msg("비상 해제 요청 → ESP32 확인 후 평상시로 복귀");
        } else if (A.state == IDLE) {
            /* piB는 평상시라도 ESP32만 비상으로 남아 있을 수 있음 (piB 재시작 등) → 해제 명령은 한 번 전달 */
            esp_send_noack(&A.esp, "e");
            log_msg("평상시 상태 — ESP32에 해제 명령(e)만 전달");
        } else {
            log_msg("확인 중(ALERT)이라 해제할 비상이 없음 — 무시");
        }
        break;

    case EV_ESP_CMD:
        if (strcmp(ev->arg, "w") == 0) {     /* 키보드 'w'는 ESP32만 비상이 되고 piB 상태와 어긋남 */
            log_msg("[입력] 'w'는 직접 보낼 수 없음 (piB 상태와 어긋남) — 시험은 t 를 사용");
            break;
        }
        esp_send(&A.esp, ev->arg);           /* 비상 중 이동 명령은 ESP32가 스스로 거부함 */
        break;

    case EV_FORCE_RELEASE:                   /* 운영자 판단으로 piB만이라도 평상시로 (ESP32 확인 생략) */
        if (A.state != EMERGENCY) {
            log_msg("%s 상태 — 강제 해제할 비상이 없음", STATE_NAME[A.state]);
            break;
        }
        esp_send_noack(&A.esp, "e");         /* 결과와 관계없이 해제 명령은 한 번 더 보냄 */
        A.release_pending = 0;
        fsm_set(IDLE, "E 입력 — 강제 해제 (ESP32 확인 없음)");
        log_msg("[주의] ESP32 확인 없이 평상시로 전환 — 엘리베이터 상태(LED · 문)를 직접 확인하세요");
        report_ready(&A.lcd);
        break;

    case EV_ESP_OK:
        if (strcmp(ev->arg, "w") == 0) {
            A.w_inflight = 0;
            if (A.state == EMERGENCY) {
                A.w_acked = 1;
                log_msg("ESP32 비상 동작 확인");
            }
        } else if (strcmp(ev->arg, "e") == 0) {
            if (A.state == EMERGENCY && A.release_pending) {
                A.release_pending = 0;
                fsm_set(IDLE, "ESP32 해제 확인");
                report_ready(&A.lcd);
            } else {
                log_msg("ESP32 해제 응답 확인");
            }
        }
        break;

    case EV_ESP_FAIL:
        if (strcmp(ev->arg, "w") == 0) A.w_inflight = 0;
        if (A.state != EMERGENCY) {
            log_msg("ESP32 '%s' 응답 없음 (현재 %s — 상태 유지)", ev->arg, STATE_NAME[A.state]);
            break;
        }
        if (strcmp(ev->arg, "e") == 0 && A.release_pending) {
            A.release_pending = 0;           /* piB는 비상 유지 → 두 장치 상태가 어긋나지 않음 */
            log_msg("[주의] ESP32가 해제를 확인하지 않음 — piB는 비상 유지. "
                    "엘리베이터가 비상 층에 도착해 문이 열린 뒤 다시 e (확인 없이 해제: E)");
        }
        if (!A.w_acked && !A.release_pending)     /* 비상은 ESP32가 확인할 때까지 계속 다시 요청 */
            request_emergency("[주의] ESP32 비상 응답 없음 — 'w' 다시 요청 (응답이 올 때까지 반복)");
        break;

    case EV_ESP_RECONNECT:
        if (A.state == EMERGENCY) {          /* 재부팅된 ESP32는 비상 상태를 잊음 → 다시 알려 줌 */
            A.w_acked = 0;
            if (!A.release_pending)
                request_emergency(A.w_inflight ? NULL : "ESP32 재연결 — 비상 상태라 'w' 다시 전송");
        }
        break;

    case EV_KNOCK:                           /* 확인 단계가 끝난 뒤 늦게 도착한 센서 이벤트 — 무시 */
    case EV_LOUD:
        break;

    case EV_QUIT:
        A.running = 0;
        break;
    }
}

/* ---------------- epoll 대기 + timerfd ---------------- */
/* timerfd 를 절대 시각 when(mono 초)에 울리도록 설정. when < 0 이면 해제
 *   - 절대 시각(TFD_TIMER_ABSTIME): "지금부터 몇 ms" 로 바꾸는 과정이 없어 계산 · 반올림 오차가 쌓이지 않음
 *   - ns 단위 (epoll_wait 타임아웃은 ms 단위) */
static void timer_at(double when)
{
    struct itimerspec its;
    memset(&its, 0, sizeof its);            /* 0 = 해제 */
    if (when >= 0) {
        long long ns = (long long)ceil(when * 1e9);   /* 올림 → 마감 시각보다 일찍 울리지 않음 */
        if (ns <= 0) ns = 1;                /* 0 은 "해제"라서 최소 1ns */
        its.it_value.tv_sec = (time_t)(ns / 1000000000LL);
        its.it_value.tv_nsec = (long)(ns % 1000000000LL);
    }
    timerfd_settime(A.tfd, TFD_TIMER_ABSTIME, &its, NULL);
}

/* 이벤트 큐 · 안내 음성 종료 · 마감 시각(deadline, 절대 시각, < 0 이면 없음) 중 하나가 생길 때까지 잠듦
 * 돌려주는 값: 깨운 원인 (SRC_* 비트 합, 0 = 시그널) */
static int wait_until(double deadline)
{
    int ms = -1;
    if (A.tfd >= 0) {
        timer_at(deadline);                 /* 시간은 timerfd 가 알려 줌 → epoll 은 무한 대기 */
    } else if (deadline >= 0) {             /* timerfd 를 못 만든 경우에만 epoll 타임아웃(ms)으로 대체 */
        double t = deadline - mono();
        ms = t <= 0 ? 0 : (int)ceil(t * 1000);
    }
    struct epoll_event evs[4];
    int n = epoll_wait(A.epfd, evs, 4, ms);  /* Ctrl+C 면 EINTR 또는 eventfd 로 바로 깨어남 */
    int got = 0;
    for (int i = 0; i < n; i++) got |= (int)evs[i].data.u32;
    if (got & SRC_QUEUE) evq_clear_fd(&A.events);   /* 알림을 지운 "다음에" 큐를 비움 → 놓치는 이벤트 없음 */
    if (got & SRC_TIMER) {
        uint64_t expired;
        if (read(A.tfd, &expired, sizeof expired) < 0) {}
    }
    return got;
}

static int epoll_add(int fd, uint32_t src)
{
    struct epoll_event ev = {.events = EPOLLIN, .data.u32 = src};
    return epoll_ctl(A.epfd, EPOLL_CTL_ADD, fd, &ev);
}

/* 안내 음성이 나오는 동안 + 끝난 뒤 CONFIRM_WINDOW 초 동안 큰 소리 / 노크 2번을 기다림.
 * - 음성 재생 중: 스피커 소리를 비명으로 착각하지 않도록 높은 기준(mic_db_voice) 사용
 * - 음성 종료 후: 평상시 기준(mic_db) 사용
 * - 확인 중에 들어온 이벤트도 그때그때 처리 (쌓아 두면 나중에 엉뚱한 상태에서 실행됨)
 * - 확인되는 즉시 음성을 끊고 CONF_VOICE / CONF_KNOCK 반환, 시간이 다 되면 CONF_NONE */
static int confirm(Proc *proc)
{
    double base;
    if (!mic_baseline(&A.mic, &base)) base = -60;
    double thr = A.a.has_mic_db ? A.a.mic_db : fmax(-35.0, base + 20);
    double thr_voice = fmax(thr, A.mic_db_voice);
    log_msg("확인 시작 — 소리 기준: 음성 중 %.1f / 음성 후 %.1f dBFS (평소 %.1f), 노크 %d번, 음성 후 %.0f초 대기",
            thr_voice, thr, base, KNOCKS_NEEDED, CONFIRM_WINDOW);
    if (base > thr - 5)
        log_msg("[주의] 평소 소음(%.1f)이 기준(%.1f)에 가까움 — 소음만으로 인정될 수 있음", base, thr);
    if (!mic_ok(&A.mic))
        log_msg("[마이크] 동작하지 않음 — 진동센서로만 확인");
    knock_reset(A.knock);
    knock_set_verbose(A.knock, 1);

    /* 센서 감시 등록 — 조건이 되면 센서 스레드가 이벤트(EV_LOUD / EV_KNOCK)를 넣어 줌 */
    int hold = (int)ceil(LOUD_HOLD / MIC_BLOCK_SEC - 1e-9);         /* 0.2초 = 50ms 블록 4개 */
    mic_watch_loud(&A.mic, thr_voice, hold, on_mic_loud);           /* 음성 재생 중엔 높은 기준 */
    knock_set_listener(A.knock, on_knock);

    /* 안내 음성 종료도 이벤트로: 프로세스가 끝나면 pidfd 가 읽을 수 있는 상태가 됨 */
    int pfd = -1;
    if (proc_running(proc)) {
        pfd = pidfd_of(proc->pid);
        if (pfd >= 0 && epoll_add(pfd, SRC_VOICE) < 0) { close(pfd); pfd = -1; }
        if (pfd < 0) log_msg("[알림] pidfd 를 쓸 수 없음 — 안내 음성 종료를 50ms마다 확인");
    }

    int result = CONF_NONE, tail_done = 0;
    double voice_end = -1;
    char last_l2[32] = "";
    while (A.running && !g_sigint) {
        double now = mono();
        /* 1) 안내 음성 종료 */
        if (voice_end < 0 && !proc_running(proc)) {
            voice_end = now;
            log_msg("안내 음성 종료 → %.0f초 더 대기", CONFIRM_WINDOW);
            if (pfd >= 0) { epoll_ctl(A.epfd, EPOLL_CTL_DEL, pfd, NULL); close(pfd); pfd = -1; }
        }
        /* 2) 음성 직후 잔향 구간(VOICE_TAIL)이 지나면 평상시 기준으로 */
        if (voice_end >= 0 && !tail_done && now - voice_end >= VOICE_TAIL) {
            mic_set_loud_threshold(&A.mic, thr);
            tail_done = 1;
        }
        /* 3) 남은 시간 표시 · 확인 시간 끝 · 다음 마감 시각 계산 */
        char l2[32];
        double deadline = -1;                                       /* -1 = 시간으로 할 일 없음 */
        if (voice_end >= 0) {
            double left = CONFIRM_WINDOW - (now - voice_end);
            if (left <= 0) break;
            int shown = (int)ceil(left);
            snprintf(l2, sizeof l2, "Shout/Knock2 %2ds", shown);
            deadline = voice_end + CONFIRM_WINDOW - (shown - 1);    /* 표시 숫자가 바뀌는 시각 (마지막 = 확인 끝) */
            if (!tail_done) deadline = fmin(deadline, voice_end + VOICE_TAIL);
        } else {
            snprintf(l2, sizeof l2, "Shout/Knock x2");
            if (pfd < 0) deadline = now + 0.05;                      /* pidfd 가 없을 때만 50ms 확인 */
        }
        if (strcmp(l2, last_l2) != 0) {
            report_confirm(&A.lcd, l2);
            snprintf(last_l2, sizeof last_l2, "%s", l2);
        }
        /* 4) 일이 생길 때까지 잠듦: 이벤트(센서 · 키보드 · piA · ESP32) / 음성 종료 / 마감 시각(timerfd) */
        wait_until(deadline);
        /* 5) 들어온 이벤트 처리 — 센서 이벤트는 여기서 판정, 나머지는 handle_event (ALERT 기준) */
        EvMsg ev;
        while (result == CONF_NONE && evq_pop(&A.events, &ev, 0)) {
            int in_voice = voice_end < 0 || !tail_done;
            if (ev.type == EV_LOUD) {
                double db = 0, at = 0;
                sscanf(ev.arg, "%lf,%lf", &db, &at);
                log_msg("큰 소리 확인 (%.1f dBFS > %.1f%s)", db, at, in_voice ? ", 음성 재생 중" : "");
                result = CONF_VOICE;
            } else if (ev.type == EV_KNOCK) {
                int n = atoi(ev.arg);
                if (n >= KNOCKS_NEEDED) {
                    log_msg("노크 %d번 확인%s", n, voice_end < 0 ? " (음성 재생 중)" : "");
                    result = CONF_KNOCK;
                }
            } else {
                handle_event(&ev);
            }
        }
        if (result != CONF_NONE) break;
    }
    /* 감시 해제 */
    mic_unwatch_loud(&A.mic);
    knock_set_listener(A.knock, NULL);
    knock_set_verbose(A.knock, 0);
    if (pfd >= 0) { epoll_ctl(A.epfd, EPOLL_CTL_DEL, pfd, NULL); close(pfd); }
    if (proc_running(proc)) {
        proc_terminate(proc);              /* 확인되면 안내 음성 즉시 중단 */
        log_msg("안내 음성 중단");
    }
    return result;
}

/* IDLE 에서 위험 의심 이벤트를 받았을 때: ALERT → (확인) → EMERGENCY 또는 IDLE */
static void handle_danger(const char *src)
{
    /* 1) 위험 의심 → 안내 음성 재생 시작 (기다리지 않음) + 동시에 감지 시작 */
    double t_sig = mono();
    fsm_set(ALERT, src);
    mic_track_baseline(&A.mic, 0);              /* 안내 음성/비명이 평소 소음으로 섞이지 않게 */
    Proc proc = voice_start_request(A.a.voice, A.a.speaker_device);

    /* 2) 확인 (음성 재생 중 + 음성 끝난 뒤 CONFIRM_WINDOW초) */
    int how = confirm(&proc);
    mic_track_baseline(&A.mic, 1);
    if (g_sigint || !A.running) return;         /* 종료 요청 — 종료 처리는 orch_run 에서 */
    if (how == CONF_NONE) {
        fsm_set(IDLE, "음성 후 확인 없음");
        log_msg("음성 후 %.0f초 동안 확인 없음 → 평상시 복귀", CONFIRM_WINDOW);
        report_ready(&A.lcd);
        return;
    }

    /* 3) 확인됨 → ESP32 비상을 가장 먼저 (LCD 등은 그 다음)
     *    'w' 는 한 번만 요청 — 전송 · 응답 확인 · 재전송은 serial_bridge 쓰기 스레드가 처리하고
     *    결과는 EV_ESP_OK / EV_ESP_FAIL 로 돌아옴 (그동안 이 스레드는 기다리지 않음) */
    double t_conf = mono();
    fsm_set(EMERGENCY, how == CONF_VOICE ? "소리 확인" : "노크 확인");
    A.w_acked = 0;
    A.release_pending = 0;
    request_emergency(NULL);
    log_msg("위험 확정 (%s) → 'w' 전송 요청", how == CONF_VOICE ? "소리" : "노크");
    log_msg("[타이밍] 신호 → w 요청 총 %.2f초", t_conf - t_sig);
    report_emergency(&A.lcd, esp_floor(&A.esp));
    A.emerg_t0 = mono();
    A.next_redraw = A.emerg_t0;                  /* 바로 한 번 층 조회 + 다시 그리기 */
    log_msg("해제하려면 e 입력");
}

/* 비상 중 1초마다 LCD를 다시 그림 (모터 정지·문 열림 잡음으로 글자가 깨져도 1초 안에 복구)
 * 처음 15초 동안은 ESP32에 'f'로 현재 층을 물어봄
 * (예전엔 별도 스레드였지만, 상태를 보고 출력하는 곳을 orchestrator 하나로 모으기 위해 메인 루프로 옮김) */
static void emergency_tick(void)
{
    double now = mono();
    if (now < A.next_redraw) return;
    if (now - A.emerg_t0 < 15) esp_poll_floor(&A.esp);   /* 가장 낮은 우선순위 — w / e 를 늦추지 않음 */
    report_emergency(&A.lcd, esp_floor(&A.esp));
    A.next_redraw += 1.0;                   /* 절대 일정: 시작 시각 + 1초 × n (처리 시간만큼 밀리지 않음) */
    if (A.next_redraw <= now) A.next_redraw = now + 1.0;   /* 크게 밀렸으면 놓친 회차는 건너뜀 */
}

/* 모든 스레드를 멈추고 깔끔하게 종료 */
static void shutdown_all(int in_emergency)
{
    atomic_store(&g_stop, 1);
    if (!in_emergency) esp_close(&A.esp);   /* 평상시엔 정지 명령 's' 를 다 보낸 뒤 포트 닫기 (비상 중엔 상태 유지) */
    mic_stop(&A.mic);
    report_stopped(&A.lcd);
    if (!lcd_flush(&A.lcd, 0.5))            /* LCD는 비동기 → 종료 화면이 실제로 그려질 때까지 잠깐 대기 */
        log_msg("[LCD] 종료 화면 표시 시간 초과");
    log_msg("종료");
    log_flush(1.0);                         /* 로그는 비동기 → 큐에 남은 줄을 다 내보낸 뒤 종료 (_exit 는 아무것도 정리하지 않음) */
    _exit(0);
}

void orch_init(const Args *a)
{
    A.a = *a;
    A.state = IDLE;                         /* 초기값 (전이가 아니므로 fsm_set 을 거치지 않음) */
    A.running = 1;
    evq_init(&A.events);
    A.epfd = epoll_create1(EPOLL_CLOEXEC);
    if (A.epfd < 0 || epoll_add(evq_fd(&A.events), SRC_QUEUE) < 0)
        log_msg("[주의] epoll 준비 실패 — 이벤트 대기가 동작하지 않을 수 있음");
    g_wake_fd = evq_fd(&A.events);          /* Ctrl+C 때 시그널 핸들러가 이 eventfd 를 깨움 */
    A.tfd = timerfd_create(CLOCK_MONOTONIC, TFD_NONBLOCK | TFD_CLOEXEC);   /* mono() 와 같은 시계 */
    if (A.tfd < 0 || epoll_add(A.tfd, SRC_TIMER) < 0) {
        log_msg("[주의] timerfd 준비 실패 — epoll 타임아웃(ms)으로 대체");
        if (A.tfd >= 0) close(A.tfd);
        A.tfd = -1;
    }

    char err[256];
    if (!lcd_open(&A.lcd, err, sizeof err))
        log_msg("[LCD] 초기화 실패 (%s) — 터미널에 대신 표시", err);

    esp_init(&A.esp, A.a.no_esp, A.a.esp_port, on_esp_note);

    make_beep(BEEP_WAV);
    set_speaker_volume(A.a.volume);
    log_msg("[스피커] 출력 장치: %s", A.a.speaker_device ? A.a.speaker_device : "기본 장치");
    mic_start(&A.mic, A.a.mic_device);
    A.knock = knock_open(PIN_VIB, A.a.vib_active_low);
    A.mic_db_voice = A.a.has_mic_db_voice ? A.a.mic_db_voice : load_mic_db_voice();
}

void orch_run(void)
{
    A.owner = pthread_self();               /* 이 스레드만 상태를 바꿀 수 있음 */
    receiver_start(A.a.port, on_danger_signal);
    start_task(keyboard_loop, NULL, TASK_KEYBOARD);
    report_ready(&A.lcd);
    while (A.running && !g_sigint) {
        /* 평상시엔 이벤트가 올 때까지 무한 대기, 비상 중엔 다음 LCD 재출력 시각(timerfd)까지 */
        wait_until(A.state == EMERGENCY ? A.next_redraw : -1);
        EvMsg ev;
        while (A.running && !g_sigint && evq_pop(&A.events, &ev, 0))
            handle_event(&ev);
        if (A.state == EMERGENCY)
            emergency_tick();
    }
    shutdown_all(A.state == EMERGENCY);
}