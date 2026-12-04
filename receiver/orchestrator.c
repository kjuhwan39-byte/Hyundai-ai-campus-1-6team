/* orchestrator.c — 상태 머신 + 터미널 입력 */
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
#include <string.h>
#include <unistd.h>

static const char *STATE_NAME[] = {"IDLE", "ALERT", "EMERGENCY"};
enum { CONF_NONE, CONF_VOICE, CONF_KNOCK };

static struct {
    Args a;
    Lcd lcd;
    Esp esp;
    Mic mic;
    Knock *knock;
    double mic_db_voice;
    atomic_int state, running, emerg_gen;
    Event trigger;
} A;

/* receiver 가 0→1 을 보면 불러 주는 콜백 */
static void on_danger_signal(void) { ev_set(&A.trigger); }

/* --- piB 터미널 입력 --- */
static void *keyboard_loop(void *arg)
{
    (void)arg;
    pthread_mutex_lock(&g_out);
    printf("명령: 1~5/u/d/s/r/l/f/c → ESP32 전달 | e: 비상 해제 | t: 위험 감지 수동 발생 | q: 종료\n");
    fflush(stdout);
    pthread_mutex_unlock(&g_out);
    char buf[256];
    while (fgets(buf, sizeof buf, stdin)) {
        char *cmd = strip(buf);
        if (!*cmd) continue;
        if (strcmp(cmd, "q") == 0) {
            atomic_store(&A.running, 0);
            ev_set(&A.trigger);
            return NULL;
        }
        if (strcmp(cmd, "t") == 0) {
            ev_set(&A.trigger);
        } else if (strcmp(cmd, "e") == 0) {
            esp_send(&A.esp, "e");
            int expected = EMERGENCY;
            if (atomic_compare_exchange_strong(&A.state, &expected, IDLE)) {
                report_ready(&A.lcd);
                log_msg("비상 해제 요청 → 평상시 복귀");
            }
        } else {
            esp_send(&A.esp, cmd);
        }
    }
    return NULL;
}

/* 안내 음성이 나오는 동안 + 끝난 뒤 CONFIRM_WINDOW 초 동안 큰 소리 / 노크 2번을 기다림.
 * - 음성 재생 중: 스피커 소리를 비명으로 착각하지 않도록 높은 기준(mic_db_voice) 사용
 * - 음성 종료 후: 평상시 기준(mic_db) 사용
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

    int loud_n = 0, result = CONF_NONE;
    double voice_end = -1;
    char last_l2[32] = "";
    while (atomic_load(&A.running) && !g_sigint) {
        double now = mono();
        int playing = proc_running(proc);
        if (!playing && voice_end < 0) {
            voice_end = now;
            log_msg("안내 음성 종료 → %.0f초 더 대기", CONFIRM_WINDOW);
        }
        char l2[32];
        if (voice_end >= 0) {
            double left = CONFIRM_WINDOW - (now - voice_end);
            if (left <= 0) break;
            snprintf(l2, sizeof l2, "Shout/Knock2 %2ds", (int)ceil(left));
        } else {
            snprintf(l2, sizeof l2, "Shout/Knock x2");
        }
        if (strcmp(l2, last_l2) != 0) {
            report_confirm(&A.lcd, l2);
            snprintf(last_l2, sizeof last_l2, "%s", l2);
        }

        int in_voice = playing || (voice_end >= 0 && now - voice_end < VOICE_TAIL);
        double cur_thr = in_voice ? thr_voice : thr;
        double db = mic_db(&A.mic);
        if (mic_ok(&A.mic) && db > cur_thr) {
            loud_n++;
            if (loud_n * 0.05 >= LOUD_HOLD - 1e-9) {
                log_msg("큰 소리 확인 (%.1f dBFS > %.1f%s)", db, cur_thr, in_voice ? ", 음성 재생 중" : "");
                result = CONF_VOICE;
                break;
            }
        } else {
            loud_n = 0;
        }
        if (A.knock && knock_count(A.knock) >= KNOCKS_NEEDED) {
            log_msg("노크 %d번 확인%s", knock_count(A.knock), playing ? " (음성 재생 중)" : "");
            result = CONF_KNOCK;
            break;
        }
        sleep_s(0.05);
    }
    knock_set_verbose(A.knock, 0);
    if (proc_running(proc)) {
        proc_terminate(proc);              /* 확인되면 안내 음성 즉시 중단 */
        log_msg("안내 음성 중단");
    }
    return result;
}

/* 비상 중 LCD를 1초마다 다시 그림 (모터 정지·문 열림 잡음으로 글자가 깨져도 1초 안에 복구)
 * 정지할 때까지 최대 15초 동안 ESP32에 'f'로 현재 층을 물어봄 */
static void *emergency_display_loop(void *arg)
{
    int gen = (int)(intptr_t)arg;
    double t0 = mono();
    while (atomic_load(&A.state) == EMERGENCY && atomic_load(&A.emerg_gen) == gen && !stopping()) {
        if (mono() - t0 < 15) esp_send(&A.esp, "f");
        report_emergency(&A.lcd, esp_floor(&A.esp));
        sleep_s(1.0);
    }
    return NULL;
}

/* 모든 스레드를 멈추고 깔끔하게 종료 */
static void shutdown_all(int in_emergency)
{
    atomic_store(&g_stop, 1);
    if (!in_emergency) esp_close(&A.esp);   /* 평상시엔 정지 명령 's' 후 포트 닫기 (비상 중엔 상태 유지) */
    mic_stop(&A.mic);
    report_stopped(&A.lcd);
    log_msg("종료");
    fflush(stdout);
    _exit(0);
}

void orch_init(const Args *a)
{
    A.a = *a;
    atomic_store(&A.state, IDLE);
    atomic_store(&A.running, 1);
    ev_init(&A.trigger);

    char err[256];
    if (!lcd_open(&A.lcd, err, sizeof err))
        log_msg("[LCD] 초기화 실패 (%s) — 터미널에 대신 표시", err);

    esp_init(&A.esp, A.a.no_esp, A.a.esp_port);

    make_beep(BEEP_WAV);
    set_speaker_volume(A.a.volume);
    log_msg("[스피커] 출력 장치: %s", A.a.speaker_device ? A.a.speaker_device : "기본 장치");
    mic_start(&A.mic, A.a.mic_device);
    A.knock = knock_open(PIN_VIB, A.a.vib_active_low);
    A.mic_db_voice = A.a.has_mic_db_voice ? A.a.mic_db_voice : load_mic_db_voice();
}

void orch_run(void)
{
    receiver_start(A.a.port, on_danger_signal);
    start_thread(keyboard_loop, NULL);
    report_ready(&A.lcd);
    while (atomic_load(&A.running) && !g_sigint) {
        if (!ev_wait(&A.trigger, 0.2)) continue;
        ev_clear(&A.trigger);
        if (!atomic_load(&A.running)) break;
        int st = atomic_load(&A.state);
        if (st != IDLE) {
            log_msg("이미 %s 상태 — 새 감지 무시", STATE_NAME[st]);
            continue;
        }

        /* 1) 위험 의심 → 안내 음성 재생 시작 (기다리지 않음) + 동시에 감지 시작 */
        double t_sig = mono();
        atomic_store(&A.state, ALERT);
        mic_track_baseline(&A.mic, 0);              /* 안내 음성/비명이 평소 소음으로 섞이지 않게 */
        Proc proc = voice_start_request(A.a.voice, A.a.speaker_device);

        /* 2) 확인 (음성 재생 중 + 음성 끝난 뒤 CONFIRM_WINDOW초) */
        int how = confirm(&proc);
        mic_track_baseline(&A.mic, 1);
        if (g_sigint || !atomic_load(&A.running)) break;
        if (how == CONF_NONE) {
            log_msg("음성 후 %.0f초 동안 확인 없음 → 평상시 복귀", CONFIRM_WINDOW);
            atomic_store(&A.state, IDLE);
            report_ready(&A.lcd);
            continue;
        }

        /* 3) 확인됨 → ESP32 비상을 가장 먼저 (LCD 등은 그 다음) */
        double t_conf = mono();
        atomic_store(&A.state, EMERGENCY);
        esp_send(&A.esp, "w");                       /* 응답 확인 전에 즉시 1회 전송 */
        log_msg("위험 확정 (%s) → 'w' 즉시 전송", how == CONF_VOICE ? "소리" : "노크");
        log_msg("[타이밍] 신호 → w 전송 총 %.2f초", t_conf - t_sig);
        report_emergency(&A.lcd, esp_floor(&A.esp));
        if (esp_send_emergency(&A.esp, 3, 1.0))      /* 응답 확인 + 없으면 재전송 */
            log_msg("ESP32 비상 동작 확인");
        else
            log_msg("[주의] ESP32 비상 응답을 확인하지 못함 — 연결/출력 확인");
        int gen = atomic_fetch_add(&A.emerg_gen, 1) + 1;
        start_thread(emergency_display_loop, (void *)(intptr_t)gen);
        log_msg("해제하려면 e 입력");
    }
    shutdown_all(atomic_load(&A.state) == EMERGENCY);
}
