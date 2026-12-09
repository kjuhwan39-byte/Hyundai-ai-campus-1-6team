/*
 * serial_bridge.c — ESP32 USB 시리얼 (termios 115200bps)
 *
 *   [읽기 스레드] esp_reader : ESP32 출력 한 줄씩 → 층 번호, ACK 카운터 / 끊기면 재연결
 *   [쓰기 스레드] esp_worker : 큐에서 하나씩 꺼내 전송. w / e 는 ACK 확인 + 재전송 + 결과 알림
 *
 *   잠금은 역할별로 나눔 (오래 잡는 일이 있어도 다른 쪽이 기다리지 않게)
 *     fd_m  : e->fd 값 자체 (읽기 · 바꾸기 · 복제하는 순간만)
 *     q_m   : 보내기 큐 (아주 짧게만 잡음 → esp_send() 는 절대 오래 걸리지 않음)
 *     ack_m : 응답 카운터
 *
 *   Critical Section 최소화 (fd_m):
 *     - 쓰기: 잠금 안에서는 fd 를 dup() 으로 복제만 하고, write() · poll(POLLOUT) 대기는 잠금 밖에서 복제본으로 함
 *       (예전: 잠금을 쥔 채 쓰기 + 최대 ESP_WRITE_TIMEOUT 대기 → 그동안 읽기 스레드도 멈춤)
 *     - 닫기: 잠금 안에서는 e->fd 를 -1 로 떼어내기만 하고, close() 는 잠금 밖에서 함
 *     - 복제본은 원본이 닫혀도 같은 장치를 가리키므로, 쓰는 도중 fd 번호가 다른 파일에 재사용될 걱정이 없음
 */
#include "common.h"
#include "config.h"
#include "serial_bridge.h"

#include <ctype.h>
#include <errno.h>
#include <fcntl.h>
#include <glob.h>
#include <limits.h>
#include <poll.h>
#include <stdio.h>
#include <string.h>
#include <termios.h>
#include <unistd.h>
#include <sys/ioctl.h>

/* ======================= 연결 ======================= */

static int esp_find_port(Esp *e, char *out, size_t n)
{
    if (e->port_arg) {
        glob_t g;
        int found = glob(e->port_arg, 0, NULL, &g) == 0 && g.gl_pathc > 0;
        globfree(&g);
        if (!found) return 0;
        snprintf(out, n, "%s", e->port_arg);
        return 1;
    }
    glob_t g;
    memset(&g, 0, sizeof g);
    int r1 = glob("/dev/ttyUSB*", 0, NULL, &g);
    glob("/dev/ttyACM*", r1 == 0 ? GLOB_APPEND : 0, NULL, &g);
    if (g.gl_pathc == 0) { globfree(&g); return 0; }
    const char *best = g.gl_pathv[0];
    for (size_t i = 1; i < g.gl_pathc; i++)
        if (strcmp(g.gl_pathv[i], best) < 0) best = g.gl_pathv[i];
    snprintf(out, n, "%s", best);
    globfree(&g);
    return 1;
}

static int esp_open(Esp *e)
{
    char port[PATH_MAX];
    if (!esp_find_port(e, port, sizeof port)) return 0;
    int fd = open(port, O_RDWR | O_NOCTTY | O_NONBLOCK | O_CLOEXEC);
    if (fd < 0) {
        log_msg("[ESP] %s 열기 실패: %s", port, strerror(errno));
        return 0;
    }
    struct termios t;
    if (tcgetattr(fd, &t) < 0) {
        log_msg("[ESP] %s 열기 실패: %s", port, strerror(errno));
        close(fd);
        return 0;
    }
    cfmakeraw(&t);
    cfsetispeed(&t, B115200);
    cfsetospeed(&t, B115200);
    t.c_cflag |= CLOCAL | CREAD;
    t.c_cflag &= ~(CRTSCTS | HUPCL);
    t.c_cc[VMIN] = 0;
    t.c_cc[VTIME] = 0;
    if (tcsetattr(fd, TCSANOW, &t) < 0) {
        log_msg("[ESP] %s 설정 실패: %s", port, strerror(errno));
        close(fd);
        return 0;
    }
    int bits = TIOCM_DTR | TIOCM_RTS;
    ioctl(fd, TIOCMBIC, &bits);     /* DTR/RTS 끄기 — ESP32 리셋을 줄이기 위한 설정 (보드에 따라 효과 다름) */
    log_msg("ESP32 연결: %s — 부팅 대기 2초", port);
    sleep_s(2);
    tcflush(fd, TCIFLUSH);
    pthread_mutex_lock(&e->fd_m);
    e->fd = fd;
    pthread_cond_broadcast(&e->fd_c);            /* 연결을 기다리던 쓰기 스레드 깨우기 */
    pthread_mutex_unlock(&e->fd_m);
    int again = e->connected_once;
    e->connected_once = 1;
    if (e->notify) e->notify(ESP_NOTE_LINK_CHANGED, "");
    if (again && e->notify) e->notify(ESP_NOTE_RECONNECTED, "");   /* ESP32가 재부팅됐을 수 있음 → 상위에서 판단 */
    return 1;
}

static void esp_reconnect(Esp *e)
{
    pthread_mutex_lock(&e->fd_m);           /* Critical Section: fd 떼어내기만 */
    int old = e->fd;
    e->fd = -1;
    pthread_mutex_unlock(&e->fd_m);
    if (old >= 0) close(old);               /* 닫기는 잠금 밖에서 (tty close 는 남은 출력을 기다릴 수 있음) */
    if (e->notify) e->notify(ESP_NOTE_LINK_CHANGED, "");   /* 끊김을 웹 화면에 알림 */
    log_msg("[ESP] 연결 대기 중... (USB 케이블 확인)");
    while (!stopping()) {
        if (esp_open(e)) {
            log_msg("[ESP] 연결 완료");
            return;
        }
        sleep_s(1);
    }
}

/* ======================= 읽기 (ESP32 → piB) ======================= */

/* ESP32 출력에서 층 번호 찾기: 정규식 \bfloor\D{0,10}([1-5]) 와 같음 (대소문자 무시)
 *   읽는 줄 (firmware/elevator.ino): "floor -> 3", "floor = 3", "EMERGENCY at floor 3", "emergency stop at next floor 3" 등
 *   제외: '#' 으로 시작하는 줄(안내 · 거부 메시지), 단어 중간의 floor ('c' 응답 "onFloor=1") */
static int parse_floor(const char *s)
{
    if (s[0] == '#') return 0;                                 /* '#' 줄은 안내 · 거부 메시지 */
    for (const char *p = strcasestr(s, "floor"); p; p = strcasestr(p + 1, "floor")) {
        if (p > s && isalpha((unsigned char)p[-1])) continue;  /* "onFloor" 처럼 단어 중간이면 건너뜀 */
        const char *q = p + 5;
        int k = 0;
        while (*q && !isdigit((unsigned char)*q) && k < 10) { q++; k++; }
        if (*q >= '1' && *q <= '5') return *q - '0';
    }
    return 0;
}

static void esp_handle_line(Esp *e, char *raw)
{
    char *line = strip(raw);
    if (!*line) return;
    log_raw("    [ESP] %s\n", line);              /* 시각 없이 그대로 — 로그 큐로 (읽기 스레드는 출력을 기다리지 않음) */
    int fl = parse_floor(line);
    if (fl) atomic_store(&e->floor, fl);
    if (e->notify && strcasestr(line, "EMERGENCY at floor") && strcasestr(line, "door open"))
        e->notify(ESP_NOTE_STOPPED, "");         /* 비상 층에 서고 문이 열림 */

    /* ACK: 깃발을 세웠다 지우는 대신 카운터를 올림 → 확인하는 쪽은 "보내기 전 값보다 커졌는가"만 봄 */
    int is_emerg = strcasestr(line, ESP_ACK_EMERGENCY) || strcasestr(line, ESP_ACK_EMERGENCY_DUP);
    int is_rel = strcasestr(line, ESP_ACK_RELEASE) != NULL;
    if (is_emerg || is_rel) {
        pthread_mutex_lock(&e->ack_m);
        if (is_emerg) e->ack_emerg++;
        if (is_rel) e->ack_release++;
        pthread_cond_broadcast(&e->ack_c);
        pthread_mutex_unlock(&e->ack_m);
    }
}

static void *esp_reader(void *arg)
{
    Esp *e = arg;
    char line[512];
    size_t len = 0;
    double last_rx = 0;
    while (!stopping()) {
        pthread_mutex_lock(&e->fd_m);
        int fd = e->fd;
        pthread_mutex_unlock(&e->fd_m);
        if (fd < 0) {
            esp_reconnect(e);
            len = 0;
            continue;
        }
        struct pollfd pf = {fd, POLLIN, 0};
        int r = poll(&pf, 1, 100);
        const char *why = NULL;
        char whybuf[128];
        if (r < 0) {
            if (errno == EINTR) continue;
            snprintf(whybuf, sizeof whybuf, "%s", strerror(errno));
            why = whybuf;
        } else if (r == 0) {
            if (len && mono() - last_rx > 0.2) {   /* 줄바꿈 없이 끝난 출력도 표시 */
                line[len] = '\0';
                esp_handle_line(e, line);
                len = 0;
            }
            continue;
        } else if (!(pf.revents & POLLIN)) {
            why = "장치 오류 (USB 분리?)";
        } else {
            char buf[256];
            ssize_t n = read(fd, buf, sizeof buf);
            if (n < 0) {
                if (errno == EAGAIN || errno == EINTR) continue;
                snprintf(whybuf, sizeof whybuf, "%s", strerror(errno));
                why = whybuf;
            } else if (n == 0) {
                why = "장치가 데이터를 주지 않음 (USB 분리?)";
            } else {
                last_rx = mono();
                for (ssize_t i = 0; i < n; i++) {
                    if (buf[i] == '\n') {
                        line[len] = '\0';
                        esp_handle_line(e, line);
                        len = 0;
                    } else if (len < sizeof line - 1) {
                        line[len++] = buf[i];
                    }
                }
                continue;
            }
        }
        if (stopping()) return NULL;
        log_msg("[ESP] 연결 끊김: %s", why);
        esp_reconnect(e);
        len = 0;
    }
    return NULL;
}

/* ======================= 쓰기 (piB → ESP32) — 쓰기 스레드만 호출 ======================= */

static int needs_ack(const char *cmd) { return strcmp(cmd, "w") == 0 || strcmp(cmd, "e") == 0; }

/* 한 줄 쓰기. 연결이 끊겨 있으면 최대 wait 초 재연결을 기다림 (wait 0 = 기다리지 않음). 성공 1
 *   fd_m 은 "fd 확인 + 복제"하는 순간만 잡음. 쓰기 · 쓰기 대기(최대 ESP_WRITE_TIMEOUT)는 잠금 밖에서 복제본으로 */
static int esp_write_line(Esp *e, const char *cmd, double wait, int quiet)
{
    char buf[ESP_CMD_LEN + 2];
    int n = snprintf(buf, sizeof buf, "%s\n", cmd);          /* 준비는 잠금 전에 */
    struct timespec dl = deadline_after(wait);

    /* ---- Critical Section: 연결 확인 + fd 복제만 ---- */
    pthread_mutex_lock(&e->fd_m);
    while (e->fd < 0 && wait > 0 && !stopping())              /* cond_timedwait 는 기다리는 동안 잠금을 놓음 */
        if (pthread_cond_timedwait(&e->fd_c, &e->fd_m, &dl) == ETIMEDOUT) break;
    int fd = -1, dup_err = 0;
    if (e->fd >= 0) {
        fd = fcntl(e->fd, F_DUPFD_CLOEXEC, 0);                /* 복제본: 원본이 닫혀도 유효, O_NONBLOCK 등 설정은 공유 */
        if (fd < 0) dup_err = errno;
    }
    pthread_mutex_unlock(&e->fd_m);
    /* ---- 여기부터 잠금 없음 ---- */

    if (fd < 0) {
        if (!quiet) {
            if (dup_err) log_msg("[ESP] '%s' 전송 실패: fd 복제 실패 (%s)", cmd, strerror(dup_err));
            else log_msg("[ESP] 연결 끊김 상태 — '%s' 전송 못 함%s", cmd, wait > 0 ? " (재연결 대기 시간 초과)" : "");
        }
        return 0;
    }
    int off = 0, ok = 1;
    double t0 = mono();
    while (off < n) {
        ssize_t w = write(fd, buf + off, n - off);
        if (w > 0) { off += w; continue; }
        if (w < 0 && errno != EAGAIN && errno != EINTR) {
            if (!quiet) log_msg("[ESP] '%s' 전송 실패: %s", cmd, strerror(errno));
            ok = 0;
            break;
        }
        double left = ESP_WRITE_TIMEOUT - (mono() - t0);
        if (left <= 0) {
            if (!quiet) log_msg("[ESP] '%s' 전송 실패: 시간 초과", cmd);
            ok = 0;
            break;
        }
        struct pollfd pf = {fd, POLLOUT, 0};
        poll(&pf, 1, (int)(left * 1000) + 1);                 /* 여기서 막혀도 읽기 스레드는 계속 돎 */
    }
    close(fd);                                                /* 복제본만 닫음 (원본은 읽기 스레드 소관) */
    return ok;
}

static unsigned long ack_count(Esp *e, int release)
{
    pthread_mutex_lock(&e->ack_m);
    unsigned long v = release ? e->ack_release : e->ack_emerg;
    pthread_mutex_unlock(&e->ack_m);
    return v;
}

/* 카운터가 base 보다 커질 때까지 최대 timeout 초 대기 */
static int ack_wait(Esp *e, int release, unsigned long base, double timeout)
{
    struct timespec dl = deadline_after(timeout);
    pthread_mutex_lock(&e->ack_m);
    while ((release ? e->ack_release : e->ack_emerg) == base && !atomic_load(&e->closing))
        if (pthread_cond_timedwait(&e->ack_c, &e->ack_m, &dl) == ETIMEDOUT) break;
    int got = (release ? e->ack_release : e->ack_emerg) != base;
    pthread_mutex_unlock(&e->ack_m);
    return got;
}

/* w / e : 전송 → ACK 확인 → 없으면 재전송 (최대 ESP_ACK_TRIES 번) → 결과 알림 */
static void esp_send_with_ack(Esp *e, const char *cmd)
{
    int release = cmd[0] == 'e';
    const char *what = release ? "해제" : "비상";
    unsigned long base = ack_count(e, release);   /* 보내기 "전" 값 — 이후 늘어난 응답만 인정 */
    double t0 = mono();
    for (int i = 1; i <= ESP_ACK_TRIES; i++) {
        if (!esp_write_line(e, cmd, ESP_RECONNECT_WAIT, 0)) break;   /* 끊겨 있으면 재연결을 잠시 기다렸다 보냄 */
        double ts = mono();
        log_msg("[ESP] '%s'(%s) 전송 (%d회)", cmd, what, i);
        int got = ack_wait(e, release, base, ESP_ACK_TIMEOUT);
        if (!got && atomic_load(&e->closing)) return;                    /* 종료 중 — 기다리지 않고 끝냄 (알림 없음) */
        if (got) {
            log_msg("[ESP][타이밍] '%s' 응답 확인 — 마지막 전송부터 %.0fms (요청부터 %.0fms, %d회 전송)",
                    cmd, (mono() - ts) * 1000, (mono() - t0) * 1000, i);
            if (e->notify) e->notify(ESP_NOTE_ACK_OK, cmd);
            return;
        }
    }
    log_msg("[ESP][주의] '%s'(%s) 응답을 확인하지 못함 (요청부터 %.1f초)", cmd, what, mono() - t0);
    if (e->notify) e->notify(ESP_NOTE_ACK_FAIL, cmd);
}

/* 쓰기 스레드: 명령 큐(FIFO) 먼저, 비어 있을 때만 층 조회 */
static void *esp_worker(void *arg)
{
    Esp *e = arg;
    for (;;) {
        char cmd[ESP_CMD_LEN];
        int is_poll = 0, ack = 0;
        pthread_mutex_lock(&e->q_m);
        while (!e->q_n && !e->floor_poll)
            pthread_cond_wait(&e->q_c, &e->q_m);
        if (e->q_n) {                                      /* 우선순위 1: 명령 큐 (넣은 순서대로) */
            memcpy(cmd, e->q[e->q_head].cmd, sizeof cmd);
            ack = e->q[e->q_head].ack;
            e->q_head = (e->q_head + 1) % ESP_QUEUE_CAP;
            e->q_n--;
        } else {                                           /* 우선순위 2: 층 조회 */
            snprintf(cmd, sizeof cmd, "f");
            e->floor_poll = 0;
            is_poll = 1;
        }
        e->busy = 1;
        pthread_mutex_unlock(&e->q_m);

        if (ack)
            esp_send_with_ack(e, cmd);
        else
            esp_write_line(e, cmd, 0, is_poll);            /* 일반 명령은 끊겨 있으면 버림 (층 조회는 조용히) */

        pthread_mutex_lock(&e->q_m);
        e->busy = 0;
        pthread_cond_broadcast(&e->q_c);                   /* esp_flush() 로 기다리는 쪽 깨우기 */
        pthread_mutex_unlock(&e->q_m);
    }
    return NULL;
}

/* ======================= 공개 함수 ======================= */

void esp_init(Esp *e, int no_esp, const char *port, esp_notify_cb notify)
{
    e->no_esp = no_esp;
    e->port_arg = port;
    e->notify = notify;
    e->fd = -1;
    e->connected_once = 0;
    mutex_init_pi(&e->fd_m);                /* 우선순위 상속 — 쓰기(FIFO 40) · 읽기(FIFO 20) · orchestrator(FIFO 30) */
    mutex_init_pi(&e->q_m);
    mutex_init_pi(&e->ack_m);
    cond_init_mono(&e->fd_c);
    cond_init_mono(&e->q_c);
    cond_init_mono(&e->ack_c);
    e->q_head = e->q_n = e->floor_poll = e->busy = 0;
    e->ack_emerg = e->ack_release = 0;
    atomic_store(&e->closing, 0);
    atomic_store(&e->floor, 0);
    if (no_esp) return;
    if (!esp_open(e))
        log_msg("[ESP] ESP32를 찾을 수 없음 (/dev/ttyUSB*, /dev/ttyACM*) — 연결될 때까지 계속 찾음");
    start_task(esp_reader, e, TASK_ESP_RX);
    start_task(esp_worker, e, TASK_ESP_TX);
}

static int esp_enqueue(Esp *e, const char *cmd, int ack)
{
    if (e->no_esp) {
        log_msg("[ESP 없음] '%s' 전송 생략%s", cmd, ack ? " — 응답 받은 것으로 처리" : "");
        if (ack && e->notify) e->notify(ESP_NOTE_ACK_OK, cmd);   /* --no-esp 로 흐름 시험 가능하게 */
        return 1;
    }
    if (strlen(cmd) >= ESP_CMD_LEN) {
        log_msg("[ESP] 명령이 너무 김: %s", cmd);
        return 0;
    }
    pthread_mutex_lock(&e->q_m);
    if (e->q_n == ESP_QUEUE_CAP) {
        pthread_mutex_unlock(&e->q_m);
        log_msg("[ESP][주의] 명령 큐가 가득 참 — '%s' 버림", cmd);
        if (ack && e->notify) e->notify(ESP_NOTE_ACK_FAIL, cmd);
        return 0;
    }
    int i = (e->q_head + e->q_n) % ESP_QUEUE_CAP;
    snprintf(e->q[i].cmd, ESP_CMD_LEN, "%s", cmd);
    e->q[i].ack = ack;
    e->q_n++;
    pthread_cond_broadcast(&e->q_c);
    pthread_mutex_unlock(&e->q_m);
    return 1;
}

int esp_send(Esp *e, const char *cmd)       { return esp_enqueue(e, cmd, needs_ack(cmd)); }
int esp_send_noack(Esp *e, const char *cmd) { return esp_enqueue(e, cmd, 0); }

void esp_poll_floor(Esp *e)
{
    if (e->no_esp) return;
    pthread_mutex_lock(&e->q_m);
    e->floor_poll = 1;                                     /* 이미 요청돼 있으면 그대로 (합침) */
    pthread_cond_broadcast(&e->q_c);
    pthread_mutex_unlock(&e->q_m);
}

int esp_floor(Esp *e) { return atomic_load(&e->floor); }

int esp_connected(Esp *e)
{
    if (e->no_esp) return 0;
    pthread_mutex_lock(&e->fd_m);
    int ok = e->fd >= 0;
    pthread_mutex_unlock(&e->fd_m);
    return ok;
}

int esp_flush(Esp *e, double timeout)
{
    if (e->no_esp) return 1;
    struct timespec dl = deadline_after(timeout);
    pthread_mutex_lock(&e->q_m);
    while (e->q_n || e->floor_poll || e->busy)
        if (pthread_cond_timedwait(&e->q_c, &e->q_m, &dl) == ETIMEDOUT) break;
    int done = !e->q_n && !e->floor_poll && !e->busy;
    pthread_mutex_unlock(&e->q_m);
    return done;
}

void esp_close(Esp *e)
{
    if (e->no_esp) return;
    pthread_mutex_lock(&e->ack_m);
    atomic_store(&e->closing, 1);                        /* 진행 중인 w / e 응답 대기를 끝내고 's' 를 바로 보내게 */
    pthread_cond_broadcast(&e->ack_c);
    pthread_mutex_unlock(&e->ack_m);
    esp_send(e, "s");
    if (!esp_flush(e, 1.0))
        log_msg("[ESP] 종료 전 남은 명령을 다 보내지 못함");
    pthread_mutex_lock(&e->fd_m);           /* Critical Section: fd 떼어내기만 */
    int old = e->fd;
    e->fd = -1;
    pthread_mutex_unlock(&e->fd_m);
    if (old >= 0) close(old);               /* 닫기는 잠금 밖에서 */
}