/* serial_bridge.c — ESP32 USB 시리얼 (termios 115200bps) */
#include "common.h"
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
    pthread_mutex_lock(&e->m);
    e->fd = fd;
    pthread_mutex_unlock(&e->m);
    return 1;
}

static void esp_reconnect(Esp *e)
{
    pthread_mutex_lock(&e->m);
    if (e->fd >= 0) close(e->fd);
    e->fd = -1;
    pthread_mutex_unlock(&e->m);
    log_msg("[ESP] 연결 대기 중... (USB 케이블 확인)");
    while (!stopping()) {
        if (esp_open(e)) {
            log_msg("[ESP] 연결 완료");
            return;
        }
        sleep_s(1);
    }
}

/* ESP32 출력에서 층 번호 찾기: 정규식 floor\D{0,10}([1-5]) 와 같음 (대소문자 무시) */
static int parse_floor(const char *s)
{
    for (const char *p = strcasestr(s, "floor"); p; p = strcasestr(p + 1, "floor")) {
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
    pthread_mutex_lock(&g_out);
    printf("    [ESP] %s\n", line);
    fflush(stdout);
    pthread_mutex_unlock(&g_out);
    int fl = parse_floor(line);
    if (fl) atomic_store(&e->floor, fl);
    if (strcasestr(line, "emergency triggered") || strcasestr(line, "already emergency"))
        ev_set(&e->ack);
}

static void *esp_reader(void *arg)
{
    Esp *e = arg;
    char line[512];
    size_t len = 0;
    double last_rx = 0;
    while (!stopping()) {
        pthread_mutex_lock(&e->m);
        int fd = e->fd;
        pthread_mutex_unlock(&e->m);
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

void esp_init(Esp *e, int no_esp, const char *port)
{
    e->no_esp = no_esp;
    e->port_arg = port;
    e->fd = -1;
    pthread_mutex_init(&e->m, NULL);
    atomic_store(&e->floor, 0);
    ev_init(&e->ack);
    if (no_esp) return;
    if (!esp_open(e))
        log_msg("[ESP] ESP32를 찾을 수 없음 (/dev/ttyUSB*, /dev/ttyACM*) — 연결될 때까지 계속 찾음");
    start_thread(esp_reader, e);
}

int esp_send(Esp *e, const char *cmd)
{
    if (e->no_esp) {
        log_msg("[ESP 없음] '%s' 전송 생략", cmd);
        return 0;
    }
    char buf[128];
    int n = snprintf(buf, sizeof buf, "%s\n", cmd);
    pthread_mutex_lock(&e->m);
    if (e->fd < 0) {
        pthread_mutex_unlock(&e->m);
        log_msg("[ESP] 연결 끊김 상태 — '%s' 전송 실패", cmd);
        return 0;
    }
    int off = 0;
    double t0 = mono();
    while (off < n) {
        ssize_t w = write(e->fd, buf + off, n - off);
        if (w > 0) { off += w; continue; }
        if (w < 0 && errno != EAGAIN && errno != EINTR) {
            int er = errno;
            pthread_mutex_unlock(&e->m);
            log_msg("[ESP] '%s' 전송 실패: %s", cmd, strerror(er));
            return 0;
        }
        double left = 0.5 - (mono() - t0);           /* 쓰기 제한시간 0.5초 */
        if (left <= 0) {
            pthread_mutex_unlock(&e->m);
            log_msg("[ESP] '%s' 전송 실패: 시간 초과", cmd);
            return 0;
        }
        struct pollfd pf = {e->fd, POLLOUT, 0};
        poll(&pf, 1, (int)(left * 1000) + 1);
    }
    pthread_mutex_unlock(&e->m);
    return 1;
}

/* 'w' 전송 후 ESP32 응답 확인, 없으면 재전송 (중복 비상은 ESP32가 무시하므로 안전) */
int esp_send_emergency(Esp *e, int retries, double wait)
{
    if (e->no_esp) {
        esp_send(e, "w");
        return 0;
    }
    double t0 = mono();
    for (int i = 0; i < retries; i++) {
        ev_clear(&e->ack);
        esp_send(e, "w");
        log_msg("ESP32에 'w' 전송 (%d회)", i + 1);
        if (ev_wait(&e->ack, wait)) {
            log_msg("[타이밍] w 전송 → ESP32 응답까지 %.0fms", (mono() - t0) * 1000);
            return 1;
        }
    }
    return 0;
}

int esp_floor(Esp *e) { return atomic_load(&e->floor); }

void esp_close(Esp *e)
{
    if (e->no_esp) return;
    esp_send(e, "s");
    pthread_mutex_lock(&e->m);
    if (e->fd >= 0) close(e->fd);
    e->fd = -1;
    pthread_mutex_unlock(&e->m);
}
