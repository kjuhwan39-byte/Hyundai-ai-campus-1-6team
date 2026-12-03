/* receiver.c — piA UDP 수신 + 끊김 감시 */
#include "common.h"
#include "config.h"
#include "receiver.h"

#include <errno.h>
#include <stdio.h>
#include <string.h>
#include <unistd.h>
#include <arpa/inet.h>
#include <netinet/in.h>
#include <sys/socket.h>

static int g_port;
static receiver_cb g_on_danger;

static pthread_mutex_t g_link_m = PTHREAD_MUTEX_INITIALIZER;
static double g_last_rx = -1;          /* 마지막으로 piA 신호를 받은 시각 (-1 = 아직 없음) */

int receiver_link_ok(void)
{
    pthread_mutex_lock(&g_link_m);
    int ok = g_last_rx >= 0 && mono() - g_last_rx <= UDP_LINK_TIMEOUT;
    pthread_mutex_unlock(&g_link_m);
    return ok;
}

/* --- 수신 스레드 --- */
static void *udp_loop(void *arg)
{
    (void)arg;
    int s = socket(AF_INET, SOCK_DGRAM | SOCK_CLOEXEC, 0);
    int one = 1;
    if (s >= 0) setsockopt(s, SOL_SOCKET, SO_REUSEADDR, &one, sizeof one);
    struct sockaddr_in a;
    memset(&a, 0, sizeof a);
    a.sin_family = AF_INET;
    a.sin_port = htons(g_port);
    a.sin_addr.s_addr = htonl(INADDR_ANY);
    if (s < 0 || bind(s, (struct sockaddr *)&a, sizeof a) < 0) {
        log_msg("[UDP] 포트 %d 열기 실패: %s — piA 신호를 받을 수 없음", g_port, strerror(errno));
        return NULL;
    }
    log_msg("UDP 수신 대기 (포트 %d)", g_port);
    char last[1025] = "";
    int has_last = 0;
    while (!stopping()) {
        char buf[1025];
        struct sockaddr_in from;
        socklen_t fl = sizeof from;
        ssize_t n = recvfrom(s, buf, sizeof buf - 1, 0, (struct sockaddr *)&from, &fl);
        if (n < 0) {
            if (errno != EINTR) { log_msg("[UDP] 수신 오류: %s", strerror(errno)); sleep_s(0.1); }
            continue;
        }
        pthread_mutex_lock(&g_link_m);
        g_last_rx = mono();
        pthread_mutex_unlock(&g_link_m);

        buf[n] = '\0';
        char *value = strip(buf);
        if (!has_last || strcmp(value, last) != 0) {
            char ip[INET_ADDRSTRLEN];
            inet_ntop(AF_INET, &from.sin_addr, ip, sizeof ip);
            log_msg("piA(%s) → %s", ip, value);
            if (strcmp(value, "1") == 0 && g_on_danger)   /* 0→1 바뀌는 순간에만 반응 */
                g_on_danger();
            snprintf(last, sizeof last, "%s", value);
            has_last = 1;
        }
    }
    return NULL;
}

/* --- 끊김 감시 스레드: 상태가 바뀔 때만 한 번씩 로그 --- */
static void *link_watch_loop(void *arg)
{
    (void)arg;
    int was_ok = 0, ever = 0;
    while (!stopping()) {
        int ok = receiver_link_ok();
        if (ok && !was_ok) {
            log_msg(ever ? "[UDP] piA 신호 다시 수신 — 연결 복구" : "[UDP] piA 연결 확인");
            ever = 1;
        } else if (!ok && was_ok) {
            log_msg("[UDP][주의] piA 신호 %.1f초 이상 수신 없음 — piA 프로그램/Wi-Fi 확인", UDP_LINK_TIMEOUT);
        }
        was_ok = ok;
        sleep_s(0.25);
    }
    return NULL;
}

void receiver_start(int port, receiver_cb on_danger)
{
    g_port = port;
    g_on_danger = on_danger;
    start_thread(udp_loop, NULL);
    start_thread(link_watch_loop, NULL);
}
