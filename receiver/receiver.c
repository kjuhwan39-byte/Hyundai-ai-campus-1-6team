/* receiver.c — piA UDP 수신 + 끊김 감시
 *   이벤트 기반: 수신 스레드 하나가 poll() 로 "패킷 도착" 또는 "끊김 판정 시각(마지막 수신 + UDP_LINK_TIMEOUT)"까지 잠듦
 *   (예전: 끊김 감시 스레드가 따로 0.25초마다 깨어나 확인 → 판정이 최대 0.25초 늦고 스레드 1개 더 필요) */
#include "common.h"
#include "config.h"
#include "receiver.h"

#include <errno.h>
#include <math.h>
#include <poll.h>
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

/* --- 수신 + 끊김 감시 스레드 --- */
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
    int link_ok = 0, ever = 0;          /* 끊김 감시: 상태가 바뀔 때만 한 번씩 로그 */
    double last_rx = 0;
    while (!stopping()) {
        /* 연결 중이면 "끊김 판정 시각"까지, 끊겨 있으면 다음 패킷이 올 때까지 잠듦 */
        int timeout = -1;
        if (link_ok) {
            double left = last_rx + UDP_LINK_TIMEOUT - mono();
            timeout = left <= 0 ? 0 : (int)ceil(left * 1000);
        }
        struct pollfd pf = {s, POLLIN, 0};
        int r = poll(&pf, 1, timeout);
        if (r < 0) {
            if (errno != EINTR) { log_msg("[UDP] 수신 오류: %s", strerror(errno)); sleep_s(0.1); }
            continue;
        }
        if (r == 0) {                   /* 판정 시각까지 아무것도 안 옴 → 끊김 */
            if (link_ok && mono() - last_rx >= UDP_LINK_TIMEOUT) {
                log_msg("[UDP][주의] piA 신호 %.1f초 이상 수신 없음 — piA 프로그램/Wi-Fi 확인", UDP_LINK_TIMEOUT);
                link_ok = 0;
            }
            continue;
        }
        char buf[1025];
        struct sockaddr_in from;
        socklen_t fl = sizeof from;
        ssize_t n = recvfrom(s, buf, sizeof buf - 1, 0, (struct sockaddr *)&from, &fl);
        if (n < 0) {
            if (errno != EINTR) { log_msg("[UDP] 수신 오류: %s", strerror(errno)); sleep_s(0.1); }
            continue;
        }
        last_rx = mono();
        pthread_mutex_lock(&g_link_m);
        g_last_rx = last_rx;
        pthread_mutex_unlock(&g_link_m);
        if (!link_ok) {
            log_msg(ever ? "[UDP] piA 신호 다시 수신 — 연결 복구" : "[UDP] piA 연결 확인");
            link_ok = ever = 1;
        }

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

void receiver_start(int port, receiver_cb on_danger)
{
    g_port = port;
    g_on_danger = on_danger;
    start_thread(udp_loop, NULL);             /* 수신과 끊김 감시를 한 스레드에서 */
}
