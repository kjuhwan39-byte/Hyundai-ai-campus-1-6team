/*
 * knock.c — 진동 센서 노크 감지
 *   1) 펄스 수집: GPIO 엣지 이벤트(올라감/내려감 모두)로 짧은 펄스도 놓치지 않음
 *      이벤트 기반: 엣지가 오거나 "노크 끝 판정 시각"이 될 때만 깨어남 (예전: 2ms마다 깨어나 핀을 읽음 = 초당 500번)
 *   2) 묶기: 펄스 사이가 KNOCK_GAP 보다 짧으면 같은 노크
 *   3) 거르기: 펄스가 너무 적으면(잡음) / 떨림이 너무 길면(모터 진동) 무시
 *   4) 간격: 직전 노크와 KNOCK_MIN_INTERVAL 보다 가까우면 무시
 *   5) 두 번 판정: KNOCK_PAIR_WINDOW 안에 든 노크 수를 count 로 제공
 *   6) 알림: 리스너가 등록돼 있으면 노크를 인정할 때마다 콜백 (확인 단계가 노크 수를 들여다볼 필요 없음)
 */
#include "common.h"
#include "config.h"
#include "gpio.h"
#include "knock.h"

#include <math.h>
#include <poll.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#define MAX_KNOCKS 64

struct Knock {
    int fd;
    pthread_mutex_t m;
    atomic_int verbose, count;
    atomic_long total_pulses;
    double knocks[MAX_KNOCKS];
    int nknocks;
    int in_burst, burst_pulses;
    double burst_start, last_active;
    knock_cb listener;              /* m 으로 보호 */
};

static void knock_on_edge(Knock *k, double t)
{
    pthread_mutex_lock(&k->m);
    atomic_fetch_add(&k->total_pulses, 1);
    if (!k->in_burst) { k->in_burst = 1; k->burst_start = t; k->burst_pulses = 0; }
    k->burst_pulses++;
    if (t > k->last_active) k->last_active = t;
    pthread_mutex_unlock(&k->m);
}

static void knock_finish(Knock *k, double start, double length, int pulses)
{
    char info[64];
    snprintf(info, sizeof info, "펄스 %d개, 길이 %.0fms", pulses, length * 1000);
    const char *reason = NULL;
    pthread_mutex_lock(&k->m);
    if (pulses < KNOCK_MIN_PULSES) reason = "잡음";
    else if (length > KNOCK_MAX_LEN) reason = "지속 진동";
    else if (k->nknocks && start - k->knocks[k->nknocks - 1] < KNOCK_MIN_INTERVAL) reason = "너무 붙음";
    if (!reason) {
        int j = 0;
        for (int i = 0; i < k->nknocks; i++)
            if (start - k->knocks[i] <= KNOCK_PAIR_WINDOW) k->knocks[j++] = k->knocks[i];
        if (j == MAX_KNOCKS) { memmove(k->knocks, k->knocks + 1, (j - 1) * sizeof(double)); j--; }
        k->knocks[j++] = start;
        k->nknocks = j;
        atomic_store(&k->count, j);
    }
    int cnt = k->nknocks;
    knock_cb cb = reason ? NULL : k->listener;
    pthread_mutex_unlock(&k->m);
    if (atomic_load(&k->verbose)) {
        if (reason) log_msg("[진동] 무시 (%s: %s)", reason, info);
        else log_msg("[진동] 노크 인정 (%s) → %.0f초 안에 %d번", info, KNOCK_PAIR_WINDOW, cnt);
    }
    if (cb) cb(cnt);                                  /* 잠금 밖에서 알림 */
}

/* 다음에 깨어날 때까지의 시간(ms)
 *   - 떨림 없음 / 핀이 HIGH 로 유지 중 : 엣지가 올 때까지 (1초마다 핀 레벨만 다시 확인 — 엣지 누락 대비)
 *   - 떨림 중이고 핀이 LOW            : 마지막 엣지 + KNOCK_GAP (그때까지 엣지가 없으면 노크 1번 끝) */
static int knock_timeout_ms(Knock *k, int level)
{
    pthread_mutex_lock(&k->m);
    int in_burst = k->in_burst;
    double end = k->last_active + KNOCK_GAP;
    pthread_mutex_unlock(&k->m);
    if (!in_burst || level) return 1000;
    double left = end - mono();
    return left <= 0 ? 0 : (int)ceil(left * 1000) + 1;
}

static void *knock_loop(void *arg)
{
    Knock *k = arg;
    int level = gpio_get(k->fd) > 0;                  /* 시작할 때 핀 레벨 */
    while (!stopping()) {
        struct pollfd pf = {k->fd, POLLIN, 0};
        int r = poll(&pf, 1, knock_timeout_ms(k, level));   /* 엣지 이벤트 또는 판정 시각까지 잠듦 */
        if (r < 0) {
            if (stopping()) return NULL;
            sleep_s(0.1);
            continue;
        }
        if (r > 0 && (pf.revents & POLLIN)) {
            struct gpio_v2_line_event ev[16];
            ssize_t n = read(k->fd, ev, sizeof ev);
            for (ssize_t i = 0; n > 0 && i < n / (ssize_t)sizeof ev[0]; i++)
                knock_on_edge(k, ev[i].timestamp_ns / 1e9);   /* 커널이 기록한 정확한 시각 */
        }
        int v = gpio_get(k->fd);                      /* 깨어났을 때만 핀을 읽음 (엣지 직후 · 판정 시각 · 1초 확인) */
        if (v >= 0) level = v;
        double now = mono();
        int done = 0, pulses = 0;
        double start = 0, length = 0;
        pthread_mutex_lock(&k->m);
        if (level) {                                  /* HIGH가 길게 유지되는 경우도 떨림으로 계산 */
            if (!k->in_burst) { k->in_burst = 1; k->burst_start = now; k->burst_pulses = 1; }
            k->last_active = now;
        }
        if (k->in_burst && !level && now - k->last_active > KNOCK_GAP) {
            done = 1;
            start = k->burst_start;
            length = k->last_active - k->burst_start;
            pulses = k->burst_pulses;
            k->in_burst = 0;
        }
        pthread_mutex_unlock(&k->m);
        if (done) knock_finish(k, start, length, pulses);
    }
    return NULL;
}

Knock *knock_open(int pin, int active_low)
{
    char err[256];
    uint64_t flags = GPIO_V2_LINE_FLAG_INPUT | GPIO_V2_LINE_FLAG_EDGE_RISING | GPIO_V2_LINE_FLAG_EDGE_FALLING;
    if (active_low) flags |= GPIO_V2_LINE_FLAG_ACTIVE_LOW;
    int fd = gpio_request(pin, flags, err, sizeof err);
    if (fd < 0) {
        log_msg("[진동] 센서 초기화 실패 (%s) — 마이크로만 확인", err);
        return NULL;
    }
    Knock *k = calloc(1, sizeof *k);
    if (!k) { close(fd); return NULL; }
    k->fd = fd;
    mutex_init_pi(&k->m);                        /* 진동 스레드(FIFO 35) ↔ orchestrator */
    start_task(knock_loop, k, TASK_KNOCK);
    return k;
}

void knock_reset(Knock *k)
{
    if (!k) return;
    pthread_mutex_lock(&k->m);
    k->nknocks = 0;
    atomic_store(&k->count, 0);
    k->in_burst = 0;
    pthread_mutex_unlock(&k->m);
}

void knock_set_listener(Knock *k, knock_cb cb)
{
    if (!k) return;
    pthread_mutex_lock(&k->m);
    k->listener = cb;
    pthread_mutex_unlock(&k->m);
}

int knock_count(Knock *k)             { return k ? atomic_load(&k->count) : 0; }
void knock_set_verbose(Knock *k, int on) { if (k) atomic_store(&k->verbose, on); }
long knock_total_pulses(Knock *k)     { return k ? atomic_load(&k->total_pulses) : 0; }
int knock_level(Knock *k)             { return k ? gpio_get(k->fd) : -1; }