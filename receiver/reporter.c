/*
 * reporter.c — LCD (HD44780 16x2, 4비트 모드)
 * 모터/서보 잡음으로 LCD가 4비트 박자를 놓치면 이후 글자가 전부 깨짐.
 * → 글자를 쓸 때마다 초기화 명령(0x03 x3)으로 박자를 다시 맞추고, 화면 전체를 다시 씀.
 *   이 때문에 한 화면에 약 75ms(usleep 합계) ~ 0.1초(실측)가 걸림
 *
 * 비동기 처리 (Producer-Consumer):
 *   [orchestrator 등] lcd_show() ──▶ [우편함 want[2], 크기 1] ──▶ [LCD 스레드] lcd_draw() ──▶ GPIO 핀
 *   - 부른 쪽은 문자열만 복사하고 바로 돌아감 → 확인 루프 · 비상 처리가 LCD 때문에 멈추지 않음
 *   - GPIO 핀은 LCD 스레드만 만짐 → 그리는 동안엔 잠금이 필요 없음
 *   - 아직 안 그린 요청이 있는데 새 요청이 오면 덮어씀 → 항상 최신 화면을 가장 빨리 표시
 *   - 잡음 대책(매번 재동기화, 넉넉한 E 펄스)은 그대로 유지 (이제 부른 쪽 시간을 잡아먹지 않음)
 */
#include "common.h"
#include "config.h"
#include "gpio.h"
#include "reporter.h"

#include <errno.h>
#include <stdio.h>
#include <string.h>
#include <unistd.h>

static void lcd_write4(Lcd *l, int nibble)
{
    for (int i = 0; i < 4; i++) gpio_set(l->d[i], (nibble >> i) & 1);
    usleep(50);                 /* 데이터 안정 후 */
    gpio_set(l->e, 1);
    usleep(500);                /* E 펄스를 넉넉히 (긴 점퍼선/브레드보드 대비) */
    gpio_set(l->e, 0);
    usleep(200);
}

static void lcd_send(Lcd *l, int value, int is_char)
{
    gpio_set(l->rs, is_char);
    lcd_write4(l, value >> 4);
    lcd_write4(l, value & 0x0F);
}

static void lcd_sync(Lcd *l)    /* 어떤 상태에서든 4비트 모드로 다시 동기화 */
{
    gpio_set(l->rs, 0);
    for (int i = 0; i < 3; i++) { lcd_write4(l, 0x03); usleep(5000); }
    lcd_write4(l, 0x02);
    usleep(1000);
    lcd_send(l, 0x28, 0);       /* 2줄, 5x8 폰트 */
    lcd_send(l, 0x0C, 0);       /* 화면 ON, 커서 OFF */
    lcd_send(l, 0x06, 0);       /* 글자 쓰면 오른쪽으로 이동 */
}

/* 실제 GPIO 출력 — LCD 스레드에서만 호출 (한 화면 약 0.1초) */
static void lcd_draw(Lcd *l, const char *line1, const char *line2)
{
    lcd_sync(l);                /* 매번 박자 재동기화 → 잡음으로 깨져도 다음 표시 때 복구 */
    const char *lines[2] = {line1, line2};
    for (int row = 0; row < 2; row++) {
        lcd_send(l, 0x80 | (0x40 * row), 0);
        size_t n = strlen(lines[row]);
        for (int i = 0; i < LCD_COLS; i++) {
            unsigned char ch = i < (int)n ? (unsigned char)lines[row][i] : ' ';
            lcd_send(l, ch < 128 ? ch : '?', 1);   /* 영문/숫자만 가능 */
        }
    }
}

/* LCD 전용 스레드 (Consumer): 우편함에 요청이 오면 최신 내용을 꺼내 그림 */
static void *lcd_worker(void *arg)
{
    Lcd *l = arg;
    char w[2][LCD_COLS + 1];
    int first = 1;
    for (;;) {
        pthread_mutex_lock(&l->m);
        while (!l->dirty)
            pthread_cond_wait(&l->c, &l->m);       /* 요청이 올 때까지 잠듦 (CPU 사용 없음) */
        memcpy(w, l->want, sizeof w);              /* 최신 요청 복사 */
        l->dirty = 0;
        l->busy = 1;
        pthread_mutex_unlock(&l->m);               /* ← 잠금을 푼 뒤에 그림 → 요청하는 쪽은 기다리지 않음 */

        double t0 = mono();
        lcd_draw(l, w[0], w[1]);
        double ms = (mono() - t0) * 1000;

        pthread_mutex_lock(&l->m);
        l->busy = 0;
        l->drawn++;
        pthread_cond_broadcast(&l->c);             /* lcd_flush() 로 기다리는 쪽 깨우기 */
        pthread_mutex_unlock(&l->m);
        if (first) {
            log_msg("[LCD] 화면 1회 그리는 시간 %.0fms — 전용 스레드에서 처리 (제어 흐름은 기다리지 않음)", ms);
            first = 0;
        }
    }
    return NULL;
}

int lcd_open(Lcd *l, char *err, size_t errn)
{
    int *fds[6] = {&l->rs, &l->e, &l->d[0], &l->d[1], &l->d[2], &l->d[3]};
    int pins[6] = {PIN_LCD_RS, PIN_LCD_E, PIN_LCD_D4, PIN_LCD_D5, PIN_LCD_D6, PIN_LCD_D7};
    mutex_init_pi(&l->m);       /* orchestrator(FIFO 30) ↔ LCD 스레드(일반) */
    cond_init_mono(&l->c);
    l->ok = 0;
    l->dirty = l->busy = 0;
    l->requested = l->drawn = l->replaced = 0;
    for (int i = 0; i < 6; i++) *fds[i] = -1;
    for (int i = 0; i < 6; i++) {
        *fds[i] = gpio_request(pins[i], GPIO_V2_LINE_FLAG_OUTPUT, err, errn);
        if (*fds[i] < 0) {
            for (int j = 0; j < i; j++) close(*fds[j]);
            return 0;
        }
    }
    usleep(50000);              /* 전원 켜진 뒤 안정화 */
    lcd_sync(l);
    lcd_send(l, 0x01, 0);       /* 화면 지우기 (처음 한 번만 — 시작할 때라 여기서 직접) */
    usleep(3000);
    l->ok = 1;
    start_task(lcd_worker, l, TASK_LCD);   /* 이후 GPIO 핀은 LCD 스레드만 만짐 */
    return 1;
}

/* 요청만 하고 바로 돌아옴 (Producer). 아직 안 그린 이전 요청이 있으면 덮어씀 */
void lcd_show(Lcd *l, const char *line1, const char *line2)
{
    if (!line1) line1 = "";
    if (!line2) line2 = "";
    if (!l->ok) {
        log_msg("[LCD] %-16s | %-16s", line1, line2);
        return;
    }
    pthread_mutex_lock(&l->m);
    if (l->dirty) l->replaced++;               /* 그리기 전에 더 새 화면이 옴 → 지난 요청은 버림 */
    snprintf(l->want[0], sizeof l->want[0], "%s", line1);   /* 16글자까지만 */
    snprintf(l->want[1], sizeof l->want[1], "%s", line2);
    l->dirty = 1;
    l->requested++;
    pthread_cond_broadcast(&l->c);             /* LCD 스레드 깨우기 */
    pthread_mutex_unlock(&l->m);
}

/* 요청한 화면이 실제로 그려질 때까지 최대 timeout 초 대기 (종료 직전 "System Stopped" 표시용) */
int lcd_flush(Lcd *l, double timeout)
{
    if (!l->ok) return 1;
    struct timespec dl = deadline_after(timeout);
    pthread_mutex_lock(&l->m);
    while (l->dirty || l->busy)
        if (pthread_cond_timedwait(&l->c, &l->m, &dl) == ETIMEDOUT) break;
    int done = !l->dirty && !l->busy;
    pthread_mutex_unlock(&l->m);
    return done;
}

void report_ready(Lcd *l)                      { lcd_show(l, "System Ready", "Monitoring..."); }
void report_confirm(Lcd *l, const char *line2) { lcd_show(l, "Danger detected?", line2); }
void report_stopped(Lcd *l)                    { lcd_show(l, "System Stopped", ""); }

void report_emergency(Lcd *l, int floor)
{
    char l2[20];
    if (floor) snprintf(l2, sizeof l2, "%dF DANGER!", floor);
    else snprintf(l2, sizeof l2, "?F DANGER!");
    lcd_show(l, "!! EMERGENCY !!", l2);
}