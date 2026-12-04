/*
 * reporter.c — LCD (HD44780 16x2, 4비트 모드)
 * 모터/서보 잡음으로 LCD가 4비트 박자를 놓치면 이후 글자가 전부 깨짐.
 * → 글자를 쓸 때마다 초기화 명령(0x03 x3)으로 박자를 다시 맞추고, 화면 전체를 다시 씀.
 */
#include "common.h"
#include "config.h"
#include "gpio.h"
#include "reporter.h"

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

int lcd_open(Lcd *l, char *err, size_t errn)
{
    int *fds[6] = {&l->rs, &l->e, &l->d[0], &l->d[1], &l->d[2], &l->d[3]};
    int pins[6] = {PIN_LCD_RS, PIN_LCD_E, PIN_LCD_D4, PIN_LCD_D5, PIN_LCD_D6, PIN_LCD_D7};
    pthread_mutex_init(&l->m, NULL);
    l->ok = 0;
    for (int i = 0; i < 6; i++) *fds[i] = -1;
    for (int i = 0; i < 6; i++) {
        *fds[i] = gpio_request(pins[i], GPIO_V2_LINE_FLAG_OUTPUT, err, errn);
        if (*fds[i] < 0) {
            for (int j = 0; j < i; j++) close(*fds[j]);
            return 0;
        }
    }
    l->ok = 1;
    usleep(50000);              /* 전원 켜진 뒤 안정화 */
    lcd_sync(l);
    lcd_send(l, 0x01, 0);       /* 화면 지우기 (처음 한 번만) */
    usleep(3000);
    return 1;
}

void lcd_show(Lcd *l, const char *line1, const char *line2)
{
    if (!line2) line2 = "";
    if (!l->ok) {
        log_msg("[LCD] %-16s | %-16s", line1, line2);
        return;
    }
    pthread_mutex_lock(&l->m);
    lcd_sync(l);                /* 매번 박자 재동기화 → 잡음으로 깨져도 다음 표시 때 복구 */
    const char *lines[2] = {line1, line2};
    for (int row = 0; row < 2; row++) {
        lcd_send(l, 0x80 | (0x40 * row), 0);
        size_t n = strlen(lines[row]);
        for (int i = 0; i < 16; i++) {
            unsigned char ch = i < (int)n ? (unsigned char)lines[row][i] : ' ';
            lcd_send(l, ch < 128 ? ch : '?', 1);   /* 영문/숫자만 가능 */
        }
    }
    pthread_mutex_unlock(&l->m);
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
