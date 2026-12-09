/*
 * reporter.h — LCD 표시 (관리실 알림: "!! EMERGENCY !!" / "3F DANGER!")
 *   HD44780 16x2, 4비트 모드. 초기화 실패 시 터미널에 대신 표시
 *
 *   비동기 처리:
 *   - lcd_show() 는 화면 내용을 우편함(크기 1)에 넣고 바로 돌아옴 (부른 쪽이 기다리지 않음)
 *   - 실제 GPIO 출력(한 화면 약 0.1초)은 LCD 전용 스레드가 처리
 *   - 그리는 동안 새 요청이 여러 번 오면 마지막 것만 남김 (화면은 최신 내용만 의미 있음)
 */
#ifndef PIB_REPORTER_H
#define PIB_REPORTER_H

#include <stddef.h>
#include "common.h"

#define LCD_COLS 16

typedef struct {
    int ok;
    int rs, e, d[4];                    /* GPIO 라인 fd — LCD 스레드만 사용 */
    pthread_mutex_t m;                  /* 우편함 보호 (잠깐만 잡음, 그리는 동안엔 안 잡음) */
    pthread_cond_t c;                   /* 새 요청 도착 / 그리기 끝 알림 */
    char want[2][LCD_COLS + 1];         /* 우편함: 다음에 그릴 화면 */
    int dirty;                          /* 우편함에 아직 안 그린 요청이 있음 */
    int busy;                           /* LCD 스레드가 지금 그리는 중 */
    unsigned long requested, drawn, replaced;   /* 요청 수 / 실제 그린 수 / 그리기 전에 덮어쓴 수 */
} Lcd;

int lcd_open(Lcd *l, char *err, size_t errn);           /* 실패 시 0 (그 뒤 lcd_show 는 터미널로 출력). 성공 시 LCD 스레드 시작 */
void lcd_show(Lcd *l, const char *line1, const char *line2);   /* 요청만 하고 바로 돌아옴 */
int lcd_flush(Lcd *l, double timeout);                  /* 요청한 화면이 실제로 다 그려질 때까지 대기 (종료 직전용). 다 그렸으면 1 */

/* 상황별 화면 */
void report_ready(Lcd *l);                              /* System Ready / Monitoring... */
void report_confirm(Lcd *l, const char *line2);         /* Danger detected? / 남은 시간 */
void report_emergency(Lcd *l, int floor);               /* !! EMERGENCY !! / NF DANGER!  (floor 0 = 모름) */
void report_stopped(Lcd *l);

#endif