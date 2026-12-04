/*
 * reporter.h — LCD 표시 (관리실 알림: "N층 상황 발생")
 *   HD44780 16x2, 4비트 모드. 초기화 실패 시 터미널에 대신 표시
 */
#ifndef PIB_REPORTER_H
#define PIB_REPORTER_H

#include <stddef.h>
#include "common.h"

typedef struct {
    int ok;
    int rs, e, d[4];
    pthread_mutex_t m;
} Lcd;

int lcd_open(Lcd *l, char *err, size_t errn);           /* 실패 시 0 (그 뒤 lcd_show 는 터미널로 출력) */
void lcd_show(Lcd *l, const char *line1, const char *line2);

/* 상황별 화면 */
void report_ready(Lcd *l);                              /* System Ready / Monitoring... */
void report_confirm(Lcd *l, const char *line2);         /* Danger detected? / 남은 시간 */
void report_emergency(Lcd *l, int floor);               /* !! EMERGENCY !! / NF DANGER!  (floor 0 = 모름) */
void report_stopped(Lcd *l);

#endif
