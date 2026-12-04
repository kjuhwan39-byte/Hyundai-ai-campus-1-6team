/*
 * serial_bridge.h — ESP32(헥사보드) USB 시리얼 브리지
 *   piB → ESP32 : 명령 (1~5, u, d, s, r, l, f, c, w, e)
 *   ESP32 → piB : 출력에서 현재 층(STATE)과 비상 응답을 읽음
 *   - 시작할 때 ESP32가 없어도 멈추지 않고, 꽂히는 순간 자동 연결
 *   - USB가 순간적으로 끊겼다 다시 잡혀도 자동 재연결
 */
#ifndef PIB_SERIAL_BRIDGE_H
#define PIB_SERIAL_BRIDGE_H

#include "common.h"

typedef struct {
    int no_esp;
    const char *port_arg;
    int fd;
    pthread_mutex_t m;
    atomic_int floor;           /* 0 = 모름 */
    Event ack;
} Esp;

void esp_init(Esp *e, int no_esp, const char *port);  /* 읽기 스레드 시작 */
int esp_send(Esp *e, const char *cmd);                /* 성공 1 */
int esp_send_emergency(Esp *e, int retries, double wait); /* 'w' 전송 + 응답 확인, 없으면 재전송 */
int esp_floor(Esp *e);                                /* ESP32 출력에서 읽은 현재 층 (0 = 모름) */
void esp_close(Esp *e);                               /* 's' 전송 후 포트 닫기 */

#endif
