/*
 * serial_bridge.h — ESP32(헥사보드) USB 시리얼 브리지
 *   piB → ESP32 : 명령 (1~5, u, d, s, r, l, f, c, m<속도>, w, e) — 펌웨어는 firmware/elevator.ino
 *   ESP32 → piB : 출력에서 현재 층과 비상/해제 응답(ACK)을 읽음
 *   - 시작할 때 ESP32가 없어도 멈추지 않고, 꽂히는 순간 자동 연결
 *   - USB가 순간적으로 끊겼다 다시 잡혀도 자동 재연결 (재연결되면 콜백으로 알림)
 *
 *   보내기 구조 (Command Queue + Serial Worker Thread):
 *     esp_send()       ──▶ [명령 큐, FIFO] ──┐
 *     esp_poll_floor() ──▶ [층 조회 칸 1개] ─┴─▶ [쓰기 스레드] ──▶ ESP32
 *                                              전송 · ACK 확인 · 재전송 · 실패 처리
 *   - esp_send() 는 큐에 넣고 바로 돌아옴 (부른 쪽이 전송·응답을 기다리지 않음)
 *   - 우선순위: 명령 큐 > 층 조회(f). 명령 큐 안에서는 넣은 순서 그대로 보냄
 *     (w / e / s / 이동 명령끼리 순서를 바꾸면 "3층 이동 → 정지"가 "정지 → 3층 이동"이 되는 등 위험)
 *   - w(비상) · e(해제)는 ESP32 응답을 확인하고, 없으면 재전송. 최종 결과는 콜백으로 알림
 */
#ifndef PIB_SERIAL_BRIDGE_H
#define PIB_SERIAL_BRIDGE_H

#include "common.h"
#include "config.h"

#define ESP_CMD_LEN 16

/* 쓰기 스레드 / 읽기 스레드가 알려 주는 일 */
typedef enum {
    ESP_NOTE_ACK_OK,        /* w / e 를 ESP32가 처리했다고 응답함 */
    ESP_NOTE_ACK_FAIL,      /* 재전송까지 했지만 응답 없음 (또는 연결 끊김) */
    ESP_NOTE_RECONNECTED,   /* USB가 끊겼다가 다시 연결됨 (ESP32가 재부팅됐을 수 있음) */
    ESP_NOTE_LINK_CHANGED,  /* USB 연결됨 / 끊김이 바뀜 (esp_connected() 로 확인) — 웹 화면 표시용 */
    ESP_NOTE_STOPPED,       /* 비상 정지 완료: "EMERGENCY at floor N: door open" 줄을 읽음 */
} EspNote;
typedef void (*esp_notify_cb)(EspNote what, const char *cmd);   /* 다른 스레드에서 불림 — 이벤트 큐에 넣기만 할 것 */

typedef struct {
    int no_esp;
    const char *port_arg;
    esp_notify_cb notify;

    /* 시리얼 포트 — 읽기 스레드(재연결)와 쓰기 스레드가 같이 씀 */
    int fd;
    pthread_mutex_t fd_m;
    pthread_cond_t fd_c;                /* 연결됨 알림 */
    int connected_once;

    /* 보내기 큐 — esp_send() 를 부르는 쪽과 쓰기 스레드 */
    pthread_mutex_t q_m;
    pthread_cond_t q_c;
    struct { char cmd[ESP_CMD_LEN]; int ack; } q[ESP_QUEUE_CAP];   /* ack: 응답 확인 · 재전송 필요 */
    int q_head, q_n;
    int floor_poll;                     /* 층 조회(f) 요청 있음 — 여러 번 와도 1번만 */
    int busy;                           /* 쓰기 스레드가 명령 처리 중 */

    /* 응답(ACK) 카운터 — 읽기 스레드가 올리고 쓰기 스레드가 확인 (지우지 않으므로 놓칠 틈이 없음) */
    pthread_mutex_t ack_m;
    pthread_cond_t ack_c;
    unsigned long ack_emerg, ack_release;
    atomic_int closing;                 /* esp_close() 중 — 응답 대기를 바로 끝냄 */

    atomic_int floor;                   /* 0 = 모름 */
} Esp;

void esp_init(Esp *e, int no_esp, const char *port, esp_notify_cb notify);  /* 읽기 · 쓰기 스레드 시작 */
int esp_send(Esp *e, const char *cmd);   /* 큐에 넣고 바로 돌아옴 (넣었으면 1). w / e 는 응답 확인 · 재전송, 결과는 notify 로 */
int esp_send_noack(Esp *e, const char *cmd);   /* 응답 확인 없이 한 번만 보냄 (평상시 동기화용 e 등) */
void esp_poll_floor(Esp *e);             /* 현재 층 조회 요청 (가장 낮은 우선순위, 중복 요청은 합침) */
int esp_connected(Esp *e);               /* USB 시리얼이 열려 있으면 1 (--no-esp 면 0) */
int esp_floor(Esp *e);                   /* ESP32 출력에서 읽은 현재 층 (0 = 모름) */
int esp_flush(Esp *e, double timeout);   /* 큐에 넣은 명령을 다 보낼 때까지 대기. 다 보냈으면 1 */
void esp_close(Esp *e);                  /* 's' 전송 → 다 보낼 때까지 대기 → 포트 닫기 */

#endif