/*
 * receiver.h — piA → piB 위험 신호 수신 (UDP "0"/"1" 반복 전송 방식)
 *   - 0→1 로 바뀌는 순간에만 on_danger() 를 1회 호출
 *   - piA는 평상시에도 0.1초마다 "0"을 보내므로, UDP_LINK_TIMEOUT 동안 아무것도 안 오면 끊김으로 봄
 *   receiver 는 상태 머신을 모름 → 알림은 콜백으로만 전달
 */
#ifndef PIB_RECEIVER_H
#define PIB_RECEIVER_H

typedef void (*receiver_cb)(void);

typedef void (*receiver_link_cb)(int ok);              /* piA 신호가 처음 오거나 끊기거나 복구될 때 (수신 스레드에서 불림) */

void receiver_set_link_cb(receiver_link_cb cb);        /* receiver_start 전에 */
void receiver_start(int port, receiver_cb on_danger);  /* 수신 + 끊김 감시 스레드 시작 (스레드 1개) */
int receiver_link_ok(void);
double receiver_danger_for(void);                       /* piA가 "1"을 계속 보낸 시간(초). 지금 "0" 이거나 끊겨 있으면 0 */                             /* 최근 UDP_LINK_TIMEOUT 안에 piA 신호가 왔는지 */

#endif
