/*
 * knock.h — 진동 센서(SW-420) 노크 감지
 *   벽을 한 번 치면 센서 출력이 수 ms 간격으로 여러 번 튀는데(채터링), 이를 묶어서 '노크 1번'으로 만든다.
 *   KNOCK_PAIR_WINDOW(기본 4초) 안에 든 노크 수를 knock_count() 로 제공
 */
#ifndef PIB_KNOCK_H
#define PIB_KNOCK_H

typedef struct Knock Knock;
typedef void (*knock_cb)(int count);           /* 노크 인정 시 진동 스레드에서 불림 — 이벤트 큐에 넣기만 할 것 */

Knock *knock_open(int pin, int active_low);   /* 실패하면 NULL (그 경우 마이크로만 확인) */
void knock_reset(Knock *k);                   /* 노크 기록 지우기 (확인 시작할 때) */
int knock_count(Knock *k);                    /* 최근 KNOCK_PAIR_WINDOW 안의 노크 수 */
void knock_set_verbose(Knock *k, int on);     /* 노크 인정/무시 로그 출력 여부 */
void knock_set_listener(Knock *k, knock_cb cb);   /* 노크를 인정할 때마다 cb(최근 노크 수) 호출 (NULL = 끔) */
long knock_total_pulses(Knock *k);            /* --test 표시용 */
int knock_level(Knock *k);                    /* --test 표시용: 현재 핀 값 */

#endif
