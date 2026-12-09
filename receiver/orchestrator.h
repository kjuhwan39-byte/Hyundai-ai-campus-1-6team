/*
 * orchestrator.h — 상태 머신 (의심 → 확인 → 신고)
 *   IDLE ──piA '1' / t──▶ ALERT ──소리/노크 2번──▶ EMERGENCY ──e 입력──▶ IDLE
 *                          ├── 음성 후 3초 확인 없음 + 위험 신호 안 끝남 ──▶ MANAGER ──(웹 정지 승인 / 소리·노크 / 시간 초과)──▶ EMERGENCY
 *                          │                                                └──(웹 오탐 해제 / 위험 신호 끝남)──▶ IDLE
 *                          └── 음성 후 3초 확인 없음 ──▶ IDLE
 *   다른 모듈(receiver, knock, audio, voice, reporter, serial_bridge)을 묶어서 흐름을 만듦
 *
 *   상태 변경 단일화:
 *   - 상태를 바꾸는 곳은 orchestrator 스레드(orch_run 을 부른 스레드)의 fsm_set() 하나뿐
 *   - UDP 수신 · 키보드 스레드는 이벤트 큐에 "이런 일이 있었다"만 넣음
 *   - 상태에 따른 ESP32 명령(w / e)과 LCD 표시도 같은 스레드가 순서대로 처리
 */
#ifndef PIB_ORCHESTRATOR_H
#define PIB_ORCHESTRATOR_H

#include "config.h"

enum { IDLE, ALERT, EMERGENCY, MANAGER };   /* MANAGER: 확인 신호는 없었지만 위험이 계속 → 관리실 판단 대기 */

void orch_init(const Args *a);   /* 장치 준비 (LCD, ESP32, 스피커, 마이크, 진동센서) */
void orch_run(void);             /* 메인 루프 — 끝나면 프로그램 종료 */

#endif
