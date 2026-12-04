/*
 * orchestrator.h — 상태 머신 (의심 → 확인 → 신고)
 *   IDLE ──piA '1'──▶ ALERT ──소리/노크 2번──▶ EMERGENCY ──e 입력──▶ IDLE
 *                       └── 음성 후 3초 확인 없음 ──▶ IDLE
 *   다른 모듈(receiver, knock, audio, voice, reporter, serial_bridge)을 묶어서 흐름을 만듦
 */
#ifndef PIB_ORCHESTRATOR_H
#define PIB_ORCHESTRATOR_H

#include "config.h"

enum { IDLE, ALERT, EMERGENCY };

void orch_init(const Args *a);   /* 장치 준비 (LCD, ESP32, 스피커, 마이크, 진동센서) */
void orch_run(void);             /* 메인 루프 — 끝나면 프로그램 종료 */

#endif
