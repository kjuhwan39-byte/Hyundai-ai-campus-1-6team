/*
 * tools.h — 보조 실행 모드
 *   --calibrate : 안내 음성 중 마이크 기준 자동 측정/저장 (mic_calib.json)
 *   --test      : 센서 점검 (LCD, 스피커, 마이크 음량, 진동 감지)
 * 두 함수 모두 끝나면 프로그램을 종료함
 */
#ifndef PIB_TOOLS_H
#define PIB_TOOLS_H

#include "config.h"

void run_calibrate(const Args *a);
void run_test(const Args *a);

#endif
