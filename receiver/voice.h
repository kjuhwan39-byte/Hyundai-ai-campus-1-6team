/*
 * voice.h — 스피커 (확인 요청 안내 음성 / 경고음)
 *   aplay / amixer 를 실행해서 사용
 */
#ifndef PIB_VOICE_H
#define PIB_VOICE_H

#include "common.h"

void make_beep(const char *path);                       /* 삐- 3번 wav 생성 */
char *speaker_device_default(void);                     /* USB 스피커(SPEAKER_CARD) 장치 문자열 */
void set_speaker_volume(int percent);
Proc play_async(const char *path, const char *device);  /* 재생 시작만 하고 바로 돌아옴. 끊을 땐 proc_terminate() */
void play(const char *path, const char *device);        /* 끝날 때까지 기다림 (최대 10초) */

/* 안내 음성 재생 시작 — 파일이 없으면 경고음으로 대신 */
Proc voice_start_request(const char *voice_file, const char *device);

#endif
