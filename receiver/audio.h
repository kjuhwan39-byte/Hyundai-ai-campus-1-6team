/*
 * audio.h — 마이크 (비명/큰 소리 판정용 음량 측정)
 *   arecord로 계속 녹음하며 50ms마다 음량(dBFS) 계산. 0 dBFS가 최대, 조용하면 -60 근처
 *   평상시 주변 소음 수준(baseline)도 같이 기억
 */
#ifndef PIB_AUDIO_H
#define PIB_AUDIO_H

#include "common.h"

typedef struct {
    pid_t pid;
    int out_fd, err_fd;
    pthread_mutex_t m;
    double db, baseline;
    int has_baseline;
    atomic_int ok, track_baseline;
} Mic;

void mic_start(Mic *mc, const char *device);
void mic_stop(Mic *mc);
double mic_db(Mic *mc);                         /* 최근 50ms 음량 */
int mic_baseline(Mic *mc, double *out);         /* 평소 소음 (없으면 0 반환) */
int mic_ok(Mic *mc);                            /* 녹음이 실제로 되고 있는지 */
void mic_track_baseline(Mic *mc, int on);       /* 안내 음성/비명 중엔 꺼서 평소 소음에 섞이지 않게 */

char *mic_device_default(void);                 /* arecord -l 에서 녹음 장치 찾기 (USB 스피커 마이크 제외) */

/* 보정값 파일 (mic_calib.json, 실행 파일과 같은 폴더) */
void audio_set_calib_path(const char *path);
const char *audio_calib_path(void);
double load_mic_db_voice(void);                 /* 보정값 없으면 MIC_DB_VOICE_DEFAULT */

#endif
