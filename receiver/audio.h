/*
 * audio.h — 마이크 (비명/큰 소리 판정용 음량 측정)
 *   arecord로 계속 녹음하며 50ms마다 음량(dBFS) 계산. 0 dBFS가 최대, 조용하면 -60 근처
 *   평상시 주변 소음 수준(baseline)도 같이 기억
 *   감시(mic_watch_loud)를 켜 두면 "기준을 넘는 소리가 hold 블록 연속"일 때 콜백을 한 번 불러 줌
 *   → 확인하는 쪽이 50ms마다 음량을 들여다볼 필요 없음 (이벤트 기반)
 *
 *   시간 기준 (PCM):
 *   - 블록마다 번호(seq)와 도착 시각(t, CLOCK_MONOTONIC)을 붙임
 *   - "소리가 얼마나 이어졌나"는 도착 시각이 아니라 PCM 샘플 수(블록 수 × 50ms)로 판단
 *     (도착 시각은 ALSA 전달 주기 · 스케줄링 때문에 몰려서 오거나 늦을 수 있지만, 샘플 수는 녹음 장치의 시계 그대로)
 *   - 모든 블록을 한 번씩 받아야 하는 곳(보정)은 mic_next_block() 으로 번호 순서대로 꺼냄 → 중복 · 누락 없음
 */
#ifndef PIB_AUDIO_H
#define PIB_AUDIO_H

#include "common.h"

#define MIC_RATE 16000
#define MIC_BLOCK_SAMPLES 800                  /* 16000Hz × 0.05초 */
#define MIC_BLOCK_SEC 0.05                     /* 음량 계산 단위 (블록 하나 = 50ms 분량의 소리) */
#define MIC_RING 64                            /* 최근 블록 보관 개수 (3.2초) */

/* PCM 블록 하나의 측정값 */
typedef struct {
    unsigned long seq;      /* 블록 번호 (1부터). seq × 50ms = 녹음 시작부터의 소리 시간 */
    double t;               /* 도착 시각 (mono, 초) */
    double db;              /* 음량 (dBFS) */
} MicBlock;

typedef void (*mic_loud_cb)(double db, double thr);   /* 마이크 스레드에서 불림 — 이벤트 큐에 넣기만 할 것 */

typedef struct {
    pid_t pid;
    int out_fd, err_fd;
    pthread_mutex_t m;
    double db, baseline;
    int has_baseline;
    atomic_int ok, track_baseline;
    /* 블록 기록 (m 으로 보호, 새 블록이 오면 c 로 알림) */
    pthread_cond_t c;
    MicBlock ring[MIC_RING];
    unsigned long seq;                  /* 마지막 블록 번호 (0 = 아직 없음) */
    double gap_max;                     /* 블록 도착 간격 최댓값 (mic_take_max_gap 이 읽고 초기화) */
    /* 큰 소리 감시 (m 으로 보호) */
    int loud_watch, loud_run, loud_hold, loud_fired;
    double loud_thr;
    mic_loud_cb loud_cb;
} Mic;

void mic_start(Mic *mc, const char *device);
void mic_stop(Mic *mc);
double mic_db(Mic *mc);                         /* 최근 50ms 음량 (화면 표시용 — 판정에는 블록 단위 함수 사용) */
unsigned long mic_latest_seq(Mic *mc);          /* 마지막 블록 번호 */
int mic_next_block(Mic *mc, unsigned long after_seq, MicBlock *out, double timeout);   /* after_seq 다음 블록 (최대 timeout초 대기). 있으면 1 */
double mic_take_max_gap(Mic *mc);               /* 지난 호출 이후 블록 도착 간격 최댓값(초) — 점검용 */
int mic_baseline(Mic *mc, double *out);         /* 평소 소음 (없으면 0 반환) */
int mic_ok(Mic *mc);                            /* 녹음이 실제로 되고 있는지 */
void mic_track_baseline(Mic *mc, int on);       /* 안내 음성/비명 중엔 꺼서 평소 소음에 섞이지 않게 */

/* 큰 소리 감시: thr 를 넘는 블록이 hold 개 연속되면 cb 를 한 번 부름 (다시 부르려면 mic_watch_loud 다시) */
void mic_watch_loud(Mic *mc, double thr, int hold_blocks, mic_loud_cb cb);
void mic_set_loud_threshold(Mic *mc, double thr);   /* 감시 중 기준만 바꿈 (음성 재생 중 → 음성 후) */
void mic_unwatch_loud(Mic *mc);

char *mic_device_default(void);                 /* arecord -l 에서 녹음 장치 찾기 (USB 스피커 마이크 제외) */

/* 보정값 파일 (mic_calib.json, 실행 파일과 같은 폴더) */
void audio_set_calib_path(const char *path);
const char *audio_calib_path(void);
double load_mic_db_voice(void);                 /* 보정값 없으면 MIC_DB_VOICE_DEFAULT */

#endif
