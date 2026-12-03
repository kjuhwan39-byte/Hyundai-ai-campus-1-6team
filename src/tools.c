/* tools.c — 보정 모드 / 점검 모드 */
#include "common.h"
#include "config.h"
#include "tools.h"
#include "audio.h"
#include "knock.h"
#include "reporter.h"
#include "voice.h"

#include <errno.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

static Mic g_mic;
static Lcd g_lcd;

static void json_str(FILE *f, const char *s)
{
    fputc('"', f);
    for (; *s; s++) {
        if (*s == '"' || *s == '\\') fputc('\\', f);
        fputc(*s, f);
    }
    fputc('"', f);
}

/* ---------------- 보정 모드 ----------------
 * 안내 음성을 한 번 재생하면서 마이크에 들어오는 스피커 소리 크기를 측정 → 음성 중 기준값 저장
 * (조용한 상태에서 실행, 재생되는 동안 말하거나 벽을 치지 말 것) */
void run_calibrate(const Args *a)
{
    const char *calib = audio_calib_path();
    set_speaker_volume(a->volume);
    const char *path = a->voice;
    if (access(path, F_OK) != 0) {
        make_beep(BEEP_WAV);
        log_msg("[보정] 안내 음성 파일 없음(%s) — 경고음으로 측정", a->voice);
        path = BEEP_WAV;
    }
    Mic *mic = &g_mic;
    mic_start(mic, a->mic_device);
    Knock *knock = knock_open(PIN_VIB, a->vib_active_low);
    log_msg("[보정] 평소 소음 측정 2초 — 조용히 있어 주세요");
    sleep_s(2);
    double base = -100;
    if (!mic_ok(mic) || !mic_baseline(mic, &base)) {
        log_msg("[보정] 마이크가 동작하지 않음 — --mic-device 확인");
        atomic_store(&g_stop, 1); mic_stop(mic); fflush(stdout); _exit(1);
    }
    log_msg("[보정] 평소 소음 %.1f dBFS → 안내 음성 재생하며 측정 (말하거나 치지 마세요)", base);
    knock_reset(knock);
    knock_set_verbose(knock, 1);
    Proc proc = play_async(path, a->speaker_device);
    size_t cap = 1024, n = 0;
    double *levels = malloc(cap * sizeof *levels);
    while (proc_running(&proc) && !g_sigint) {
        if (n == cap) levels = realloc(levels, (cap *= 2) * sizeof *levels);
        levels[n++] = mic_db(mic);
        sleep_s(0.05);
    }
    double t_end = mono();
    while (mono() - t_end < VOICE_TAIL) {           /* 잔향까지 */
        if (n == cap) levels = realloc(levels, (cap *= 2) * sizeof *levels);
        levels[n++] = mic_db(mic);
        sleep_s(0.05);
    }
    if (g_sigint) { proc_terminate(&proc); atomic_store(&g_stop, 1); mic_stop(mic); log_msg("[보정] 취소"); _exit(1); }
    size_t hold = (size_t)(LOUD_HOLD / 0.05);
    if (hold < 1) hold = 1;
    /* 0.2초 이상 '계속' 넘어야 인정되므로, 0.2초 구간의 최솟값 중 최대 = 오인정될 수 있는 최대 크기 */
    double sustained = -100, peak = -100;
    if (n) {
        size_t windows = n >= hold ? n - hold + 1 : 1;
        sustained = -1e9;
        for (size_t i = 0; i < windows; i++) {
            double mn = 1e9;
            for (size_t j = i; j < i + hold && j < n; j++) if (levels[j] < mn) mn = levels[j];
            if (mn > sustained) sustained = mn;
        }
        for (size_t i = 0; i < n; i++) if (levels[i] > peak) peak = levels[i];
    }
    free(levels);
    double thr_voice = fmax(MIC_DB, sustained + 6);
    int knocks = knock_count(knock);
    FILE *f = fopen(calib, "w");
    if (!f) {
        log_msg("[보정] %s 저장 실패: %s", calib, strerror(errno));
    } else {
        char date[32];
        time_t t = time(NULL);
        struct tm tm;
        localtime_r(&t, &tm);
        strftime(date, sizeof date, "%Y-%m-%d %H:%M", &tm);
        fprintf(f, "{\n  \"mic_db_voice\": %.1f,\n  \"speaker_sustained\": %.1f,\n  \"speaker_peak\": %.1f,\n"
                   "  \"baseline\": %.1f,\n  \"volume\": %d,\n  \"voice\": ",
                round(thr_voice * 10) / 10, round(sustained * 10) / 10, round(peak * 10) / 10,
                round(base * 10) / 10, a->volume);
        json_str(f, path);
        fprintf(f, ",\n  \"knocks_during_voice\": %d,\n  \"date\": \"%s\"\n}", knocks, date);
        fclose(f);
    }
    printf("\n");
    log_msg("[보정] 스피커 소리(마이크 기준): 지속 %.1f / 순간 최대 %.1f dBFS", sustained, peak);
    log_msg("[보정] 음성 재생 중 기준 → %.1f dBFS  (지속 크기 + 6dB) — %s 저장", thr_voice, calib);
    if (thr_voice > -10)
        log_msg("[보정][주의] 기준이 매우 높음 — 음성 중에는 비명이 묻힐 수 있음. "
                "마이크를 스피커에서 멀리 두거나 볼륨을 낮추세요 (음성 후 3초는 평소 기준으로 감지됨)");
    if (knocks)
        log_msg("[보정][주의] 음성 재생 중 진동센서가 노크 %d번 감지 — "
                "스피커 진동이 센서에 전달됨. 스피커와 센서를 떨어뜨리세요", knocks);
    atomic_store(&g_stop, 1); mic_stop(mic); fflush(stdout); _exit(0);
}

/* ---------------- 점검 모드 ----------------
 * 센서 점검: LCD 글자, 스피커, 그 뒤로 마이크 음량과 진동 감지를 계속 표시 */
void run_test(const Args *a)
{
    char err[256];
    if (lcd_open(&g_lcd, err, sizeof err)) {
        lcd_show(&g_lcd, "LCD TEST 123", "Hello piB!");
        log_msg("[LCD] 'LCD TEST 123 / Hello piB!' 표시 — 안 보이면 가변저항(명암) 조절");
    } else {
        log_msg("[LCD] 초기화 실패: %s", err);
    }
    make_beep(BEEP_WAV);
    set_speaker_volume(a->volume);
    log_msg("[스피커] 출력 장치: %s", a->speaker_device ? a->speaker_device : "기본 장치");
    if (access(a->voice, F_OK) == 0) {
        log_msg("[스피커] 안내 음성 재생: %s", a->voice);
        play(a->voice, a->speaker_device);
    } else {
        log_msg("[스피커] 안내 음성 파일 없음 (%s) — 대신 경고음 3번 재생", a->voice);
        play(BEEP_WAV, a->speaker_device);
    }
    mic_start(&g_mic, a->mic_device);
    Knock *knock = knock_open(PIN_VIB, a->vib_active_low);
    knock_set_verbose(knock, 1);
    log_msg("마이크 음량 / 진동 감지 표시 중 (Ctrl+C 종료) — 소리 지르기, 벽 두드리기를 해보세요");
    while (!g_sigint) {
        double db = mic_db(&g_mic);
        int nb = (int)((db + 60) / 2);
        if (nb < 0) nb = 0;
        if (nb > 60) nb = 60;
        char bar[64];
        memset(bar, '#', nb);
        bar[nb] = '\0';
        pthread_mutex_lock(&g_out);
        if (knock)
            printf("\r  마이크 %6.1f dBFS %-30s | 진동핀 %d | 펄스 %ld | 노크 %d  ", db, bar,
                   knock_level(knock), knock_total_pulses(knock), knock_count(knock));
        else
            printf("\r  마이크 %6.1f dBFS %-30s | 진동센서 없음  ", db, bar);
        fflush(stdout);
        pthread_mutex_unlock(&g_out);
        sleep_s(0.1);
    }
    printf("\n");
    atomic_store(&g_stop, 1);
    mic_stop(&g_mic);
    log_msg("종료");
    fflush(stdout);
    _exit(0);
}
