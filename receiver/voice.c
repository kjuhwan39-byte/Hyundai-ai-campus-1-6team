/* voice.c — 스피커 */
#include "common.h"
#include "config.h"
#include "voice.h"

#include <errno.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

static void put_le(FILE *f, uint32_t v, int bytes)
{
    for (int i = 0; i < bytes; i++) fputc((v >> (8 * i)) & 0xFF, f);
}

void make_beep(const char *path)
{
    const int rate = 44100, n = 3;
    const double freq = 1500, amp = 0.95;
    int non = (int)(rate * 0.2), noff = (int)(rate * 0.1), fade = (int)(rate * 0.01);
    int total = n * (non + noff);
    int16_t *pcm = calloc(total, sizeof *pcm);
    if (!pcm) return;
    int k = 0;
    for (int r = 0; r < n; r++) {
        for (int i = 0; i < non; i++) {
            double v = sin(2 * M_PI * freq * i / rate);
            if (i < fade) v *= (double)i / (fade - 1);                     /* 앞뒤 10ms 페이드 */
            if (i >= non - fade) v *= (double)(non - 1 - i) / (fade - 1);
            pcm[k++] = (int16_t)(v * amp * 32767);
        }
        k += noff;
    }
    FILE *f = fopen(path, "wb");
    if (!f) { free(pcm); log_msg("[스피커] 경고음 파일 생성 실패: %s", path); return; }
    uint32_t data = total * 2;
    fwrite("RIFF", 1, 4, f); put_le(f, 36 + data, 4); fwrite("WAVE", 1, 4, f);
    fwrite("fmt ", 1, 4, f); put_le(f, 16, 4); put_le(f, 1, 2); put_le(f, 1, 2);
    put_le(f, rate, 4); put_le(f, rate * 2, 4); put_le(f, 2, 2); put_le(f, 16, 2);
    fwrite("data", 1, 4, f); put_le(f, data, 4);
    for (int i = 0; i < total; i++) put_le(f, (uint16_t)pcm[i], 2);
    fclose(f);
    free(pcm);
}

/* USB 스피커가 꽂혀 있으면 이름으로 지정한 장치 문자열 반환 (card 번호가 바뀌어도 동작) */
char *speaker_device_default(void)
{
    static char dev[64];
    FILE *f = fopen("/proc/asound/cards", "r");
    if (!f) return NULL;
    char all[8192];
    size_t n = fread(all, 1, sizeof all - 1, f);
    fclose(f);
    all[n] = '\0';
    char *w = all;
    for (char *r = all; *r; r++) if (*r != ' ') *w++ = *r;
    *w = '\0';
    if (!strstr(all, "[" SPEAKER_CARD)) return NULL;
    snprintf(dev, sizeof dev, "plughw:CARD=%s,DEV=0", SPEAKER_CARD);
    return dev;
}

/* amixer로 USB 스피커 하드웨어 볼륨 설정 (조절 항목 이름이 PCM/Speaker 등 달라도 자동으로 찾음) */
void set_speaker_volume(int percent)
{
    char out[4096];
    char *argv1[] = {"amixer", "-c", SPEAKER_CARD, "scontrols", NULL};
    if (run_capture(argv1, out, sizeof out, 3) < 0) {
        log_msg("[스피커] 볼륨 설정 실패: amixer 실행 불가 (%s)", strerror(errno));
        return;
    }
    char names[16][64], joined[1100] = "";
    int cnt = 0;
    for (char *p = out; (p = strchr(p, '\'')) && cnt < 16;) {
        char *q = strchr(p + 1, '\'');
        if (!q) break;
        snprintf(names[cnt], sizeof names[cnt], "%.*s", (int)(q - p - 1), p + 1);
        cnt++;
        p = q + 1;
    }
    if (!cnt) {
        log_msg("[스피커] 볼륨 조절 항목을 찾지 못함 (card %s)", SPEAKER_CARD);
        return;
    }
    char pct[16];
    snprintf(pct, sizeof pct, "%d%%", percent);
    for (int i = 0; i < cnt; i++) {
        char *argv2[] = {"amixer", "-q", "-c", SPEAKER_CARD, "sset", names[i], pct, NULL};
        run_capture(argv2, NULL, 0, 3);
        if (i) strcat(joined, ", ");
        strcat(joined, names[i]);
    }
    log_msg("[스피커] 볼륨 %d%% 설정 (%s)", percent, joined);
}

Proc play_async(const char *path, const char *device)
{
    Proc p = {-1, 1};
    char *argv[6];
    int i = 0;
    argv[i++] = "aplay";
    argv[i++] = "-q";
    if (device) { argv[i++] = "-D"; argv[i++] = (char *)device; }
    argv[i++] = (char *)path;
    argv[i] = NULL;
    pid_t pid = spawn_task(argv, -1, -1, 0, TASK_APLAY);   /* orchestrator(CPU 1 · FIFO)가 띄우므로 CPU 0 · 일반으로 직접 지정 */
    if (pid < 0) {
        log_msg("[스피커] 재생 실패: aplay 실행 불가 (%s)", strerror(errno));
        return p;
    }
    p.pid = pid;
    p.done = 0;
    return p;
}

void play(const char *path, const char *device)
{
    Proc p = play_async(path, device);
    double t0 = mono();
    while (proc_running(&p)) {
        if (mono() - t0 > 10) { proc_terminate(&p); log_msg("[스피커] 재생 실패: 시간 초과"); break; }
        sleep_s(0.05);
    }
}

Proc voice_start_request(const char *voice_file, const char *device)
{
    if (access(voice_file, F_OK) == 0) {
        log_msg("위험 의심 신호 수신 → 안내 음성 + 감지 시작");
        return play_async(voice_file, device);
    }
    log_msg("위험 의심 신호 수신 → 안내 음성 파일 없음(%s), 경고음 + 감지 시작", voice_file);
    return play_async(BEEP_WAV, device);
}