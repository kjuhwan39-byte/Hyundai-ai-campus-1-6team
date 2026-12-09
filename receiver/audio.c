/* audio.c — 마이크 */
#include "common.h"
#include "config.h"
#include "audio.h"

#include <ctype.h>
#include <errno.h>
#include <fcntl.h>
#include <limits.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#define MIC_BLOCK MIC_BLOCK_SAMPLES   /* 16000Hz × 0.05초 (= MIC_BLOCK_SEC) */

static char g_calib_file[PATH_MAX + 32] = "mic_calib.json";

void audio_set_calib_path(const char *path) { snprintf(g_calib_file, sizeof g_calib_file, "%s", path); }
const char *audio_calib_path(void) { return g_calib_file; }

double mic_db(Mic *mc)
{
    pthread_mutex_lock(&mc->m);
    double v = mc->db;
    pthread_mutex_unlock(&mc->m);
    return v;
}

int mic_baseline(Mic *mc, double *out)
{
    pthread_mutex_lock(&mc->m);
    int has = mc->has_baseline;
    if (has) *out = mc->baseline;
    pthread_mutex_unlock(&mc->m);
    return has;
}

int mic_ok(Mic *mc) { return atomic_load(&mc->ok); }

unsigned long mic_latest_seq(Mic *mc)
{
    pthread_mutex_lock(&mc->m);
    unsigned long s = mc->seq;
    pthread_mutex_unlock(&mc->m);
    return s;
}

int mic_next_block(Mic *mc, unsigned long after_seq, MicBlock *out, double timeout)
{
    struct timespec dl = deadline_after(timeout);
    pthread_mutex_lock(&mc->m);
    while (mc->seq <= after_seq && !stopping())
        if (pthread_cond_timedwait(&mc->c, &mc->m, &dl) == ETIMEDOUT) break;
    int got = mc->seq > after_seq;
    if (got) {
        unsigned long want = after_seq + 1;
        if (mc->seq - want >= MIC_RING) want = mc->seq - MIC_RING + 1;   /* 너무 늦게 읽어 덮어써짐 → 남은 것 중 가장 오래된 것 */
        *out = mc->ring[want % MIC_RING];
    }
    pthread_mutex_unlock(&mc->m);
    return got;
}

double mic_take_max_gap(Mic *mc)
{
    pthread_mutex_lock(&mc->m);
    double g = mc->gap_max;
    mc->gap_max = 0;
    pthread_mutex_unlock(&mc->m);
    return g;
}
void mic_track_baseline(Mic *mc, int on) { atomic_store(&mc->track_baseline, on); }

void mic_watch_loud(Mic *mc, double thr, int hold_blocks, mic_loud_cb cb)
{
    pthread_mutex_lock(&mc->m);
    mc->loud_thr = thr;
    mc->loud_hold = hold_blocks < 1 ? 1 : hold_blocks;
    mc->loud_run = 0;
    mc->loud_fired = 0;
    mc->loud_cb = cb;
    mc->loud_watch = 1;
    pthread_mutex_unlock(&mc->m);
}

void mic_set_loud_threshold(Mic *mc, double thr)
{
    pthread_mutex_lock(&mc->m);
    mc->loud_thr = thr;                 /* 이어지던 연속 횟수는 유지 (다음 블록부터 새 기준으로 비교) */
    pthread_mutex_unlock(&mc->m);
}

void mic_unwatch_loud(Mic *mc)
{
    pthread_mutex_lock(&mc->m);
    mc->loud_watch = 0;
    mc->loud_cb = NULL;
    pthread_mutex_unlock(&mc->m);
}

static void *mic_loop(void *arg)
{
    Mic *mc = arg;
    unsigned char buf[MIC_BLOCK * 2];
    while (!stopping()) {
        size_t got = 0;
        while (got < sizeof buf) {
            ssize_t n = read(mc->out_fd, buf + got, sizeof buf - got);
            if (n < 0 && errno == EINTR) continue;
            if (n <= 0) break;
            got += n;
        }
        if (got < sizeof buf) {
            if (stopping()) return NULL;
            char err[1024];
            ssize_t n = read(mc->err_fd, err, sizeof err - 1);
            err[n > 0 ? n : 0] = '\0';
            char *e = strip(err);
            log_msg("[마이크] 녹음 중단 — %s", *e ? e : "장치 확인 필요 (arecord -l)");
            atomic_store(&mc->ok, 0);
            return NULL;
        }
        atomic_store(&mc->ok, 1);
        double sum = 0;
        for (int i = 0; i < MIC_BLOCK; i++) {
            int16_t s = (int16_t)(buf[2 * i] | (buf[2 * i + 1] << 8));
            sum += (double)s * s;
        }
        double rms = sqrt(sum / MIC_BLOCK) + 1e-9;
        double db = 20 * log10(rms / 32768);
        double t = mono();
        mic_loud_cb fire = NULL;
        double fire_thr = 0;
        pthread_mutex_lock(&mc->m);
        mc->db = db;
        if (mc->seq) {                               /* 도착 간격 기록 (점검용) */
            double gap = t - mc->ring[mc->seq % MIC_RING].t;
            if (gap > mc->gap_max) mc->gap_max = gap;
        }
        mc->seq++;                                   /* 블록 번호 + 도착 시각 */
        mc->ring[mc->seq % MIC_RING] = (MicBlock){mc->seq, t, db};
        pthread_cond_broadcast(&mc->c);
        if (atomic_load(&mc->track_baseline)) {     /* 평상시 주변 소음 수준 기억 */
            mc->baseline = mc->has_baseline ? 0.98 * mc->baseline + 0.02 * db : db;
            mc->has_baseline = 1;
        }
        if (mc->loud_watch && !mc->loud_fired) {    /* 큰 소리 감시: PCM 블록(50ms) 단위로 연속 횟수를 셈 — 도착 시각과 무관 */
            if (db > mc->loud_thr) {
                if (++mc->loud_run >= mc->loud_hold) {
                    mc->loud_fired = 1;              /* 한 번만 알림 */
                    fire = mc->loud_cb;
                    fire_thr = mc->loud_thr;
                }
            } else {
                mc->loud_run = 0;
            }
        }
        pthread_mutex_unlock(&mc->m);
        if (fire) fire(db, fire_thr);               /* 잠금 밖에서 알림 */
    }
    return NULL;
}

void mic_start(Mic *mc, const char *device)
{
    mutex_init_pi(&mc->m);                       /* 마이크 스레드(FIFO 25) ↔ orchestrator · 보정 모드 */
    cond_init_mono(&mc->c);
    mc->seq = 0;
    mc->gap_max = 0;
    mc->db = -100.0;
    mc->has_baseline = 0;
    mc->pid = -1;
    atomic_store(&mc->ok, 0);
    atomic_store(&mc->track_baseline, 1);
    mc->loud_watch = mc->loud_run = mc->loud_hold = mc->loud_fired = 0;
    mc->loud_thr = 0;
    mc->loud_cb = NULL;
    int po[2], pe[2];
    if (pipe2(po, O_CLOEXEC) < 0 || pipe2(pe, O_CLOEXEC) < 0) {
        log_msg("[마이크] 파이프 생성 실패");
        return;
    }
    char rate[16], period[24];
    snprintf(rate, sizeof rate, "%d", MIC_RATE);
    snprintf(period, sizeof period, "--period-time=%d", MIC_PERIOD_US);
    char *argv[14];
    int i = 0;
    argv[i++] = "arecord"; argv[i++] = "-q"; argv[i++] = "-f"; argv[i++] = "S16_LE";
    argv[i++] = "-c"; argv[i++] = "1"; argv[i++] = "-r"; argv[i++] = rate;
    argv[i++] = "-t"; argv[i++] = "raw";
    if (MIC_PERIOD_US > 0) argv[i++] = period;   /* 블록(50ms) 단위로 바로바로 받기 — 지원 안 되면 가장 가까운 값으로 설정됨 */
    if (device) { argv[i++] = "-D"; argv[i++] = (char *)device; }
    argv[i] = NULL;
    pid_t pid = spawn_task(argv, po[1], pe[1], 1, TASK_ARECORD);   /* main 스레드(CPU 1)가 띄우므로 CPU 2 를 직접 지정 */
    close(po[1]);
    close(pe[1]);
    if (pid < 0) {
        close(po[0]);
        close(pe[0]);
        log_msg("[마이크] arecord 없음 — sudo apt install alsa-utils");
        return;
    }
    mc->pid = pid;
    mc->out_fd = po[0];
    mc->err_fd = pe[0];
    log_msg("[마이크] 장치: %s", device ? device : "기본 장치");
    start_task(mic_loop, mc, TASK_MIC);
}

void mic_stop(Mic *mc)
{
    if (mc->pid > 0) kill(mc->pid, SIGTERM);
}

char *mic_device_default(void)
{
    static char dev[32];
    char out[8192];
    char *argv[] = {"arecord", "-l", NULL};
    if (run_capture(argv, out, sizeof out, 3) < 0) return NULL;
    for (char *line = strtok(out, "\n"); line; line = strtok(NULL, "\n")) {
        int card;
        if (strncmp(line, "card ", 5) != 0 || sscanf(line + 5, "%d:", &card) != 1) continue;
        if (strstr(line, SPEAKER_CARD)) continue;
        for (char *p = strstr(line, "device "); p; p = strstr(p + 1, "device ")) {
            int devn;
            if (isdigit((unsigned char)p[7]) && sscanf(p + 7, "%d", &devn) == 1) {
                snprintf(dev, sizeof dev, "plughw:%d,%d", card, devn);
                return dev;
            }
        }
    }
    return NULL;
}

double load_mic_db_voice(void)
{
    FILE *f = fopen(g_calib_file, "r");
    if (f) {
        char buf[4096];
        size_t n = fread(buf, 1, sizeof buf - 1, f);
        fclose(f);
        buf[n] = '\0';
        char *p = strstr(buf, "\"mic_db_voice\"");
        if (p && (p = strchr(p, ':'))) {
            char *end;
            double v = strtod(p + 1, &end);
            if (end != p + 1) {
                char *base = strrchr(g_calib_file, '/');
                log_msg("[마이크] 음성 재생 중 기준 %.1f dBFS (보정값 %s)", v, base ? base + 1 : g_calib_file);
                return v;
            }
        }
    }
    log_msg("[마이크] 음성 재생 중 기준 %.1f dBFS (기본값 — './piB_main --calibrate' 로 한 번 보정 권장)",
            MIC_DB_VOICE_DEFAULT);
    return MIC_DB_VOICE_DEFAULT;
}