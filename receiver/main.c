/*
 * piB 통합 프로그램 (C, 모듈 분리 버전) — 엘리베이터 안전감지
 *
 * 파일 구성 (설계도의 Pi B 블록과 1:1):
 *   receiver.c       piA yes/no(UDP "0"/"1") 수신 · 끊김 감시
 *   knock.c          진동 센서 · 4초 안 2회
 *   audio.c          마이크 · 비명(큰 소리) 판정
 *   orchestrator.c   상태 머신 (의심 → 확인 → 신고)
 *   voice.c          스피커 · 확인 요청 안내
 *   reporter.c       LCD · "N층 DANGER" 표시
 *   serial_bridge.c  ESP32 명령 ↔ 현재 층 · 응답 확인 (펌웨어: firmware/elevator.ino)
 *   ---
 *   common.c / gpio.c  공통 도구, GPIO
 *   tools.c          --calibrate, --test 모드
 *   main.c           명령행 옵션 처리 후 시작 (이 파일)
 *
 * 빌드 (라즈베리파이에서):  make        (또는)
 *   gcc -O2 -Wall -D_GNU_SOURCE -o piB_main *.c -lpthread -lm
 *
 * 사용법:
 *   ./piB_main                 # 실행
 *   ./piB_main --calibrate     # 처음 한 번: 안내 음성 중 마이크 기준 자동 측정/저장
 *   ./piB_main --test          # 센서 점검 모드 (LCD, 스피커, 마이크 음량, 진동 감지)
 *   ./piB_main --no-esp        # ESP32 없이 실행 (흐름만 테스트)
 *   ./piB_main --mic-device plughw:2,0 --esp-port /dev/ttyUSB1   # 장치 직접 지정
 *   ./piB_main --sync-log      # 로그를 예전처럼 바로 출력 (디버깅 · 비동기와 비교용)
 *   ./piB_main --no-rt         # 코어 고정 · 우선순위를 끄고 실행 (전후 비교용)
 *   실시간 우선순위는 root 또는 CAP_SYS_NICE 권한 필요:  sudo setcap cap_sys_nice+ep piB_main  (빌드할 때마다 다시)
 */
#include "common.h"
#include "config.h"
#include "audio.h"
#include "orchestrator.h"
#include "tools.h"
#include "voice.h"

#include <getopt.h>
#include <limits.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

static void on_signal(int sig) { (void)sig; g_sigint = 1; wake_from_signal(); }   /* 기다리던 orchestrator 를 바로 깨움 */

static void usage(const char *prog)
{
    printf("사용법: %s [옵션]\n"
           "  --port N             piA 신호 수신 UDP 포트 (기본 %d)\n"
           "  --esp-port PATH      ESP32 시리얼 포트 (기본: 자동 탐색)\n"
           "  --no-esp             ESP32 없이 실행\n"
           "  --mic-device DEV     arecord 장치 (기본: 첫 번째 녹음 장치 자동 선택, 예: plughw:2,0)\n"
           "  --speaker-device DEV aplay 장치 (기본: USB 스피커 %s 자동 선택)\n"
           "  --volume N           스피커 볼륨(%%) (기본 %d)\n"
           "  --voice FILE         위험 의심 시 재생할 안내 음성 wav 파일 (기본 voice_ko.wav)\n"
           "  --mic-db X           큰 소리 기준(dBFS) (기본 %.1f)\n"
           "  --mic-db-voice X     안내 음성 재생 중 큰 소리 기준(dBFS) (기본: mic_calib.json 보정값 또는 %.0f)\n"
           "  --calibrate          안내 음성을 재생하며 스피커 소리 크기를 측정해 '음성 중 기준'을 저장\n"
           "  --mic-auto           고정 기준 대신 평소 소음+20dB(최소 -35)로 자동 설정\n"
           "  --vib-active-low     진동 시 DO가 LOW가 되는 모듈이면 사용\n"
           "  --test               센서 점검 모드\n"
           "  --sync-log           로그를 로그 스레드 없이 바로 출력 (디버깅 · 비교용, 기본: 비동기 출력)\n"
           "  --no-rt              코어 고정 · 우선순위 설정을 끔 (전후 비교용, 기본: config.h 작업 표대로 배치)\n",
           prog, UDP_PORT, SPEAKER_CARD, SPEAKER_VOLUME, MIC_DB, MIC_DB_VOICE_DEFAULT);
}

int main(int argc, char **argv)
{
    setvbuf(stdout, NULL, _IOLBF, 0);
    struct sigaction sa;
    memset(&sa, 0, sizeof sa);
    sa.sa_handler = on_signal;
    sa.sa_flags = SA_RESTART;
    sigaction(SIGINT, &sa, NULL);
    sigaction(SIGTERM, &sa, NULL);
    signal(SIGPIPE, SIG_IGN);

    /* mic_calib.json 은 실행 파일과 같은 폴더 */
    char exe[PATH_MAX], calib[PATH_MAX + 32];
    ssize_t n = readlink("/proc/self/exe", exe, sizeof exe - 1);
    if (n > 0) {
        exe[n] = '\0';
        char *slash = strrchr(exe, '/');
        if (slash) *slash = '\0';
        snprintf(calib, sizeof calib, "%s/mic_calib.json", exe);
        audio_set_calib_path(calib);
    }

    Args args;
    memset(&args, 0, sizeof args);
    Args *a = &args;
    a->port = UDP_PORT;
    a->volume = SPEAKER_VOLUME;
    a->voice = "voice_ko.wav";
    a->has_mic_db = 1;
    a->mic_db = MIC_DB;
    int mic_given = 0, spk_given = 0;

    enum { O_PORT = 1000, O_ESP, O_NOESP, O_MIC, O_SPK, O_VOL, O_VOICE, O_MICDB, O_MICDBV,
           O_CAL, O_AUTO, O_VIBLOW, O_TEST, O_SYNCLOG, O_NORT };
    static struct option opts[] = {
        {"port", required_argument, 0, O_PORT},
        {"esp-port", required_argument, 0, O_ESP},
        {"no-esp", no_argument, 0, O_NOESP},
        {"mic-device", required_argument, 0, O_MIC},
        {"speaker-device", required_argument, 0, O_SPK},
        {"volume", required_argument, 0, O_VOL},
        {"voice", required_argument, 0, O_VOICE},
        {"mic-db", required_argument, 0, O_MICDB},
        {"mic-db-voice", required_argument, 0, O_MICDBV},
        {"calibrate", no_argument, 0, O_CAL},
        {"mic-auto", no_argument, 0, O_AUTO},
        {"vib-active-low", no_argument, 0, O_VIBLOW},
        {"test", no_argument, 0, O_TEST},
        {"sync-log", no_argument, 0, O_SYNCLOG},
        {"no-rt", no_argument, 0, O_NORT},
        {"help", no_argument, 0, 'h'},
        {0, 0, 0, 0}};
    int c;
    while ((c = getopt_long(argc, argv, "h", opts, NULL)) != -1) {
        switch (c) {
        case O_PORT:   a->port = atoi(optarg); break;
        case O_ESP:    a->esp_port = optarg; break;
        case O_NOESP:  a->no_esp = 1; break;
        case O_MIC:    a->mic_device = optarg; mic_given = 1; break;
        case O_SPK:    a->speaker_device = optarg; spk_given = 1; break;
        case O_VOL:    a->volume = atoi(optarg); break;
        case O_VOICE:  a->voice = optarg; break;
        case O_MICDB:  a->mic_db = atof(optarg); a->has_mic_db = 1; break;
        case O_MICDBV: a->mic_db_voice = atof(optarg); a->has_mic_db_voice = 1; break;
        case O_CAL:    a->calibrate = 1; break;
        case O_AUTO:   a->mic_auto = 1; break;
        case O_VIBLOW: a->vib_active_low = 1; break;
        case O_TEST:   a->test = 1; break;
        case O_SYNCLOG: a->sync_log = 1; break;
        case O_NORT:   a->no_rt = 1; break;
        case 'h':      usage(argv[0]); return 0;
        default:       usage(argv[0]); return 2;
        }
    }
    if (!mic_given) a->mic_device = mic_device_default();
    if (!spk_given) a->speaker_device = speaker_device_default();
    if (a->mic_auto) a->has_mic_db = 0;

    /* 순서가 중요:
     *   ① task_init      — 쓸 수 있는 코어를 main 을 고정하기 "전"에 읽어 둠
     *   ② log_start      — 로그 스레드가 시작하며 스스로 CPU 0 · nice 10 으로 배치
     *   ③ main 스레드 배치 — orchestrator(판단)가 도는 스레드 → CPU 1 · FIFO 30 */
    task_init(!a->no_rt);
    log_start(a->sync_log);     /* 이후 로그는 로그 스레드가 출력 (각 모드는 _exit 전에 log_flush 로 큐를 비움) */
    task_apply_self(TASK_ORCH);

    if (a->calibrate) run_calibrate(a);
    else if (a->test) run_test(a);
    else { orch_init(a); orch_run(); }
    return 0;
}