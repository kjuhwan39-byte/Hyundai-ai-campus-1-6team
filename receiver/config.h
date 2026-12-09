/*
 * config.h — piB 설정값 모음 (핀 번호, 기준값, 명령행 옵션 구조체)
 * 값을 바꿀 때는 이 파일만 고치면 됨
 */
#ifndef PIB_CONFIG_H
#define PIB_CONFIG_H

/* ---------------- 배선 (BCM GPIO 번호) ---------------- */
#define PIN_VIB     16              /* SW-420 DO (BCM GPIO 16 = 물리 핀 36) */
#define PIN_LCD_RS  17
#define PIN_LCD_E   27
#define PIN_LCD_D4  22
#define PIN_LCD_D5  23
#define PIN_LCD_D6  24
#define PIN_LCD_D7  25              /* LCD RW 핀은 GND에 연결 */

/* ---------------- receiver (piA → piB UDP) ---------------- */
#define UDP_PORT 5005
#define UDP_LINK_TIMEOUT 1.0        /* 이 시간 동안 piA 신호('0'/'1')가 없으면 끊김으로 봄 */

/* ---------------- serial_bridge (piB → ESP32 시리얼) ---------------- */
#define ESP_ACK_TIMEOUT 1.0         /* w/e 전송 후 ESP32 응답을 기다리는 시간(초) */
#define ESP_ACK_TRIES 3             /* 응답이 없을 때 전송 횟수 (처음 포함) */
#define ESP_RECONNECT_WAIT 5.0      /* w/e 를 보낼 때 USB가 끊겨 있으면 재연결을 기다리는 최대 시간(초) */
#define ESP_WRITE_TIMEOUT 0.5       /* 한 줄 쓰기 제한 시간(초) */
#define ESP_QUEUE_CAP 16            /* 명령 큐 크기 */
/* ESP32 응답 문장 (대소문자 무시, 줄 안에 포함되면 인정) — firmware/elevator.ino 의 출력 문장과 맞출 것 */
#define ESP_ACK_EMERGENCY     "emergency triggered"   /* w 처리됨 — triggerEmergency() 출력 "EMERGENCY triggered" */
#define ESP_ACK_EMERGENCY_DUP "already emergency"     /* w 중복 ("# already emergency", 이미 비상) — 비상 상태라는 뜻이므로 성공으로 봄 */
#define ESP_ACK_RELEASE       "emergency released"    /* e 처리됨 — releaseEmergency() 성공 시에만 출력.
                                                         "release" 로 줄이면 "# EMERGENCY locked (e to release)" 에도 맞아 버림 */

/* ---------------- orchestrator (확인 단계) ---------------- */
#define CONFIRM_WINDOW 3.0          /* 안내 음성이 끝난 뒤 추가로 기다리는 시간(초) */
#define KNOCKS_NEEDED 2             /* 필요한 진동 횟수 */
#define LOUD_HOLD 0.2               /* 큰 소리가 이 시간 이상 이어져야 인정 */
#define VOICE_TAIL 0.2              /* 음성이 끝난 직후 잔향 구간(초) */

/* ---------------- 관리자 단계 (확인 신호가 없어도 위험이 이어지면 관리실에 알림) ---------------- */
#define PERSIST_SEC 2.0             /* 확인 시간이 끝난 시점에 piA 위험("1")이 이만큼 이상 이어지고 있으면 관리자 단계(MANAGER)로 (확인 시간 자체가 3초 이상이라 사실상 "끝까지 1 이면") */
#define MANAGER_CLEAR_SEC 2.0       /* 관리자 단계에서 piA가 이만큼 계속 "0" 이면 오탐으로 보고 평상시 복귀 */
#define MANAGER_STOP_SEC 20.0       /* 관리자 단계에서 이 시간이 지나도 위험이 이어지면 자동 비상정지 */
#define MANAGER_COOLDOWN 60.0       /* 관리자가 오탐 해제한 뒤 이 시간 동안은 새 위험 신호를 무시 */

/* ---------------- 관리자 웹 화면 연결 (같은 기기 안 UDP, pi_b/admin_web.py --bridge 와 같은 값) ---------------- */
#define ADMIN_WEB_PORT 5006         /* piB(C) → 웹 서버: 상태 · 기록 */
#define ADMIN_CMD_PORT 5007         /* 웹 서버 → piB(C): STOP_APPROVE / DISMISS / RESET (127.0.0.1 에서만 받음) */

/* ---------------- knock (노크 디바운스, --test 로 튜닝) ---------------- */
#define KNOCK_GAP 0.12              /* 이 시간 동안 펄스가 없으면 노크 1번이 끝난 것으로 봄 */
#define KNOCK_MIN_PULSES 1          /* 한 노크에 필요한 최소 펄스 수 */
#define KNOCK_MAX_LEN 1.5           /* 떨림이 이보다 길면 지속 진동(모터 등)으로 무시 */
#define KNOCK_MIN_INTERVAL 0.15     /* 노크 사이 최소 간격 */
#define KNOCK_PAIR_WINDOW 4.0       /* 두 번의 노크가 이 시간 안에 있어야 '두 번 침'으로 인정 */

/* ---------------- audio (마이크) ---------------- */
#define MIC_DB (-43.0)              /* 큰 소리 기준(dBFS) — 음성이 안 나올 때 */
#define MIC_DB_VOICE_DEFAULT (-20.0)/* 안내 음성이 나오는 동안의 기준 (--calibrate 로 보정 가능) */
#define MIC_PERIOD_US 50000         /* arecord 전달 주기(µs) — 블록(50ms)과 맞춤. 0 이면 arecord 기본값(보통 약 125ms 단위로 몰아서 옴) */

/* ---------------- voice (스피커) ---------------- */
#define BEEP_WAV "/tmp/piB_beep.wav"
#define SPEAKER_CARD "UACDemoV10"   /* USB 스피커 이름 (aplay -l 의 card 이름) */
#define SPEAKER_VOLUME 80           /* 스피커 볼륨(%) — 높이면 USB 전원 부족으로 ESP32까지 끊길 수 있음 */

/* ---------------- 로그 (비동기 출력) ---------------- */
#define LOG_SLOTS 256               /* 로그 큐 칸 수 — 가장 바쁜 순간에 몰리는 줄 수보다 넉넉하게 */
#define LOG_LINE 1024               /* 한 줄 최대 바이트 (넘으면 잘림). 큐 전체 = 256 × 1KB = 256KB */
#define LOG_BATCH 65536             /* 로그 스레드가 한 번에 모아서 내보내는 크기 */
                                    /* 로그 스레드의 코어 · 우선순위는 아래 작업 표(TASK_LOG)에서 정함 */

/* ---------------- 작업 배치 (개선 ⑧ 우선순위 + ⑨ CPU 코어 분리) ----------------
 * 리눅스 스케줄러는 코어마다 따로 줄을 세움 → 우선순위는 "같은 코어 안"에서만 경쟁
 * 그래서 어디서 돌지(코어)와 누가 먼저 돌지(우선순위)를 이 표 하나에서 같이 정함
 *   rt   : SCHED_FIFO 실시간 우선순위 (1~99, 클수록 먼저). 0 = 일반 스케줄링(SCHED_OTHER)
 *          짧게 깨어났다 바로 잠드는 이벤트 기반 스레드(개선 ④)에만 줄 것.
 *          커널 인터럽트 처리 스레드(50 근처)보다 낮게 → USB(ESP32 · 마이크 · 스피커) 처리를 밀어내지 않음
 *   nice : 일반 스케줄링일 때의 양보 정도 (-20 ~ 19, 작을수록 먼저)
 *   FIFO 와 음수 nice 는 root 또는 CAP_SYS_NICE 권한 필요 — 없으면 경고만 남기고 일반 스케줄링으로 동작
 * 코어 번호는 빌드 옵션으로도 바꿀 수 있음 (예: 코어가 2개인 PC에서 시험할 때 -DCORE_MIC=1 -DCORE_KNOCK=1) */
#ifndef CORE_SYS
#define CORE_SYS   0                /* OS · 인터럽트(USB · Wi-Fi · GPIO, 기본으로 CPU 0에서 처리) + 느긋한 작업 */
#endif
#ifndef CORE_CTRL
#define CORE_CTRL  1                /* 판단 · 통신 */
#endif
#ifndef CORE_MIC
#define CORE_MIC   2                /* 마이크 */
#endif
#ifndef CORE_KNOCK
#define CORE_KNOCK 3                /* 진동 센서 (단독) */
#endif

enum { TASK_ORCH, TASK_ESP_TX, TASK_ESP_RX, TASK_UDP, TASK_KNOCK, TASK_MIC, TASK_ARECORD, TASK_APLAY,
       TASK_LCD, TASK_KEYBOARD, TASK_LOG, TASK_ADMIN, TASK_COUNT };
#define TASK_NONE (-1)              /* 배치하지 않음 (만든 스레드의 설정을 물려받음) */

typedef struct {
    const char *name;               /* 스레드 이름 (top -H, ps -L 에 보임, 15자 이내) */
    int cpu, rt, nice;
} TaskConf;

/* 순위는 ① 안전 영향 → ② 허용 지연(잃는가, 늦을 뿐인가) → ③ 실행 형태(짧게 깨어나는가) 순으로 판단 */
static const TaskConf TASKS[TASK_COUNT] __attribute__((unused)) = {
    /*                  이름            코어         rt   nice      순위 · 이유 */
    [TASK_ESP_TX]   = {"piB-esp-tx",   CORE_CTRL,  40,    0},   /* 1  w/e 전송 — 엘리베이터를 실제로 멈추는 마지막 단계 */
    [TASK_KNOCK]    = {"piB-knock",    CORE_KNOCK, 35,    0},   /* 2  늦게 읽으면 커널 엣지 버퍼(라인당 16개)가 넘쳐 노크를 놓침 */
    [TASK_ORCH]     = {"piB_main",     CORE_CTRL,  30,    0},   /* 3  모든 판단 · 상태 전이 (main 스레드 — 프로세스 이름이라 바꾸지 않음) */
    [TASK_MIC]      = {"piB-mic",      CORE_MIC,   25,    0},   /* 4  PCM 시간 기준 판정(⑤) — 늦어도 정확, 인정만 늦어짐 */
    [TASK_ESP_RX]   = {"piB-esp-rx",   CORE_CTRL,  20,    0},   /* 5  ACK · 층 수신 — 커널 시리얼 버퍼가 있어 잃지 않음 */
    [TASK_UDP]      = {"piB-udp",      CORE_CTRL,  15,    0},   /* 6  piA 신호 — 0.1초마다 다시 옴 */
    [TASK_ARECORD]  = {"arecord",      CORE_MIC,    0,  -10},   /* 7  ALSA 버퍼(약 0.5초)를 넘기면 녹음이 끊김 */
    [TASK_APLAY]    = {"aplay",        CORE_SYS,    0,   -5},   /* 8  안내 음성이 끊기면 사람이 알아듣지 못함 */
    [TASK_LCD]      = {"piB-lcd",      CORE_SYS,    0,    0},   /* 9  한 화면 0.1초 — 실시간에 부적합, 비상 중엔 1초마다 다시 그림 */
    [TASK_KEYBOARD] = {"piB-keyboard", CORE_SYS,    0,    5},   /* 10 사람 입력 */
    [TASK_LOG]      = {"piB-log",      CORE_SYS,    0,   10},   /* 11 ⑦ 덕분에 늦어도 다른 작업에 영향 없음 */
    [TASK_ADMIN]    = {"piB-admin",    CORE_SYS,    0,    5},   /* 12 웹 화면 연결 — 늦어도 판단에 영향 없음 */
};

/* ---------------- 명령행 옵션 ---------------- */
typedef struct {
    int port;
    const char *esp_port;
    int no_esp;
    const char *mic_device;
    const char *speaker_device;
    int volume;
    const char *voice;
    int has_mic_db;
    double mic_db;
    int has_mic_db_voice;
    double mic_db_voice;
    int calibrate, mic_auto, vib_active_low, test;
    int sync_log;               /* --sync-log: 로그를 예전처럼 바로 출력 (디버깅 · 비교용) */
    int no_rt;                  /* --no-rt: 코어 고정 · 우선순위 설정을 끔 (전후 비교용) */
} Args;

#endif