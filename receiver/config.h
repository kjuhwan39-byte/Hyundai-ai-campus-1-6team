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
/* ESP32 응답 문장 (대소문자 무시, 줄 안에 포함되면 인정) — elevator.ino 의 출력 문장과 맞출 것 */
#define ESP_ACK_EMERGENCY     "emergency triggered"   /* w 처리됨 */
#define ESP_ACK_EMERGENCY_DUP "already emergency"     /* w 중복 (이미 비상) — 비상 상태라는 뜻이므로 성공으로 봄 */
#define ESP_ACK_RELEASE       "released"              /* e 처리됨 — ※ 펌웨어 releaseEmergency() 출력 문장 확인 필요.
                                                         "release" 로 하면 "# EMERGENCY locked (e to release)" 에도 맞아 버림 */

/* ---------------- orchestrator (확인 단계) ---------------- */
#define CONFIRM_WINDOW 3.0          /* 안내 음성이 끝난 뒤 추가로 기다리는 시간(초) */
#define KNOCKS_NEEDED 2             /* 필요한 진동 횟수 */
#define LOUD_HOLD 0.2               /* 큰 소리가 이 시간 이상 이어져야 인정 */
#define VOICE_TAIL 0.2              /* 음성이 끝난 직후 잔향 구간(초) */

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
#define LOG_CPU (-1)                /* 로그 스레드를 고정할 CPU 번호. -1 = 고정 안 함
                                       (개선 ⑨ CPU 코어 분리를 적용하면 0 = CORE_SYS 로 바꿀 것) */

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
} Args;

#endif