# Anomaly detection in Elevator — H/W

엘리베이터 안의 위험 상황을 감지하면 탑승자에게 확인을 받은 뒤, 가장 가까운 층에 비상 정지시키는 시스템의 하드웨어 파트입니다.
라즈베리파이 4 두 대(Pi A, Pi B)와 ESP32 헥사보드로 구성됩니다.

> 이 문서는 `hw_main` 브랜치 코드 기준으로 작성했습니다.

## 시스템 구성

![H/W 시스템 아키텍처](docs/elevator_two_pi_flow.png)

> 그림의 일부 표기는 이전 설계 기준입니다. 실제 코드는 노크 판정이 **4초 안 2회**, LCD 표시가 **`3F DANGER!`** 이고, ESP32 펌웨어는 이 저장소에 없습니다.

| 장치 | 연결 H/W | 역할 | 코드 |
|---|---|---|---|
| Pi A (비전) | 카메라 모듈 3 | 위험 여부(`0`/`1`)를 UDP로 Pi B에 전송 | `sender/sender.c` (현재는 키보드로 신호를 보내는 시험용) |
| Pi B (센서 + 제어) | 진동 센서(SW-420), 마이크, USB 스피커, 16x2 LCD, 헥사보드(USB) | 센서 수집, 상태 머신으로 최종 판단, 안내 음성, LCD 표시, ESP32 명령 | `receiver/` (`piB_main`) |
| 헥사보드(ESP32) + 모형 | DC 모터, 서보 모터, NeoPixel, 부저 | 층 이동, 문 개폐, 비상 정지, 경보 | 이 저장소에 없음 |

## 폴더 구조

```
sender/
  sender.c          Pi A 송신기 (키보드 1 → 위험 신호)
receiver/           Pi B 프로그램 (piB_main)
  main.c            명령행 옵션 처리, 시작
  orchestrator.c    상태 머신 (IDLE → ALERT → EMERGENCY), 모든 판단
  receiver.c        Pi A UDP 수신, 끊김 감시
  knock.c           진동 센서 노크 판정
  audio.c           마이크 음량(dBFS) 측정, 큰 소리 판정
  voice.c           스피커, 안내 음성 재생
  reporter.c        LCD 표시
  serial_bridge.c   ESP32 시리얼 명령 · 응답 확인
  gpio.c            GPIO 문자 장치 v2 (라이브러리 없이 직접 사용)
  common.c          로그, 이벤트 큐, 스레드 배치 등 공통 도구
  tools.c           --calibrate, --test 모드
  config.h          핀 번호, 기준값, 작업 배치 표 (설정은 이 파일만 수정)
  voice_ko.wav      확인 요청 안내 음성
  mic_calib.json    마이크 보정 결과 (--calibrate 가 저장)
docs/
  1.md ~ 8,9.md     개선 ①~⑨ 설명
  개선사항.tsv       개선 항목 목록
```

## 동작 흐름

```mermaid
stateDiagram-v2
    [*] --> IDLE
    IDLE --> ALERT: Pi A 신호 0→1 (또는 키보드 t)
    ALERT --> EMERGENCY: 큰 소리 0.2초 이상 또는 노크 2번
    ALERT --> IDLE: 음성 종료 후 3초 동안 확인 없음
    EMERGENCY --> IDLE: e 입력 + ESP32 해제 응답 (또는 E 강제 해제)
```

1. **위험 의심 (IDLE → ALERT)**
   Pi A가 보내는 값이 `0`에서 `1`로 바뀌면 ALERT 상태가 됩니다. 이미 ALERT나 EMERGENCY이면 새 신호는 무시합니다.
2. **확인 요청**
   안내 음성(`voice_ko.wav`, 파일이 없으면 경고음 3번)을 재생하면서 동시에 마이크와 진동 센서 감시를 시작합니다.
   LCD: `Danger detected?` / `Shout/Knock x2` → 음성이 끝나면 남은 시간 표시 (`Shout/Knock2  3s`)
3. **확인 (ALERT → EMERGENCY)**
   음성 재생 중이거나 음성이 끝난 뒤 3초 안에 다음 중 하나가 감지되면 확인으로 보고, 안내 음성을 바로 끊습니다.
   - 큰 소리가 0.2초 이상 이어짐 (음성 재생 중에는 스피커 소리를 비명으로 착각하지 않도록 더 높은 기준을 씀)
   - 4초 안에 노크 2번

   확인이 없으면 IDLE로 돌아갑니다.
4. **비상 (EMERGENCY)**
   ESP32에 `w`를 보냅니다. ESP32는 이동 중이면 가던 방향의 다음 층에, 멈춰 있으면 그 자리에서 정지해 문을 열고 LED를 깜박이며, 해제 전까지 다른 조작을 막습니다.
   LCD: `!! EMERGENCY !!` / `3F DANGER!` (층을 모르면 `?F DANGER!`). 1초마다 다시 그리고, 처음 15초 동안은 `f`로 현재 층을 조회합니다.
5. **해제 (EMERGENCY → IDLE)**
   운영자가 `e`를 입력하면 ESP32에 해제를 요청하고, **ESP32가 해제를 응답한 뒤에만** IDLE로 돌아갑니다.
   ESP32는 비상 층에 도착해 문이 열린 뒤에만 해제를 받으므로, 그 전에는 응답이 없고 Pi B는 비상 상태를 유지합니다.
   `E`는 ESP32 확인 없이 Pi B만 강제로 해제합니다.

**Pi A 끊김**: 1초 이상 아무 패킷도 오지 않으면 경고 로그를 남깁니다. 상태나 LCD는 바뀌지 않습니다.

## 통신

### Pi A → Pi B (UDP)

| 항목 | 내용 |
|---|---|
| 포트 | 5005 |
| 메시지 | 1바이트 문자 `0`(평상시) / `1`(위험) |
| 전송 주기 | 0.1초 (`sender -i`) |
| 위험 신호 | `1`을 0.5초 동안 반복 전송 (`sender -p`) — 패킷 하나가 유실돼도 전달되도록 |
| 방향 | 한 방향. Pi B는 답장(ACK)을 보내지 않음 |
| Pi B 판정 | 값이 `1`로 바뀌는 순간 한 번만 반응. 1초 이상 수신이 없으면 끊김 |

### Pi B ↔ ESP32 (USB 시리얼)

- 115200bps. `/dev/ttyUSB*`, `/dev/ttyACM*` 중 첫 번째 포트를 자동으로 찾습니다 (`--esp-port`로 지정 가능).
- 연결 후 ESP32 부팅을 2초 기다리고, USB가 끊기면 1초마다 다시 연결합니다.
- 명령은 한 줄 텍스트이며, 넣은 순서대로 보냅니다. 층 조회(`f`)는 보낼 명령이 없을 때만 보냅니다.

| 명령 | 의미 | ESP32 응답 (Pi B가 ACK로 인정하는 줄) |
|---|---|---|
| `w` | 비상 정지 | `EMERGENCY triggered`, 이미 비상이면 `# already emergency` |
| `e` | 비상 해제 (비상 층에서 문이 열린 뒤에만) | `emergency released` |
| `s` | 정지 (Pi B가 평상시에 종료할 때 자동 전송) | — |
| `f` | 현재 층 조회 (`floor = N`) | — |
| `1`~`5` | 해당 층으로 이동 | — |
| `u` / `d` | 한 층 위 / 아래 | — |
| `r` / `l` | 문 열기 / 닫기 (수동) | — |
| `c` | 층 센서 값 출력 | — |
| `m<속도>` | 모터 수동 구동 (-1023~1023, 1초 동안 명령이 없으면 정지) | — |

- 비상 중에는 `w`, `e`, `c`, `f` 외의 명령을 ESP32가 `# EMERGENCY locked (e to release)`로 거부합니다.
- Pi B는 응답 줄 안에 `config.h`의 문장(`emergency triggered`, `already emergency`, `emergency released`)이 들어 있으면 ACK로 인정합니다 (대소문자 무시).

- `w`, `e`는 응답을 1초 기다리고 최대 3번 보냅니다.
- `w`는 ESP32가 응답할 때까지 계속 다시 요청하고, 비상 중에 USB가 다시 연결되면(ESP32 재부팅 가능성) `w`를 다시 보냅니다.
- 현재 층은 ESP32 출력 줄에서 `floor` 뒤 10글자 안에 나오는 숫자(1~5)로 읽습니다.

## 하드웨어 연결 (Pi B)

| 장치 | 연결 |
|---|---|
| 진동 센서 SW-420 (DO) | BCM GPIO 16 (물리 핀 36) |
| LCD 16x2 (HD44780, 4비트) | RS=GPIO 17, E=GPIO 27, D4=GPIO 22, D5=GPIO 23, D6=GPIO 24, D7=GPIO 25, RW=GND |
| 스피커 | USB 스피커 (ALSA 카드 이름 `UACDemoV10`, 자동 선택) |
| 마이크 | 스피커가 아닌 첫 번째 녹음 장치 자동 선택 (`--mic-device`로 지정 가능) |
| ESP32 헥사보드 | USB |

## 빌드

필요한 것: Raspberry Pi OS(리눅스 5.10 이상, GPIO 문자 장치 v2), `gcc`, `make`, `alsa-utils`(`arecord`, `aplay`, `amixer`)

```bash
# Pi B
cd receiver
make
sudo setcap cap_sys_nice+ep piB_main    # 실시간 우선순위 권한 — 빌드할 때마다 다시 실행

# Pi A (시험용 송신기)
cd sender
gcc -O2 -Wall -o sender sender.c -lpthread
```

> `piB_main`과 `*.o`는 Pi B에서 직접 빌드해서 사용하세요. 저장소에 올라간 빌드 파일은 최신 코드와 다를 수 있습니다.
> `setcap`을 하지 않으면 경고만 남기고 일반 스케줄링으로 동작합니다.

## 실행

### Pi B

```bash
cd receiver                 # voice_ko.wav 를 현재 폴더에서 찾음
./piB_main --calibrate      # 처음 한 번: 안내 음성을 재생하며 스피커 소리 크기를 측정 → mic_calib.json 저장
./piB_main --test           # 센서 점검: LCD, 스피커, 마이크 음량, 진동 감지
./piB_main                  # 실행
```

| 옵션 | 설명 |
|---|---|
| `--port N` | Pi A 신호 수신 UDP 포트 (기본 5005) |
| `--esp-port PATH` | ESP32 시리얼 포트 (기본: 자동 탐색) |
| `--no-esp` | ESP32 없이 실행. `w`/`e`는 응답을 받은 것으로 처리 (흐름 시험용) |
| `--mic-device DEV` | 녹음 장치 (예: `plughw:2,0`) |
| `--speaker-device DEV` | 재생 장치 |
| `--volume N` | 스피커 볼륨 % (기본 80) |
| `--voice FILE` | 안내 음성 wav 파일 (기본 `voice_ko.wav`) |
| `--mic-db X` | 큰 소리 기준 dBFS (기본 -43.0) |
| `--mic-db-voice X` | 음성 재생 중 큰 소리 기준 (기본: `mic_calib.json` 값, 없으면 -20) |
| `--mic-auto` | 고정 기준 대신 평소 소음 + 20dB (최소 -35)로 자동 설정 |
| `--vib-active-low` | 진동 시 DO가 LOW가 되는 센서 모듈일 때 |
| `--sync-log` | 로그 스레드 없이 바로 출력 (디버깅 · 비교용) |
| `--no-rt` | 코어 고정 · 우선순위 설정을 끔 (전후 비교용) |

실행 중 키보드 입력 (Enter 필요):

| 입력 | 동작 |
|---|---|
| `t` | 위험 감지 수동 발생 (Pi A의 `1`과 같음) |
| `e` | 비상 해제 요청 (ESP32 확인 후 평상시로) |
| `E` | 강제 해제 (ESP32 확인 없이 Pi B만 평상시로) |
| `1`~`5` `u` `d` `s` `r` `l` `f` `c` `m<속도>` | ESP32로 그대로 전달 (의미는 [통신](#pi-b--esp32-usb-시리얼) 표 참고) |
| `q` / Ctrl+C | 종료 (평상시면 ESP32에 `s` 전송, 비상 중이면 ESP32 상태 유지) |

`w`는 키보드로 직접 보낼 수 없습니다 (Pi B 상태와 어긋나므로 `t`로 시험).

### Pi A (시험용)

```bash
./sender <PiB_IP>                  # 1: 위험 신호 보내기, q: 종료 (Enter 불필요)
./sender <PiB_IP> -p 1.0 -i 0.1    # 1을 1초 동안, 0.1초 간격으로
```

## 주요 설정값 (`receiver/config.h`)

| 이름 | 값 | 의미 |
|---|---|---|
| `UDP_LINK_TIMEOUT` | 1.0초 | 이 시간 동안 수신이 없으면 Pi A 끊김 |
| `CONFIRM_WINDOW` | 3.0초 | 안내 음성이 끝난 뒤 확인을 기다리는 시간 |
| `LOUD_HOLD` | 0.2초 | 큰 소리로 인정하는 최소 지속 시간 |
| `KNOCKS_NEEDED` / `KNOCK_PAIR_WINDOW` | 2번 / 4.0초 | 노크 확인 조건 |
| `MIC_DB` | -43.0 dBFS | 평상시 큰 소리 기준 |
| `MIC_DB_VOICE_DEFAULT` | -20.0 dBFS | 음성 재생 중 기준 (`mic_calib.json`이 없을 때) |
| `ESP_ACK_TIMEOUT` / `ESP_ACK_TRIES` | 1.0초 / 3번 | `w`/`e` 응답 대기 · 전송 횟수 |
| `ESP_ACK_EMERGENCY` 등 | 문자열 | ESP32 응답 문장 — 펌웨어 출력과 맞아야 함 |
| `SPEAKER_VOLUME` | 80% | 높이면 USB 전원 부족으로 ESP32까지 끊길 수 있음 |

## 스레드 · 코어 배치

Pi B는 작업마다 실행할 코어와 우선순위를 `config.h`의 작업 표(`TASKS`)에서 정합니다 (개선 ⑧⑨).

| 순위 | 작업 | 코어 | 스케줄링 | 이유 |
|---|---|---|---|---|
| 1 | `piB-esp-tx` (ESP32 전송) | 1 | FIFO 40 | 엘리베이터를 실제로 멈추는 마지막 단계 |
| 2 | `piB-knock` (진동 센서) | 3 | FIFO 35 | 늦게 읽으면 엣지 이벤트가 넘쳐 노크를 놓침 |
| 3 | `piB_main` (상태 머신) | 1 | FIFO 30 | 모든 판단 · 상태 전이 |
| 4 | `piB-mic` (마이크 판정) | 2 | FIFO 25 | 늦어도 PCM 시간 기준이라 정확, 인정만 늦어짐 |
| 5 | `piB-esp-rx` (ESP32 수신) | 1 | FIFO 20 | 커널 시리얼 버퍼가 있어 잃지 않음 |
| 6 | `piB-udp` (Pi A 수신) | 1 | FIFO 15 | 0.1초마다 다시 옴 |
| 7 | `arecord` | 2 | nice -10 | ALSA 버퍼를 넘기면 녹음이 끊김 |
| 8 | `aplay` | 0 | nice -5 | 안내 음성이 끊기면 알아듣지 못함 |
| 9 | `piB-lcd` | 0 | nice 0 | 한 화면 약 0.1초, 실시간에 부적합 |
| 10 | `piB-keyboard` | 0 | nice 5 | 사람 입력 |
| 11 | `piB-log` | 0 | nice 10 | 비동기라 늦어도 다른 작업에 영향 없음 |

코어 0은 OS와 인터럽트(USB, Wi-Fi, GPIO) 처리, 코어 1은 판단 · 통신, 코어 2는 마이크, 코어 3은 진동 센서 전용입니다.
실시간 스레드와 일반 스레드가 같이 쓰는 잠금은 우선순위 상속 mutex를 사용합니다.

## 개선 내역

| # | 개선 항목 | 관련 개념 | 문서 |
|---|---|---|---|
| ① | 상태 변경 단일화 | Race Condition, FSM | [docs/1.md](docs/1.md) |
| ② | LCD 비동기 처리 | Thread, Queue | [docs/2.md](docs/2.md) |
| ③ | ESP32 통신 개선 | Mutex, IPC, ACK | [docs/3.md](docs/3.md) |
| ④ | 이벤트 기반 처리 | epoll, eventfd, pidfd | [docs/4.md](docs/4.md) |
| ⑤ | 타이머 개선 | timerfd, Monotonic Clock | [docs/5.md](docs/5.md) |
| ⑥ | Lock 점유 시간 최소화 | Critical Section | [docs/6.md](docs/6.md) |
| ⑦ | 로그 비동기 처리 | Producer-Consumer | [docs/7.md](docs/7.md) |
| ⑧⑨ | 작업별 우선순위 + CPU 코어 분리 | Linux Scheduling, CPU Affinity | [docs/8,9.md](docs/8,9.md) |
| ⑩ | 프로세스 분리 | Multiprocessing, IPC | 미적용 (향후 과제) |

## 확인 필요 · 현재 한계

- **ESP32 응답 문장**: ESP32 펌웨어(`elevator.ino`)는 이 저장소에 없습니다. `config.h`의 응답 문장은 펌웨어의 `triggerEmergency()`, `releaseEmergency()` 출력과 맞춰 확인했습니다. 펌웨어 출력 문장을 바꾸면 `config.h`의 `ESP_ACK_*`도 같이 바꿔야 합니다. 실제 출력은 Pi B 로그의 `[ESP] ...` 줄에서 볼 수 있습니다.
- **비상 직후 LCD 층 번호**: 이동 중에 `f`로 층을 조회하면 ESP32는 마지막으로 지난 층을 답합니다. 그래서 정지 층에 도착하기 전까지 LCD에 직전 층이 보일 수 있고, 도착하면 정지 층으로 바뀝니다.
- **ESP32가 이미 평상시일 때**: `e`에 ESP32가 `# no emergency`로 답하면 Pi B는 해제로 보지 않고 비상을 유지합니다. 이때는 `E`로 해제합니다.
- **Pi A 끊김 처리**: 끊김을 감지해 경고 로그만 남기며, LCD 표시나 상태 변경은 하지 않습니다.
- **Pi A 모델 연동**: `sender/sender.c`는 키보드로 신호를 보내는 시험용입니다. 카메라 · 모델 추론과 연결된 송신 코드는 이 브랜치에 없습니다.
