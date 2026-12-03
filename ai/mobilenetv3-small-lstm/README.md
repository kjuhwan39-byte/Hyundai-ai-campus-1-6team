# MobileNetV3-Small + LSTM 싸움 감지

엘리베이터 CCTV 영상에서 싸움을 실시간으로 감지해 라즈베리파이4에서 돌리는 모델입니다.

| 항목 | 내용 |
|---|---|
| 모델 | MobileNetV3-Small (프레임 특징) + LSTM (1초 구간 판정) |
| 학습 | MIL 방식, seed 44 |
| 성능 | Test AUC 0.925 |
| 실행 환경 | 라즈베리파이4, TFLite (PyTorch 필요 없음) |
| 결과 | 0.25초마다 `1` (싸움 경보) / `0` (정상) |

## 목차

1. [빠른 시작](#1-빠른-시작)
2. [추론 흐름](#2-추론-흐름)
3. [파일 구조](#3-파일-구조)
4. [실행 방법](#4-실행-방법)
5. [PC 작업 (변환, PyTorch 실행)](#5-pc-작업)
6. [학습 과정](#6-학습-과정)

---

## 1. 빠른 시작

`mbv3s_pi/` 폴더만 라즈베리파이에 복사한 뒤:

```bash
cd mbv3s_pi
pip install ai-edge-litert numpy opencv-python-headless

python3 pi_speed_test.py   # 1) 속도 확인
python3 rvd_pi.py          # 2) 실행 → 노트북 브라우저에서 http://<파이 IP>:8000
```

---

## 2. 추론 흐름

```mermaid
flowchart TD
    A["카메라 / 영상 파일<br/>640×360, 초당 16장"] --> B["전처리<br/>RGB 변환 → 224×224로 줄이기 → /255"]
    B --> C["MobileNetV3-Small<br/>mbv3s_fp32.tflite 또는 mbv3s_int8.tflite<br/>프레임 1장 → 특징 576개"]
    C --> D["특징 저장소<br/>최근 16장 = 1초 구간"]
    D --> E{"16장이 찼고<br/>새 프레임 4장째인가?"}
    E -- "아니오" --> A
    E -- "예 (0.25초마다)" --> F["LSTM head<br/>lstm_head_fp32.tflite<br/>16장 특징 → 점수 0~1"]
    F --> G{"점수 ≥ 0.26 ?"}
    G -- "예" --> H["연속 횟수 + 1"]
    G -- "아니오" --> I["연속 횟수 = 0"]
    H --> J{"연속 3번 이상?"}
    J -- "예" --> K["싸움 경보 (1)"]
    J -- "아니오" --> L["정상 (0)"]
    I --> L
    K --> M["결과 출력<br/>터미널 / 노트북 브라우저 / CSV 로그"]
    L --> M
```

**핵심 조건**

- **MobileNet은 프레임마다 한 번만** 계산합니다. 뽑은 특징은 최근 16장까지 모아 두고 다시 씁니다.
- **LSTM은 0.25초마다** 최근 1초(16장)를 보고 점수를 냅니다.
- **경보 조건:** 점수 0.26 이상이 **연속 3번**(약 0.75초 동안 계속)이면 경보입니다. 한 번 튀는 오탐을 막기 위해서입니다.
  - 0.26은 seed 44 모델의 Val Recall ≥ 0.8 기준 임계값입니다.
- **실시간 조건:** 프레임 1장 처리(전처리 + MobileNet) + LSTM ÷ 4 가 **62.5 ms**(= 1000 ÷ 16) 안에 끝나야 합니다.

---

## 3. 파일 구조

```
mobilenetv3-small-lstm/
├── README.md
├── infer_pi.py               PyTorch 버전 실시간 추론 (torch 필요)
├── convert_tflite.py         .pt → .tflite 변환 (PC에서 실행)
├── weights/
│   └── lstm_seed44.pt        학습한 가중치 (MobileNet + LSTM 전체)
│
└── mbv3s_pi/                 ★ 라즈베리파이에 복사할 폴더
    ├── mbv3s_fp32.tflite         MobileNet, 3.8 MB
    ├── mbv3s_int8.tflite         MobileNet, 가중치만 int8, 1.2 MB
    ├── lstm_head_fp32.tflite     LSTM, 1.5 MB
    ├── pi_speed_test.py          속도 측정
    ├── infer_pi_tflite.py        실시간 추론 → 터미널 출력
    ├── rvd_pi.py                 실시간 추론 → 노트북으로 영상·결과 전송
    └── laptop_receiver.py        (노트북용) 결과 1/0 받기 예제
```

### 실행 파일 설명

| 하고 싶은 것 | 파일 | 실행 위치 |
|---|---|---|
| 파이에서 실시간으로 돌릴 수 있는지 확인 | `pi_speed_test.py` | 파이 |
| 결과를 터미널로만 보기 | `infer_pi_tflite.py` | 파이 |
| 노트북 브라우저로 영상 + 결과 보기 | `rvd_pi.py` | 파이 |
| 결과(1/0)를 받아서 다른 동작 연결 | `laptop_receiver.py` | 노트북 |
| 가중치를 바꿔서 tflite 다시 만들기 | `convert_tflite.py` | PC |

### tflite 모델 입력 / 출력

| 파일 | 입력 | 출력 |
|---|---|---|
| `mbv3s_fp32.tflite`<br/>`mbv3s_int8.tflite` | `(1, 224, 224, 3)` float32<br/>RGB, 0~1 | `(1, 576)` 특징 |
| `lstm_head_fp32.tflite` | `(1, 16, 576)` float32<br/>최근 16장 특징 | `(1,)` 싸움 확률 (sigmoid 포함) |

> **전처리는 RGB 변환 → 224×224로 줄이기(자르지 않음) → /255 만** 하면 됩니다.
> ImageNet 정규화(mean/std)는 모델 안에 들어 있습니다.

> **int8 모델**은 가중치만 int8이고 계산은 float입니다 (dynamic range 양자화).
> 랜덤 입력 기준으로 fp32와 cosine 유사도는 0.9987이고, 테스트 영상에서 점수 차이는 최대 0.011이었습니다.

---

## 4. 실행 방법

### 4-1. 준비 (라즈베리파이)

```bash
pip install ai-edge-litert numpy opencv-python-headless
```

카메라 모듈은 `picamera2`를 씁니다 (Raspberry Pi OS에 기본으로 들어 있음).

### 4-2. 속도 측정

```bash
python3 pi_speed_test.py
```

전처리, MobileNet(fp32 / int8), LSTM 시간을 각각 재고 실시간(16 fps)으로 돌릴 수 있는지 알려 줍니다.

### 4-3. 터미널로 결과 보기

```bash
python3 infer_pi_tflite.py                               # 카메라
python3 infer_pi_tflite.py --video test.mp4              # 영상 파일로 시험
python3 infer_pi_tflite.py --backbone mbv3s_int8.tflite  # int8 MobileNet 사용
```

<details>
<summary>옵션 전체 보기</summary>

| 옵션 | 기본값 | 설명 |
|---|---|---|
| `--backbone` | `mbv3s_fp32.tflite` | MobileNet 파일 (fp32 / int8) |
| `--lstm` | `lstm_head_fp32.tflite` | LSTM 파일 |
| `--video` | 없음 | 카메라 대신 쓸 영상 파일 |
| `--width` / `--height` | 640 / 360 | 카메라 해상도 |
| `--threads` | 4 | CPU 스레드 수 |

</details>

### 4-4. 노트북으로 영상 + 결과 보기

**① 라즈베리파이**

```bash
python3 rvd_pi.py                                # 카메라
python3 rvd_pi.py --video test.mp4               # 영상 파일로 시험 (반복 재생)
python3 rvd_pi.py --backbone mbv3s_int8.tflite   # int8 MobileNet 사용
```

실행하면 접속 주소가 출력됩니다. 종료는 `Ctrl+C`입니다.

**② 노트북** (라즈베리파이와 같은 WiFi)

- 브라우저: `http://<라즈베리파이 IP>:8000` → 자막이 들어간 영상과 결과 화면
- 결과만 받기: `python laptop_receiver.py <라즈베리파이 IP>` (설치할 패키지 없음)
  - 결과를 받아서 할 일(알림, 저장 등)은 `on_result()` 함수 안에 적으면 됩니다.

<details>
<summary>옵션 전체 보기</summary>

| 옵션 | 기본값 | 설명 |
|---|---|---|
| `--backbone` | `mbv3s_fp32.tflite` | MobileNet 파일 (fp32 / int8) |
| `--lstm` | `lstm_head_fp32.tflite` | LSTM 파일 |
| `--thresh` | 0.26 | 구간 점수 임계값 |
| `--consec` | 3 | 연속 몇 번 넘으면 경보(1)인지 |
| `--port` | 8000 | 노트북에서 접속할 포트 |
| `--width` / `--height` | 640 / 360 | 카메라 해상도 |
| `--threads` | CPU 코어 수 | CPU 스레드 수 |
| `--video` | 없음 | 카메라 대신 쓸 영상 파일 |
| `--log` | `fight_log.csv` | 결과 기록 파일 (빈 값이면 기록 안 함) |

</details>

<details>
<summary>웹 서버 주소와 결과 형식</summary>

| 주소 | 내용 |
|---|---|
| `/` | 실시간 영상 + 결과 화면 (브라우저용) |
| `/stream` | 자막이 들어간 영상 (MJPEG) |
| `/status` | 최신 결과 한 번 (JSON) |
| `/events` | 결과가 나올 때마다(0.25초마다) 실시간 전송 (Server-Sent Events) |

결과 JSON 형식 (값은 예시):

```json
{"violence": 1, "prob": 0.41, "consec": 3, "seq": 120, "time": "14:03:21", "ms": 38.5, "fps": 16.0, "ready": true}
```

| 키 | 뜻 |
|---|---|
| `violence` | `1` = 싸움 경보, `0` = 정상 |
| `prob` | 이번 1초 구간 점수 (0~1) |
| `consec` | 임계값을 연속으로 넘은 횟수 |
| `ms` | 최근 2초의 프레임당 평균 처리 시간 |
| `fps` | 최근 2초의 실제 처리 속도 |

</details>

---

## 5. PC 작업

### tflite 다시 만들기 (가중치를 바꿨을 때)


```bash
pip install torch torchvision litert-torch ai-edge-litert ai-edge-quantizer opencv-python-headless

python convert_tflite.py                          # weights/lstm_seed44.pt → mbv3s_pi/*.tflite
python convert_tflite.py --weights 다른파일.pt     # 다른 가중치로 변환
```

변환이 끝나면 PyTorch 결과와 tflite 결과를 비교해서 출력합니다.

### PyTorch 버전 실행

```bash
pip install torch torchvision opencv-python numpy
python infer_pi.py --weights weights/lstm_seed44.pt --video test.mp4
```

> ⚠️ `infer_pi.py`의 `--weights` 기본값(`weights/mbv3s_lstm_mil_seed44.pt`)은 실제 파일 이름과 다릅니다.
> `--weights weights/lstm_seed44.pt`를 꼭 붙여 주세요.

---

## 6. 학습 과정

MIL 방식으로 학습했고, seed 44 모델을 씁니다 (Test AUC 0.925).
학습 notebook과 학습 흐름도는 notebook을 올릴 때 추가할 예정입니다.
