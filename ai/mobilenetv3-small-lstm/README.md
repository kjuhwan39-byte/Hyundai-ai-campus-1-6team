# MobileNetV3-Small + LSTM 싸움 감지 (라즈베리파이)

엘리베이터 CCTV 영상에서 싸움을 감지하는 모델입니다.
MobileNetV3-Small로 프레임마다 특징(576개)을 뽑고, 최근 1초(16프레임)를 LSTM으로 판정합니다.
MIL 방식으로 학습했고 seed 44 모델을 씁니다 (Test AUC 0.925).

## 파일 구조

```
mobilenetv3-small-lstm/
├── README.md
├── infer_pi.py              # PyTorch 버전 실시간 추론 (torch 필요)
├── convert_tflite.py        # .pt → .tflite 변환 (PC에서 실행)
├── weights/
│   └── lstm_seed44.pt       # 학습한 가중치 (MobileNet + LSTM 전체)
└── mbv3s_pi/                # ← 이 폴더만 라즈베리파이에 복사하면 됨 (torch 필요 없음)
    ├── mbv3s_fp32.tflite        # MobileNetV3-Small: 프레임 1장 → 특징 576개 (3.8 MB)
    ├── mbv3s_int8.tflite        # 위와 같음, 가중치만 int8 (1.2 MB)
    ├── lstm_head_fp32.tflite    # LSTM: 16프레임 특징 → 싸움 확률 (1.5 MB)
    ├── infer_pi_tflite.py       # 실시간 추론, 결과를 터미널에 출력
    ├── rvd_pi.py                # 실시간 추론 + 노트북으로 영상/결과 전송 (웹 서버)
    ├── laptop_receiver.py       # 노트북에서 결과(1/0)를 받는 예제
    └── pi_speed_test.py         # 라즈베리파이 추론 속도 측정
```

### tflite 모델 입력/출력

| 파일 | 입력 | 출력 |
|---|---|---|
| `mbv3s_fp32.tflite` / `mbv3s_int8.tflite` | `(1, 224, 224, 3)` float32, RGB, 0~1 | `(1, 576)` 특징 |
| `lstm_head_fp32.tflite` | `(1, 16, 576)` float32, 최근 16프레임 특징 | `(1,)` 싸움 확률 (sigmoid 포함) |

- ImageNet 정규화(mean/std)는 모델 안에 들어 있습니다. 전처리는 **RGB로 바꾸기 → 화면 전체를 224×224로 줄이기 (자르지 않음) → /255** 만 하면 됩니다.
- int8은 가중치만 int8이고 계산은 float인 방식(dynamic range)입니다. 보정 데이터가 필요 없습니다.

## 판정 방식

모든 실행 파일(`infer_pi.py`, `infer_pi_tflite.py`, `rvd_pi.py`)이 같은 방식으로 판정합니다.

1. 카메라에서 초당 16장을 뽑습니다 (기본 640×360).
2. MobileNet은 프레임마다 한 번만 계산하고, 특징을 최근 16장까지 모아 둡니다.
3. 새 프레임이 4장 들어올 때마다(0.25초마다) 최근 16장(1초)을 LSTM으로 판정해 점수를 냅니다.
4. 점수가 **0.26 이상**인 구간이 **연속 3번**이면 경보(1), 아니면 정상(0)입니다.
   - 0.26은 seed 44의 Val Recall ≥ 0.8 기준 임계값입니다.

실시간으로 돌리려면 프레임 1장 처리(전처리 + MobileNet) + LSTM/4가 **62.5 ms(= 1000/16) 안**에 끝나야 합니다.

## 실행 방법

### 1. 라즈베리파이 준비

`mbv3s_pi/` 폴더를 라즈베리파이에 복사하고 패키지를 설치합니다.

```bash
pip install ai-edge-litert numpy opencv-python-headless
```

카메라 모듈을 쓸 때는 `picamera2`도 있어야 합니다 (Raspberry Pi OS에 기본으로 들어 있음).

### 2. 속도 측정

```bash
cd mbv3s_pi
python3 pi_speed_test.py
```

전처리, MobileNet(fp32, int8), LSTM 시간을 각각 재고, 실시간(16 fps)으로 돌릴 수 있는지 알려 줍니다.

### 3. 실시간 추론 (터미널 출력)

```bash
python3 infer_pi_tflite.py                              # 카메라
python3 infer_pi_tflite.py --video test.mp4             # 영상 파일로 시험
python3 infer_pi_tflite.py --backbone mbv3s_int8.tflite # int8 MobileNet 사용
```

| 옵션 | 기본값 | 설명 |
|---|---|---|
| `--backbone` | `mbv3s_fp32.tflite` | MobileNet 파일 (fp32 / int8) |
| `--lstm` | `lstm_head_fp32.tflite` | LSTM 파일 |
| `--video` | 없음 | 카메라 대신 쓸 영상 파일 |
| `--width` / `--height` | 640 / 360 | 카메라 해상도 |
| `--threads` | 4 | CPU 스레드 수 |

### 4. 실시간 추론 + 노트북으로 전송 (웹 서버)

라즈베리파이에서:

```bash
python3 rvd_pi.py                               # 카메라
python3 rvd_pi.py --video test.mp4              # 영상 파일로 시험 (반복 재생)
python3 rvd_pi.py --backbone mbv3s_int8.tflite  # int8 MobileNet 사용
```

실행하면 접속 주소가 출력됩니다. 노트북(같은 WiFi)에서:

- 브라우저로 `http://<라즈베리파이 IP>:8000` 접속 → 자막이 들어간 영상과 결과 화면
- 또는 결과만 받기: `python laptop_receiver.py <라즈베리파이 IP>` (파이썬 기본 라이브러리만 사용)
  - 받은 결과로 할 일(알림, 저장 등)은 `laptop_receiver.py`의 `on_result()` 안에 적으면 됩니다.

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

웹 서버 주소:

| 주소 | 내용 |
|---|---|
| `/` | 실시간 영상 + 결과 화면 (브라우저용) |
| `/stream` | 자막이 들어간 영상 (MJPEG) |
| `/status` | 최신 결과 한 번 (JSON) |
| `/events` | 결과가 나올 때마다(0.25초마다) 실시간 전송 (Server-Sent Events) |

결과 JSON 예:

```json
{"violence": 1, "prob": 0.41, "consec": 3, "seq": 120, "time": "14:03:21", "ms": 38.5, "fps": 16.0, "ready": true}
```

- `violence`: 1 = 싸움 경보, 0 = 정상
- `prob`: 이번 1초 구간 점수 (0~1)
- `consec`: 임계값을 연속으로 넘은 횟수
- `ms` / `fps`: 최근 2초의 프레임당 처리 시간 / 실제 처리 속도

### 5. (PC) PyTorch 버전 실행

```bash
pip install torch torchvision opencv-python numpy
python infer_pi.py --weights weights/lstm_seed44.pt --video test.mp4
```

> `infer_pi.py`의 `--weights` 기본값(`weights/mbv3s_lstm_mil_seed44.pt`)은 실제 파일 이름과 다르므로 `--weights weights/lstm_seed44.pt`를 꼭 붙여 주세요.

### 6. (PC) tflite 다시 만들기

가중치를 바꿨을 때만 필요합니다.

```bash
pip install torch torchvision litert-torch ai-edge-litert ai-edge-quantizer opencv-python-headless
python convert_tflite.py                         # weights/lstm_seed44.pt → mbv3s_pi/*.tflite
python convert_tflite.py --weights 다른파일.pt    # 다른 가중치로 변환
```

변환이 끝나면 PyTorch 결과와 tflite 결과를 비교해서 출력합니다.
