# 라즈베리파이 실시간 폭력 감지 (EfficientNet-B0 + LSTM 앙상블)

라즈베리파이 4 + 카메라 모듈 3으로 영상을 받아 **폭력이면 1, 정상이면 0**을 판단하고,
같은 WiFi의 노트북 브라우저에서 자막이 들어간 영상과 결과를 실시간으로 확인합니다.

> 폴더 이름은 `efficientnet-lite0`이지만, 최종 모델의 특징 추출기는 **미세조정한 EfficientNet-B0**입니다.
> (TF Hub의 EfficientNet-Lite0는 TF1 형식이라 미세조정이 지원되지 않아 B0로 바꿈)

---

## 1. 모델 구조

![모델 추론 흐름](docs/model_flow.png)

```
카메라 프레임 (0.1초 간격, 최근 1초 = 10장)
   │  전처리: BGR→RGB, 224×224 (cv2.INTER_AREA), 0~1
   ▼
EfficientNet-B0 (ImageNet → 폭력/정상 프레임으로 미세조정)   프레임당 1280차원 특징
   ▼  (10, 1280)
LSTM 앙상블 (같은 구조 5개, 시드만 다름 → 확률 평균)
   Dropout 0.3 → LSTM 128 → Dropout 0.5 → Dense 64 (ReLU) → Dropout 0.5 → Dense 2 (softmax)
   ▼
[정상 확률, 폭력 확률]
```

| 항목 | 값 |
|---|---|
| 입력 | 1초 클립 = 10프레임 (30fps 영상이면 3프레임마다 1장) |
| 프레임 전처리 | RGB, 224×224, 0~1 (학습·추론·라즈베리파이 모두 동일해야 함) |
| 출력 | `[정상, 폭력]` 확률 (합 = 1) |
| 라벨 | Normal = 0 / Violence + Weaponized = 1 |

---

## 2. 데이터

두 데이터셋을 같은 폴더 구조(`Normal` / `Violence` / `Weaponized`)로 합쳐서 학습에 사용했습니다.

| 데이터셋 | 내용 | 사용 |
|---|---|---|
| **SCVD** (Smart-City CCTV Violence Detection, Kaggle) | CCTV 영상. `Normal`, `Violence`, `Weaponized` 3클래스 | 학습 · 검증 · **테스트** |
| **RLVS** (Real Life Violence Situations, Kaggle) | YouTube에서 모은 폭력 1,000개 / 비폭력 1,000개 영상 (`V_*.mp4`, `NV_*.mp4`). 길거리 싸움, 스포츠·식사·걷기 등 일상 행동 | 학습 · 검증 |

- 라벨: Normal = 0 / Violence + Weaponized = 1 (RLVS의 폭력 → Violence, 비폭력 → Normal)
- Train + Validation 폴더를 합친 뒤 **다시 나눔** (아래 참고)
- Test: SCVD 82개 영상 중 **흑백 영상 12개 제외 → 70개** (실제 사용 카메라가 컬러라 평가 대상에서 제외)
- 학습 데이터의 `.mp4`는 대부분 RLVS(일반 촬영 영상), `.avi`는 SCVD(CCTV)이고 **테스트는 전부 SCVD `.avi`**.
  그래서 결과를 파일 형식별로 나눠 보면 사실상 **출처(일반 영상 vs CCTV)별 성능**이 됩니다.

### 학습 / 검증 나누기
1. 영상마다 평균 특징을 만들고, **코사인 유사도 0.95 이상인 영상끼리 한 묶음**으로 묶음
   (같은 원본을 자른 조각이 학습·검증에 나뉘어 검증 점수가 부풀려지는 것을 막기 위함)
2. 같은 묶음에 정상·폭력 라벨이 섞인 경우(같은 영상이 양쪽 폴더에 있음)는 제외
3. 세부 클래스(Normal / Violence / Weaponized)별로 **묶음 단위 20%를 검증**으로 사용

### 클래스·형식 불균형 보정
학습 데이터의 `.avi` 영상(SCVD, CCTV)은 RLVS `.mp4`보다 훨씬 적고 Test는 전부 `.avi`라서,
**라벨 × 파일 형식** 집단마다 클립 수에 반비례하는 가중치(최대 5배)를 줌.

---

## 3. 학습 과정

![모델 학습 흐름](docs/training_flow.png)

| 단계 | 노트북 | 내용 |
|---|---|---|
| 1 | `01_scvd_prepare_features_v2.ipynb` | 영상당 최대 5개 1초 클립 추출. 고정 EfficientNet-Lite0 특징 → **학습/검증 묶음 나누기**에만 사용 |
| 2 | `03_finetune_effnet_pc.ipynb` | 영상당 12장 프레임 저장 → **EfficientNet-B0 미세조정** → 클립 특징 재추출 → LSTM 학습 |
| 3 | (03 노트북 마지막 셀) | 시드만 다른 **LSTM 5개 앙상블** 학습 및 저장 |
| 4 | `04_speed_test.ipynb` | **TFLite 변환** (EfficientNet fp32/int8, LSTM 앙상블 fp32) + 속도 측정 |
| 5 | `05_scvd_apply_to_video_v3.ipynb` | 영상 파일 / PC 웹캠에 적용해 확인 |
| (선택) | `06_finetune_lstm_newdata.ipynb` | EfficientNet은 그대로 두고 **새 데이터(RWF-2000)를 더해 LSTM 앙상블만 재학습** |

### EfficientNet-B0 미세조정 설정
- A단계: EfficientNet 고정, 분류층만 3 에포크 (Adam 1e-3)
- B단계: **뒤쪽 40개 층만** 학습, **BatchNorm 고정**, Adam **1e-5**, EarlyStopping(patience 3)
- 증강: 좌우 반전, 0.85~1.0 랜덤 크롭, 밝기·대비 변화
- 입력: Keras `EfficientNetB0`가 0~255를 받으므로 앞에 `Rescaling(255)` 추가 (외부 입력은 0~1 유지)

### LSTM 학습 설정
Adam 3e-4, 배치 32, EarlyStopping(val_loss, patience 8, 최적 가중치 복원), 위의 표본 가중치 사용

---

## 4. 결과

| 모델 | 검증 정확도 | 테스트 클립 | 테스트 영상 단위 |
|---|---|---|---|
| 고정 Lite0 + LSTM (가중치 적용) | 0.923 | 0.740 | 0.744 |
| 미세조정 B0 + LSTM | 0.925 | 0.827 | 0.829 |
| **미세조정 B0 + LSTM 앙상블 ×5 (최종)** | **0.929** | **0.848** | **0.843** |

- 위 두 줄은 Test 82개, 최종 모델은 흑백 제외 Test 70개 기준
- 같은 설정에서 시드만 바꾼 단일 LSTM의 테스트 정확도가 0.736~0.864로 흔들림 → 앙상블로 안정화
- 효과가 없어서 뺀 것: 프레임 간 특징 차이(움직임) + 특징 정규화 (테스트 0.740 → 0.705)

### RWF-2000을 추가해 LSTM만 재학습한 경우 (`06` 노트북)

| 평가 데이터 | 최종 모델 | RWF 추가 모델 |
|---|---|---|
| 기존 검증 | 0.929 | 0.925 |
| 기존 테스트 | 0.847 | 0.790 |
| RWF 검증 | 0.540 | 0.752 |

RWF 정상 영상은 크게 좋아지지만 기존 테스트의 무기 폭력(Weaponized)이 0.86 → 0.61로 떨어짐.
→ 기본은 최종 모델을 쓰고, RWF 모델은 `--lstm`으로 바꿔 실제 카메라에서 비교 후 선택.

### 속도
- PC(Keras, CPU): 1초 클립 처리 약 0.5초
- 라즈베리파이: `pi_speed_test.py`로 측정 (fp32 / int8 비교). **1초 클립을 1,000ms 안에 처리하면 실시간**

---

## 5. 라즈베리파이 실행

### 파일 (`efficientNet_pi/`)

| 파일 | 역할 |
|---|---|
| `rvd_pi.py` | 카메라 → 추론 → 웹 전송 (실행 파일) |
| `effnet_b0_ft_fp32.tflite` | 미세조정한 EfficientNet-B0 |
| `effnet_b0_ft_int8.tflite` | 같은 모델, 가중치 8비트 (라즈베리파이에서 더 빠를 수 있음) |
| `lstm_ensemble_fp32.tflite` | LSTM 5개 앙상블 |
| `pi_speed_test.py` | 라즈베리파이 속도 측정 |
| `laptop_receiver.py` | 노트북에서 0/1 결과를 프로그램으로 받는 예제 |

### 설치 (Raspberry Pi OS 64비트, Python 3.13)

```bash
sudo apt update
sudo apt install -y python3-picamera2 python3-opencv
python3 -m venv --system-site-packages ~/rvd
source ~/rvd/bin/activate
pip install ai-edge-litert
```

카메라 확인: `rpicam-hello --list-cameras` → `imx708`(카메라 모듈 3)이 보이면 정상

### 실행

```bash
python3 pi_speed_test.py      # 처음 한 번: 속도 측정
python3 rvd_pi.py             # 실행
```

노트북 브라우저에서 `http://<라즈베리파이 IP>:8000` 접속

### 판단 방식

1. 0.1초마다 카메라 프레임을 1장씩 받아 **즉시 특징 추출** (최근 10장 유지)
2. **0.5초마다 최근 1초(10장)**로 LSTM 앙상블 판단
3. 1초 동안 **움직임이 거의 없으면 0** (빈 화면 오탐 방지)
4. 최근 3번 판단의 평균이 0.5 이상이면 1, **이번 판단이 0.9 이상이면 평균을 기다리지 않고 바로 1**
5. 처리가 2초 넘게 밀리면 쌓인 화면을 버리고 최신 화면부터 다시 판단
6. 카메라 모듈 3의 **연속 자동 초점** 사용

### 주요 옵션

| 옵션 | 기본값 | 설명 |
|---|---|---|
| `--backbone` | `effnet_b0_ft_fp32.tflite` | int8을 쓰려면 `effnet_b0_ft_int8.tflite` |
| `--lstm` | `lstm_ensemble_fp32.tflite` | 다른 LSTM 앙상블 사용 (예: RWF 모델) |
| `--thresh` | 0.5 | 평균 폭력 확률 기준 |
| `--smooth` | 3 | 평균낼 최근 판단 수 |
| `--hop` | 0.5 | 판단 주기(초). 작을수록 빠름 |
| `--instant` | 0.9 | 이 값 이상이면 바로 1 (0이면 끔) |
| `--motion-min` | 3.0 | 움직임 점수가 이보다 작으면 0 (0이면 끔). 터미널의 `움직임` 값을 보고 조정 |
| `--video` | 없음 | 카메라 대신 영상 파일로 시험 |

### 결과 받기 (노트북)

| 주소 | 내용 |
|---|---|
| `/` | 실시간 영상 + 결과 화면 |
| `/stream` | 자막이 들어간 영상 (MJPEG) |
| `/status` | 최신 결과 (JSON) 예: `{"violence": 1, "prob": 0.93, ...}` |
| `/events` | 결과가 나올 때마다 실시간 전송 (Server-Sent Events) |

```bash
python laptop_receiver.py <라즈베리파이 IP>     # 0/1을 실시간으로 출력
```

결과는 라즈베리파이의 `violence_log.csv`에도 기록됩니다.

---

## 6. 한계와 다음 단계

- **처음 보는 장소의 정상 장면**을 폭력으로 착각하는 경우가 있음 (테스트에서 특정 장면 묶음이 반복적으로 오답)
  → 가장 효과적인 개선은 **설치 장소의 카메라로 찍은 영상**(빈 장면, 평범한 장면, 폭력 연기)을 넣어 재학습
- 테스트 영상이 70개로 적어 점수가 장면 몇 개에 크게 좌우됨 → 설정 비교는 검증 점수 기준으로 판단
- 흑백(야간 적외선) 영상은 평가하지 않음
- 학습·추론의 전처리와 프레임 간격(1초에 10장)이 다르면 정확도가 크게 떨어지므로 반드시 맞출 것

---

## 데이터 출처
- SCVD: Smart-City CCTV Violence Detection Dataset (Kaggle)
- RLVS: Real Life Violence Situations Dataset (Kaggle, mohamedmustafa/real-life-violence-situations-dataset)
  - 인용: M. Soliman, M. Kamal, M. Nashed, Y. Mostafa, B. Chawky, D. Khattab, "Violence Recognition from Videos using Deep Learning Techniques", 2019
- RWF-2000: https://github.com/mchengny/RWF2000-Video-Database-for-Violence-Detection (이용 동의 후 사용)
