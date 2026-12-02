"""
엘리베이터 싸움 감지 - 라즈베리파이4 실시간 추론
모델: MobileNetV3-Small + LSTM (MIL 학습, seed 44)

판정 방식 (experiments.md의 최종 선택과 같음)
  - 최근 1초 = 연속 16프레임 (초당 16장)
  - 0.25초마다 (새 프레임 4장마다) 1초 구간 점수 계산
  - 점수가 임계값 이상인 구간이 연속 3번이면 경보 (약 0.75초 동안 계속 싸움)
  - 임계값 0.26 = seed 44의 Val Recall >= 0.8 기준 (연속 3번 방식)

실행
  python infer_pi.py                          # 파이 카메라 (기본 640x360)
  python infer_pi.py --video test.mp4         # 영상 파일로 테스트 (카메라 없이)
"""
import argparse
import time
from collections import deque

import cv2
import numpy as np
import torch
import torch.nn as nn
import torchvision.models as tvm

# ---- 학습 때와 같은 값 (바꾸지 않기) ----
IMG_SIZE = 224
NUM_FRAMES = 16           # 1초 구간 = 16장
SAMPLE_FPS = 16           # 초당 16장
STREAM_STRIDE = 4         # 4장(0.25초)마다 판정
HIDDEN = 128
DROPOUT = 0.3
MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)

# ---- 최종 선택한 판정 방식 ----
THRESHOLD = 0.26          # seed 44, Val Recall >= 0.8, 연속 3번 방식
ALARM_CONSEC = 3          # 연속 3번 넘으면 경보


# ---------------- 모델 정의 (노트북의 FullModel("lstm")과 같은 구조) ----------------
class LSTMHead(nn.Module):
    def __init__(self, in_dim):
        super().__init__()
        self.norm = nn.LayerNorm(in_dim)
        self.drop = nn.Dropout(DROPOUT)
        self.lstm = nn.LSTM(in_dim, HIDDEN, batch_first=True)
        self.fc = nn.Linear(HIDDEN, 1)

    def forward(self, x):                      # x: (배치, 프레임, 특징)
        _, (h, _) = self.lstm(self.drop(self.norm(x)))
        return self.fc(self.drop(h[-1])).squeeze(-1)


class FullModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.backbone = tvm.mobilenet_v3_small(weights=None)   # 가중치는 체크포인트에서 불러옴
        self.backbone.classifier = nn.Identity()               # 프레임당 특징 576개
        self.head = LSTMHead(576)

    def forward(self, x):                      # x: (배치, 16, 3, H, W)
        b, t = x.shape[:2]
        f = self.backbone(x.flatten(0, 1)).reshape(b, t, -1)
        return self.head(f.float())


def load_model(path):
    model = FullModel()
    state = torch.load(path, map_location="cpu", weights_only=True)
    model.load_state_dict(state, strict=True)
    return model.eval()


# ---------------- 전처리 (학습 때와 같게) ----------------
def preprocess(rgb):
    # rgb: (H, W, 3) RGB uint8 → (1, 3, 224, 224) 정규화된 tensor
    # 학습 때처럼 자르지 않고 화면 전체를 224x224로 늘리고 줄임
    x = cv2.resize(rgb, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_AREA)
    x = (x.astype(np.float32) / 255.0 - MEAN) / STD
    return torch.from_numpy(x.transpose(2, 0, 1)).unsqueeze(0)


# ---------------- 프레임 공급: 카메라 / 영상 파일 ----------------
def camera_frames(width, height):
    from picamera2 import Picamera2
    picam2 = Picamera2()
    cfg = picam2.create_video_configuration(
        main={"size": (width, height), "format": "RGB888"},
        controls={"FrameRate": SAMPLE_FPS},
    )
    picam2.configure(cfg)
    picam2.start()
    try:
        while True:
            frame = picam2.capture_array()
            # Picamera2의 "RGB888"은 메모리에 B, G, R 순서 → RGB로 바꿈
            yield cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    finally:
        picam2.stop()


def video_frames(path):
    # 학습 때의 read_16fps와 같이 초당 16장으로 뽑음
    cap = cv2.VideoCapture(path)
    step = (cap.get(cv2.CAP_PROP_FPS) or 30.0) / SAMPLE_FPS
    next_t, i = 0.0, 0
    while True:
        ok, f = cap.read()
        if not ok:
            break
        if i >= next_t:
            next_t += step
            yield cv2.cvtColor(f, cv2.COLOR_BGR2RGB)
        i += 1
    cap.release()


# ---------------- 실시간 판정 ----------------
@torch.inference_mode()
def run(model, frames, realtime):
    feats = deque(maxlen=NUM_FRAMES)   # 최근 16프레임의 특징 (프레임마다 MobileNet은 한 번만)
    consec = 0                         # 임계값을 연속으로 넘은 횟수
    alarm = False
    n, t_start, t_proc = 0, time.perf_counter(), 0.0

    for rgb in frames:
        t0 = time.perf_counter()
        feats.append(model.backbone(preprocess(rgb))[0])   # (576,)
        n += 1

        # 16장이 다 찼고, 새 프레임이 4장 들어올 때마다 LSTM으로 1초 구간 판정
        if len(feats) == NUM_FRAMES and (n - NUM_FRAMES) % STREAM_STRIDE == 0:
            window = torch.stack(list(feats)).unsqueeze(0)   # (1, 16, 576)
            p = torch.sigmoid(model.head(window)).item()
            consec = consec + 1 if p >= THRESHOLD else 0
            now_alarm = consec >= ALARM_CONSEC
            if now_alarm and not alarm:
                print(f"[{n / SAMPLE_FPS:6.2f}s] 🚨 싸움 감지 경보 (점수 {p:.2f})")
            elif alarm and not now_alarm:
                print(f"[{n / SAMPLE_FPS:6.2f}s] 경보 해제")
            alarm = now_alarm
            print(f"[{n / SAMPLE_FPS:6.2f}s] 점수 {p:.3f} | 연속 {consec} | {'FIGHT' if alarm else 'normal'}")

        t_proc += time.perf_counter() - t0
        if realtime and n % (SAMPLE_FPS * 5) == 0:
            fps = n / (time.perf_counter() - t_start)
            proc_ms = t_proc / n * 1000
            warn = "  ⚠ 16fps보다 느림: 1초 구간이 실제로는 1초보다 길어짐" if proc_ms > 1000 / SAMPLE_FPS else ""
            print(f"--- 처리 속도 {fps:.1f} fps, 프레임당 {proc_ms:.1f} ms{warn}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default="weights/mbv3s_lstm_mil_seed44.pt")
    ap.add_argument("--video", default=None, help="영상 파일로 테스트할 때 경로")
    ap.add_argument("--width", type=int, default=640)    # 카메라 출력 640x360 (16:9) 그대로 받음
    ap.add_argument("--height", type=int, default=360)   # 전처리에서 화면 전체를 224x224로 줄임
    ap.add_argument("--threads", type=int, default=4, help="라즈베리파이4는 4코어")
    args = ap.parse_args()

    torch.set_num_threads(args.threads)
    model = load_model(args.weights)
    print(f"모델 불러옴: {args.weights} | 임계값 {THRESHOLD}, 연속 {ALARM_CONSEC}번이면 경보")

    if args.video:
        run(model, video_frames(args.video), realtime=False)
    else:
        run(model, camera_frames(args.width, args.height), realtime=True)


if __name__ == "__main__":
    main()
