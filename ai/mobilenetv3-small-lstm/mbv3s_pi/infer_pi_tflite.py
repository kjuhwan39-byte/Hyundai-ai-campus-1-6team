"""
엘리베이터 싸움 감지 - 라즈베리파이4 실시간 추론 (TFLite 버전, PyTorch 필요 없음)
모델: MobileNetV3-Small + LSTM (MIL 학습, seed 44) → convert_tflite.py로 변환한 파일

판정 방식 (../infer_pi.py와 같음)
  - 최근 1초 = 연속 16프레임 (초당 16장)
  - 0.25초마다 (새 프레임 4장마다) 1초 구간 점수 계산
  - 점수가 임계값 이상인 구간이 연속 3번이면 경보 (약 0.75초 동안 계속 싸움)
  - 임계값 0.26 = seed 44의 Val Recall >= 0.8 기준 (연속 3번 방식)

실행 (이 파일과 .tflite 파일들이 같은 폴더에 있어야 함)
  pip install ai-edge-litert numpy opencv-python-headless
  python3 infer_pi_tflite.py                              # 파이 카메라 (기본 640x360)
  python3 infer_pi_tflite.py --video test.mp4             # 영상 파일로 테스트 (카메라 없이)
  python3 infer_pi_tflite.py --backbone mbv3s_int8.tflite # int8 MobileNet 사용
"""
import argparse
import os
import time
from collections import deque

import cv2
import numpy as np

try:
    from ai_edge_litert.interpreter import Interpreter
except ImportError:
    try:
        from tflite_runtime.interpreter import Interpreter
    except ImportError:
        import tensorflow as tf
        Interpreter = tf.lite.Interpreter

HERE = os.path.dirname(os.path.abspath(__file__))

# ---- 학습 때와 같은 값 (바꾸지 않기) ----
IMG_SIZE = 224
NUM_FRAMES = 16           # 1초 구간 = 16장
SAMPLE_FPS = 16           # 초당 16장
STREAM_STRIDE = 4         # 4장(0.25초)마다 판정
FEAT_DIM = 576

# ---- 최종 선택한 판정 방식 ----
THRESHOLD = 0.26          # seed 44, Val Recall >= 0.8, 연속 3번 방식
ALARM_CONSEC = 3          # 연속 3번 넘으면 경보


class TFLiteModel:
    def __init__(self, path, threads):
        path = path if os.path.isabs(path) else os.path.join(HERE, path)
        self.it = Interpreter(model_path=path, num_threads=threads)
        self.it.allocate_tensors()
        self.i = self.it.get_input_details()[0]["index"]
        self.o = self.it.get_output_details()[0]["index"]

    def __call__(self, x):
        self.it.set_tensor(self.i, np.asarray(x, dtype=np.float32))
        self.it.invoke()
        return self.it.get_tensor(self.o).copy()


# ---------------- 전처리 (학습 때와 같게) ----------------
def preprocess(rgb):
    # rgb: (H, W, 3) RGB uint8 → (1, 224, 224, 3) 0~1
    # 학습 때처럼 자르지 않고 화면 전체를 224x224로 늘리고 줄임
    # ImageNet 정규화(mean/std)는 tflite 모델 안에 들어 있음
    x = cv2.resize(rgb, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_AREA)
    return (x.astype(np.float32) / 255.0)[np.newaxis]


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
    if not cap.isOpened():
        raise IOError(f"영상을 열 수 없습니다: {path}")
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
def run(backbone, head, frames, realtime):
    feats = deque(maxlen=NUM_FRAMES)   # 최근 16프레임의 특징 (프레임마다 MobileNet은 한 번만)
    consec = 0                         # 임계값을 연속으로 넘은 횟수
    alarm = False
    n, t_start, t_proc = 0, time.perf_counter(), 0.0

    for rgb in frames:
        t0 = time.perf_counter()
        feats.append(backbone(preprocess(rgb))[0])   # (576,)
        n += 1

        # 16장이 다 찼고, 새 프레임이 4장 들어올 때마다 LSTM으로 1초 구간 판정
        if len(feats) == NUM_FRAMES and (n - NUM_FRAMES) % STREAM_STRIDE == 0:
            window = np.stack(feats)[np.newaxis]     # (1, 16, 576)
            p = float(head(window).ravel()[0])       # sigmoid가 모델 안에 있어서 바로 확률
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
    ap.add_argument("--backbone", default="mbv3s_fp32.tflite", help="MobileNet TFLite 파일 (fp32 또는 int8)")
    ap.add_argument("--lstm", default="lstm_head_fp32.tflite", help="LSTM head TFLite 파일")
    ap.add_argument("--video", default=None, help="영상 파일로 테스트할 때 경로")
    ap.add_argument("--width", type=int, default=640)    # 카메라 출력 640x360 (16:9) 그대로 받음
    ap.add_argument("--height", type=int, default=360)   # 전처리에서 화면 전체를 224x224로 줄임
    ap.add_argument("--threads", type=int, default=4, help="라즈베리파이4는 4코어")
    args = ap.parse_args()

    backbone = TFLiteModel(args.backbone, args.threads)
    head = TFLiteModel(args.lstm, args.threads)
    backbone(np.zeros((1, IMG_SIZE, IMG_SIZE, 3), np.float32))   # 첫 실행은 느려서 미리 한 번
    head(np.zeros((1, NUM_FRAMES, FEAT_DIM), np.float32))
    print(f"모델 불러옴: {args.backbone} + {args.lstm} | 임계값 {THRESHOLD}, 연속 {ALARM_CONSEC}번이면 경보")

    if args.video:
        run(backbone, head, video_frames(args.video), realtime=False)
    else:
        run(backbone, head, camera_frames(args.width, args.height), realtime=True)


if __name__ == "__main__":
    main()
