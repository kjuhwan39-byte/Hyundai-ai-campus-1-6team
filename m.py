#!/usr/bin/env python3
"""
[piA] 실시간 폭력 감지 — MobileNetV3-Small + LSTM (v2 · MIL · seed 44, ONNX) → 폭력이면 piB 로 '1' 전송 + 웹 모니터링

sw_main 최상위 폴더에서 실행합니다.
  python3 piA_mobilenetv3.py --pib 192.168.0.22                    # 카메라 → 판단 → piB 전송 + 웹
  python3 piA_mobilenetv3.py --pib 192.168.0.22 --video test.mp4   # 카메라 대신 영상 파일로 시험 (반복 재생)
  python3 piA_mobilenetv3.py                                       # piB 없이 웹 모니터링만
  python3 piA_mobilenetv3.py --pib 192.168.0.22 --thresh 0.5 --consec 1   # 코드 기본값(mnv3_lstm_pi.py)으로

판단 방식 (ai/mobilenetv3-small-lstm/pi/mnv3_lstm_pi.py 와 같음)
  카메라 모듈 3 → 초당 16장 → 프레임마다 backbone → 1초(16장) 구간을 0.25초씩 밀며 LSTM
  → 폭력 확률 ≥ --thresh 인 판단이 --consec 번 연속이면 경보(1)
  ※ 이 파일의 기본값은 README 의 시연 설정(임계값 0.31, 연속 3번)입니다.

piB 전송 (hw_main 브랜치 sender/sender.c 를 그대로 사용)
  - 최상위의 sender.c 를 gcc 로 빌드해 state_sender 를 실행 (sender.c 가 없으면 hw_main 브랜치에서 꺼내 옴)
  - state_sender 는 평소 0.1초마다 '0' 을 UDP 로 보내고, stdin 으로 '1' 을 넣으면 --pib-pulse 초 동안 '1' 을 보냄
  - 경보(1)인 동안 0.25초마다 '1' 을 넣으므로 piB 에는 계속 '1' 이 가고, 경보가 풀리면 '0' 으로 돌아감
  - piB(receiver.c) 는 0→1 로 바뀌는 순간에만 반응

웹 모니터링 (같은 WiFi 의 노트북/폰 브라우저에서 http://<piA IP>:8000)
  - 파이 CPU는 추론만: 웹 영상은 파이4 하드웨어 MJPEG 인코더(GPU 쪽)가 압축하고,
    자막·테두리·확률 막대는 노트북 브라우저가 그립니다.
  /          실시간 영상 + 결과 화면 + 확률 그래프 + piB 전송 상태
  /stream    원본 영상 (MJPEG, 자막 없음)
  /status    최신 결과 (JSON, "pib" 에 전송 상태)
  /events    결과가 나올 때마다 전송 (Server-Sent Events)

모델 폴더: ai/mobilenetv3-small-lstm/pi/models/<모델이름>/
    backbone.onnx, head.onnx, config.json   (권장: export_for_pi.py로 만든 것)
    또는 model.pt                            (onnx가 없으면 PyTorch로 실행, 느림)

설치 (파이)
  sudo apt install -y python3-picamera2 python3-opencv gcc
  pip install onnxruntime --break-system-packages
"""
import argparse
import collections
import csv
import io
import json
import os
import queue
import shutil
import socket
import subprocess
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import cv2
import numpy as np

REPO = Path(__file__).resolve().parent                              # sw_main 최상위 (이 파일이 있는 곳)
HERE = REPO / "ai" / "mobilenetv3-small-lstm" / "pi"                 # 원래 mnv3_lstm_pi.py 가 있는 곳 (models/)

ap = argparse.ArgumentParser(description="[piA] MobileNetV3-Small + LSTM 폭력 감지 → piB 전송 + 웹 모니터링")
ap.add_argument("--pib", default=None, help="piB IP. 주면 sender.c 로 경보 때 '1' 전송")
ap.add_argument("--pib-port", type=int, default=5005, help="piB UDP 포트 (receiver 기본 5005)")
ap.add_argument("--pib-pulse", type=float, default=0.5,
                help="'1' 을 넣을 때마다 '1' 을 보내는 시간(초). 판단 주기(0.25초)보다 길어야 경보 중 끊기지 않음")
ap.add_argument("--model", default="mnv3s_lstm_mil_v2_seed44",
                help="models/ 아래 폴더 이름 또는 경로 (backbone.onnx+head.onnx 또는 model.pt)")
ap.add_argument("--thresh", type=float, default=0.31,
                help="경보 임계값 (기본 0.31 = README 시연 설정. config.json 값을 쓰려면 음수, 예: --thresh -1)")
ap.add_argument("--consec", type=int, default=3,
                help="임계값 이상이 몇 번 연속이면 경보 (기본 3 = 약 0.75초 지속, 1 = 평가 때와 같은 '한 번이라도')")
ap.add_argument("--port", type=int, default=8000, help="웹 포트")
ap.add_argument("--width", type=int, default=640)
ap.add_argument("--height", type=int, default=480)
ap.add_argument("--threads", type=int, default=3, help="추론 CPU 스레드 (나머지 1개는 카메라·웹용)")
ap.add_argument("--stream-fps", type=float, default=15, help="웹 영상 fps")
ap.add_argument("--cpu-stream", action="store_true",
                help="웹 영상을 파이4 하드웨어 인코더 대신 CPU로 압축 (하드웨어 인코더가 안 될 때만)")
ap.add_argument("--stream-width", type=int, default=480, help="웹 영상 가로 크기 (작을수록 가벼움)")
ap.add_argument("--video", default=None, help="카메라 대신 쓸 영상 파일 (시험용, 반복 재생)")
ap.add_argument("--log", default="violence_log_mobilenetv3.csv", help="결과 기록 파일 (빈 값이면 안 함)")
args = ap.parse_args()

# ---------------------------------------------------------------- 모델
model_dir = Path(args.model)
if not model_dir.exists():
    model_dir = HERE / "models" / args.model
if not model_dir.exists():
    raise SystemExit(f"모델 폴더가 없습니다: {model_dir}")
cfg = {"num_frames": 16, "window_sec": 1.0, "img_size": 224, "stream_stride": 4, "threshold": 0.5,
       "mean": [0.485, 0.456, 0.406], "std": [0.229, 0.224, 0.225]}
if model_dir.is_dir() and (model_dir / "config.json").exists():
    cfg.update(json.loads((model_dir / "config.json").read_text()))
NUM_FRAMES, IMG_SIZE, STRIDE = cfg["num_frames"], cfg["img_size"], cfg["stream_stride"]
SAMPLE_FPS = NUM_FRAMES / cfg["window_sec"]
THRESH = args.thresh if args.thresh >= 0 else cfg["threshold"]
MEAN = np.array(cfg["mean"], np.float32).reshape(3, 1, 1)
STD = np.array(cfg["std"], np.float32).reshape(3, 1, 1)


class OnnxModel:
    def __init__(self, folder):
        import onnxruntime as ort
        opt = ort.SessionOptions()
        opt.intra_op_num_threads = args.threads
        opt.inter_op_num_threads = 1
        # 기본값은 스레드가 쉬지 않고 CPU를 붙잡고 기다림(spinning) → 카메라·웹 스레드가 밀려 전체가 느려짐
        opt.add_session_config_entry("session.intra_op.allow_spinning", "0")
        kw = dict(sess_options=opt, providers=["CPUExecutionProvider"])
        self.bb = ort.InferenceSession(str(folder / "backbone.onnx"), **kw)
        self.hd = ort.InferenceSession(str(folder / "head.onnx"), **kw)
        self.name = "ONNX Runtime"

    def feature(self, x):                       # (3, H, W) → (576,)
        return self.bb.run(None, {"frame": x[None]})[0][0]

    def logit(self, feats):                     # (16, 576) → float
        return float(self.hd.run(None, {"feats": feats[None]})[0].reshape(-1)[0])


class TorchModel:
    def __init__(self, path):
        import torch, torch.nn as nn, torchvision.models as tvm
        torch.set_num_threads(args.threads)

        class LSTMHead(nn.Module):
            def __init__(self):
                super().__init__()
                self.norm, self.drop = nn.LayerNorm(576), nn.Dropout(0.3)
                self.lstm, self.fc = nn.LSTM(576, 128, batch_first=True), nn.Linear(128, 1)

            def forward(self, x):
                _, (h, _) = self.lstm(self.drop(self.norm(x)))
                return self.fc(self.drop(h[-1])).squeeze(-1)

        class FullModel(nn.Module):
            def __init__(self):
                super().__init__()
                self.backbone = tvm.mobilenet_v3_small(weights=None)
                self.backbone.classifier = nn.Identity()
                self.head = LSTMHead()

        m = FullModel()
        m.load_state_dict(torch.load(path, map_location="cpu", weights_only=True), strict=True)
        self.m, self.torch, self.name = m.eval(), torch, "PyTorch"

    def feature(self, x):
        with self.torch.inference_mode():
            return self.m.backbone(self.torch.from_numpy(x)[None])[0].numpy()

    def logit(self, feats):
        with self.torch.inference_mode():
            return float(self.m.head(self.torch.from_numpy(feats)[None]).item())


def load_model():
    if model_dir.is_dir() and (model_dir / "backbone.onnx").exists():
        return OnnxModel(model_dir)
    pt = model_dir if model_dir.suffix == ".pt" else model_dir / "model.pt"
    if pt.exists():
        return TorchModel(pt)
    raise SystemExit(f"{model_dir} 에 backbone.onnx/head.onnx 또는 model.pt 가 없습니다.")


def prep(frame_bgr):
    """학습과 같은 전처리: BGR→RGB, 224×224 INTER_AREA, 0~1, ImageNet 정규화, (3, H, W)"""
    rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    rgb = cv2.resize(rgb, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_AREA)
    x = rgb.astype(np.float32).transpose(2, 0, 1) / 255.0
    return np.ascontiguousarray((x - MEAN) / STD)


# ---------------------------------------------------------------- 영상 입력
class JpegSink(io.BufferedIOBase):
    """하드웨어 MJPEG 인코더가 JPEG 한 장을 다 만들 때마다 write로 넘겨줌 → 웹 접속자에게 공유"""
    def writable(self):
        return True

    def write(self, buf):
        global latest_jpg, jpg_seq
        with jpg_cond:
            latest_jpg, jpg_seq = bytes(buf), jpg_seq + 1
            jpg_cond.notify_all()
        return len(buf)


class CameraSource:
    """카메라 모듈 3 (picamera2). RGB888은 메모리상 BGR 순서라 OpenCV와 같음
    main(640×480 RGB)  → 추론용 (CPU)
    lores(작은 YUV)    → 파이4 하드웨어 MJPEG 인코더 → 웹 영상 (CPU 거의 안 씀)"""
    def __init__(self):
        from picamera2 import Picamera2
        self.cam = Picamera2()
        self.hw = False
        sw = min(args.stream_width, args.width) // 16 * 16
        sh = int(sw * args.height / args.width) // 2 * 2
        streams = {"main": {"size": (args.width, args.height), "format": "RGB888"}}
        if not args.cpu_stream:
            streams["lores"] = {"size": (sw, sh), "format": "YUV420"}
        conf = self.cam.create_video_configuration(**streams, controls={"FrameRate": 30})
        self.cam.configure(conf)
        self.cam.start()
        if not args.cpu_stream:
            try:
                from picamera2.encoders import MJPEGEncoder
                from picamera2.outputs import FileOutput
                self.cam.start_encoder(MJPEGEncoder(), FileOutput(JpegSink()), name="lores")
                self.hw = True
                print(f"웹 영상: 하드웨어 MJPEG 인코더 ({sw}x{sh})", flush=True)
            except Exception as e:
                print(f"⚠ 하드웨어 인코더를 못 써서 CPU로 압축합니다: {e}", flush=True)
        try:
            self.cam.set_controls({"AfMode": 2})   # 카메라 모듈 3 연속 자동초점
        except Exception:
            pass
        time.sleep(1.0)

    def read(self):
        return self.cam.capture_array()

    def close(self):
        if self.hw:
            try:
                self.cam.stop_encoder()
            except Exception:
                pass
        self.cam.stop()


class VideoSource:
    """영상 파일 (시험용). 실제 속도로 재생하고 끝나면 처음부터 반복"""
    hw = False

    def __init__(self, path):
        self.cap = cv2.VideoCapture(path)
        if not self.cap.isOpened():
            raise IOError(f"영상을 열 수 없습니다: {path}")
        self.dt = 1.0 / (self.cap.get(cv2.CAP_PROP_FPS) or 30)
        self.next_t = time.time()

    def read(self):
        time.sleep(max(0.0, self.next_t - time.time()))
        self.next_t = max(self.next_t + self.dt, time.time() - self.dt)
        ok, f = self.cap.read()
        if not ok:
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            ok, f = self.cap.read()
        return f

    def close(self):
        self.cap.release()


# ---------------------------------------------------------------- piB 로 전송 (hw_main 의 sender.c 그대로 사용)
def find_sender_src():
    """sender.c 위치: 최상위 sender.c → sender/sender.c → (없으면) hw_main 브랜치에서 꺼내 최상위에 저장"""
    for p in (REPO / 'sender.c', REPO / 'sender' / 'sender.c'):
        if p.exists():
            return p
    for ref in ('origin/hw_main', 'hw_main'):
        try:
            r = subprocess.run(['git', '-C', str(REPO), 'show', f'{ref}:sender/sender.c'], capture_output=True)
        except FileNotFoundError:
            break                                   # git 이 없음
        if r.returncode == 0 and r.stdout.strip():
            dst = REPO / 'sender.c'
            dst.write_bytes(r.stdout)
            print(f'sender.c 가 없어서 {ref} 브랜치의 sender/sender.c 를 {dst} 로 꺼냈습니다.', flush=True)
            return dst
    raise SystemExit('sender.c 를 찾을 수 없습니다. sw_main 최상위에서 아래를 실행한 뒤 다시 시도하세요.\n'
                     '  git fetch origin hw_main && git show origin/hw_main:sender/sender.c > sender.c')


def build_sender():
    src, exe = find_sender_src(), REPO / 'state_sender'
    if not exe.exists() or exe.stat().st_mtime < src.stat().st_mtime:
        if not shutil.which('gcc'):
            raise SystemExit('gcc 가 없습니다: sudo apt install -y gcc')
        print(f'sender.c 빌드: {src} → {exe}', flush=True)
        if subprocess.run(['gcc', '-O2', '-Wall', '-o', str(exe), str(src), '-lpthread']).returncode != 0:
            raise SystemExit('sender.c 빌드 실패')
    return exe


class PiBSender:
    """state_sender(sender.c) 를 실행해 두고, 폭력일 때 stdin 으로 '1' 을 넣음.
    (sender.c 는 입력이 파이프면 한 줄씩 읽어 첫 글자가 '1' 이면 pulse 초 동안 '1' 전송, 부를 때마다 연장)
      평소       : sender 가 0.1초마다 '0' 전송 (piB 는 이것으로 연결을 확인)
      danger()   : 지금부터 pulse 초 동안 '1' 전송
      close()    : stdin 을 닫음 → sender 가 입력 끝(EOF)을 보고 스스로 종료"""

    def __init__(self, host, port, pulse):
        try:
            self.ip = socket.gethostbyname(host)        # sender.c 는 숫자 IP 만 받으므로 이름이면 IP 로 바꿈
        except OSError:
            raise SystemExit(f'piB 주소를 찾을 수 없습니다: {host}')
        self.port, self.pulse = port, pulse
        self.exe = build_sender()
        self.lock = threading.Lock()
        self.until = 0.0            # 이 시각까지 sender 가 '1' 을 보내는 중
        self.signals = 0            # piB 입장에서 0→1 이 된 횟수
        self.last = ''              # 마지막 0→1 시각
        self._start()
        time.sleep(0.2)
        if self.proc.poll() is not None:
            raise SystemExit('sender 실행에 실패했습니다. 위 메시지를 확인하세요.')

    def _start(self):
        # start_new_session: Ctrl+C 가 sender 에 바로 가지 않게 → 종료할 때 stdin 을 닫아 순서대로 정리
        self.proc = subprocess.Popen([str(self.exe), self.ip, '--port', str(self.port), '-p', f'{self.pulse:g}'],
                                     stdin=subprocess.PIPE, text=True, start_new_session=True)

    def danger(self):
        with self.lock:
            if self.proc.poll() is not None:
                print('⚠ sender 가 종료되어 다시 실행합니다.', flush=True)
                self._start()
            try:
                self.proc.stdin.write('1\n')
                self.proc.stdin.flush()
            except (BrokenPipeError, OSError, ValueError) as e:
                print(f'⚠ piB 로 위험 신호를 넣지 못했습니다: {e}', flush=True)
                return
            now = time.time()
            if now >= self.until:
                self.signals += 1
                self.last = time.strftime('%H:%M:%S')
            self.until = now + self.pulse

    def status(self):
        with self.lock:
            return {'target': f'{self.ip}:{self.port}', 'alive': self.proc.poll() is None,
                    'value': '1' if time.time() < self.until else '0',
                    'signals': self.signals, 'last': self.last}

    def close(self):
        with self.lock:
            try:
                self.proc.stdin.close()
                self.proc.wait(timeout=2)
            except Exception:
                self.proc.kill()


# ---------------------------------------------------------------- 공유 상태
running = True
frame_lock = threading.Lock()
latest_frame = None
state_cond = threading.Condition()
state = {"violence": 0, "prob": 0.0, "seq": 0, "time": "", "ms": 0, "fps": 0.0,
         "ready": False, "thresh": THRESH, "consec": args.consec, "history": [], "pib": None}
frame_q = queue.Queue(maxsize=int(SAMPLE_FPS * 2))
jpg_cond = threading.Condition()          # 웹 영상: JPEG는 한 번만 만들어 모든 접속자에게 보냄
latest_jpg, jpg_seq, viewers = None, 0, 0   # 초당 16장 샘플 (밀리면 2초치까지 보관)
sender = None                             # PiBSender (--pib 를 줬을 때만)


def capture_loop(src):
    global latest_frame
    while running:
        f = src.read()
        if f is not None:
            with frame_lock:
                latest_frame = f


def encoder_loop():
    """(하드웨어 인코더를 못 쓸 때만) 접속자가 있을 때 JPEG 한 장을 CPU로 만들어 공유"""
    global latest_jpg, jpg_seq
    while running:
        t0 = time.time()
        with frame_lock:
            f = latest_frame
        if viewers > 0 and f is not None:
            h, w = f.shape[:2]
            if w > args.stream_width:
                f = cv2.resize(f, (args.stream_width, int(h * args.stream_width / w)), interpolation=cv2.INTER_AREA)
            ok, jpg = cv2.imencode(".jpg", f, [cv2.IMWRITE_JPEG_QUALITY, 70])
            if ok:
                with jpg_cond:
                    latest_jpg, jpg_seq = jpg.tobytes(), jpg_seq + 1
                    jpg_cond.notify_all()
        time.sleep(max(0.0, 1.0 / min(args.stream_fps, 8) - (time.time() - t0)))   # CPU 압축은 최대 8fps


def sampler_loop():
    """1/16초마다 최신 프레임 하나를 판단 대기열에 넣음 (학습의 초당 16장과 같게)"""
    interval = 1.0 / SAMPLE_FPS
    next_t = time.time()
    while running:
        time.sleep(max(0.0, next_t - time.time()))
        next_t += interval
        if next_t < time.time() - interval:
            next_t = time.time() + interval
        with frame_lock:
            f = latest_frame
        if f is None:
            continue
        try:
            frame_q.put_nowait(f)
        except queue.Full:                  # 추론이 실시간을 못 따라감 → 구간을 처음부터 다시 모음
            with frame_q.mutex:
                frame_q.queue.clear()
            frame_q.put_nowait(("reset", None))


def infer_loop(model):
    feats = collections.deque(maxlen=NUM_FRAMES)
    since_last, run = 0, 0
    hist = collections.deque(maxlen=120)            # 그래프용 최근 30초 (0.25초 × 120)
    fps_t = collections.deque(maxlen=32)
    log = writer = None
    if args.log:
        new = not os.path.exists(args.log)
        log = open(args.log, "a", newline="", encoding="utf-8")
        writer = csv.writer(log)
        if new:
            writer.writerow(["time", "violence", "prob", "process_ms", "pib"])
    while running:
        try:
            f = frame_q.get(timeout=1.0)
        except queue.Empty:
            continue
        if isinstance(f, tuple):
            feats.clear(); since_last = 0
            print("⚠ 추론이 느려 프레임이 밀렸습니다. 구간을 다시 모읍니다. (--threads 확인)", flush=True)
            continue
        t0 = time.perf_counter()
        feats.append(model.feature(prep(f)))
        fps_t.append(time.time())
        since_last += 1
        if len(feats) < NUM_FRAMES or since_last < STRIDE:
            continue
        since_last = 0
        p = 1.0 / (1.0 + np.exp(-model.logit(np.stack(feats).astype(np.float32))))
        run = run + 1 if p >= THRESH else 0
        v = int(run >= args.consec)
        if v and sender:
            sender.danger()                     # ★ 경보(1) → piB 로 '1'
        pib = sender.status() if sender else None
        ms = int((time.perf_counter() - t0) * 1000)
        fps = (len(fps_t) - 1) / (fps_t[-1] - fps_t[0]) if len(fps_t) > 1 else 0.0
        now = time.strftime("%H:%M:%S")
        hist.append(round(float(p), 4))
        with state_cond:
            state.update(violence=v, prob=round(float(p), 4), time=now, ms=ms, fps=round(fps, 1),
                         ready=True, history=list(hist), pib=pib)
            state["seq"] += 1
            state_cond.notify_all()
        mark = ("  <-- 폭력 감지" + (" → piB 1" if sender else "")) if v else ""
        print(f"{now}  {v}  폭력 {p:.3f}  연속 {run}  ({ms} ms, {fps:.1f} fps)" + mark, flush=True)
        if writer:
            writer.writerow([now, v, f"{p:.4f}", ms, pib["value"] if pib else ""])
            log.flush()


# ---------------------------------------------------------------- 웹
PAGE = """<!doctype html><html lang="ko"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>piA MobileNetV3-Small + LSTM</title>
<style>body{margin:0;background:#111;color:#eee;font-family:sans-serif;text-align:center}
#s{font-size:28px;margin:12px auto;padding:10px;border-radius:8px;max-width:640px}
.v1{background:#b00020}.v0{background:#1b5e20}#d{color:#aaa;margin:6px}
#w{position:relative;display:inline-block;max-width:100%;width:640px;margin-top:4px}
#w img{width:100%;display:block;border-radius:6px}
#b{position:absolute;inset:0;border:0 solid #f00;border-radius:6px;pointer-events:none}
#w.alarm #b{border-width:8px}
#t{position:absolute;left:3%;top:4%;font:bold 26px sans-serif;color:#0c0;text-shadow:0 0 4px #000,0 0 4px #000}
#w.alarm #t{color:#f33}
#bar{position:absolute;left:2%;right:2%;bottom:3%;height:12px;background:rgba(0,0,0,.4);border-radius:6px}
#fill{height:100%;width:0;background:#0c0;border-radius:6px}#w.alarm #fill{background:#f33}
#th{position:absolute;top:-5px;bottom:-5px;width:2px;background:#fff}
canvas{width:100%;max-width:640px;height:120px;background:#1c1c1c;border-radius:6px;margin-top:8px}
h1{font-size:15px;font-weight:600;color:#9aa;margin:10px 0 0}
#p{display:inline-block;margin:6px;padding:6px 12px;border-radius:6px;background:#222;border:1px solid #333}
#p.on{background:#b00020;border-color:#f44}#p.off{color:#888}#p.dead{background:#5c4312}</style></head><body>
<h1>piA · MobileNetV3-Small + LSTM (v2)</h1>
<div id="s" class="v0">연결 중...</div>
<div id="w"><img src="/stream"><div id="b"></div><div id="t">WARMING UP...</div>
<div id="bar"><div id="fill"></div><div id="th"></div></div></div>
<div id="d"></div><div id="p" class="off">piB 상태 확인 중...</div><br><canvas id="c" width="640" height="120"></canvas>
<script>
const $=id=>document.getElementById(id),s=$('s'),d=$('d'),w=$('w'),c=$('c'),g=c.getContext('2d');
function draw(h,thr){g.clearRect(0,0,c.width,c.height);
 const y=v=>c.height-4-v*(c.height-8);
 g.strokeStyle='#888';g.setLineDash([4,4]);g.beginPath();g.moveTo(0,y(thr));g.lineTo(c.width,y(thr));g.stroke();g.setLineDash([]);
 g.strokeStyle='#4fc3f7';g.lineWidth=2;g.beginPath();
 h.forEach((v,i)=>{const x=c.width-(h.length-1-i)*(c.width/119);i?g.lineTo(x,y(v)):g.moveTo(x,y(v));});g.stroke();}
function pib(p){const pb=$('p');
 if(!p){pb.className='off';pb.textContent='piB 전송 안 함 (--pib 없이 실행)';return;}
 pb.className=!p.alive?'dead':p.value==='1'?'on':'';
 pb.textContent='piB '+p.target+'  →  '+p.value+(p.alive?'':'  ⚠ sender 종료됨')
  +'  |  위험 신호 '+p.signals+'회'+(p.last?' (마지막 '+p.last+')':'');}
const es=new EventSource('/events');
es.onmessage=e=>{const r=JSON.parse(e.data),pct=(r.prob*100).toFixed(0);
 s.className='v'+r.violence; w.className=r.violence?'alarm':'';
 s.textContent=(r.violence?'폭력 감지 (1)  ':'정상 (0)  ')+'폭력 확률 '+pct+'%';
 $('t').textContent=(r.violence?'VIOLENCE ':'NORMAL  violence ')+pct+'%';
 $('fill').style.width=pct+'%'; $('th').style.left=(r.thresh*100)+'%';
 d.textContent=r.time+'  |  추론 '+r.fps+' fps · '+r.ms+' ms  |  임계값 '+r.thresh+' · 연속 '+r.consec+'번';
 draw(r.history,r.thresh); pib(r.pib);};
es.onerror=()=>{s.textContent='연결 끊김 - 재연결 중...';s.className='v0'};
</script></body></html>"""



class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def _send(self, code, ctype, body):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Cache-Control", "no-cache")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        try:
            if self.path == "/":
                self._send(200, "text/html; charset=utf-8", PAGE.encode("utf-8"))
            elif self.path == "/status":
                with state_cond:
                    st = {k: v for k, v in state.items() if k != "history"}
                if sender:
                    st["pib"] = sender.status()     # 판단 사이에도 최신 전송 상태
                self._send(200, "application/json", json.dumps(st).encode())
            elif self.path == "/events":
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Cache-Control", "no-cache")
                self.end_headers()
                last = -1
                while running:
                    with state_cond:
                        state_cond.wait_for(lambda: state["seq"] != last or not running, timeout=5)
                        st = dict(state)
                    if st["seq"] != last and st["ready"]:
                        last = st["seq"]
                        self.wfile.write(f"data: {json.dumps(st)}\n\n".encode())
                    else:
                        self.wfile.write(b": keepalive\n\n")
                    self.wfile.flush()
            elif self.path == "/stream":
                self.send_response(200)
                self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
                self.send_header("Cache-Control", "no-cache")
                self.end_headers()
                global viewers
                with jpg_cond:
                    viewers += 1
                try:
                    last, gap, next_t = -1, 1.0 / args.stream_fps, 0.0
                    while running:
                        time.sleep(max(0.0, next_t - time.time()))
                        next_t = time.time() + gap
                        with jpg_cond:
                            jpg_cond.wait_for(lambda: jpg_seq != last or not running, timeout=2)
                            jpg, last = latest_jpg, jpg_seq
                        if jpg is None:
                            continue
                        self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: "
                                         + str(len(jpg)).encode() + b"\r\n\r\n" + jpg + b"\r\n")
                        self.wfile.flush()
                finally:
                    with jpg_cond:
                        viewers -= 1
            else:
                self._send(404, "text/plain", b"not found")
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            pass


def local_ip():
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("8.8.8.8", 80))
        ip = s.getsockname()[0]
        s.close()
        return ip
    except OSError:
        return "<파이 IP>"


def main():
    global running, sender
    src = server = None
    try:
        if args.pib:
            sender = PiBSender(args.pib, args.pib_port, args.pib_pulse)   # 먼저 띄워서 piB 에 '0' 이 바로 가게
            print(f"piB {args.pib}:{args.pib_port} 로 '0' 전송 시작 (경보면 '1', 한 번에 {args.pib_pulse:g}초)", flush=True)
        else:
            print("⚠ --pib 가 없어 piB 로 보내지 않습니다. (웹 모니터링만)", flush=True)

        print(f"모델 불러오는 중: {model_dir}", flush=True)
        model = load_model()
        t0 = time.perf_counter()
        feat = model.feature(np.zeros((3, IMG_SIZE, IMG_SIZE), np.float32))     # 첫 실행은 느려서 미리
        model.logit(np.zeros((NUM_FRAMES, feat.shape[0]), np.float32))
        print(f"{model.name} 준비 ({(time.perf_counter() - t0) * 1000:.0f} ms) | 초당 {SAMPLE_FPS:g}장, "
              f"{NUM_FRAMES}장 구간을 {STRIDE}장마다 판정 | 임계값 {THRESH} · 연속 {args.consec}번", flush=True)

        src = VideoSource(args.video) if args.video else CameraSource()
        loops = [(capture_loop, (src,)), (sampler_loop, ()), (infer_loop, (model,))]
        if not src.hw:
            loops.append((encoder_loop, ()))
        for target, a in loops:
            threading.Thread(target=target, args=a, daemon=True).start()

        server = ThreadingHTTPServer(("0.0.0.0", args.port), Handler)
        server.daemon_threads = True
        print(f"브라우저에서  http://{local_ip()}:{args.port}  으로 접속하세요. (종료: Ctrl+C)", flush=True)
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        running = False
        with state_cond:
            state_cond.notify_all()
        with jpg_cond:
            jpg_cond.notify_all()
        if server:
            server.server_close()
        if src:
            src.close()
        if sender:
            sender.close()
        print("종료했습니다.")


if __name__ == "__main__":
    main()