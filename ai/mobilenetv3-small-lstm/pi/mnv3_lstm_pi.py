#!/usr/bin/env python3
"""
[Pi A] 실시간 폭력 감지 — MobileNetV3-Small + LSTM (v2 · MIL · seed 44)

카메라 모듈 3 → 초당 16장 → 프레임마다 backbone → 1초(16장) 구간을 0.25초씩 밀며 LSTM
→ 폭력 확률이 임계값 이상이면 경보 → (선택) 최상위 폴더의 sender.c로 Pi B에 "1" 전송
학습 노트북(violence_segment_window_mil_v2)의 실시간 평가(stream_probs)와 같은 방식입니다.

브라우저에서 http://<파이 IP>:8000 으로 영상과 확률 그래프를 봅니다.
  - 파이 CPU는 추론만: 웹 영상은 파이4 하드웨어 MJPEG 인코더(GPU 쪽)가 압축하고,
    자막·테두리·확률 막대는 노트북 브라우저가 그립니다.
  /          실시간 영상 + 결과 화면
  /stream    원본 영상 (MJPEG, 자막 없음)
  /status    최신 결과 (JSON)
  /events    결과가 나올 때마다 전송 (Server-Sent Events)

폴더 구조 (저장소 최상위 = ~/Hyundai-ai-campus-1-6team)
  sender.c
  ai/mobilenetv3-small-lstm/pi/mnv3_lstm_pi.py          ← 이 파일
  ai/mobilenetv3-small-lstm/pi/models/<모델이름>/
      backbone.onnx, head.onnx, config.json   (권장: export_for_pi.py로 만든 것)
      또는 model.pt                            (onnx가 없으면 PyTorch로 실행, 느림)

설치 (파이)
  sudo apt install -y python3-picamera2 python3-opencv gcc
  pip install onnxruntime --break-system-packages

실행
  python3 mnv3_lstm_pi.py                                    # 카메라, 웹만
  python3 mnv3_lstm_pi.py --pib 192.168.0.22                 # + Pi B로 위험 신호 전송
  python3 mnv3_lstm_pi.py --video test.mp4                   # 카메라 대신 영상 파일로 시험
  python3 mnv3_lstm_pi.py --model <모델이름> --thresh 0.6 --consec 3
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

HERE = Path(__file__).resolve().parent


def find_repo_root():
    for p in [HERE, *HERE.parents]:
        if (p / "sender.c").exists():
            return p
    return Path.home() / "Hyundai-ai-campus-1-6team"


REPO = find_repo_root()

ap = argparse.ArgumentParser(description="Pi A 실시간 폭력 감지 (MobileNetV3-Small + LSTM)")
ap.add_argument("--model", default="mnv3s_lstm_mil_v2_seed44",
                help="models/ 아래 폴더 이름 또는 경로 (backbone.onnx+head.onnx 또는 model.pt)")
ap.add_argument("--thresh", type=float, default=None, help="경보 임계값 (기본: config.json, 없으면 0.5)")
ap.add_argument("--consec", type=int, default=1,
                help="임계값 이상이 몇 번 연속이면 경보 (1 = 평가 때와 같은 '한 번이라도', 3 = 약 0.75초 지속)")
ap.add_argument("--pib", default=None, help="Pi B IP. 주면 sender.c로 경보 때 '1' 전송")
ap.add_argument("--pib-port", type=int, default=5005)
ap.add_argument("--port", type=int, default=8000, help="웹 포트")
ap.add_argument("--width", type=int, default=640)
ap.add_argument("--height", type=int, default=480)
ap.add_argument("--threads", type=int, default=3, help="추론 CPU 스레드 (나머지 1개는 카메라·웹용)")
ap.add_argument("--stream-fps", type=float, default=15, help="웹 영상 fps")
ap.add_argument("--cpu-stream", action="store_true",
                help="웹 영상을 파이4 하드웨어 인코더 대신 CPU로 압축 (하드웨어 인코더가 안 될 때만)")
ap.add_argument("--stream-width", type=int, default=480, help="웹 영상 가로 크기 (작을수록 가벼움)")
ap.add_argument("--video", default=None, help="카메라 대신 쓸 영상 파일 (시험용, 반복 재생)")
ap.add_argument("--log", default="violence_log.csv", help="결과 기록 파일 (빈 값이면 안 함)")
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
THRESH = args.thresh if args.thresh is not None else cfg["threshold"]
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


# ---------------------------------------------------------------- Pi B로 전송 (sender.c 재사용)
class PiBSender:
    """최상위 sender.c를 빌드해 실행하고, 경보 때 stdin으로 '1'을 넣음.
    sender는 평소 '0'을 0.1초마다 보내고, '1'을 받으면 0.5초 동안 '1'을 보냄.
    경보가 이어지는 동안 0.25초마다 '1'을 넣으므로 Pi B에는 계속 '1'이 감."""
    def __init__(self, ip, port):
        src, exe = REPO / "sender.c", REPO / "state_sender"
        if not src.exists():
            raise SystemExit(f"sender.c 가 없습니다: {src}")
        if not exe.exists() or exe.stat().st_mtime < src.stat().st_mtime:
            if not shutil.which("gcc"):
                raise SystemExit("gcc가 없습니다: sudo apt install -y gcc")
            print(f"sender.c 빌드: {exe}", flush=True)
            subprocess.run(["gcc", "-O2", "-Wall", "-o", str(exe), str(src), "-lpthread"], check=True)
        self.proc = subprocess.Popen([str(exe), ip, "--port", str(port)], stdin=subprocess.PIPE, text=True)

    def danger(self):
        try:
            self.proc.stdin.write("1\n")
            self.proc.stdin.flush()
        except (BrokenPipeError, ValueError):
            print("⚠ sender가 종료되어 신호를 보내지 못했습니다.", flush=True)

    def close(self):
        try:
            self.proc.stdin.close()        # EOF → sender 종료
            self.proc.wait(timeout=2)
        except Exception:
            self.proc.kill()


# ---------------------------------------------------------------- 공유 상태
running = True
frame_lock = threading.Lock()
latest_frame = None
state_cond = threading.Condition()
state = {"violence": 0, "prob": 0.0, "seq": 0, "time": "", "ms": 0, "fps": 0.0,
         "ready": False, "thresh": THRESH, "consec": args.consec, "history": []}
frame_q = queue.Queue(maxsize=int(SAMPLE_FPS * 2))
jpg_cond = threading.Condition()          # 웹 영상: JPEG는 한 번만 만들어 모든 접속자에게 보냄
latest_jpg, jpg_seq, viewers = None, 0, 0   # 초당 16장 샘플 (밀리면 2초치까지 보관)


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


def infer_loop(model, sender):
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
            writer.writerow(["time", "violence", "prob", "process_ms"])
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
            sender.danger()
        ms = int((time.perf_counter() - t0) * 1000)
        fps = (len(fps_t) - 1) / (fps_t[-1] - fps_t[0]) if len(fps_t) > 1 else 0.0
        now = time.strftime("%H:%M:%S")
        hist.append(round(float(p), 4))
        with state_cond:
            state.update(violence=v, prob=round(float(p), 4), time=now, ms=ms, fps=round(fps, 1),
                         ready=True, history=list(hist))
            state["seq"] += 1
            state_cond.notify_all()
        print(f"{now}  {v}  폭력 {p:.3f}  ({ms} ms, {fps:.1f} fps)" + ("  <-- 폭력 감지" if v else ""),
              flush=True)
        if writer:
            writer.writerow([now, v, f"{p:.4f}", ms])
            log.flush()


# ---------------------------------------------------------------- 웹
PAGE = """<!doctype html><html lang="ko"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>Elevator Violence Detection</title>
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
canvas{width:100%;max-width:640px;height:120px;background:#1c1c1c;border-radius:6px;margin-top:8px}</style></head><body>
<div id="s" class="v0">연결 중...</div>
<div id="w"><img src="/stream"><div id="b"></div><div id="t">WARMING UP...</div>
<div id="bar"><div id="fill"></div><div id="th"></div></div></div>
<div id="d"></div><canvas id="c" width="640" height="120"></canvas>
<script>
const $=id=>document.getElementById(id),s=$('s'),d=$('d'),w=$('w'),c=$('c'),g=c.getContext('2d');
function draw(h,thr){g.clearRect(0,0,c.width,c.height);
 const y=v=>c.height-4-v*(c.height-8);
 g.strokeStyle='#888';g.setLineDash([4,4]);g.beginPath();g.moveTo(0,y(thr));g.lineTo(c.width,y(thr));g.stroke();g.setLineDash([]);
 g.strokeStyle='#4fc3f7';g.lineWidth=2;g.beginPath();
 h.forEach((v,i)=>{const x=c.width-(h.length-1-i)*(c.width/119);i?g.lineTo(x,y(v)):g.moveTo(x,y(v));});g.stroke();}
const es=new EventSource('/events');
es.onmessage=e=>{const r=JSON.parse(e.data),pct=(r.prob*100).toFixed(0);
 s.className='v'+r.violence; w.className=r.violence?'alarm':'';
 s.textContent=(r.violence?'폭력 감지 (1)  ':'정상 (0)  ')+'폭력 확률 '+pct+'%';
 $('t').textContent=(r.violence?'VIOLENCE ':'NORMAL  violence ')+pct+'%';
 $('fill').style.width=pct+'%'; $('th').style.left=(r.thresh*100)+'%';
 d.textContent=r.time+'  |  추론 '+r.fps+' fps · '+r.ms+' ms  |  임계값 '+r.thresh+' · 연속 '+r.consec+'번';
 draw(r.history,r.thresh);};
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
                    body = json.dumps({k: v for k, v in state.items() if k != "history"})
                self._send(200, "application/json", body.encode())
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
    global running
    print(f"모델 불러오는 중: {model_dir}", flush=True)
    model = load_model()
    t0 = time.perf_counter()
    feat = model.feature(np.zeros((3, IMG_SIZE, IMG_SIZE), np.float32))     # 첫 실행은 느려서 미리
    model.logit(np.zeros((NUM_FRAMES, feat.shape[0]), np.float32))
    print(f"{model.name} 준비 ({(time.perf_counter() - t0) * 1000:.0f} ms) | 초당 {SAMPLE_FPS:g}장, "
          f"{NUM_FRAMES}장 구간을 {STRIDE}장마다 판정 | 임계값 {THRESH} · 연속 {args.consec}번", flush=True)

    sender = PiBSender(args.pib, args.pib_port) if args.pib else None
    src = VideoSource(args.video) if args.video else CameraSource()
    loops = [(capture_loop, (src,)), (sampler_loop, ()), (infer_loop, (model, sender))]
    if not src.hw:
        loops.append((encoder_loop, ()))
    for target, a in loops:
        threading.Thread(target=target, args=a, daemon=True).start()

    server = ThreadingHTTPServer(("0.0.0.0", args.port), Handler)
    server.daemon_threads = True
    print(f"브라우저에서  http://{local_ip()}:{args.port}  으로 접속하세요. (종료: Ctrl+C)", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        running = False
        with state_cond:
            state_cond.notify_all()
        with jpg_cond:
            jpg_cond.notify_all()
        server.server_close()
        src.close()
        if sender:
            sender.close()
        print("종료했습니다.")


if __name__ == "__main__":
    main()
