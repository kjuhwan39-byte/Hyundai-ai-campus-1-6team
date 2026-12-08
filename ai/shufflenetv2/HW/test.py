"""라즈베리파이 + Camera Module 3 실시간 폭력 탐지 + 웹 스트리밍 (M2: runs/mydata_ft_stage2/best.pt -> TFLite)

같은 폴더에 필요: backbone_float32.tflite, head_lstm_float32.tflite, config.json

설치 (Raspberry Pi OS Bookworm 64bit):
  sudo apt install -y python3-picamera2 python3-opencv
  python3 -m venv --system-site-packages ~/vd-venv      # picamera2는 apt 패키지라 system-site-packages 필요
  source ~/vd-venv/bin/activate
  python -m pip install ai-edge-litert                   # 안 되면: python -m pip install tflite-runtime

실행:
  python test.py                      # 브라우저에서 http://<파이IP>:8000 접속
  python test.py --port 8080 --threshold 0.5 --consecutive 3
  python test.py --source video.mp4   # 카메라 대신 영상 파일 (PC에서 테스트용, 반복 재생)
  파이 IP 확인: hostname -I

동작: 0.1초(10fps)마다 카메라 프레임 1장 -> letterbox 224 -> ShuffleNetV2(TFLite) 특징 ->
최근 12장(1.2초) 특징을 LSTM(TFLite)에 넣어 폭력 확률 -> 확률/판정을 영상 위에 그려 웹(MJPEG)으로 전송.
임계값 이상이 --consecutive 번 연속이면 경보(on_alarm).
"""
import argparse
import json
import threading
import time
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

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

HERE = Path(__file__).resolve().parent


# --------------------------------------------------------------------------- 모델
def letterbox(bgr, size, pad=114):
    """학습 코드 prepare_frame(resize='letterbox')와 동일: RGB, 비율 유지, 회색(114) 패딩."""
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    h, w = rgb.shape[:2]
    scale = size / max(h, w)
    nw, nh = max(1, round(w * scale)), max(1, round(h * scale))
    resized = cv2.resize(rgb, (nw, nh), interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR)
    canvas = np.full((size, size, 3), pad, dtype=np.uint8)
    top, left = (size - nh) // 2, (size - nw) // 2
    canvas[top:top + nh, left:left + nw] = resized
    return canvas


class Model:
    def __init__(self, model_dir: Path, int8=False, threads=4):
        self.cfg = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
        bb_name = "backbone_dynamic_int8.tflite" if int8 else "backbone_float32.tflite"
        self.bb = Interpreter(model_path=str(model_dir / bb_name), num_threads=threads)
        self.hd = Interpreter(model_path=str(model_dir / "head_lstm_float32.tflite"), num_threads=threads)
        for it in (self.bb, self.hd):
            it.allocate_tensors()
        self.bb_in, self.bb_out = self.bb.get_input_details()[0]["index"], self.bb.get_output_details()[0]["index"]
        self.hd_in, self.hd_out = self.hd.get_input_details()[0]["index"], self.hd.get_output_details()[0]["index"]
        self.S, self.T = self.cfg["size"], self.cfg["T"]
        self.thr = float(self.cfg["threshold"])
        print(f"모델: {bb_name} + head_lstm | T={self.T} @ {self.cfg['sample_fps']}fps | 임계값 {self.thr:.3f}")

    def feature(self, bgr):
        img = letterbox(bgr, self.S, self.cfg.get("pad_value", 114))[None].astype(np.float32)
        self.bb.set_tensor(self.bb_in, img)
        self.bb.invoke()
        return self.bb.get_tensor(self.bb_out).reshape(-1).copy()

    def prob(self, feats):  # [T,1024] -> 폭력 확률
        self.hd.reset_all_variables()  # 변환된 LSTM은 상태가 이어지므로 매번 초기화 (필수)
        self.hd.set_tensor(self.hd_in, np.asarray(feats, np.float32)[None])
        self.hd.invoke()
        return float(self.hd.get_tensor(self.hd_out).reshape(-1)[0])


# --------------------------------------------------------------------------- 카메라
class PiCamera:
    """Camera Module 3 (picamera2). 최신 프레임을 BGR numpy로 반환."""

    def __init__(self, width, height, autofocus=True):
        from picamera2 import Picamera2
        self.cam = Picamera2()
        # picamera2의 "RGB888"은 메모리상 B,G,R 순서 -> OpenCV BGR과 같음
        conf = self.cam.create_video_configuration(main={"size": (width, height), "format": "RGB888"},
                                                   buffer_count=4)
        self.cam.configure(conf)
        self.cam.start()
        if autofocus:
            try:
                from libcamera import controls
                self.cam.set_controls({"AfMode": controls.AfModeEnum.Continuous})
            except Exception as e:  # 오토포커스 없는 카메라
                print(f"(오토포커스 설정 생략: {e})")
        time.sleep(1.0)

    def read(self):
        return self.cam.capture_array("main")

    def close(self):
        self.cam.stop()


class FileOrUsbCamera:
    """테스트용: 영상 파일(반복 재생, 원래 속도) 또는 USB 카메라 번호."""

    def __init__(self, source, width, height):
        self.is_file = not str(source).isdigit()
        self.cap = cv2.VideoCapture(source if self.is_file else int(source))
        if not self.cap.isOpened():
            raise SystemExit(f"열기 실패: {source}")
        if not self.is_file:
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        fps = self.cap.get(cv2.CAP_PROP_FPS)
        self.fps = fps if 1 <= fps <= 240 else 30.0
        self.t0, self.n = time.time(), 0

    def read(self):
        if self.is_file:  # 실제 시간에 맞춰 프레임을 건너뜀 (카메라처럼 동작)
            target = int((time.time() - self.t0) * self.fps)
            while self.n <= target:
                if not self.cap.grab():  # 끝나면 처음부터 다시
                    self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    self.t0, self.n, target = time.time(), 0, 0
                    if not self.cap.grab():
                        return None
                self.n += 1
            ok, frame = self.cap.retrieve()
            return frame if ok else None
        ok, frame = self.cap.read()
        return frame if ok else None

    def close(self):
        self.cap.release()


# --------------------------------------------------------------------------- 추론 루프
class State:
    def __init__(self):
        self.lock = threading.Lock()
        self.cond = threading.Condition(self.lock)
        self.jpeg = None
        self.seq = 0
        self.info = {"prob": None, "violence": False, "alarm": False, "fps": 0.0,
                     "backbone_ms": 0.0, "head_ms": 0.0, "buffer": 0, "alarms": []}

    def publish(self, jpeg, info):
        with self.cond:
            self.jpeg, self.info = jpeg, info
            self.seq += 1
            self.cond.notify_all()


def on_alarm(prob):
    """경보 동작을 여기에 연결 (부저/GPIO, 엘리베이터 제어, 신고 등)."""
    print(f"[경보] 폭력 의심! p={prob:.3f}  {time.strftime('%H:%M:%S')}", flush=True)


def draw(frame, info, thr):
    out = frame.copy()
    h, w = out.shape[:2]
    p = info["prob"]
    if p is None:
        text, color = f"warming up {info['buffer']}/12", (200, 200, 200)
    elif info["violence"]:
        text, color = f"VIOLENCE  p={p:.2f}", (0, 0, 255)
    else:
        text, color = f"normal  p={p:.2f}", (0, 200, 0)
    if info["alarm"]:
        cv2.rectangle(out, (0, 0), (w - 1, h - 1), (0, 0, 255), 8)
    cv2.rectangle(out, (0, 0), (w, 64), (0, 0, 0), -1)
    cv2.putText(out, text, (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2)
    cv2.putText(out, f"thr {thr:.2f} | {info['fps']:.1f} fps | backbone {info['backbone_ms']:.0f} ms",
                (10, 54), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)
    if p is not None:  # 확률 막대
        cv2.rectangle(out, (w - 30, 70), (w - 10, h - 10), (80, 80, 80), 1)
        y = int(h - 10 - (h - 80) * p)
        cv2.rectangle(out, (w - 29, y), (w - 11, h - 11), color, -1)
        yt = int(h - 10 - (h - 80) * thr)
        cv2.line(out, (w - 36, yt), (w - 4, yt), (0, 255, 255), 2)
    return out


def inference_loop(cam, m: Model, st: State, args, stop: threading.Event):
    period = 1.0 / m.cfg["sample_fps"]
    buf = deque(maxlen=m.T)
    hits, last_alarm, alarm_until = 0, 0.0, 0.0
    alarms = deque(maxlen=10)
    next_t, fps_t, fps_n, fps = time.time(), time.time(), 0, 0.0
    bb_ms = hd_ms = 0.0
    p = None
    while not stop.is_set():
        frame = cam.read()
        if frame is None:
            time.sleep(0.01)
            continue
        now = time.time()
        if now < next_t:  # 10fps 간격 유지 (학습과 같은 시간 간격)
            time.sleep(min(0.01, next_t - now))
            continue
        next_t = max(next_t + period, now)  # 느리면 밀린 만큼 버림
        if frame.ndim == 3 and frame.shape[2] == 4:
            frame = frame[:, :, :3]
        t0 = time.perf_counter()
        buf.append(m.feature(frame))
        bb_ms = 0.9 * bb_ms + 0.1 * (time.perf_counter() - t0) * 1000 if bb_ms else (time.perf_counter() - t0) * 1000
        if len(buf) == m.T:
            t0 = time.perf_counter()
            p = m.prob(list(buf))
            hd_ms = (time.perf_counter() - t0) * 1000
            hits = hits + 1 if p >= m.thr else 0
            if hits >= args.consecutive and now - last_alarm > args.cooldown:
                last_alarm, alarm_until = now, now + 3.0
                alarms.appendleft({"time": time.strftime("%H:%M:%S"), "prob": round(p, 3)})
                threading.Thread(target=on_alarm, args=(p,), daemon=True).start()
        fps_n += 1
        if now - fps_t >= 1.0:
            fps, fps_t, fps_n = fps_n / (now - fps_t), now, 0
        info = {"prob": p, "violence": p is not None and p >= m.thr, "alarm": now < alarm_until,
                "fps": fps, "backbone_ms": bb_ms, "head_ms": hd_ms, "buffer": len(buf),
                "consecutive": hits, "threshold": m.thr, "alarms": list(alarms)}
        vis = frame
        if args.stream_width and vis.shape[1] > args.stream_width:  # 줄인 뒤 글자를 그려 크기 일정
            s = args.stream_width / vis.shape[1]
            vis = cv2.resize(vis, (args.stream_width, round(vis.shape[0] * s)), interpolation=cv2.INTER_AREA)
        vis = draw(vis, info, m.thr)
        ok, jpg = cv2.imencode(".jpg", vis, [cv2.IMWRITE_JPEG_QUALITY, args.jpeg_quality])
        if ok:
            st.publish(jpg.tobytes(), info)
        if args.log and p is not None:
            print(f"\rp={p:.3f} 연속={hits} | {fps:.1f}fps backbone {bb_ms:.0f}ms", end="", flush=True)


# --------------------------------------------------------------------------- 웹
PAGE = """<!doctype html><html lang="ko"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>폭력 탐지 실시간</title>
<style>body{font-family:sans-serif;background:#111;color:#eee;margin:0;padding:16px}
img{max-width:100%;border-radius:6px}#s{font-size:1.4em;margin:8px 0}.v{color:#ff4d4d}.n{color:#4dd27a}
.box{display:flex;gap:16px;flex-wrap:wrap}.side{min-width:220px}li{font-family:monospace}</style></head>
<body><h2>엘리베이터 폭력 탐지 (ShuffleNetV2+LSTM, TFLite)</h2>
<div class="box"><div><img src="/stream"></div>
<div class="side"><div id="s">연결 중...</div><div id="d"></div><h3>경보 기록</h3><ul id="a"></ul></div></div>
<script>
async function poll(){try{const r=await fetch('/status');const j=await r.json();
const s=document.getElementById('s');
if(j.prob===null){s.textContent='준비 중 ('+j.buffer+'/12)';s.className='';}
else{s.textContent=(j.violence?'폭력 의심 ':'정상 ')+j.prob.toFixed(3);s.className=j.violence?'v':'n';}
document.getElementById('d').textContent='임계값 '+(j.threshold||0).toFixed(3)+' | '+j.fps.toFixed(1)+' fps | backbone '+j.backbone_ms.toFixed(0)+' ms | 연속 '+(j.consecutive||0);
document.getElementById('a').innerHTML=j.alarms.map(x=>'<li>'+x.time+'  p='+x.prob+'</li>').join('');
}catch(e){}setTimeout(poll,300);}poll();
</script></body></html>"""


def make_handler(st: State):
    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def do_GET(self):
            if self.path in ("/", "/index.html"):
                body = PAGE.encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            elif self.path.startswith("/status"):
                with st.lock:
                    body = json.dumps(st.info).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(body)
            elif self.path.startswith("/stream"):
                self.send_response(200)
                self.send_header("Cache-Control", "no-store")
                self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
                self.end_headers()
                last = -1
                try:
                    while True:
                        with st.cond:
                            st.cond.wait_for(lambda: st.seq != last, timeout=5)
                            jpg, last = st.jpeg, st.seq
                        if jpg is None:
                            continue
                        self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: "
                                         + str(len(jpg)).encode() + b"\r\n\r\n" + jpg + b"\r\n")
                except (BrokenPipeError, ConnectionResetError):
                    pass
            else:
                self.send_error(404)
    return H


def main():
    ap = argparse.ArgumentParser(description="Camera Module 3 실시간 폭력 탐지 + 웹 스트리밍")
    ap.add_argument("--model-dir", type=Path, default=HERE)
    ap.add_argument("--source", default="picam", help="picam(기본, Camera Module 3) | USB 카메라 번호 | 영상 파일")
    ap.add_argument("--width", type=int, default=1280)
    ap.add_argument("--height", type=int, default=720)
    ap.add_argument("--no-autofocus", action="store_true")
    ap.add_argument("--int8", action="store_true", help="backbone_dynamic_int8.tflite 사용 (빠르지만 약간 오차)")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--threshold", type=float, help="config.json 임계값(0.237) 대신 사용")
    ap.add_argument("--consecutive", type=int, default=3, help="연속 몇 번 임계값 이상이면 경보")
    ap.add_argument("--cooldown", type=float, default=10.0, help="경보 후 재경보까지 초")
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--stream-width", type=int, default=640, help="웹 전송 영상 가로 크기 (0=원본)")
    ap.add_argument("--jpeg-quality", type=int, default=75)
    ap.add_argument("--log", action="store_true", help="터미널에 확률 계속 출력")
    args = ap.parse_args()

    m = Model(args.model_dir, args.int8, args.threads)
    if args.threshold is not None:
        m.thr = args.threshold
    if args.source == "picam":
        cam = PiCamera(args.width, args.height, autofocus=not args.no_autofocus)
    else:
        cam = FileOrUsbCamera(args.source, args.width, args.height)

    st, stop = State(), threading.Event()
    worker = threading.Thread(target=inference_loop, args=(cam, m, st, args, stop), daemon=True)
    worker.start()
    server = ThreadingHTTPServer((args.host, args.port), make_handler(st))
    server.daemon_threads = True
    print(f"웹 스트리밍: http://<파이IP>:{args.port}  (파이 IP: hostname -I)  | 종료: Ctrl+C", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        stop.set()
        server.server_close()
        worker.join(timeout=2)
        cam.close()
        print("\n종료")


if __name__ == "__main__":
    main()
