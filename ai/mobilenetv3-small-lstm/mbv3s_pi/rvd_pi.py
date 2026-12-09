#!/usr/bin/env python3
"""
라즈베리파이 실시간 싸움 감지 (카메라 모듈 → TFLite 모델 → WiFi로 노트북에 결과 전송)
모델: MobileNetV3-Small + LSTM (MIL 학습, seed 44)

판정 방식 (../infer_pi.py, infer_pi_tflite.py와 같음)
  - 초당 16장을 뽑아 최근 16장(1초) 구간을 판정
  - 0.25초마다 (새 프레임 4장마다) 1초 구간 점수 계산
  - 점수가 임계값(0.26) 이상인 구간이 연속 3번이면 경보 → 결과 1, 아니면 0
  - 노트북 브라우저에서 http://<라즈베리파이 IP>:8000 으로 자막이 들어간 영상과 결과를 봅니다.

내보내는 주소
  /          실시간 영상 + 결과 화면 (브라우저용)
  /stream    자막이 들어간 영상 (MJPEG)
  /status    최신 결과 한 번 (JSON)   예: {"violence": 1, "prob": 0.41, "consec": 3, ...}
  /events    결과가 나올 때마다(0.25초마다) 실시간으로 전송 (Server-Sent Events)

실행 (이 파일과 .tflite 파일들이 같은 폴더에 있어야 함)
  pip install ai-edge-litert numpy opencv-python-headless
  python3 rvd_pi.py                               # 카메라 모듈 사용
  python3 rvd_pi.py --video test.mp4              # 카메라 대신 영상 파일로 시험 (반복 재생)
  python3 rvd_pi.py --backbone mbv3s_int8.tflite  # int8 MobileNet 사용
"""
import argparse
import collections
import csv
import json
import os
import socket
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np
import cv2

try:
    from ai_edge_litert.interpreter import Interpreter
except ImportError:
    try:
        from tflite_runtime.interpreter import Interpreter
    except ImportError:
        import tensorflow as tf
        Interpreter = tf.lite.Interpreter

HERE = os.path.dirname(os.path.abspath(__file__))

# ===== 학습과 반드시 같아야 하는 설정 =====
IMG_SIZE = 224
NUM_FRAMES = 16           # 1초 구간 = 16장
SAMPLE_FPS = 16           # 초당 16장
STREAM_STRIDE = 4         # 4장(0.25초)마다 판정
FEAT_DIM = 576

ap = argparse.ArgumentParser(description='라즈베리파이 실시간 싸움 감지 (MobileNetV3-Small + LSTM)')
ap.add_argument('--backbone', default='mbv3s_fp32.tflite', help='MobileNet TFLite 파일 (fp32 또는 int8)')
ap.add_argument('--lstm', default='lstm_head_fp32.tflite', help='LSTM head TFLite 파일')
ap.add_argument('--thresh', type=float, default=0.26, help='1초 구간 점수가 이 값 이상이면 "넘음" (seed 44, Val Recall >= 0.8)')
ap.add_argument('--consec', type=int, default=3, help='연속 몇 번 넘으면 경보(1)로 볼지')
ap.add_argument('--port', type=int, default=8000, help='노트북에서 접속할 포트')
ap.add_argument('--width', type=int, default=640, help='카메라 가로 크기')
ap.add_argument('--height', type=int, default=360, help='카메라 세로 크기')
ap.add_argument('--threads', type=int, default=os.cpu_count() or 4, help='모델 계산에 쓸 CPU 스레드 수')
ap.add_argument('--video', default=None, help='카메라 대신 쓸 영상 파일 (시험용)')
ap.add_argument('--log', default='fight_log.csv', help='결과 기록 파일 (빈 값이면 기록 안 함)')
args = ap.parse_args()


def prep_frame(frame_bgr):
    """BGR 프레임 → RGB, 화면 전체를 224×224로, 0~1 (ImageNet 정규화는 tflite 안에 있음)"""
    rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    rgb = cv2.resize(rgb, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_AREA)
    return rgb.astype(np.float32) / 255.0


class TFLiteModel:
    def __init__(self, path):
        path = path if os.path.isabs(path) else os.path.join(HERE, path)
        self.it = Interpreter(model_path=path, num_threads=args.threads)
        self.it.allocate_tensors()
        self.i = self.it.get_input_details()[0]['index']
        self.o = self.it.get_output_details()[0]['index']

    def __call__(self, x):
        self.it.set_tensor(self.i, np.asarray(x, dtype=np.float32))
        self.it.invoke()
        return self.it.get_tensor(self.o).copy()


# ---------------------------------------------------------------- 영상 입력
class CameraSource:
    """라즈베리파이 카메라 모듈 (picamera2). RGB888 형식은 메모리상 BGR 순서라 OpenCV와 같음"""
    def __init__(self):
        from picamera2 import Picamera2
        self.cam = Picamera2()
        cfg = self.cam.create_video_configuration(main={'size': (args.width, args.height), 'format': 'RGB888'},
                                                  controls={'FrameRate': SAMPLE_FPS})
        self.cam.configure(cfg)
        self.cam.start()
        time.sleep(1.0)   # 노출이 안정될 때까지

    def read(self):
        return self.cam.capture_array()

    def close(self):
        self.cam.stop()


class VideoSource:
    """영상 파일 (시험용). 실제 속도로 재생하고 끝나면 처음부터 반복"""
    def __init__(self, path):
        self.cap = cv2.VideoCapture(path)
        if not self.cap.isOpened():
            raise IOError(f'영상을 열 수 없습니다: {path}')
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


# ---------------------------------------------------------------- 공유 상태
running = True
frame_lock = threading.Lock()
latest_frame = None                     # 화면 전송용 최신 프레임
state_cond = threading.Condition()      # 새 결과가 나오면 /events 에 알림
state = {'violence': 0, 'prob': 0.0, 'consec': 0, 'seq': 0, 'time': '', 'ms': 0.0, 'fps': 0.0, 'ready': False}


def capture_loop(src):
    global latest_frame
    while running:
        f = src.read()
        if f is not None:
            with frame_lock:
                latest_frame = f


def infer_loop(backbone, lstm):
    """1/16초마다 최신 프레임을 하나 뽑아 MobileNet 특징을 쌓고, 4장마다 최근 16장을 LSTM으로 판정.
    MobileNet은 프레임마다 한 번만 계산 (특징을 deque에 모아 둠).
    처리가 62.5 ms보다 느리면 이 루프 자체가 느려짐 → 화면에 표시되는 fps로 확인"""
    interval = 1.0 / SAMPLE_FPS
    feats = collections.deque(maxlen=NUM_FRAMES)
    consec, n = 0, 0
    proc_hist = collections.deque(maxlen=SAMPLE_FPS * 2)   # 최근 2초의 프레임당 처리 시간
    tick_hist = collections.deque(maxlen=SAMPLE_FPS * 2)   # 최근 2초의 프레임 시각
    log = w = None
    if args.log:
        new = not os.path.exists(args.log)
        log = open(args.log, 'a', newline='', encoding='utf-8')
        w = csv.writer(log)
        if new:
            w.writerow(['time', 'violence', 'prob', 'consec', 'frame_ms', 'fps'])

    next_t = time.time()
    while running:
        time.sleep(max(0.0, next_t - time.time()))
        next_t += interval
        if next_t < time.time() - interval:   # 많이 밀렸으면 시간 기준을 다시 잡음
            next_t = time.time() + interval
        with frame_lock:
            f = None if latest_frame is None else latest_frame.copy()
        if f is None:
            continue

        t0 = time.perf_counter()
        feats.append(backbone(prep_frame(f)[np.newaxis])[0])   # (576,)
        n += 1
        if len(feats) == NUM_FRAMES and (n - NUM_FRAMES) % STREAM_STRIDE == 0:
            p = float(lstm(np.stack(feats)[np.newaxis]).ravel()[0])   # sigmoid가 모델 안에 있어 바로 확률
            consec = consec + 1 if p >= args.thresh else 0
            v = int(consec >= args.consec)
        else:
            p = None
        proc_hist.append(time.perf_counter() - t0)
        tick_hist.append(time.perf_counter())
        if p is None:
            continue

        ms = float(np.mean(proc_hist) * 1000)
        fps = (len(tick_hist) - 1) / (tick_hist[-1] - tick_hist[0]) if len(tick_hist) > 1 else 0.0
        now = time.strftime('%H:%M:%S')
        with state_cond:
            changed = state['violence'] != v
            state.update(violence=v, prob=round(p, 4), consec=consec, time=now,
                         ms=round(ms, 1), fps=round(fps, 1), ready=True)
            state['seq'] += 1
            state_cond.notify_all()
        msg = f'{now}  {v}  점수 {p:.3f}  연속 {consec}  (프레임당 {ms:.1f} ms, {fps:.1f} fps)'
        if changed:
            msg += '  <-- 싸움 감지 경보' if v else '  <-- 경보 해제'
        if ms > interval * 1000:
            msg += '  ⚠ 16fps보다 느림'
        print(msg, flush=True)
        if w:
            w.writerow([now, v, f'{p:.4f}', consec, f'{ms:.1f}', f'{fps:.1f}'])
            log.flush()


# ---------------------------------------------------------------- 노트북으로 전송 (HTTP)
PAGE = """<!doctype html><html lang="ko"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>Fight Detection</title>
<style>body{margin:0;background:#111;color:#eee;font-family:sans-serif;text-align:center}
img{max-width:100%;margin-top:12px}#s{font-size:28px;margin:12px;padding:10px;border-radius:8px}
.v1{background:#b00020}.v0{background:#1b5e20}</style></head><body>
<div id="s" class="v0">연결 중...</div><img src="/stream"><div id="d"></div>
<script>
const s=document.getElementById('s'),d=document.getElementById('d');
const es=new EventSource('/events');
es.onmessage=e=>{const r=JSON.parse(e.data);
 s.className='v'+r.violence;
 s.textContent=(r.violence?'싸움 감지 (1)  ':'정상 (0)  ')+'점수 '+r.prob.toFixed(2)+'  연속 '+r.consec;
 d.textContent=r.time+'  프레임당 '+r.ms+' ms  ('+r.fps+' fps)';};
es.onerror=()=>{s.textContent='연결 끊김 - 재연결 중...';s.className='v0'};
</script></body></html>"""


def annotate(frame):
    f = frame.copy()
    h, w = f.shape[:2]
    with state_cond:
        st = dict(state)
    if not st['ready']:
        text, color = 'WARMING UP...', (200, 200, 200)
    elif st['violence']:
        text, color = f"FIGHT  score {st['prob']:.2f}", (0, 0, 255)
        cv2.rectangle(f, (0, 0), (w - 1, h - 1), color, max(4, w // 100))
    else:
        text, color = f"NORMAL  score {st['prob']:.2f}", (0, 200, 0)
    scale = max(0.6, w / 640)
    cv2.putText(f, text, (int(0.03 * w), int(0.1 * h)), cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), int(6 * scale))
    cv2.putText(f, text, (int(0.03 * w), int(0.1 * h)), cv2.FONT_HERSHEY_SIMPLEX, scale, color, int(2 * scale))
    return f


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def _send(self, code, ctype, body):
        self.send_response(code)
        self.send_header('Content-Type', ctype)
        self.send_header('Cache-Control', 'no-cache')
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        try:
            if self.path == '/':
                self._send(200, 'text/html; charset=utf-8', PAGE.encode('utf-8'))
            elif self.path == '/status':
                with state_cond:
                    body = json.dumps(state)
                self._send(200, 'application/json', body.encode())
            elif self.path == '/events':
                self.send_response(200)
                self.send_header('Content-Type', 'text/event-stream')
                self.send_header('Cache-Control', 'no-cache')
                self.end_headers()
                last = -1
                while running:
                    with state_cond:
                        state_cond.wait_for(lambda: state['seq'] != last or not running, timeout=5)
                        st = dict(state)
                    if st['seq'] != last and st['ready']:
                        last = st['seq']
                        self.wfile.write(f'data: {json.dumps(st)}\n\n'.encode())
                    else:
                        self.wfile.write(b': keepalive\n\n')
                    self.wfile.flush()
            elif self.path == '/stream':
                self.send_response(200)
                self.send_header('Content-Type', 'multipart/x-mixed-replace; boundary=frame')
                self.send_header('Cache-Control', 'no-cache')
                self.end_headers()
                while running:
                    with frame_lock:
                        f = latest_frame
                    if f is None:
                        time.sleep(0.1)
                        continue
                    ok, jpg = cv2.imencode('.jpg', annotate(f), [cv2.IMWRITE_JPEG_QUALITY, 70])
                    if ok:
                        self.wfile.write(b'--frame\r\nContent-Type: image/jpeg\r\nContent-Length: '
                                         + str(len(jpg)).encode() + b'\r\n\r\n' + jpg.tobytes() + b'\r\n')
                        self.wfile.flush()
                    time.sleep(1 / 15)
            else:
                self._send(404, 'text/plain', b'not found')
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            pass   # 노트북 쪽에서 창을 닫음


def local_ip():
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(('8.8.8.8', 80))   # 실제로 보내지는 않음, 내 IP 확인용
        ip = s.getsockname()[0]
        s.close()
        return ip
    except OSError:
        return '<라즈베리파이 IP>'


def main():
    global running
    print('모델 불러오는 중...', flush=True)
    backbone, lstm = TFLiteModel(args.backbone), TFLiteModel(args.lstm)
    backbone(np.zeros((1, IMG_SIZE, IMG_SIZE, 3), np.float32))      # 첫 실행은 느려서 미리 한 번
    lstm(np.zeros((1, NUM_FRAMES, FEAT_DIM), np.float32))

    src = VideoSource(args.video) if args.video else CameraSource()
    threads = [threading.Thread(target=capture_loop, args=(src,), daemon=True),
               threading.Thread(target=infer_loop, args=(backbone, lstm), daemon=True)]
    for t in threads:
        t.start()

    server = ThreadingHTTPServer(('0.0.0.0', args.port), Handler)
    server.daemon_threads = True
    print(f'준비 완료. 노트북 브라우저에서  http://{local_ip()}:{args.port}  으로 접속하세요. (종료: Ctrl+C)', flush=True)
    print(f'임계값 {args.thresh}, 연속 {args.consec}번이면 경보 | 시각  결과(1 = 싸움, 0 = 정상)', flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        running = False
        with state_cond:
            state_cond.notify_all()
        server.server_close()
        src.close()
        print('종료했습니다.')


if __name__ == '__main__':
    main()
