#!/usr/bin/env python3
"""
라즈베리파이 + 카메라 모듈 3 실시간 폭력 감지 + 웹 스트리밍
(ai/efficientnet-lite0/efficientNet_pi2 모델 사용)

흐름
  카메라 모듈 3 (picamera2, 연속 자동초점)
    → 0.1초마다 1장 샘플링 → EfficientNet-B0(TFLite)로 프레임 특징(1280) 추출
    → 최근 10장(1초)을 LSTM 앙상블(TFLite)에 넣어 폭력 확률 계산 (--hop 초마다 갱신)
    → 결과를 영상 위에 그려서 웹(MJPEG)으로 실시간 전송

웹 주소 (같은 네트워크의 PC/폰 브라우저에서)
  http://<라즈베리파이 IP>:8000/         실시간 영상 + 결과 대시보드
  http://<라즈베리파이 IP>:8000/stream   결과가 그려진 영상 (MJPEG, <img src>로 바로 사용 가능)
  http://<라즈베리파이 IP>:8000/status   최신 결과 (JSON)
  http://<라즈베리파이 IP>:8000/events   결과가 나올 때마다 푸시 (Server-Sent Events)

실행 (이 파일을 efficientNet_pi2 폴더에 두거나 --model-dir 로 폴더 지정)
  python3 cam3_web_infer.py
  python3 cam3_web_infer.py --backbone effnet_b0_ft_int8.tflite     # 더 빠른 int8 백본
  python3 cam3_web_infer.py --hflip --vflip                          # 카메라가 뒤집혀 달렸을 때
  python3 cam3_web_infer.py --video test.mp4                         # 카메라 없이 영상 파일로 시험
"""
import argparse
import collections
import csv
import json
import os
import queue
import socket
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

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

# ===== 학습 설정과 반드시 같아야 하는 값 (efficientNet_pi2/rvd_pi.py 와 동일) =====
IMG_SIZE = 224      # 백본 입력 224x224x3, RGB, 0~1
FRAMES = 10         # LSTM 입력 10프레임
CLIP_SEC = 1.0      # 10프레임 = 1초 (0.1초 간격)
FEAT_DIM = 1280

ap = argparse.ArgumentParser(description='카메라 모듈 3 실시간 폭력 감지 + 웹 스트리밍')
ap.add_argument('--model-dir', default=HERE, help='.tflite 파일이 있는 폴더 (기본: 이 파일이 있는 폴더)')
ap.add_argument('--backbone', default='effnet_b0_ft_fp32.tflite', help='EfficientNet 백본 (fp32 또는 int8)')
ap.add_argument('--lstm', default='lstm_ensemble_fp32.tflite', help='LSTM 앙상블')
ap.add_argument('--thresh', type=float, default=0.5, help='평균 폭력 확률이 이 값 이상이면 폭력(1)')
ap.add_argument('--hop', type=float, default=0.5, help='몇 초마다 판단할지 (0.1의 배수). 항상 최근 1초를 봄')
ap.add_argument('--smooth', type=int, default=3, help='최근 몇 번의 판단을 평균낼지')
ap.add_argument('--instant', type=float, default=0.9, help='이번 판단이 이 값 이상이면 평균 없이 즉시 1 (0이면 끔)')
ap.add_argument('--motion-min', type=float, default=3.0, help='움직임 점수가 이 값 미만이면 0으로 처리 (0이면 끔)')
ap.add_argument('--width', type=int, default=640, help='카메라 가로 해상도')
ap.add_argument('--height', type=int, default=480, help='카메라 세로 해상도')
ap.add_argument('--fps', type=int, default=30, help='카메라 프레임레이트')
ap.add_argument('--hflip', action='store_true', help='좌우 반전')
ap.add_argument('--vflip', action='store_true', help='상하 반전')
ap.add_argument('--af', choices=['continuous', 'auto', 'manual'], default='continuous',
                help='카메라 모듈 3 초점: continuous(연속 AF), auto(시작 시 1회), manual(--lens-pos 고정)')
ap.add_argument('--lens-pos', type=float, default=1.0, help='manual 초점일 때 렌즈 위치 (디옵터, 0=무한대, 1≈1m)')
ap.add_argument('--port', type=int, default=8000, help='웹 서버 포트')
ap.add_argument('--stream-fps', type=float, default=15, help='웹으로 보내는 영상 FPS')
ap.add_argument('--jpeg-quality', type=int, default=70, help='웹 영상 JPEG 품질 (1~100)')
ap.add_argument('--threads', type=int, default=os.cpu_count() or 4, help='모델 계산 CPU 스레드 수')
ap.add_argument('--video', default=None, help='카메라 대신 쓸 영상 파일 (시험용, 반복 재생)')
ap.add_argument('--log', default='violence_log.csv', help='결과 CSV 기록 파일 (빈 값이면 기록 안 함)')
args = ap.parse_args()


# ---------------------------------------------------------------- 모델
class TFLiteModel:
    def __init__(self, name):
        path = name if os.path.isabs(name) else os.path.join(args.model_dir, name)
        if not os.path.exists(path):
            raise FileNotFoundError(f'모델 파일이 없습니다: {path}  (--model-dir 를 확인하세요)')
        self.it = Interpreter(model_path=path, num_threads=args.threads)
        self.it.allocate_tensors()
        self.inp = self.it.get_input_details()[0]
        self.out = self.it.get_output_details()[0]

    def __call__(self, x):
        self.it.set_tensor(self.inp['index'], np.asarray(x, dtype=np.float32))
        self.it.invoke()
        return self.it.get_tensor(self.out['index']).copy()


def prep_frame(frame_bgr):
    """BGR 프레임 → RGB 224x224, 0~1 (학습과 같은 전처리)"""
    rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    rgb = cv2.resize(rgb, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_AREA)
    return rgb.astype(np.float32) / 255.0


def motion_score(clip):
    """1초 클립의 움직임 점수: 이웃 프레임 간 밝기 차이 평균 (고정 장면은 보통 0~2)"""
    g = [cv2.resize(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY), (160, 120), interpolation=cv2.INTER_AREA).astype(np.float32)
         for f in clip]
    return float(np.mean([np.abs(a - b).mean() for a, b in zip(g[1:], g[:-1])]))


# ---------------------------------------------------------------- 영상 입력
class Camera3Source:
    """라즈베리파이 카메라 모듈 3 (picamera2 / libcamera).
    format 'RGB888' 은 메모리상 B,G,R 순서라 OpenCV(BGR)와 그대로 호환된다."""

    def __init__(self):
        from picamera2 import Picamera2
        from libcamera import Transform, controls

        self.cam = Picamera2()
        cfg = self.cam.create_video_configuration(
            main={'size': (args.width, args.height), 'format': 'RGB888'},
            transform=Transform(hflip=int(args.hflip), vflip=int(args.vflip)),
            controls={'FrameRate': float(args.fps)},
            buffer_count=4,
        )
        self.cam.configure(cfg)
        self.cam.start()

        # 카메라 모듈 3 전용 자동초점 (AF 미지원 카메라면 조용히 건너뜀)
        try:
            if args.af == 'continuous':
                self.cam.set_controls({'AfMode': controls.AfModeEnum.Continuous,
                                       'AfSpeed': controls.AfSpeedEnum.Fast})
            elif args.af == 'auto':
                self.cam.set_controls({'AfMode': controls.AfModeEnum.Auto})
                self.cam.autofocus_cycle()
            else:
                self.cam.set_controls({'AfMode': controls.AfModeEnum.Manual, 'LensPosition': args.lens_pos})
            print(f'[카메라] 초점 모드: {args.af}', flush=True)
        except Exception as e:  # noqa: BLE001
            print(f'[카메라] 자동초점 설정 건너뜀 ({e})', flush=True)

        time.sleep(1.0)   # 노출/화이트밸런스 안정화
        print(f'[카메라] {args.width}x{args.height} @ {args.fps}fps 시작', flush=True)

    def read(self):
        return self.cam.capture_array('main')

    def close(self):
        self.cam.stop()
        self.cam.close()


class VideoSource:
    """영상 파일 (시험용). 실제 속도로 재생하고 끝나면 반복"""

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
        if ok and (f.shape[1], f.shape[0]) != (args.width, args.height):
            f = cv2.resize(f, (args.width, args.height), interpolation=cv2.INTER_AREA)
        return f if ok else None

    def close(self):
        self.cap.release()


# ---------------------------------------------------------------- 공유 상태
running = True
frame_lock = threading.Lock()
latest_frame = None                 # 카메라 최신 프레임
cam_fps = 0.0

jpeg_cond = threading.Condition()   # 인코딩된 최신 JPEG (모든 웹 접속자가 공유)
latest_jpeg = None
jpeg_seq = 0

state_cond = threading.Condition()
state = {'ready': False, 'violence': 0, 'prob': 0.0, 'now': 0.0, 'motion': 0.0, 'still': False,
         'instant': False, 'ms': 0, 'delay': 0.0, 'infer_fps': 0.0, 'cam_fps': 0.0, 'time': '', 'seq': 0}

frame_q = queue.Queue(maxsize=FRAMES * 2)   # 0.1초마다 뽑은 프레임 (2초 이상 밀리면 비우고 재시작)
RESET = object()


def capture_loop(src):
    global latest_frame, cam_fps
    n, t0 = 0, time.time()
    while running:
        f = src.read()
        if f is None:
            continue
        with frame_lock:
            latest_frame = f
        n += 1
        if time.time() - t0 >= 2.0:
            cam_fps = n / (time.time() - t0)
            n, t0 = 0, time.time()


def sampler_loop():
    """학습과 같은 0.1초 간격으로 최신 프레임을 추론 대기열에 넣음"""
    interval = CLIP_SEC / FRAMES
    next_t = time.time()
    while running:
        time.sleep(max(0.0, next_t - time.time()))
        next_t += interval
        if next_t < time.time() - interval:
            next_t = time.time() + interval
        with frame_lock:
            f = None if latest_frame is None else latest_frame.copy()
        if f is None:
            continue
        try:
            frame_q.put_nowait((time.time(), f))
        except queue.Full:   # 추론이 2초 넘게 밀림 → 비우고 최신 화면부터
            while True:
                try:
                    frame_q.get_nowait()
                except queue.Empty:
                    break
            frame_q.put(RESET)
            frame_q.put((time.time(), f))


def infer_loop(backbone, lstm):
    """프레임마다 백본 특징을 미리 뽑아 두고(최근 10장), hop 초마다 LSTM으로 판단"""
    hop_frames = max(1, round(args.hop * FRAMES / CLIP_SEC))
    feats = collections.deque(maxlen=FRAMES)
    frames = collections.deque(maxlen=FRAMES)
    hist = collections.deque(maxlen=max(1, args.smooth))
    since, work_ms = 0, 0.0
    t_last = None

    log = writer = None
    if args.log:
        new = not os.path.exists(args.log)
        log = open(args.log, 'a', newline='', encoding='utf-8')
        writer = csv.writer(log)
        if new:
            writer.writerow(['time', 'violence', 'avg_prob', 'this_prob', 'process_ms', 'motion',
                             'still', 'instant', 'delay_s'])

    while running:
        try:
            item = frame_q.get(timeout=1.0)
        except queue.Empty:
            continue
        if item is RESET:
            feats.clear(); frames.clear(); since = 0
            print('[주의] 추론이 밀려 최신 화면부터 다시 시작합니다. (--hop 증가 또는 int8 백본 사용 권장)', flush=True)
            continue

        t_frame, f = item
        t0 = time.perf_counter()
        feats.append(backbone(prep_frame(f)[np.newaxis])[0])
        frames.append(f)
        since += 1
        work_ms += (time.perf_counter() - t0) * 1000
        if len(feats) < FRAMES or since < hop_frames:
            continue
        since = 0

        t1 = time.perf_counter()
        motion = motion_score(list(frames))
        p = float(lstm(np.stack(feats)[np.newaxis])[0, 1])   # [정상, 폭력] 중 폭력 확률
        ms = int(work_ms + (time.perf_counter() - t1) * 1000)
        work_ms = 0.0

        still = args.motion_min > 0 and motion < args.motion_min
        hist.append(0.0 if still else p)
        avg = float(np.mean(hist))
        instant = (not still) and args.instant > 0 and p >= args.instant
        v = int(avg >= args.thresh or instant)
        shown = max(avg, p) if instant else avg

        now_t = time.time()
        infer_fps = 0.0 if t_last is None else 1.0 / max(1e-6, now_t - t_last)
        t_last = now_t
        delay = now_t - t_frame
        stamp = time.strftime('%H:%M:%S') + f'.{int((now_t % 1) * 10)}'

        with state_cond:
            state.update(ready=True, violence=v, prob=round(shown, 4), now=round(p, 4),
                         motion=round(motion, 2), still=bool(still), instant=bool(instant), ms=ms,
                         delay=round(delay, 2), infer_fps=round(infer_fps, 2),
                         cam_fps=round(cam_fps, 1), time=stamp)
            state['seq'] += 1
            state_cond.notify_all()

        print(f'{stamp}  {v}  평균 {avg:.3f}  이번 {p:.3f}  움직임 {motion:5.1f}'
              + (' (정지→0)' if still else '         ')
              + f'  {ms:4d} ms  지연 {delay:.1f}s' + ('  <-- 폭력 감지' if v else ''), flush=True)
        if writer:
            writer.writerow([stamp, v, f'{avg:.4f}', f'{p:.4f}', ms, f'{motion:.2f}', int(still),
                             int(instant), f'{delay:.2f}'])
            log.flush()
    if log:
        log.close()


# ---------------------------------------------------------------- 영상 위 결과 표시 + JPEG 인코딩
def annotate(frame, st):
    f = frame.copy()
    h, w = f.shape[:2]
    scale = max(0.6, w / 640)
    if not st['ready']:
        text, color = 'WARMING UP...', (200, 200, 200)
    elif st['violence']:
        text, color = f"VIOLENCE {st['prob'] * 100:.0f}%", (0, 0, 255)
        cv2.rectangle(f, (0, 0), (w - 1, h - 1), color, max(4, w // 100))
    else:
        text, color = f"NORMAL  violence {st['prob'] * 100:.0f}%", (0, 200, 0)
    org = (int(0.03 * w), int(0.09 * h))
    cv2.putText(f, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), int(6 * scale), cv2.LINE_AA)
    cv2.putText(f, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, int(2 * scale), cv2.LINE_AA)

    # 하단: 확률 막대 + 시각
    bar_w = int(w * 0.94); x0 = int(w * 0.03); y0 = h - int(28 * scale)
    cv2.rectangle(f, (x0, y0), (x0 + bar_w, y0 + int(12 * scale)), (60, 60, 60), -1)
    cv2.rectangle(f, (x0, y0), (x0 + int(bar_w * st['prob']), y0 + int(12 * scale)), color, -1)
    tx = int(x0 + bar_w * args.thresh)
    cv2.line(f, (tx, y0 - 3), (tx, y0 + int(12 * scale) + 3), (255, 255, 255), 1)
    cv2.putText(f, time.strftime('%Y-%m-%d %H:%M:%S'), (x0, y0 - 8), cv2.FONT_HERSHEY_SIMPLEX,
                0.45 * scale, (255, 255, 255), 1, cv2.LINE_AA)
    return f


def encoder_loop():
    """웹 접속자 수와 무관하게 JPEG 인코딩은 한 번만 (CPU 절약)"""
    global latest_jpeg, jpeg_seq
    interval = 1.0 / max(1.0, args.stream_fps)
    params = [cv2.IMWRITE_JPEG_QUALITY, int(args.jpeg_quality)]
    while running:
        t0 = time.time()
        with frame_lock:
            f = latest_frame
        if f is not None:
            with state_cond:
                st = dict(state)
            ok, jpg = cv2.imencode('.jpg', annotate(f, st), params)
            if ok:
                with jpeg_cond:
                    latest_jpeg = jpg.tobytes()
                    jpeg_seq += 1
                    jpeg_cond.notify_all()
        time.sleep(max(0.0, interval - (time.time() - t0)))


# ---------------------------------------------------------------- 웹 서버
PAGE = """<!doctype html><html lang="ko"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>폭력 감지 · 실시간</title>
<style>
:root{--bg:#0f1115;--card:#181b22;--fg:#e8eaed;--mut:#8a8f98;--ok:#1e8e3e;--bad:#d93025}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--fg);font-family:system-ui,-apple-system,'Noto Sans KR',sans-serif}
main{max-width:980px;margin:0 auto;padding:16px}
h1{font-size:18px;font-weight:600;margin:4px 0 12px;color:var(--mut)}
#banner{font-size:26px;font-weight:700;padding:14px 18px;border-radius:10px;margin-bottom:12px;background:#333;transition:background .2s}
#banner.v0{background:var(--ok)}#banner.v1{background:var(--bad);animation:blink 1s infinite}
@keyframes blink{50%{filter:brightness(1.25)}}
.video{background:#000;border-radius:10px;overflow:hidden}.video img{display:block;width:100%;height:auto}
.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(130px,1fr));gap:8px;margin-top:12px}
.k{background:var(--card);border-radius:8px;padding:10px 12px}.k b{display:block;font-size:20px;margin-top:2px}
.k span{font-size:12px;color:var(--mut)}
#log{margin-top:12px;background:var(--card);border-radius:8px;padding:10px 12px;font:12px/1.6 ui-monospace,monospace;max-height:180px;overflow:auto}
.r1{color:#ff8a80}
</style></head><body><main>
<h1>Raspberry Pi · Camera Module 3 · EfficientNet-B0 + LSTM</h1>
<div id="banner">연결 중...</div>
<div class="video"><img src="/stream" alt="live"></div>
<div class="grid">
 <div class="k"><span>폭력 확률(평균)</span><b id="prob">-</b></div>
 <div class="k"><span>이번 판단</span><b id="now">-</b></div>
 <div class="k"><span>움직임</span><b id="motion">-</b></div>
 <div class="k"><span>추론 시간</span><b id="ms">-</b></div>
 <div class="k"><span>지연</span><b id="delay">-</b></div>
 <div class="k"><span>카메라 FPS</span><b id="fps">-</b></div>
</div>
<div id="log"></div>
</main><script>
const $=id=>document.getElementById(id);const log=$('log');let last=-1;
function show(r){
 $('banner').className='v'+r.violence;
 $('banner').textContent=r.violence?'⚠ 폭력 감지 (1)':'정상 (0)';
 $('prob').textContent=(r.prob*100).toFixed(0)+'%';
 $('now').textContent=(r.now*100).toFixed(0)+'%';
 $('motion').textContent=r.motion+(r.still?' (정지)':'');
 $('ms').textContent=r.ms+' ms';$('delay').textContent=r.delay+' s';$('fps').textContent=r.cam_fps;
 if(r.violence!==last){const d=document.createElement('div');d.className='r'+r.violence;
  d.textContent=r.time+'  →  '+(r.violence?'폭력 감지':'정상')+'  ('+(r.prob*100).toFixed(0)+'%)';
  log.prepend(d);last=r.violence;}
}
const es=new EventSource('/events');
es.onmessage=e=>show(JSON.parse(e.data));
es.onerror=()=>{$('banner').className='';$('banner').textContent='연결 끊김 - 재연결 중...'};
</script></body></html>"""


class Handler(BaseHTTPRequestHandler):
    protocol_version = 'HTTP/1.1'

    def log_message(self, *a):
        pass

    def _send(self, code, ctype, body):
        self.send_response(code)
        self.send_header('Content-Type', ctype)
        self.send_header('Content-Length', str(len(body)))
        self.send_header('Cache-Control', 'no-cache')
        self.send_header('Access-Control-Allow-Origin', '*')
        self.end_headers()
        self.wfile.write(body)

    def _stream_headers(self, ctype):
        self.send_response(200)
        self.send_header('Content-Type', ctype)
        self.send_header('Cache-Control', 'no-cache, no-store')
        self.send_header('Connection', 'close')
        self.send_header('Access-Control-Allow-Origin', '*')
        self.end_headers()
        self.close_connection = True

    def do_GET(self):
        path = self.path.split('?')[0]
        try:
            if path == '/':
                self._send(200, 'text/html; charset=utf-8', PAGE.encode('utf-8'))
            elif path == '/status':
                with state_cond:
                    body = json.dumps(state).encode()
                self._send(200, 'application/json', body)
            elif path == '/stream':
                self._stream_headers('multipart/x-mixed-replace; boundary=frame')
                seen = -1
                while running:
                    with jpeg_cond:
                        jpeg_cond.wait_for(lambda: jpeg_seq != seen or not running, timeout=2)
                        if jpeg_seq == seen or latest_jpeg is None:
                            continue
                        seen, jpg = jpeg_seq, latest_jpeg
                    self.wfile.write(b'--frame\r\nContent-Type: image/jpeg\r\nContent-Length: '
                                     + str(len(jpg)).encode() + b'\r\n\r\n' + jpg + b'\r\n')
                    self.wfile.flush()
            elif path == '/events':
                self._stream_headers('text/event-stream')
                seen = -1
                while running:
                    with state_cond:
                        state_cond.wait_for(lambda: state['seq'] != seen or not running, timeout=5)
                        st = dict(state)
                    if st['seq'] != seen and st['ready']:
                        seen = st['seq']
                        self.wfile.write(f'data: {json.dumps(st)}\n\n'.encode())
                    else:
                        self.wfile.write(b': keepalive\n\n')
                    self.wfile.flush()
            else:
                self._send(404, 'text/plain', b'not found')
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, TimeoutError):
            pass   # 브라우저 창을 닫음


def local_ip():
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(('8.8.8.8', 80))   # 패킷은 보내지 않음. 내 IP 확인용
        ip = s.getsockname()[0]
        s.close()
        return ip
    except OSError:
        return '<라즈베리파이 IP>'


def main():
    global running
    print('모델 불러오는 중...', flush=True)
    backbone, lstm = TFLiteModel(args.backbone), TFLiteModel(args.lstm)
    backbone(np.zeros((1, IMG_SIZE, IMG_SIZE, 3), np.float32))   # 워밍업 (첫 호출은 느림)
    lstm(np.zeros((1, FRAMES, FEAT_DIM), np.float32))
    print(f'  백본: {args.backbone}   LSTM: {args.lstm}   스레드: {args.threads}', flush=True)

    src = VideoSource(args.video) if args.video else Camera3Source()

    workers = [threading.Thread(target=capture_loop, args=(src,), daemon=True, name='capture'),
               threading.Thread(target=sampler_loop, daemon=True, name='sampler'),
               threading.Thread(target=infer_loop, args=(backbone, lstm), daemon=True, name='infer'),
               threading.Thread(target=encoder_loop, daemon=True, name='encoder')]
    for t in workers:
        t.start()

    server = ThreadingHTTPServer(('0.0.0.0', args.port), Handler)
    server.daemon_threads = True
    print(f'\n준비 완료 → 브라우저에서  http://{local_ip()}:{args.port}  접속  (종료: Ctrl+C)\n', flush=True)
    print('시각        결과 (1=폭력, 0=정상)', flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        running = False
        with state_cond:
            state_cond.notify_all()
        with jpeg_cond:
            jpeg_cond.notify_all()
        server.server_close()
        src.close()
        print('종료했습니다.')


if __name__ == '__main__':
    main()
