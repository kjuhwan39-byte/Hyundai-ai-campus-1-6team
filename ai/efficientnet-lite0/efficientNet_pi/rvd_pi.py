#!/usr/bin/env python3
"""
라즈베리파이 실시간 폭력 감지 (카메라 모듈 → TFLite 모델 → WiFi로 노트북에 결과 전송)

  - 1초마다 10장(0.1초 간격)을 모아 폭력 여부를 판단합니다. (학습과 같은 방식)
  - 결과는 폭력이면 1, 아니면 0으로 내보냅니다.
  - 노트북 브라우저에서 http://<라즈베리파이 IP>:8000 으로 자막이 들어간 영상과 결과를 봅니다.

내보내는 주소
  /          실시간 영상 + 결과 화면 (브라우저용)
  /stream    자막이 들어간 영상 (MJPEG)
  /status    최신 결과 한 번 (JSON)   예: {"violence": 1, "prob": 0.93, ...}
  /events    결과가 나올 때마다 실시간으로 전송 (Server-Sent Events)

오탐 방지 (둘 중 하나라도 걸리면 폭력 모델을 돌리지 않고 0)
  1) 움직임이 거의 없을 때            --motion-min (기본 3.0, 0이면 끔)
  2) 화면의 사람이 기준보다 적을 때   --min-persons (기본 2명) / --person-model (기본 efficientdet_lite0.tflite, ""이면 끔)

사람 감지 모델 받기 (이 파일과 같은 폴더에서, 한 번만)
  wget -O efficientdet_lite0.tflite https://storage.googleapis.com/mediapipe-models/object_detector/efficientdet_lite0/int8/1/efficientdet_lite0.tflite

실행
  python3 rvd_pi.py                         # 카메라 모듈 사용
  python3 rvd_pi.py --video test.mp4        # 카메라 대신 영상 파일로 시험 (반복 재생)
  python3 rvd_pi.py --backbone effnet_b0_ft_int8.tflite --thresh 0.6 --motion-min 5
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

# ===== 학습(03 노트북)과 반드시 같아야 하는 설정 =====
IMG_SIZE = 224
FRAMES = 10
CLIP_SEC = 1.0

ap = argparse.ArgumentParser(description='라즈베리파이 실시간 폭력 감지')
ap.add_argument('--backbone', default='effnet_b0_ft_fp32.tflite', help='EfficientNet TFLite 파일 (fp32 또는 int8)')
ap.add_argument('--lstm', default='lstm_ensemble_fp32.tflite', help='LSTM 앙상블 TFLite 파일')
ap.add_argument('--thresh', type=float, default=0.5, help='평균 폭력 확률이 이 값 이상이면 1')
ap.add_argument('--smooth', type=int, default=3, help='최근 몇 초의 예측을 평균낼지')
ap.add_argument('--port', type=int, default=8000, help='노트북에서 접속할 포트')
ap.add_argument('--width', type=int, default=640, help='카메라 가로 크기')
ap.add_argument('--height', type=int, default=480, help='카메라 세로 크기')
ap.add_argument('--threads', type=int, default=os.cpu_count() or 4, help='모델 계산에 쓸 CPU 스레드 수')
ap.add_argument('--video', default=None, help='카메라 대신 쓸 영상 파일 (시험용)')
ap.add_argument('--log', default='violence_log.csv', help='결과 기록 파일 (빈 값이면 기록 안 함)')
ap.add_argument('--motion-min', type=float, default=3.0,
                help='1초 동안의 움직임 점수가 이 값보다 작으면 폭력 판단 없이 0 (0이면 끔). 터미널의 "움직임" 값을 보고 조정')
ap.add_argument('--person-model', default='efficientdet_lite0.tflite',
                help='사람 감지 TFLite 모델 (COCO 물체 감지). 사람이 없으면 폭력 판단 없이 0. 빈 값("")이면 끔')
ap.add_argument('--person-score', type=float, default=0.4, help='이 점수 이상인 감지만 사람으로 인정')
ap.add_argument('--min-persons', type=int, default=2,
                help='화면에 사람이 이 수보다 적으면 폭력 판단 없이 0 (기본 2명. 1로 하면 사람이 있기만 하면 판단)')
args = ap.parse_args()


def prep_frame(frame_bgr):
    """BGR 프레임 → RGB, 224×224, 0~1 (학습과 같은 전처리)"""
    rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    rgb = cv2.resize(rgb, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_AREA)
    return rgb.astype(np.float32) / 255.0


def motion_score(clip):
    """1초 클립(10장)의 움직임 점수: 이웃한 프레임 사이 밝기 차이의 평균 (0~255).
    사람이 없는 고정 장면은 카메라 잡음 정도(보통 0~2)만 나오고, 사람이 움직이면 커짐"""
    g = [cv2.resize(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY), (160, 120), interpolation=cv2.INTER_AREA).astype(np.float32)
         for f in clip]
    return float(np.mean([np.abs(a - b).mean() for a, b in zip(g[1:], g[:-1])]))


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


class PersonDetector:
    """COCO 물체 감지 TFLite 모델(EfficientDet-Lite0, SSD MobileNet 등)로 사람(클래스 0)을 찾음.
    출력 4개(상자, 클래스, 점수, 개수)의 순서는 모델마다 달라서 모양과 값으로 구분함"""
    def __init__(self, path):
        path = path if os.path.isabs(path) else os.path.join(HERE, path)
        self.it = Interpreter(model_path=path, num_threads=args.threads)
        self.it.allocate_tensors()
        d = self.it.get_input_details()[0]
        self.i, self.dtype = d['index'], d['dtype']
        self.h, self.w = int(d['shape'][1]), int(d['shape'][2])
        self.outs = self.it.get_output_details()
        shapes = [tuple(int(v) for v in o['shape']) for o in self.outs]
        n_box = [s for s in shapes if len(s) == 3 and s[-1] == 4]
        n_vec = [s for s in shapes if len(s) == 2 and n_box and s[-1] == n_box[0][1]]
        if not n_box or len(n_vec) < 2:
            raise SystemExit(
                '\n[오류] 이 사람 감지 모델은 후처리(NMS)가 포함되지 않은 모델입니다.\n'
                f'       출력 형식: {shapes}\n'
                '       rvd_pi.py에는 "상자, 클래스, 점수, 개수" 4개를 바로 내는 모델이 필요합니다. 아래 중 하나를 받으세요.\n'
                '       wget -O efficientdet_lite0.tflite https://storage.googleapis.com/mediapipe-models/object_detector/efficientdet_lite0/int8/1/efficientdet_lite0.tflite\n'
                '       (또는) wget https://storage.googleapis.com/download.tensorflow.org/models/tflite/coco_ssd_mobilenet_v1_1.0_quant_2018_06_29.zip'
                ' && unzip coco_ssd_mobilenet_v1_1.0_quant_2018_06_29.zip detect.tflite\n'
                '       사람 감지 없이 실행하려면: python3 rvd_pi.py --person-model ""\n')

    def _get(self, o):
        x = self.it.get_tensor(o['index']).astype(np.float32)
        scale, zero = o.get('quantization', (0.0, 0))
        if scale:                      # 양자화된 출력이면 실제 값으로 되돌림
            x = (x - zero) * scale
        return x

    def detect(self, frame_bgr):
        """(사람 상자 목록 [(ymin, xmin, ymax, xmax), ...] 0~1 좌표, 최고 점수)"""
        img = cv2.resize(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB), (self.w, self.h))
        if self.dtype == np.uint8:
            x = img[np.newaxis]
        else:                          # 실수 입력 모델은 -1~1로 맞춤
            x = (img.astype(np.float32)[np.newaxis] / 127.5) - 1.0
        self.it.set_tensor(self.i, x.astype(self.dtype))
        self.it.invoke()
        outs = [self._get(o) for o in self.outs]
        boxes = next(o for o in outs if o.ndim == 3 and o.shape[-1] == 4)[0]
        vecs = [o[0] for o in outs if o.ndim == 2 and o.shape[-1] == boxes.shape[0]]
        count = next((int(o.reshape(-1)[0]) for o in outs if o.size == 1), len(boxes))
        if len(vecs) < 2:
            return [], 0.0
        # 클래스는 정수 값, 점수는 0~1 소수 → 소수가 섞인 쪽이 점수
        a, b = vecs[0], vecs[1]
        scores, classes = (a, b) if np.any(np.abs(a - np.round(a)) > 1e-6) else (b, a)
        n = min(count, len(scores))
        keep = [k for k in range(n) if int(round(classes[k])) == 0 and scores[k] >= args.person_score]
        best = float(max([scores[k] for k in keep], default=0.0))
        return [tuple(float(v) for v in np.clip(boxes[k], 0, 1)) for k in keep], best


# ---------------------------------------------------------------- 영상 입력
class CameraSource:
    """라즈베리파이 카메라 모듈 (picamera2). RGB888 형식은 메모리상 BGR 순서라 OpenCV와 같음"""
    def __init__(self):
        from picamera2 import Picamera2
        self.cam = Picamera2()
        cfg = self.cam.create_video_configuration(main={'size': (args.width, args.height), 'format': 'RGB888'})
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
state = {'violence': 0, 'prob': 0.0, 'now': None, 'seq': 0, 'time': '', 'ms': 0, 'motion': 0.0,
         'persons': None, 'gate': '', 'boxes': [], 'ready': False}
clip_q = queue.Queue(maxsize=1)         # 판단할 1초 클립 (밀리면 오래된 클립은 버림)


def capture_loop(src):
    global latest_frame
    while running:
        f = src.read()
        if f is not None:
            with frame_lock:
                latest_frame = f


def sampler_loop():
    """0.1초마다 최신 프레임을 하나씩 모아 10장(1초)이 되면 판단 대기열에 넣음"""
    interval = CLIP_SEC / FRAMES
    clip, next_t = [], time.time()
    while running:
        time.sleep(max(0.0, next_t - time.time()))
        next_t += interval
        if next_t < time.time() - interval:   # 많이 밀렸으면 시간 기준을 다시 잡음
            next_t = time.time() + interval
        with frame_lock:
            f = None if latest_frame is None else latest_frame.copy()
        if f is None:
            continue
        clip.append(f)
        if len(clip) == FRAMES:
            if clip_q.full():                 # 판단이 밀리면 지난 클립은 버리고 최신 것만
                try:
                    clip_q.get_nowait()
                except queue.Empty:
                    pass
            clip_q.put(clip)
            clip = []


def infer_loop(backbone, lstm, detector):
    hist = collections.deque(maxlen=args.smooth)
    log = None
    if args.log:
        new = not os.path.exists(args.log)
        log = open(args.log, 'a', newline='', encoding='utf-8')
        w = csv.writer(log)
        if new:
            w.writerow(['time', 'violence', 'avg_prob', 'this_prob', 'process_ms', 'motion', 'persons', 'gate'])
    while running:
        try:
            clip = clip_q.get(timeout=1.0)
        except queue.Empty:
            continue
        t0 = time.perf_counter()

        # 1) 움직임이 거의 없으면 → 0 (가장 가벼운 검사라 먼저)
        motion = motion_score(clip)
        gate, persons, boxes, p = '', None, [], None
        if args.motion_min > 0 and motion < args.motion_min:
            gate = 'still'
        # 2) 사람이 기준(--min-persons)보다 적으면 → 0 (1초 중 가운데와 마지막 프레임 중 더 많이 보인 쪽 기준)
        elif detector is not None:
            found = [detector.detect(clip[k]) for k in (FRAMES // 2, FRAMES - 1)]
            boxes = max((b for b, _ in found), key=len)
            persons = len(boxes)
            if persons == 0:
                gate = 'no_person'
            elif persons < args.min_persons:
                gate = 'few_persons'
        # 3) 둘 다 통과했을 때만 폭력 모델 실행
        if not gate:
            feats = np.concatenate([backbone(prep_frame(f)[np.newaxis]) for f in clip])   # (10, 1280)
            p = float(lstm(feats[np.newaxis])[0, 1])                                      # 폭력 확률
        ms = int((time.perf_counter() - t0) * 1000)

        hist.append(0.0 if gate else p)     # 걸러진 1초는 폭력 아님 → 0으로 취급
        avg = float(np.mean(hist))
        v = int(avg >= args.thresh)
        now = time.strftime('%H:%M:%S')
        with state_cond:
            state.update(violence=v, prob=round(avg, 4), now=None if p is None else round(p, 4), time=now, ms=ms,
                         motion=round(motion, 2), persons=persons, gate=gate, boxes=boxes, ready=True)
            state['seq'] += 1
            state_cond.notify_all()

        reason = {'still': '(정지→0)', 'no_person': '(사람 없음→0)', 'few_persons': f'({persons}명→0)', '': ''}[gate]
        this = '  -  ' if p is None else f'{p:.3f}'
        who = '-' if persons is None else str(persons)
        print(f'{now}  {v}  평균 {avg:.3f}  이번 {this}  움직임 {motion:5.1f}  사람 {who:>2} {reason:12s} ({ms} ms)'
              + ('  <-- 폭력 감지' if v else ''), flush=True)
        if log:
            w.writerow([now, v, f'{avg:.4f}', '' if p is None else f'{p:.4f}', ms, f'{motion:.2f}',
                        '' if persons is None else persons, gate])
            log.flush()


# ---------------------------------------------------------------- 노트북으로 전송 (HTTP)
PAGE = """<!doctype html><html lang="ko"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>Violence Detection</title>
<style>body{margin:0;background:#111;color:#eee;font-family:sans-serif;text-align:center}
img{max-width:100%;margin-top:12px}#s{font-size:28px;margin:12px;padding:10px;border-radius:8px}
.v1{background:#b00020}.v0{background:#1b5e20}</style></head><body>
<div id="s" class="v0">연결 중...</div><img src="/stream"><div id="d"></div>
<script>
const s=document.getElementById('s'),d=document.getElementById('d');
const es=new EventSource('/events');
es.onmessage=e=>{const r=JSON.parse(e.data);
 s.className='v'+r.violence;
 s.textContent=r.violence?'폭력 감지 (1)  '+(r.prob*100).toFixed(0)+'%':'정상 (0)  폭력 '+(r.prob*100).toFixed(0)+'%';
 d.textContent=r.time+'  처리 '+r.ms+' ms  움직임 '+r.motion+'  사람 '+(r.persons===null?'-':r.persons)
  +(r.gate==='still'?'  (정지 → 0)':r.gate==='no_person'?'  (사람 없음 → 0)'
   :r.gate==='few_persons'?'  ('+r.persons+'명 → 0)':'');};
es.onerror=()=>{s.textContent='연결 끊김 - 재연결 중...';s.className='v0'};
</script></body></html>"""


def annotate(frame):
    f = frame.copy()
    h, w = f.shape[:2]
    with state_cond:
        st = dict(state)
    for (y1, x1, y2, x2) in st['boxes']:   # 감지된 사람 (노란 상자)
        cv2.rectangle(f, (int(x1 * w), int(y1 * h)), (int(x2 * w), int(y2 * h)), (0, 220, 255), 2)
    if not st['ready']:
        text, color = 'WARMING UP...', (200, 200, 200)
    elif st['violence']:
        text, color = f"VIOLENCE {st['prob'] * 100:.0f}%", (0, 0, 255)
        cv2.rectangle(f, (0, 0), (w - 1, h - 1), color, max(4, w // 100))
    else:
        text, color = f"NORMAL {(1 - st['prob']) * 100:.0f}%", (0, 200, 0)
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
    lstm(np.zeros((1, FRAMES, 1280), np.float32))

    detector = None
    if args.person_model:
        path = args.person_model if os.path.isabs(args.person_model) else os.path.join(HERE, args.person_model)
        if os.path.exists(path):
            detector = PersonDetector(path)
            t0 = time.perf_counter()
            detector.detect(np.zeros((args.height, args.width, 3), np.uint8))
            print(f'사람 감지 켜짐: {os.path.basename(path)} (1장 {int((time.perf_counter() - t0) * 1000)} ms), 사람 {args.min_persons}명 이상일 때만 판단', flush=True)
        else:
            print(f'[주의] 사람 감지 모델이 없어서 사람 감지를 끕니다: {path}', flush=True)

    src = VideoSource(args.video) if args.video else CameraSource()
    threads = [threading.Thread(target=capture_loop, args=(src,), daemon=True),
               threading.Thread(target=sampler_loop, daemon=True),
               threading.Thread(target=infer_loop, args=(backbone, lstm, detector), daemon=True)]
    for t in threads:
        t.start()

    server = ThreadingHTTPServer(('0.0.0.0', args.port), Handler)
    server.daemon_threads = True
    print(f'준비 완료. 노트북 브라우저에서  http://{local_ip()}:{args.port}  으로 접속하세요. (종료: Ctrl+C)', flush=True)
    print('시각      결과  (1 = 폭력, 0 = 정상)', flush=True)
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
