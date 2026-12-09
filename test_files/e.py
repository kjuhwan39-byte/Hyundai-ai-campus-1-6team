#!/usr/bin/env python3
"""
[piA] 실시간 폭력 감지 — EfficientNet-B0 + LSTM 앙상블 (TFLite) → 폭력이면 piB 로 '1' 전송 + 웹 모니터링

sw_main 최상위 폴더에서 실행합니다.
  python3 piA_efficientnet.py --pib 192.168.0.22                    # 카메라 → 판단 → piB 전송 + 웹
  python3 piA_efficientnet.py --pib 192.168.0.22 --video test.mp4   # 카메라 대신 영상 파일로 시험 (반복 재생)
  python3 piA_efficientnet.py                                       # piB 없이 웹 모니터링만

판단 방식 (ai/efficientnet-lite0/efficientNet_pi2/rvd_pi.py 와 같음)
  - 0.1초마다 프레임 1장 → EfficientNet-B0 특징 (최근 10장 = 1초 유지)
  - --hop(0.5)초마다 최근 1초로 LSTM 앙상블 판단
  - 최근 --smooth(3)번 평균 ≥ --thresh(0.5) 이거나, 이번 판단 ≥ --instant(0.9) 이면 1
  - 1초 동안 움직임이 거의 없으면(--motion-min) 0

piB 전송 (hw_main 브랜치 sender/sender.c 를 그대로 사용)
  - 최상위의 sender.c 를 gcc 로 빌드해 state_sender 를 실행 (sender.c 가 없으면 hw_main 브랜치에서 꺼내 옴)
  - state_sender 는 평소 0.1초마다 '0' 을 UDP 로 보내고, stdin 으로 '1' 을 넣으면 --pib-pulse 초 동안 '1' 을 보냄
  - 판단이 1 인 동안 판단할 때마다 '1' 을 넣으므로 piB 에는 계속 '1' 이 가고, 0 이 되면 '0' 으로 돌아감
  - piB(receiver.c) 는 0→1 로 바뀌는 순간에만 반응

웹 모니터링 (같은 WiFi 의 노트북/폰 브라우저에서 http://<piA IP>:8000)
  /          실시간 영상 + 결과 + piB 전송 상태
  /stream    자막이 들어간 영상 (MJPEG)
  /status    최신 결과 한 번 (JSON)   예: {"violence": 1, "prob": 0.93, "pib": {"value": "1", ...}, ...}
  /events    결과가 나올 때마다 실시간으로 전송 (Server-Sent Events)

모델 파일: 기본은 ai/efficientnet-lite0/efficientNet_pi/ (README 의 최종 모델)
  두 번째 모델로 바꾸려면: --model-dir ai/efficientnet-lite0/efficientNet_pi2

설치 (라즈베리파이)
  sudo apt install -y python3-picamera2 python3-opencv gcc
  pip install ai-edge-litert   (venv 를 쓰면 --system-site-packages 로 만들기)
"""
import argparse
import collections
import csv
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

REPO = Path(__file__).resolve().parent          # sw_main 최상위 (이 파일이 있는 곳)
MODEL_DIR = REPO / 'ai' / 'efficientnet-lite0' / 'efficientNet_pi'

# ===== 학습(03 노트북)과 반드시 같아야 하는 설정 =====
IMG_SIZE = 224
FRAMES = 10
CLIP_SEC = 1.0

ap = argparse.ArgumentParser(description='[piA] EfficientNet-B0 + LSTM 폭력 감지 → piB 전송 + 웹 모니터링')
ap.add_argument('--pib', default=None, help='piB IP. 주면 폭력(1)일 때 sender.c 로 "1" 전송')
ap.add_argument('--pib-port', type=int, default=5005, help='piB UDP 포트 (receiver 기본 5005)')
ap.add_argument('--pib-pulse', type=float, default=None,
                help="'1' 을 넣을 때마다 '1' 을 보내는 시간(초). 기본: 판단 주기(--hop)의 2배, 최소 0.5")
ap.add_argument('--model-dir', default=str(MODEL_DIR), help='TFLite 파일이 있는 폴더')
ap.add_argument('--backbone', default='effnet_b0_ft_fp32.tflite', help='EfficientNet TFLite 파일 (fp32 또는 int8)')
ap.add_argument('--lstm', default='lstm_ensemble_fp32.tflite', help='LSTM 앙상블 TFLite 파일')
ap.add_argument('--thresh', type=float, default=0.5, help='평균 폭력 확률이 이 값 이상이면 1')
ap.add_argument('--smooth', type=int, default=3, help='최근 몇 번의 판단을 평균낼지 (--hop 0.5면 3번 = 1.5초)')
ap.add_argument('--hop', type=float, default=0.5,
                help='몇 초마다 판단할지. 항상 최근 1초(10장)를 보고 판단하며, 작을수록 빨리 반응 (0.1의 배수, 기본 0.5)')
ap.add_argument('--instant', type=float, default=0.9,
                help='이번 판단의 폭력 확률이 이 값 이상이면 평균을 기다리지 않고 바로 1 (0이면 끔)')
ap.add_argument('--port', type=int, default=8000, help='웹 모니터링 포트')
ap.add_argument('--width', type=int, default=640, help='카메라 가로 크기')
ap.add_argument('--height', type=int, default=480, help='카메라 세로 크기')
ap.add_argument('--threads', type=int, default=os.cpu_count() or 4, help='모델 계산에 쓸 CPU 스레드 수')
ap.add_argument('--video', default=None, help='카메라 대신 쓸 영상 파일 (시험용)')
ap.add_argument('--log', default='violence_log_efficientnet.csv', help='결과 기록 파일 (빈 값이면 기록 안 함)')
ap.add_argument('--motion-min', type=float, default=3.0,
                help='1초 동안의 움직임 점수가 이 값보다 작으면 폭력 판단 없이 0 (0이면 끔). 터미널의 "움직임" 값을 보고 조정')
args = ap.parse_args()
if args.pib_pulse is None:
    args.pib_pulse = max(0.5, 2 * args.hop)     # 다음 판단 전에 '1' 이 끊기지 않게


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


# ---------------------------------------------------------------- 모델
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
        path = Path(path) if os.path.isabs(path) else Path(args.model_dir) / path
        if not path.exists():
            raise SystemExit(f'모델 파일이 없습니다: {path}')
        self.it = Interpreter(model_path=str(path), num_threads=args.threads)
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
        cfg = self.cam.create_video_configuration(main={'size': (args.width, args.height), 'format': 'RGB888'})
        self.cam.configure(cfg)
        self.cam.start()
        try:
            self.cam.set_controls({'AfMode': 2})   # 카메라 모듈 3 연속 자동 초점
        except Exception:
            pass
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
            raise SystemExit(f'영상을 열 수 없습니다: {path}')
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
state = {'violence': 0, 'prob': 0.0, 'now': 0.0, 'seq': 0, 'time': '', 'ms': 0, 'motion': 0.0, 'still': False,
         'ready': False, 'pib': None}
frame_q = queue.Queue(maxsize=FRAMES * 2)   # 0.1초마다 뽑은 프레임 (처리가 2초 이상 밀리면 비우고 다시 시작)
RESET = object()                             # 대기열을 비웠다는 표시
sender = None                                # PiBSender (--pib 를 줬을 때만)


def capture_loop(src):
    global latest_frame
    while running:
        f = src.read()
        if f is not None:
            with frame_lock:
                latest_frame = f


def sampler_loop():
    """0.1초마다 최신 프레임을 하나씩 판단 대기열에 넣음 (학습 때와 같은 간격)"""
    interval = CLIP_SEC / FRAMES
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
        try:
            frame_q.put_nowait((time.time(), f))
        except queue.Full:                    # 처리가 2초 넘게 밀림 → 비우고 최신 화면부터 다시
            while True:
                try:
                    frame_q.get_nowait()
                except queue.Empty:
                    break
            frame_q.put(RESET)
            frame_q.put((time.time(), f))


def infer_loop(backbone, lstm):
    """① 프레임이 들어올 때마다 특징을 미리 뽑아 두고(최근 10장 유지),
       hop초마다 '최근 1초' 전체로 판단 → 1초를 다 모을 때까지 기다리지 않음"""
    hop_frames = max(1, round(args.hop * FRAMES / CLIP_SEC))
    hist = collections.deque(maxlen=args.smooth)
    feats = collections.deque(maxlen=FRAMES)
    frames = collections.deque(maxlen=FRAMES)
    since, work_ms = 0, 0.0
    log = None
    if args.log:
        new = not os.path.exists(args.log)
        log = open(args.log, 'a', newline='', encoding='utf-8')
        w = csv.writer(log)
        if new:
            w.writerow(['time', 'violence', 'avg_prob', 'this_prob', 'process_ms', 'motion', 'still', 'instant',
                        'delay_s', 'pib'])
    while running:
        try:
            item = frame_q.get(timeout=1.0)
        except queue.Empty:
            continue
        if item is RESET:                     # ③ 너무 밀려서 대기열을 비움 → 처음부터 다시 모음
            feats.clear(); frames.clear(); since = 0
            print('[주의] 처리가 밀려서 최신 화면부터 다시 시작합니다. (라즈베리파이가 느리면 --hop 을 늘리세요)', flush=True)
            continue
        t_frame, f = item
        t0 = time.perf_counter()
        feats.append(backbone(prep_frame(f)[np.newaxis])[0])     # 이 프레임의 특징 (1280)
        frames.append(f)
        since += 1
        work_ms += (time.perf_counter() - t0) * 1000
        if len(feats) < FRAMES or since < hop_frames:
            continue
        since = 0

        t1 = time.perf_counter()
        motion = motion_score(list(frames))
        p = float(lstm(np.stack(feats)[np.newaxis])[0, 1])        # 최근 1초의 폭력 확률
        ms = int(work_ms + (time.perf_counter() - t1) * 1000)
        work_ms = 0.0
        delay = time.time() - t_frame                              # ③ 화면 → 결과까지 밀린 시간

        still = args.motion_min > 0 and motion < args.motion_min
        hist.append(0.0 if still else p)    # 움직임이 거의 없으면 폭력이 아님 → 0으로 취급
        avg = float(np.mean(hist))
        instant = (not still) and args.instant > 0 and p >= args.instant   # ② 확실하면 바로 경고
        v = int(avg >= args.thresh or instant)
        if v and sender:
            sender.danger()                 # ★ 폭력(1) → piB 로 '1'
        pib = sender.status() if sender else None
        shown = max(avg, p) if instant else avg
        now = time.strftime('%H:%M:%S') + f'.{int((time.time() % 1) * 10)}'
        with state_cond:
            state.update(violence=v, prob=round(shown, 4), now=round(p, 4), time=now, ms=ms,
                         motion=round(motion, 2), still=still, ready=True, pib=pib)
            state['seq'] += 1
            state_cond.notify_all()
        mark = ''
        if v:
            mark = '  <-- 폭력 감지' + (' (즉시)' if instant and avg < args.thresh else '')
            if sender:
                mark += ' → piB 1'
        print(f'{now}  {v}  평균 {avg:.3f}  이번 {p:.3f}  움직임 {motion:5.1f}'
              + ('(정지→0)' if still else '        ') + f'  ({ms} ms, 지연 {delay:.1f}s)' + mark, flush=True)
        if log:
            w.writerow([now, v, f'{avg:.4f}', f'{p:.4f}', ms, f'{motion:.2f}', int(still), int(instant), f'{delay:.2f}',
                        pib['value'] if pib else ''])
            log.flush()


# ---------------------------------------------------------------- 웹 모니터링 (HTTP)
PAGE = """<!doctype html><html lang="ko"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>piA EfficientNet-B0 + LSTM</title>
<style>body{margin:0;background:#111;color:#eee;font-family:sans-serif;text-align:center}
h1{font-size:15px;font-weight:600;color:#9aa;margin:10px 0 0}
img{max-width:100%;margin-top:12px}#s{font-size:28px;margin:12px;padding:10px;border-radius:8px}
.v1{background:#b00020}.v0{background:#1b5e20}#d{color:#aaa;margin:6px}
#p{display:inline-block;margin:6px;padding:6px 12px;border-radius:6px;background:#222;border:1px solid #333}
#p.on{background:#b00020;border-color:#f44}#p.off{color:#888}#p.dead{background:#5c4312}</style></head><body>
<h1>piA · EfficientNet-B0 + LSTM 앙상블</h1>
<div id="s" class="v0">연결 중...</div><img src="/stream"><div id="d"></div><div id="p" class="off">piB 상태 확인 중...</div>
<script>
const s=document.getElementById('s'),d=document.getElementById('d'),pb=document.getElementById('p');
function pib(p){
 if(!p){pb.className='off';pb.textContent='piB 전송 안 함 (--pib 없이 실행)';return;}
 pb.className=!p.alive?'dead':p.value==='1'?'on':'';
 pb.textContent='piB '+p.target+'  →  '+p.value+(p.alive?'':'  ⚠ sender 종료됨')
  +'  |  위험 신호 '+p.signals+'회'+(p.last?' (마지막 '+p.last+')':'');}
const es=new EventSource('/events');
es.onmessage=e=>{const r=JSON.parse(e.data);
 s.className='v'+r.violence;
 s.textContent=r.violence?'폭력 감지 (1)  '+(r.prob*100).toFixed(0)+'%':'정상 (0)  폭력 '+(r.prob*100).toFixed(0)+'%';
 d.textContent=r.time+'  처리 '+r.ms+' ms  움직임 '+r.motion+(r.still?' (정지)':'');
 pib(r.pib);};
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
                    st = dict(state)
                if sender:
                    st['pib'] = sender.status()     # 판단 사이에도 최신 전송 상태
                self._send(200, 'application/json', json.dumps(st).encode())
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
        return '<piA IP>'


def main():
    global running, sender
    src = server = None
    try:
        if args.pib:
            sender = PiBSender(args.pib, args.pib_port, args.pib_pulse)   # 먼저 띄워서 piB 에 '0' 이 바로 가게
            print(f"piB {args.pib}:{args.pib_port} 로 '0' 전송 시작 (폭력이면 '1', 한 번에 {args.pib_pulse:g}초)", flush=True)
        else:
            print('⚠ --pib 가 없어 piB 로 보내지 않습니다. (웹 모니터링만)', flush=True)

        print(f'모델 불러오는 중: {args.model_dir}', flush=True)
        backbone, lstm = TFLiteModel(args.backbone), TFLiteModel(args.lstm)
        backbone(np.zeros((1, IMG_SIZE, IMG_SIZE, 3), np.float32))      # 첫 실행은 느려서 미리 한 번
        lstm(np.zeros((1, FRAMES, 1280), np.float32))

        src = VideoSource(args.video) if args.video else CameraSource()
        for target, a in ((capture_loop, (src,)), (sampler_loop, ()), (infer_loop, (backbone, lstm))):
            threading.Thread(target=target, args=a, daemon=True).start()

        server = ThreadingHTTPServer(('0.0.0.0', args.port), Handler)
        server.daemon_threads = True
        print(f'준비 완료. 브라우저에서  http://{local_ip()}:{args.port}  으로 접속하세요. (종료: Ctrl+C)', flush=True)
        print('시각        결과  (1 = 폭력, 0 = 정상)', flush=True)
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        running = False
        with state_cond:
            state_cond.notify_all()
        if server:
            server.server_close()
        if src:
            src.close()
        if sender:
            sender.close()
        print('종료했습니다.')


if __name__ == '__main__':
    main()