"""[piA] 실시간 폭력 탐지 — ShuffleNetV2 + LSTM (TFLite) → 경보면 piB 로 '1' 전송 + 웹 모니터링 대시보드
(M2: runs/mydata_ft_stage2/best.pt -> TFLite, 모델 파일은 ai/shufflenetv2/HW/)

sw_main 최상위 폴더에서 실행합니다.
  python3 piA_shufflenetv2.py --pib 192.168.0.22                     # 카메라 → 판단 → piB 전송 + 웹
  python3 piA_shufflenetv2.py --pib 192.168.0.22 --source test.mp4   # 카메라 대신 영상 파일 (반복 재생)
  python3 piA_shufflenetv2.py                                        # piB 없이 웹 모니터링만
  python3 piA_shufflenetv2.py --pib 192.168.0.22 --save-dir alarms   # 경보 순간 원본 프레임을 jpg로 저장
  python3 piA_shufflenetv2.py --pib 192.168.0.22 --no-control        # 웹에서 설정 변경 금지 (보기 전용)
  파이 IP 확인: hostname -I

판단 방식 (ai/shufflenetv2/HW/test1.py 와 같음)
  0.1초(10fps)마다 카메라 프레임 1장 -> letterbox 224 -> ShuffleNetV2(TFLite) 특징 ->
  최근 12장(1.2초) 특징을 LSTM(TFLite)에 넣어 폭력 확률.
  임계값 이상이 --consecutive(3) 번 연속이면 경보 (경보 후 --cooldown(10)초 동안은 다시 울리지 않음).

piB 전송 (hw_main 브랜치 sender/sender.c 를 그대로 사용)
  - 최상위의 sender.c 를 gcc 로 빌드해 state_sender 를 실행 (sender.c 가 없으면 hw_main 브랜치에서 꺼내 옴)
  - state_sender 는 평소 0.1초마다 '0' 을 UDP 로 보내고, stdin 으로 '1' 을 넣으면 --pib-pulse 초 동안 '1' 을 보냄
  - 경보가 울릴 때마다 '1' 을 넣음 → piB 는 0→1 로 바뀌는 순간에 한 번 반응
    (쿨다운 중에는 다시 보내지 않음. 쿨다운은 웹 설정에서 바꿀 수 있음)

웹 대시보드 (같은 WiFi 의 노트북/폰 브라우저에서 http://<piA IP>:8000):
  - 실시간 영상 + 판정 배너 (정상 / 폭력 의심 / 경보)
  - 폭력 확률 그래프 (최근 30/60/120초, 임계값 선, 경보 시점 표시)
  - piB 전송 상태 (대상, 지금 보내는 값, 위험 신호 횟수)
  - 연속 횟수, FPS, 추론 시간, 가동 시간
  - 파이 상태: CPU 온도, CPU 사용률, 메모리, 저전압/스로틀링 (vcgencmd)
  - 경보 기록 + 경보 순간 스냅샷 (클릭하면 크게)
  - 임계값/연속 횟수/쿨다운 실시간 변경, 경보 소리 알림, 현재 화면 저장

API:
  GET  /status?since=N   현재 상태 JSON (+ 번호가 N보다 큰 확률 기록, "pib" 에 전송 상태)
  GET  /stream           MJPEG 영상
  GET  /snapshot.jpg     현재 화면 (오버레이 포함)
  GET  /alarm/<id>.jpg   경보 순간 스냅샷 (메모리에 최근 50개)
  POST /config           {"threshold": 0.3, "consecutive": 3, "cooldown": 10}

설치 (Raspberry Pi OS Bookworm 64bit):
  sudo apt install -y python3-picamera2 python3-opencv gcc
  python3 -m venv --system-site-packages ~/vd-venv      # picamera2는 apt 패키지라 system-site-packages 필요
  source ~/vd-venv/bin/activate
  python -m pip install ai-edge-litert                   # 안 되면: python -m pip install tflite-runtime
"""
import argparse
import json
import shutil
import socket
import subprocess
import threading
import time
from collections import OrderedDict, deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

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

REPO = Path(__file__).resolve().parent          # sw_main 최상위 (이 파일이 있는 곳)
HERE = REPO / "ai" / "shufflenetv2" / "HW"      # 모델 파일 (backbone_float32.tflite, head_lstm_float32.tflite, config.json)
MAX_ALARMS = 50  # 메모리에 보관할 경보 스냅샷 수
sender = None    # PiBSender (--pib 를 줬을 때만)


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
        for f in (bb_name, "head_lstm_float32.tflite"):
            if not (model_dir / f).exists():
                raise SystemExit(f"모델 파일이 없습니다: {model_dir / f}")
        self.bb_name = bb_name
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


# --------------------------------------------------------------------------- 상태 공유
class Settings:
    """웹에서 바꿀 수 있는 판정 설정. 추론 루프는 매 프레임 이 값을 읽는다."""

    def __init__(self, threshold, consecutive, cooldown):
        self.threshold = float(threshold)
        self.consecutive = int(consecutive)
        self.cooldown = float(cooldown)
        self.defaults = self.as_dict()

    def as_dict(self):
        return {"threshold": self.threshold, "consecutive": self.consecutive, "cooldown": self.cooldown}

    def update(self, d):
        """값을 모두 검사한 뒤 한꺼번에 바꾼다 (일부만 바뀌는 일 없음)."""
        if not isinstance(d, dict):
            raise ValueError("JSON 객체가 필요합니다")
        thr = float(d.get("threshold", self.threshold))
        con = int(d.get("consecutive", self.consecutive))
        cd = float(d.get("cooldown", self.cooldown))
        if not 0.0 <= thr <= 1.0:
            raise ValueError("임계값은 0~1 사이여야 합니다")
        if not 1 <= con <= 100:
            raise ValueError("연속 횟수는 1~100 사이여야 합니다")
        if not 0.0 <= cd <= 3600.0:
            raise ValueError("쿨다운은 0~3600초 사이여야 합니다")
        self.threshold, self.consecutive, self.cooldown = thr, con, cd


class State:
    """추론 스레드가 쓰고 웹 스레드들이 읽는 공유 상태."""

    def __init__(self, history_len):
        self.lock = threading.Lock()
        self.cond = threading.Condition(self.lock)
        self.jpeg = None
        self.seq = 0
        self.info = {"prob": None, "violence": False, "alarm": False, "fps": 0.0, "backbone_ms": 0.0,
                     "head_ms": 0.0, "buffer": 0, "T": 0, "consecutive": 0, "frames": 0}
        self.history = deque(maxlen=history_len)  # [번호, 시각(epoch), 확률]
        self.hseq = 0
        self.alarms = deque(maxlen=MAX_ALARMS)  # 최신이 앞
        self.alarm_jpegs = OrderedDict()
        self.alarm_total = 0

    def publish(self, jpeg, info, sample=None):
        with self.cond:
            self.jpeg, self.info = jpeg, info
            self.seq += 1
            if sample is not None:
                self.hseq += 1
                self.history.append([self.hseq, round(sample[0], 2), round(sample[1], 4)])
            self.cond.notify_all()

    def add_alarm(self, t, prob, jpeg):
        with self.lock:
            self.alarm_total += 1
            aid = self.alarm_total
            self.alarms.appendleft({"id": aid, "t": round(t, 2), "prob": round(prob, 3),
                                    "time": time.strftime("%H:%M:%S", time.localtime(t))})
            if jpeg is not None:
                self.alarm_jpegs[aid] = jpeg
                while len(self.alarm_jpegs) > MAX_ALARMS:
                    self.alarm_jpegs.popitem(last=False)
            return aid

    def alarm_jpeg(self, aid):
        with self.lock:
            return self.alarm_jpegs.get(aid)

    def snapshot(self, since):
        with self.lock:
            pts = [h for h in self.history if h[0] > since] if since < self.hseq else []
            return {"info": dict(self.info), "points": pts, "last_seq": self.hseq,
                    "alarms": list(self.alarms), "alarm_total": self.alarm_total}


class SysStats:
    """파이 상태를 2초마다 갱신: CPU 온도/사용률, 메모리, 저전압·스로틀링. 파이가 아니면 해당 값은 None."""

    def __init__(self, interval=2.0):
        self.interval = interval
        self.data = {"cpu": None, "temp_c": None, "mem": None, "throttled": None}
        self._prev = None
        threading.Thread(target=self._run, daemon=True).start()

    def _cpu(self):
        with open("/proc/stat") as f:
            v = [int(x) for x in f.readline().split()[1:8]]
        idle, total = v[3] + v[4], sum(v)
        prev, self._prev = self._prev, (idle, total)
        if prev is None or total == prev[1]:
            return None
        return round(100.0 * (1 - (idle - prev[0]) / (total - prev[1])), 1)

    @staticmethod
    def _temp():
        return round(int(Path("/sys/class/thermal/thermal_zone0/temp").read_text()) / 1000, 1)

    @staticmethod
    def _mem():
        m = {}
        for line in Path("/proc/meminfo").read_text().splitlines():
            k, v = line.split(":", 1)
            m[k] = int(v.split()[0])
        return round(100.0 * (1 - m["MemAvailable"] / m["MemTotal"]), 1)

    @staticmethod
    def _throttled():  # 0x1 저전압, 0x2 클럭 제한, 0x4 스로틀링, 0x8 온도 제한 / 0x10000~ 과거 발생
        out = subprocess.run(["vcgencmd", "get_throttled"], capture_output=True, text=True, timeout=2).stdout
        return int(out.strip().split("=")[1], 16)

    def _run(self):
        while True:
            d = {}
            for key, fn in (("cpu", self._cpu), ("temp_c", self._temp), ("mem", self._mem),
                            ("throttled", self._throttled)):
                try:
                    d[key] = fn()
                except Exception:
                    d[key] = None
            self.data = d
            time.sleep(self.interval)


# --------------------------------------------------------------------------- 경보
def on_alarm(prob):
    """경보 동작을 여기에 연결 (부저/GPIO, 엘리베이터 제어, 신고 등)."""
    print(f"\n[경보] 폭력 의심! p={prob:.3f}  {time.strftime('%H:%M:%S')}"
          + (f"  → piB {sender.status()['target']} 로 '1' 전송" if sender else ""), flush=True)


def save_alarm_frame(frame, save_dir: Path, aid, prob):
    try:
        save_dir.mkdir(parents=True, exist_ok=True)
        path = save_dir / f"{time.strftime('%Y%m%d_%H%M%S')}_{aid:03d}_p{prob:.2f}.jpg"
        cv2.imwrite(str(path), frame)
        print(f"[경보] 스냅샷 저장: {path}", flush=True)
    except Exception as e:
        print(f"(스냅샷 저장 실패: {e})", flush=True)


# --------------------------------------------------------------------------- 추론 루프
def draw(frame, info, thr):
    out = frame.copy()
    h, w = out.shape[:2]
    p = info["prob"]
    if p is None:
        text, color = f"warming up {info['buffer']}/{info['T']}", (200, 200, 200)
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
    cv2.putText(out, time.strftime("%Y-%m-%d %H:%M:%S"), (w - 210, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                (255, 255, 255), 1)
    if p is not None:  # 확률 막대
        cv2.rectangle(out, (w - 30, 70), (w - 10, h - 10), (80, 80, 80), 1)
        y = int(h - 10 - (h - 80) * p)
        cv2.rectangle(out, (w - 29, y), (w - 11, h - 11), color, -1)
        yt = int(h - 10 - (h - 80) * thr)
        cv2.line(out, (w - 36, yt), (w - 4, yt), (0, 255, 255), 2)
    return out


def inference_loop(cam, m: Model, st: State, cfg: Settings, args, stop: threading.Event):
    period = 1.0 / m.cfg["sample_fps"]
    buf = deque(maxlen=m.T)
    hits, last_alarm, alarm_until = 0, 0.0, 0.0
    next_t, fps_t, fps_n, fps = time.time(), time.time(), 0, 0.0
    bb_ms = hd_ms = 0.0
    p = None
    frames = 0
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
        frames += 1
        thr = cfg.threshold
        t0 = time.perf_counter()
        buf.append(m.feature(frame))
        bb_ms = 0.9 * bb_ms + 0.1 * (time.perf_counter() - t0) * 1000 if bb_ms else (time.perf_counter() - t0) * 1000
        fired, sample = False, None
        if len(buf) == m.T:
            t0 = time.perf_counter()
            p = m.prob(list(buf))
            hd_ms = (time.perf_counter() - t0) * 1000
            sample = (now, p)
            hits = hits + 1 if p >= thr else 0
            if hits >= cfg.consecutive and now - last_alarm > cfg.cooldown:
                last_alarm, alarm_until, fired = now, now + 3.0, True
                if sender:
                    sender.danger()  # ★ 경보 → piB 로 '1' (가장 먼저)
                threading.Thread(target=on_alarm, args=(p,), daemon=True).start()  # 경보 동작은 바로 시작
        fps_n += 1
        if now - fps_t >= 1.0:
            fps, fps_t, fps_n = fps_n / (now - fps_t), now, 0
        info = {"prob": p, "violence": p is not None and p >= thr, "alarm": now < alarm_until,
                "fps": fps, "backbone_ms": bb_ms, "head_ms": hd_ms, "buffer": len(buf), "T": m.T,
                "consecutive": hits, "frames": frames}
        vis = frame
        if args.stream_width and vis.shape[1] > args.stream_width:  # 줄인 뒤 글자를 그려 크기 일정
            s = args.stream_width / vis.shape[1]
            vis = cv2.resize(vis, (args.stream_width, round(vis.shape[0] * s)), interpolation=cv2.INTER_AREA)
        vis = draw(vis, info, thr)
        ok, jpg = cv2.imencode(".jpg", vis, [cv2.IMWRITE_JPEG_QUALITY, args.jpeg_quality])
        jpg = jpg.tobytes() if ok else None
        if fired:
            aid = st.add_alarm(now, p, jpg)
            if args.save_dir is not None:  # 원본 해상도로 저장 (디스크 쓰기는 별도 스레드)
                threading.Thread(target=save_alarm_frame, args=(frame.copy(), args.save_dir, aid, p),
                                 daemon=True).start()
        if jpg is not None:
            st.publish(jpg, info, sample)
        if args.log and p is not None:
            print(f"\rp={p:.3f} 연속={hits} | {fps:.1f}fps backbone {bb_ms:.0f}ms", end="", flush=True)


# --------------------------------------------------------------------------- 웹
PAGE = r"""<!doctype html><html lang="ko"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>piA ShuffleNetV2 + LSTM</title>
<style>
:root{--bg:#0f1115;--card:#171a21;--line:#272c36;--txt:#e6e8eb;--sub:#8e96a3;--ok:#3ecf7a;--warn:#ffb020;--bad:#ff4d4d;--thr:#f5d000}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--txt);font:14px/1.45 system-ui,-apple-system,"Noto Sans KR","Malgun Gothic",sans-serif}
header{display:flex;align-items:center;gap:10px;padding:10px 16px;border-bottom:1px solid var(--line)}
header h1{font-size:16px;margin:0;font-weight:600}
.grow{flex:1}
.dot{width:9px;height:9px;border-radius:50%;background:var(--sub);display:inline-block}
.dot.on{background:var(--ok)}.dot.off{background:var(--bad)}
.muted{color:var(--sub)}
main{display:grid;grid-template-columns:minmax(0,1fr) 300px;gap:14px;padding:14px;max-width:1440px;margin:0 auto}
@media(max-width:920px){main{grid-template-columns:1fr}}
.col{display:flex;flex-direction:column;gap:14px;min-width:0}
.card{background:var(--card);border:1px solid var(--line);border-radius:8px;padding:12px 14px}
.card h2{font-size:12px;letter-spacing:.02em;color:var(--sub);margin:0 0 8px;font-weight:600;display:flex;align-items:center;gap:8px}
#banner{border-radius:8px;padding:12px 16px;display:flex;align-items:baseline;gap:14px;background:#1d2129;border:1px solid var(--line)}
#banner b{font-size:22px}
#banner .p{font-size:15px;opacity:.85;font-variant-numeric:tabular-nums}
#banner.ok{background:#11281b;border-color:#1d4a30;color:var(--ok)}
#banner.vio{background:#33260c;border-color:#5c4312;color:var(--warn)}
#banner.alarm{background:#4a1111;border-color:var(--bad);color:#fff;animation:blink .7s steps(2) infinite}
@keyframes blink{50%{background:#7d1717}}
.video{background:#000;border-radius:8px;overflow:hidden;line-height:0;position:relative;min-height:120px}
.video img{width:100%;height:auto}
.video .off{position:absolute;inset:0;display:none;align-items:center;justify-content:center;color:var(--sub);line-height:1.4}
.kv{display:grid;grid-template-columns:auto 1fr;gap:3px 12px;font-variant-numeric:tabular-nums}
.kv>:nth-child(odd){color:var(--sub)}.kv>:nth-child(even){text-align:right}
.big{font-size:30px;font-weight:700;font-variant-numeric:tabular-nums}
.bar{height:6px;background:#262b35;border-radius:3px;overflow:hidden;margin:4px 0 10px}
.bar i{display:block;height:100%;width:0;background:var(--ok);transition:width .2s}
canvas{width:100%;height:220px;display:block}
.seg{display:flex;gap:4px;margin-left:auto}
button,.btn{background:#232833;color:var(--txt);border:1px solid #333a47;border-radius:6px;padding:5px 10px;font:inherit;font-size:12px;cursor:pointer;text-decoration:none}
button:hover,.btn:hover{background:#2c3240}
button.on{background:#2d4a7a;border-color:#3d63a3}
button:disabled{opacity:.45;cursor:default}
label.f{display:grid;grid-template-columns:1fr 90px;align-items:center;gap:8px;margin:6px 0}
input[type=number]{width:100%;background:#0f1115;color:var(--txt);border:1px solid #333a47;border-radius:6px;padding:5px 7px;font:inherit;font-variant-numeric:tabular-nums}
.row{display:flex;gap:6px;flex-wrap:wrap;margin-top:8px;align-items:center}
#msg{font-size:12px}
.good{color:var(--ok)}.warn{color:var(--warn)}.bad{color:var(--bad)}
#alarms{display:grid;grid-template-columns:repeat(auto-fill,minmax(150px,1fr));gap:10px}
#alarms a{display:block;color:inherit;text-decoration:none;background:#11141a;border:1px solid var(--line);border-radius:6px;overflow:hidden}
#alarms img{width:100%;aspect-ratio:16/9;object-fit:cover;display:block;background:#000}
#alarms div{padding:5px 8px;font-size:12px;display:flex;justify-content:space-between;font-variant-numeric:tabular-nums}
.legend{display:flex;gap:12px;font-size:11px;color:var(--sub);margin-top:6px}
.legend i{display:inline-block;width:14px;height:2px;vertical-align:middle;margin-right:4px}
</style></head><body>
<header><h1>엘리베이터 폭력 탐지 모니터링 · piA ShuffleNetV2 + LSTM</h1><span class="grow"></span>
<span class="dot" id="dot"></span><span id="conn" class="muted">연결 중</span></header>
<main>
<div class="col">
  <div id="banner"><b id="bt">연결 중...</b><span class="p" id="bp"></span><span class="grow"></span><span class="p" id="bc"></span></div>
  <div class="video"><img id="video" src="/stream" alt="실시간 영상"><div class="off" id="voff">영상 연결 끊김 - 재연결 중...</div></div>
  <div class="card"><h2>폭력 확률 <span class="seg" id="win">
    <button data-w="30">30초</button><button data-w="60" class="on">60초</button><button data-w="120">120초</button></span></h2>
    <canvas id="chart"></canvas>
    <div class="legend"><span><i style="background:var(--ok)"></i>정상</span><span><i style="background:var(--bad)"></i>임계값 이상</span>
    <span><i style="background:var(--thr)"></i>임계값</span><span><i style="background:var(--bad);width:2px;height:10px"></i>경보</span></div>
  </div>
  <div class="card"><h2>경보 기록 <span class="muted" id="acount"></span></h2><div id="alarms" class="muted">경보 없음</div></div>
</div>
<div class="col">
  <div class="card"><h2>판정</h2>
    <div class="big" id="prob">-</div>
    <div class="kv"><span>연속 (임계값 이상)</span><span id="hits">-</span></div>
    <div class="bar"><i id="hitbar"></i></div>
    <div class="kv">
      <span>처리 속도</span><span id="fps">-</span>
      <span>백본 추론</span><span id="bb">-</span>
      <span>LSTM 추론</span><span id="hd">-</span>
      <span>처리 프레임</span><span id="frames">-</span>
      <span>가동 시간</span><span id="up">-</span>
      <span>모델</span><span id="model" class="muted">-</span>
    </div>
  </div>
  <div class="card"><h2>piB 전송 <span class="muted" id="pib-tag"></span></h2>
    <div class="kv">
      <span>대상</span><span id="pib-target">-</span>
      <span>보내는 값</span><span id="pib-value">-</span>
      <span>sender</span><span id="pib-alive">-</span>
      <span>위험 신호</span><span id="pib-count">-</span>
      <span>마지막 1</span><span id="pib-last">-</span>
    </div>
  </div>
  <div class="card"><h2>라즈베리파이</h2>
    <div class="kv">
      <span>CPU 온도</span><span id="temp">-</span>
      <span>CPU 사용률</span><span id="cpu">-</span>
      <span>메모리</span><span id="mem">-</span>
      <span>전원/스로틀링</span><span id="thr">-</span>
    </div>
  </div>
  <div class="card"><h2>설정</h2>
    <label class="f">임계값 (0~1)<input type="number" id="in-thr" min="0" max="1" step="0.01"></label>
    <label class="f">연속 횟수<input type="number" id="in-con" min="1" max="100" step="1"></label>
    <label class="f">쿨다운 (초)<input type="number" id="in-cd" min="0" max="3600" step="1"></label>
    <div class="row"><button id="apply">적용</button><button id="reset">기본값</button><span id="msg" class="muted"></span></div>
  </div>
  <div class="card"><h2>알림 / 도구</h2>
    <div class="row"><button id="sound">경보 소리 끔</button><a class="btn" href="/snapshot.jpg" download="snapshot.jpg">현재 화면 저장</a></div>
  </div>
</div>
</main>
<script>
const $=id=>document.getElementById(id);
const pts=[];let lastSeq=0,win=60,clockOff=0,thr=0.5,alarms=[],alarmTotal=-1,fails=0,dirty=false,defaults=null,keepSec=120;
let soundOn=false,actx=null;
const fmtUp=s=>{const h=Math.floor(s/3600),m=Math.floor(s%3600/60),x=Math.floor(s%60);return (h?h+'시간 ':'')+(h||m?m+'분 ':'')+x+'초';};
const srvNow=()=>Date.now()/1000+clockOff;

function drawChart(){
  const c=$('chart'),dpr=window.devicePixelRatio||1,W=c.clientWidth,H=c.clientHeight;
  if(!W)return;
  if(c.width!==Math.round(W*dpr)||c.height!==Math.round(H*dpr)){c.width=Math.round(W*dpr);c.height=Math.round(H*dpr);}
  const g=c.getContext('2d');g.setTransform(dpr,0,0,dpr,0,0);g.clearRect(0,0,W,H);
  const L=36,R=8,T=8,B=20,pw=W-L-R,ph=H-T-B,t1=srvNow(),t0=t1-win;
  const X=t=>L+(t-t0)/win*pw,Y=p=>T+(1-p)*ph;
  g.font='11px system-ui,sans-serif';g.lineWidth=1;g.setLineDash([]);
  for(const v of [0,.25,.5,.75,1]){const y=Math.round(Y(v))+.5;g.strokeStyle='#262b35';g.beginPath();g.moveTo(L,y);g.lineTo(W-R,y);g.stroke();
    g.fillStyle='#8e96a3';g.fillText(v.toFixed(2),4,y+4);}
  const step=win<=30?5:win<=60?10:20;g.textAlign='center';
  for(let s=0;s<=win;s+=step){g.fillText(s?'-'+s+'s':'지금',Math.min(X(t1-s),W-R-12),H-5);}
  g.textAlign='left';
  g.strokeStyle='rgba(255,77,77,.9)';g.lineWidth=2;
  for(const a of alarms){if(a.t>=t0){const x=X(a.t);g.beginPath();g.moveTo(x,T);g.lineTo(x,T+ph);g.stroke();}}
  g.strokeStyle='#f5d000';g.lineWidth=1.5;g.setLineDash([6,4]);g.beginPath();g.moveTo(L,Y(thr));g.lineTo(W-R,Y(thr));g.stroke();g.setLineDash([]);
  g.lineWidth=1.8;g.lineJoin='round';let prev=null;
  for(const q of pts){const t=q[1],p=q[2];if(t<t0-1){prev=null;continue;}
    if(prev&&t-prev[0]<1.0){g.strokeStyle=(p>=thr||prev[1]>=thr)?'#ff4d4d':'#3ecf7a';g.beginPath();g.moveTo(X(prev[0]),Y(prev[1]));g.lineTo(X(t),Y(p));g.stroke();}
    prev=[t,p];}
}

function beep(){if(!soundOn||!actx)return;const t=actx.currentTime;
  for(let k=0;k<3;k++){const o=actx.createOscillator(),v=actx.createGain();o.frequency.value=880;o.type='square';
    v.gain.setValueAtTime(.15,t+k*.3);v.gain.setValueAtTime(0,t+k*.3+.18);o.connect(v).connect(actx.destination);o.start(t+k*.3);o.stop(t+k*.3+.2);}}

function setConn(ok){$('dot').className='dot '+(ok?'on':'off');$('conn').textContent=ok?'연결됨':'연결 끊김';if(!ok){$('banner').className='';$('bt').textContent='서버 연결 끊김';$('bp').textContent='';$('bc').textContent='';}}

function cls(el,v,w,b){el.className=v==null?'muted':v>=b?'bad':v>=w?'warn':'good';}

function fillInputs(s){$('in-thr').value=s.threshold.toFixed(3);$('in-con').value=s.consecutive;$('in-cd').value=s.cooldown;}

function renderAlarms(){
  $('acount').textContent=alarmTotal>0?'총 '+alarmTotal+'회':'';
  if(!alarms.length){$('alarms').className='muted';$('alarms').textContent='경보 없음';return;}
  $('alarms').className='';
  $('alarms').innerHTML=alarms.map(a=>'<a href="/alarm/'+a.id+'.jpg" target="_blank"><img loading="lazy" src="/alarm/'+a.id+'.jpg" alt=""><div><span>#'+a.id+' '+a.time+'</span><span class="bad">p='+a.prob.toFixed(3)+'</span></div></a>').join('');
}

function update(j){
  const i=j.info,s=j.settings;thr=s.threshold;keepSec=j.history_sec||120;
  if(!defaults){defaults=j.defaults;fillInputs(s);}
  else if(!dirty&&!(document.activeElement&&document.activeElement.matches('input')))fillInputs(s);
  for(const id of ['in-thr','in-con','in-cd','apply','reset'])$(id).disabled=!j.control;
  if(!j.control)$('msg').textContent='보기 전용 (--no-control)';
  const b=$('banner');
  if(i.prob===null){b.className='';$('bt').textContent='준비 중';$('bp').textContent=i.buffer+'/'+i.T+' 프레임';}
  else{b.className=i.alarm?'alarm':i.violence?'vio':'ok';$('bt').textContent=i.alarm?'경보 발생':i.violence?'폭력 의심':'정상';$('bp').textContent='p = '+i.prob.toFixed(3);}
  $('bc').textContent='임계값 '+thr.toFixed(3);
  document.title=(i.alarm?'[경보] ':'')+'폭력 탐지 모니터링';
  $('prob').textContent=i.prob===null?'-':i.prob.toFixed(3);
  $('prob').className='big '+(i.prob===null?'muted':i.prob>=thr?'bad':'good');
  $('hits').textContent=i.consecutive+' / '+s.consecutive;
  $('hitbar').style.width=Math.min(100,i.consecutive/s.consecutive*100)+'%';
  $('hitbar').style.background=i.consecutive>=s.consecutive?'var(--bad)':i.consecutive?'var(--warn)':'var(--ok)';
  $('fps').textContent=i.fps.toFixed(1)+' fps (목표 '+j.model.sample_fps+')';
  cls($('fps'),j.model.sample_fps-i.fps,1,3);
  $('bb').textContent=i.backbone_ms.toFixed(0)+' ms';$('hd').textContent=i.head_ms.toFixed(1)+' ms';
  $('frames').textContent=i.frames.toLocaleString();$('up').textContent=fmtUp(j.uptime);
  $('model').textContent=j.model.backbone.replace('backbone_','').replace('.tflite','')+' / T='+i.T;
  const pb=j.pib;
  if(!pb){$('pib-tag').textContent='(--pib 없음)';for(const k of ['target','value','alive','count','last']){$('pib-'+k).textContent='-';$('pib-'+k).className='muted';}}
  else{$('pib-tag').textContent='';$('pib-target').textContent=pb.target;$('pib-target').className='';
    $('pib-value').textContent=pb.value==='1'?'1 (위험)':'0';$('pib-value').className=pb.value==='1'?'bad':'good';
    $('pib-alive').textContent=pb.alive?'실행 중':'종료됨';$('pib-alive').className=pb.alive?'good':'bad';
    $('pib-count').textContent=pb.signals+'회';$('pib-count').className='';
    $('pib-last').textContent=pb.last||'-';$('pib-last').className=pb.last?'':'muted';}
  const y=j.sys;
  $('temp').textContent=y.temp_c==null?'-':y.temp_c.toFixed(1)+' °C';cls($('temp'),y.temp_c,70,80);
  $('cpu').textContent=y.cpu==null?'-':y.cpu.toFixed(0)+' %';cls($('cpu'),y.cpu,80,95);
  $('mem').textContent=y.mem==null?'-':y.mem.toFixed(0)+' %';cls($('mem'),y.mem,80,90);
  const t=y.throttled,te=$('thr');
  if(t==null){te.textContent='-';te.className='muted';}
  else if(t&0xF){const w=[];if(t&1)w.push('저전압');if(t&2)w.push('클럭 제한');if(t&4)w.push('스로틀링');if(t&8)w.push('온도 제한');te.textContent=w.join(', ');te.className='bad';}
  else if(t&0xF0000){te.textContent='정상 (과거 발생 이력)';te.className='warn';}
  else{te.textContent='정상';te.className='good';}
  if(j.alarm_total!==alarmTotal){if(alarmTotal>=0&&j.alarm_total>alarmTotal)beep();alarmTotal=j.alarm_total;alarms=j.alarms;renderAlarms();}
}

async function poll(){
  try{
    const r=await fetch('/status?since='+lastSeq,{cache:'no-store'});const j=await r.json();
    if(j.last_seq<lastSeq){pts.length=0;lastSeq=0;alarmTotal=-1;}  // 서버 재시작
    else{for(const q of j.points)pts.push(q);lastSeq=j.last_seq;}
    clockOff=j.now-Date.now()/1000;
    while(pts.length&&pts[0][1]<j.now-keepSec-2)pts.shift();
    fails=0;setConn(true);update(j);
  }catch(e){if(++fails>=2)setConn(false);}
  setTimeout(poll,500);
}

const vid=$('video');
vid.onerror=()=>{$('voff').style.display='flex';setTimeout(()=>{vid.src='/stream?t='+Date.now();},2000);};
vid.onload=()=>{$('voff').style.display='none';};

$('win').onclick=e=>{const w=e.target.dataset.w;if(!w)return;win=+w;for(const x of $('win').children)x.classList.toggle('on',x===e.target);drawChart();};
for(const id of ['in-thr','in-con','in-cd'])$(id).addEventListener('input',()=>{dirty=true;});
async function send(body){
  try{const r=await fetch('/config',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(body)});
    const j=await r.json();if(!r.ok)throw new Error(j.error||r.status);
    dirty=false;fillInputs(j);thr=j.threshold;$('msg').className='good';$('msg').textContent='적용됨 '+new Date().toLocaleTimeString();
  }catch(e){$('msg').className='bad';$('msg').textContent='실패: '+e.message;}
}
$('apply').onclick=()=>send({threshold:+$('in-thr').value,consecutive:+$('in-con').value,cooldown:+$('in-cd').value});
$('reset').onclick=()=>{if(defaults)send(defaults);};
$('sound').onclick=()=>{soundOn=!soundOn;if(soundOn&&!actx)actx=new (window.AudioContext||window.webkitAudioContext)();
  if(actx&&actx.state==='suspended')actx.resume();$('sound').textContent='경보 소리 '+(soundOn?'켬':'끔');$('sound').classList.toggle('on',soundOn);if(soundOn)beep();};

setInterval(drawChart,200);window.addEventListener('resize',drawChart);poll();
</script></body></html>"""


def make_handler(st: State, cfg: Settings, sysstats: SysStats, m: Model, args, started):
    model_info = {"backbone": m.bb_name, "sample_fps": m.cfg["sample_fps"]}

    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def _send(self, code, body, ctype):
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _json(self, obj, code=200):
            self._send(code, json.dumps(obj, ensure_ascii=False).encode("utf-8"), "application/json; charset=utf-8")

        def do_GET(self):
            u = urlparse(self.path)
            path = u.path
            if path in ("/", "/index.html"):
                self._send(200, PAGE.encode("utf-8"), "text/html; charset=utf-8")
            elif path == "/favicon.ico":
                self.send_response(204)
                self.end_headers()
            elif path == "/status":
                try:
                    since = int(parse_qs(u.query).get("since", ["0"])[0])
                except ValueError:
                    since = 0
                snap = st.snapshot(since)
                snap.update(pib=sender.status() if sender else None)
                snap.update(settings=cfg.as_dict(), defaults=cfg.defaults, control=not args.no_control,
                            sys=sysstats.data, model=model_info, history_sec=args.history_sec,
                            uptime=round(time.time() - started), now=round(time.time(), 3))
                self._json(snap)
            elif path == "/stream":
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
            elif path == "/snapshot.jpg":
                with st.lock:
                    jpg = st.jpeg
                if jpg is None:
                    self.send_error(503, "no frame yet")
                else:
                    self._send(200, jpg, "image/jpeg")
            elif path.startswith("/alarm/") and path.endswith(".jpg"):
                try:
                    jpg = st.alarm_jpeg(int(path[len("/alarm/"):-len(".jpg")]))
                except ValueError:
                    jpg = None
                if jpg is None:
                    self.send_error(404)
                else:
                    self._send(200, jpg, "image/jpeg")
            else:
                self.send_error(404)

        def do_POST(self):
            if urlparse(self.path).path != "/config":
                self.send_error(404)
                return
            if args.no_control:
                self._json({"error": "설정 변경이 꺼져 있습니다 (--no-control)"}, 403)
                return
            try:
                n = int(self.headers.get("Content-Length") or 0)
                if n > 10_000:
                    raise ValueError("요청이 너무 큽니다")
                cfg.update(json.loads(self.rfile.read(n) or b"{}"))
            except (ValueError, TypeError) as e:
                self._json({"error": str(e)}, 400)
                return
            print(f"\n[설정 변경] {cfg.as_dict()}  (from {self.client_address[0]})", flush=True)
            self._json(cfg.as_dict())

    return H


def local_ips():
    try:
        out = subprocess.run(["hostname", "-I"], capture_output=True, text=True, timeout=2).stdout.split()
        ips = [ip for ip in out if ":" not in ip]
        if ips:
            return ips
    except Exception:
        pass
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("10.255.255.255", 1))  # 실제로 패킷을 보내지 않음, 나가는 인터페이스 IP만 확인
        ip = s.getsockname()[0]
        s.close()
        return [ip]
    except Exception:
        return []


def main():
    global sender
    ap = argparse.ArgumentParser(description="[piA] ShuffleNetV2 + LSTM 폭력 탐지 → piB 전송 + 웹 모니터링")
    ap.add_argument("--pib", default=None, help="piB IP. 주면 경보 때 sender.c 로 '1' 전송")
    ap.add_argument("--pib-port", type=int, default=5005, help="piB UDP 포트 (receiver 기본 5005)")
    ap.add_argument("--pib-pulse", type=float, default=0.5, help="경보 한 번에 '1' 을 보내는 시간(초)")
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
    ap.add_argument("--history-sec", type=int, default=120, help="웹 그래프용 확률 기록 보관 시간(초)")
    ap.add_argument("--save-dir", type=Path, help="경보 순간 원본 프레임을 저장할 폴더 (지정 안 하면 저장 안 함)")
    ap.add_argument("--no-control", action="store_true", help="웹에서 설정 변경 금지 (보기 전용)")
    ap.add_argument("--log", action="store_true", help="터미널에 확률 계속 출력")
    args = ap.parse_args()

    cam = server = worker = None
    stop = threading.Event()
    try:
        if args.pib:
            sender = PiBSender(args.pib, args.pib_port, args.pib_pulse)   # 먼저 띄워서 piB 에 '0' 이 바로 가게
            print(f"piB {args.pib}:{args.pib_port} 로 '0' 전송 시작 (경보면 '1', 한 번에 {args.pib_pulse:g}초)", flush=True)
        else:
            print("⚠ --pib 가 없어 piB 로 보내지 않습니다. (웹 모니터링만)", flush=True)

        m = Model(args.model_dir, args.int8, args.threads)
        cfg = Settings(args.threshold if args.threshold is not None else m.thr, args.consecutive, args.cooldown)
        if args.source == "picam":
            cam = PiCamera(args.width, args.height, autofocus=not args.no_autofocus)
        else:
            cam = FileOrUsbCamera(args.source, args.width, args.height)

        started = time.time()
        st = State(int(args.history_sec * m.cfg["sample_fps"]) + 20)
        sysstats = SysStats()
        worker = threading.Thread(target=inference_loop, args=(cam, m, st, cfg, args, stop), daemon=True)
        worker.start()
        server = ThreadingHTTPServer((args.host, args.port), make_handler(st, cfg, sysstats, m, args, started))
        server.daemon_threads = True
        urls = [f"http://{ip}:{args.port}" for ip in local_ips()] or [f"http://<파이IP>:{args.port}"]
        print("웹 모니터링: " + "  ".join(urls) + "  | 종료: Ctrl+C", flush=True)
        if args.save_dir is not None:
            print(f"경보 스냅샷 저장 폴더: {args.save_dir.resolve()}", flush=True)
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        stop.set()
        if server:
            server.server_close()
        if worker:
            worker.join(timeout=2)
        if cam:
            cam.close()
        if sender:
            sender.close()
        print("\n종료")


if __name__ == "__main__":
    main()