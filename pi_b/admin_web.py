"""관리자 웹 화면 서버 (관리사무소 근무자용).

- 파이썬 기본 라이브러리만 쓴다. 따로 설치할 것이 없다.
- orchestrator 상태를 보여 주고, 관리자 버튼(STOP_APPROVE, DISMISS, RESET)을 받는다.
- 화면 구성과 색은 docs/states.md 8절을 따른다.

실행 (레포 맨 위에서):
    python3 -m pi_b.admin_web --demo                 # 이 컴퓨터에서만 (http://localhost:5000)
    python3 -m pi_b.admin_web --demo --host 0.0.0.0  # 같은 Wi-Fi의 폰·노트북에서도 접속
    python3 -m pi_b.admin_web --video http://<Pi A IP>:8000/stream.mjpg   # 실제 영상

--demo 를 켜면 화면 아래에 가짜 입력 패널(?demo=1)이 생기고, 가짜 카메라와 가짜 ESP32가
서버 안에서 돌아간다. 장치 없이 상태가 바뀌는 것을 직접 눌러 볼 수 있다.

실제 piB와 붙일 때 (receiver/ 의 C 프로그램 piB_main 을 같은 기기에서 실행한 뒤):
    python3 -m pi_b.admin_web --bridge --host 0.0.0.0 --video http://<Pi A IP>:8000/stream.mjpg
C 프로그램이 127.0.0.1:5006 으로 상태를 보내 주고, 버튼은 127.0.0.1:5007 로 C 프로그램에 전달된다.
판단(상태 전이)은 C 쪽이 하고 이 서버는 보여 주기만 한다. (pi_b/orchestrator.py 는 --demo 전용)
"""

from __future__ import annotations

import argparse
import json
import re
import socket
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from .orchestrator import (DISMISS, RESET, STOP_APPROVE, Action, Config,
                           Orchestrator, State)

STATIC = Path(__file__).parent / "static"

# orchestrator 로그 코드 -> 관리자에게 보여 줄 한국어 문장
LOG_TEXT = {
    "T1": "의심 시작 (카메라가 위험을 판정)",
    "T2": "비명 감지 → 비상정지",
    "T3": "벽 두 번 타격 → 비상정지",
    "T4": "카메라 이상 없음 → 정상 복귀",
    "T5": "경보 진입 (관리자 판단 필요)",
    "T6": "확인 신호 없이 해제 → 정상",
    "T7": "경보 중 비명·노크 → 비상정지",
    "T8": "위험 신호가 계속됨 → 자동 비상정지",
    "T9": "관리자 정지 승인 → 비상정지",
    "T10": "관리자 오탐 해제",
    "T11": "카메라 이상 없음 → 경보 해제",
    "T12": "정지 완료 → 신고",
    "T13": "정지 명령 재전송 (응답 없음)",
    "T14": "관리자 RESET → 정상 복귀",
    "T17": "헥사보드 재연결 → 정지 명령 다시 전송",
    "D3": "카메라 없이 비명+노크 → 비상정지",
}
LOG_TEXT_PLAIN = {
    "camera offline": "카메라 연결 끊김",
    "camera back online": "카메라 연결 복구",
    "esp offline": "헥사보드 USB 연결 끊김",
    "esp back online": "헥사보드 연결 복구",
}


def format_log(text: str) -> str:
    for key, kor in LOG_TEXT_PLAIN.items():
        if text.startswith(key):
            return kor + (" (경보 해제)" if "release" in text else "")
    m = re.match(r"^(T\d+|D3)\b", text)
    if m and m.group(1) in LOG_TEXT:
        extra = re.search(r"retry (\d+)", text)
        return LOG_TEXT[m.group(1)] + (f" ({extra.group(1)}회)" if extra else "")
    if text.startswith("ignored"):
        return "무시된 입력: " + text[len("ignored "):]
    if text.startswith("stop ack"):
        return "헥사보드가 정지 명령을 받음"
    if text.startswith("stop retry exceeded"):
        return "정지 명령이 전달되지 않음 (헥사보드 이상)"
    if text.startswith("stop not completed"):
        return "정지 명령은 받았으나 정지 완료 신호가 없음 (헥사보드 확인 필요)"
    return text


class Hub:
    """orchestrator를 감싸고, 시간·로그·가짜 장치를 관리한다. 모든 접근은 lock 안에서."""

    def __init__(self, video_url: str = "", demo: bool = False):
        self.lock = threading.Lock()
        self.o = Orchestrator(time.monotonic(), Config())
        self.log: list[dict] = []
        self.video_url = video_url
        self.demo = demo
        # 가짜 장치 (demo 전용)
        self.cam_mode = "no"        # yes | no | off
        self.esp_stopped = False
        self._stop_reply_at: float | None = None
        self._ack_at: float | None = None
        self._last_cam = 0.0
        self.o.floor = 3 if demo else None
        self._add("서버 시작")

    # ---- 내부 ----
    def _add(self, text: str) -> None:
        self.log.append({"t": time.strftime("%H:%M:%S"), "text": text})
        del self.log[:-60]

    def _apply(self, acts: list[Action]) -> None:
        for a in acts:
            if a.kind == "log":
                self._add(format_log(a.arg))
            elif self.demo and a.kind == "esp":
                if a.arg == "STOP_NEAREST" and self._stop_reply_at is None:
                    t = time.monotonic()
                    self._ack_at = t + 0.2           # ACK는 바로
                    self._stop_reply_at = t + 3.0    # 정지 완료는 다음 층 도착 후 (실제는 최대 10초)
                elif a.arg == "RELEASE":
                    self.esp_stopped = False
                    self._stop_reply_at = None
                    self._ack_at = None

    # ---- 실제 장치용 입구 (receiver가 호출) ----
    def camera(self, is_yes: bool) -> None:
        with self.lock:
            self._apply(self.o.on_camera(is_yes, time.monotonic()))

    def scream(self) -> None:
        with self.lock:
            self._apply(self.o.on_scream(time.monotonic()))

    def knock(self) -> None:
        with self.lock:
            self._apply(self.o.on_knock(time.monotonic()))

    def esp_state(self, floor=None, stopped=False) -> None:
        with self.lock:
            self._apply(self.o.on_esp_state(time.monotonic(), floor, stopped))

    def esp_link(self, connected: bool) -> None:
        with self.lock:
            self._apply(self.o.on_esp_link(time.monotonic(), connected))

    def esp_ack(self) -> None:
        with self.lock:
            self._apply(self.o.on_esp_ack(time.monotonic()))

    def admin(self, event: str) -> None:
        with self.lock:
            self._apply(self.o.on_admin(event, time.monotonic()))

    # ---- 주기 처리 ----
    def step(self) -> None:
        with self.lock:
            now = time.monotonic()
            if self.demo:
                if self.cam_mode != "off" and now - self._last_cam >= 0.2:
                    self._last_cam = now
                    self._apply(self.o.on_camera(self.cam_mode == "yes", now))
                if self._ack_at is not None and now >= self._ack_at:
                    self._ack_at = None
                    self._apply(self.o.on_esp_ack(now))
                if self._stop_reply_at is not None and now >= self._stop_reply_at:
                    self.esp_stopped = True
                    self._stop_reply_at = None
                    self._apply(self.o.on_esp_state(now, self.o.floor, True))
            self._apply(self.o.tick(now))

    def demo_action(self, action: str) -> bool:
        if not self.demo:
            return False
        with self.lock:
            now = time.monotonic()
            if action in ("cam_yes", "cam_no", "cam_off"):
                self.cam_mode = action[4:]
                self._add(f"[가짜 카메라] {self.cam_mode}")
            elif action == "scream":
                self._add("[가짜 마이크] 비명")
                self._apply(self.o.on_scream(now))
            elif action == "knock":
                self._add("[가짜 진동센서] 벽 두 번")
                self._apply(self.o.on_knock(now))
                self._apply(self.o.on_knock(now + 0.3))
            else:
                return False
        return True

    def view(self) -> dict:
        with self.lock:
            snap = self.o.snapshot()
            return {
                **snap,
                "log": self.log[::-1][:40],
                "video_url": self.video_url,
                "demo": self.demo,
                "cam_mode": self.cam_mode if self.demo else None,
            }


# C 프로그램(receiver/orchestrator.c)과 같은 값 — receiver/config.h 의 ADMIN_WEB_PORT / ADMIN_CMD_PORT
WEB_PORT = 5006
CMD_PORT = 5007
CORE_TIMEOUT = 4.0       # C 프로그램이 1초마다 보내는 상태가 이만큼 안 오면 "관제 프로그램 끊김"

# C 상태 -> 화면 단계 (admin.html 의 level: 0 정상, 1 의심, 2 경보, 3 정지 중, 4 정지 완료)
BRIDGE_LEVEL = {"IDLE": (0, "NORMAL"), "ALERT": (1, "SUSPECT"), "MANAGER": (2, "ALERT")}


class BridgeHub:
    """실제 piB(C 프로그램)와 연결: 상태는 C가 UDP로 보내 주고, 버튼은 C로 전달한다.
    판단은 전부 C(orchestrator.c)가 하고, 여기서는 보여 주기만 한다. (가짜 장치·시연 패널 없음)"""
    demo = False

    def __init__(self, video_url: str = ""):
        self.lock = threading.Lock()
        self.video_url = video_url
        self.state: dict = {}
        self.last_rx = 0.0
        self.log: list[dict] = []
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.sock.bind(("127.0.0.1", WEB_PORT))
        self._add("서버 시작 (piB 연결 대기)")
        threading.Thread(target=self._recv_loop, daemon=True).start()

    def _add(self, text: str) -> None:
        self.log.append({"t": time.strftime("%H:%M:%S"), "text": text})
        del self.log[:-60]

    def _recv_loop(self) -> None:
        while True:
            data, _ = self.sock.recvfrom(2048)
            try:
                msg = json.loads(data.decode("utf-8", "replace"))
            except ValueError:
                continue
            with self.lock:
                if msg.get("t") == "state":
                    self.state = msg
                    self.last_rx = time.monotonic()
                elif msg.get("t") == "log":
                    self._add(str(msg.get("text", "")))

    def step(self) -> None:
        pass

    def demo_action(self, action: str) -> bool:
        return False

    def admin(self, event: str) -> None:
        self.sock.sendto(event.encode(), ("127.0.0.1", CMD_PORT))
        with self.lock:
            self._add(f"관리자 버튼: {event}")

    def view(self) -> dict:
        with self.lock:
            st, alive = self.state, time.monotonic() - self.last_rx < CORE_TIMEOUT
            name = st.get("state", "IDLE")
            if name == "EMERGENCY":
                level, label = (4, "REPORTED") if st.get("stopped") else (3, "CONFIRMED")
            else:
                level, label = BRIDGE_LEVEL.get(name, (0, "NORMAL"))
            buttons = {"MANAGER": [STOP_APPROVE, DISMISS], "EMERGENCY": [RESET]}.get(name, [])
            floor = st.get("floor") or None
            return {
                "state": label, "level": level, "floor": floor,
                "camera_offline": bool(st) and not st.get("pia"),
                "esp_offline": bool(st) and not st.get("esp"),
                "core_offline": not alive,
                "signal_gone": name == "MANAGER" and bool(st.get("pia")) and not st.get("danger_sec"),
                "buttons": buttons if alive else [],
                "log": self.log[::-1][:40],
                "video_url": self.video_url, "demo": False, "cam_mode": None,
            }


class Handler(BaseHTTPRequestHandler):
    hub: Hub

    def log_message(self, *args):    # 접속 로그는 조용히
        pass

    def _send(self, code: int, body: bytes, ctype: str) -> None:
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        path = self.path.split("?")[0]
        if path == "/":
            self._send(200, (STATIC / "admin.html").read_bytes(), "text/html; charset=utf-8")
        elif path == "/api/state":
            self._send(200, json.dumps(self.hub.view(), ensure_ascii=False).encode(),
                       "application/json; charset=utf-8")
        else:
            self._send(404, b"not found", "text/plain")

    def _same_origin_json(self) -> bool:
        """다른 사이트가 브라우저를 통해 몰래 보내는 요청(CSRF)을 막는다.
        - Content-Type이 application/json이어야 한다. 다른 사이트가 이 형식으로 보내려면
          브라우저가 먼저 허락을 묻는데(CORS preflight), 이 서버는 허락하지 않는다.
        - Origin 헤더가 있으면 이 서버 주소와 같아야 한다.
        """
        if not self.headers.get("Content-Type", "").startswith("application/json"):
            return False
        origin = self.headers.get("Origin")
        return origin is None or origin == f"http://{self.headers.get('Host', '')}"

    def do_POST(self):
        if not self._same_origin_json():
            return self._send(403, b"forbidden", "text/plain")
        try:
            length = int(self.headers.get("Content-Length", 0))
            if not 0 <= length <= 4096:
                raise ValueError
            data = json.loads(self.rfile.read(length) or b"{}")
        except (ValueError, json.JSONDecodeError):
            return self._send(400, b"bad request", "text/plain")
        path = self.path.split("?")[0]
        if path == "/api/admin" and data.get("event") in (STOP_APPROVE, DISMISS, RESET):
            self.hub.admin(data["event"])
            self._send(200, b"{}", "application/json")
        elif path == "/api/demo" and self.hub.demo_action(str(data.get("action", ""))):
            self._send(200, b"{}", "application/json")
        else:
            self._send(400, b"bad request", "text/plain")


def main() -> None:
    ap = argparse.ArgumentParser(description="관리자 웹 화면")
    ap.add_argument("--host", default="127.0.0.1", help="다른 기기에서 접속하려면 0.0.0.0")
    ap.add_argument("--port", type=int, default=5000)
    ap.add_argument("--video", default="", help="Pi A MJPEG 주소. 비우면 샘플 영상")
    ap.add_argument("--demo", action="store_true", help="가짜 카메라·ESP32와 시연 패널 켜기")
    ap.add_argument("--bridge", action="store_true", help="실제 piB(C 프로그램 piB_main)와 연결 (상태 수신·버튼 전달)")
    args = ap.parse_args()

    hub = BridgeHub(args.video) if args.bridge else Hub(args.video, args.demo)
    Handler.hub = hub

    def loop():
        while True:
            hub.step()
            time.sleep(0.1)
    threading.Thread(target=loop, daemon=True).start()

    srv = ThreadingHTTPServer((args.host, args.port), Handler)
    print(f"관리자 화면: http://{'localhost' if args.host == '127.0.0.1' else args.host}:{args.port}"
          f"{'/?demo=1' if args.demo else ''}")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
