"""Pi B orchestrator: 위험 단계를 결정하는 상태 머신.

전이 규칙의 기준은 docs/states.md (T1~T15). 주석의 T번호가 그 표의 번호다.

설계 원칙
- 이 파일은 **입출력을 하지 않는다.** 소켓, 시리얼, 스피커, LCD를 직접 건드리지 않고,
  이벤트를 받으면 "해야 할 일(Action) 목록"을 돌려준다. 실제 실행은 바깥 계층이 한다.
  그래서 가짜 장치 없이도 시나리오 테스트가 가능하다.
- 시간은 `now`(초)를 인자로 받는다. 테스트에서 시간을 마음대로 돌릴 수 있다.
- 메시지 중복 제거(같은 id 무시)는 receiver 계층의 일이다. 여기서는 하지 않는다.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import IntEnum
from typing import Optional


class State(IntEnum):
    NORMAL = 0      # 정상
    SUSPECT = 1     # 의심: 카메라 yes 연속
    ALERT = 2       # 의심 경보: 관리자에게 알림, 정지는 안 함
    CONFIRMED = 3   # 확인: 비상정지 명령 전송 중
    REPORTED = 4    # 신고: 정지 완료, 경보, 관리자 해제 전까지 유지


# 관리자 이벤트 (웹 버튼 또는 개발용 키 s/d/r이 이 값을 넘긴다)
STOP_APPROVE = "STOP_APPROVE"
DISMISS = "DISMISS"
RESET = "RESET"


@dataclass(frozen=True)
class Config:
    """초기값. docs/states.md 4절 참고. 실험 후 조정한다."""
    suspect_frames: int = 5        # 카메라 yes 연속 횟수 (모델팀이 정함)
    clear_sec: float = 2.0         # no가 이만큼 이어지면 의심/경보 해제
    confirm_timeout: float = 20.0  # 의심 후 확인 신호를 기다리는 시간 -> ALERT
    alert_stop_sec: float = 20.0   # ALERT에서 yes가 이만큼 더 이어지면 정지
    alert_cooldown: float = 60.0   # 오탐 해제 후 의심 전환을 막는 시간
    knock_window: float = 3.0      # 이 안에 노크 2회
    cam_timeout: float = 3.0       # 카메라 메시지가 없으면 camera_offline
    # hw_main 기준: ESP32는 w를 받으면 바로 "EMERGENCY triggered"(ACK)를 보내고,
    # 다음 층에 도착한 뒤에야 "EMERGENCY at floor N"(정지 완료)을 보낸다 (이동 제한 10초).
    ack_timeout: float = 1.0       # 명령 ACK를 기다리는 시간 (receiver/config.h ESP_ACK_TIMEOUT)
    ack_tries: int = 3             # 처음 전송 포함 전송 횟수 (ESP_ACK_TRIES)
    stop_done_timeout: float = 12.0  # ACK 후 정지 완료를 기다리는 시간 (펌웨어 MOVE_TIMEOUT 10초 + 여유)
    # D3(카메라 오프라인일 때 비명+노크 둘 다)에서 "둘 다"로 보는 시간 창.
    # states.md에 아직 없는 값이므로 팀 확정 필요.
    sensor_pair_window: float = 10.0


@dataclass(frozen=True)
class Action:
    """바깥 계층이 실행할 일. kind: voice | lcd | esp | alarm | log"""
    kind: str
    arg: str = ""


class Orchestrator:
    def __init__(self, now: float, cfg: Config = Config()):
        self.cfg = cfg
        self.state = State.NORMAL
        self.floor: Optional[int] = None
        self.camera_offline = False
        self.esp_offline = False

        self._last_camera = now
        self._yes_count = 0
        self._no_since: Optional[float] = None    # SUSPECT/ALERT에서 no가 시작된 시각
        self._confirm_start = 0.0                 # SUSPECT 진입 시각
        self._alert_yes_since: Optional[float] = None
        self._cooldown_until = 0.0
        self._knock_times: list[float] = []
        self._last_scream = -1e9
        self._last_knock = -1e9
        self._stop_sent_at = 0.0
        self._stop_tries = 0
        self._stop_acked = False
        self._stop_fault = False

    # ---------- 입력 이벤트 ----------

    def on_camera(self, is_yes: bool, now: float) -> list[Action]:
        """Pi A가 보낸 yes/no 한 건."""
        acts: list[Action] = []
        self._last_camera = now
        if self.camera_offline:
            self.camera_offline = False
            acts.append(Action("log", "camera back online"))
            acts += self._lcd()

        if is_yes:
            self._yes_count += 1
            self._no_since = None
        else:
            self._yes_count = 0
            if self._no_since is None:
                self._no_since = now

        s = self.state
        if s == State.NORMAL:
            # T1
            if (self._yes_count >= self.cfg.suspect_frames
                    and now >= self._cooldown_until):
                self.state = State.SUSPECT
                self._confirm_start = now
                acts += [Action("voice", "confirm_request"),
                         Action("log", "T1 NORMAL->SUSPECT")]
        elif s == State.SUSPECT:
            # T4
            if self._no_for(now) >= self.cfg.clear_sec:
                acts += self._to_normal("T4 SUSPECT->NORMAL")
        elif s == State.ALERT:
            # T8 추적, T11
            if is_yes:
                if self._alert_yes_since is None:
                    self._alert_yes_since = now
            else:
                self._alert_yes_since = None
                if self._no_for(now) >= self.cfg.clear_sec:
                    acts += self._to_normal("T11 ALERT->NORMAL")
        return acts

    def on_scream(self, now: float) -> list[Action]:
        """마이크가 비명(SCREAM_DB 이상)을 판정."""
        self._last_scream = now
        if self.state in (State.SUSPECT, State.ALERT):
            return self._confirm(now, "T2" if self.state == State.SUSPECT else "T7")
        return self._check_sensor_only(now)

    def on_knock(self, now: float) -> list[Action]:
        """진동 센서가 벽 타격 1회를 감지. knock_window 안에 2회면 확인."""
        self._knock_times = [t for t in self._knock_times
                             if now - t <= self.cfg.knock_window]
        self._knock_times.append(now)
        if len(self._knock_times) < 2:
            return []
        self._knock_times.clear()
        self._last_knock = now
        if self.state in (State.SUSPECT, State.ALERT):
            return self._confirm(now, "T3" if self.state == State.SUSPECT else "T7")
        return self._check_sensor_only(now)

    def on_esp_state(self, now: float, floor: Optional[int] = None,
                     stopped: bool = False) -> list[Action]:
        """헥사보드 STATE. stopped=True면 '정지 완료'."""
        acts: list[Action] = []
        if floor is not None:
            self.floor = floor
        if self.esp_offline:
            self.esp_offline = False
            acts.append(Action("log", "esp back online"))
        # T12
        if self.state == State.CONFIRMED and stopped:
            self.state = State.REPORTED
            acts += [Action("alarm", "on"),
                     Action("log", "T12 CONFIRMED->REPORTED")] + self._lcd()
        return acts

    def on_esp_link(self, now: float, connected: bool) -> list[Action]:
        """USB 시리얼 연결 변화 (serial_bridge의 끊김/재연결 알림).
        ESP32는 주기 신호를 보내지 않으므로 '연결 끊김'만 오프라인으로 본다.
        재연결이면 ESP32가 재부팅되어 비상 상태를 잃었을 수 있어, 정지 중이면 명령을 다시 보낸다."""
        if not connected:
            if self.esp_offline:
                return []
            self.esp_offline = True
            return [Action("log", "esp offline"), Action("lcd", "장치 이상")]
        acts: list[Action] = []
        if self.esp_offline:
            self.esp_offline = False
            acts.append(Action("log", "esp back online"))
            acts += self._lcd()
        if self.state in (State.CONFIRMED, State.REPORTED):
            if self.state == State.CONFIRMED:
                self._stop_sent_at = now
                self._stop_tries = 1
                self._stop_acked = False
                self._stop_fault = False
            acts += [Action("esp", "STOP_NEAREST"), Action("log", "T17 esp reconnected: resend stop")]
        return acts

    def on_esp_ack(self, now: float) -> list[Action]:
        """헥사보드가 비상정지 명령을 받았다는 ACK. 정지 완료는 on_esp_state(stopped=True)."""
        if self.state == State.CONFIRMED and not self._stop_acked:
            self._stop_acked = True
            self._stop_sent_at = now          # 이제부터 정지 완료를 기다린다
            return [Action("log", "stop ack")]
        return []

    def on_admin(self, event: str, now: float) -> list[Action]:
        """관리자 입력. 쓸 수 없는 상태에서는 무시하고 로그만 남긴다."""
        s = self.state
        if event == STOP_APPROVE and s == State.ALERT:       # T9
            return self._confirm(now, "T9")
        if event == DISMISS and s == State.ALERT:            # T10
            self._cooldown_until = now + self.cfg.alert_cooldown
            return self._to_normal("T10 ALERT->NORMAL (오탐 해제)")
        if event == RESET and s == State.REPORTED:           # T14
            acts = [Action("alarm", "off"), Action("esp", "RELEASE")]
            return acts + self._to_normal("T14 REPORTED->NORMAL")
        return [Action("log", f"ignored {event} in {s.name}")]

    # ---------- 주기 처리 (0.1초 정도마다 호출) ----------

    def tick(self, now: float) -> list[Action]:
        acts: list[Action] = []
        cfg = self.cfg

        # 장치 이상
        if not self.camera_offline and now - self._last_camera > cfg.cam_timeout:
            self.camera_offline = True
            acts.append(Action("log", "camera offline"))
            if self.state in (State.SUSPECT, State.ALERT):
                acts += self._to_normal("camera offline: release")
            acts += self._lcd()

        s = self.state
        if s == State.SUSPECT:
            # T5 / T6
            if now - self._confirm_start >= cfg.confirm_timeout:
                if self._yes_count > 0:
                    self.state = State.ALERT
                    self._alert_yes_since = now
                    acts += [Action("voice", "recheck"),
                             Action("log", "T5 SUSPECT->ALERT")] + self._lcd()
                else:
                    acts += self._to_normal("T6 SUSPECT->NORMAL")
        elif s == State.ALERT:
            # T8
            if (self._alert_yes_since is not None
                    and now - self._alert_yes_since >= cfg.alert_stop_sec):
                acts += self._confirm(now, "T8")
        elif s == State.CONFIRMED:
            if not self._stop_acked:
                # T13: ACK가 없으면 재전송
                if now - self._stop_sent_at >= cfg.ack_timeout:
                    if self._stop_tries < cfg.ack_tries:
                        self._stop_tries += 1
                        self._stop_sent_at = now
                        acts += [Action("esp", "STOP_NEAREST"),
                                 Action("log", f"T13 retry {self._stop_tries}")]
                    elif not self._stop_fault:
                        acts += self._stop_failed("stop retry exceeded: no ack")
            elif (now - self._stop_sent_at >= cfg.stop_done_timeout
                    and not self._stop_fault):
                # T16: ACK는 왔는데 정지 완료가 안 옴 -> 재전송하지 않고 알림만
                acts += self._stop_failed("stop not completed after ack")
        return acts

    # ---------- 화면용 ----------

    def snapshot(self) -> dict:
        """웹 관리자 화면, LCD, 로그가 쓰는 현재 상태."""
        return {"state": self.state.name, "level": int(self.state),
                "floor": self.floor, "camera_offline": self.camera_offline,
                "esp_offline": self.esp_offline,
                "buttons": self.buttons()}

    def buttons(self) -> list[str]:
        """지금 화면에 띄울 관리자 버튼 (states.md 8절)."""
        if self.state == State.ALERT:
            return [STOP_APPROVE, DISMISS]
        if self.state == State.REPORTED:
            return [RESET]
        return []

    # ---------- 내부 ----------

    def _no_for(self, now: float) -> float:
        return 0.0 if self._no_since is None else now - self._no_since

    def _floor_text(self) -> str:
        return f"{self.floor}층" if self.floor is not None else "?층"

    def _lcd(self) -> list[Action]:
        if self.camera_offline:
            return [Action("lcd", "카메라 오프라인")]
        text = {
            State.NORMAL: "정상",
            State.SUSPECT: "정상",   # 의심 단계는 LCD를 바꾸지 않는다
            State.ALERT: f"{self._floor_text()} 의심 상황",
            State.CONFIRMED: "비상정지 중...",
            State.REPORTED: f"{self._floor_text()} 상황 발생",
        }[self.state]
        return [Action("lcd", text)]

    def _to_normal(self, why: str) -> list[Action]:
        self.state = State.NORMAL
        self._yes_count = 0
        self._no_since = None
        self._alert_yes_since = None
        return [Action("log", why)] + self._lcd()

    def _confirm(self, now: float, why: str) -> list[Action]:
        """CONFIRMED로 가고 비상정지 명령을 보낸다 (T2, T3, T7, T8, T9)."""
        self.state = State.CONFIRMED
        self._stop_sent_at = now
        self._stop_tries = 1
        self._stop_acked = False
        self._stop_fault = False
        self._alert_yes_since = None
        return [Action("esp", "STOP_NEAREST"), Action("voice", "stopping"),
                Action("log", f"{why} ->CONFIRMED")] + self._lcd()

    def _stop_failed(self, why: str) -> list[Action]:
        self._stop_fault = True
        self.esp_offline = True
        return [Action("log", why), Action("voice", "esp_fault"),
                Action("lcd", "장치 이상")]

    def _check_sensor_only(self, now: float) -> list[Action]:
        """D3: 카메라 오프라인이면 비명과 노크가 둘 다 있을 때만 확인."""
        if self.state != State.NORMAL or not self.camera_offline:
            return []
        w = self.cfg.sensor_pair_window
        if now - self._last_scream <= w and now - self._last_knock <= w:
            return self._confirm(now, "D3 sensor-only")
        return []
