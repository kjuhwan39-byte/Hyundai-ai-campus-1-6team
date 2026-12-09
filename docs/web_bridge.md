# 관리자 웹 화면 ↔ piB(C 프로그램) 연결

브랜치 `feat/web-bridge` (hw_main 기준). 관리사무소 근무자가 웹 화면에서 piB의 실제 상태를 보고, 정지 승인 / 오탐 해제 / 운행 재개 버튼으로 piB를 제어한다.

## 실행 (Pi B 한 대에서)

```
cd receiver && make && ./piB_main            # 평소처럼 실행 (시험은 --no-esp)
python3 -m pi_b.admin_web --bridge --host 0.0.0.0 --video http://<PiA IP>:8000/stream.mjpg
```

브라우저: `http://<PiB IP>:5000` (`--video` 를 생략하면 샘플 영상)

## 통신 (같은 기기 안 UDP, 127.0.0.1 전용 — 포트는 receiver/config.h)

| 방향   | 포트 | 내용                                                                        |
| ------ | ---- | --------------------------------------------------------------------------- |
| C → 웹 | 5006 | 1초마다 + 변화가 있을 때 `{"t":"state",...}`, 기록 `{"t":"log","text":...}` |
| 웹 → C | 5007 | `STOP_APPROVE` / `DISMISS` / `RESET` 한 줄                                  |

## 상태

C `IDLE / ALERT / EMERGENCY` 에 **MANAGER** 추가.

- ALERT에서 비명·노크 확인 없이 3초가 끝났는데 piA가 아직 `1` 이면(PERSIST_SEC) → **MANAGER**. 엘리베이터는 멈추지 않고 웹에 "정지 승인 / 오탐 해제" 표시.
- MANAGER → EMERGENCY: 웹 정지 승인, 비명·노크 확인, 위험 신호(1)가 합계 MANAGER_STOP_SEC(시험 중 60초, 최종값은 팀과 결정) 이어짐(자동 정지, 신호가 없는 동안은 시간이 흐르지 않음)
- MANAGER → IDLE: 웹 오탐 해제뿐(이후 MANAGER_COOLDOWN 60초 새 신호 무시). piA가 `0`으로 돌아가도 자동 복귀하지 않고, 웹에 "위험 신호는 사라졌지만 확인 필요"만 표시
- 웹 RESET = piB 키보드 `e` (ESP32가 비상 층 도착·문 열림 뒤에만 해제)
- 웹 화면 단계: IDLE=정상, ALERT=의심, MANAGER=경보, EMERGENCY=정지 중 → "EMERGENCY at floor N: door open" 읽으면 정지 완료

화면은 관제 프로그램 상태가 4초간 안 오면 "관제 프로그램 끊김" 안내를 띄우고 버튼을 숨긴다.

## 팀원이 실제 장비로 확인할 것

1. `make` 후 ESP32 연결해서 MANAGER → 정지 승인 → 정지 완료(문 열림) → RESET 흐름
2. 시리얼 케이블 뽑기/꽂기 → 웹에 "제어 장치 이상" 표시/복구
3. PERSIST_SEC · MANAGER_* 값은 모델팀이 잰 오탐 지속 시간으로 조정 (receiver/config.h)
