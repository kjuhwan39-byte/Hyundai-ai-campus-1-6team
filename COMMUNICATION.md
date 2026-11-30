# 라즈베리파이 간 통신 방식 (UDP + JSON)

엘리베이터 안전감지 프로젝트에서 라즈베리파이끼리 메시지를 주고받는 방식을 정리한 문서입니다.

## 1. 개요

| 항목 | 내용 |
|---|---|
| 통신 방식 | **UDP** (Python `socket`, `SOCK_DGRAM`) |
| 데이터 형식 | **JSON** |
| 신뢰성 보완 | 메시지 번호(`id`) + **ACK 답장** + **재전송** + **중복 무시** |
| 네트워크 | 모든 장치를 같은 Wi-Fi(공유기/핫스팟)에 연결 |
| 기본 포트 | `5005` |

### 왜 UDP인가?
- 연결 과정이 없어 **빠르고 가볍습니다.**
- 대신 UDP는 **도착을 보장하지 않으므로**, 위험 감지·정지 명령처럼 놓치면 안 되는 메시지를 위해 **ACK와 재전송을 직접 구현**했습니다.

> UDP의 속도를 활용하되, 안전에 중요한 메시지는 ACK·재전송으로 신뢰성을 보완한다.

---

## 2. 네트워크 설정

### 2-1. Wi-Fi 연결 (각 파이에서)
```bash
sudo nmcli dev wifi connect '와이파이이름(SSID)' password '비밀번호'
```
- SSID = Wi-Fi 이름 (대소문자·띄어쓰기 정확히)
- ESP32도 같이 붙일 경우 **2.4GHz** 네트워크 사용 (ESP32는 5GHz 미지원)
- 비밀번호에 `!` 등 특수문자가 있으면 **작은따옴표**로 감싸기

연결 상태 확인:
```bash
nmcli connection show   # DEVICE 칸에 wlan0이 있으면 연결됨
```

### 2-2. IP 확인
```bash
hostname -I
```
두 파이의 IP 앞 세 자리가 같으면(예: `192.168.0.21`, `192.168.0.22`) 같은 네트워크입니다.

### 2-3. 연결 테스트
```bash
ping -c 3 <상대 파이 IP>
```
`64 bytes from ...`이 나오면 정상입니다. 받는 쪽에서 직접 확인하려면:
```bash
sudo apt install tcpdump
sudo tcpdump -i wlan0 icmp
```

---

## 3. 메시지 형식 (JSON)

모든 메시지는 JSON 객체이며, 보내는 쪽에서 `id`를 자동으로 붙입니다.

### 3-1. 공통 필드
| 필드 | 타입 | 설명 |
|---|---|---|
| `id` | int | 메시지 번호 (전송 시각 ms). 자동 부여 |
| `type` | string | 메시지 종류 |

### 3-2. 메시지 예시
위험 감지 (카메라 파이 → 제어 파이)
```json
{ "id": 1764469502000, "type": "danger_detected", "source": "pi-cam", "confidence": 0.87 }
```

사용자 확인 결과 (센서 → 제어 파이)
```json
{ "id": 1764469505000, "type": "confirm", "method": "knock", "count": 2 }
```

엘리베이터 제어 명령 (제어 파이 → ESP32)
```json
{ "id": 1764469506000, "type": "cmd", "cmd": "stop_nearest", "direction": "up" }
```

ACK 답장 (받는 쪽 → 보내는 쪽)
```json
{ "ack": 1764469502000 }
```

---

## 4. 신뢰성 처리 방식

```
보내는 쪽                          받는 쪽
   | ---- {id:101, type:...} ---->  |  처리 + 기록
   | <------- {ack:101} ----------  |
   |                                |
   | ---- {id:102} ----X (유실)      |
   |   (0.3초 응답 없음 → 재전송)      |
   | ---- {id:102} -------------->  |  처리 + 기록
   | <------- {ack:102} ----------  |
   |                                |
   | ---- {id:102} (중복) -------->  |  ACK만 다시 보내고 처리 X
```

1. 보내는 쪽은 메시지에 `id`를 붙여 전송
2. 받는 쪽은 받자마자 `{"ack": id}` 답장
3. 보내는 쪽은 **0.3초** 안에 ACK가 없으면 재전송 (**최대 5회**, 약 1.5초)
4. 받는 쪽은 이미 받은 `id`면 **ACK만 보내고 처리하지 않음** (엘리베이터가 두 번 멈추는 것 방지)
5. 끝까지 ACK가 없으면 `False` 반환 → 실패 처리(로그, 경보 등)

---

## 5. 코드

### 5-1. 받는 쪽 `receiver.py`
```python
import socket, json

PORT = 5005

sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)  # SOCK_DGRAM = UDP
sock.bind(("0.0.0.0", PORT))                             # 모든 인터페이스에서 수신
seen = set()

print(f"UDP 수신 대기 중 (포트 {PORT})")

while True:
    data, addr = sock.recvfrom(1024)
    msg = json.loads(data)

    # 받았다고 답장(ACK)
    sock.sendto(json.dumps({"ack": msg["id"]}).encode(), addr)

    # 중복 메시지는 처리하지 않음
    if msg["id"] in seen:
        continue
    seen.add(msg["id"])

    print("받음:", msg, "from", addr)
    # TODO: msg["type"]에 따라 처리
    # if msg["type"] == "danger_detected": ...
```

### 5-2. 보내는 쪽 `sender.py`
```python
import socket, json, time

def send_reliable(msg, ip, port=5005, retries=5, timeout=0.3):
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)  # UDP
    sock.settimeout(timeout)
    msg["id"] = int(time.time() * 1000)                      # 메시지 번호
    data = json.dumps(msg).encode()

    for _ in range(retries):
        sock.sendto(data, (ip, port))
        try:
            reply, _ = sock.recvfrom(1024)
            if json.loads(reply).get("ack") == msg["id"]:
                return True                                  # 전달 성공
        except socket.timeout:
            pass                                             # 응답 없음 → 재전송
    return False                                             # 최종 실패


if __name__ == "__main__":
    RECEIVER_IP = "192.168.0.22"   # ← 받는 쪽 파이의 IP (hostname -I 로 확인)

    ok = send_reliable({"type": "danger_detected", "confidence": 0.87}, RECEIVER_IP)
    print("전달 성공" if ok else "전달 실패")
```

### 5-3. 코드에서 UDP를 정하는 부분
| 코드 | 의미 |
|---|---|
| `socket.SOCK_DGRAM` | UDP 사용 (`SOCK_STREAM`이면 TCP) |
| `sendto(data, (ip, port))` | 연결 없이 주소를 지정해 바로 전송 |
| `recvfrom(1024)` | 데이터와 함께 보낸 쪽 주소도 받음 → ACK 답장에 사용 |

`connect()`, `listen()`, `accept()`가 없는 것이 UDP의 특징입니다.

---

## 6. 실행 방법

1. 받는 쪽 IP 확인: `hostname -I`
2. `sender.py`의 `RECEIVER_IP`를 받는 쪽 IP로 수정
3. **받는 쪽을 먼저 실행**
   ```bash
   python3 receiver.py
   ```
4. 보내는 쪽 실행
   ```bash
   python3 sender.py
   ```
5. 결과 확인
   - 받는 쪽: `받음: {...}`
   - 보내는 쪽: `전달 성공`

> UDP는 받는 쪽이 꺼져 있으면 메시지가 사라집니다. 재전송 덕분에 약 1.5초의 여유가 있지만, 실제 운용 시에는 받는 쪽을 부팅 시 자동 실행(systemd)하도록 설정할 예정입니다.

---

## 7. 포트 할당 (예정)

| 장치 | 역할 | 수신 포트 |
|---|---|---|
| 제어 파이 | 감지·확인 결과 수신, 판단 | 5005 |
| ESP32 | 엘리베이터 제어 명령 수신 | 5006 |
| (추가 장치) | | 5007~ |

장치마다 포트를 다르게 정해 두면 디버깅이 쉽습니다.

---

## 8. 문제 해결

| 증상 | 원인 / 해결 |
|---|---|
| `ping` 응답 없음 | 학교·회사 Wi-Fi의 **AP 격리** 가능성 → 휴대폰 핫스팟이나 개인 공유기 사용 |
| `nmcli` 실행 시 `key-mgmt: property is missing` | 이미 같은 이름으로 연결된 상태일 수 있음 → `nmcli connection show`로 확인 |
| `sudo`가 비활성화되어 있다는 메시지 | 윈도우 터미널에서 실행한 것 → **파이 터미널**(SSH 등)에서 실행 |
| 항상 `전달 실패` | 받는 쪽 미실행, IP 오타, 포트 불일치 확인 |
| `vi`에서 화살표 키가 `A`, `B`로 입력됨 | `nano` 사용 권장 또는 `sudo apt install vim` |

---

## 9. 보안 참고

- 현재 메시지는 **평문**으로 전송되므로 같은 네트워크에 있는 사람이 내용을 볼 수 있습니다.
- 시연은 **개인 공유기/핫스팟**에서만 진행합니다.
- 실제 엘리베이터 적용 시에는 위조된 정지 명령을 막기 위해 **메시지 인증**(예: HMAC 서명)이 필요합니다.
- 파이 기본 계정 비밀번호 변경, SSH 키 로그인 사용을 권장합니다.
