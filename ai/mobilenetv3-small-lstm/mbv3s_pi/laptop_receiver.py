"""
노트북에서 라즈베리파이의 감지 결과(1 = 싸움 경보, 0 = 정상)를 실시간으로 받는 예제

실행:  python laptop_receiver.py 192.168.0.23        (라즈베리파이 IP)
       python laptop_receiver.py raspberrypi.local    (이름으로 접속되는 경우)

결과를 받아서 할 일(알림, 저장, 다른 프로그램에 전달 등)은 on_result() 안에 적으면 됩니다.
파이썬 기본 라이브러리만 사용하므로 따로 설치할 것이 없습니다.
"""
import json
import sys
import time
import urllib.request

PI = sys.argv[1] if len(sys.argv) > 1 else 'raspberrypi.local'
PORT = sys.argv[2] if len(sys.argv) > 2 else '8000'
URL = f'http://{PI}:{PORT}/events'


def on_result(r):
    """라즈베리파이에서 0.25초마다 결과가 올 때 실행됨.
    r['violence']가 1이면 싸움 경보 (점수가 임계값을 연속 3번 넘음), r['prob']는 이번 1초 구간 점수"""
    if r['violence'] == 1:
        print(f"[{r['time']}] 1  싸움 감지!  (점수 {r['prob']:.2f}, 연속 {r['consec']})")
        # 여기에 원하는 동작을 넣으세요. 예: 소리 내기, 파일에 기록, 다른 프로그램에 전달
    else:
        print(f"[{r['time']}] 0  정상      (점수 {r['prob']:.2f}, 연속 {r['consec']})")


print(f'{URL} 에 연결합니다. (종료: Ctrl+C)')
while True:
    try:
        with urllib.request.urlopen(URL, timeout=30) as resp:
            for raw in resp:
                line = raw.decode('utf-8').strip()
                if line.startswith('data:'):
                    on_result(json.loads(line[5:]))
    except KeyboardInterrupt:
        break
    except Exception as e:
        print(f'연결 끊김 ({e}). 2초 뒤 다시 연결합니다...')
        time.sleep(2)
