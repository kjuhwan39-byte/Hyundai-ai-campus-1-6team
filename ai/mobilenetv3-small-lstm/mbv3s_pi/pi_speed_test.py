"""라즈베리파이 추론 속도 측정 - MobileNetV3-Small + LSTM (MIL seed44)
사용법:  python3 pi_speed_test.py        (이 파일과 .tflite 파일들이 같은 폴더에 있어야 함)
필요한 패키지:  pip install ai-edge-litert numpy opencv-python-headless

판정 방식 (infer_pi.py와 같음)
  - 초당 16장, 최근 16장(1초)을 LSTM으로 판정
  - MobileNet은 프레임마다 한 번만 (특징을 모아 둠), LSTM은 새 프레임 4장마다 한 번
  → 실시간 조건: 프레임 1장 처리(전처리 + MobileNet) + LSTM/4 < 62.5 ms (= 1000 / 16)
"""
import os, time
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
THREADS = os.cpu_count() or 4
FPS = 16                  # 초당 16장
FRAMES = 16               # 1초 구간 = 16장
STRIDE = 4                # 4장마다 LSTM 판정
CAM_W, CAM_H = 640, 360   # 카메라 입력 크기 (infer_pi.py 기본값)
RUNS = 30
BUDGET_MS = 1000 / FPS    # 프레임당 쓸 수 있는 시간 62.5 ms


def bench(fn, runs=RUNS, warmup=3):
    for _ in range(warmup):
        fn()
    t = []
    for _ in range(runs):
        s = time.perf_counter(); fn(); t.append(time.perf_counter() - s)
    t = np.array(t) * 1000
    return float(np.median(t)), float(np.percentile(t, 90))


def load(path):
    it = Interpreter(model_path=path, num_threads=THREADS)
    it.allocate_tensors()
    inp, out = it.get_input_details()[0], it.get_output_details()[0]
    x = np.random.rand(*inp['shape']).astype(np.float32)
    def run():
        it.set_tensor(inp['index'], x); it.invoke(); return it.get_tensor(out['index'])
    return run


print(f'CPU 스레드 {THREADS}개, {RUNS}회 측정 (중앙값 / 느린 10%)')
print(f'실시간 기준: 프레임당 {BUDGET_MS:.1f} ms 안에 처리 (초당 {FPS}장)')
prep_ms = 0.0
try:
    import cv2
    raw = (np.random.rand(CAM_H, CAM_W, 3) * 255).astype(np.uint8)
    def prep():
        # 정규화(mean/std)는 tflite 안에 들어 있음 → RGB 변환, 224로 줄이기, /255 만
        rgb = cv2.cvtColor(raw, cv2.COLOR_BGR2RGB)
        return cv2.resize(rgb, (224, 224), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
    prep_ms, _ = bench(prep)
    print(f'  전처리 ({CAM_W}x{CAM_H} → 224)        {prep_ms:7.1f} ms / 프레임')
except ImportError:
    print('  (opencv가 없어서 전처리 시간은 뺐습니다)')

lstm_ms, lstm_p90 = bench(load(os.path.join(HERE, 'lstm_head_fp32.tflite')))
print(f'  LSTM head                      {lstm_ms:7.1f} ms / 판정 (느린 10%: {lstm_p90:.1f})')

for name in ('mbv3s_fp32.tflite', 'mbv3s_int8.tflite'):
    path = os.path.join(HERE, name)
    if not os.path.exists(path):
        continue
    med, p90 = bench(load(path))
    per_frame = prep_ms + med + lstm_ms / STRIDE           # 스트리밍: 프레임마다 평균 처리 시간
    clip = FRAMES * (prep_ms + med) + lstm_ms              # 참고: 16장을 매번 처음부터 다 계산할 때
    tag = name.split('_')[-1][:-7]
    print(f'  MobileNetV3-S ({tag})           {med:7.1f} ms / 프레임 (느린 10%: {p90:.1f})')
    print(f'  → 스트리밍 프레임당 {per_frame:6.1f} ms, 최대 {1000 / per_frame:5.1f} fps : '
          + ('실시간 가능' if per_frame < BUDGET_MS else f'실시간보다 {per_frame / BUDGET_MS:.1f}배 느림'))
    print(f'    (참고) 1초 구간 16장을 한 번에 처리하면 {clip:6.0f} ms')
