"""라즈베리파이 추론 속도 측정
사용법:  python3 pi_speed_test.py        (이 파일과 .tflite 파일들이 같은 폴더에 있어야 함)
필요한 패키지:  pip install ai-edge-litert numpy opencv-python-headless
"""
import os, time, glob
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
FRAMES = 10
RUNS = 30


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
prep_ms = 0.0
try:
    import cv2
    raw = (np.random.rand(480, 640, 3) * 255).astype(np.uint8)
    def prep():
        rgb = cv2.cvtColor(raw, cv2.COLOR_BGR2RGB)
        return cv2.resize(rgb, (224, 224), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
    prep_ms, _ = bench(prep)
    print(f'  전처리 (640x480 → 224)        {prep_ms:7.1f} ms / 프레임')
except ImportError:
    print('  (opencv가 없어서 전처리 시간은 뺐습니다)')

lstm_ms, _ = bench(load(os.path.join(HERE, 'lstm_ensemble_fp32.tflite')))
print(f'  LSTM 앙상블                    {lstm_ms:7.1f} ms / 클립')

for name in ('effnet_b0_ft_fp32.tflite', 'effnet_b0_ft_int8.tflite'):
    path = os.path.join(HERE, name)
    if not os.path.exists(path):
        continue
    med, p90 = bench(load(path))
    clip = FRAMES * (prep_ms + med) + lstm_ms
    print(f'  EfficientNet ({name.split("_")[-1][:-7]})          {med:7.1f} ms / 프레임 (느린 10%: {p90:.1f})')
    print(f'  → 1초 클립 처리 {clip:7.0f} ms : ' + ('실시간 가능' if clip < 1000 else f'실시간보다 {clip / 1000:.1f}배 느림'))
