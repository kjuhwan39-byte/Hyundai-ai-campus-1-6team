"""
사람 감지 모델(.tflite)이 rvd_pi.py와 맞는지 확인하는 스크립트

사용법 (라즈베리파이, rvd_pi.py와 같은 폴더에서):
    python3 check_person_model.py                           # 카메라로 한 장 찍어서 확인
    python3 check_person_model.py --image 사진.jpg           # 사진으로 확인
    python3 check_person_model.py --model detect.tflite     # 다른 모델 파일 확인

결과:
    - 모델 입력/출력 형식
    - 감지된 물체 상위 10개 (클래스 번호, 점수, 위치) <- 사람은 클래스 0
    - rvd_pi.py 방식으로 센 사람 수
    - 상자를 그린 이미지 check_result.jpg
"""

import argparse
import os
import time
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
"""
사람 감지 모델(.tflite)이 rvd_pi.py와 맞는지 확인하는 스크립트

사용법 (라즈베리파이, rvd_pi.py와 같은 폴더에서):
  python3 check_person_model.py                                  # 카메라로 한 장 찍어서 확인
  python3 check_person_model.py --image 사진.jpg                  # 사진으로 확인
  python3 check_person_model.py --model detect.tflite            # 다른 모델 파일 확인

결과:
  - 모델 입력/출력 형식
  - 감지된 물체 상위 10개 (클래스 번호, 점수, 위치)  ← 사람은 클래스 0
  - rvd_pi.py 방식으로 센 사람 수
  - 상자를 그린 이미지 check_result.jpg
"""
import argparse
import os
import time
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

ap = argparse.ArgumentParser()
ap.add_argument('--model', default=next((f for f in ('detect.tflite', 'efficientdet_lite0.tflite') if os.path.exists(f)), 'detect.tflite'))
ap.add_argument('--image', default=None, help='확인할 사진 (없으면 카메라로 한 장 찍음)')
ap.add_argument('--person-score', type=float, default=0.4)
args = ap.parse_args()

if not os.path.exists(args.model):
    print(f'[오류] 모델 파일이 없습니다: {os.path.abspath(args.model)}')
    print('       파일 이름을 확인하세요. rvd_pi.py는 detect.tflite 또는 efficientdet_lite0.tflite 를 찾습니다.')
    print('       같은 폴더의 .tflite 파일:', [f for f in os.listdir('.') if f.endswith('.tflite')])
    raise SystemExit(1)

# ---- 이미지 준비
if args.image:
    frame = cv2.imread(args.image)
    if frame is None:
        raise SystemExit(f'[오류] 사진을 열 수 없습니다: {args.image}')
else:
    from picamera2 import Picamera2
    cam = Picamera2()
    cam.configure(cam.create_still_configuration(main={'size': (640, 480), 'format': 'RGB888'}))
    cam.start(); time.sleep(1.5)
    frame = cam.capture_array()        # RGB888 = 메모리상 BGR 순서 (OpenCV와 같음)
    cam.stop()
    cv2.imwrite('check_input.jpg', frame)
    print('카메라 사진 저장: check_input.jpg')

# ---- 모델 정보
it = Interpreter(model_path=args.model)
it.allocate_tensors()
inp = it.get_input_details()[0]
print('\n[입력]', inp['shape'], inp['dtype'].__name__)
for o in it.get_output_details():
    print('[출력]', o['name'], o['shape'], o['dtype'].__name__, '양자화' if o['quantization'][0] else '')

# ---- 후처리(NMS)가 빠진 모델이면 MediaPipe로 확인 (rvd_pi.py도 같은 방식으로 처리)
shapes = [tuple(int(v) for v in o['shape']) for o in it.get_output_details()]
nb = [s for s in shapes if len(s) == 3 and s[-1] == 4]
if not nb or len([s for s in shapes if len(s) == 2 and s[-1] == nb[0][1]]) < 2:
    print('\n후처리가 빠진 모델입니다 → rvd_pi.py는 mediapipe로 처리합니다.')
    try:
        import mediapipe as mp
        from mediapipe.tasks import python as mp_python
        from mediapipe.tasks.python import vision
    except ImportError:
        raise SystemExit('[오류] mediapipe가 없습니다. 설치: pip install mediapipe "numpy<2" "opencv-contrib-python<4.12" "matplotlib<3.10"')
    det = vision.ObjectDetector.create_from_options(vision.ObjectDetectorOptions(
        base_options=mp_python.BaseOptions(model_asset_path=args.model), max_results=10, score_threshold=0.2))
    rgb = np.ascontiguousarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    t0 = time.perf_counter()
    res = det.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))
    print(f'실행 시간 {(time.perf_counter() - t0) * 1000:.0f} ms')
    out, n_person = frame.copy(), 0
    for d in res.detections:
        c, b = d.categories[0], d.bounding_box
        is_p = c.category_name == 'person' and c.score >= args.person_score
        n_person += is_p
        print(f'  {c.category_name:12s} {c.score:.2f}  (x {b.origin_x}, y {b.origin_y}, w {b.width}, h {b.height})'
              + ('  ← 사람' if is_p else ''))
        color = (0, 220, 255) if c.category_name == 'person' else (180, 180, 180)
        cv2.rectangle(out, (b.origin_x, b.origin_y), (b.origin_x + b.width, b.origin_y + b.height), color, 2)
    cv2.imwrite('check_result.jpg', out)
    print(f'\n→ rvd_pi.py 기준 사람 수: {n_person}명 (점수 {args.person_score} 이상)')
    print('상자를 그린 이미지: check_result.jpg (노란색 = 사람)')
    raise SystemExit(0)

# ---- 실행 (rvd_pi.py와 같은 방식)
h, w = int(inp['shape'][1]), int(inp['shape'][2])
img = cv2.resize(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), (w, h))
x = img[np.newaxis] if inp['dtype'] == np.uint8 else (img.astype(np.float32)[np.newaxis] / 127.5) - 1.0
it.set_tensor(inp['index'], x.astype(inp['dtype']))
t0 = time.perf_counter(); it.invoke(); ms = (time.perf_counter() - t0) * 1000

outs = []
for o in it.get_output_details():
    v = it.get_tensor(o['index']).astype(np.float32)
    s, z = o['quantization']
    outs.append((v - z) * s if s else v)
boxes = next(o for o in outs if o.ndim == 3 and o.shape[-1] == 4)[0]
vecs = [o[0] for o in outs if o.ndim == 2 and o.shape[-1] == boxes.shape[0]]
count = next((int(o.reshape(-1)[0]) for o in outs if o.size == 1), len(boxes))
a, b = vecs[0], vecs[1]
scores, classes = (a, b) if np.any(np.abs(a - np.round(a)) > 1e-6) else (b, a)
n = min(count, len(scores))

print(f'\n실행 시간 {ms:.0f} ms, 감지 개수 {count}')
print(' 순위  클래스  점수   위치(ymin, xmin, ymax, xmax)')
order = np.argsort(-scores[:n])[:10]
for r, k in enumerate(order, 1):
    tag = '  ← 사람' if int(round(classes[k])) == 0 else ''
    print(f'  {r:2d}    {int(round(classes[k])):3d}   {scores[k]:.2f}   {np.round(boxes[k], 2)}{tag}')

persons = [k for k in range(n) if int(round(classes[k])) == 0 and scores[k] >= args.person_score]
print(f'\n→ rvd_pi.py 기준 사람 수: {len(persons)}명 (점수 {args.person_score} 이상)')

H, W = frame.shape[:2]
out = frame.copy()
for k in range(n):
    if scores[k] < 0.3:
        continue
    y1, x1, y2, x2 = np.clip(boxes[k], 0, 1)
    color = (0, 220, 255) if int(round(classes[k])) == 0 else (180, 180, 180)
    cv2.rectangle(out, (int(x1 * W), int(y1 * H)), (int(x2 * W), int(y2 * H)), color, 2)
    cv2.putText(out, f'{int(round(classes[k]))}:{scores[k]:.2f}', (int(x1 * W), max(12, int(y1 * H) - 4)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
cv2.imwrite('check_result.jpg', out)
print('상자를 그린 이미지: check_result.jpg (노란색 = 사람)')

ap = argparse.ArgumentParser()