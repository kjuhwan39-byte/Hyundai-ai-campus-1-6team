# =====================================================================
# [Colab] v2 mil 모델을 라즈베리파이용으로 내보내기 — 독립 실행 셀
#   lstm_seed44.pt → backbone.onnx (프레임 1장 → 특징 576)
#                  + head.onnx     (1초 구간 16장의 특징 → 폭력 logit)
#                  + config.json   (학습 조건) + 원본 .pt
#   파이에서는 프레임마다 backbone 1번, 0.25초마다 head 1번만 돌려서 빠릅니다
#   (학습 노트북의 stream_probs와 같은 방식).
# =====================================================================
import json, shutil
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torchvision.models as tvm

try:
    from google.colab import drive
    if not Path("/content/drive/MyDrive").exists():
        drive.mount("/content/drive")
except ImportError:
    pass

# ---- 설정 ----
RUN_DIR = "/content/drive/MyDrive/elevator_safety/results/mobilenet_v3_small_full_weapon_lr3e-05_mil_383452fc"
SEED = 44                                   # hockey 1000개에서 가장 좋았던 시드 (정확도 87.9%, AUC 0.934)
MODEL_NAME = "mnv3s_lstm_mil_v2_seed44"     # 파이 쪽 폴더 이름 = 실행할 때 --model 값
OUT = Path("/content/drive/MyDrive/elevator_safety/pi_models") / MODEL_NAME

# ---- 학습 노트북과 같은 값 ----
NUM_FRAMES, WINDOW_SEC, IMG_SIZE, HIDDEN, DROPOUT = 16, 1.0, 224, 128, 0.3
STREAM_STRIDE, THRESHOLD = 4, 0.5
MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]


class LSTMHead(nn.Module):
    def __init__(self, in_dim):
        super().__init__()
        self.norm = nn.LayerNorm(in_dim)
        self.drop = nn.Dropout(DROPOUT)
        self.lstm = nn.LSTM(in_dim, HIDDEN, batch_first=True)
        self.fc = nn.Linear(HIDDEN, 1)

    def forward(self, x):
        _, (h, _) = self.lstm(self.drop(self.norm(x)))
        return self.fc(self.drop(h[-1])).squeeze(-1)


class FullModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.backbone = tvm.mobilenet_v3_small(weights=None)
        self.backbone.classifier = nn.Identity()
        self.head = LSTMHead(576)


ckpt = Path(RUN_DIR) / f"lstm_seed{SEED}.pt"
model = FullModel()
model.load_state_dict(torch.load(ckpt, map_location="cpu", weights_only=True), strict=True)
model.eval()
OUT.mkdir(parents=True, exist_ok=True)

frame = torch.randn(1, 3, IMG_SIZE, IMG_SIZE)
feats = torch.randn(1, NUM_FRAMES, 576)
torch.onnx.export(model.backbone, frame, OUT / "backbone.onnx", input_names=["frame"],
                  output_names=["feat"], opset_version=17, dynamo=False)
torch.onnx.export(model.head, feats, OUT / "head.onnx", input_names=["feats"],
                  output_names=["logit"], opset_version=17, dynamo=False)
shutil.copy(ckpt, OUT / "model.pt")
config = {
    "source": str(ckpt), "seed": SEED, "num_frames": NUM_FRAMES, "window_sec": WINDOW_SEC,
    "img_size": IMG_SIZE, "stream_stride": STREAM_STRIDE, "threshold": THRESHOLD,
    "mean": MEAN, "std": STD, "feat_dim": 576, "hidden": HIDDEN,
}
(OUT / "config.json").write_text(json.dumps(config, indent=2, ensure_ascii=False))

# ---- 검증: ONNX 결과가 PyTorch와 같은지 ----
import subprocess, sys
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "onnxruntime"], check=True)
import onnxruntime as ort

bb = ort.InferenceSession(str(OUT / "backbone.onnx"), providers=["CPUExecutionProvider"])
hd = ort.InferenceSession(str(OUT / "head.onnx"), providers=["CPUExecutionProvider"])
clip = torch.randn(NUM_FRAMES, 3, IMG_SIZE, IMG_SIZE)
with torch.no_grad():
    ref = torch.sigmoid(model.head(model.backbone(clip).unsqueeze(0))).item()
f = np.concatenate([bb.run(None, {"frame": clip[i:i + 1].numpy()})[0] for i in range(NUM_FRAMES)])
got = 1 / (1 + np.exp(-hd.run(None, {"feats": f[None].astype(np.float32)})[0].item()))
print(f"PyTorch {ref:.6f} / ONNX {got:.6f} / 차이 {abs(ref - got):.2e}")
assert abs(ref - got) < 1e-3, "ONNX 결과가 다릅니다"

for p in sorted(OUT.iterdir()):
    print(f"  {p.name:15s} {p.stat().st_size / 1e6:6.2f} MB")
print(f"\n완료: {OUT}")
print(f"이 폴더를 통째로 파이의 ~/Hyundai-ai-campus-1-6team/ai/mobilenetv3-small-lstm/pi/models/ 아래에 복사하세요.")
