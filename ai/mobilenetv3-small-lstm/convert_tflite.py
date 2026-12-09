"""
MobileNetV3-Small + LSTM (MIL seed44) → TFLite 변환 (PC에서 실행)

만드는 파일 (mbv3s_pi/ 폴더)
  mbv3s_fp32.tflite        프레임 1장 → 특징 576개   입력 (1, 224, 224, 3) RGB 0~1, 출력 (1, 576)
  mbv3s_int8.tflite        위와 같음, 가중치만 int8 (dynamic range 양자화, 보정 데이터 필요 없음)
  lstm_head_fp32.tflite    16프레임 특징 → 싸움 확률   입력 (1, 16, 576), 출력 (1,) sigmoid 확률

  - ImageNet 정규화(mean/std)는 모델 안에 넣었음 → 파이에서는 RGB를 224로 줄이고 /255만 하면 됨
    (EfficientNet 폴더의 tflite와 같은 입력 방식)
  - LSTM은 16스텝을 풀어서(unroll) 같은 가중치로 다시 구현 → TFLite 변환이 확실하게 됨

실행
  pip install torch torchvision litert-torch ai-edge-litert ai-edge-quantizer opencv-python-headless
  python convert_tflite.py                       # weights/lstm_seed44.pt 사용
"""
import argparse
import os

import numpy as np
import torch
import torch.nn as nn

from infer_pi import FullModel, HIDDEN, IMG_SIZE, MEAN, NUM_FRAMES, STD

HERE = os.path.dirname(os.path.abspath(__file__))


class BackboneNHWC(nn.Module):
    """(1, 224, 224, 3) RGB 0~1 → 정규화 → MobileNetV3-Small → (1, 576)"""
    def __init__(self, backbone):
        super().__init__()
        self.backbone = backbone
        self.register_buffer("mean", torch.tensor(MEAN).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(STD).view(1, 3, 1, 1))

    def forward(self, x):
        x = x.permute(0, 3, 1, 2)
        return self.backbone((x - self.mean) / self.std)


class UnrolledLSTMHead(nn.Module):
    """LSTMHead와 같은 계산 (LayerNorm → LSTM 1층 → 마지막 h → fc → sigmoid). 추론용이라 dropout 없음"""
    def __init__(self, head):
        super().__init__()
        self.norm = head.norm
        lstm = head.lstm
        self.w_ih = nn.Parameter(lstm.weight_ih_l0.detach().clone())      # (4H, 576)
        self.w_hh = nn.Parameter(lstm.weight_hh_l0.detach().clone())      # (4H, H)
        self.bias = nn.Parameter((lstm.bias_ih_l0 + lstm.bias_hh_l0).detach().clone())
        self.fc = head.fc

    def forward(self, x):                                  # x: (1, 16, 576)
        x = self.norm(x)
        gates_x = torch.matmul(x, self.w_ih.t()) + self.bias   # 입력 쪽은 16프레임 한 번에 계산
        h = torch.zeros(x.shape[0], HIDDEN)
        c = torch.zeros(x.shape[0], HIDDEN)
        for t in range(NUM_FRAMES):
            g = gates_x[:, t] + torch.matmul(h, self.w_hh.t())
            i, f, gg, o = torch.chunk(g, 4, dim=-1)            # PyTorch 게이트 순서: i, f, g, o
            c = torch.sigmoid(f) * c + torch.sigmoid(i) * torch.tanh(gg)
            h = torch.sigmoid(o) * torch.tanh(c)
        return torch.sigmoid(self.fc(h)).squeeze(-1)


def report(path):
    print(f"  저장: {os.path.relpath(path, HERE)}  ({os.path.getsize(path) / 1e6:.1f} MB)")
    return path


def convert(module, sample, path):
    import litert_torch
    litert_torch.convert(module.eval(), (sample,)).export(path)
    return report(path)


def quantize_dynamic_int8(src, dst):
    """가중치만 int8, 계산은 float (TF의 Optimize.DEFAULT dynamic range와 같은 방식, 보정 데이터 필요 없음)"""
    from ai_edge_quantizer import quantizer, recipe
    q = quantizer.Quantizer(src, recipe.dynamic_legacy_wi8_afp32())
    q.quantize(enable_progress_report=False).export_model(dst, overwrite=True)
    return report(dst)


def tflite_run(path, x):
    try:
        from ai_edge_litert.interpreter import Interpreter
    except ImportError:
        import tensorflow as tf
        Interpreter = tf.lite.Interpreter
    it = Interpreter(model_path=path)
    it.allocate_tensors()
    i, o = it.get_input_details()[0], it.get_output_details()[0]
    it.set_tensor(i["index"], x.astype(np.float32))
    it.invoke()
    return it.get_tensor(o["index"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default=os.path.join(HERE, "weights", "lstm_seed44.pt"))
    ap.add_argument("--out", default=os.path.join(HERE, "mbv3s_pi"))
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    model = FullModel()
    model.load_state_dict(torch.load(args.weights, map_location="cpu", weights_only=True), strict=True)
    model.eval()

    backbone = BackboneNHWC(model.backbone).eval()
    head = UnrolledLSTMHead(model.head).eval()

    # ---- 변환 전에 PyTorch끼리 같은 결과인지 확인 ----
    torch.manual_seed(0)
    img = torch.rand(1, IMG_SIZE, IMG_SIZE, 3)
    seq = torch.randn(1, NUM_FRAMES, 576)
    with torch.no_grad():
        ref_feat = model.backbone(((img.permute(0, 3, 1, 2)) - backbone.mean) / backbone.std)
        assert torch.allclose(backbone(img), ref_feat, atol=1e-5)
        ref_p = torch.sigmoid(model.head(seq))
        assert torch.allclose(head(seq), ref_p, atol=1e-5), (head(seq), ref_p)
    print("PyTorch 확인: 풀어 쓴 LSTM == nn.LSTM")

    # ---- 변환 ----
    print("TFLite 변환 중...")
    p_fp32 = convert(backbone, img, os.path.join(args.out, "mbv3s_fp32.tflite"))
    p_int8 = quantize_dynamic_int8(p_fp32, os.path.join(args.out, "mbv3s_int8.tflite"))
    p_lstm = convert(head, seq, os.path.join(args.out, "lstm_head_fp32.tflite"))

    # ---- TFLite 결과가 PyTorch와 같은지 확인 ----
    print("TFLite vs PyTorch 비교")
    for name, p in (("fp32", p_fp32), ("int8", p_int8)):
        out = tflite_run(p, img.numpy())
        diff = np.abs(out - ref_feat.numpy()).max()
        cos = float(np.dot(out.ravel(), ref_feat.numpy().ravel())
                    / (np.linalg.norm(out) * np.linalg.norm(ref_feat.numpy())))
        print(f"  MobileNet {name}: 최대 차이 {diff:.5f}, cosine {cos:.5f}")
    out = tflite_run(p_lstm, seq.numpy())
    print(f"  LSTM head: TFLite {out.ravel()[0]:.6f} / PyTorch {ref_p.item():.6f}")


if __name__ == "__main__":
    main()
