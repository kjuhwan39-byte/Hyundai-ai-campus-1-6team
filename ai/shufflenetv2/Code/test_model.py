#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
학습된 ShuffleNetV2+LSTM(best.pt)으로 test 폴더 성능지표 뽑기.
--mode clip / tsn / mil 어느 체크포인트든 그대로 사용 (집계 방식은 체크포인트 설정을 따름).

train_shufflenetv2_lstm.py와 같은 폴더에 두고 실행한다 (전처리/모델 코드를 그대로 가져다 씀).

  python test_model.py --checkpoint runs/shufflenetv2_lstm/best.pt --data-dir dataset

MyData(Fight/NonFight) 형식도 그대로 지원 (Fight -> violence, NonFight -> normal, test.csv 사용):
  python test_model.py --checkpoint runs/mydata_ft_stage2/best.pt --data-dir dataset/MyData
  python test_model.py --checkpoint runs/mydata_ft_stage2/best.pt --data-dir dataset   # 기존 test 70개
  -> 출력 폴더 기본값이 데이터별로 달라서(test_report_MyData / test_report) 서로 덮어쓰지 않음.
     파인튜닝 후 두 test를 모두 돌려서, 새 데이터 성능과 기존 데이터 성능(잊어버림 여부)을 같이 본다.

결과 (--output-dir, 기본 runs/shufflenetv2_lstm/test_report):
  summary.txt                 맨 위: 보고서용 핵심 요약 (Accuracy/Precision/Recall/F1-score/FPS/Inference Time)
                              그 아래: 상세 (두 threshold 비교, 95% 신뢰구간, 틀린 영상 목록)
  report_summary.csv          보고서 표/엑셀에 바로 붙일 핵심 지표 (threshold별 1줄)
  test_metrics.json           모든 지표 + 추론 시간 (+ "report_summary" 항목)
  test_predictions.csv        영상별 예측. 틀린 것이 맨 위, 확신이 큰 오답부터
  window_probs.csv            영상별 1.2초 윈도우마다의 폭력 확률 (영상 확인용 시간 위치)
  confusion_matrix_val_thr.png / confusion_matrix_0.5.png
  roc_curve.png / pr_curve.png / prob_hist.png
  errors_timeline/*.png       틀린 영상마다 시간에 따른 폭력 확률 그래프
  resolution_breakdown.csv    해상도 그룹(저해상도 <=320x240 / 그 외)별 지표 — 화질 지름길 점검용
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import train_shufflenetv2_lstm as tm  # noqa: E402

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from sklearn.metrics import precision_recall_curve, roc_curve  # noqa: E402


# --------------------------------------------------------------------------- 지표
def bootstrap_ci(y, p, thr, n=1000, seed=0):
    """영상 단위 부트스트랩 95% 신뢰구간 (test가 작을 때 수치가 얼마나 흔들리는지)."""
    rng = np.random.default_rng(seed)
    keys = ["accuracy", "precision_violence", "recall_violence", "f1_violence", "roc_auc", "pr_auc_ap"]
    vals = {k: [] for k in keys}
    for _ in range(n):
        idx = rng.integers(0, len(y), len(y))
        if len(set(y[idx].tolist())) < 2:
            continue
        m = tm.binary_metrics(y[idx], p[idx], thr)
        for k in keys:
            vals[k].append(m[k])
    return {k: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))] for k, v in vals.items() if v}


def false_alarms_per_hour(y, p, thr, durations):
    """정상 영상만 놓고 윈도우 판정 기준이 아닌 '영상 판정' 오경보를 시간당으로 환산 (참고용)."""
    normal_sec = float(sum(d for d, t in zip(durations, y) if t == 0))
    fp = int(((p >= thr) & (y == 0)).sum())
    return fp / (normal_sec / 3600) if normal_sec > 0 else float("nan")


def video_resolution(path):
    cap = tm.cv2.VideoCapture(str(path))
    try:
        return int(cap.get(tm.cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(tm.cv2.CAP_PROP_FRAME_HEIGHT))
    finally:
        cap.release()


LOW_RES_PIXELS = 320 * 240


def res_bucket(w, h):
    return "low(<=320x240)" if w * h <= LOW_RES_PIXELS else "high(>320x240)"


def resolution_breakdown(records, thr):
    """해상도 그룹별 지표. 저해상도에서만 잘 맞히거나 틀리면 화질로 판단하는 지름길을 의심."""
    rows = []
    for bucket in sorted({r["res_bucket"] for r in records}):
        sub = [r for r in records if r["res_bucket"] == bucket]
        y = np.array([r["y"] for r in sub])
        p = np.array([r["prob"] for r in sub])
        pred = (p >= thr).astype(int)
        acc = float((pred == y).mean())
        n_v, n_n = int((y == 1).sum()), int((y == 0).sum())
        rec_v = float(pred[y == 1].mean()) if n_v else float("nan")
        spec = float(1 - pred[y == 0].mean()) if n_n else float("nan")
        auc = float("nan")
        if n_v and n_n:
            auc = float(tm.roc_auc_score(y, p))
        rows.append({"bucket": bucket, "n": len(sub), "n_normal": n_n, "n_violence": n_v,
                     "accuracy": acc, "recall_violence": rec_v, "recall_normal": spec, "roc_auc": auc,
                     "mean_prob_normal": float(p[y == 0].mean()) if n_n else float("nan"),
                     "mean_prob_violence": float(p[y == 1].mean()) if n_v else float("nan")})
    return rows


# --------------------------------------------------------------------------- 그래프
def plot_confusion(cm, title, path):
    fig, ax = plt.subplots(figsize=(4.2, 3.8))
    ax.imshow(cm, cmap="Blues")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, str(cm[i][j]), ha="center", va="center", fontsize=16,
                    color="white" if cm[i][j] > max(map(max, cm)) / 2 else "black")
    ax.set_xticks([0, 1], ["normal", "violence"])
    ax.set_yticks([0, 1], ["normal", "violence"])
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_roc_pr(y, p, thrs, out):
    fpr, tpr, _ = roc_curve(y, p)
    auc = tm.roc_auc_score(y, p)
    fig, ax = plt.subplots(figsize=(4.5, 4.2))
    ax.plot(fpr, tpr, lw=2, label=f"ROC (AUC={auc:.3f})")
    ax.plot([0, 1], [0, 1], "--", color="gray", lw=1)
    for name, t in thrs.items():
        pred = p >= t
        r = (pred & (y == 1)).sum() / max(1, (y == 1).sum())
        f = (pred & (y == 0)).sum() / max(1, (y == 0).sum())
        ax.scatter([f], [r], zorder=3, label=f"{name} ({t:.3f})")
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate (recall)")
    ax.set_title("ROC curve (test)")
    ax.legend(loc="lower right", fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "roc_curve.png", dpi=150)
    plt.close(fig)

    prec, rec, _ = precision_recall_curve(y, p)
    ap = tm.average_precision_score(y, p)
    fig, ax = plt.subplots(figsize=(4.5, 4.2))
    ax.step(rec, prec, where="post", lw=2, label=f"PR (AP={ap:.3f})")
    ax.axhline(y.mean(), ls="--", color="gray", lw=1, label=f"chance ({y.mean():.2f})")
    for name, t in thrs.items():
        pred = p >= t
        tp = (pred & (y == 1)).sum()
        ax.scatter([tp / max(1, (y == 1).sum())], [tp / max(1, pred.sum())], zorder=3,
                   label=f"{name} ({t:.3f})")
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_ylim(0, 1.02)
    ax.set_title("Precision-Recall curve (test)")
    ax.legend(loc="lower left", fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "pr_curve.png", dpi=150)
    plt.close(fig)


def plot_hist(y, p, thrs, out):
    fig, ax = plt.subplots(figsize=(5.5, 3.5))
    bins = np.linspace(0, 1, 26)
    ax.hist(p[y == 0], bins=bins, alpha=0.6, label="true normal")
    ax.hist(p[y == 1], bins=bins, alpha=0.6, label="true violence")
    for name, t in thrs.items():
        ax.axvline(t, ls="--", lw=1, label=f"{name}={t:.3f}", color="k" if name == "0.5" else "r")
    ax.set_xlabel("Video violence probability")
    ax.set_ylabel("# videos")
    ax.set_title("Probability distribution (test)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "prob_hist.png", dpi=150)
    plt.close(fig)


def plot_timeline(rec, thr, cfg, path):
    t = np.array(rec["window_start_sec"]) + cfg["frames"] / cfg["sample_fps"] / 2
    fig, ax = plt.subplots(figsize=(6, 2.6))
    ax.plot(t, rec["window_probs"], marker="o", ms=3)
    ax.axhline(thr, ls="--", color="r", lw=1, label=f"threshold {thr:.3f}")
    ax.set_ylim(-0.02, 1.02)
    ax.set_xlabel("time in video (s, window center)")
    ax.set_ylabel("P(violence)")
    ax.set_title(f"{Path(rec['path']).name} | true={rec['true']} | video prob={rec['prob']:.3f}", fontsize=9)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


# --------------------------------------------------------------------------- 메인
def main():
    ap = argparse.ArgumentParser(description="best.pt로 test 폴더 성능지표 뽑기")
    ap.add_argument("--checkpoint", type=Path, default=Path("runs/shufflenetv2_lstm/best.pt"))
    ap.add_argument("--data-dir", type=Path, default=Path("dataset"))
    ap.add_argument("--split", default="test", help="data-dir 아래 폴더 이름 (기본 test)")
    ap.add_argument("--output-dir", type=Path, default=None, help="기본: checkpoint 폴더/test_report")
    ap.add_argument("--threshold", type=float, default=None, help="val threshold 대신 쓸 값")
    ap.add_argument("--aggregate", choices=["mean", "max", "topk"], default=None,
                    help="영상 판정 방식 바꾸기 (topk = 상위 k 윈도우 평균, k는 체크포인트의 mil_topk)")
    ap.add_argument("--device", choices=["auto", "cpu", "cuda", "mps"], default="auto")
    ap.add_argument("--warmup", type=int, default=3)
    ap.add_argument("--bootstrap", type=int, default=1000, help="신뢰구간 반복 수 (0이면 생략)")
    args = ap.parse_args()

    if args.output_dir is None:
        # 기존 dataset/test는 예전과 같은 이름, MyData 등 다른 데이터는 폴더 이름을 붙여 덮어쓰기 방지
        if tm.is_mydata(args.data_dir) or args.split != "test":
            name = f"test_report_{args.data_dir.resolve().name}" + ("" if args.split == "test" else f"_{args.split}")
        else:
            name = "test_report"
        args.output_dir = args.checkpoint.parent / name
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    device = tm.pick_device(args.device)
    model, cfg, ckpt = tm.load_checkpoint(args.checkpoint)
    model.to(device).eval()
    if args.aggregate:
        cfg["aggregate"] = args.aggregate
    val_thr = float(cfg["threshold"] if args.threshold is None else args.threshold)
    thrs = {"val_thr": val_thr, "0.5": 0.5}
    S, T, fps = cfg["image_size"], cfg["frames"], cfg["sample_fps"]

    items = tm.collect_videos(args.data_dir, args.split)
    tm.validate_count(items, args.split)
    n0 = sum(1 for i in items if i["label"] == 0)
    print(f"[{args.split}] 영상 {len(items)}개 (normal {n0}, violence {len(items) - n0}) | device={device}")
    mode = cfg.get("mode", "clip")
    agg_txt = cfg["aggregate"] + (f"(k={cfg.get('mil_topk', 3)})" if cfg["aggregate"] == "topk" else "")
    print(f"모델: 학습 모드={mode} | epoch {ckpt.get('epoch')} | T={T}장 @ {fps}fps ({T / fps:.2f}초 윈도우) | "
          f"전처리={cfg['resize']} {S}px | 집계={agg_txt} | val threshold={val_thr:.4f}")

    with torch.inference_mode():
        for _ in range(args.warmup):
            model.head(model.backbone_features(torch.zeros(T, 3, S, S, device=device)).unsqueeze(0))
        tm.sync_if_cuda(device)

    records, bad = [], []
    t_dec = t_bb = t_hd = 0.0
    n_frames = n_win = 0
    wall0 = time.perf_counter()
    with torch.inference_mode():
        for k, it in enumerate(items, 1):
            print(f"\r[평가] {len(items)}개 중 {k}번째: {it['path'].name}" + " " * 10, end="", flush=True)
            t0 = time.perf_counter()
            try:
                frames = list(tm.iter_sampled_frames(it["path"], fps, S, cfg["resize"]))
            except tm.VideoError as e:
                bad.append([str(it["path"]), tm.CLASSES[it["label"]], str(e)])
                continue
            if not frames:
                bad.append([str(it["path"]), tm.CLASSES[it["label"]], "프레임 없음"])
                continue
            t1 = time.perf_counter()
            feats = []
            for s in range(0, len(frames), 64):
                x = torch.from_numpy(np.stack(frames[s:s + 64])).to(device)
                feats.append(model.backbone_features(model.normalize(x)).float().cpu().numpy())
            feats = np.concatenate(feats)
            tm.sync_if_cuda(device)
            t2 = time.perf_counter()
            logits = tm.score_feature_seq(model, feats, cfg, device)
            tm.sync_if_cuda(device)
            t3 = time.perf_counter()
            wp = torch.softmax(logits, 1)[:, 1].numpy()
            starts = tm.window_starts(max(len(frames), T), T, cfg["eval_stride"])
            t_dec += t1 - t0
            t_bb += t2 - t1
            t_hd += t3 - t2
            n_frames += len(frames)
            n_win += len(wp)
            rw, rh = video_resolution(it["path"])
            records.append({
                "resolution": f"{rw}x{rh}", "res_bucket": res_bucket(rw, rh),
                "path": str(it["path"]), "true": tm.CLASSES[it["label"]], "y": it["label"],
                "prob": tm.aggregate(wp, cfg["aggregate"], cfg.get("mil_topk", 3)), "max_window": float(wp.max()),
                "window_probs": wp.tolist(), "window_start_sec": [s / fps for s in starts],
                "duration_sec": len(frames) / fps, "n_frames": len(frames),
                "ms_total": 1000 * (t3 - t0), "ms_model": 1000 * (t3 - t1),
            })
    wall = time.perf_counter() - wall0
    print()
    if bad:
        print(f"!! 읽지 못한 영상 {len(bad)}개 제외 -> bad_videos.csv")
        tm.save_csv(out / "bad_videos.csv", ["path", "label", "reason"], bad)

    y = np.array([r["y"] for r in records])
    p = np.array([r["prob"] for r in records])
    dur = [r["duration_sec"] for r in records]
    res = {"split": args.split, "checkpoint": str(args.checkpoint), "n_videos": len(records),
           "n_normal": int((y == 0).sum()), "n_violence": int((y == 1).sum()), "n_skipped": len(bad),
           "config": {k: cfg[k] for k in ("frames", "sample_fps", "image_size", "resize", "aggregate",
                                          "eval_stride", "pooling", "freeze_backbone")}}
    res["config"].update({"mode": cfg.get("mode", "clip"), "num_segments": cfg.get("num_segments"),
                          "mil_topk": cfg.get("mil_topk")})
    for name, t in thrs.items():
        m = tm.binary_metrics(y, p, t)
        (tn, fp_), (fn, tp) = m["confusion_matrix_rows_true_normal_violence"]
        # Recall을 클래스별로 명시: 폭력 recall(=민감도, 놓치지 않는 비율), 정상 recall(=특이도)
        m["recall_normal_specificity"] = tn / max(1, tn + fp_)
        m["miss_rate_violence_fnr"] = fn / max(1, fn + tp)
        m["false_alarm_videos_per_hour_normal"] = false_alarms_per_hour(y, p, t, dur)
        if args.bootstrap:
            m["ci95"] = bootstrap_ci(y, p, t, args.bootstrap)
        res[f"at_{name}"] = m
    res["timing"] = {
        "device": str(device),
        "decode_ms_per_sampled_frame": 1000 * t_dec / max(1, n_frames),
        "backbone_ms_per_frame": 1000 * t_bb / max(1, n_frames),
        "lstm_ms_per_window": 1000 * t_hd / max(1, n_win),
        "model_ms_per_video_mean": float(np.mean([r["ms_model"] for r in records])),
        "total_ms_per_video_mean": float(np.mean([r["ms_total"] for r in records])),
        "model_fps_frames": n_frames / max(1e-9, t_bb + t_hd),
        "realtime_ratio_vs_sample_fps": (n_frames / max(1e-9, t_bb + t_hd)) / fps,
        "wall_seconds": wall,
        "note": "PyTorch 기준. Pi4 실측은 train_shufflenetv2_lstm.py export 후 04_benchmark.py로.",
    }
    tmg = res["timing"]
    tmg["end_to_end_fps_frames"] = n_frames / max(1e-9, t_dec + t_bb + t_hd)  # 디코딩 포함
    # 실시간 1회 판정 비용 추정: 새 윈도우 1개 = 프레임 T장 backbone + LSTM 1회 (특징 재사용 없을 때 최악값)
    tmg["window_ms_full_estimate"] = T * tmg["backbone_ms_per_frame"] + tmg["lstm_ms_per_window"]
    tmg["n_frames"], tmg["n_windows"] = n_frames, n_win

    # 보고서용 핵심 요약 (val threshold가 주 결과, 0.5는 비교용)
    report = {
        "primary_threshold": "val_thr",
        "metrics": {name: {
            "threshold": t,
            "accuracy": res[f"at_{name}"]["accuracy"],
            "precision": res[f"at_{name}"]["precision_violence"],
            "recall": res[f"at_{name}"]["recall_violence"],
            "f1_score": res[f"at_{name}"]["f1_violence"],
            "precision_macro": res[f"at_{name}"]["precision_macro"],
            "recall_macro": res[f"at_{name}"]["recall_macro"],
            "f1_macro": res[f"at_{name}"]["f1_macro"],
            "recall_normal_specificity": res[f"at_{name}"]["recall_normal_specificity"],
        } for name, t in thrs.items()},
        "fps_model": tmg["model_fps_frames"],
        "fps_end_to_end": tmg["end_to_end_fps_frames"],
        "required_fps": fps,
        "inference_ms_per_frame": tmg["backbone_ms_per_frame"],
        "inference_ms_per_window_lstm": tmg["lstm_ms_per_window"],
        "inference_ms_per_window_full_estimate": tmg["window_ms_full_estimate"],
        "inference_ms_per_video_model": tmg["model_ms_per_video_mean"],
        "inference_ms_per_video_total": tmg["total_ms_per_video_mean"],
        "device": tmg["device"],
    }
    res["report_summary"] = report
    res_rows = resolution_breakdown(records, val_thr)
    res["resolution_breakdown_at_val_thr"] = res_rows
    tm.save_csv(out / "resolution_breakdown.csv",
                ["bucket", "n", "n_normal", "n_violence", "accuracy", "recall_violence", "recall_normal",
                 "roc_auc", "mean_prob_normal", "mean_prob_violence"],
                [[r["bucket"], r["n"], r["n_normal"], r["n_violence"]]
                 + [f"{r[k]:.4f}" for k in ("accuracy", "recall_violence", "recall_normal", "roc_auc",
                                            "mean_prob_normal", "mean_prob_violence")] for r in res_rows])
    (out / "test_metrics.json").write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")

    # 영상별 예측: 틀린 것 먼저, 확신 큰 오답부터
    def conf_err(r):
        wrong = (r["prob"] >= val_thr) != (r["y"] == 1)
        return (0 if wrong else 1, -abs(r["prob"] - val_thr))
    rows = []
    for r in sorted(records, key=conf_err):
        pv = int(r["prob"] >= val_thr)
        p5 = int(r["prob"] >= 0.5)
        kind = ("정답" if pv == r["y"] else ("오탐(FP)" if pv == 1 else "놓침(FN)"))
        peak = int(np.argmax(r["window_probs"]))
        rows.append([r["path"], r["true"], f"{r['prob']:.6f}", tm.CLASSES[pv], kind, tm.CLASSES[p5],
                     f"{r['max_window']:.6f}", f"{r['window_start_sec'][peak]:.1f}",
                     f"{r['duration_sec']:.1f}", f"{r['ms_model']:.1f}", r["resolution"]])
    tm.save_csv(out / "test_predictions.csv",
                ["path", "true", "prob_violence", f"pred@{val_thr:.3f}", "result", "pred@0.5",
                 "max_window_prob", "peak_window_start_sec", "duration_sec", "model_ms", "resolution"], rows)
    tm.save_csv(out / "window_probs.csv", ["path", "true", "window_start_sec", "window_end_sec", "prob_violence"],
                [[r["path"], r["true"], f"{s:.2f}", f"{s + T / fps:.2f}", f"{q:.5f}"]
                 for r in records for s, q in zip(r["window_start_sec"], r["window_probs"])])

    # 그래프
    for name, t in thrs.items():
        cm = res[f"at_{name}"]["confusion_matrix_rows_true_normal_violence"]
        plot_confusion(cm, f"Test confusion (thr={t:.3f})",
                       out / f"confusion_matrix_{'val_thr' if name == 'val_thr' else '0.5'}.png")
    plot_roc_pr(y, p, thrs, out)
    plot_hist(y, p, thrs, out)
    tl = out / "errors_timeline"
    tl.mkdir(exist_ok=True)
    errors = [r for r in records if (r["prob"] >= val_thr) != (r["y"] == 1)]
    for r in errors:
        plot_timeline(r, val_thr, cfg, tl / f"{Path(r['path']).stem}.png")

    # 보고서용 핵심 요약 (summary.txt 맨 위)
    rm = report["metrics"]
    bar = "=" * 64
    lines = [bar, f"  보고서용 핵심 요약 (ShuffleNetV2 + LSTM [{mode}], 폭력 탐지)", bar,
             f"데이터: [{args.split}] 영상 {len(records)}개 (normal {res['n_normal']}, "
             f"violence {res['n_violence']}), 제외 {len(bad)}개",
             f"모델: {args.checkpoint} (epoch {ckpt.get('epoch')}, "
             f"freeze_backbone={cfg.get('freeze_backbone')}, 학습 모드={mode}) | 윈도우 {T}장 @ {fps:g}fps = "
             f"{T / fps:.2f}초 | 집계={agg_txt}",
             "",
             "[1] 분류 성능 (Positive = violence)",
             f"  {'지표':<12}{'val thr ' + format(val_thr, '.3f') + ' (주 결과)':>26}{'thr 0.500':>14}"]
    for k, label in [("accuracy", "Accuracy"), ("precision", "Precision"), ("recall", "Recall"),
                     ("f1_score", "F1-score")]:
        a, b = rm["val_thr"][k], rm["0.5"][k]
        lines.append(f"  {label:<12}{f'{a:.4f} ({a * 100:.2f}%)':>26}{f'{b:.4f}':>14}")
    for k, label in [("f1_macro", "F1(macro)"), ("recall_normal_specificity", "정상 Recall")]:
        lines.append(f"  {label:<12}{rm['val_thr'][k]:>26.4f}{rm['0.5'][k]:>14.4f}")
    (tn, fp_), (fn, tp) = res["at_val_thr"]["confusion_matrix_rows_true_normal_violence"]
    lines += [f"  혼동행렬(val thr): TN={tn} FP={fp_} FN={fn} TP={tp}  "
              f"-> 폭력 {tp + fn}개 중 {tp}개 탐지(Recall), {fn}개 놓침",
              "",
              f"[2] 속도 ({tmg['device']}, PyTorch, batch=1 영상 순차 처리)",
              f"  FPS (모델: backbone+LSTM)      : {tmg['model_fps_frames']:.1f} fps  "
              f"(실시간 필요 {fps:g} fps, {tmg['realtime_ratio_vs_sample_fps']:.1f}배)",
              f"  FPS (디코딩 포함 end-to-end)    : {tmg['end_to_end_fps_frames']:.1f} fps",
              "  Inference Time",
              f"    프레임당 (backbone)            : {tmg['backbone_ms_per_frame']:.2f} ms",
              f"    윈도우당 (LSTM만)              : {tmg['lstm_ms_per_window']:.2f} ms",
              f"    윈도우당 ({T}프레임+LSTM, 추정) : {tmg['window_ms_full_estimate']:.2f} ms",
              f"    영상당 평균 (모델)             : {tmg['model_ms_per_video_mean']:.1f} ms "
              f"(평균 길이 {np.mean(dur):.1f}초)",
              f"    영상당 평균 (디코딩 포함)      : {tmg['total_ms_per_video_mean']:.1f} ms",
              "  ※ PC 측정값. 라즈베리파이4 수치는 ONNX export 후 Pi에서 따로 측정해야 함.",
              "",
              f"[3] 해상도별 (val thr {val_thr:.3f}) — 그룹 간 차이가 크면 화질 지름길 의심"]
    for r in res_rows:
        lines.append(f"  {r['bucket']:<16} n={r['n']:<4} (normal {r['n_normal']}, violence {r['n_violence']}) "
                     f"Acc={r['accuracy']:.3f}  폭력Recall={r['recall_violence']:.3f}  "
                     f"정상Recall={r['recall_normal']:.3f}  AUC={r['roc_auc']:.3f}")
    lines += [bar, "", "", "[상세]",
              f"[{args.split}] 영상 {len(records)}개 (normal {res['n_normal']}, violence {res['n_violence']}), "
              f"제외 {len(bad)}개", ""]

    rs_rows = []
    for name in thrs:
        m = rm[name]
        rs_rows.append([args.split, name, f"{m['threshold']:.4f}", f"{m['accuracy']:.4f}", f"{m['precision']:.4f}",
                        f"{m['recall']:.4f}", f"{m['f1_score']:.4f}", f"{m['f1_macro']:.4f}",
                        f"{tmg['model_fps_frames']:.1f}", f"{tmg['end_to_end_fps_frames']:.1f}",
                        f"{tmg['backbone_ms_per_frame']:.2f}", f"{tmg['lstm_ms_per_window']:.2f}",
                        f"{tmg['window_ms_full_estimate']:.2f}", f"{tmg['model_ms_per_video_mean']:.1f}",
                        f"{tmg['total_ms_per_video_mean']:.1f}", tmg["device"]])
    tm.save_csv(out / "report_summary.csv",
                ["split", "threshold_name", "threshold", "accuracy", "precision", "recall", "f1_score",
                 "f1_macro", "fps_model", "fps_end_to_end", "ms_per_frame", "ms_per_window_lstm",
                 "ms_per_window_full_est", "ms_per_video_model", "ms_per_video_total", "device"], rs_rows)
    lines.append(f"{'지표':<14}{'val thr ' + format(val_thr, '.3f'):>22}{'thr 0.5':>22}")
    for k, label in [("accuracy", "Accuracy"), ("precision_violence", "Precision"),
                     ("recall_violence", "Recall"), ("recall_normal_specificity", "Recall(normal)"),
                     ("f1_violence", "F1"), ("f1_macro", "F1(macro)"),
                     ("roc_auc", "ROC-AUC"), ("pr_auc_ap", "PR-AUC(AP)")]:
        cells = []
        for name in thrs:
            m = res[f"at_{name}"]
            ci = m.get("ci95", {}).get(k)
            cells.append(f"{m[k]:.3f}" + (f" [{ci[0]:.2f}-{ci[1]:.2f}]" if ci else ""))
        lines.append(f"{label:<14}{cells[0]:>22}{cells[1]:>22}")
    for name in thrs:
        (tn, fp), (fn, tp) = res[f"at_{name}"]["confusion_matrix_rows_true_normal_violence"]
        lines.append(f"혼동행렬 @{name}: TN={tn} FP={fp} FN={fn} TP={tp}")
    tmg = res["timing"]
    lines += ["", f"추론 시간({tmg['device']}): backbone {tmg['backbone_ms_per_frame']:.2f} ms/프레임, "
                  f"LSTM {tmg['lstm_ms_per_window']:.2f} ms/윈도우, 디코딩 {tmg['decode_ms_per_sampled_frame']:.2f} ms/프레임, "
                  f"모델 처리 {tmg['model_fps_frames']:.1f} fps (필요 {fps:g} fps)",
              "※ [ ]는 영상 부트스트랩 95% 신뢰구간. ROC-AUC/AP는 threshold와 무관해서 두 열이 같음.",
              "", f"틀린 영상 {len(errors)}개 (val threshold 기준, 확신 큰 순서):"]
    for r in sorted(errors, key=lambda r: -abs(r["prob"] - val_thr)):
        peak = int(np.argmax(r["window_probs"]))
        lines.append(f"  {'오탐' if r['y'] == 0 else '놓침'}  p={r['prob']:.3f}  "
                     f"최고 윈도우 {r['max_window']:.3f} @ {r['window_start_sec'][peak]:.1f}s  {r['path']}")
    summary = "\n".join(lines)
    (out / "summary.txt").write_text(summary, encoding="utf-8")
    print(summary)
    print(f"\n저장 위치: {out.resolve()}")


if __name__ == "__main__":
    main()
