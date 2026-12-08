#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
ShuffleNetV2 + LSTM: 엘리베이터 AVI/MP4 영상 normal(0) / violence(1) 이진 분류 (v2).

[v1 대비 주요 변경]
 1) 그룹 분리 필수: 같은 장면(예: AIRTLab cam1/cam2)이 train/val에 나뉘지 않도록
    기본값으로 파일명 기반 자동 그룹(--group-mode auto). --groups-csv도 그대로 지원.
 2) 고정 시간 간격 샘플링: 영상 길이와 무관하게 --sample-fps 간격으로 프레임을 뽑고,
    연속 T(--frames)장 윈도우로 학습. 평가는 슬라이딩 윈도우 확률을 영상 단위로 집계.
    라즈베리파이 실시간 스트리밍(고정 간격 슬라이딩 윈도우)과 같은 조건.
 3) 순차 프레임 읽기(grab/retrieve): CAP_PROP_POS_FRAMES 시킹 제거.
    학습 시 시작 지점 이전의 불필요한 프레임 전처리는 생략(영상 읽기는 계속 수행).
    열 수 없는 영상은 bad_videos.csv에 기록.
 4) --freeze-backbone 시 프레임 특징을 한 번만 추출해 캐시(.npy) 후 LSTM만 학습(수십 배 빠름).
 5) backbone 학습 시 BatchNorm 통계 고정(--bn-mode frozen, 기본).
 6) 클래스 가중치, 클립 단위 일관 증강(반전/밝기·대비/크롭), cosine LR.
    (이 버전: 조기 종료 없음. --epochs(기본 100)를 끝까지 학습, best.pt=val 최고 / last.pt=마지막 Epoch)
 7) best 선택은 PR-AUC(AP) 기본, 학습 후 val에서 threshold 선택해 체크포인트에 저장.
 8) evaluate --split val 지원, AUC/AP/혼동행렬/영상별 확률 저장.
 9) LSTM 출력 풀링 선택(--pooling last|mean).
11) --mode {clip,tsn,mil} (이 버전 추가, 기본 clip = 기존과 동일):
    clip: 영상에서 T프레임 윈도우 1개 = 학습 샘플 1개 (기존 방식).
    tsn : TSN(Temporal Segment Network) 방식. 영상을 K(--num-segments)구간으로 나누고 구간마다
          T프레임 윈도우(snippet) 1개씩 -> 같은 LSTM 헤드 -> 구간 logits 평균(consensus) -> 영상 라벨로 CE.
    mil : MIL(Multiple Instance Learning). 영상 = 윈도우들의 bag(가방), 라벨은 영상 단위만 사용.
          윈도우 점수(log-odds) 중 상위 k(--mil-topk, 1이면 max)의 평균 -> 영상 라벨로 BCE.
          "폭력 영상이면 적어도 일부 윈도우는 폭력, 정상 영상이면 모든 윈도우가 정상"을 학습.
    세 모드 모두 모델 구조(ShuffleNetV2 + LSTM 헤드, 윈도우 1개 -> 확률)는 같아서
    체크포인트/ONNX/라즈베리파이 추론 코드는 그대로 쓰고, 영상 판정 집계만 다르다
    (기본 집계: clip=mean, tsn=mean, mil=topk).
12) MyData(Fight/NonFight) 형식 자동 인식 (이 버전 추가, 파인튜닝용):
    --data-dir가 Fight/, NonFight/ 폴더와 train.csv / val.csv / test.csv를 가진 폴더(예: dataset/MyData)이면
    폴더를 복사하지 않고 CSV 분할을 그대로 읽는다.
    - 라벨은 CSV 숫자(classids.json: Fight=0, NonFight=1)가 아니라 '폴더 이름'으로 정한다:
      Fight -> violence(1), NonFight -> normal(0). (CSV 숫자를 그대로 쓰면 정답이 뒤집힘)
    - 바이트 단위로 완전히 같은 영상은 1개만 남긴다 (우선순위 test > val > train, 같은 분할이면 번호 작은 쪽).
      같은 영상이 Fight/NonFight 양쪽에 있으면(라벨 충돌) 모두 제외. 제외 목록은 화면에 출력.
    - CSV의 리눅스 절대경로는 마지막 '폴더/파일명'만 써서 현재 PC 위치로 바꾼다.
    예) 1단계(백본 고정, 헤드만): A1 best.pt에서 시작
      python train_shufflenetv2_lstm.py train --data-dir dataset/MyData --freeze-backbone --aug none \
           --init-checkpoint runs/experiment_A_100epoch/best.pt --lr-head 3e-4 \
           --output-dir runs/mydata_ft_stage1
      2단계(전체 미세조정): 1단계 best.pt에서 시작
      python train_shufflenetv2_lstm.py train --data-dir dataset/MyData --aug none --batch-size 8 \
           --init-checkpoint runs/mydata_ft_stage1/best.pt --lr-head 1e-4 --lr-backbone 1e-5 \
           --output-dir runs/mydata_ft_stage2
10) export: Pi4용 ONNX(backbone_fp32.onnx, head_lstm.onnx, config.json) 생성.
    기존 violence_detection/04_benchmark.py와 입출력 이름(image/feat, seq/prob)이 같음.

[공식 출처]
- ShuffleNet V2: https://arxiv.org/abs/1807.11164
- TorchVision shufflenet_v2_x1_0:
  https://docs.pytorch.org/vision/main/models/generated/torchvision.models.shufflenet_v2_x1_0.html
- PyTorch LSTM: https://docs.pytorch.org/docs/stable/generated/torch.nn.LSTM.html
- OpenCV VideoCapture grab/retrieve: https://docs.opencv.org/4.x/d8/dfe/classcv_1_1VideoCapture.html
- scikit-learn StratifiedGroupKFold / metrics:
  https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.StratifiedGroupKFold.html

데이터 구성 (기본: 별도의 고정 Validation 폴더 사용):
  dataset/train/normal/*.(avi|mp4)      dataset/train/violence/*.(avi|mp4)
  dataset/val/normal/*.(avi|mp4)        dataset/val/violence/*.(avi|mp4)
  dataset/test/normal/*.(avi|mp4)       dataset/test/violence/*.(avi|mp4)

기본 학습은 dataset/train만 Train으로, dataset/val만 Validation으로 읽는다.
자동 80:20 분할을 다시 하려면 명시적으로 --auto-split을 사용한다.
기존 split.csv를 재사용하려면 --split-csv 경로를 지정한다.
--auto-split과 --split-csv는 함께 쓸 수 없다.
기본 동작에서는 --val-ratio 값이 사용되지 않는다.

예시:
  # 권장: backbone 고정 + 특징 캐시 (CPU에서도 빠름)
  python train_shufflenetv2_lstm.py train --data-dir dataset --freeze-backbone --epochs 30
  # backbone까지 학습 (GPU 권장, BN 통계는 기본 고정)
  python train_shufflenetv2_lstm.py train --data-dir dataset --epochs 10 --frames 12
  # 권장: dataset/train + dataset/val 폴더를 그대로 사용 (재분할 없음)
  python train_shufflenetv2_lstm.py train --data-dir dataset --epochs 100 \
       --output-dir runs/experiment_A_val_folder
  # 예전 동작: dataset/train에서 80:20 자동 분할 (명시적으로 요청)
  python train_shufflenetv2_lstm.py train --data-dir dataset --auto-split --val-ratio 0.2
  # 이전 실험의 split.csv 분할 재사용 (기존 명령어 유지)
  python train_shufflenetv2_lstm.py train --data-dir dataset --epochs 100 \
       --split-csv runs/experiment_A_100epoch/split.csv \
       --output-dir runs/experiment_A_fixed_split
  # 검증셋 재확인 / 최종 테스트 (학습 이후 1회)
  python train_shufflenetv2_lstm.py evaluate --checkpoint runs/shufflenetv2_lstm/best.pt --split val
  python train_shufflenetv2_lstm.py evaluate --data-dir dataset \
       --checkpoint runs/shufflenetv2_lstm/best.pt --split test
  # TSN / MIL 비교 (특징 캐시를 공유하면 특징 추출은 한 번만 함)
  python train_shufflenetv2_lstm.py train --data-dir dataset --freeze-backbone --mode tsn \
       --num-segments 3 --cache-dir runs/feature_cache --output-dir runs/tsn_k3
  python train_shufflenetv2_lstm.py train --data-dir dataset --freeze-backbone --mode mil \
       --mil-topk 2 --cache-dir runs/feature_cache --output-dir runs/mil_top2
  # 라즈베리파이용 ONNX
  python train_shufflenetv2_lstm.py export --checkpoint runs/shufflenetv2_lstm/best.pt --out-dir models_v2
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import shutil
import json
import math
import random
import re
import time
from collections import Counter, deque
from pathlib import Path

import cv2
import numpy as np
import torch
from sklearn.metrics import (accuracy_score, average_precision_score, confusion_matrix,
                             precision_recall_fscore_support, roc_auc_score)
from sklearn.model_selection import GroupShuffleSplit, StratifiedGroupKFold
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision.models import ShuffleNet_V2_X1_0_Weights, shufflenet_v2_x1_0

CKPT_VERSION = 2
CLASSES = ("normal", "violence")
LABELS = {"normal": 0, "violence": 1}
VIDEO_EXT = {".avi", ".mp4"}  # AVI 및 MP4 혼합 데이터셋 지원
DEFAULT_SRC_FPS = 30.0  # 컨테이너가 FPS를 못 알려줄 때 가정값
MEAN = (0.485, 0.456, 0.406)  # ImageNet weights와 동일한 정규화
STD = (0.229, 0.224, 0.225)
FEAT_DIM = 1024


class VideoError(RuntimeError):
    pass


# MyData(Fight/NonFight) 형식: 폴더 이름 -> 이 코드의 라벨 (classids.json의 숫자와 반대이므로 숫자는 쓰지 않음)
MYDATA_CLASS_MAP = {"fight": LABELS["violence"], "nonfight": LABELS["normal"]}
MYDATA_SPLITS = ("train", "val", "test")
_MYDATA_CACHE: dict[str, dict] = {}


# --------------------------------------------------------------------------- 공통 유틸
def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def pick_device(name: str) -> torch.device:
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def sync_if_cuda(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def save_csv(path: Path, headers, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(headers)
        writer.writerows(rows)


# --------------------------------------------------------------------------- 데이터 목록 / 그룹
def is_mydata(data_dir: Path) -> bool:
    """Fight/, NonFight/ 폴더 + train.csv가 있으면 MyData 형식."""
    data_dir = Path(data_dir)
    return ((data_dir / "Fight").is_dir() and (data_dir / "NonFight").is_dir()
            and (data_dir / "train.csv").is_file())


def _file_digest(path: Path) -> str:
    h = hashlib.md5()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def _mydata_number(path: Path) -> int:
    m = re.search(r"(\d+)$", path.stem)
    return int(m.group(1)) if m else 10 ** 9


def load_mydata(data_dir: Path) -> dict:
    """MyData의 train/val/test.csv를 모두 읽고 완전 중복을 정리한 뒤 분할별 목록을 돌려준다 (결과는 캐시)."""
    data_dir = Path(data_dir)
    key = str(data_dir.resolve())
    if key in _MYDATA_CACHE:
        return _MYDATA_CACHE[key]
    folders = {d.name.casefold(): d for d in data_dir.iterdir() if d.is_dir()}
    cid_path = data_dir / "classids.json"
    classids = {}
    if cid_path.is_file():
        classids = {k.casefold(): int(v) for k, v in json.loads(cid_path.read_text(encoding="utf-8")).items()}

    entries, seen = [], {}
    for split in MYDATA_SPLITS:
        csv_path = data_dir / f"{split}.csv"
        if not csv_path.is_file():
            continue
        with csv_path.open(encoding="utf-8-sig") as f:
            for line_no, line in enumerate(f, 1):
                parts = line.strip().replace(",", " ").split()
                if not parts:
                    continue
                if parts[0].lower() in ("path", "video_path", "filename"):
                    continue  # 헤더
                tail = parts[0].replace("\\", "/").split("/")
                if len(tail) < 2:
                    raise ValueError(f"{csv_path.name} {line_no}행: '클래스폴더/파일명' 형태가 아닙니다: {parts[0]}")
                cls_name, fname = tail[-2], tail[-1]
                cls_key = cls_name.casefold()
                if cls_key not in MYDATA_CLASS_MAP or cls_key not in folders:
                    raise ValueError(f"{csv_path.name} {line_no}행: 알 수 없는 클래스 폴더 {cls_name!r} "
                                     f"(Fight / NonFight만 지원)")
                path = folders[cls_key] / fname
                if not path.is_file():
                    raise FileNotFoundError(f"{csv_path.name} {line_no}행: 파일이 없습니다: {path}")
                if len(parts) > 1 and cls_key in classids and parts[1].lstrip("-").isdigit() \
                        and int(parts[1]) != classids[cls_key]:
                    raise ValueError(f"{csv_path.name} {line_no}행: CSV 숫자 라벨({parts[1]})이 "
                                     f"classids.json({cls_name}={classids[cls_key]})과 다릅니다: {path}")
                if path in seen:
                    raise ValueError(f"{csv_path.name} {line_no}행: {path.name}이(가) "
                                     f"{seen[path]}.csv와 {split}.csv에 중복으로 들어 있습니다.")
                seen[path] = split
                entries.append({"path": path, "label": MYDATA_CLASS_MAP[cls_key], "split": split})
    if not any(e["split"] == "train" for e in entries):
        raise ValueError(f"MyData train.csv가 비어 있습니다: {data_dir}")
    missing = sorted(p.relative_to(data_dir).as_posix()
                     for cls_key in MYDATA_CLASS_MAP for p in folders[cls_key].iterdir()
                     if p.is_file() and p.suffix.lower() in VIDEO_EXT and p not in seen)
    if missing:
        print(f"참고: MyData에서 어느 CSV에도 없는 영상 {len(missing)}개는 사용하지 않습니다 (예: {missing[:3]})")

    # 바이트 단위 완전 중복 정리: 크기가 같은 파일만 해시 계산
    by_size: dict[int, list] = {}
    for e in entries:
        by_size.setdefault(e["path"].stat().st_size, []).append(e)
    rank = {"test": 0, "val": 1, "train": 2}
    dropped = []
    for group in by_size.values():
        if len(group) < 2:
            continue
        by_hash: dict[str, list] = {}
        for e in group:
            by_hash.setdefault(_file_digest(e["path"]), []).append(e)
        for dup in by_hash.values():
            if len(dup) < 2:
                continue
            if len({e["label"] for e in dup}) > 1:
                for e in dup:
                    e["drop"] = "라벨 충돌(같은 영상이 Fight/NonFight 양쪽)"
                dropped.append(dup)
                continue
            dup.sort(key=lambda e: (rank[e["split"]], _mydata_number(e["path"])))
            for e in dup[1:]:
                e["drop"] = f"중복 -> {dup[0]['split']}:{dup[0]['path'].parent.name}/{dup[0]['path'].name} 유지"
            dropped.append(dup)
    removed = [e for e in entries if e.get("drop")]
    if removed:
        print(f"MyData 완전 중복 정리: {len(dropped)}쌍 발견, {len(removed)}개 제외")
        for e in removed:
            print(f"  제외 [{e['split']}] {e['path'].parent.name}/{e['path'].name}: {e['drop']}")
    result = {s: [{"path": e["path"], "label": e["label"]} for e in entries
                  if e["split"] == s and not e.get("drop")] for s in MYDATA_SPLITS}
    result["_removed"] = removed
    for s in MYDATA_SPLITS:
        c = Counter(it["label"] for it in result[s])
        if result[s]:
            print(f"MyData [{s}] {len(result[s])}개 (normal=NonFight {c[0]}, violence=Fight {c[1]})")
    _MYDATA_CACHE[key] = result
    return result


def collect_videos(data_dir: Path, split: str) -> list[dict]:
    if is_mydata(data_dir):
        if split not in MYDATA_SPLITS:
            raise ValueError(f"MyData 형식은 train / val / test만 지원합니다: {split}")
        items = list(load_mydata(data_dir)[split])
        if not items:
            raise ValueError(f"MyData {split}.csv에 영상이 없습니다: {data_dir}")
        return items
    items = []
    for cls in CLASSES:
        folder = data_dir / split / cls
        if not folder.is_dir():
            raise FileNotFoundError(f"폴더가 없습니다: {folder}")
        items.extend({"path": p, "label": LABELS[cls]} for p in sorted(folder.rglob("*"))
                     if p.is_file() and p.suffix.lower() in VIDEO_EXT)
    if not items:
        raise ValueError(f"영상 파일이 없습니다: {data_dir / split}")
    return items


def validate_count(items, stage: str) -> None:
    counts = Counter(it["label"] for it in items)
    if not counts[0] or not counts[1]:
        raise ValueError(f"{stage}: normal과 violence 영상이 모두 있어야 합니다. {dict(counts)}")


# cam1, cam_2, camera3, view1, ch02, c1 같은 '카메라 표시'를 지워서 같은 장면을 하나로 묶는다.
_CAM_TOKEN = re.compile(r"(?:^|(?<=[_\-\s.]))(?:cam|camera|view|ch|c)[_\-]?\d+(?=$|[_\-\s.])", re.I)
_CAM_DIR = re.compile(r"^(?:cam|camera|view|ch|c)[_\-]?\d+$", re.I)


def auto_group(path: Path, label: int, class_root: Path) -> str:
    """파일명 기반 그룹 키 = '라벨/(카메라 폴더 제외한 상위 폴더)/카메라 표시를 지운 파일명'.

    예) violence/cam1/12.avi, violence/cam2/12.avi        -> 1/12
        violence/12_cam1.avi, violence/12_cam2.avi        -> 1/12
        normal/sessionA/clip03.avi                         -> 0/sessiona/clip03
    """
    try:
        rel = path.relative_to(class_root)
    except ValueError:  # MyData 형식: data_dir/Fight/x.mp4 (split 폴더 없음)
        rel = Path(path.name)
    dirs = [d.lower() for d in rel.parts[:-1] if not _CAM_DIR.match(d)]
    stem = _CAM_TOKEN.sub("", path.stem.lower())
    stem = re.sub(r"[_\-\s.]+", "_", stem).strip("_") or path.stem.lower()
    return "/".join([str(label), *dirs, stem])


def load_groups_csv(groups_csv: Path, items, data_dir: Path) -> list[str]:
    """groups.csv: relative_path,group_id (relative_path는 data_dir 기준)."""
    mapping: dict[str, str] = {}
    with groups_csv.open(newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        if not {"relative_path", "group_id"}.issubset(reader.fieldnames or []):
            raise ValueError("groups.csv에는 relative_path,group_id 열이 필요합니다.")
        for row in reader:
            mapping[Path(row["relative_path"]).as_posix()] = row["group_id"].strip()
    groups = []
    for it in items:
        key = it["path"].relative_to(data_dir).as_posix()
        if not mapping.get(key):
            raise ValueError(f"groups.csv에서 group_id를 찾지 못했습니다: {key}")
        groups.append(mapping[key])
    return groups


def assign_groups(items, data_dir: Path, split: str, mode: str, groups_csv: Path | None):
    if groups_csv is not None:
        mode = "csv"
    if mode == "csv":
        if groups_csv is None:
            raise ValueError("--group-mode csv에는 --groups-csv가 필요합니다.")
        groups = load_groups_csv(groups_csv, items, data_dir)
    elif mode == "auto":
        groups = [auto_group(it["path"], it["label"], data_dir / split / CLASSES[it["label"]])
                  for it in items]
    else:  # none: 영상 1개 = 그룹 1개 (누출 위험, 명시적으로 고른 경우만)
        groups = [it["path"].relative_to(data_dir).as_posix() for it in items]
    for it, g in zip(items, groups):
        it["group"] = g
    return mode


def report_groups(items, mode: str) -> None:
    sizes = Counter(it["group"] for it in items)
    multi = sum(1 for n in sizes.values() if n > 1)
    print(f"그룹 모드={mode} | 영상 {len(items)}개 -> 그룹 {len(sizes)}개 "
          f"(2개 이상 묶인 그룹 {multi}개, 최대 {max(sizes.values())}개)")
    if mode == "none":
        print("!! 경고: 그룹 분리 없이 영상 단위로 나눕니다. 같은 장면의 다른 시점/조각이 "
              "train과 val에 함께 들어가면 val 점수가 부풀려집니다.")
    elif mode == "auto" and multi == 0:
        print("!! 경고: 자동 그룹에서 함께 묶인 영상이 하나도 없습니다. 같은 장면을 여러 카메라로 찍은 "
              "영상이 파일명으로 구분되지 않는다면 --groups-csv로 장면 단위 그룹을 지정하세요. "
              "(output-dir/groups_used.csv를 고쳐서 그대로 쓸 수 있습니다)")


def split_train_val(items, ratio: float, seed: int):
    """그룹 단위 + 클래스 층화 분할. 같은 group은 항상 같은 쪽으로 간다."""
    if not 0 < ratio < 1:
        raise ValueError("--val-ratio는 0과 1 사이여야 합니다.")
    validate_count(items, "train")
    y = np.array([it["label"] for it in items])
    g = np.array([it["group"] for it in items])
    idx = np.arange(len(items))
    n_groups = {c: len(set(g[y == c])) for c in (0, 1)}
    if min(n_groups.values()) < 2:
        raise ValueError(f"학습/검증 분리를 위해 클래스마다 그룹이 2개 이상 필요합니다. {n_groups}")

    chosen = None
    n_splits = max(2, min(round(1 / ratio), min(n_groups.values())))
    try:
        sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
        for tr, va in sgkf.split(idx, y, groups=g):
            if set(y[tr]) == {0, 1} and set(y[va]) == {0, 1}:
                chosen = (tr, va)
                break
    except ValueError:
        chosen = None
    if chosen is None:  # 그룹이 아주 적을 때의 예비 경로
        gss = GroupShuffleSplit(n_splits=200, test_size=ratio, random_state=seed)
        for tr, va in gss.split(idx, y, groups=g):
            if set(y[tr]) == {0, 1} and set(y[va]) == {0, 1}:
                chosen = (tr, va)
                break
    if chosen is None:
        raise ValueError("그룹 분리 후 train/val 모두에 두 클래스가 들어가는 분할을 찾지 못했습니다.")
    tr, va = chosen
    assert not (set(g[tr]) & set(g[va])), "train/val 그룹 중복 (버그)"
    return [items[i] for i in tr], [items[i] for i in va]



def split_from_csv(items: list[dict], split_csv: Path, data_dir: Path):
    """기존 split.csv의 train/val 소속과 group_id를 그대로 사용한다.

    기존 출력 형식: split,video_path,label,group_id
    Windows의 dataset\\train\\normal\\a.avi 및 절대 경로를 모두 지원한다.
    CSV와 현재 dataset/train AVI 목록이 정확히 일치하지 않으면 학습을 중단한다.
    """
    if not split_csv.is_file():
        raise FileNotFoundError(f"고정 분할 CSV를 찾을 수 없습니다: {split_csv}")

    def video_key(path) -> str:
        # Windows/Unix, 상대/절대 경로 모두 'train/normal/...' 형태로 정규화
        parts = [part for part in str(path).strip().replace("\\", "/").split("/")
                 if part and part != "."]
        if ".." in parts:
            raise ValueError(f"split.csv 영상 경로에 '..'가 있습니다: {path}")
        matches = [i for i in range(len(parts) - 2)
                   if parts[i].casefold() == "train" and parts[i + 1].casefold() in LABELS]
        if not matches:
            raise ValueError(f"split.csv 경로에 train/normal 또는 train/violence가 없습니다: {path}")
        return "/".join(parts[matches[0]:]).casefold()

    current = {}
    for it in items:
        key = video_key(it["path"])
        if key in current:
            raise ValueError(f"중복된 데이터셋 영상 경로: {it['path']}")
        current[key] = it

    train_items, val_items = [], []
    used = set()
    group_sides = {}
    with split_csv.open(newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        required = {"split", "video_path", "label", "group_id"}
        if not required.issubset(reader.fieldnames or []):
            raise ValueError(f"고정 분할 CSV에 필요한 열이 없습니다: {sorted(required)}")

        for line_number, row in enumerate(reader, start=2):
            side = (row.get("split") or "").strip().lower()
            cls = (row.get("label") or "").strip().lower()
            group = (row.get("group_id") or "").strip()
            path_text = (row.get("video_path") or "").strip()
            if side not in {"train", "val"}:
                raise ValueError(f"CSV {line_number}행: split은 train 또는 val이어야 합니다: {side!r}")
            if cls not in LABELS:
                raise ValueError(f"CSV {line_number}행: 알 수 없는 label: {cls!r}")
            if not group:
                raise ValueError(f"CSV {line_number}행: group_id가 비어 있습니다")
            key = video_key(path_text)
            if key in used:
                raise ValueError(f"CSV {line_number}행: 중복된 영상이 있습니다: {path_text}")
            if key not in current:
                raise ValueError(f"CSV {line_number}행: 현재 dataset/train에 없는 영상입니다: {path_text}")
            it = current[key]
            if it["label"] != LABELS[cls]:
                raise ValueError(f"CSV {line_number}행: 영상의 실제 폴더와 label이 다릅니다: {path_text}")
            old_side = group_sides.setdefault(group, side)
            if old_side != side:
                raise ValueError(f"CSV {line_number}행: 같은 그룹이 train/val 양쪽에 있습니다: {group}")
            it["group"] = group
            (train_items if side == "train" else val_items).append(it)
            used.add(key)

    missing = sorted(set(current) - used)
    if missing:
        raise ValueError(f"기존 split.csv에 없는 AVI가 현재 폴더에 {len(missing)}개 있습니다: "
                         f"{missing[:5]}\n고정 분할을 유지하려면 CSV와 데이터셋 목록을 일치시키세요.")
    validate_count(train_items, "CSV train split")
    validate_count(val_items, "CSV validation split")
    print(f"고정 분할 적용: {split_csv} | Train {len(train_items)}개 / Val {len(val_items)}개")
    return train_items, val_items


def check_train_val_group_overlap(train_items: list[dict], val_items: list[dict]) -> None:
    """양쪽 폴더에 동일 그룹 ID가 있으면 학습 중단.

    자동 그룹은 카메라 접미사 등을 정규화하지만, 의미적으로 유사한 영상을 완벽하게
    감지하지는 못한다. 원본 촬영/세션 단위가 같다면 수동으로 분리해야 한다.
    """
    train_groups = {it["group"] for it in train_items}
    val_groups = {it["group"] for it in val_items}
    overlapping = sorted(train_groups & val_groups)
    if overlapping:
        examples = []
        for group in overlapping[:3]:
            tr = next(it["path"] for it in train_items if it["group"] == group)
            va = next(it["path"] for it in val_items if it["group"] == group)
            examples.append(f"{group}: train={tr}, val={va}")
        raise ValueError(
            f"Train/Validation에 같은 그룹 ID가 {len(overlapping)}개 있습니다. "
            "원본이 같은 영상이 두 폴더에 포함되면 데이터 누출 위험이 있습니다.\n"
            + "\n".join(examples)
            + "\n서로 다른 영상이라면 --groups-csv에서 정확한 원본 그룹을 지정해 주세요."
        )


def check_exact_duplicate_content(train_items: list[dict], val_items: list[dict]) -> None:
    """선택 검사: 두 폴더에 파일 바이트가 완전히 동일한 AVI가 있는지 검증한다.

    동일 크기의 파일만 SHA-256 계산. 인코딩만 달라진 매우 유사한 영상은 감지 불가.
    """
    train_by_size = {}
    for it in train_items:
        train_by_size.setdefault(it["path"].stat().st_size, []).append(it["path"])
    val_by_size = {}
    for it in val_items:
        val_by_size.setdefault(it["path"].stat().st_size, []).append(it["path"])
    common_sizes = train_by_size.keys() & val_by_size.keys()
    if not common_sizes:
        print("추가 검사: Train/Val 간 크기가 같은 파일이 없어 완전 동일 파일은 없습니다.")
        return

    def digest(path: Path) -> str:
        h = hashlib.sha256()
        with path.open("rb") as f:
            for block in iter(lambda: f.read(1024 * 1024), b""):
                h.update(block)
        return h.hexdigest()

    train_hashes = {}
    for size in common_sizes:
        for path in train_by_size[size]:
            train_hashes.setdefault((size, digest(path)), path)
    duplicates = []
    for size in common_sizes:
        for path in val_by_size[size]:
            source = train_hashes.get((size, digest(path)))
            if source is not None:
                duplicates.append((source, path))
    if duplicates:
        examples = "\n".join(f"  Train: {a}\n  Val:   {b}" for a, b in duplicates[:5])
        raise ValueError(
            f"Train/Validation에서 바이트 단위로 동일한 AVI가 {len(duplicates)}쌍 발견됐습니다.\n"
            + examples + "\n둘 중 한쪽에서 중복 파일을 제외하세요."
        )
    print("추가 검사: Train/Val 간 바이트 단위 완전 동일한 AVI 없음 (유사 영상은 별도 확인 필요)")


def warn_test_overlap(args, train_items) -> None:
    """test 폴더의 '파일 이름'만 보고 train과 같은 장면으로 보이는 것이 있는지 경고 (프레임은 읽지 않음)."""
    test_root = args.data_dir / "test"
    if not test_root.is_dir() and not is_mydata(args.data_dir):
        return
    try:
        test_items = collect_videos(args.data_dir, "test")
    except (FileNotFoundError, ValueError):
        return
    if args.groups_csv is not None:
        try:
            assign_groups(test_items, args.data_dir, "test", "csv", args.groups_csv)
        except ValueError:
            return  # groups.csv에 test가 없으면 확인 생략
    elif args.group_mode == "auto":
        assign_groups(test_items, args.data_dir, "test", "auto", None)
    else:
        return
    shared = sorted({it["group"] for it in test_items} & {it["group"] for it in train_items})
    if shared:
        print(f"!! 경고: test와 train에 같은 그룹 키가 {len(shared)}개 있습니다 (예: {shared[:5]}). "
              "같은 장면의 다른 시점이 test에 들어간 것이라면 test 점수가 부풀려집니다. "
              "파일명이 우연히 같은 것뿐인지 확인하세요.")


# --------------------------------------------------------------------------- 영상 읽기
def probe_video(path: Path, sample_fps: float) -> dict:
    cap = cv2.VideoCapture(str(path))
    try:
        if not cap.isOpened():
            raise VideoError("열기 실패")
        ok, frame = cap.read()
        if not ok or frame is None:
            raise VideoError("첫 프레임 디코딩 실패")
        fps = cap.get(cv2.CAP_PROP_FPS)
        fps_ok = 1.0 <= fps <= 240.0
        fps = fps if fps_ok else DEFAULT_SRC_FPS
        count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        step = max(1.0, fps / sample_fps)
        est = max(1, int(count / step)) if count > 0 else 1
        return {"src_fps": fps, "fps_known": fps_ok, "frame_count": count, "est_len": est,
                "height": frame.shape[0], "width": frame.shape[1]}
    finally:
        cap.release()


def probe_all(items, sample_fps: float, out_dir: Path | None, stage: str):
    good, bad = [], []
    for it in items:
        try:
            it.update(probe_video(it["path"], sample_fps))
            good.append(it)
        except VideoError as e:
            bad.append([str(it["path"]), CLASSES[it["label"]], str(e)])
    if bad:
        print(f"!! {stage}: 읽을 수 없는 영상 {len(bad)}개를 건너뜁니다.")
        if out_dir is not None:
            save_csv(out_dir / f"bad_videos_{stage}.csv", ["path", "label", "reason"], bad)
    slow = [it for it in good if it["src_fps"] + 1e-6 < sample_fps]
    if slow:
        print(f"주의: 원본 FPS가 --sample-fps({sample_fps})보다 낮은 영상 {len(slow)}개 "
              f"(예: {slow[0]['path'].name} {slow[0]['src_fps']:.1f}fps). 모든 프레임을 쓰지만 "
              "시간 간격이 달라집니다.")
    unknown = sum(1 for it in good if not it["fps_known"])
    if unknown:
        print(f"주의: FPS를 알 수 없는 영상 {unknown}개는 {DEFAULT_SRC_FPS}fps로 가정합니다.")
    return good, bad


def random_aug(level: str) -> dict | None:
    """클립 전체에 같은 값으로 적용할 증강 파라미터 (프레임마다 다르면 가짜 움직임이 생김)."""
    if level == "none":
        return None
    aug = {"flip": random.random() < 0.5}
    if level == "strong":
        aug["alpha"] = random.uniform(0.75, 1.25)  # 대비
        aug["beta"] = random.uniform(-25, 25)      # 밝기
        s = random.uniform(0.8, 1.0)               # 가로세로 같은 비율로 잘라내기
        aug["crop"] = (s, random.random(), random.random())
    return aug


def prepare_frame(bgr: np.ndarray, image_size: int, resize: str, aug: dict | None) -> np.ndarray:
    """BGR 원본 -> RGB uint8 [S,S,3]. 정규화는 모델 쪽(장치 위)에서 한다."""
    if aug and "crop" in aug:
        s, ox, oy = aug["crop"]
        h, w = bgr.shape[:2]
        ch, cw = max(1, int(h * s)), max(1, int(w * s))
        y0, x0 = int((h - ch) * oy), int((w - cw) * ox)
        bgr = bgr[y0:y0 + ch, x0:x0 + cw]
    if aug and "alpha" in aug:
        bgr = cv2.convertScaleAbs(bgr, alpha=aug["alpha"], beta=aug["beta"])
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    if aug and aug.get("flip"):
        rgb = cv2.flip(rgb, 1)
    h, w = rgb.shape[:2]
    if resize == "stretch":  # violence_detection/04_benchmark.py의 전처리와 동일
        interp = cv2.INTER_AREA if max(h, w) > image_size else cv2.INTER_LINEAR
        return cv2.resize(rgb, (image_size, image_size), interpolation=interp)
    scale = image_size / max(h, w)  # letterbox: 화면비 유지 + 회색 패딩
    nw, nh = max(1, round(w * scale)), max(1, round(h * scale))
    resized = cv2.resize(rgb, (nw, nh), interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR)
    canvas = np.full((image_size, image_size, 3), 114, dtype=np.uint8)
    top, left = (image_size - nh) // 2, (image_size - nw) // 2
    canvas[top:top + nh, left:left + nw] = resized
    return canvas


def iter_sampled_frames(path: Path, sample_fps: float, image_size: int, resize: str, *,
                        aug: dict | None = None, phase: float = 0.0,
                        max_frames: int | None = None, skip_samples: int = 0):
    """sample_fps 간격으로 순차 샘플링. 건너뛸 구간은 RGB/리사이즈/증강을 수행하지 않음.

    영상 처음부터 grab()으로 이동하되, 필요한 구간 전에는 retrieve()와
    prepare_frame()을 호출하지 않아 무작위 윈도우 학습의 불필요한 전처리를 제거한다.
    VideoCapture 시킹은 코덱/키프레임에 따라 오차가 있어 사용하지 않는다.
    skip_samples=0이면 기존처럼 전체 샘플을 반환한다 (검증/평가/특징 캐시용).
    """
    if skip_samples < 0:
        raise ValueError("skip_samples는 0 이상이어야 합니다.")
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise VideoError(f"영상 열기 실패: {path}")
    try:
        fps = cap.get(cv2.CAP_PROP_FPS)
        fps = fps if 1.0 <= fps <= 240.0 else DEFAULT_SRC_FPS
        step = max(1.0, fps / sample_fps)
        next_keep, i, n = phase * step, 0, 0
        while max_frames is None or n < max_frames:
            if not cap.grab():
                break
            if i + 1e-6 >= next_keep:
                next_keep += step
                if n < skip_samples:
                    # 이미 디코더가 해당 지점을 통과했으므로 프레임 배열 변환은 생략.
                    n += 1
                else:
                    ok, bgr = cap.retrieve()
                    if ok and bgr is not None:
                        yield prepare_frame(bgr, image_size, resize, aug)
                        n += 1
            i += 1
    finally:
        cap.release()


def pad_to(seq: list, T: int) -> list:
    return seq + [seq[-1]] * (T - len(seq)) if len(seq) < T else seq


def read_window(item: dict, T: int, sample_fps: float, image_size: int, resize: str,
                training: bool, aug_level: str) -> np.ndarray:
    """무작위 시점의 연속 T프레임만 전처리한다. 영상 길이 메타정보가 틀리면 안전하게 복구."""
    est = item.get("est_len", T)
    if training:
        start, phase, aug = random.randint(0, max(0, est - T)), random.random(), random_aug(aug_level)
    else:
        start, phase, aug = max(0, (est - T) // 2), 0.0, None

    try:
        # start 이전 구간은 grab()만 하고 전처리하지 않는다.
        buf = list(iter_sampled_frames(item["path"], sample_fps, image_size, resize,
                                       aug=aug, phase=phase, skip_samples=start,
                                       max_frames=start + T))
        if len(buf) < T and start > 0:
            # 일부 영상의 FRAME_COUNT/FPS 메타데이터가 부정확할 수 있다.
            # 이때만 기존처럼 영상 끝의 T개 샘플을 사용해 입력 의미를 유지한다.
            buf = list(deque(iter_sampled_frames(item["path"], sample_fps, image_size, resize,
                                                       aug=aug, phase=phase, max_frames=start + T),
                             maxlen=T))
    except (VideoError, cv2.error, ValueError) as e:
        raise VideoError(f"영상 읽기 오류: {item['path']} | {e}") from e
    if not buf:
        raise VideoError(f"프레임을 하나도 읽지 못했습니다: {item['path']}")
    return np.stack(pad_to(buf, T))


def window_starts(n: int, T: int, stride: int) -> list[int]:
    if n <= T:
        return [0]
    starts = list(range(0, n - T + 1, max(1, stride)))
    if starts[-1] != n - T:
        starts.append(n - T)
    return starts


def bag_starts(n: int, cfg: dict, training: bool) -> list[int]:
    """TSN/MIL에서 영상 1개(샘플 프레임 n장)로부터 뽑을 T 윈도우 시작 위치들.
    tsn: K개 구간마다 1개 (학습=구간 안 무작위, 평가=구간 중앙). 짧은 영상은 위치가 겹칠 수 있음.
    mil: 평가와 같은 stride 슬라이딩 윈도우 전부 (학습 때는 시작 offset을 무작위로 흔듦).
         mil_bag_size>0이면 그중 무작위 최대 mil_bag_size개만 (end-to-end 메모리/속도용)."""
    T = cfg["frames"]
    last = max(0, n - T)
    if cfg["mode"] == "tsn":
        K = cfg["num_segments"]
        out = []
        for k in range(K):
            lo, hi = (k * n) // K, max((k * n) // K, ((k + 1) * n) // K - 1)
            c = random.randint(lo, hi) if training else (lo + hi) // 2
            out.append(min(last, max(0, c - T // 2)))  # 뽑은 위치가 윈도우 중심이 되도록
        return out
    stride = cfg["eval_stride"]
    off = random.randint(0, min(stride - 1, last)) if training and last > 0 else 0
    starts = [s + off for s in window_starts(n - off, T, stride)]
    bag = cfg.get("mil_bag_size", 0)
    if bag and len(starts) > bag:
        starts = sorted(random.sample(starts, bag) if training else
                        [starts[int(i)] for i in np.linspace(0, len(starts) - 1, bag)])
    return starts


def take_windows(arr, starts, T):
    """arr[N,...] 에서 시작 위치마다 T개를 잘라 [K,T,...] (짧으면 마지막 프레임 반복)."""
    out = []
    for s in starts:
        w = arr[s:s + T]
        if w.shape[0] < T:
            w = np.concatenate([w, np.repeat(w[-1:], T - w.shape[0], 0)])
        out.append(w)
    return np.stack(out)


# --------------------------------------------------------------------------- Dataset
class VideoBags(Dataset):
    """end-to-end TSN/MIL용: 영상을 sample_fps로 전부 디코딩(같은 증강) 후 윈도우 K개 -> [K,T,H,W,3]."""

    def __init__(self, items, cfg, aug_level, repeats=1):
        self.items, self.cfg, self.aug_level, self.repeats = items, cfg, aug_level, repeats

    def __len__(self):
        return len(self.items) * self.repeats

    def __getitem__(self, index):
        it = self.items[index % len(self.items)]
        c = self.cfg
        try:
            frames = list(iter_sampled_frames(it["path"], c["sample_fps"], c["image_size"], c["resize"],
                                              aug=random_aug(self.aug_level), phase=random.random()))
            if not frames:
                raise VideoError(f"프레임을 하나도 읽지 못했습니다: {it['path']}")
        except (VideoError, cv2.error, ValueError) as e:
            print(f"\n!! 영상 읽기 실패 (학습 배치에서 제외): {e}", flush=True)
            return None
        arr = np.stack(frames)
        bag = take_windows(arr, bag_starts(len(arr), c, True), c["frames"])
        return torch.from_numpy(bag), torch.tensor(it["label"], dtype=torch.long)


class FeatureBags(Dataset):
    """특징 캐시 TSN/MIL용: [N,1024] -> [K,T,1024] (반전본이 있으면 50% 사용)."""

    def __init__(self, feats, labels, cfg, repeats=1):
        self.feats, self.labels, self.cfg, self.repeats = feats, labels, cfg, repeats

    def __len__(self):
        return len(self.feats) * self.repeats

    def __getitem__(self, index):
        k = index % len(self.feats)
        orig, flipped = self.feats[k]
        arr = flipped if (flipped is not None and random.random() < 0.5) else orig
        bag = take_windows(arr, bag_starts(arr.shape[0], self.cfg, True), self.cfg["frames"])
        return torch.from_numpy(bag.astype(np.float32)), torch.tensor(self.labels[k], dtype=torch.long)


class VideoWindows(Dataset):
    """end-to-end 학습용: 매 호출마다 영상에서 윈도우 1개를 디코딩."""

    def __init__(self, items, cfg, training, aug_level, repeats=1):
        self.items, self.cfg, self.training, self.aug_level = items, cfg, training, aug_level
        self.repeats = repeats

    def __len__(self):
        return len(self.items) * self.repeats

    def __getitem__(self, index):
        it = self.items[index % len(self.items)]
        c = self.cfg
        try:
            clip = read_window(it, c["frames"], c["sample_fps"], c["image_size"], c["resize"],
                               self.training, self.aug_level)
        except VideoError as e:
            print(f"\n!! 영상 읽기 실패 (학습 배치에서 제외): {e}", flush=True)
            return None
        return torch.from_numpy(clip), torch.tensor(it["label"], dtype=torch.long)


class FeatureWindows(Dataset):
    """특징 캐시 학습용: [N,1024] 특징 열에서 무작위 T 윈도우 (반전본이 있으면 50% 사용)."""

    def __init__(self, feats, labels, T, repeats=1):
        self.feats, self.labels, self.T, self.repeats = feats, labels, T, repeats

    def __len__(self):
        return len(self.feats) * self.repeats

    def __getitem__(self, index):
        k = index % len(self.feats)
        orig, flipped = self.feats[k]
        arr = flipped if (flipped is not None and random.random() < 0.5) else orig
        n = arr.shape[0]
        s = random.randint(0, max(0, n - self.T))
        win = arr[s:s + self.T]
        if win.shape[0] < self.T:
            win = np.concatenate([win, np.repeat(win[-1:], self.T - win.shape[0], 0)])
        return torch.from_numpy(win.astype(np.float32)), torch.tensor(self.labels[k], dtype=torch.long)


def collate_skip_none(batch):
    """clip: (x[B,T,...], y). TSN/MIL bag: 윈도우 수 K가 영상마다 다를 수 있어
    가장 큰 K에 맞춰 0으로 채우고 mask[B,K]를 함께 반환 -> (x[B,K,T,...], mask, y)."""
    batch = [b for b in batch if b is not None]
    if not batch:
        return None
    ys = torch.stack([b[1] for b in batch])
    xs = [b[0] for b in batch]
    if not getattr(collate_skip_none, "bags", False):
        return torch.stack(xs), ys
    K = max(x.shape[0] for x in xs)
    x = xs[0].new_zeros((len(xs), K) + tuple(xs[0].shape[1:]))
    mask = torch.zeros(len(xs), K, dtype=torch.bool)
    for i, b in enumerate(xs):
        x[i, :b.shape[0]] = b
        mask[i, :b.shape[0]] = True
    return x, mask, ys


def masked_topk_mean(s: torch.Tensor, mask: torch.Tensor, k: int) -> torch.Tensor:
    """s[B,K] 중 유효한 것(mask) 상위 k개 평균 -> [B]. 유효 개수가 k보다 적으면 있는 만큼."""
    s = s.masked_fill(~mask, float("-inf"))
    k = max(1, min(k, s.shape[1]))
    top = s.topk(k, dim=1).values
    valid = torch.isfinite(top)
    return torch.where(valid, top, torch.zeros_like(top)).sum(1) / valid.sum(1).clamp_min(1)


def bag_outputs(window_logits: torch.Tensor, mask: torch.Tensor, cfg: dict):
    """윈도우 logits[B,K,2] -> (영상 logit, 영상 확률[B]).
    tsn: 유효 윈도우 logits 평균(consensus) -> [B,2] logits, 확률 = softmax.
    mil: 윈도우 점수 = log-odds(logit1-logit0), 상위 k 평균 -> [B] logit, 확률 = sigmoid."""
    if cfg["mode"] == "tsn":
        m = mask.unsqueeze(-1).float()
        v = (window_logits * m).sum(1) / m.sum(1).clamp_min(1)
        return v, torch.softmax(v, 1)[:, 1]
    s = window_logits[..., 1] - window_logits[..., 0]
    z = masked_topk_mean(s, mask, cfg["mil_topk"])
    return z, torch.sigmoid(z)


def bag_loss(video_logit, labels, cfg, class_w):
    if cfg["mode"] == "tsn":
        return nn.functional.cross_entropy(video_logit, labels, weight=class_w)
    w = class_w[labels] if class_w is not None else None
    return nn.functional.binary_cross_entropy_with_logits(video_logit, labels.float(), weight=w)


# --------------------------------------------------------------------------- 모델
class ShuffleNetV2LSTM(nn.Module):
    """CNN(프레임 공간 특징) + LSTM(시간 변화) + FC(2클래스 logits)."""

    def __init__(self, hidden=128, layers=1, dropout=0.3, pretrained=True,
                 freeze_backbone=False, pooling="last", bn_mode="frozen"):
        super().__init__()
        weights = ShuffleNet_V2_X1_0_Weights.IMAGENET1K_V1 if pretrained else None
        self.backbone = shufflenet_v2_x1_0(weights=weights)
        feature_dim = self.backbone.fc.in_features  # 1024
        self.backbone.fc = nn.Identity()
        self.lstm = nn.LSTM(input_size=feature_dim, hidden_size=hidden, num_layers=layers,
                            batch_first=True, dropout=dropout if layers > 1 else 0.0)
        self.classifier = nn.Sequential(nn.Dropout(dropout), nn.Linear(hidden, 2))
        self.freeze_backbone, self.pooling, self.bn_mode = freeze_backbone, pooling, bn_mode
        self.register_buffer("mean", torch.tensor(MEAN).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("std", torch.tensor(STD).view(1, 3, 1, 1), persistent=False)
        if freeze_backbone:
            for p in self.backbone.parameters():
                p.requires_grad_(False)

    def train(self, mode=True):
        super().train(mode)
        if self.freeze_backbone:
            self.backbone.eval()
        elif mode and self.bn_mode == "frozen":
            # 배치의 B*T장이 소수 영상에서 나와 BN 통계가 치우치므로 ImageNet 통계를 유지.
            for m in self.backbone.modules():
                if isinstance(m, nn.modules.batchnorm._BatchNorm):
                    m.eval()
        return self

    def normalize(self, frames_u8: torch.Tensor) -> torch.Tensor:
        """uint8 [N,H,W,3] -> 정규화 float [N,3,H,W] (장치 위에서 처리해 CPU 부담 감소)."""
        x = frames_u8.permute(0, 3, 1, 2).float().div_(255.0)
        return (x - self.mean) / self.std

    def backbone_features(self, x: torch.Tensor) -> torch.Tensor:
        """정규화된 [N,3,H,W] -> [N,1024]"""
        return self.backbone(x)

    def head(self, feats: torch.Tensor) -> torch.Tensor:
        """[B,T,1024] -> [B,2] logits"""
        out, _ = self.lstm(feats)
        pooled = out.mean(1) if self.pooling == "mean" else out[:, -1]
        return self.classifier(pooled)

    def forward(self, clips_u8: torch.Tensor) -> torch.Tensor:
        """uint8 [B,T,H,W,3] -> [B,2]"""
        b, t = clips_u8.shape[:2]
        x = self.normalize(clips_u8.reshape(b * t, *clips_u8.shape[2:]))
        if self.freeze_backbone:
            with torch.no_grad():
                f = self.backbone_features(x)
        else:
            f = self.backbone_features(x)
        return self.head(f.reshape(b, t, -1))


def build_model(cfg, pretrained=None) -> ShuffleNetV2LSTM:
    return ShuffleNetV2LSTM(hidden=cfg["hidden"], layers=cfg["layers"], dropout=cfg["dropout"],
                            pretrained=cfg["pretrained"] if pretrained is None else pretrained,
                            freeze_backbone=cfg["freeze_backbone"], pooling=cfg["pooling"],
                            bn_mode=cfg["bn_mode"])


@torch.inference_mode()
def video_features(model, item, cfg, device, *, flip=False, chunk=64) -> np.ndarray:
    """영상 전체를 sample_fps로 순차 디코딩 -> [N,1024] float32 (메모리는 chunk 장만 사용)."""
    model.eval()
    aug = {"flip": True} if flip else None
    out, buf = [], []

    def flush():
        x = torch.from_numpy(np.stack(buf)).to(device)
        out.append(model.backbone_features(model.normalize(x)).float().cpu().numpy())
        buf.clear()

    for fr in iter_sampled_frames(item["path"], cfg["sample_fps"], cfg["image_size"], cfg["resize"],
                                  aug=aug):
        buf.append(fr)
        if len(buf) == chunk:
            flush()
    if buf:
        flush()
    if not out:
        raise VideoError(f"프레임을 하나도 읽지 못했습니다: {item['path']}")
    return np.concatenate(out)


@torch.inference_mode()
def score_feature_seq(model, feats: np.ndarray, cfg, device):
    """[N,1024] -> 윈도우별 logits [W,2] (슬라이딩 윈도우, stride=cfg['eval_stride'])."""
    model.eval()
    T = cfg["frames"]
    x = torch.from_numpy(feats.astype(np.float32))
    if x.shape[0] < T:
        x = torch.cat([x, x[-1:].repeat(T - x.shape[0], 1)])
    starts = window_starts(x.shape[0], T, cfg["eval_stride"])
    wins = torch.stack([x[s:s + T] for s in starts]).to(device)
    return model.head(wins).float().cpu()


def aggregate(window_probs: np.ndarray, how: str, k: int = 3) -> float:
    """영상 판정 = 윈도우 확률의 mean / max / topk(상위 k개 평균, MIL 기본)."""
    if how == "max":
        return float(window_probs.max())
    if how == "topk":
        k = max(1, min(int(k), len(window_probs)))
        return float(np.sort(window_probs)[-k:].mean())
    return float(window_probs.mean())


def aggregate_cfg(window_probs: np.ndarray, cfg: dict) -> float:
    return aggregate(window_probs, cfg["aggregate"], cfg.get("mil_topk", 3))


# --------------------------------------------------------------------------- 특징 캐시
def cache_key(item, cfg, flip) -> str:
    st = item["path"].stat()
    raw = json.dumps([str(item["path"].resolve()), st.st_size, int(st.st_mtime), cfg["sample_fps"],
                      cfg["image_size"], cfg["resize"], cfg["pretrained"],
                      None if cfg["pretrained"] else cfg["seed"], flip, CKPT_VERSION]
                     # --init-checkpoint로 backbone이 바뀌면 다른 캐시 사용 (없으면 기존 키 그대로)
                     + ([cfg["init_checkpoint"]] if cfg.get("init_checkpoint") else []))
    return hashlib.sha1(raw.encode()).hexdigest()[:20]


def cached_features(model, items, cfg, device, cache_dir: Path, with_flip: bool, stage: str):
    """영상마다 (원본 특징, 반전 특징 or None). 실패 영상은 제외하고 반환."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    feats, kept, t0 = [], [], time.perf_counter()
    for i, it in enumerate(items, 1):
        print(f"\r[특징 캐시:{stage}] {len(items)}개 중 {i}번째", end="", flush=True)
        pair = []
        try:
            for flip in ([False, True] if with_flip else [False]):
                f = cache_dir / f"{cache_key(it, cfg, flip)}.npy"
                if f.exists():
                    arr = np.load(f)
                else:
                    arr = video_features(model, it, cfg, device, flip=flip).astype(np.float16)
                    np.save(f, arr)
                pair.append(arr)
        except VideoError as e:
            print(f"\n!! 건너뜀: {e}")
            continue
        feats.append((pair[0], pair[1] if with_flip else None))
        kept.append(it)
    print(f"\r[특징 캐시:{stage}] {len(kept)}/{len(items)}개 완료 ({time.perf_counter() - t0:.1f}s)" + " " * 10)
    return feats, kept


# --------------------------------------------------------------------------- 지표
def binary_metrics(y_true, prob, threshold) -> dict:
    y_true = np.asarray(y_true)
    prob = np.asarray(prob, dtype=np.float64)
    pred = (prob >= threshold).astype(int)
    p, r, f1, _ = precision_recall_fscore_support(y_true, pred, labels=[0, 1], average="binary",
                                                  pos_label=1, zero_division=0)
    mp, mr, mf1, _ = precision_recall_fscore_support(y_true, pred, labels=[0, 1], average="macro",
                                                     zero_division=0)
    both = len(set(y_true.tolist())) == 2
    return {
        "threshold": float(threshold),
        "accuracy": float(accuracy_score(y_true, pred)),
        "precision_violence": float(p), "recall_violence": float(r), "f1_violence": float(f1),
        "precision_macro": float(mp), "recall_macro": float(mr), "f1_macro": float(mf1),
        "roc_auc": float(roc_auc_score(y_true, prob)) if both else float("nan"),
        "pr_auc_ap": float(average_precision_score(y_true, prob)) if both else float("nan"),
        "confusion_matrix_rows_true_normal_violence":
            confusion_matrix(y_true, pred, labels=[0, 1]).tolist(),
    }


def choose_threshold(y_true, prob, mode: str, target_recall: float) -> float:
    """val 확률에서 threshold 선택. f1: F1 최대(동률이면 높은 값=오경보 적게).
    recall: recall >= target 을 만족하는 가장 높은 threshold. fixed: 0.5"""
    if mode == "fixed":
        return 0.5
    y_true, prob = np.asarray(y_true), np.asarray(prob)
    cands = np.unique(np.concatenate([prob, [0.5]]))
    best_t, best_v = 0.5, -1.0
    for t in cands:
        pred = prob >= t
        tp = int((pred & (y_true == 1)).sum())
        fp = int((pred & (y_true == 0)).sum())
        fn = int((~pred & (y_true == 1)).sum())
        rec = tp / max(1, tp + fn)
        if mode == "recall":
            if rec + 1e-12 >= target_recall and t >= best_t - 1e-12:
                best_t, best_v = float(t), rec
        else:
            f1 = 2 * tp / max(1, 2 * tp + fp + fn)
            if f1 > best_v + 1e-12 or (abs(f1 - best_v) <= 1e-12 and t > best_t):
                best_t, best_v = float(t), f1
    if mode == "recall" and best_v < 0:
        best_t = float(cands.min())
    return best_t


def _fmt(v, nd=4) -> str:
    try:
        v = float(v)
    except (TypeError, ValueError):
        return "-"
    return "nan" if math.isnan(v) else f"{v:.{nd}f}"


def format_epoch_table(tr: dict, va: dict, va_thr: dict | None = None) -> str:
    """Epoch마다 train / val 지표를 한 표로 출력용 문자열로 만듭니다.
    Precision/Recall/F1은 violence(양성) 기준. train은 클립 단위, val은 영상 단위.
    va_thr가 있으면 이 Epoch의 val 확률로 고른 threshold 기준 열을 추가합니다."""
    rows = [("Loss", "loss"), ("Accuracy", "accuracy"), ("Precision", "precision_violence"),
            ("Recall", "recall_violence"), ("F1", "f1_violence"), ("F1 macro", "f1_macro"),
            ("ROC-AUC", "roc_auc"), ("PR-AUC(AP)", "pr_auc_ap")]
    cols = ["train@0.5", "val@0.5"]
    if va_thr is not None:
        cols.append(f"val@{va_thr['threshold']:.3f}")
    w = 12
    sep = "  +" + "-" * 12 + ("+" + "-" * w) * len(cols) + "+"
    lines = [sep, "  |" + f"{'Metric':<12}" + "".join(f"|{c:>{w}}" for c in cols) + "|", sep]
    for name, k in rows:
        vals = [tr.get(k), va.get(k)]
        if va_thr is not None:
            vals.append(va_thr.get(k))  # loss/AUC/AP는 threshold와 무관 -> val@0.5와 같은 값
        lines.append("  |" + f"{name:<12}" + "".join(f"|{_fmt(v):>{w}}" for v in vals) + "|")
    lines.append(sep)
    for tag, m in (("@0.500", va), (f"@{va_thr['threshold']:.3f}" if va_thr else "", va_thr)):
        cm = m.get("confusion_matrix_rows_true_normal_violence") if m else None
        if cm is None:
            continue
        (tn, fp), (fn, tp) = cm
        lines.append(f"  val 혼동행렬 {tag} | TN={tn}  FP={fp} (오경보) | FN={fn} (놓침)  TP={tp}")
    return "\n".join(lines)


# --------------------------------------------------------------------------- 학습
def run_train_epoch(model, loader, device, criterion, optimizer, *, epoch, total_epochs, scaler,
                    use_amp, show_progress, cfg=None, class_w=None):
    model.train(True)
    total_loss, n_seen, ys, probs, skipped = 0.0, 0, [], [], 0
    total = len(loader.dataset)
    for batch in loader:
        if batch is None:
            skipped += 1
            continue
        mask = None
        if len(batch) == 3:
            x, mask, labels = batch
        else:
            x, labels = batch
        bc = int(labels.size(0))
        if show_progress:
            print(f"\r[학습] Epoch {epoch:02d}/{total_epochs} | 전체 {total}개 클립 중 "
                  f"{n_seen + 1}~{n_seen + bc}번째 처리 중" + " " * 6, end="", flush=True)
        x, labels = x.to(device, non_blocking=True), labels.to(device, non_blocking=True)
        with torch.autocast(device_type=device.type, enabled=use_amp):
            is_feat = x.dtype.is_floating_point  # 특징 캐시(float) / 원본 프레임(uint8)
            if mask is None:
                logits = model.head(x) if is_feat else model(x)
                loss = criterion(logits.float(), labels)
                prob = torch.softmax(logits.detach().float(), 1)[:, 1]
            else:  # TSN/MIL: [B,K,T,...] -> 윈도우 B*K개를 한 번에 -> 영상 단위 loss
                mask = mask.to(device)
                B, K = x.shape[:2]
                flat = x.reshape(B * K, *x.shape[2:])
                wl = (model.head(flat) if is_feat else model(flat)).float().reshape(B, K, 2)
                vlogit, vprob = bag_outputs(wl, mask, cfg)
                loss = bag_loss(vlogit, labels, cfg, class_w)
                prob = vprob.detach()
        optimizer.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
        scaler.step(optimizer)
        scaler.update()
        total_loss += loss.item() * bc
        n_seen += bc
        ys.extend(labels.cpu().tolist())
        probs.extend(prob.cpu().tolist())
    if show_progress:
        print("\r" + " " * 90 + "\r", end="")
    out = binary_metrics(ys, probs, 0.5)
    out["loss"] = total_loss / max(1, n_seen)
    out["skipped_batches"] = skipped
    out["n_seen"] = n_seen
    out["skipped_clips"] = max(0, total - n_seen)
    return out


def predict_videos(model, items, cfg, device, feats=None, *, stage="검증", show_progress=True):
    """영상별 확률(윈도우 확률 집계)과 loss (clip: 윈도우 단위 CE / tsn·mil: 영상 단위)."""
    ce = nn.CrossEntropyLoss(reduction="sum")
    probs, ys, kept, loss_sum, n_win = [], [], [], 0.0, 0
    for i, it in enumerate(items):
        if show_progress:
            print(f"\r[{stage}] 전체 {len(items)}개 영상 중 {i + 1}번째", end="", flush=True)
        try:
            f = feats[i][0] if feats is not None else video_features(model, it, cfg, device)
        except VideoError as e:
            print(f"\n!! 건너뜀: {e}")
            continue
        logits = score_feature_seq(model, f, cfg, device)
        if cfg.get("mode", "clip") == "clip":
            loss_sum += float(ce(logits, torch.full((logits.shape[0],), it["label"])))
            n_win += logits.shape[0]
        else:  # TSN/MIL: 학습과 같은 영상 단위 loss (평가 윈도우 전부를 bag으로)
            vlogit, _ = bag_outputs(logits.unsqueeze(0), torch.ones(1, logits.shape[0], dtype=torch.bool), cfg)
            loss_sum += float(bag_loss(vlogit, torch.tensor([it["label"]]), cfg, None))
            n_win += 1
        wp = torch.softmax(logits, 1)[:, 1].numpy()
        probs.append(aggregate_cfg(wp, cfg))
        ys.append(it["label"])
        kept.append(it)
    if show_progress:
        print("\r" + " " * 70 + "\r", end="")
    return np.array(ys), np.array(probs), kept, loss_sum / max(1, n_win)


SELECT = {"ap": ("pr_auc_ap", +1), "auc": ("roc_auc", +1), "f1": ("f1_violence", +1), "loss": ("loss", -1)}


# 체크포인트와 반드시 같아야 하는 값(다르면 가중치를 불러올 수 없음)
INIT_MUST_MATCH = ("hidden", "layers", "pooling")
# 다르면 불러오기는 되지만 1단계와 입력 분포가 달라지는 값
INIT_SHOULD_MATCH = ("frames", "sample_fps", "image_size", "resize", "aggregate", "eval_stride")


def load_init_checkpoint(args, cfg) -> dict:
    """--init-checkpoint: 1단계(--freeze-backbone) best.pt의 가중치를 읽고 설정을 비교합니다.
    구조 관련 값이 다르면 오류, 전처리 관련 값이 다르면 경고(--init-strict면 오류)."""
    path = args.init_checkpoint
    if not path.is_file():
        raise FileNotFoundError(f"--init-checkpoint 파일이 없습니다: {path}")
    if path.resolve().parent == args.output_dir.resolve():
        raise ValueError(f"--output-dir({args.output_dir})가 --init-checkpoint와 같은 폴더입니다. "
                         "1단계 best.pt를 덮어쓰지 않도록 새 출력 폴더를 지정하세요.")
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    old = ckpt.get("config", {})
    if old.get("version") != CKPT_VERSION:
        raise ValueError(f"체크포인트 버전이 다릅니다 (파일 {old.get('version')}, 현재 {CKPT_VERSION}).")
    hard = [f"{k}: 체크포인트 {old.get(k)!r} / 현재 {cfg.get(k)!r}"
            for k in INIT_MUST_MATCH if old.get(k) != cfg.get(k)]
    if hard:
        raise ValueError("체크포인트와 모델 구조가 달라 가중치를 불러올 수 없습니다. 아래 인자를 체크포인트 값으로 "
                         "맞춰 주세요.\n  " + "\n  ".join(hard))
    soft = [f"{k}: 체크포인트 {old.get(k)!r} / 현재 {cfg.get(k)!r}"
            for k in INIT_SHOULD_MATCH if k in old and old.get(k) != cfg.get(k)]
    if soft:
        msg = ("체크포인트(1단계)와 전처리/평가 설정이 다릅니다. 1단계와 같은 값으로 맞추는 것을 권장합니다.\n  "
               + "\n  ".join(soft))
        if args.init_strict:
            raise ValueError(msg + "\n(--init-strict 때문에 중단)")
        print("!! 경고: " + msg)
    sd = ckpt["state_dict"]
    print(f"초기 가중치: {path} (1단계 epoch {ckpt.get('epoch')}, "
          f"val AP={ckpt.get('val_metrics', {}).get('pr_auc_ap', float('nan')):.4f}, "
          f"1단계 freeze_backbone={old.get('freeze_backbone')})")
    if old.get("freeze_backbone") and not args.freeze_backbone:
        print("2단계 파인튜닝: backbone도 학습합니다 "
              f"(lr_backbone={args.lr_backbone:g}, lr_head={args.lr_head:g}, bn_mode={args.bn_mode}).")
    cfg["init_checkpoint"] = str(path)
    cfg["init_config"] = {k: old.get(k) for k in INIT_MUST_MATCH + INIT_SHOULD_MATCH + ("freeze_backbone",)}
    return sd


def train_cmd(args):
    set_seed(args.seed)
    device = pick_device(args.device)
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    if args.batch_size is None:
        args.batch_size = 16 if args.freeze_backbone else 2
    cfg = {"version": CKPT_VERSION, "frames": args.frames, "sample_fps": args.sample_fps,
           "image_size": args.image_size, "resize": args.resize, "hidden": args.hidden,
           "layers": args.layers, "dropout": args.dropout, "pooling": args.pooling,
           "freeze_backbone": args.freeze_backbone, "bn_mode": args.bn_mode,
           "classes": list(CLASSES), "seed": args.seed, "pretrained": not args.no_pretrained,
           "eval_stride": args.eval_stride or max(1, args.frames // 2), "aggregate": args.aggregate,
           "threshold": 0.5, "select_metric": args.select_metric,
           "mode": args.mode, "num_segments": args.num_segments, "mil_topk": args.mil_topk,
           "mil_bag_size": args.mil_bag_size}
    print(f"학습 모드 = {args.mode}" + {
        "clip": " (윈도우 1개 = 샘플 1개, 윈도우에 영상 라벨)",
        "tsn": f" (TSN: 영상을 {args.num_segments}구간 -> 구간별 윈도우 -> logits 평균 -> 영상 라벨)",
        "mil": f" (MIL: 윈도우 bag -> 상위 {args.mil_topk}개 점수 평균 -> 영상 라벨"
               + (f", bag 최대 {args.mil_bag_size}개" if args.mil_bag_size else ", bag = 슬라이딩 윈도우 전부")
               + ")"}[args.mode])
    print(f"클립 = {args.frames}장 x {1 / args.sample_fps:.3f}초 간격 = 약 {args.frames / args.sample_fps:.2f}초 "
          f"| 평가 윈도우 간격 {cfg['eval_stride']}장 | 영상 판정 = 윈도우 확률 {args.aggregate}")
    init_sd = load_init_checkpoint(args, cfg) if args.init_checkpoint is not None else None

    # 1) 목록 + 그룹 + 분할 (test는 파일명 중복 경고 외에는 접근하지 않음)
    if args.auto_split and args.split_csv is not None:
        raise ValueError("--auto-split과 --split-csv는 동시에 사용할 수 없습니다.")

    train_items = collect_videos(args.data_dir, "train")
    bad = []
    if args.split_csv is not None:
        # 이전 실험의 Train/Val 목록을 그대로 복원하는 레거시 모드.
        if args.groups_csv is not None:
            raise ValueError("--split-csv와 --groups-csv를 동시에 지정할 수 없습니다. "
                             "기존 split.csv의 group_id를 그대로 사용합니다.")
        items = train_items
        train_items, val_items = split_from_csv(items, args.split_csv, args.data_dir)
        mode = "fixed_csv"
        cfg["split_source"] = str(args.split_csv)
        report_groups(items, mode)
        items, bad = probe_all(items, args.sample_fps, out, "train")
        if bad:
            raise ValueError(f"고정 분할 CSV에 포함된 AVI {len(bad)}개를 읽을 수 없습니다. "
                             f"{out / 'bad_videos_train.csv'}에서 확인하세요.")
    elif args.auto_split:
        # 이전 동작을 명시적으로 선택한 경우에만 80:20 재분할.
        items = train_items
        mode = assign_groups(items, args.data_dir, "train", args.group_mode, args.groups_csv)
        cfg["split_source"] = "auto"
        report_groups(items, mode)
        items, bad = probe_all(items, args.sample_fps, out, "train")
        train_items, val_items = split_train_val(items, args.val_ratio, args.seed)
    else:
        # 기본: 각각 지정된 Train/Val 폴더의 영상만 사용. 재분할 없음.
        val_items = collect_videos(args.data_dir, "val")
        if is_mydata(args.data_dir):
            print(f"MyData 형식 인식: {args.data_dir} (Fight -> violence, NonFight -> normal, "
                  "CSV 분할 사용)")
        validate_count(train_items, "dataset/train")
        validate_count(val_items, "dataset/val")
        mode = assign_groups(train_items, args.data_dir, "train", args.group_mode, args.groups_csv)
        assign_groups(val_items, args.data_dir, "val", args.group_mode, args.groups_csv)
        check_train_val_group_overlap(train_items, val_items)
        cfg["split_source"] = "val_folder"
        cfg["val_dir"] = str(args.data_dir / ("val.csv" if is_mydata(args.data_dir) else "val"))
        if is_mydata(args.data_dir):
            cfg["dataset_format"] = "mydata"
        items = train_items + val_items
        report_groups(items, mode)
        if is_mydata(args.data_dir):
            print(f"CSV 고정 분할 적용: {args.data_dir / 'train.csv'} -> Train {len(train_items)}개 / "
                  f"{args.data_dir / 'val.csv'} -> Val {len(val_items)}개 (랜덤 분할 없음)")
            print("참고: MyData는 파일명에 원본 장면 정보가 없어 영상 1개 = 그룹 1개입니다. 위 '묶인 그룹 0개' "
                  "경고는 정상이며, 같은 원본에서 잘린 비슷한 클립은 이 검사로 찾을 수 없습니다.")
        else:
            print(f"폴더 고정 분할 적용: {args.data_dir / 'train'} -> Train {len(train_items)}개 / "
                  f"{args.data_dir / 'val'} -> Val {len(val_items)}개 (랜덤 분할 없음)")
        if args.check_exact_duplicates:
            check_exact_duplicate_content(train_items, val_items)
        train_items, bad_tr = probe_all(train_items, args.sample_fps, out, "train")
        val_items, bad_va = probe_all(val_items, args.sample_fps, out, "val")
        bad = bad_tr + bad_va
        if bad:
            raise ValueError(f"폴더 고정 분할에 포함된 AVI {len(bad)}개를 읽을 수 없습니다. "
                             "bad_videos_train.csv / bad_videos_val.csv에서 확인하세요. "
                             "정해 둔 Train/Val 영상이 자동으로 누락되는 것을 방지하기 위해 중단합니다.")

    # 입력 파일 목록과 실제 학습/검증 소속을 로그로 남겨 재현성 확보.
    save_csv(out / "groups_used.csv", ["relative_path", "group_id"],
             [[it["path"].relative_to(args.data_dir).as_posix(), it["group"]]
              for it in (train_items + val_items)])
    cfg["group_mode"] = mode
    warn_test_overlap(args, train_items)
    save_csv(out / "split.csv", ["split", "video_path", "label", "group_id"],
             [[name, str(it["path"]), CLASSES[it["label"]], it["group"]]
              for name, subset in (("train", train_items), ("val", val_items)) for it in subset])
    tc, vc = Counter(i["label"] for i in train_items), Counter(i["label"] for i in val_items)
    print(f"Device: {device} | 학습 {len(train_items)}개 (normal {tc[0]}, violence {tc[1]}) | "
          f"검증 {len(val_items)}개 (normal {vc[0]}, violence {vc[1]}) | 제외 {len(bad)}개")
    print("※ dataset/test 영상 프레임은 학습 중 읽지 않습니다.")

    # 2) 모델 / 데이터
    if init_sd is not None:
        # 체크포인트가 backbone까지 포함하므로 ImageNet 가중치 다운로드 불필요
        model = build_model(cfg, pretrained=False)
        model.load_state_dict(init_sd)
        model = model.to(device)
        del init_sd
    else:
        model = build_model(cfg).to(device)
    pin = device.type == "cuda"
    if args.freeze_backbone:
        if args.aug == "strong":
            print("참고: 특징 캐시 모드에서는 좌우 반전 + 시간 위치 무작위만 증강으로 씁니다.")
        cache_dir = args.cache_dir or (out / "feature_cache")
        tr_feats, train_items = cached_features(model, train_items, cfg, device, cache_dir,
                                                args.aug != "none", "train")
        va_feats, val_items = cached_features(model, val_items, cfg, device, cache_dir, False, "val")
        if args.mode == "clip":
            train_ds = FeatureWindows(tr_feats, [i["label"] for i in train_items], args.frames,
                                      args.windows_per_video)
        else:
            train_ds = FeatureBags(tr_feats, [i["label"] for i in train_items], cfg, args.windows_per_video)
        workers = 0  # 메모리 위 배열이라 워커 불필요
    else:
        va_feats = None
        train_ds = (VideoWindows(train_items, cfg, True, args.aug, args.windows_per_video)
                    if args.mode == "clip" else VideoBags(train_items, cfg, args.aug, args.windows_per_video))
        workers = args.workers
    validate_count(train_items, "train split")
    validate_count(val_items, "validation split")
    collate_skip_none.bags = args.mode != "clip"
    g = torch.Generator().manual_seed(args.seed)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=workers,
                              collate_fn=collate_skip_none, pin_memory=pin, generator=g,
                              persistent_workers=workers > 0)

    head_params = list(model.lstm.parameters()) + list(model.classifier.parameters())
    groups = [{"params": head_params, "lr": args.lr_head}]
    if not args.freeze_backbone:
        groups.append({"params": [p for p in model.backbone.parameters() if p.requires_grad],
                       "lr": args.lr_backbone})
    optimizer = torch.optim.AdamW(groups, weight_decay=args.weight_decay)
    scheduler = (torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
                 if args.scheduler == "cosine" else None)
    counts = Counter(i["label"] for i in train_items)
    if args.class_weight == "auto":
        w = torch.tensor([len(train_items) / (2 * counts[c]) for c in (0, 1)], dtype=torch.float32)
        print(f"클래스 가중치: normal {w[0]:.3f}, violence {w[1]:.3f}")
    else:
        w = None
    class_w = w.to(device) if w is not None else None
    criterion = nn.CrossEntropyLoss(weight=class_w)
    use_amp = args.amp and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    # 3) 학습 루프
    key, sign = SELECT[args.select_metric]
    best, best_epoch, history = -math.inf, 0, []
    for epoch in range(1, args.epochs + 1):
        t0 = time.perf_counter()
        tr = run_train_epoch(model, train_loader, device, criterion, optimizer, epoch=epoch,
                             total_epochs=args.epochs, scaler=scaler, use_amp=use_amp,
                             show_progress=not args.freeze_backbone, cfg=cfg, class_w=class_w)
        sync_if_cuda(device)
        train_seconds = time.perf_counter() - t0
        y, p, _, vloss = predict_videos(model, val_items, cfg, device, va_feats,
                                        show_progress=not args.freeze_backbone)
        sync_if_cuda(device)
        val_seconds = time.perf_counter() - t0 - train_seconds
        va = binary_metrics(y, p, 0.5)
        va["loss"] = vloss
        # 이 Epoch의 val 확률로 threshold를 골랐을 때의 성능 (학습 끝의 threshold 선택과 같은 규칙).
        # 최종 배포 threshold가 0.5가 아니므로 @0.5만 보면 실제 성능을 과소/과대평가할 수 있음.
        va_thr = None
        if len(y) and args.threshold_mode != "fixed":
            va_thr = binary_metrics(y, p, choose_threshold(y, p, args.threshold_mode, args.target_recall))
            va_thr["loss"] = vloss
        if scheduler:
            scheduler.step()
        row = {"epoch": epoch, "lr_head": optimizer.param_groups[0]["lr"],
               **{f"train_{k}": v for k, v in tr.items() if not isinstance(v, list)},
               **{f"val_{k}": v for k, v in va.items() if not isinstance(v, list)},
               "val_n_videos": int(len(y)),
               **({f"valthr_{k}": va_thr[k] for k in ("threshold", "accuracy", "precision_violence",
                                                        "recall_violence", "f1_violence", "f1_macro")}
                  if va_thr is not None else {}),
               "train_seconds": round(train_seconds, 2),
               "val_seconds": round(val_seconds, 2),
               "seconds": round(train_seconds + val_seconds, 2)}
        score = sign * va[key]
        improved = not math.isnan(score) and score > best + args.min_delta
        row["is_best"] = int(improved)
        history.append(row)
        print(f"[Epoch 진행 확인] {epoch}/{args.epochs} | 정상 학습 {'클립' if args.mode == 'clip' else '영상(bag)'} "
              f"{tr['n_seen']}/{len(train_ds)} | 제외 클립 {tr['skipped_clips']}")
        print(f"Epoch {epoch:02d}/{args.epochs} | train loss={tr['loss']:.4f} F1={tr['f1_violence']:.3f} | "
              f"val loss={vloss:.4f} AP={va['pr_auc_ap']:.3f} AUC={va['roc_auc']:.3f} "
              f"F1@0.5={va['f1_violence']:.3f} Recall={va['recall_violence']:.3f} | "
              f"학습 {train_seconds:.1f}s + 검증 {val_seconds:.1f}s = {row['seconds']}s")
        print(f"  [Validation] 영상 {len(y)}개 | lr_head={row['lr_head']:.2e} | "
              f"선택 기준 val {key}={va[key]:.4f}" + ("  ★ 최고 갱신" if improved else
                                                     f"  (최고 {sign * best:.4f} @ epoch {best_epoch})"))
        print(format_epoch_table(tr, va, va_thr), flush=True)
        state = {"state_dict": model.state_dict(), "config": cfg, "epoch": epoch, "val_metrics": va}
        if improved:
            best, best_epoch = score, epoch
            torch.save(state, out / "best.pt")
            print(f"  -> 최고 모델 저장 best.pt (val {key}={va[key]:.4f})")
        # 조기 종료 없음: 매 Epoch 마지막 모델을 last.pt로 덮어써 둠 (중단돼도 이어서 확인 가능)
        torch.save(state, out / "last.pt")
        save_csv(out / "history.csv", list(history[0].keys()), [list(r.values()) for r in history])

    if not (out / "best.pt").exists():
        # val 지표가 계속 nan이면(예: val에 한 클래스만 있음) best가 없으므로 마지막 모델 사용
        print(f"!! 경고: val {key}가 계산되지 않아 best.pt가 없습니다. last.pt를 best.pt로 사용합니다.")
        shutil.copyfile(out / "last.pt", out / "best.pt")
        best_epoch = args.epochs

    # 4) best 모델로 val threshold 선택 -> 체크포인트에 저장
    ckpt = torch.load(out / "best.pt", map_location="cpu", weights_only=True)
    model.load_state_dict(ckpt["state_dict"])
    y, p, kept, vloss = predict_videos(model, val_items, cfg, device, va_feats, show_progress=False)
    thr = choose_threshold(y, p, args.threshold_mode, args.target_recall)
    cfg["threshold"] = thr
    va = binary_metrics(y, p, thr)
    va["loss"] = vloss
    ckpt.update({"config": cfg, "val_metrics": va})
    torch.save(ckpt, out / "best.pt")
    save_csv(out / "val_predictions.csv", ["path", "true", "prob_violence", f"pred@{thr:.3f}"],
             [[str(it["path"]), CLASSES[t], f"{q:.6f}", CLASSES[int(q >= thr)]]
              for it, t, q in zip(kept, y, p)])
    (out / "val_metrics.json").write_text(json.dumps(va, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"학습 완료 | best epoch={best_epoch} | val AP={va['pr_auc_ap']:.4f} | "
          f"threshold({args.threshold_mode})={thr:.3f} -> val F1={va['f1_violence']:.4f} "
          f"Recall={va['recall_violence']:.4f} | {out / 'best.pt'}")
    if len(val_items) < 60:
        print(f"참고: val 영상이 {len(val_items)}개뿐이라 threshold/best epoch가 흔들릴 수 있습니다. "
              "시드를 바꿔 여러 번 돌려 평균을 보세요.")
    print("Test 평가는 별도 evaluate 명령을 실행하세요.")


# --------------------------------------------------------------------------- 평가
def load_checkpoint(path: Path):
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    cfg = ckpt.get("config", {})
    if cfg.get("version") != CKPT_VERSION:
        raise ValueError("v1 체크포인트입니다. v1은 영상 전체 균등 샘플링이라 v2 평가 방식과 맞지 않으니 "
                         "v2로 다시 학습하세요.")
    model = build_model(cfg, pretrained=False)
    model.load_state_dict(ckpt["state_dict"])
    return model.eval(), cfg, ckpt


def items_from_split_csv(split_csv: Path, which: str) -> list[dict]:
    if not split_csv.exists():
        raise FileNotFoundError(f"split.csv가 없습니다: {split_csv} (--split-csv로 지정)")
    with split_csv.open(newline="", encoding="utf-8-sig") as f:
        rows = [r for r in csv.DictReader(f) if r["split"] == which]
    return [{"path": Path(r["video_path"]), "label": LABELS[r["label"]]} for r in rows]


def evaluate_cmd(args):
    """영상별: 순차 디코딩 -> 프레임 특징 -> 슬라이딩 윈도우 LSTM -> 확률 집계.
    디코딩+전처리 시간과 모델 시간을 따로 기록. 실제 Pi4 실시간 성능은 export 후
    violence_detection/04_benchmark.py(onnxruntime)로 따로 측정해야 한다."""
    device = pick_device(args.device)
    model, cfg, ckpt = load_checkpoint(args.checkpoint)
    model.to(device)
    if args.split in ("val", "train_fit"):
        split_csv = args.split_csv or args.checkpoint.parent / "split.csv"
        samples = items_from_split_csv(split_csv, "val" if args.split == "val" else "train")
    else:
        samples = collect_videos(args.data_dir, args.split)
        if args.split == "train":
            print("참고: --split train은 현재 dataset/train의 모든 영상입니다. "
                  "--auto-split으로 학습한 모델이면 이 폴더에 Validation도 포함됩니다. "
                  "실제 학습에 사용한 영상만 평가하려면 --split train_fit을 사용하세요.")
    validate_count(samples, args.split)
    if args.aggregate:
        cfg["aggregate"] = args.aggregate
    thr = cfg["threshold"] if args.threshold is None else args.threshold
    print(f"Evaluating {len(samples)} videos on {device} from {args.split} | threshold={thr:.3f} "
          f"| 모드={cfg.get('mode', 'clip')} | 집계={cfg['aggregate']} | T={cfg['frames']} @ {cfg['sample_fps']}fps")

    S, T = cfg["image_size"], cfg["frames"]
    with torch.inference_mode():  # 예열
        for _ in range(args.warmup):
            model.head(model.backbone_features(torch.zeros(T, 3, S, S, device=device)).unsqueeze(0))
        sync_if_cuda(device)

    ys, probs, records, bad = [], [], [], []
    t_decode = t_bb = t_head = 0.0
    n_frames = n_windows = 0
    with torch.inference_mode():
        for i, it in enumerate(samples, 1):
            print(f"\r[평가] 전체 {len(samples)}개 영상 중 {i}번째", end="", flush=True)
            t0 = time.perf_counter()
            try:
                frames = list(iter_sampled_frames(it["path"], cfg["sample_fps"], S, cfg["resize"]))
            except VideoError as e:
                frames, err = [], str(e)
            else:
                err = "프레임 없음"
            if not frames:
                bad.append([str(it["path"]), CLASSES[it["label"]], err])
                continue
            t1 = time.perf_counter()
            feats = []
            for k in range(0, len(frames), 64):
                x = torch.from_numpy(np.stack(frames[k:k + 64])).to(device)
                feats.append(model.backbone_features(model.normalize(x)).float().cpu().numpy())
            feats = np.concatenate(feats)
            sync_if_cuda(device)
            t2 = time.perf_counter()
            logits = score_feature_seq(model, feats, cfg, device)
            sync_if_cuda(device)
            t3 = time.perf_counter()
            wp = torch.softmax(logits, 1)[:, 1].numpy()
            prob = aggregate_cfg(wp, cfg)
            t_decode += t1 - t0
            t_bb += t2 - t1
            t_head += t3 - t2
            n_frames += len(frames)
            n_windows += len(wp)
            ys.append(it["label"])
            probs.append(prob)
            records.append([str(it["path"]), CLASSES[it["label"]], CLASSES[int(prob >= thr)],
                            f"{prob:.6f}", f"{wp.max():.6f}", len(frames), len(wp)])
    print()
    if bad:
        print(f"!! 읽을 수 없는 영상 {len(bad)}개 제외")
    res = binary_metrics(ys, probs, thr)
    res.update({
        "split": args.split, "n_videos": len(ys), "n_skipped": len(bad),
        "frames_per_window": T, "sample_fps": cfg["sample_fps"], "aggregate": cfg["aggregate"],
        "mode": cfg.get("mode", "clip"), "mil_topk": cfg.get("mil_topk"),
        "backbone_ms_per_frame": 1000 * t_bb / max(1, n_frames),
        "head_ms_per_window": 1000 * t_head / max(1, n_windows),
        "decode_ms_per_sampled_frame": 1000 * t_decode / max(1, n_frames),
        "model_fps_frames": n_frames / max(1e-9, t_bb + t_head),
        "device": str(device),
        "timing_note": "PyTorch 기준 처리량. Pi4 실측은 export 후 onnxruntime(04_benchmark.py)로 측정.",
    })
    args.output_dir.mkdir(parents=True, exist_ok=True)
    out_json = args.output_dir / f"{args.split}_metrics.json"
    out_csv = args.output_dir / f"{args.split}_predictions.csv"
    out_json.write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
    save_csv(out_csv, ["path", "true", "pred", "prob_violence", "max_window_prob", "n_frames", "n_windows"],
             records)
    if bad:
        save_csv(args.output_dir / f"bad_videos_{args.split}.csv", ["path", "label", "reason"], bad)
    print(json.dumps(res, indent=2, ensure_ascii=False))
    print(f"Saved: {out_json}\nSaved: {out_csv}")


# --------------------------------------------------------------------------- ONNX 내보내기
class _BackboneOnnx(nn.Module):
    def __init__(self, m):
        super().__init__()
        self.m = m

    def forward(self, image):  # 정규화된 [1,3,S,S] -> [1,1024]
        return self.m.backbone_features(image)


class _HeadOnnx(nn.Module):
    def __init__(self, m):
        super().__init__()
        self.m = m

    def forward(self, seq):  # [1,T,1024] -> [1] 폭력 확률
        return torch.softmax(self.m.head(seq), dim=1)[:, 1]


def export_cmd(args):
    model, cfg, _ = load_checkpoint(args.checkpoint)
    S, T = cfg["image_size"], cfg["frames"]
    out = args.out_dir
    out.mkdir(parents=True, exist_ok=True)
    kw = dict(opset_version=17)
    # 래퍼는 기본 training=True라, export가 끝나며 모드를 되돌릴 때 Dropout이 켜지는 것을 막는다.
    bb_m, hd_m = _BackboneOnnx(model).eval(), _HeadOnnx(model).eval()
    try:
        torch.onnx.export(bb_m, torch.randn(1, 3, S, S), str(out / "backbone_fp32.onnx"),
                          input_names=["image"], output_names=["feat"], dynamo=False, **kw)
        torch.onnx.export(hd_m, torch.randn(1, T, FEAT_DIM), str(out / "head_lstm.onnx"),
                          input_names=["seq"], output_names=["prob"], dynamo=False, **kw)
    except TypeError:  # 오래된 torch에는 dynamo 인자가 없음
        torch.onnx.export(bb_m, torch.randn(1, 3, S, S), str(out / "backbone_fp32.onnx"),
                          input_names=["image"], output_names=["feat"], **kw)
        torch.onnx.export(hd_m, torch.randn(1, T, FEAT_DIM), str(out / "head_lstm.onnx"),
                          input_names=["seq"], output_names=["prob"], **kw)
    conf = {"size": S, "T": T, "target_fps": cfg["sample_fps"], "threshold": cfg["threshold"],
            "head": "lstm", "width": "1.0", "resize": cfg["resize"], "pooling": cfg["pooling"],
            "aggregate": cfg["aggregate"], "mode": cfg.get("mode", "clip"),
            "mil_topk": cfg.get("mil_topk", 3), "eval_stride": cfg["eval_stride"],
            "source_checkpoint": str(args.checkpoint)}
    (out / "config.json").write_text(json.dumps(conf, indent=2, ensure_ascii=False), encoding="utf-8")
    try:  # 수치 일치 확인
        import onnxruntime as ort
        x = np.random.randn(1, 3, S, S).astype(np.float32)
        s = np.random.randn(1, T, FEAT_DIM).astype(np.float32)
        bb = ort.InferenceSession(str(out / "backbone_fp32.onnx"), providers=["CPUExecutionProvider"])
        hd = ort.InferenceSession(str(out / "head_lstm.onnx"), providers=["CPUExecutionProvider"])
        model.eval()
        with torch.inference_mode():
            ref_f = _BackboneOnnx(model)(torch.from_numpy(x)).numpy()
            ref_p = _HeadOnnx(model)(torch.from_numpy(s)).numpy()
        df = float(np.abs(bb.run(None, {"image": x})[0] - ref_f).max())
        dp = float(np.abs(hd.run(None, {"seq": s})[0] - ref_p).max())
        print(f"ONNX 확인: backbone 최대 오차 {df:.2e}, head 최대 오차 {dp:.2e}")
    except ImportError:
        print("onnxruntime이 없어 수치 확인을 건너뜁니다.")
    if cfg["resize"] == "letterbox":
        print("주의: 이 모델은 letterbox 전처리로 학습했습니다. violence_detection/04_benchmark.py의 "
              "preprocess는 단순 resize(stretch)이므로, Pi 추론 코드도 letterbox로 맞추거나 "
              "--resize stretch로 다시 학습하세요.")
    for f in sorted(out.iterdir()):
        print(f"{f.name:22s} {f.stat().st_size / 1e6:7.2f} MB")


# --------------------------------------------------------------------------- CLI
def main():
    parser = argparse.ArgumentParser(description="ShuffleNetV2 + LSTM 영상 이진분류 (v2)")
    sub = parser.add_subparsers(dest="command", required=True)
    dev = dict(choices=["auto", "cpu", "cuda", "mps"], default="auto")

    t = sub.add_parser("train", help="기본: dataset/train으로 학습, dataset/val로 고정 검증")
    t.add_argument("--data-dir", type=Path, default=Path("dataset"))
    t.add_argument("--output-dir", type=Path, default=Path("runs/shufflenetv2_lstm"))
    t.add_argument("--group-mode", choices=["auto", "csv", "none"], default="auto",
                   help="auto: 파일명에서 cam1/cam2 등을 지워 같은 장면을 묶음(기본). none은 누출 위험")
    t.add_argument("--groups-csv", type=Path, default=None,
                   help="relative_path,group_id CSV. 지정하면 group-mode=csv")
    t.add_argument("--val-ratio", type=float, default=0.2,
                   help="--auto-split 모드에서만 사용. 기본 폴더 모드에서는 무시")
    t.add_argument("--auto-split", action="store_true",
                   help="이전처럼 dataset/train을 Train/Val로 자동 분할 (기본: 사용 안 함)")
    t.add_argument("--check-exact-duplicates", action="store_true",
                   help="폴더 모드에서 Train/Val 간 SHA-256 완전 동일 AVI 검사 (유사 영상은 감지 못함)")
    t.add_argument("--split-csv", type=Path, default=None,
                   help="기존 split.csv를 읽어 train/val 구성 재사용 (폴더 모드 대신 사용)")
    t.add_argument("--frames", type=int, default=12, help="윈도우 길이 T (프레임 수)")
    t.add_argument("--sample-fps", type=float, default=10.0,
                   help="프레임 추출 간격(초당 장수). 기본 10 -> 12장 = 1.2초 윈도우")
    t.add_argument("--image-size", type=int, default=224)
    t.add_argument("--resize", choices=["letterbox", "stretch"], default="letterbox",
                   help="stretch는 기존 04_benchmark.py 전처리와 동일")
    t.add_argument("--batch-size", type=int, default=None, help="기본: end-to-end 2, freeze 16")
    t.add_argument("--epochs", type=int, default=100, help="학습 Epoch 수 (조기 종료 없이 끝까지 학습)")
    t.add_argument("--patience", type=int, default=None, help=argparse.SUPPRESS)  # 예전 명령 호환용, 무시됨
    t.add_argument("--min-delta", type=float, default=1e-3)
    t.add_argument("--select-metric", choices=list(SELECT), default="ap",
                   help="best.pt 선택 기준. ap=PR-AUC(기본, threshold 무관이라 작은 val에서 안정적)")
    t.add_argument("--threshold-mode", choices=["f1", "recall", "fixed"], default="f1")
    t.add_argument("--target-recall", type=float, default=0.9, help="threshold-mode recall일 때 목표")
    t.add_argument("--mode", choices=["clip", "tsn", "mil"], default="clip",
                   help="clip=윈도우 단위(기존) / tsn=구간 샘플링+평균 합의 / mil=윈도우 bag+top-k 풀링")
    t.add_argument("--num-segments", type=int, default=3, help="TSN 구간 수 K (영상당 윈도우 K개)")
    t.add_argument("--mil-topk", type=int, default=2,
                   help="MIL: 상위 k개 윈도우 점수 평균 (1이면 max pooling). 평가 집계 topk에도 사용")
    t.add_argument("--mil-bag-size", type=int, default=0,
                   help="MIL: 영상당 최대 윈도우 수 (0=전부. end-to-end면 8 정도 권장)")
    t.add_argument("--aggregate", choices=["mean", "max", "topk"], default=None,
                   help="영상 판정 = 윈도우 확률 평균/최대/상위k평균 (기본: clip·tsn=mean, mil=topk)")
    t.add_argument("--eval-stride", type=int, default=None, help="평가 슬라이딩 윈도우 간격(기본 T/2)")
    t.add_argument("--windows-per-video", type=int, default=1, help="Epoch마다 영상당 학습 윈도우 수")
    t.add_argument("--hidden", type=int, default=128)
    t.add_argument("--layers", type=int, default=1)
    t.add_argument("--dropout", type=float, default=0.3)
    t.add_argument("--pooling", choices=["last", "mean"], default="last", help="LSTM 출력 마지막 시점/시간 평균")
    t.add_argument("--lr-head", type=float, default=1e-3)
    t.add_argument("--lr-backbone", type=float, default=1e-5)
    t.add_argument("--weight-decay", type=float, default=1e-4)
    t.add_argument("--scheduler", choices=["cosine", "none"], default="cosine")
    t.add_argument("--class-weight", choices=["auto", "none"], default="auto")
    t.add_argument("--aug", choices=["none", "basic", "strong"], default="strong",
                   help="basic=좌우반전, strong=반전+밝기/대비+크롭 (클립 전체 동일 적용)")
    t.add_argument("--freeze-backbone", action="store_true",
                   help="backbone 고정 + 특징 캐시 후 LSTM만 학습 (데이터가 적으면 권장)")
    t.add_argument("--bn-mode", choices=["frozen", "train"], default="frozen",
                   help="backbone 학습 시 BatchNorm 통계 고정(기본) 여부")
    t.add_argument("--init-checkpoint", type=Path, default=None,
                   help="2단계 파인튜닝: 1단계(--freeze-backbone) best.pt에서 backbone+LSTM 가중치를 불러와 시작")
    t.add_argument("--init-strict", action="store_true",
                   help="--init-checkpoint와 전처리 설정(frames, sample-fps, image-size, resize 등)이 다르면 중단")
    t.add_argument("--cache-dir", type=Path, default=None, help="특징 캐시 위치 (기본 output-dir/feature_cache)")
    t.add_argument("--no-pretrained", action="store_true", help="사전학습 가중치 없이 (비교/테스트용)")
    t.add_argument("--amp", action="store_true", help="CUDA 혼합정밀도 (GPU 메모리 절약)")
    t.add_argument("--workers", type=int, default=0, help="DataLoader 워커 (end-to-end에서 2~4 권장)")
    t.add_argument("--device", **dev)
    t.add_argument("--seed", type=int, default=42)

    e = sub.add_parser("evaluate", help="학습 완료 후 평가 + 속도")
    e.add_argument("--data-dir", type=Path, default=Path("dataset"))
    e.add_argument("--checkpoint", type=Path, default=Path("runs/shufflenetv2_lstm/best.pt"))
    e.add_argument("--output-dir", type=Path, default=Path("runs/shufflenetv2_lstm"))
    e.add_argument("--split", choices=["test", "val", "train_fit", "train"], default="test",
                   help="val/train_fit은 학습 때 생성된 split.csv 목록 사용 (폴더 모드에도 해당)")
    e.add_argument("--split-csv", type=Path, default=None)
    e.add_argument("--threshold", type=float, default=None, help="기본: 체크포인트에 저장된 val threshold")
    e.add_argument("--aggregate", choices=["mean", "max", "topk"], default=None)
    e.add_argument("--warmup", type=int, default=3)
    e.add_argument("--device", **dev)

    x = sub.add_parser("export", help="Pi4용 ONNX(backbone/head) + config.json")
    x.add_argument("--checkpoint", type=Path, default=Path("runs/shufflenetv2_lstm/best.pt"))
    x.add_argument("--out-dir", type=Path, default=Path("models_v2"))

    args = parser.parse_args()
    if args.command == "train":
        if (args.frames < 2 or args.image_size < 32 or args.epochs < 1
                or args.sample_fps <= 0 or args.windows_per_video < 1):
            parser.error("frames>=2, image-size>=32, epochs>=1, sample-fps>0, "
                         "windows-per-video>=1 이어야 합니다.")
        if args.num_segments < 1 or args.mil_topk < 1 or args.mil_bag_size < 0:
            parser.error("num-segments>=1, mil-topk>=1, mil-bag-size>=0 이어야 합니다.")
        if args.aggregate is None:
            args.aggregate = "topk" if args.mode == "mil" else "mean"
        if args.mode != "clip" and args.windows_per_video != 1:
            print(f"참고: {args.mode} 모드에서 --windows-per-video는 Epoch당 영상 반복 횟수입니다.")
        if args.patience is not None:
            print(f"참고: 이 버전은 조기 종료가 없어 --patience {args.patience}는 무시합니다. "
                  f"{args.epochs} Epoch를 끝까지 학습합니다.")
        train_cmd(args)
    elif args.command == "evaluate":
        evaluate_cmd(args)
    else:
        export_cmd(args)


if __name__ == "__main__":
    main()
