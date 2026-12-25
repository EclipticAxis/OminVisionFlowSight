r"""Clean-room pedestrian ReID training (fixed-epoch SGD, last.pt only) and cache re-embedding.

Track B L1 module. Top-level imports are stdlib + numpy ONLY (torch/torchvision/cv2 are
imported lazily inside functions), so importing this module never pulls heavy runtime
dependencies into tracker/test processes.

Hard contract (Track B protocol `mot-trackb-system-sota-protocol.md`):
- SGD training uses fixed hyperparameters and fixed epoch count recorded in a
  pre-written training manifest (`open('x')`). It NEVER runs tracking/TrackEval and
  NEVER selects checkpoints by metrics: ONLY `last.pt` is written (no `best.pt`).
- Person GT parsing follows MOT convention: `class == 1` and `conf > 0` (excludes
  `conf == 0` ignore/distractor GT rows) and optional minimum visibility.
- Identity keys are namespaced by sequence (`"<seq_name>#<gt_id>"`) so identical
  numeric GT IDs across sequences never collide into one ReID class.
- Re-embedding writes to a NEW cache directory (exclusive creation; refuses existing
  paths; forbidden to touch `train_blind*` or `_sealed*`). Boxes (`xyxy`, `conf`),
  `feat_p3`, and `gmc` are preserved unchanged from the source cache; only `feat_reid`
  is replaced with L2-normalized embeddings from the trained `last.pt` backbone.
- Frame image lookup maps 1-based integer frame number to the file's integer stem
  (supports both MOT 6-digit `000001.jpg` and DanceTrack 8-digit `00000001.jpg`), and
  decoding is Windows Unicode-path safe (`np.fromfile` + `cv2.imdecode`, never raw
  `cv2.imread` on non-ASCII paths such as `G:\基准测试\...`).
"""

from __future__ import annotations

import hashlib
import json
import math
import os
from datetime import datetime, timezone
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np


@dataclass
class ReIDSample:
    seq_name: str
    frame: int  # 1-based frame number
    gt_id: int
    x1: float
    y1: float
    w: float
    h: float
    class_idx: int


def sha256_file(path: Path | str) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for b in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(b)
    return h.hexdigest().upper()


def _resolve_seq_frame_paths(seq_dir: Path | str) -> dict[int, Path]:
    """Build 1-based integer frame -> image Path map once per sequence directory.

    Keys are ``int(p.stem)`` so both 6-digit MOT frames and 8-digit DanceTrack frames
    (as well as any consistent zero-padding) resolve without per-crop filesystem probes.
    Duplicate integer stems (e.g. ``1.jpg`` alongside ``000001.jpg``) are refused.
    """
    seq_dir = Path(seq_dir)
    if not seq_dir.is_dir():
        raise FileNotFoundError(f"缺少图像目录: {seq_dir}")
    out: dict[int, Path] = {}
    for p in seq_dir.iterdir():
        if not p.is_file() or p.suffix.lower() not in (".jpg", ".jpeg", ".png"):
            continue
        if not p.stem.isdigit():
            continue
        num = int(p.stem)
        if num in out:
            raise ValueError(f"图像帧号数字主干冲突: {out[num].name} vs {p.name}")
        out[num] = p
    if not out:
        raise FileNotFoundError(f"图像目录内无数字命名帧: {seq_dir}")
    return out


def _read_bgr_unicode(img_path: Path) -> np.ndarray:
    """Unicode-safe BGR decode on Windows (cv2.imread returns None on non-ASCII paths)."""
    import cv2

    buf = np.fromfile(str(img_path), dtype=np.uint8)
    if buf.size == 0:
        raise FileNotFoundError(f"图像文件为空或不可读: {img_path}")
    bgr = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    if bgr is None:
        raise RuntimeError(f"图像解码失败: {img_path}")
    return bgr


def parse_gt_person_boxes(
    gt_path: Path | str,
    *,
    min_visibility: float = 0.2,
) -> dict[int, list[tuple[int, float, float, float, float]]]:
    """Parse MOT `gt.txt` into `{frame: [(gt_id, x, y, w, h), ...]}` for class==1 & conf>0."""
    gt_path = Path(gt_path)
    out: dict[int, list[tuple[int, float, float, float, float]]] = {}
    if not gt_path.is_file():
        raise FileNotFoundError(f"GT 文件不存在: {gt_path}")
    with gt_path.open("r", encoding="utf-8", errors="strict") as f:
        for lineno, raw in enumerate(f, start=1):
            line = raw.strip()
            if not line:
                continue
            parts = [p.strip() for p in line.split(",")]
            if len(parts) < 6:
                raise ValueError(f"{gt_path}:{lineno}: GT 列数不足: {line!r}")
            frame = int(float(parts[0]))
            gid = int(float(parts[1]))
            x, y, w, h = (float(parts[2]), float(parts[3]), float(parts[4]), float(parts[5]))
            conf = float(parts[6]) if len(parts) >= 7 and parts[6] != "" else 1.0
            cls = int(float(parts[7])) if len(parts) >= 8 and parts[7] != "" else 1
            vis = float(parts[8]) if len(parts) >= 9 and parts[8] != "" else 1.0
            if frame < 1:
                raise ValueError(f"{gt_path}:{lineno}: 帧号必须 >= 1")
            if cls != 1 or conf <= 0.0:
                continue
            if vis < float(min_visibility):
                continue
            if w < 2.0 or h < 2.0:
                continue
            out.setdefault(frame, []).append((gid, x, y, w, h))
    for k in out:
        out[k].sort(key=lambda t: t[0])
    return out


def collect_tracklet_samples(
    seq_gt_paths: dict[str, Path | str],
    *,
    min_track_frames: int = 4,
    max_crops_per_identity: int = 3000,
    min_visibility: float = 0.2,
    seed: int = 0,
) -> tuple[list[ReIDSample], dict[str, Any]]:
    """Build namespaced, deterministic tracklet samples for ReID SGD training.

    Identity namespace is `f"{seq_name}#{gt_id}"`, mapped to contiguous class indices
    `0..num_classes-1` in sorted order (deterministic). Identities with fewer than
    `min_track_frames` distinct matched frames are excluded. Oversized identities are
    deterministically subsampled with a seeded local Generator (never metric-based).
    """
    if min_track_frames < 1 or max_crops_per_identity < min_track_frames:
        raise ValueError("min_track_frames / max_crops_per_identity 参数不合法")

    rng = np.random.default_rng(int(seed))
    per_class: dict[str, list[tuple[str, int, int, float, float, float, float]]] = {}
    seq_frame_coverage: dict[str, int] = {}

    for seq_name in sorted(seq_gt_paths.keys()):
        parsed = parse_gt_person_boxes(seq_gt_paths[seq_name], min_visibility=min_visibility)
        frames_with_gt = 0
        for frame in sorted(parsed.keys()):
            rows = parsed[frame]
            if rows:
                frames_with_gt += 1
            for gid, x, y, w, h in rows:
                key = f"{seq_name}#{int(gid)}"
                per_class.setdefault(key, []).append((seq_name, int(frame), int(gid), x, y, w, h))
        seq_frame_coverage[seq_name] = frames_with_gt

    kept_keys = sorted(
        k for k, rows in per_class.items()
        if len({r[1] for r in rows}) >= int(min_track_frames)
    )
    class_to_idx = {key: idx for idx, key in enumerate(kept_keys)}

    samples: list[ReIDSample] = []
    n_subsampled = 0
    for key in kept_keys:
        rows = per_class[key]
        if len(rows) > int(max_crops_per_identity):
            sel = np.sort(rng.choice(len(rows), size=int(max_crops_per_identity), replace=False))
            rows = [rows[int(i)] for i in sel]
            n_subsampled += 1
        # Keep chronological/frame order deterministic within class
        rows = sorted(rows, key=lambda r: (r[1], r[0]))
        cidx = class_to_idx[key]
        for seq_name, frame, gid, x, y, w, h in rows:
            samples.append(ReIDSample(seq_name, frame, gid, x, y, w, h, cidx))

    stats = {
        "num_classes": len(kept_keys),
        "num_samples": len(samples),
        "num_dropped_short_identities": len(per_class) - len(kept_keys),
        "num_subsampled_classes": n_subsampled,
        "seq_frames_with_person_gt": seq_frame_coverage,
    }
    return samples, stats


def build_pk_batches(
    samples: list[ReIDSample],
    *,
    num_classes_per_batch: int = 32,
    num_instances_per_class: int = 4,
    num_batches: int = 200,
    seed: int = 0,
) -> list[list[int]]:
    """Deterministic PK sampling: returns list of batches of sample indices.

    Each batch contains `num_classes_per_batch` distinct identity classes (chosen from
    classes with at least 2 samples in `samples`), each contributing
    `num_instances_per_class` sample indices (drawn without replacement when class
    has enough instances, otherwise with replacement as standard PK fallback).
    """
    if num_classes_per_batch < 2 or num_instances_per_class < 2 or num_batches < 1:
        raise ValueError("PK 采样参数必须为正且 num_classes/num_instances >= 2")
    by_cls: dict[int, list[int]] = {}
    for idx, s in enumerate(samples):
        by_cls.setdefault(int(s.class_idx), []).append(idx)
    eligible = sorted(c for c, idxs in by_cls.items() if len(idxs) >= 2)
    if len(eligible) < num_classes_per_batch:
        raise ValueError(
            f"可用于 PK 的类别数（样本>=2）为 {len(eligible)}，小于 batch 要求 {num_classes_per_batch}"
        )

    rng = np.random.default_rng(int(seed))
    batches: list[list[int]] = []
    for _ in range(int(num_batches)):
        cls_sel = rng.choice(eligible, size=int(num_classes_per_batch), replace=False)
        batch_idx: list[int] = []
        for c in cls_sel:
            pool = by_cls[int(c)]
            replace = len(pool) < int(num_instances_per_class)
            sel = rng.choice(pool, size=int(num_instances_per_class), replace=replace)
            batch_idx.extend(int(i) for i in sel)
        batches.append(batch_idx)
    return batches


def batch_hard_triplet_loss(embeddings, labels, margin: float = 0.3):
    """Batch-hard triplet loss on L2-normalized embeddings (lazy torch import)."""
    import torch

    emb = embeddings.float()
    labels = labels.view(-1)
    n = emb.shape[0]
    dist = torch.cdist(emb, emb, p=2.0)  # (n, n) Euclidean distance on unit vectors
    same = labels[:, None] == labels[None, :]
    diff = ~same
    eye = torch.eye(n, dtype=torch.bool, device=emb.device)
    pos_mask = same & (~eye)

    losses = []
    for i in range(n):
        if not bool(pos_mask[i].any()):
            continue
        pos_d = dist[i][pos_mask[i]].max()
        neg_d = dist[i][diff[i]].min()
        losses.append(torch.relu(pos_d - neg_d + float(margin)))
    if not losses:
        return (emb * 0.0).sum()
    return torch.stack(losses).mean()


class _FrameCache:
    """Small per-process LRU cache of decoded RGB frames to avoid re-reading JPEGs."""

    def __init__(self, max_items: int = 24):
        self.max_items = max_items
        self.data: dict[str, tuple[int, np.ndarray]] = {}
        self.order: list[str] = []
        self.seq_maps: dict[str, dict[int, Path]] = {}

    def img_path(self, image_root: Path, seq_name: str, frame: int) -> Path:
        root_key = f"{image_root}::{seq_name}"
        fmap = self.seq_maps.get(root_key)
        if fmap is None:
            fmap = _resolve_seq_frame_paths(Path(image_root) / seq_name / "img1")
            self.seq_maps[root_key] = fmap
        img_path = fmap.get(int(frame))
        if img_path is None:
            raise FileNotFoundError(f"帧图像不存在: root={image_root} seq={seq_name} frame={frame}")
        return img_path

    def get_rgb(self, image_root: Path, seq_name: str, frame: int) -> np.ndarray:
        key = f"{seq_name}:{frame}"
        if key in self.data:
            self.order.remove(key)
            self.order.append(key)
            return self.data[key][1]
        import cv2

        img_path = self.img_path(image_root, seq_name, frame)
        bgr = _read_bgr_unicode(img_path)
        rgb = np.ascontiguousarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
        self.data[key] = (len(rgb), rgb)
        self.order.append(key)
        while len(self.order) > self.max_items:
            old = self.order.pop(0)
            self.data.pop(old, None)
        return rgb


def _crop_rgb_clamped(rgb: np.ndarray, x1: float, y1: float, w: float, h: float) -> np.ndarray:
    H, W = rgb.shape[:2]
    ix1 = max(0, min(W - 1, int(round(x1))))
    iy1 = max(0, min(H - 1, int(round(y1))))
    ix2 = max(ix1 + 1, min(W, int(round(x1 + w))))
    iy2 = max(iy1 + 1, min(H, int(round(y1 + h))))
    ix2 = min(ix2, W)
    iy2 = min(iy2, H)
    crop = rgb[iy1:iy2, ix1:ix2]
    if crop.shape[0] < 1 or crop.shape[1] < 1:
        raise ValueError(f"裁剪后为空框: {(x1, y1, w, h)} 图像尺寸 {(H, W)}")
    return np.ascontiguousarray(crop)


def _decode_crop_rgb(item: tuple[Path, float, float, float, float]) -> np.ndarray:
    """Pure decode+RGB-convert+clamp-crop worker (consumes NO Python/torch RNG)."""
    import cv2

    img_path, x1, y1, w, h = item
    bgr = _read_bgr_unicode(img_path)
    rgb = np.ascontiguousarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    return _crop_rgb_clamped(rgb, x1, y1, w, h)


def _build_transforms(torch, transforms_mod, img_hw: tuple[int, int], train: bool):
    mean = [0.485, 0.456, 0.406]
    std = [0.229, 0.224, 0.225]
    if train:
        return transforms_mod.Compose([
            transforms_mod.Resize(img_hw),
            transforms_mod.RandomHorizontalFlip(0.5),
            transforms_mod.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
            transforms_mod.ToTensor(),
            transforms_mod.Normalize(mean=mean, std=std),
            transforms_mod.RandomErasing(p=0.5, scale=(0.02, 0.2)),
        ])
    return transforms_mod.Compose([
        transforms_mod.Resize(img_hw),
        transforms_mod.ToTensor(),
        transforms_mod.Normalize(mean=mean, std=std),
    ])


def train_reid_sgd(
    *,
    seq_image_roots: dict[str, Path | str],
    samples: list[ReIDSample],
    num_classes: int,
    out_dir: Path | str,
    manifest_path: Path | str,
    epochs: int = 30,
    num_classes_per_batch: int = 32,
    num_instances_per_class: int = 4,
    batches_per_epoch: int = 150,
    lr: float = 3e-4,
    weight_decay: float = 5e-4,
    triplet_margin: float = 0.3,
    img_hw: tuple[int, int] = (256, 128),
    pretrained_weights_path: Path | str | None = None,
    device: str = "cuda",
    num_workers: int = 0,
    io_workers: int = 1,
    seed: int = 0,
    allow_random_init_for_smoke: bool = False,
) -> dict[str, Any]:
    """Run fixed-epoch SGD ReID training and write ONLY `last.pt` (no best.pt, no tracking eval).

    `manifest_path` must be an already-written training manifest whose SHA-256 is
    recorded into `last.pt` for provenance pinning. `pretrained_weights_path` must be
    an existing local checkpoint (never auto-downloads); only smoke tests may pass
    `allow_random_init_for_smoke=True` with `pretrained_weights_path=None`.
    `io_workers=1` (default) runs the exact sequential frame-cache loop; `io_workers>1`
    parallelizes pure decode+crop via ordered `ThreadPoolExecutor.map` (workers consume
    no RNG and map preserves input order), so augment RNG order and SGD math are unchanged.
    """
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from torchvision import models, transforms
    from PIL import Image
    from concurrent.futures import ThreadPoolExecutor

    if int(io_workers) < 1:
        raise ValueError(f"io_workers 必须 >= 1: {io_workers}")
    out_dir = Path(out_dir)
    if out_dir.exists():
        raise FileExistsError(f"训练输出目录已存在（拒绝覆盖）: {out_dir}")
    out_dir.mkdir(parents=True, exist_ok=False)
    manifest_path = Path(manifest_path)
    assert manifest_path.is_file(), f"训练 manifest 不存在: {manifest_path}"
    manifest_sha = sha256_file(manifest_path)

    if pretrained_weights_path is not None:
        pretrained_weights_path = Path(pretrained_weights_path)
        if not pretrained_weights_path.is_file():
            raise FileNotFoundError(f"预训练权重不存在（不自动下载）: {pretrained_weights_path}")
    elif not allow_random_init_for_smoke:
        raise ValueError("正式训练必须提供本地 pretrained_weights_path（严禁自动下载）；smoke 测试需显式开关")

    torch.manual_seed(int(seed))
    np.random.seed(int(seed))
    device_t = torch.device(device if torch.cuda.is_available() or device == "cpu" else "cpu")

    # Backbone with penultimate 2048-dim feature (replace fc with Identity)
    backbone = models.resnet50(weights=None)
    backbone.fc = nn.Identity()
    if pretrained_weights_path is not None:
        raw_sd = torch.load(str(pretrained_weights_path), map_location="cpu", weights_only=True)
        # Handle wrapped checkpoint dicts or fc.weight mismatch
        if isinstance(raw_sd, dict) and "state_dict" in raw_sd:
            raw_sd = raw_sd["state_dict"]
        clean_sd = {}
        for k, v in raw_sd.items():
            nk = k[7:] if k.startswith("module.") else k
            if nk in ("fc.weight", "fc.bias"):
                continue  # drop ImageNet 1000-class fc head
            clean_sd[nk] = v
        missing, unexpected = backbone.load_state_dict(clean_sd, strict=False)
        if unexpected:
            raise RuntimeError(f"预训练权重存在意外键: {unexpected[:10]}")
        # Only layer1/2/3/4/bn1/conv1 params are required to be non-missing
        non_fc_missing = [m for m in missing if not m.startswith("fc.")]
        if non_fc_missing:
            raise RuntimeError(f"预训练权重缺失骨干参数: {non_fc_missing[:10]}")

    backbone = backbone.to(device_t)
    cls_head = nn.Linear(2048, int(num_classes)).to(device_t)
    nn.init.normal_(cls_head.weight, std=0.01)
    nn.init.zeros_(cls_head.bias)

    params = list(backbone.parameters()) + list(cls_head.parameters())
    opt = torch.optim.AdamW(params, lr=float(lr), weight_decay=float(weight_decay))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=int(epochs))
    scaler = torch.amp.GradScaler("cuda") if device_t.type == "cuda" else None

    tf_train = _build_transforms(torch, transforms, img_hw, train=True)
    ce_loss_fn = nn.CrossEntropyLoss()
    frame_cache = _FrameCache(max_items=32)

    image_roots = {k: Path(v) for k, v in seq_image_roots.items()}
    for s in samples:
        if s.seq_name not in image_roots:
            raise ValueError(f"样本序列 {s.seq_name} 不在 seq_image_roots 中")

    log_path = out_dir / "train_loss_log.jsonl"
    t_start = __import__("time").time()
    global_step = 0
    pool = ThreadPoolExecutor(max_workers=int(io_workers)) if int(io_workers) > 1 else None
    seq_fmaps: dict[str, dict[int, Path]] = {}
    if pool is not None:
        for seq_name in sorted({s.seq_name for s in samples}):
            seq_fmaps[seq_name] = _resolve_seq_frame_paths(image_roots[seq_name] / seq_name / "img1")
        # Fail fast before any GPU step if any sample frame image is missing
        for s in samples:
            if seq_fmaps[s.seq_name].get(int(s.frame)) is None:
                raise FileNotFoundError(f"训练样本帧图像缺失: seq={s.seq_name} frame={s.frame} root={image_roots[s.seq_name]}")
    try:
        for epoch in range(1, int(epochs) + 1):
            backbone.train()
            cls_head.train()
            pk = build_pk_batches(
                samples,
                num_classes_per_batch=int(num_classes_per_batch),
                num_instances_per_class=int(num_instances_per_class),
                num_batches=int(batches_per_epoch),
                seed=int(seed) + epoch * 1009,
            )
            ep_ce = []
            ep_tri = []
            for batch_idxs in pk:
                imgs = []
                labels = []
                if pool is None:
                    for idx in batch_idxs:
                        s = samples[idx]
                        rgb = frame_cache.get_rgb(image_roots[s.seq_name], s.seq_name, s.frame)
                        crop = _crop_rgb_clamped(rgb, s.x1, s.y1, s.w, s.h)
                        pil = Image.fromarray(crop, mode="RGB")
                        imgs.append(tf_train(pil))
                        labels.append(int(s.class_idx))
                else:
                    work_items = []
                    for idx in batch_idxs:
                        s = samples[idx]
                        p = seq_fmaps[s.seq_name][int(s.frame)]
                        work_items.append((p, s.x1, s.y1, s.w, s.h))
                        labels.append(int(s.class_idx))
                    crops = list(pool.map(_decode_crop_rgb, work_items))
                    for crop in crops:
                        imgs.append(tf_train(Image.fromarray(crop, mode="RGB")))
                x = torch.stack(imgs, dim=0).to(device_t, non_blocking=True)
                y = torch.tensor(labels, dtype=torch.long, device=device_t)

                opt.zero_grad(set_to_none=True)
                if device_t.type == "cuda":
                    with torch.amp.autocast("cuda"):
                        f = backbone(x)
                        logits = cls_head(f)
                        ce = ce_loss_fn(logits, y)
                        fn = F.normalize(f.float(), p=2, dim=1)
                        tri = batch_hard_triplet_loss(fn, y, margin=float(triplet_margin))
                        loss = ce + tri
                    scaler.scale(loss).backward()
                    scaler.step(opt)
                    scaler.update()
                else:
                    f = backbone(x)
                    logits = cls_head(f)
                    ce = ce_loss_fn(logits, y)
                    fn = F.normalize(f, p=2, dim=1)
                    tri = batch_hard_triplet_loss(fn, y, margin=float(triplet_margin))
                    loss = ce + tri
                    loss.backward()
                    opt.step()
                sched.step()
                global_step += 1
                ep_ce.append(float(ce.detach().cpu().item()))
                ep_tri.append(float(tri.detach().cpu().item()))

            rec = {
                "epoch": epoch,
                "lr_end": float(opt.param_groups[0]["lr"]),
                "train_ce_mean": float(np.mean(ep_ce)),
                "train_triplet_mean": float(np.mean(ep_tri)),
                "elapsed_sec": round(__import__("time").time() - t_start, 2),
            }
            with log_path.open("a", encoding="utf-8", newline="\n") as lf:
                lf.write(json.dumps(rec, ensure_ascii=False) + "\n")
    finally:
        if pool is not None:
            pool.shutdown(wait=True)

    # Save ONLY final fixed-epoch last.pt (no best.pt anywhere)
    last_path = out_dir / "last.pt"
    tmp_path = out_dir / "last.pt.tmp"
    payload = {
        "record_type": "track_b_reid_last_checkpoint",
        "epoch": int(epochs),
        "feat_dim": 2048,
        "backbone_state_dict": backbone.state_dict(),
        "manifest_sha256": manifest_sha,
        "pretrained_weights_sha256": sha256_file(pretrained_weights_path) if pretrained_weights_path else None,
        "img_hw": list(img_hw),
        "num_classes": int(num_classes),
        "io_workers": int(io_workers),
    }
    torch.save(payload, str(tmp_path))
    os.replace(tmp_path, last_path)
    assert not (out_dir / "best.pt").exists(), "严禁产生 best.pt"
    return {
        "last_pt_path": str(last_path),
        "last_pt_sha256": sha256_file(last_path),
        "manifest_sha256": manifest_sha,
        "epochs_completed": int(epochs),
        "global_steps": global_step,
        "loss_log_path": str(log_path),
    }


def extract_reid_into_new_cache(
    *,
    src_cache_dir: Path | str,
    out_cache_dir: Path | str,
    image_root: Path | str,
    checkpoint_path: Path | str,
    seq_names: list[str],
    batch_size: int = 128,
    device: str = "cuda",
) -> dict[str, Any]:
    """Extract L2-normalized ReID features with a trained `last.pt` into a NEW cache dir.

    Preserves `xyxy`, `conf`, `frame_offsets`, `feat_p3`, and `gmc` values unchanged
    (verified post-write); replaces ONLY `feat_reid`. Never touches existing output
    directories and rejects any path containing `train_blind` or `_sealed`.
    """
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    import cv2
    from torchvision import models

    from benchmark.mot_v2_cache import load_sequence, save_sequence_cache, write_cache_meta
    from benchmark.mot_v2_types import DetFrame

    src_cache_dir = Path(src_cache_dir)
    out_cache_dir = Path(out_cache_dir)
    image_root = Path(image_root)
    checkpoint_path = Path(checkpoint_path)

    for p in (src_cache_dir, out_cache_dir, image_root):
        sp = str(p)
        if "train_blind" in sp or "_sealed" in sp:
            raise ValueError(f"禁止在盲测/密封相关路径上执行重嵌入: {sp}")
    if out_cache_dir.resolve() == src_cache_dir.resolve():
        raise ValueError("输出缓存目录必须不同于源缓存目录（严禁原地覆盖）")
    if out_cache_dir.exists():
        raise FileExistsError(f"输出缓存目录已存在（拒绝覆盖）: {out_cache_dir}")
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"ReID checkpoint 不存在: {checkpoint_path}")
    if not seq_names:
        raise ValueError("seq_names 不能为空")

    ckpt_sha = sha256_file(checkpoint_path)
    ckpt = torch.load(str(checkpoint_path), map_location="cpu", weights_only=True)
    if not isinstance(ckpt, dict) or "backbone_state_dict" not in ckpt:
        raise ValueError(f"非本模块 last.pt 格式 checkpoint: {checkpoint_path}")
    img_hw = tuple(int(v) for v in ckpt["img_hw"])
    feat_dim = int(ckpt.get("feat_dim", 2048))

    device_t = torch.device(device if torch.cuda.is_available() or device == "cpu" else "cpu")
    backbone = models.resnet50(weights=None)
    backbone.fc = nn.Identity()
    backbone.load_state_dict(ckpt["backbone_state_dict"], strict=True)
    backbone = backbone.to(device_t).eval()

    mean_gpu = torch.tensor([0.485, 0.456, 0.406], device=device_t, dtype=torch.float32).view(1, 3, 1, 1)
    std_gpu = torch.tensor([0.229, 0.224, 0.225], device=device_t, dtype=torch.float32).view(1, 3, 1, 1)

    seq_names_sorted = sorted(seq_names)
    for s in seq_names_sorted:
        if not (image_root / s / "seqinfo.ini").is_file():
            raise FileNotFoundError(f"缺少序列 seqinfo.ini: {image_root / s}")
        if not (src_cache_dir / s / "detections.npz").is_file():
            raise FileNotFoundError(f"缺少源缓存 detections.npz: {src_cache_dir / s}")

    # Validate all first, then exclusively create output root
    meta_src = json.loads((src_cache_dir / "meta.json").read_text(encoding="utf-8"))
    out_cache_dir.mkdir(parents=True, exist_ok=False)

    seq_meta_out: dict[str, Any] = {}
    src_fp_out: dict[str, Any] = {}
    batch_meta: list[tuple[int, int]] = []
    batch_tensors: list[np.ndarray] = []
    emb_per_frame: list[np.ndarray] = []

    def flush_batch():
        nonlocal batch_meta, batch_tensors
        if not batch_tensors:
            return
        x = torch.from_numpy(np.stack(batch_tensors, axis=0)).to(device_t, non_blocking=True)
        x = x / 255.0
        x = (x - mean_gpu) / std_gpu
        with torch.inference_mode():
            if device_t.type == "cuda":
                with torch.amp.autocast("cuda"):
                    f = backbone(x)
            else:
                f = backbone(x)
            f = F.normalize(f.float(), p=2, dim=1).cpu().numpy()
        for row_vec, (ti, ri) in zip(f, batch_meta):
            emb_per_frame[ti][ri] = row_vec.astype(np.float32)
        batch_meta = []
        batch_tensors = []

    for s in seq_names_sorted:
        seq = load_sequence(src_cache_dir, s, require_reid=False, require_p3=False)
        L = int(seq.meta.seq_length)
        emb_per_frame = [
            np.zeros((len(seq.dets[t].xyxy), feat_dim), dtype=np.float32) for t in range(L)
        ]
        batch_meta = []
        batch_tensors = []
        fmap = _resolve_seq_frame_paths(image_root / s / "img1")

        for t in range(L):
            fr = seq.dets[t]
            m = len(fr.xyxy)
            if m == 0:
                continue
            img_path = fmap.get(t + 1)
            if img_path is None:
                raise FileNotFoundError(f"缺少图像: seq={s} 1-based frame={t + 1} under {image_root / s / 'img1'}")
            bgr = _read_bgr_unicode(img_path)
            rgb = np.ascontiguousarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
            for ri in range(m):
                box = fr.xyxy[ri]
                x = float(box[0])
                y = float(box[1])
                w = float(box[2] - box[0])
                h = float(box[3] - box[1])
                crop = _crop_rgb_clamped(rgb, x, y, w, h)
                resized = cv2.resize(crop, (img_hw[1], img_hw[0]), interpolation=cv2.INTER_LINEAR)
                chw = np.transpose(np.ascontiguousarray(resized, dtype=np.float32), (2, 0, 1))
                batch_tensors.append(chw)
                batch_meta.append((t, ri))
                if len(batch_tensors) >= int(batch_size):
                    flush_batch()

        flush_batch()
        # Zero-detection frames stay (0, feat_dim) empty arrays
        new_frames = [
            DetFrame(
                xyxy=seq.dets[t].xyxy,
                conf=seq.dets[t].conf,
                feat_p3=seq.dets[t].feat_p3,
                feat_reid=emb_per_frame[t],
            )
            for t in range(L)
        ]
        ret = save_sequence_cache(
            out_cache_dir / s,
            seq.meta,
            new_frames,
            gmc=seq.gmc,
            source_fingerprints={
                "reid_checkpoint_sha256": ckpt_sha,
                "source_cache_dir": str(src_cache_dir),
            },
        )
        seq_meta_out[s] = ret["seq_meta"]
        src_fp_out[s] = {
            "reid_checkpoint_sha256": ckpt_sha,
            "source_cache_dir": str(src_cache_dir),
            "src_detections_npz_sha256": sha256_file(src_cache_dir / s / "detections.npz"),
        }

    meta_out = dict(meta_src)
    meta_out.update({
        "schema_version": int(meta_src.get("schema_version", 1)),
        "sequences": seq_names_sorted,
        "seq_meta": seq_meta_out,
        "source_fingerprints": src_fp_out,
        "has_reid": True,
        "reid_dim": feat_dim,
        "reid_reembed_contract": {
            "created_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "reid_checkpoint_path": str(checkpoint_path),
            "reid_checkpoint_sha256": ckpt_sha,
            "reid_checkpoint_record_type": ckpt.get("record_type"),
            "source_cache_dir": str(src_cache_dir),
            "image_root": str(image_root),
            "xyxy_conf_p3_gmc_preserved_exact": True,
            "frame_lookup": "int_filename_stem_1based_supports_6_or_8_digit_zero_padding",
            "unicode_safe_decode": "np_fromfile_plus_cv2_imdecode",
        },
    })
    write_cache_meta(out_cache_dir, meta_out)

    # Post-write strict verification (meta.json already written so load_sequence works)
    verify_rows = 0
    for s in seq_names_sorted:
        with np.load(src_cache_dir / s / "detections.npz") as za, np.load(out_cache_dir / s / "detections.npz") as zb:
            assert np.array_equal(za["xyxy"], zb["xyxy"]), f"{s} xyxy 发生改变"
            assert np.array_equal(za["conf"], zb["conf"]), f"{s} conf 发生改变"
            assert np.array_equal(za["frame_offsets"], zb["frame_offsets"]), f"{s} frame_offsets 发生改变"
            if "feat_p3" in za.files:
                assert "feat_p3" in zb.files and np.array_equal(za["feat_p3"], zb["feat_p3"]), f"{s} feat_p3 发生改变"
            fr_out = zb["feat_reid"]
            assert fr_out.shape[1] == feat_dim
            assert fr_out.shape[0] == zb["xyxy"].shape[0]
            if fr_out.shape[0] > 0:
                norms = np.linalg.norm(fr_out.astype(np.float64), axis=1)
                if not np.allclose(norms, 1.0, rtol=0.0, atol=1e-3):
                    raise AssertionError(f"{s} ReID 特征 L2 范数偏离 1: min={norms.min():.4f}, max={norms.max():.4f}")
            verify_rows += int(fr_out.shape[0])
        # Check gmc preserved by load_sequence
        seq_in = load_sequence(src_cache_dir, s, require_reid=False)
        seq_out = load_sequence(out_cache_dir, s, require_reid=True)
        if seq_in.gmc is not None:
            assert seq_out.gmc is not None and np.array_equal(seq_in.gmc, seq_out.gmc), f"{s} gmc 发生改变"

    return {
        "out_cache_dir": str(out_cache_dir),
        "seq_count": len(seq_names_sorted),
        "feature_rows_written_and_verified": verify_rows,
        "feat_dim": feat_dim,
        "reid_checkpoint_sha256": ckpt_sha,
    }
