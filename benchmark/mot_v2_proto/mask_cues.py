r"""Track B S4 pure-math causal SAM2 mask-cue association helpers.

Clean-room, top-level numpy ONLY (scipy `linear_sum_assignment` imported lazily inside
assignment function so module import has zero heavy side effects). These functions
never load images, never import SAM2/torch/cv2, and never run tracking themselves:
the caller supplies precomputed per-frame causal SAM2 mask boxes/scores.

Integration contract (SystemMotTracker):
- `mask_cues=None` or `mask_mix == 0.0` MUST leave tracker outputs bitwise identical
  (`np.array_equal`) to the pre-S4 baseline.
- Geometry distance stays in [0, 1] (`d = 1 - IoU`) so blending
  `d_eff[i] = (1 - mask_mix) * d_kf[i] + mask_mix * d_mask[i]` for tracks that have a
  valid matched SAM2 mask box (and `d_eff[i] = d_kf[i]` for tracks without one) is a
  convex combination with identical scale.
"""
from __future__ import annotations

from typing import Mapping

import numpy as np


def _as_box_matrix(x, name: str) -> np.ndarray:
    arr = np.asarray(x, dtype=np.float64)
    if arr.size == 0:
        return arr.reshape(0, 4)
    if arr.ndim != 2 or arr.shape[1] != 4:
        raise ValueError(f"{name} 形状必须为 (N,4)，实际 {arr.shape}")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} 含非有限坐标")
    return arr


def box_iou_matrix(boxes_a, boxes_b) -> np.ndarray:
    """Pairwise IoU between xyxy pixel boxes `(N,4)` and `(M,4)` -> `(N,M)` float64 in [0,1]."""
    a = _as_box_matrix(boxes_a, "boxes_a")
    b = _as_box_matrix(boxes_b, "boxes_b")
    n, m = a.shape[0], b.shape[0]
    if n == 0 or m == 0:
        return np.zeros((n, m), dtype=np.float64)
    ax1, ay1, ax2, ay2 = a[:, 0:1], a[:, 1:2], a[:, 2:3], a[:, 3:4]
    bx1, by1, bx2, by2 = b[:, 0][None, :], b[:, 1][None, :], b[:, 2][None, :], b[:, 3][None, :]
    ix1 = np.maximum(ax1, bx1)
    iy1 = np.maximum(ay1, by1)
    ix2 = np.minimum(ax2, bx2)
    iy2 = np.minimum(ay2, by2)
    iw = np.maximum(0.0, ix2 - ix1)
    ih = np.maximum(0.0, iy2 - iy1)
    inter = iw * ih
    area_a = np.maximum(0.0, ax2 - ax1) * np.maximum(0.0, ay2 - ay1)
    area_b = np.maximum(0.0, bx2 - bx1) * np.maximum(0.0, by2 - by1)
    union = area_a + area_b - inter
    iou = np.where(union > 0.0, inter / np.maximum(union, 1e-12), 0.0)
    return np.clip(iou, 0.0, 1.0)


def assign_mask_boxes(
    track_boxes,
    track_ids,
    cue_xyxy,
    cue_scores=None,
    *,
    min_iou: float = 0.05,
    min_cue_score: float = 0.0,
    quality_bonus: float = 0.0,
) -> dict[int, tuple[np.ndarray, float, float]]:
    """Global 1-to-1 assignment from current track boxes to precomputed SAM2 mask boxes.

    Returns `{int(track_id): (cue_box_xyxy_float64, cue_score, iou)}` sorted by `track_id`.
    A pair is accepted iff `iou >= min_iou` and `cue_score >= min_cue_score` (with score
    computed from IoU plus optional `quality_bonus * clip(cue_score,0,1)`). Tracks without
    an accepted pair are simply absent from the returned mapping (caller falls back to KF).
    """
    if not (0.0 <= float(min_iou) <= 1.0):
        raise ValueError(f"min_iou 必须在 [0,1]: {min_iou}")
    if float(min_cue_score) < 0.0:
        raise ValueError(f"min_cue_score 不能为负: {min_cue_score}")
    if float(quality_bonus) < 0.0:
        raise ValueError(f"quality_bonus 不能为负: {quality_bonus}")

    tb = _as_box_matrix(track_boxes, "track_boxes")
    cb = _as_box_matrix(cue_xyxy, "cue_xyxy")
    tids = [int(t) for t in track_ids]
    if len(tids) != tb.shape[0]:
        raise ValueError(f"track_ids 长度 {len(tids)} != track_boxes 行数 {tb.shape[0]}")
    if len(set(tids)) != len(tids):
        raise ValueError("track_ids 含重复内部轨迹 ID")
    m = cb.shape[0]
    if cue_scores is None:
        cs = np.ones((m,), dtype=np.float64)
    else:
        cs = np.asarray(cue_scores, dtype=np.float64).reshape(-1)
        if cs.shape[0] != m:
            raise ValueError(f"cue_scores 长度 {cs.shape[0]} != cue_xyxy 行数 {m}")
        if not np.all(np.isfinite(cs)):
            raise ValueError("cue_scores 含非有限值")

    if tb.shape[0] == 0 or m == 0:
        return {}

    iou = box_iou_matrix(tb, cb)
    score_mat = iou + float(quality_bonus) * np.clip(cs[None, :], 0.0, 1.0)
    from scipy.optimize import linear_sum_assignment

    rows, cols = linear_sum_assignment(-score_mat)
    out: dict[int, tuple[np.ndarray, float, float]] = {}
    for r, c in zip(rows, cols):
        iou_rc = float(iou[r, c])
        cs_c = float(cs[c])
        if iou_rc >= float(min_iou) and cs_c >= float(min_cue_score):
            out[tids[r]] = (cb[c].copy(), cs_c, iou_rc)
    return dict(sorted(out.items(), key=lambda kv: kv[0]))


def blend_geometry_cost(
    d_kf,
    track_mask_boxes: Mapping[int, np.ndarray],
    row_track_ids,
    dets_xyxy,
    *,
    mask_mix: float = 0.0,
) -> np.ndarray:
    """Convexly blend KF geometry distance rows with matched SAM2 mask-box IoU distance rows.

    `d_kf` has shape `(T_rows, N_dets)`. Rows whose `row_track_ids[i]` is in
    `track_mask_boxes` get `(1-mask_mix)*d_kf[i] + mask_mix*(1-IoU(mask_box, dets))`;
    all other rows remain bit-identical to `d_kf`. Input `d_kf` is never mutated.
    `mask_mix == 0.0` returns `d_kf` itself directly (exact no-op).
    """
    mix = float(mask_mix)
    if not (0.0 <= mix <= 1.0):
        raise ValueError(f"mask_mix 必须在 [0,1]: {mask_mix}")
    d = np.asarray(d_kf, dtype=np.float64)
    if d.ndim != 2:
        raise ValueError(f"d_kf 必须是二维矩阵，实际 {d.shape}")
    det = _as_box_matrix(dets_xyxy, "dets_xyxy")
    if det.shape[0] != d.shape[1]:
        raise ValueError(f"dets_xyxy 行数 {det.shape[0]} != d_kf 列数 {d.shape[1]}")
    rtids = [int(t) for t in row_track_ids]
    if len(rtids) != d.shape[0]:
        raise ValueError(f"row_track_ids 长度 {len(rtids)} != d_kf 行数 {d.shape[0]}")

    if mix == 0.0:
        return d_kf
    out = np.array(d, dtype=np.float64, copy=True)
    for i, tid in enumerate(rtids):
        mb = track_mask_boxes.get(tid) if track_mask_boxes is not None else None
        if mb is None:
            continue
        d_mask = 1.0 - box_iou_matrix(np.asarray(mb, dtype=np.float64).reshape(1, 4), det)[0]
        out[i] = (1.0 - mix) * d[i] + mix * np.clip(d_mask, 0.0, 1.0)
    return out