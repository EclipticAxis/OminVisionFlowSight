r"""Track B dual-NMS candidate pool difference math (`extra_dets` construction).

Pure numpy top-level (`benchmark.mot_v2_types` only). Both pools come from ONE forward
pass of a YOLO26 model whose head has `model.end2end = False` (one-to-many dense output)
run through REAL IoU-NMS twice (`iou_thres=0.80` main pool and `iou_thres=0.95` high-recall
pool). Because YOLO26 defaults to end-to-end NMS-free output (`shape[-1] == 6` triggers
the `non_max_suppression` end2end branch which IGNORES `iou_thres`), callers MUST set
`model.end2end = False` before forward so `iou_thres` actually takes effect.

Difference contract (`compute_extra_det_frame`):
- `main` and `pool95` frames must belong to the same sequence frame (`frame` consistency
  is the caller's responsibility; row order of `pool95` is preserved in output).
- A candidate box `b` in `pool95` is EXCLUDED from `extra` iff its maximum IoU against any
  box in `main` is `>= dedup_iou_thr` (default `0.99`). If `main` has 0 boxes, `extra` equals
  `pool95` in full (no arbitrary dropping). `pool95.feat_reid` rows (when present) are sliced
  with the exact same kept indices so `extra.feat_reid` stays row-aligned with `extra.xyxy`.
"""
from __future__ import annotations

import numpy as np

from benchmark.mot_v2_types import DetFrame


def _xyxy_arr(x, name: str) -> np.ndarray:
    a = np.asarray(x, dtype=np.float64)
    if a.size == 0:
        return a.reshape(0, 4)
    if a.ndim != 2 or a.shape[1] != 4:
        raise ValueError(f"{name} 形状须为 (N,4)，实际 {a.shape}")
    if not np.all(np.isfinite(a)):
        raise ValueError(f"{name} 含非有限值")
    return a


def iou_matrix_xyxy(a, b) -> np.ndarray:
    aa = _xyxy_arr(a, "boxes_a")
    bb = _xyxy_arr(b, "boxes_b")
    n, m = aa.shape[0], bb.shape[0]
    if n == 0 or m == 0:
        return np.zeros((n, m), dtype=np.float64)
    ix1 = np.maximum(aa[:, None, 0], bb[None, :, 0])
    iy1 = np.maximum(aa[:, None, 1], bb[None, :, 1])
    ix2 = np.minimum(aa[:, None, 2], bb[None, :, 2])
    iy2 = np.minimum(aa[:, None, 3], bb[None, :, 3])
    inter = np.maximum(0.0, ix2 - ix1) * np.maximum(0.0, iy2 - iy1)
    area_a = np.maximum(0.0, aa[:, 2] - aa[:, 0]) * np.maximum(0.0, aa[:, 3] - aa[:, 1])
    area_b = np.maximum(0.0, bb[:, 2] - bb[:, 0]) * np.maximum(0.0, bb[:, 3] - bb[:, 1])
    union = area_a[:, None] + area_b[None, :] - inter
    return np.clip(np.where(union > 0.0, inter / np.maximum(union, 1e-12), 0.0), 0.0, 1.0)


def compute_extra_det_frame(main: DetFrame, pool95: DetFrame, *, dedup_iou_thr: float = 0.99) -> DetFrame:
    """Compute `extra_dets` DetFrame = `pool95 \\ main` under max-IoU dedup threshold."""
    thr = float(dedup_iou_thr)
    if not (0.0 < thr <= 1.0):
        raise ValueError(f"dedup_iou_thr 必须在 (0,1]: {dedup_iou_thr}")

    m_xy = _xyxy_arr(main.xyxy, "main.xyxy")
    m_cf = np.asarray(main.conf, dtype=np.float32).reshape(-1)
    p_xy = _xyxy_arr(pool95.xyxy, "pool95.xyxy")
    p_cf = np.asarray(pool95.conf, dtype=np.float32).reshape(-1)
    if len(m_cf) != m_xy.shape[0] or len(p_cf) != p_xy.shape[0]:
        raise ValueError("conf 长度与 xyxy 行数不一致")
    if p_xy.shape[0] == 0:
        return DetFrame(xyxy=np.zeros((0, 4), dtype=np.float32), conf=np.zeros((0,), dtype=np.float32), feat_reid=None)

    if m_xy.shape[0] == 0:
        keep_mask = np.ones((p_xy.shape[0],), dtype=bool)
    else:
        max_iou_to_main = iou_matrix_xyxy(p_xy, m_xy).max(axis=1)
        keep_mask = max_iou_to_main < thr

    ex_xy = p_xy[keep_mask].astype(np.float32, copy=True)
    ex_cf = p_cf[keep_mask].astype(np.float32, copy=True)
    ex_feat = None
    if pool95.feat_reid is not None:
        pf = np.asarray(pool95.feat_reid, dtype=np.float32)
        if pf.ndim != 2 or pf.shape[0] != p_xy.shape[0]:
            raise ValueError(f"pool95.feat_reid 形状 {pf.shape} 与行数 {p_xy.shape[0]} 不符")
        ex_feat = np.ascontiguousarray(pf[keep_mask], dtype=np.float32)
        if ex_feat.shape[0] == 0:
            ex_feat = ex_feat.reshape(0, pf.shape[1])
    # Keep main.feat_reid dimension convention only when extra has features; caller ensures same model dim
    _ = m_cf  # main conf validated above
    return DetFrame(xyxy=ex_xy, conf=ex_cf, feat_reid=ex_feat)

def run_tracker_with_cues(
    tracker,
    seq,
    *,
    extra_frames=None,
    mask_cue_frames=None,
    im_clip: bool = True,
) -> list[tuple[int, int, float, float, float, float, float]]:
    """Run `seq` with optional per-frame `extra_dets` and `mask_cues`.

    When BOTH `extra_frames` and `mask_cue_frames` are None, delegates DIRECTLY to
    `benchmark.mot_v2_eval.run_tracker_sequence` (guaranteed byte-identical behavior
    and compatibility with trackers that do not accept extra kwargs). Otherwise calls
    `tracker.update(dets, gmc=gmc, dt=1.0, extra_dets=..., mask_cues=...)` per frame
    (tracker must be `SystemMotTracker`) using the exact same post-formatting and
    `im_clip` rules as `run_tracker_sequence`.
    """
    if extra_frames is None and mask_cue_frames is None:
        from benchmark.mot_v2_eval import run_tracker_sequence

        return run_tracker_sequence(tracker, seq, im_clip=im_clip)

    if extra_frames is not None and len(extra_frames) != int(seq.meta.seq_length):
        raise ValueError(f"extra_frames 长度 {len(extra_frames)} != seq_length {seq.meta.seq_length}")
    if mask_cue_frames is not None and len(mask_cue_frames) != int(seq.meta.seq_length):
        raise ValueError(f"mask_cue_frames 长度 {len(mask_cue_frames)} != seq_length {seq.meta.seq_length}")

    tracker.reset()
    meta = seq.meta
    rows: list[tuple[int, int, float, float, float, float, float]] = []
    for t in range(meta.seq_length):
        gmc = seq.gmc[t] if seq.gmc is not None else None
        ex = extra_frames[t] if extra_frames is not None else None
        mc = mask_cue_frames[t] if mask_cue_frames is not None else None
        tracks = tracker.update(seq.dets[t], gmc=gmc, dt=1.0, extra_dets=ex, mask_cues=mc)
        frame = t + 1
        for track_id, xyxy, score in tracks:
            x1, y1, x2, y2 = (float(v) for v in np.asarray(xyxy, dtype=np.float64).reshape(4))
            if im_clip:
                x1 = min(max(x1, 0.0), float(meta.im_width))
                y1 = min(max(y1, 0.0), float(meta.im_height))
                x2 = min(max(x2, 0.0), float(meta.im_width))
                y2 = min(max(y2, 0.0), float(meta.im_height))
            width = max(0.0, x2 - x1)
            height = max(0.0, y2 - y1)
            if width <= 0.0 or height <= 0.0:
                continue
            rows.append((frame, int(track_id), x1, y1, width, height, float(score)))
    return rows