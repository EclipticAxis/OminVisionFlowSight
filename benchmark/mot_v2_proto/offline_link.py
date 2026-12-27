"""Clean-room offline tracklet linking and gap interpolation (Track B L3 module).

Pure numpy/scipy (no torch/cv2/sklearn imports). Operates on standard MOT row arrays
`rows` of shape `(N, 7)` with columns `[frame, track_id, x, y, w, h, score]`:

1. `link_tracklets`:
   - Each existing track ID is a node; directed candidate edges `a -> b` are allowed
     ONLY for forward time (`start_b > end_a` and `gap = start_b - end_a <= max_gap`),
     which makes the directed graph **time-acyclic by construction**.
   - Each node linearly extrapolates its `(cx, cy, w, h)` trajectory (least-squares line
     fit over observed frames, velocity 0 for single-frame tracklets) to the midpoint
     `t_mid = (end_a + start_b) / 2` for symmetric motion agreement.
   - Edge cost `cost = w_iou * (1 - iou_mid) + w_app * d_app` with `w_iou + w_app = 1`
     (defaults 0.6/0.4); edges require `iou_mid >= min_iou_mid` and `cost < max_cost`
     (and `cost < 1.0`) to be admissible. Missing ReID vectors default `d_app` to a
     fixed neutral value `0.5` (never changes cost scale between candidate pairs).
   - Global assignment uses `scipy.optimize.linear_sum_assignment` on an `(M, M)`
     bipartite matrix (row = predecessor, col = successor, diagonal and inadmissible
     edges forbidden), which guarantees **in-degree <= 1 and out-degree <= 1**, i.e.
     disjoint chains of tracklets with strictly increasing non-overlapping frames.
   - Chains are merged into new sequential track IDs `1..K` ordered deterministically
     by `(chain_first_frame, smallest_original_tid)`.

2. `interpolate_gaps`:
   - Within each track ID, fills missing interior frames between two observed frames
     `f1 < f2` when `0 < f2 - f1 - 1 <= max_gap` via exact linear interpolation of
     `(x, y, w, h, score)`. Observed rows are never altered.
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import linear_sum_assignment

_BIG_COST = 1e6


def _as_rows(rows) -> np.ndarray:
    arr = np.asarray(rows, dtype=np.float64)
    if arr.size == 0:
        return np.zeros((0, 7), dtype=np.float64)
    arr = arr.reshape(-1, 7).copy()
    return arr


def extract_tracklets(rows) -> dict[int, np.ndarray]:
    """Group `(N, 7)` rows by integer track ID, each sorted by ascending frame."""
    arr = _as_rows(rows)
    if arr.shape[0] == 0:
        return {}
    out: dict[int, np.ndarray] = {}
    for tid in np.unique(arr[:, 1].astype(np.int64)):
        sub = arr[arr[:, 1].astype(np.int64) == int(tid)]
        order = np.argsort(sub[:, 0], kind="stable")
        out[int(tid)] = sub[order]
    return out


def _box_wh_to_xyxy_from_center(boxes_cxcywh: np.ndarray) -> np.ndarray:
    b = np.asarray(boxes_cxcywh, dtype=np.float64)
    cx, cy, w, h = b[..., 0], b[..., 1], np.maximum(b[..., 2], 1.0), np.maximum(b[..., 3], 1.0)
    return np.stack([cx - 0.5 * w, cy - 0.5 * h, cx + 0.5 * w, cy + 0.5 * h], axis=-1)


def _iou_1d(a_xyxy: np.ndarray, b_xyxy: np.ndarray) -> float:
    ix1 = max(float(a_xyxy[0]), float(b_xyxy[0]))
    iy1 = max(float(a_xyxy[1]), float(b_xyxy[1]))
    ix2 = min(float(a_xyxy[2]), float(b_xyxy[2]))
    iy2 = min(float(a_xyxy[3]), float(b_xyxy[3]))
    iw = max(ix2 - ix1, 0.0)
    ih = max(iy2 - iy1, 0.0)
    inter = iw * ih
    area_a = max(float(a_xyxy[2] - a_xyxy[0]), 0.0) * max(float(a_xyxy[3] - a_xyxy[1]), 0.0)
    area_b = max(float(b_xyxy[2] - b_xyxy[0]), 0.0) * max(float(b_xyxy[3] - b_xyxy[1]), 0.0)
    union = area_a + area_b - inter
    return float(inter / union) if union > 0.0 else 0.0


def _fit_linear_trajectory(track_rows: np.ndarray):
    """Return callable `t -> (cx, cy, w, h)` least-squares line fit (const if <2 points)."""
    t = track_rows[:, 0].astype(np.float64)
    cx = track_rows[:, 2] + 0.5 * track_rows[:, 4]
    cy = track_rows[:, 3] + 0.5 * track_rows[:, 5]
    w = track_rows[:, 4]
    h = track_rows[:, 5]
    cols = (cx, cy, w, h)
    if len(t) < 2 or float(np.max(t) - np.min(t)) < 1e-9:
        mean_v = np.array([float(np.mean(c)) for c in cols], dtype=np.float64)
        return lambda tq: mean_v

    t_mean = float(np.mean(t))
    t_rel = t - t_mean
    denom = float(np.sum(t_rel * t_rel))
    means = [float(np.mean(c)) for c in cols]
    slopes = [float(np.sum(t_rel * (c - m)) / denom) for c, m in zip(cols, means)]
    base = np.array(means, dtype=np.float64)
    slope = np.array(slopes, dtype=np.float64)

    def predict(tq: float) -> np.ndarray:
        return base + slope * (float(tq) - t_mean)

    return predict


def link_tracklets(
    rows,
    track_reid: dict | None = None,
    *,
    max_gap: int = 20,
    max_cost: float = 0.55,
    w_iou: float = 0.6,
    w_app: float = 0.4,
    min_iou_mid: float = 0.05,
    min_frames: int = 1,
) -> np.ndarray:
    """Link tracklets into longer identities via forward-time global bipartite matching."""
    if max_gap < 0 or not (0.0 < max_cost <= 1.0):
        raise ValueError("max_gap 必须 >= 0 且 0 < max_cost <= 1")
    arr = _as_rows(rows)
    if arr.shape[0] == 0:
        return arr

    tracklets = extract_tracklets(arr)
    # Optional deterministic filter on tiny noise tracklets: if min_frames > 1, drop tiny tracklets
    # ONLY when they are not linkable endpoints? Keep contract simple: min_frames filters nodes out of linking
    # candidates as sources/targets below rather than deleting data.
    tids = sorted(tracklets.keys())
    m = len(tids)
    start_f = np.zeros(m, dtype=np.int64)
    end_f = np.zeros(m, dtype=np.int64)
    preds = []
    for i, tid in enumerate(tids):
        tr = tracklets[tid]
        start_f[i] = int(tr[0, 0])
        end_f[i] = int(tr[-1, 0])
        preds.append(_fit_linear_trajectory(tr))

    # Unit-normalized mean appearance per track (if provided)
    unit_feat: dict[int, np.ndarray | None] = {}
    for tid in tids:
        v = None if track_reid is None else track_reid.get(tid)
        if v is not None:
            va = np.asarray(v, dtype=np.float64).reshape(-1)
            nrm = float(np.linalg.norm(va))
            unit_feat[tid] = va / max(nrm, 1e-12) if nrm >= 1e-8 else None
        else:
            unit_feat[tid] = None

    eligible_src = np.array([len(tracklets[t]) >= min_frames for t in tids], dtype=bool)
    cost_mat = np.full((m, m), _BIG_COST, dtype=np.float64)
    valid_mat = np.zeros((m, m), dtype=bool)
    for i in range(m):
        if not eligible_src[i]:
            continue
        for j in range(m):
            if i == j or not eligible_src[j]:
                continue
            gap = int(start_f[j]) - int(end_f[i])
            if gap <= 0 or gap > int(max_gap):
                continue
            t_mid = 0.5 * (float(end_f[i]) + float(start_f[j]))
            box_a = _box_wh_to_xyxy_from_center(preds[i](t_mid))
            box_b = _box_wh_to_xyxy_from_center(preds[j](t_mid))
            iou_mid = _iou_1d(box_a, box_b)
            if iou_mid < float(min_iou_mid):
                continue
            ua, ub = unit_feat[tids[i]], unit_feat[tids[j]]
            if ua is not None and ub is not None and ua.shape == ub.shape:
                d_app = float(np.clip(1.0 - float(np.dot(ua, ub)), 0.0, 1.0))
            else:
                d_app = 0.5
            c = float(w_iou) * (1.0 - iou_mid) + float(w_app) * d_app
            if c < float(max_cost) and c < 1.0:
                cost_mat[i, j] = c
                valid_mat[i, j] = True

    succ: dict[int, int] = {}
    if m > 0:
        r_ind, c_ind = linear_sum_assignment(cost_mat)
        for r, c in zip(r_ind.tolist(), c_ind.tolist()):
            if valid_mat[r, c] and cost_mat[r, c] <= float(max_cost):
                succ[r] = c

    pred_of: dict[int, int] = {}
    for a, b in succ.items():
        pred_of[b] = a

    heads = [i for i in range(m) if i not in pred_of]
    chains: list[list[int]] = []
    visited = set()
    for h in sorted(heads):
        chain = [h]
        visited.add(h)
        cur = h
        while cur in succ and succ[cur] not in visited:
            nxt = succ[cur]
            chain.append(nxt)
            visited.add(nxt)
            cur = nxt
        chains.append(chain)
    # Safety (acyclic by construction, but keep total coverage deterministic)
    for i in range(m):
        if i not in visited:
            chains.append([i])

    # Sort chains deterministically by (first frame of first tracklet, original tid)
    chains.sort(key=lambda ch: (int(start_f[ch[0]]), int(tids[ch[0]])))

    new_rows = []
    for new_id, chain in enumerate(chains, start=1):
        pieces = []
        for node_idx in chain:
            tr = tracklets[tids[node_idx]].copy()
            tr[:, 1] = float(new_id)
            pieces.append(tr)
        merged = np.concatenate(pieces, axis=0)
        # Time-forward links have strictly disjoint frame indices; sort stably to be safe
        order = np.argsort(merged[:, 0], kind="stable")
        new_rows.append(merged[order])

    out = np.concatenate(new_rows, axis=0) if new_rows else np.zeros((0, 7), dtype=np.float64)
    order = np.lexsort((out[:, 1], out[:, 0]))
    return out[order]


def interpolate_gaps(rows, *, max_gap: int = 20, enabled: bool = True) -> np.ndarray:
    """Linearly interpolate missing interior frames with `0 < gap <= max_gap` per track ID."""
    arr = _as_rows(rows)
    if arr.shape[0] == 0:
        return arr
    tracklets = extract_tracklets(arr)
    out_pieces = []
    for tid in sorted(tracklets.keys()):
        tr = tracklets[tid]
        out_pieces.append(tr)
        if not enabled or max_gap <= 0 or len(tr) < 2:
            continue
        inserts = []
        for k in range(len(tr) - 1):
            r1, r2 = tr[k], tr[k + 1]
            f1, f2 = int(r1[0]), int(r2[0])
            n_missing = f2 - f1 - 1
            if 0 < n_missing <= int(max_gap):
                for i in range(1, n_missing + 1):
                    alpha = i / float(n_missing + 1)
                    row_new = (1.0 - alpha) * r1 + alpha * r2
                    row_new[0] = float(f1 + i)
                    row_new[1] = float(tid)
                    inserts.append(row_new)
        if inserts:
            out_pieces.append(np.asarray(inserts, dtype=np.float64))
    merged = np.concatenate(out_pieces, axis=0)
    order = np.lexsort((merged[:, 1], merged[:, 0]))
    return merged[order]


def rows_to_mot_tuples(rows) -> list[tuple[int, int, float, float, float, float, float]]:
    """Convert `(N, 7)` `[frame, id, x, y, w, h, score]` into write_mot_results tuples."""
    arr = _as_rows(rows)
    return [
        (
            int(round(r[0])), int(round(r[1])),
            float(r[2]), float(r[3]), float(max(0.0, r[4])), float(max(0.0, r[5])), float(r[6]),
        )
        for r in arr
    ]
