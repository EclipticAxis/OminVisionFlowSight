"""Clean-room system-level online association core (MotCore-V2 Track B L2 module).

Self-contained online tracker (numpy/scipy only at module import time) designed
for the Track B system-level route. Reuses `ScaleDampedKalman` and
`CausalScoreCalibrator` (identical motion/score-calibration mechanisms to the
verified `cm_qfix_z1` base) and introduces clean, independently switchable
association mechanisms:

1. Slow EMA track appearance memory (per-track unit-L2 vector initialized at birth):
   `beta = ema_alpha + (1 - ema_alpha) * (1 - score)` and
   `f <- normalize(beta * f + (1 - beta) * u)`. Similarity is pure cosine without
   time decay (long-lost tracks are not penalized by appearance age decay).
2. Full-column appearance participation by default (`no_app_on_low=False`) and
   fixed unnormalized weights by default (`normalize_cost_weights=False`), so
   every pair with valid features lives on the SAME cost scale (no per-pair
   denominator scale drift).
3. Explicit `extra_dets` channel (high-recall candidate pool difference between
   NMS 0.95 and NMS 0.80 pools): extra candidates never enter `high_ids`, never
   trigger birth, never update appearance EMA, never alter the score calibrator
   histogram, and carry `penalty_extra` in the unified mature pool. Low-score main
   columns carry `penalty_low` when `apply_penalty_low=True`.
4. Time-normalized track buffer option (`buffer_seconds > 0` overrides
   `track_buffer` with `max(1, round(buffer_seconds * fps))`), meaningful
   `max_output_misses` predicted-box visibility gating for briefly unmatched
   mature tracks, and birth TAI pool limited to `misses == 0` and
   `state in {"tracked", "new"}` by default (`tai_active_only=True`).

Order note (matches legacy sandbox): `_birth` runs before the lifecycle miss
increment step, so a track that missed THIS frame still carries previous-frame
`misses == 0` / `state == "tracked"` during the TAI birth check of this frame.

Determinism contract: no randomness anywhere; all argmin/sort ties resolve to
smallest index/track_id; detection columns ordered deterministically
`[high_ids, low_ids, extra_ids]`.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import linear_sum_assignment

from benchmark.mot_v2_types import DetFrame
from .kalman import ScaleDampedKalman
from .mask_cues import assign_mask_boxes, blend_geometry_cost
from .score_calib import CausalScoreCalibrator

_EPS_NORM = 1e-8
_CONF_HIST_MAX = 5
_OBS_HIST_MAX = 12
_PEEL_MAX_ROUNDS = 1000


@dataclass
class SystemMotConfig:
    """System-level online tracker config (field names & defaults locked by unit tests)."""

    # Motion & filter (aligned with verified cm_qfix_z1 motion base)
    vel_tau_sec: float = 5.0
    q_pos_ratio: float = 0.05
    q_vel_ratio: float = 0.00625
    r_pos_ratio: float = 0.05
    r_size_ratio: float = 0.05
    nsa_conf_enabled: bool = False
    scale_q_unit_fix: bool = True
    scale_q_size_ratio: float = 0.03
    scale_vel_tau_sec: float = 0.0
    nonactive_scale_vel_zero: bool = True
    gmc_enabled: bool = True

    # Detection thresholds & causal score self-calibration
    score_calib_enabled: bool = True
    score_calib_bins: int = 64
    score_calib_half_life_sec: float = 2.0
    score_calib_alpha: float = 0.12
    score_calib_high_ratio: float = 0.50
    score_calib_birth_ratio: float = 0.65
    score_calib_low_ratio: float = 0.30
    score_calib_min_thr: float = 0.05
    score_calib_max_thr: float = 0.90
    track_high_thresh: float = 0.6
    birth_conf_thresh: float = 0.7
    track_low_thresh: float = 0.1

    # Lifecycle
    min_track_len: int = 2
    track_buffer: int = 60
    buffer_seconds: float = 0.0
    strict_new_removal: bool = True
    max_output_misses: int = 0

    # Association engine & penalties
    assoc_mode: str = "consensus_peel"  # "consensus_peel" | "hungarian"
    init_match_thr: float = 0.70
    reduce_step: float = 0.05
    iou_min_gate: float = 0.1
    hmiou_strength: float = 1.0
    penalty_low: float = 0.2
    penalty_extra: float = 0.4

    # Appearance slow-EMA memory & update safety
    appearance_source: str = "reid"  # "reid" | "none"
    ema_alpha: float = 0.95
    app_update_min_conf: float = 0.2
    app_update_max_ioa: float = 0.35
    app_update_on_low: bool = False

    # Cost weights & composition
    w_iou: float = 0.5
    w_app: float = 0.5
    w_conf: float = 0.1
    w_angle: float = 0.0
    angle_conf_scale: bool = True
    normalize_cost_weights: bool = False
    no_app_on_low: bool = False

    # Birth suppression (TAI)
    tai_enabled: bool = True
    tai_iou_thresh: float = 0.55
    tai_app_exempt_sim: float = 0.0
    tai_active_only: bool = True

    # Optional precomputed causal SAM2 mask-box geometry cue (S4; default OFF -> exact legacy output)
    # `mask_mix == 0.0` disables all mask logic (bitwise identical whether `mask_cues` passed or not).
    # When enabled, per-frame Hungarian assignment links internal track KF predicted boxes to
    # precomputed causal SAM2 mask boxes (1-to-1, gated by `mask_assign_min_iou` and `mask_min_cue_score`),
    # and blends `d_geo` row-wise: `(1-mask_mix)*d_kf + mask_mix*(1-IoU(mask_box, det))` for linked tracks only;
    # unmatched track rows and the IoU gate (`gate = iou >= iou_min_gate`) remain unchanged.
    mask_mix: float = 0.0
    mask_assign_min_iou: float = 0.05
    mask_min_cue_score: float = 0.0


def _iou_matrix(a, b):
    a = np.asarray(a, dtype=np.float64).reshape(-1, 4)
    b = np.asarray(b, dtype=np.float64).reshape(-1, 4)
    n, m = a.shape[0], b.shape[0]
    if n == 0 or m == 0:
        return np.zeros((n, m), dtype=np.float64)
    ix1 = np.maximum(a[:, None, 0], b[None, :, 0])
    iy1 = np.maximum(a[:, None, 1], b[None, :, 1])
    ix2 = np.minimum(a[:, None, 2], b[None, :, 2])
    iy2 = np.minimum(a[:, None, 3], b[None, :, 3])
    iw = np.maximum(ix2 - ix1, 0.0)
    ih = np.maximum(iy2 - iy1, 0.0)
    inter = iw * ih
    area_a = np.maximum(a[:, 2] - a[:, 0], 0.0) * np.maximum(a[:, 3] - a[:, 1], 0.0)
    area_b = np.maximum(b[:, 2] - b[:, 0], 0.0) * np.maximum(b[:, 3] - b[:, 1], 0.0)
    union = area_a[:, None] + area_b[None, :] - inter
    return np.where(union > 0.0, inter / np.maximum(union, 1e-12), 0.0)


def _h_ratio_matrix(a, b):
    a = np.asarray(a, dtype=np.float64).reshape(-1, 4)
    b = np.asarray(b, dtype=np.float64).reshape(-1, 4)
    n, m = a.shape[0], b.shape[0]
    if n == 0 or m == 0:
        return np.zeros((n, m), dtype=np.float64)
    iy1 = np.maximum(a[:, None, 1], b[None, :, 1])
    iy2 = np.minimum(a[:, None, 3], b[None, :, 3])
    h_inter = np.maximum(iy2 - iy1, 0.0)
    h_a = np.maximum(a[:, 3] - a[:, 1], 0.0)
    h_b = np.maximum(b[:, 3] - b[:, 1], 0.0)
    h_union = h_a[:, None] + h_b[None, :] - h_inter
    return np.where(h_union > 0.0, h_inter / np.maximum(h_union, 1e-12), 0.0)


def _warp_xyxy(box, m_lin, t):
    pts = np.array([[box[0], box[1]], [box[2], box[3]]], dtype=np.float64)
    w = pts @ m_lin.T + t
    lo = w.min(axis=0)
    hi = w.max(axis=0)
    return np.array([lo[0], lo[1], hi[0], hi[1]], dtype=np.float64)


def _peel_mutual(cost_matrix, gate_matrix, init_thr, reduce_step):
    """Deterministic mutual-argmin peeling with explicit gate check."""
    cost = np.asarray(cost_matrix, dtype=np.float64)
    gate = np.asarray(gate_matrix, dtype=bool)
    work = np.where(gate, cost, 1.0)
    n_t, n_d = work.shape
    alive_row = np.ones(n_t, dtype=bool)
    alive_col = np.ones(n_d, dtype=bool)
    thr = float(init_thr)
    out = []
    for _ in range(_PEEL_MAX_ROUNDS):
        if not alive_row.any() or not alive_col.any():
            break
        r_idx = np.nonzero(alive_row)[0]
        c_idx = np.nonzero(alive_col)[0]
        sub = work[np.ix_(r_idx, c_idx)]
        best_d = np.argmin(sub, axis=1)
        best_t = np.argmin(sub, axis=0)
        round_pairs = []
        for li in range(sub.shape[0]):
            dj = int(best_d[li])
            gi, gj = int(r_idx[li]), int(c_idx[dj])
            if (int(best_t[dj]) == li and gate[gi, gj]
                    and sub[li, dj] < 1.0 and sub[li, dj] < thr):
                round_pairs.append((float(sub[li, dj]), gi, gj))
        if not round_pairs:
            break
        round_pairs.sort()
        for _cval, gi, gj in round_pairs:
            out.append((gi, gj))
            alive_row[gi] = False
            alive_col[gj] = False
        thr = max(thr - float(reduce_step), 0.0) if reduce_step > 0.0 else thr
    return out


class _STrack:
    """Internal track state (history_count cumulative matches, misses consecutive unmatched)."""

    __slots__ = (
        "track_id", "birth_frame", "kf", "box", "predicted_box", "last_obs",
        "obs_history", "score", "conf_hist", "history_count", "state", "misses", "feat",
    )

    def __init__(self, track_id, kf, xyxy, frame_idx, score, min_track_len):
        self.track_id = int(track_id)
        self.birth_frame = int(frame_idx)
        self.kf = kf
        self.kf.initial_state(float(xyxy[0]), float(xyxy[1]), float(xyxy[2]), float(xyxy[3]))
        self.box = self.kf.current_xyxy()
        self.predicted_box = self.box.copy()
        self.last_obs = np.asarray(xyxy, dtype=np.float64).copy()
        self.obs_history = [(int(frame_idx), self.box.copy())]
        self.score = float(score)
        self.conf_hist = [float(score)]
        self.history_count = 1
        self.state = "tracked" if self.history_count >= min_track_len else "new"
        self.misses = 0
        self.feat = None


class SystemMotTracker:
    """Clean-room system-level online tracker (`reset()` / `update()` protocol)."""

    def __init__(self, config=None, im_width=None, im_height=None, fps=30.0):
        self.cfg = config if config is not None else SystemMotConfig()
        self.im_width = im_width
        self.im_height = im_height
        self.fps = float(fps) if fps and fps > 0 else 30.0
        self.reset()

    def reset(self):
        cfg = self.cfg
        self.tracks = []
        self._next_id = 1
        self.frame_idx = 0
        self._eff_high = float(cfg.track_high_thresh)
        self._eff_birth = float(cfg.birth_conf_thresh)
        self._eff_low = float(cfg.track_low_thresh)
        self._eff_track_buffer = max(1, int(cfg.track_buffer))
        self._feat_dim = 0
        self._last_dt = 1.0
        self._track_mask_boxes: dict[int, np.ndarray] = {}
        self._score_calib = (
            CausalScoreCalibrator(
                bins=cfg.score_calib_bins,
                half_life_sec=cfg.score_calib_half_life_sec,
                fps=self.fps,
                alpha=cfg.score_calib_alpha,
                high_ratio=cfg.score_calib_high_ratio,
                birth_ratio=cfg.score_calib_birth_ratio,
                low_ratio=cfg.score_calib_low_ratio,
                min_thr=cfg.score_calib_min_thr,
                max_thr=cfg.score_calib_max_thr,
            )
            if cfg.score_calib_enabled else None
        )

    def _validate_config(self) -> None:
        cfg = self.cfg
        if cfg.assoc_mode not in ("consensus_peel", "hungarian"):
            raise ValueError(f"未知 assoc_mode: {cfg.assoc_mode!r}")
        if cfg.appearance_source not in ("reid", "none"):
            raise ValueError(f"未知 appearance_source: {cfg.appearance_source!r}")
        if not (0.0 <= float(cfg.ema_alpha) < 1.0):
            raise ValueError("ema_alpha 必须在 [0, 1) 区间内")
        if int(cfg.min_track_len) < 1:
            raise ValueError("min_track_len 必须 >= 1")
        if int(cfg.track_buffer) < 1 or float(cfg.buffer_seconds) < 0.0:
            raise ValueError("track_buffer 必须 >= 1 且 buffer_seconds >= 0")
        if int(cfg.max_output_misses) < 0:
            raise ValueError("max_output_misses 必须 >= 0")
        if not (0.0 <= float(cfg.mask_mix) <= 1.0):
            raise ValueError("mask_mix 必须在 [0, 1] 区间内")
        if not (0.0 <= float(cfg.mask_assign_min_iou) <= 1.0):
            raise ValueError("mask_assign_min_iou 必须在 [0, 1] 区间内")
        if float(cfg.mask_min_cue_score) < 0.0:
            raise ValueError("mask_min_cue_score 必须 >= 0")

    def _new_kf(self):
        cfg = self.cfg
        return ScaleDampedKalman(
            cfg.vel_tau_sec * self.fps,
            q_pos_ratio=cfg.q_pos_ratio,
            q_vel_ratio=cfg.q_vel_ratio,
            r_pos_ratio=cfg.r_pos_ratio,
            r_size_ratio=cfg.r_size_ratio,
            nsa_conf_enabled=cfg.nsa_conf_enabled,
            scale_q_unit_fix=cfg.scale_q_unit_fix,
            scale_q_size_ratio=cfg.scale_q_size_ratio,
            scale_vel_tau_frames=(
                cfg.scale_vel_tau_sec * self.fps if cfg.scale_vel_tau_sec > 0 else None
            ),
            nonactive_scale_vel_zero=cfg.nonactive_scale_vel_zero,
        )

    def _prepare_frame(self, dets: DetFrame, extra_dets: DetFrame | None):
        cfg = self.cfg
        xy_main = np.asarray(dets.xyxy, dtype=np.float64).reshape(-1, 4)
        cf_main = np.asarray(dets.conf, dtype=np.float64).reshape(-1)
        n_main = xy_main.shape[0]
        if extra_dets is not None and len(extra_dets.conf) > 0:
            xy_extra = np.asarray(extra_dets.xyxy, dtype=np.float64).reshape(-1, 4)
            cf_extra = np.asarray(extra_dets.conf, dtype=np.float64).reshape(-1)
        else:
            xy_extra = np.zeros((0, 4), dtype=np.float64)
            cf_extra = np.zeros(0, dtype=np.float64)
        n_extra = xy_extra.shape[0]
        n = n_main + n_extra

        self._xyxy = np.concatenate([xy_main, xy_extra], axis=0) if n else np.zeros((0, 4), dtype=np.float64)
        self._conf = np.concatenate([cf_main, cf_extra]) if n else np.zeros(0, dtype=np.float64)
        self._main_mask = np.zeros(n, dtype=bool)
        self._main_mask[:n_main] = True

        if self._score_calib is not None:
            self._eff_high, self._eff_birth, self._eff_low = self._score_calib.next_thresholds(
                cf_main, dt=self._last_dt
            )
        else:
            self._eff_high = float(cfg.track_high_thresh)
            self._eff_birth = float(cfg.birth_conf_thresh)
            self._eff_low = float(cfg.track_low_thresh)
        self._eff_track_buffer = (
            max(1, int(round(float(cfg.buffer_seconds) * self.fps)))
            if float(cfg.buffer_seconds) > 0.0 else max(1, int(cfg.track_buffer))
        )

        f_main = dets.feat_reid if cfg.appearance_source == "reid" else None
        f_extra = (
            extra_dets.feat_reid
            if (cfg.appearance_source == "reid" and extra_dets is not None and n_extra > 0)
            else None
        )
        f_arr_m = np.asarray(f_main, dtype=np.float64) if f_main is not None else None
        f_arr_e = np.asarray(f_extra, dtype=np.float64) if f_extra is not None else None

        feat_mat = None
        present = np.zeros(n, dtype=bool)
        if n > 0 and (f_arr_m is not None or f_arr_e is not None):
            ref = f_arr_m if (f_arr_m is not None and f_arr_m.ndim == 2) else f_arr_e
            d_dim = int(ref.shape[1])
            if self._feat_dim == 0:
                self._feat_dim = d_dim
            elif self._feat_dim != d_dim:
                raise ValueError(f"特征维度不一致: {d_dim} != {self._feat_dim}")
            feat_mat = np.zeros((n, self._feat_dim), dtype=np.float64)
            if f_arr_m is not None and n_main > 0:
                if f_arr_m.shape != (n_main, self._feat_dim):
                    raise ValueError(f"主特征形状 {f_arr_m.shape} 与期望 {(n_main, self._feat_dim)} 不符")
                feat_mat[:n_main] = f_arr_m
                present[:n_main] = True
            if f_arr_e is not None and n_extra > 0:
                if f_arr_e.shape != (n_extra, self._feat_dim):
                    raise ValueError(f"附加特征形状 {f_arr_e.shape} 与期望 {(n_extra, self._feat_dim)} 不符")
                feat_mat[n_main:] = f_arr_e
                present[n_main:] = True

        self._app_ok = feat_mat is not None and cfg.appearance_source == "reid"
        self._feat_present = present
        if feat_mat is not None:
            norms = np.linalg.norm(feat_mat, axis=1)
            self._feat_valid = present & (norms >= _EPS_NORM)
            safe_norms = np.maximum(norms, 1e-12)
            self._feat_unit = feat_mat / safe_norms[:, None]
        else:
            self._feat_valid = np.zeros(n, dtype=bool)
            self._feat_unit = np.zeros((n, self._feat_dim), dtype=np.float64)

        self._safe_app = np.zeros(n, dtype=bool)
        if n_main > 0:
            area = np.maximum(xy_main[:, 2] - xy_main[:, 0], 0.0) * np.maximum(xy_main[:, 3] - xy_main[:, 1], 0.0)
            ix1 = np.maximum(xy_main[:, None, 0], xy_main[None, :, 0])
            iy1 = np.maximum(xy_main[:, None, 1], xy_main[None, :, 1])
            ix2 = np.minimum(xy_main[:, None, 2], xy_main[None, :, 2])
            iy2 = np.minimum(xy_main[:, None, 3], xy_main[None, :, 3])
            inter = np.maximum(ix2 - ix1, 0.0) * np.maximum(iy2 - iy1, 0.0)
            ioa = inter / np.maximum(area[:, None], 1e-12)
            if n_main > 1:
                higher = cf_main[None, :] > cf_main[:, None]
                max_ioa_higher = np.where(higher, ioa, 0.0).max(axis=1)
            else:
                max_ioa_higher = np.zeros(n_main, dtype=np.float64)
            safe_main = (cf_main >= cfg.app_update_min_conf) & (max_ioa_higher <= cfg.app_update_max_ioa)
            self._safe_app[:n_main] = safe_main

    def update(self, dets: DetFrame, *, gmc=None, dt: float = 1.0, extra_dets: DetFrame | None = None,
               mask_cues: dict | None = None):
        """Run one causal frame and return `[(track_id, xyxy float32, score), ...]`.

        `mask_cues` (optional dict `{"xyxy": (K,4) pixel boxes, "score": (K,) optional}`) is
        consumed ONLY when `cfg.mask_mix > 0`; at `mask_mix == 0.0` (default) it is ignored
        and outputs are bitwise identical to the pre-S4 tracker.
        """
        self._validate_config()
        self._last_dt = float(dt)
        self.frame_idx += 1
        cfg = self.cfg

        self._prepare_frame(dets, extra_dets)
        n = self._xyxy.shape[0]

        prev_tracks = list(self.tracks)
        self._matched = {}
        self._det_matched = set()

        # 1. GMC
        if cfg.gmc_enabled and gmc is not None:
            m = np.asarray(gmc, dtype=np.float64).reshape(2, 3)
            m_lin, t = m[:, :2], m[:, 2]
            for tr in prev_tracks:
                tr.kf.apply_gmc(m)
                tr.last_obs = _warp_xyxy(tr.last_obs, m_lin, t)
                tr.predicted_box = _warp_xyxy(tr.predicted_box, m_lin, t)

        # 2. Predict
        for tr in prev_tracks:
            tr.kf.predict(dt, miss_count=tr.misses, nonactive=(tr.state != "tracked"))
            tr.predicted_box = tr.kf.current_xyxy()
            tr.box = tr.predicted_box.copy()

        # 2.5 Optional causal SAM2 mask-box linking (computed ONCE over all prev_tracks so a
        # single mask cue cannot be claimed by tracks in two different pools). Skipped completely
        # when mask_mix == 0.0 to preserve exact legacy arithmetic and object paths.
        self._track_mask_boxes = {}
        if cfg.mask_mix > 0.0 and mask_cues is not None and prev_tracks:
            cue_xy = np.asarray(mask_cues.get("xyxy", np.zeros((0, 4))), dtype=np.float64).reshape(-1, 4)
            cue_sc = mask_cues.get("score", None)
            if cue_xy.shape[0] > 0:
                tb_all = np.stack([tr.predicted_box for tr in prev_tracks])
                tids_all = [int(tr.track_id) for tr in prev_tracks]
                linked = assign_mask_boxes(
                    tb_all, tids_all, cue_xy, cue_sc,
                    min_iou=float(cfg.mask_assign_min_iou),
                    min_cue_score=float(cfg.mask_min_cue_score),
                    quality_bonus=0.0,
                )
                self._track_mask_boxes = {tid: v[0] for tid, v in linked.items()}

        # 3. Association pools (register only)
        main_mask = self._main_mask
        conf_arr = self._conf
        high_ids = np.nonzero(main_mask & (conf_arr >= self._eff_high))[0]
        low_ids = np.nonzero(
            main_mask & (conf_arr >= self._eff_low) & (conf_arr < self._eff_high)
        )[0]
        extra_ids = np.nonzero((~main_mask) & (conf_arr >= self._eff_low))[0]

        mature = sorted(
            (tr for tr in prev_tracks if tr.history_count >= cfg.min_track_len),
            key=lambda tr: tr.track_id,
        )
        new_pool = sorted(
            (tr for tr in prev_tracks if tr.history_count < cfg.min_track_len),
            key=lambda tr: tr.track_id,
        )

        main_dets = (
            np.concatenate([high_ids, low_ids, extra_ids]).astype(int)
            if n else np.zeros(0, dtype=int)
        )
        low_mask = (
            np.concatenate([
                np.zeros(len(high_ids), dtype=bool),
                np.ones(len(low_ids), dtype=bool),
                np.zeros(len(extra_ids), dtype=bool),
            ])
            if len(main_dets) else np.zeros(0, dtype=bool)
        )
        extra_mask = (
            np.concatenate([
                np.zeros(len(high_ids) + len(low_ids), dtype=bool),
                np.ones(len(extra_ids), dtype=bool),
            ])
            if len(main_dets) else np.zeros(0, dtype=bool)
        )
        kinds_main = ["high"] * len(high_ids) + ["low"] * len(low_ids) + ["extra"] * len(extra_ids)
        pairs = self._match_pool(
            mature, main_dets, cfg.init_match_thr,
            apply_penalty_low=True, low_mask=low_mask, extra_mask=extra_mask,
        )
        self._register(mature, main_dets, pairs, kinds_main)

        if new_pool and len(high_ids):
            rem_high = np.array(
                [int(di) for di in high_ids if int(di) not in self._det_matched], dtype=int
            )
            if len(rem_high):
                lm_h = np.zeros(len(rem_high), dtype=bool)
                kinds_h = ["high"] * len(rem_high)
                pairs = self._match_pool(
                    new_pool, rem_high, cfg.init_match_thr,
                    apply_penalty_low=False, low_mask=lm_h, extra_mask=None,
                )
                self._register(new_pool, rem_high, pairs, kinds_h)

        # 4. Unified apply matches
        self._apply_matches(prev_tracks, dt)

        # 5. Birth (high main dets only)
        self._birth(high_ids)

        # 6. Lifecycle on unmatched prev_tracks
        remove = set()
        for tr in prev_tracks:
            if tr.track_id in self._matched:
                continue
            if tr.history_count < cfg.min_track_len:
                if cfg.strict_new_removal:
                    remove.add(tr.track_id)
                else:
                    tr.misses += 1
            else:
                tr.misses += 1
                tr.box = tr.predicted_box.copy()
                if tr.misses > self._eff_track_buffer:
                    remove.add(tr.track_id)
                elif tr.misses > cfg.max_output_misses:
                    tr.state = "lost"
                else:
                    tr.state = "tracked"
        if remove:
            self.tracks = [tr for tr in self.tracks if tr.track_id not in remove]
        self.tracks.sort(key=lambda tr: tr.track_id)

        # 7. Output
        out = []
        for tr in self.tracks:
            if tr.state == "tracked" and tr.misses <= cfg.max_output_misses:
                out.append((int(tr.track_id), np.asarray(tr.box, dtype=np.float32).copy(), float(tr.score)))
        return out

    def _build_cost(self, tracks, det_ids, *, apply_penalty_low=False,
                    low_mask=None, extra_mask=None, extra_iou_floor=0.0):
        """Build `(cost, gate)` on internal concatenated det indices `det_ids`."""
        cfg = self.cfg
        n_t, n_d = len(tracks), len(det_ids)
        cost = np.ones((n_t, n_d), dtype=np.float64)
        gate = np.zeros((n_t, n_d), dtype=bool)
        if n_t == 0 or n_d == 0:
            return cost, gate

        tb = np.stack([tr.predicted_box for tr in tracks])
        db = self._xyxy[det_ids]
        iou = _iou_matrix(tb, db)
        if cfg.hmiou_strength > 0.0:
            h_ratio = _h_ratio_matrix(tb, db)
            iou_eff = iou * ((1.0 - cfg.hmiou_strength) + cfg.hmiou_strength * h_ratio)
        else:
            iou_eff = iou
        d_geo = 1.0 - iou_eff
        if cfg.mask_mix > 0.0 and self._track_mask_boxes:
            tids_here = [int(tr.track_id) for tr in tracks]
            d_geo = blend_geometry_cost(d_geo, self._track_mask_boxes, tids_here, db, mask_mix=cfg.mask_mix)

        app_active = self._app_ok and cfg.w_app > 0.0 and cfg.appearance_source != "none"
        d_app = np.zeros((n_t, n_d), dtype=np.float64)
        app_valid = np.zeros((n_t, n_d), dtype=bool)
        if app_active and self._feat_dim > 0:
            u_tracks = np.zeros((n_t, self._feat_dim), dtype=np.float64)
            has_tr = np.zeros(n_t, dtype=bool)
            for i, tr in enumerate(tracks):
                if tr.feat is not None and len(tr.feat) == self._feat_dim:
                    v = np.asarray(tr.feat, dtype=np.float64)
                    nrm = float(np.linalg.norm(v))
                    if nrm >= _EPS_NORM:
                        u_tracks[i] = v / nrm
                        has_tr[i] = True
            det_u = self._feat_unit[det_ids]
            det_v = self._feat_valid[det_ids]
            sim = u_tracks @ det_u.T
            app_valid = has_tr[:, None] & det_v[None, :]
            d_app = np.where(app_valid, np.clip(1.0 - sim, 0.0, 1.0), 0.0)

        av = app_valid.copy()
        if low_mask is not None and cfg.no_app_on_low:
            av &= ~np.asarray(low_mask, dtype=bool)[None, :]

        det_conf = self._conf[det_ids]
        d_conf = np.zeros((n_t, n_d), dtype=np.float64)
        for i, tr in enumerate(tracks):
            hist = tr.conf_hist
            last = hist[-1]
            pred = float(np.clip(last + (last - hist[-2]), 0.0, 1.0)) if len(hist) >= 2 else last
            d_conf[i] = np.abs(pred - det_conf)

        d_angle_term = np.zeros((n_t, n_d), dtype=np.float64)
        if cfg.w_angle > 0.0:
            det_c = np.stack([(db[:, 0] + db[:, 2]) * 0.5, (db[:, 1] + db[:, 3]) * 0.5], axis=1)
            tr_c = np.stack([(tb[:, 0] + tb[:, 2]) * 0.5, (tb[:, 1] + tb[:, 3]) * 0.5], axis=1)
            d_angle = np.full((n_t, n_d), 0.5, dtype=np.float64)
            for i, tr in enumerate(tracks):
                vel = np.array([float(tr.kf.x[4]), float(tr.kf.x[5])], dtype=np.float64)
                vn = float(np.linalg.norm(vel))
                if vn < 1e-6:
                    continue
                u = vel / vn
                to_d = det_c - tr_c[i]
                tn = np.linalg.norm(to_d, axis=1)
                valid = tn >= 1e-12
                cosv = np.zeros(n_d, dtype=np.float64)
                cosv[valid] = (to_d[valid] @ u) / tn[valid]
                d_angle[i] = 0.5 * (1.0 - np.clip(cosv, -1.0, 1.0))
            d_angle_term = d_angle * det_conf[None, :] if cfg.angle_conf_scale else d_angle

        iou_floor = max(float(cfg.iou_min_gate), float(extra_iou_floor))
        gate = iou >= iou_floor

        if cfg.normalize_cost_weights:
            num = cfg.w_iou * d_geo
            den = np.full((n_t, n_d), cfg.w_iou, dtype=np.float64)
            if app_active:
                avf = av.astype(np.float64)
                num = num + cfg.w_app * d_app * avf
                den = den + cfg.w_app * avf
            if cfg.w_conf > 0.0:
                num = num + cfg.w_conf * d_conf
                den = den + cfg.w_conf
            if cfg.w_angle > 0.0:
                num = num + cfg.w_angle * d_angle_term
                den = den + cfg.w_angle
            out_c = np.where(den > 0.0, num / np.maximum(den, 1e-12), d_geo)
        else:
            out_c = cfg.w_iou * d_geo
            if app_active:
                out_c = out_c + cfg.w_app * d_app * av.astype(np.float64)
            if cfg.w_conf > 0.0:
                out_c = out_c + cfg.w_conf * d_conf
            if cfg.w_angle > 0.0:
                out_c = out_c + cfg.w_angle * d_angle_term

        if apply_penalty_low and low_mask is not None and n_d:
            out_c = out_c + np.where(np.asarray(low_mask, dtype=bool), float(cfg.penalty_low), 0.0)[None, :]
        if extra_mask is not None and n_d and np.any(extra_mask):
            out_c = out_c + np.where(np.asarray(extra_mask, dtype=bool), float(cfg.penalty_extra), 0.0)[None, :]

        cost = np.where(gate, np.clip(out_c, 0.0, 0.999999), 1.0)
        return cost, gate

    def _match_pool(self, tracks, det_ids, max_cost, *, apply_penalty_low=False,
                    low_mask=None, extra_mask=None):
        det_ids = np.asarray(det_ids, dtype=int).reshape(-1)
        if not tracks or len(det_ids) == 0:
            return []
        cost, gate = self._build_cost(
            tracks, det_ids,
            apply_penalty_low=apply_penalty_low, low_mask=low_mask, extra_mask=extra_mask,
        )
        if self.cfg.assoc_mode == "hungarian":
            big = np.where(gate, cost, 1e6)
            r, c = linear_sum_assignment(big)
            return [(int(i), int(j)) for i, j in zip(r, c)
                    if gate[i, j] and cost[i, j] <= max_cost]
        return _peel_mutual(cost, gate, max_cost, self.cfg.reduce_step)

    def _register(self, tracks, det_ids, pairs, kinds):
        for i, j in pairs:
            tr = tracks[i]
            if tr.track_id in self._matched:
                continue
            di = int(det_ids[j])
            if di in self._det_matched:
                continue
            self._matched[tr.track_id] = (di, kinds[j])
            self._det_matched.add(di)

    def _apply_matches(self, prev_tracks, dt):
        cfg = self.cfg
        app_active = self._app_ok and cfg.w_app > 0.0 and cfg.appearance_source != "none"
        for tr in sorted(prev_tracks, key=lambda t: t.track_id):
            if tr.track_id not in self._matched:
                continue
            di, kind = self._matched[tr.track_id]
            c = float(self._conf[di])
            box = self._xyxy[di]
            conf_arg = c if cfg.nsa_conf_enabled else None
            tr.kf.correct(box, conf=conf_arg, r_scale=1.0)
            tr.box = tr.kf.current_xyxy()
            tr.predicted_box = tr.box.copy()
            tr.history_count += 1
            tr.misses = 0
            tr.score = c
            tr.conf_hist.append(c)
            del tr.conf_hist[:-_CONF_HIST_MAX]
            tr.obs_history.append((self.frame_idx, tr.box.copy()))
            del tr.obs_history[:-_OBS_HIST_MAX]
            tr.last_obs = box.copy()
            if tr.history_count >= cfg.min_track_len:
                tr.state = "tracked"
            elif tr.state != "tracked":
                tr.state = "new"

            if (
                app_active and self._feat_valid[di] and self._safe_app[di]
                and c >= cfg.app_update_min_conf and kind != "extra"
                and (kind != "low" or cfg.app_update_on_low)
            ):
                u = self._feat_unit[di]
                if tr.feat is None:
                    tr.feat = u.copy()
                else:
                    score_clipped = min(max(c, 0.0), 1.0)
                    beta = float(cfg.ema_alpha) + (1.0 - float(cfg.ema_alpha)) * (1.0 - score_clipped)
                    v = beta * tr.feat + (1.0 - beta) * u
                    nrm = float(np.linalg.norm(v))
                    tr.feat = v / max(nrm, 1e-12)

    def _birth(self, high_ids):
        cfg = self.cfg
        cands = [int(di) for di in high_ids if int(di) not in self._det_matched]
        cands.sort(key=lambda di: (-float(self._conf[di]), di))
        for di in cands:
            c = float(self._conf[di])
            if c < self._eff_birth:
                continue
            pool = []
            if cfg.tai_enabled and self.tracks:
                pool = (
                    [tr for tr in self.tracks if tr.misses == 0 and tr.state in ("tracked", "new")]
                    if cfg.tai_active_only else self.tracks
                )
            if pool:
                cand = self._xyxy[di].reshape(1, 4)
                ious = _iou_matrix(cand, np.stack([tr.box for tr in pool]))[0]
                overlappers = [tr for tr, v in zip(pool, ious >= cfg.tai_iou_thresh) if v]
                if overlappers:
                    exempt = False
                    if cfg.tai_app_exempt_sim > 0.0 and self._app_ok and self._feat_valid[di]:
                        q = self._feat_unit[di]
                        ok = True
                        for tr in overlappers:
                            if tr.feat is None:
                                ok = False
                                break
                            sim = float(np.dot(tr.feat, q))
                            if sim >= cfg.tai_app_exempt_sim:
                                ok = False
                                break
                        exempt = ok
                    if not exempt:
                        continue
            kf = self._new_kf()
            tr = _STrack(self._next_id, kf, self._xyxy[di], self.frame_idx, c, cfg.min_track_len)
            self._next_id += 1
            if self._app_ok and self._feat_valid[di]:
                tr.feat = self._feat_unit[di].copy()
            self.tracks.append(tr)
