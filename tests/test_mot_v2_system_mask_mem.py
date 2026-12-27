# -*- coding: utf-8 -*-
"""Unit tests for SystemMotTracker causal SAM2 mask-cue integration (S4, default off bitwise-equal)."""
from __future__ import annotations

import numpy as np
import pytest

from benchmark.mot_v2_types import DetFrame
from benchmark.mot_v2_proto.system_tracker import SystemMotConfig, SystemMotTracker


def _mk_frame_dets(t: int, rng: np.random.Generator) -> tuple[DetFrame, object]:
    boxes, confs, feats = [], [], []
    for oid in range(3):
        cx = 40.0 + oid * 80 + 2.0 * t
        cy = 60.0 + 5.0 * np.sin(0.2 * t + oid)
        boxes.append([cx - 12, cy - 30, cx + 12, cy + 30])
        confs.append(0.85 if t % 7 != 3 else 0.2)
        v = np.array([1.0, 0.1 * oid, 0.05 * oid, 0.0], dtype=np.float32)
        feats.append(v / np.linalg.norm(v))
    d = DetFrame(xyxy=np.asarray(boxes, dtype=np.float32), conf=np.asarray(confs, dtype=np.float32), feat_reid=np.asarray(feats, dtype=np.float32))
    g = np.array([[1.0, 0.0, 0.3], [0.0, 1.0, -0.2]], dtype=np.float64)
    return d, g


def test_default_mask_off_ignores_mask_cues_bitwise():
    base_cfg = dict(
        score_calib_enabled=True, track_high_thresh=0.6, birth_conf_thresh=0.7, track_low_thresh=0.1,
        min_track_len=2, w_app=0.5, w_iou=0.5, w_conf=0.1, no_app_on_low=False,
    )
    t1 = SystemMotTracker(SystemMotConfig(**base_cfg), 640, 360, fps=20.0)
    t2 = SystemMotTracker(SystemMotConfig(**base_cfg, mask_mix=0.0), 640, 360, fps=20.0)
    rng = np.random.default_rng(123)
    for t in range(25):
        d, g = _mk_frame_dets(t, rng)
        mc = {"xyxy": np.array([[10, 10, 40, 80], [200, 20, 240, 90]], dtype=np.float32), "score": np.array([0.9, 0.8], dtype=np.float32)}
        r1 = t1.update(d, gmc=g, dt=1.0)
        r2 = t2.update(d, gmc=g, dt=1.0, mask_cues=mc)
        assert len(r1) == len(r2)
        for (id1, b1, s1), (id2, b2, s2) in zip(r1, r2):
            assert id1 == id2 and s1 == s2 and np.array_equal(b1, b2), f"Default mask_mix=0 changed output at frame {t}"


def test_mask_mix_changes_cost_as_expected_via_public_update():
    # Two detections on frame 1 after birth on frame 0: D1 closer to KF box, D2 closer to SAM2 mask box.
    # With mask_mix=0 tracker matches D1; with high mask_mix=0.95 and mask cue box placed on D2, tracker matches D2.
    # Control: keep w_app=0, w_conf=0, w_angle=0, hmiou_strength=0 so geometry cost is pure IoU distance, fixed weights.
    common = dict(
        score_calib_enabled=False, track_high_thresh=0.5, birth_conf_thresh=0.6, track_low_thresh=0.1,
        min_track_len=1, w_app=0.0, w_conf=0.0, w_angle=0.0, hmiou_strength=0.0,
        w_iou=1.0, penalty_low=0.0, penalty_extra=0.4, init_match_thr=0.99, reduce_step=0.5,
        iou_min_gate=0.05, strict_new_removal=True, gmc_enabled=False, appearance_source="none",
    )
    d0 = DetFrame(xyxy=np.array([[100, 50, 120, 110]], dtype=np.float32), conf=np.array([0.9], dtype=np.float32))
    # KF predicted at frame 1 ~ [100,50,120,110]; D1 at [102,50,122,110] (higher KF IoU); D2 at [124,50,144,110]
    # SAM2 mask box placed right on D2 [123,50,143,110] so IoU(D2, mask_box) >> IoU(D1, mask_box)
    # D1=[102..122] KF IoU ~ 0.818 (d_kf=0.182), mask IoU ~ 0.48 -> blended cost ~0.50
    # D2=[96..116]  KF IoU ~ 0.667 (d_kf=0.333, passes iou_min_gate=0.05), mask IoU ~ 0.90 -> blended cost ~0.11
    d1 = DetFrame(xyxy=np.array([[102, 50, 122, 110], [96, 50, 116, 110]], dtype=np.float32), conf=np.array([0.91, 0.85], dtype=np.float32))
    mc = {"xyxy": np.array([[95, 50, 115, 110]], dtype=np.float32), "score": np.array([1.0], dtype=np.float32)}

    t_kf = SystemMotTracker(SystemMotConfig(**common, mask_mix=0.0), 640, 360, fps=20.0)
    t_kf.update(d0)
    out_kf = t_kf.update(d1, mask_cues=mc)
    row_kf = [r for r in out_kf if r[0] == 1]
    assert len(row_kf) == 1
    # Track id 1 must match D1 (left near 102) under pure KF cost
    assert abs(float(row_kf[0][1][0]) - 102.0) < 3.0, f"Expected KF-only track 1 to match D1: {row_kf}"

    t_m = SystemMotTracker(SystemMotConfig(**common, mask_mix=0.95, mask_assign_min_iou=0.05), 640, 360, fps=20.0)
    t_m.update(d0)
    out_m = t_m.update(d1, mask_cues=mc)
    row_m = [r for r in out_m if r[0] == 1]
    assert len(row_m) == 1
    assert abs(float(row_m[0][1][0]) - 96.0) < 3.0, f"Expected mask-guided track 1 to match D2: {row_m}"


def test_mask_config_validation_and_reset_clears_state():
    for bad in (-0.01, 1.5):
        t = SystemMotTracker(SystemMotConfig(mask_mix=bad), 100, 100, fps=20.0)
        with pytest.raises(ValueError, match="mask_mix"):
            t.update(DetFrame(xyxy=np.zeros((0, 4), dtype=np.float32), conf=np.zeros(0, dtype=np.float32)))

    cfg = SystemMotConfig(score_calib_enabled=False, min_track_len=1, mask_mix=0.5)
    t1 = SystemMotTracker(cfg, 200, 200, fps=20.0)
    t2 = SystemMotTracker(cfg, 200, 200, fps=20.0)
    d = DetFrame(xyxy=np.array([[10, 10, 30, 50]], dtype=np.float32), conf=np.array([0.9], dtype=np.float32))
    mc = {"xyxy": np.array([[10, 10, 30, 50]], dtype=np.float32), "score": np.array([1.0], dtype=np.float32)}
    t1.update(d, mask_cues=mc)
    t1.reset()
    t2.reset()
    # After reset with no mask_cues, both fresh trackers behave identically (no stale _track_mask_boxes leak)
    r1 = [t1.update(d)]
    r2 = [t2.update(d)]
    for a, b in zip(r1[0], r2[0]):
        assert a[0] == b[0] and np.array_equal(a[1], b[1]) and a[2] == b[2]
