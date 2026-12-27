# -*- coding: utf-8 -*-
"""Unit tests for dual-NMS pool difference (`extra_dets`) construction."""
from __future__ import annotations

import numpy as np
import pytest

from tests._runtime_checks import assert_import_clean
from benchmark.mot_v2_types import DetFrame
from benchmark.mot_v2_dual_pool import compute_extra_det_frame, iou_matrix_xyxy


def test_import_clean():
    assert_import_clean(["benchmark.mot_v2_dual_pool"], ["torch", "cv2", "ultralytics", "transformers", "sklearn", "trackeval"])


def test_dedup_exact_math_and_feat_alignment():
    # main has 2 boxes; pool95 has 4 boxes: b0 same as main0 (IoU 1), b1 shifted (IoU ~0.43 with main1 -> kept if thr 0.8),
    # b2 identical to main1 (IoU 1), b3 far away (new candidate kept)
    m_xy = np.array([[0, 0, 10, 10], [20, 0, 30, 10]], dtype=np.float32)
    m_cf = np.array([0.8, 0.7], dtype=np.float32)
    p_xy = np.array([[0, 0, 10, 10], [22, 0, 32, 10], [20, 0, 30, 10], [50, 50, 60, 60]], dtype=np.float32)
    p_cf = np.array([0.8, 0.35, 0.7, 0.2], dtype=np.float32)
    p_feat = np.arange(4 * 4, dtype=np.float32).reshape(4, 4)
    main = DetFrame(xyxy=m_xy, conf=m_cf, feat_reid=np.ones((2, 4), dtype=np.float32))
    p95 = DetFrame(xyxy=p_xy, conf=p_cf, feat_reid=p_feat)

    ex = compute_extra_det_frame(main, p95, dedup_iou_thr=0.99)
    # b0 (IoU 1) and b2 (IoU 1) excluded; b1 and b3 kept in original pool95 order
    assert ex.xyxy.tolist() == p_xy[[1, 3]].tolist()
    assert np.allclose(ex.conf, p_cf[[1, 3]])
    assert np.array_equal(ex.feat_reid, p_feat[[1, 3]])

    # Threshold sensitivity pre-pinned: with dedup_iou_thr=0.3 b1 overlaps main1 with IoU = 8*10/(10*10 + 10*10 - 80) = 80/120 = 0.6667 >= 0.3 -> also excluded
    ex_strict = compute_extra_det_frame(main, p95, dedup_iou_thr=0.3)
    assert ex_strict.xyxy.shape[0] == 1 and ex_strict.xyxy[0].tolist() == p_xy[3].tolist()

    # Empty pool95 -> empty DetFrame with valid shape and no crash
    e = compute_extra_det_frame(main, DetFrame(xyxy=np.zeros((0, 4), dtype=np.float32), conf=np.zeros(0, dtype=np.float32)), dedup_iou_thr=0.99)
    assert e.xyxy.shape == (0, 4) and e.conf.shape == (0,) and e.feat_reid is None

    # Empty main -> all pool95 kept
    allk = compute_extra_det_frame(DetFrame(xyxy=np.zeros((0, 4)), conf=np.zeros(0)), p95, dedup_iou_thr=0.99)
    assert allk.xyxy.shape == (4, 4) and np.array_equal(allk.feat_reid, p_feat)


def test_threshold_validation_before_empty():
    with pytest.raises(ValueError):
        compute_extra_det_frame(DetFrame(xyxy=np.zeros((0, 4)), conf=np.zeros(0)), DetFrame(xyxy=np.zeros((0, 4)), conf=np.zeros(0)), dedup_iou_thr=0.0)
    with pytest.raises(ValueError):
        compute_extra_det_frame(DetFrame(xyxy=np.zeros((0, 4)), conf=np.zeros(0)), DetFrame(xyxy=np.zeros((0, 4)), conf=np.zeros(0)), dedup_iou_thr=1.2)


def test_system_tracker_accepts_extra_detframe_end_to_end():
    from benchmark.mot_v2_proto.system_tracker import SystemMotConfig, SystemMotTracker

    cfg = SystemMotConfig(
        score_calib_enabled=False, track_high_thresh=0.5, birth_conf_thresh=0.6, track_low_thresh=0.1,
        min_track_len=1, strict_new_removal=False, w_app=0.5, no_app_on_low=False, penalty_extra=0.4,
    )
    rng = np.random.default_rng(0)
    t_main = SystemMotTracker(cfg, 200, 200, fps=20.0)
    t_with_extra = SystemMotTracker(cfg, 200, 200, fps=20.0)
    for t in range(6):
        x = 20 + 8 * t
        main_xy = np.array([[x, 20, x + 20, 50]], dtype=np.float32)
        main_feat = np.array([[1.0, 0.0, 0.0, 0.0]], dtype=np.float32)
        d_main = DetFrame(xyxy=main_xy, conf=np.array([0.8], dtype=np.float32), feat_reid=main_feat)
        # extra candidate near main but offset by 3 px with slightly lower score
        p95_xy = np.array([[x, 20, x + 20, 50], [x + 3, 20, x + 23, 50]], dtype=np.float32)
        p95_cf = np.array([0.8, 0.4], dtype=np.float32)
        p95_feat = np.array([[1.0, 0.0, 0.0, 0.0], [0.95, 0.05, 0.0, 0.0]], dtype=np.float32)
        extra = compute_extra_det_frame(d_main, DetFrame(xyxy=p95_xy, conf=p95_cf, feat_reid=p95_feat), dedup_iou_thr=0.99)
        assert extra.xyxy.shape[0] == 1 and extra.feat_reid.shape == (1, 4)
        r1 = t_main.update(d_main)
        r2 = t_with_extra.update(d_main, extra_dets=extra)
        assert len(r1) == len(r2) == 1 and r1[0][0] == r2[0][0]  # extra candidate never births a second track

def test_run_tracker_with_cues_parity_and_routing():
    from benchmark.mot_v2_dual_pool import run_tracker_with_cues
    from benchmark.mot_v2_eval import run_tracker_sequence
    from benchmark.mot_v2_types import SequenceInput, SeqMeta
    from benchmark.mot_v2_proto.system_tracker import SystemMotConfig, SystemMotTracker

    L = 8
    dets = []
    for t in range(L):
        x = 10 + 5 * t
        dets.append(DetFrame(xyxy=np.array([[x, 20, x + 20, 60], [100, 50, 130, 110]], dtype=np.float32),
                             conf=np.array([0.9, 0.4], dtype=np.float32),
                             feat_reid=np.array([[1, 0, 0, 0], [0, 1, 0, 0]], dtype=np.float32)))
    meta = SeqMeta("syn", 200, 200, L, 20.0)
    seq = SequenceInput(meta=meta, dets=dets, gmc=None)

    cfg = SystemMotConfig(score_calib_enabled=False, track_high_thresh=0.6, birth_conf_thresh=0.7, track_low_thresh=0.1)
    r1 = run_tracker_sequence(SystemMotTracker(cfg, 200, 200, 20.0), seq)
    r2 = run_tracker_with_cues(SystemMotTracker(cfg, 200, 200, 20.0), seq)
    assert r1 == r2, "No-cue delegation must equal run_tracker_sequence exactly"

    # Routing check: pass custom mask_cue_frames & extra_frames to recording stub tracker
    calls = []

    class RecTracker:
        def reset(self):
            calls.clear()

        def update(self, dets, *, gmc=None, dt=1.0, extra_dets=None, mask_cues=None):
            calls.append((gmc, dt, extra_dets, mask_cues))
            return [(99, np.array([-5.0, -5.0, 15.0, 25.0]), 0.77)]

    extra_frames = [DetFrame(xyxy=np.zeros((0, 4), dtype=np.float32), conf=np.zeros(0, dtype=np.float32)) for _ in range(L)]
    mc_frames = [{"xyxy": np.array([[t, t, t + 10, t + 10]], dtype=np.float32), "score": np.array([1.0], dtype=np.float32)} for t in range(L)]
    rows = run_tracker_with_cues(RecTracker(), seq, extra_frames=extra_frames, mask_cue_frames=mc_frames)
    assert len(calls) == L and calls[3][2] is extra_frames[3] and calls[5][3] is mc_frames[5]
    assert len(rows) == L and rows[0] == (1, 99, 0.0, 0.0, 15.0, 25.0, 0.77)  # im_clip clips negative coords identically