# -*- coding: utf-8 -*-
"""Clean-room SystemMotTracker contract unit tests (pure synthetic, CPU)."""
from __future__ import annotations

import numpy as np
import pytest

from tests._runtime_checks import assert_import_clean
from benchmark.mot_v2_types import DetFrame
from benchmark.mot_v2_proto.system_tracker import (
    SystemMotConfig,
    SystemMotTracker,
    _h_ratio_matrix,
    _iou_matrix,
)
from benchmark.mot_v2_proto.consensus_tracker import _h_ratio_matrix as ref_h, _iou_matrix as ref_iou


def _det(boxes, confs, feats=None):
    xyxy = np.asarray(boxes, dtype=np.float32).reshape(-1, 4)
    conf = np.asarray(confs, dtype=np.float32).reshape(-1)
    ft = np.asarray(feats, dtype=np.float32) if feats is not None else None
    return DetFrame(xyxy=xyxy, conf=conf, feat_reid=ft)


def _empty(feat_dim=None):
    ft = np.zeros((0, feat_dim), dtype=np.float32) if feat_dim is not None else None
    return DetFrame(xyxy=np.zeros((0, 4), dtype=np.float32), conf=np.zeros(0, dtype=np.float32), feat_reid=ft)


def _assert_out_eq(a, b):
    assert len(a) == len(b)
    for (ia, ba, sa), (ib, bb, sb) in zip(a, b):
        assert ia == ib and sa == sb and np.array_equal(ba, bb)


def test_defaults_and_invalid_config_raise():
    cfg = SystemMotConfig()
    assert cfg.no_app_on_low is False
    assert cfg.normalize_cost_weights is False
    assert cfg.ema_alpha == 0.95
    assert cfg.strict_new_removal is True
    assert cfg.tai_active_only is True
    assert cfg.min_track_len == 2
    assert cfg.max_output_misses == 0

    for kw in ({"assoc_mode": "bad"}, {"appearance_source": "bad"}, {"ema_alpha": 1.0},
               {"ema_alpha": -0.1}, {"max_output_misses": -1}, {"min_track_len": 0}):
        trk = SystemMotTracker(SystemMotConfig(**kw), 640, 480)
        with pytest.raises(ValueError):
            trk.update(_empty())


def test_geometry_helpers_match_reference():
    rng = np.random.default_rng(0)
    a = rng.uniform(0, 100, size=(7, 4))
    a[:, 2] += a[:, 0] + 10
    a[:, 3] += a[:, 1] + 20
    b = rng.uniform(0, 100, size=(5, 4))
    b[:, 2] += b[:, 0] + 10
    b[:, 3] += b[:, 1] + 20
    assert np.allclose(_iou_matrix(a, b), ref_iou(a, b), rtol=0.0, atol=1e-15)
    assert np.allclose(_h_ratio_matrix(a, b), ref_h(a, b), rtol=0.0, atol=1e-15)


def test_slow_ema_exact_formula_and_birth_init():
    cfg = SystemMotConfig(
        min_track_len=2, score_calib_enabled=False, gmc_enabled=False, tai_enabled=False,
        appearance_source="reid", ema_alpha=0.95, app_update_min_conf=0.1,
    )
    trk = SystemMotTracker(cfg, 640, 480, fps=20.0)
    u1 = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    u2 = np.array([0.0, 1.0, 0.0], dtype=np.float32)
    trk.update(_det([[100, 100, 140, 180]], [0.9], [u1]))
    assert len(trk.tracks) == 1
    np.testing.assert_allclose(trk.tracks[0].feat, np.array([1.0, 0.0, 0.0]), rtol=0, atol=1e-12)
    assert trk.tracks[0].birth_frame == 1

    trk.update(_det([[100, 100, 140, 180]], [0.8], [u2]))
    c_f32 = float(np.float32(0.8))
    beta_f32 = 0.95 + (1.0 - 0.95) * (1.0 - c_f32)
    expected = beta_f32 * np.array([1.0, 0.0, 0.0]) + (1.0 - beta_f32) * np.array([0.0, 1.0, 0.0])
    expected = expected / np.linalg.norm(expected)
    np.testing.assert_allclose(trk.tracks[0].feat, expected, rtol=0, atol=1e-12)
    assert abs(float(np.linalg.norm(trk.tracks[0].feat)) - 1.0) < 1e-12


def test_app_update_gating_low_and_extra_and_penalty():
    def run_low(flag):
        cfg = SystemMotConfig(
            min_track_len=1, score_calib_enabled=False, gmc_enabled=False, tai_enabled=False,
            track_high_thresh=0.7, track_low_thresh=0.1, app_update_on_low=flag,
            app_update_min_conf=0.1, app_update_max_ioa=0.5, appearance_source="reid",
        )
        trk = SystemMotTracker(cfg, 640, 480)
        u1 = np.array([1.0, 0.0], dtype=np.float32)
        u2 = np.array([1.0, 0.2], dtype=np.float32)
        trk.update(_det([[100, 100, 140, 180]], [0.9], [u1]))
        before = trk.tracks[0].feat.copy()
        trk.update(_det([[100, 100, 140, 180]], [0.3], [u2]))
        return before, trk.tracks[0].feat, trk

    b0, a0, t0 = run_low(False)
    assert np.array_equal(b0, a0), "低分匹配在 app_update_on_low=False 时不得更新外观 EMA"
    assert t0.tracks[0].history_count == 2 and t0.tracks[0].misses == 0
    b1, a1, _ = run_low(True)
    assert not np.array_equal(b1, a1)

    # extra_dets never birth even with very high conf
    t2 = SystemMotTracker(SystemMotConfig(
        min_track_len=1, score_calib_enabled=False, gmc_enabled=False, tai_enabled=False,
        track_high_thresh=0.7, track_low_thresh=0.1,
    ), 640, 480)
    out0 = t2.update(_empty(), extra_dets=_det([[100, 100, 140, 180]], [0.95], [np.array([1.0, 0.0])]))
    assert out0 == [] and t2.tracks == [], "extra_dets 即使高分也绝不能触发出生"

    # extra match never updates EMA
    u1 = np.array([1.0, 0.0])
    t4 = SystemMotTracker(SystemMotConfig(
        min_track_len=1, score_calib_enabled=False, gmc_enabled=False, tai_enabled=False,
        track_high_thresh=0.7, track_low_thresh=0.1, penalty_extra=0.2,
        app_update_min_conf=0.1, appearance_source="reid", init_match_thr=0.7,
    ), 640, 480)
    t4.update(_det([[100, 100, 140, 180]], [0.9], [u1]))
    fb4 = t4.tracks[0].feat.copy()
    t4.update(_empty(), extra_dets=_det([[100, 100, 140, 180]], [0.5], [u1]))
    assert any(v[1] == "extra" for v in t4._matched.values()), f"extra det 应已匹配: {t4._matched}"
    assert np.array_equal(fb4, t4.tracks[0].feat), "extra 匹配绝不能更新外观 EMA"

    # penalty_extra exact linear difference in _build_cost
    t5 = SystemMotTracker(SystemMotConfig(
        min_track_len=1, score_calib_enabled=False, appearance_source="reid", w_angle=0.0,
        penalty_extra=0.35, normalize_cost_weights=False,
    ), 640, 480)
    t5.update(_det([[100, 100, 140, 180]], [0.9], [u1]))
    trs = list(t5.tracks)
    t5._xyxy = np.array([[100, 100, 140, 180], [100, 100, 140, 180]], dtype=np.float64)
    t5._conf = np.array([0.9, 0.9])
    t5._feat_unit = np.array([[1.0, 0.0], [1.0, 0.0]])
    t5._feat_valid = np.array([True, True])
    t5._app_ok = True
    t5._feat_dim = 2
    c, g = t5._build_cost(trs, [0, 1], apply_penalty_low=True,
                          low_mask=np.array([False, False]), extra_mask=np.array([False, True]))
    assert g[0, 0] and g[0, 1]
    assert abs((c[0, 1] - c[0, 0]) - 0.35) < 1e-12


def test_cost_formula_fixed_normalized_and_no_app_on_low():
    u1 = np.array([1.0, 0.0], dtype=np.float32)
    cfg = SystemMotConfig(
        min_track_len=1, score_calib_enabled=False, gmc_enabled=False, tai_enabled=False,
        appearance_source="reid", hmiou_strength=0.0, w_iou=0.5, w_app=0.4, w_conf=0.2,
        w_angle=0.0, normalize_cost_weights=False, penalty_low=0.15, penalty_extra=0.0,
    )
    trk = SystemMotTracker(cfg, 640, 480)
    trk.update(_det([[100, 100, 140, 180]], [0.9], [u1]))
    trs = list(trk.tracks)
    trs[0].predicted_box = np.array([100.0, 100.0, 140.0, 180.0])
    trs[0].conf_hist = [0.9]
    trk._xyxy = np.array([[110.0, 100.0, 150.0, 180.0], [115.0, 100.0, 155.0, 180.0]])
    trk._conf = np.array([0.8, 0.3])
    trk._feat_unit = np.array([[1.0, 0.0], [0.0, 1.0]])
    trk._feat_valid = np.array([True, True])
    trk._app_ok = True

    c_fix, _ = trk._build_cost(trs, [0, 1], apply_penalty_low=True, low_mask=np.array([False, True]))
    exp0 = 0.5 * (1 - 30 / 50) + 0.0 + 0.2 * 0.1
    exp1 = 0.5 * (1 - 25 / 55) + 0.4 * 1.0 + 0.2 * 0.6 + 0.15
    assert abs(c_fix[0, 0] - exp0) < 1e-12 and abs(c_fix[0, 1] - exp1) < 1e-12

    cfg.no_app_on_low = True
    c_no, _ = trk._build_cost(trs, [0, 1], apply_penalty_low=True, low_mask=np.array([False, True]))
    exp1_no = 0.5 * (1 - 25 / 55) + 0.2 * 0.6 + 0.15
    assert np.array_equal(c_no[:, 0], c_fix[:, 0]) and abs(c_no[0, 1] - exp1_no) < 1e-12

    cfg.normalize_cost_weights = True
    cfg.no_app_on_low = False
    c_nm, _ = trk._build_cost(trs, [0, 1], apply_penalty_low=True, low_mask=np.array([False, True]))
    exp1_nm = (0.5 * (1 - 25 / 55) + 0.4 * 1.0 + 0.2 * 0.6) / (0.5 + 0.4 + 0.2) + 0.15
    assert abs(c_nm[0, 1] - exp1_nm) < 1e-12
    cfg.no_app_on_low = True
    c_nm2, _ = trk._build_cost(trs, [0, 1], apply_penalty_low=True, low_mask=np.array([False, True]))
    exp1_nm2 = (0.5 * (1 - 25 / 55) + 0.2 * 0.6) / (0.5 + 0.2) + 0.15
    assert abs(c_nm2[0, 1] - exp1_nm2) < 1e-12


def test_angle_conf_scale_exact():
    cfg = SystemMotConfig(
        min_track_len=1, score_calib_enabled=False, gmc_enabled=False, tai_enabled=False,
        appearance_source="none", w_app=0.0, w_iou=0.5, w_conf=0.0, w_angle=0.2,
        hmiou_strength=0.0, angle_conf_scale=True,
    )
    trk = SystemMotTracker(cfg, 640, 480)
    for t in range(4):
        trk.update(_det([[100 + 10 * t, 100, 140 + 10 * t, 180]], [0.9]))
    tr = trk.tracks[0]
    tr.predicted_box = np.array([200.0, 100.0, 240.0, 180.0])
    trk._xyxy = np.array([[200.0, 120.0, 240.0, 200.0]])
    trk._conf = np.array([0.4])
    c1, _ = trk._build_cost([tr], [0])
    cfg.angle_conf_scale = False
    c2, _ = trk._build_cost([tr], [0])
    assert abs((c2[0, 0] - c1[0, 0]) - (0.2 * 0.5 - 0.2 * 0.5 * 0.4)) < 1e-12


def test_buffer_seconds_fps_scaling():
    for fps, expected_buf in ((20.0, 40), (30.0, 60)):
        cfg = SystemMotConfig(
            min_track_len=1, track_buffer=999, buffer_seconds=2.0, score_calib_enabled=False,
            gmc_enabled=False, tai_enabled=False, track_high_thresh=0.6, birth_conf_thresh=0.6,
        )
        trk = SystemMotTracker(cfg, 640, 480, fps=fps)
        trk.update(_det([[100, 100, 140, 180]], [0.9]))
        for _ in range(expected_buf):
            trk.update(_empty())
        assert len(trk.tracks) == 1 and trk.tracks[0].misses == expected_buf
        trk.update(_empty())
        assert trk.tracks == [], f"misses > buffer ({expected_buf}) 应删除"


def test_max_output_misses_predicted_visibility():
    def run(mo):
        cfg = SystemMotConfig(
            min_track_len=1, max_output_misses=mo, track_buffer=30, score_calib_enabled=False,
            gmc_enabled=False, tai_enabled=False, track_high_thresh=0.6, birth_conf_thresh=0.6,
        )
        trk = SystemMotTracker(cfg, 640, 480)
        outs = [trk.update(_det([[100, 100, 140, 180]], [0.9]))]
        outs += [trk.update(_empty()) for _ in range(4)]
        return outs, trk

    o0, _ = run(0)
    assert len(o0[0]) == 1 and o0[1] == [] and o0[2] == []
    o2, t2 = run(2)
    assert len(o2[0]) == 1 and len(o2[1]) == 1 and len(o2[2]) == 1
    assert o2[3] == [] and o2[4] == []
    assert len(t2.tracks) == 1 and t2.tracks[0].state == "lost" and t2.tracks[0].misses == 4


def test_strict_new_removal_and_confirmation():
    cfg = SystemMotConfig(
        min_track_len=2, strict_new_removal=True, score_calib_enabled=False,
        gmc_enabled=False, tai_enabled=False, track_high_thresh=0.6, birth_conf_thresh=0.6,
    )
    t1 = SystemMotTracker(cfg, 640, 480)
    assert t1.update(_det([[100, 100, 140, 180]], [0.9])) == []
    t1.update(_empty())
    assert t1.tracks == []

    t2 = SystemMotTracker(SystemMotConfig(
        min_track_len=2, score_calib_enabled=False, gmc_enabled=False, tai_enabled=False,
        track_high_thresh=0.6, birth_conf_thresh=0.6,
    ), 640, 480)
    assert t2.update(_det([[100, 100, 140, 180]], [0.9])) == []
    o1 = t2.update(_det([[100, 100, 140, 180]], [0.9]))
    assert len(o1) == 1 and o1[0][0] == 1

    t3 = SystemMotTracker(SystemMotConfig(
        min_track_len=1, score_calib_enabled=False, gmc_enabled=False, tai_enabled=False,
        track_high_thresh=0.6, birth_conf_thresh=0.6,
    ), 640, 480)
    o3 = t3.update(_det([[100, 100, 140, 180]], [0.9]))
    assert len(o3) == 1 and o3[0][0] == 1


def test_tai_active_only_excludes_lost_from_birth_pool():
    def run(active_only):
        cfg = SystemMotConfig(
            min_track_len=1, score_calib_enabled=False, gmc_enabled=False,
            track_high_thresh=0.6, birth_conf_thresh=0.6, init_match_thr=0.25,
            tai_enabled=True, tai_iou_thresh=0.4, tai_app_exempt_sim=0.0,
            tai_active_only=active_only, track_buffer=30, appearance_source="none",
        )
        trk = SystemMotTracker(cfg, 640, 480)
        trk.update(_det([[100, 100, 140, 180]], [0.9]))
        trk.update(_empty())
        trk.update(_empty())
        assert len(trk.tracks) == 1 and trk.tracks[0].state == "lost" and trk.tracks[0].misses == 2
        o = trk.update(_det([[115, 100, 155, 180]], [0.9]))
        return o, trk

    o_inh, t_inh = run(False)
    assert o_inh == [] and len(t_inh.tracks) == 1 and t_inh.tracks[0].state == "lost", (
        f"Lost 在 TAI 池应拦截出生: {o_inh}, tracks={[(t.track_id, t.history_count, t.misses, t.state) for t in t_inh.tracks]}"
    )

    o_act, t_act = run(True)
    new_tracks = [t for t in t_act.tracks if t.history_count == 1 and t.misses == 0]
    assert len(new_tracks) == 1 and len(o_act) == 1 and o_act[0][0] == new_tracks[0].track_id


def test_assoc_modes_and_reset_determinism_and_matching_invariants():
    frames = []
    for t in range(50):
        boxes, confs = [], []
        for k in range(4):
            if (t + k) % 9 == 0:
                continue
            x = 60.0 + 110 * k + 2.0 * t * (1 if k % 2 == 0 else -1)
            boxes.append([x, 100 + 20 * k, x + 36, 160 + 20 * k])
            confs.append(0.88 if (t + k) % 4 else 0.25)
        frames.append(_det(boxes, confs) if boxes else _empty())

    for mode in ("consensus_peel", "hungarian"):
        cfg = SystemMotConfig(assoc_mode=mode, appearance_source="none", score_calib_enabled=True)
        t_a = SystemMotTracker(cfg, 640, 480)
        t_b = SystemMotTracker(cfg, 640, 480)
        outs_a = []
        for f in frames:
            oa = t_a.update(f)
            _assert_out_eq(t_b.update(f), oa)
            outs_a.append(oa)
            assert len(set(t_a._matched.keys())) == len(t_a._matched)
            assert len(t_a._det_matched) == len(t_a._matched)
        t_b.reset()
        for f, oa in zip(frames, outs_a):
            _assert_out_eq(t_b.update(f), oa)


def test_top_level_import_no_heavy_side_effect():
    assert_import_clean(
        ["benchmark.mot_v2_proto.system_tracker"],
        ["torch", "cv2", "trackeval", "trackers", "transformers", "sklearn"],
    )
