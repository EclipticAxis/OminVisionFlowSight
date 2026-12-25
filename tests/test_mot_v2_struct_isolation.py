# -*- coding: utf-8 -*-
"""B-算法结构开关（mature_pool_mode / confirm_mode / tentative_low_match）精确契约测试（纯合成，CPU）。"""
from __future__ import annotations

import numpy as np
import pytest

from tests._runtime_checks import assert_import_clean
from benchmark.mot_v2_proto.consensus_tracker import ConsensusMotConfig, ConsensusMotTracker
from benchmark.mot_v2_types import DetFrame

BASE17 = {
    "appearance_source": "reid", "proto_bank_size": 1, "oru_enabled": False, "gmc_enabled": True,
    "track_low_thresh": 0.1, "min_track_len": 3, "track_buffer": 60, "score_calib_enabled": True,
    "tai_app_exempt_sim": 0.0, "score_calib_high_ratio": 0.5, "score_calib_birth_ratio": 0.65,
    "score_calib_low_ratio": 0.3, "tai_iou_thresh": 0.38, "w_app": 0.35, "score_calib_alpha": 0.12,
    "scale_q_unit_fix": True, "nonactive_scale_vel_zero": True,
}

NEW_DEFAULTS = {
    "mature_pool_mode": "inherit",
    "confirm_mode": "inherit",
    "tentative_max_misses": 1,
    "tentative_window": 4,
    "tentative_low_match": False,
}


def _det(boxes, confs, feats=None):
    xyxy = np.asarray(boxes, dtype=np.float32).reshape(-1, 4)
    conf = np.asarray(confs, dtype=np.float32).reshape(-1)
    ft = np.asarray(feats, dtype=np.float32) if feats is not None else None
    return DetFrame(xyxy=xyxy, conf=conf, feat_reid=ft)


def _empty():
    return DetFrame(xyxy=np.zeros((0, 4), dtype=np.float32), conf=np.zeros(0, dtype=np.float32))


def _geo_cfg(**over):
    base = dict(
        min_track_len=3, strict_new_removal=True, score_calib_enabled=False,
        gmc_enabled=False, tai_enabled=False, appearance_source="none",
        track_high_thresh=0.6, track_low_thresh=0.1, birth_conf_thresh=0.6,
        init_match_thr=0.7,
    )
    base.update(over)
    return ConsensusMotConfig(**base)


def _assert_outputs_equal(a, b):
    assert len(a) == len(b)
    for (ia, ba, sa), (ib, bb, sb) in zip(a, b):
        assert ia == ib and sa == sb and np.array_equal(ba, bb)


def _run_all(tracker, frames):
    return [tracker.update(f) for f in frames]


def test_new_field_defaults_and_birth_frame():
    cfg = ConsensusMotConfig()
    for k, v in NEW_DEFAULTS.items():
        assert getattr(cfg, k) == v
    assert cfg.tentative_low_match is False
    trk = ConsensusMotTracker(_geo_cfg(min_track_len=3), 640, 480, fps=20.0)
    trk.update(_det([[100, 100, 140, 160]], [0.9]))
    assert len(trk.tracks) == 1
    assert trk.tracks[0].birth_frame == 1


def test_default_inherit_bit_identical_and_ignored_knobs():
    rng = np.random.default_rng(123)
    base_frames = []
    for t in range(40):
        boxes, confs = [], []
        if t % 7 != 3:
            boxes.append([100 + 2 * t, 100, 140 + 2 * t, 160])
            confs.append(0.9 if t % 5 else 0.3)
        if t >= 10 and t % 11 not in (0, 1):
            boxes.append([250 - 1.5 * t, 120, 290 - 1.5 * t, 180])
            confs.append(0.85 if t % 4 else 0.25)
        if boxes:
            base_frames.append(_det(boxes, confs))
        else:
            base_frames.append(_empty())

    for lcm in ("mixed_penalty", "two_stage"):
        for snr in (True, False):
            for no_low in (True, False):
                kw = dict(
                    min_track_len=3, strict_new_removal=snr, low_conf_mode=lcm,
                    no_app_on_low=no_low, score_calib_enabled=True, gmc_enabled=True,
                    tai_enabled=True, appearance_source="reid", w_app=0.35,
                )
                # Provide fixed features for reid
                frames = []
                for idx, f in enumerate(base_frames):
                    n = len(f.conf)
                    if n:
                        fs = np.asarray(
                            [[1.0, 0.1] if i == 0 else [0.1, 1.0] for i in range(n)], dtype=np.float32
                        )
                        frames.append(DetFrame(f.xyxy, f.conf, feat_reid=fs))
                    else:
                        frames.append(_empty())
                t1 = ConsensusMotTracker(ConsensusMotConfig(**kw), 640, 480, fps=20.0)
                kw2 = dict(kw, **NEW_DEFAULTS)
                t2 = ConsensusMotTracker(ConsensusMotConfig(**kw2), 640, 480, fps=20.0)
                # In inherit modes, varying window/miss knobs and low_conf_mode behavior under active_first-only keys must be ignored
                kw3 = dict(kw, mature_pool_mode="inherit", confirm_mode="inherit",
                           tentative_max_misses=99, tentative_window=999, tentative_low_match=False)
                t3 = ConsensusMotTracker(ConsensusMotConfig(**kw3), 640, 480, fps=20.0)
                for idx, f in enumerate(frames):
                    gmc = np.array([[1.0, 0.0, 0.2], [0.0, 1.0, -0.1]]) if idx % 3 == 0 else None
                    o1 = t1.update(f, gmc=gmc)
                    o2 = t2.update(f, gmc=gmc)
                    o3 = t3.update(f, gmc=gmc)
                    _assert_outputs_equal(o1, o2)
                    _assert_outputs_equal(o1, o3)
                assert [(t.track_id, t.history_count, t.misses, t.state) for t in t1.tracks] == [
                    (t.track_id, t.history_count, t.misses, t.state) for t in t3.tracks
                ]


def test_invalid_mode_and_param_values_raise_on_empty_frame():
    for field, bad in (("mature_pool_mode", "bogus"), ("confirm_mode", "bogus")):
        trk = ConsensusMotTracker(ConsensusMotConfig(**{field: bad}), 640, 480)
        with pytest.raises(ValueError, match=field):
            trk.update(_empty())

    for kw in ({"tentative_max_misses": -1}, {"tentative_window": 0}):
        cfg = ConsensusMotConfig(confirm_mode="windowed", **kw)
        trk = ConsensusMotTracker(cfg, 640, 480)
        with pytest.raises(ValueError):
            trk.update(_empty())

    # low_conf_mode only validated in mature_pool_mode="inherit"
    trk_inh = ConsensusMotTracker(ConsensusMotConfig(low_conf_mode="bogus"), 640, 480)
    with pytest.raises(ValueError, match="low_conf_mode"):
        trk_inh.update(_empty())
    trk_iso = ConsensusMotTracker(ConsensusMotConfig(mature_pool_mode="active_first", low_conf_mode="bogus"), 640, 480)
    trk_iso.update(_empty())  # must not raise


def test_pool_isolation_call_structure_and_lost_override():
    ea = np.array([1.0, 0.0], dtype=np.float32)
    eb = np.array([0.0, 1.0], dtype=np.float32)

    def build(mode):
        cfg = _geo_cfg(
            min_track_len=1, appearance_source="reid", w_app=0.35,
            init_match_thr=0.75, track_high_thresh=0.6, track_low_thresh=0.1,
        )
        cfg.mature_pool_mode = mode
        trk = ConsensusMotTracker(cfg, 640, 480, fps=20.0)
        # 6 frames stationary to build mature tracks
        for _ in range(6):
            trk.update(_det([[100, 100, 140, 160], [260, 100, 300, 160]], [0.9, 0.9], [ea, eb]))
        # frame 6: drop first target -> becomes Lost (misses=1); keep second active
        trk.update(_det([[260, 100, 300, 160]], [0.9], [eb]))
        assert sum(1 for t in trk.tracks if t.misses > 0 and t.history_count >= 1) == 1

        calls = []
        orig_mp = trk._match_pool

        def spy(tracks, det_ids, max_cost, **kwargs):
            misses_snap = [int(t.misses) for t in tracks]
            tids = [int(t.track_id) for t in tracks]
            res = orig_mp(tracks, det_ids, max_cost, **kwargs)
            det_list = [int(d) for d in np.asarray(det_ids).reshape(-1)]
            matched_dets = [det_list[j] for _i, j in res]
            calls.append({
                "tids": tids, "misses": misses_snap, "dets": det_list,
                "matched_dets": matched_dets, "kwargs": dict(kwargs),
            })
            return res

        trk._match_pool = spy
        # frame 7: high det on active target + low det near lost ghost
        trk.update(_det([[260, 100, 300, 160], [104, 100, 144, 160]], [0.9, 0.3], [eb, ea]))
        return trk, calls

    # Legacy inherit mixes Active (misses==0) and Lost (misses>0) in one call
    _trk_inh, c_inh = build("inherit")
    mixed_calls = [c for c in c_inh if any(m == 0 for m in c["misses"]) and any(m > 0 for m in c["misses"])]
    assert mixed_calls, "legacy mixed_penalty 应存在 Active/Lost 同池调用"

    for mode, expected_override in (("active_first", None), ("active_first_low_app", False)):
        trk, calls = build(mode)
        # Every main-association pool call must be homogeneous in misses==0 vs misses>0
        for c in calls:
            if c["misses"]:
                assert all(m == 0 for m in c["misses"]) or all(m > 0 for m in c["misses"]), (
                    f"{mode} 出现 Active/Lost 混池: {c}"
                )
        # Locate Stage A (Active pool, 2 low/high dets) and Stage L (Lost pool on remaining)
        assert len(calls) >= 2
        stage_a, stage_l = calls[0], calls[1]
        assert stage_a["misses"] and all(m == 0 for m in stage_a["misses"])
        assert len(stage_a["dets"]) == 2  # high + low main pool
        assert stage_l["misses"] and all(m > 0 for m in stage_l["misses"])
        # Lost pool must not receive detections already matched by Stage A
        assert not (set(stage_l["dets"]) & set(stage_a["matched_dets"]))
        assert stage_a["kwargs"].get("no_app_on_low_override") is None
        assert stage_l["kwargs"].get("no_app_on_low_override") == expected_override


def test_pool_isolation_prevents_lost_stealing_active_low_det():
    ea = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    eb = np.array([0.0, 1.0, 0.0], dtype=np.float32)

    def run(mode):
        cfg = ConsensusMotConfig(
            min_track_len=1, appearance_source="reid", w_app=0.35,
            score_calib_enabled=False, gmc_enabled=False, tai_enabled=False,
            track_high_thresh=0.6, track_low_thresh=0.1, birth_conf_thresh=0.6,
            init_match_thr=0.75, no_app_on_low=True, strict_new_removal=True,
            mature_pool_mode=mode,
        )
        trk = ConsensusMotTracker(cfg, 640, 480, fps=20.0)
        ta_id = tb_id = None
        for _ in range(6):
            out = trk.update(_det([[100, 100, 140, 160], [120, 100, 160, 160]], [0.9, 0.9], [ea, eb]))
            for tid, box, _s in out:
                cx = 0.5 * (box[0] + box[2])
                if abs(cx - 120) < 5:
                    ta_id = tid
                elif abs(cx - 140) < 5:
                    tb_id = tid
        # Frame 6: only A observed -> B becomes Lost (misses=1)
        trk.update(_det([[100, 100, 140, 160]], [0.9], [ea]))
        assert tb_id is not None and ta_id is not None and ta_id != tb_id
        lost_tr = [t for t in trk.tracks if t.track_id == tb_id][0]
        act_tr = [t for t in trk.tracks if t.track_id == ta_id][0]
        assert lost_tr.misses == 1 and act_tr.misses == 0

        # Frame 7: single low-score det at x=112 (closer to Lost B at x=120, but Active A cost also < 0.75)
        out = trk.update(_det([[112, 100, 152, 160]], [0.3], [eb]))
        return out, trk, ta_id, tb_id

    out_inh, trk_inh, ta_id, tb_id = run("inherit")
    out_act, trk_act, _, _ = run("active_first")

    # Legacy: mutual argmin in shared matrix assigns low det to Lost B (tb_id) because its IoU is higher
    matched_tids_inh = [t.track_id for t in trk_inh.tracks if t.misses == 0 and t.history_count >= 1]
    matched_tids_act = [t.track_id for t in trk_act.tracks if t.misses == 0 and t.history_count >= 1]
    assert tb_id in matched_tids_inh and ta_id not in matched_tids_inh, f"legacy 预期 Lost 抢低分: {matched_tids_inh}"
    assert ta_id in matched_tids_act and tb_id not in matched_tids_act, f"active_first 预期 Active 优先: {matched_tids_act}"
    assert len(out_act) == 1 and out_act[0][0] == ta_id


def test_no_app_on_low_override_exact_formula_and_guards():
    rng = np.random.default_rng(5)
    cfg0 = ConsensusMotConfig(
        min_track_len=1, appearance_source="reid", w_app=0.35, w_iou=0.5, w_conf=0.1,
        score_calib_enabled=False, gmc_enabled=False, iou_min_gate=0.05, no_app_on_low=False,
    )
    trk = ConsensusMotTracker(cfg0, 640, 480, fps=20.0)
    fs = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float32)
    for _ in range(4):
        trk.update(_det([[100, 100, 140, 160], [220, 100, 260, 160]], [0.9, 0.85], fs))

    boxes = np.array([
        [101, 101, 141, 161], [103, 100, 143, 160], [225, 102, 265, 162], [120, 110, 160, 170],
    ], dtype=np.float64)
    trk._xyxy = boxes
    trk._conf = np.array([0.9, 0.2, 0.25, 0.18], dtype=np.float64)
    trk._feat = np.array([[1.0, 0.0, 0.0], [0.9, 0.1, 0.0], [0.0, 1.0, 0.0], [0.7, 0.7, 0.0]], dtype=np.float64)
    trk._feat_valid = np.ones(4, dtype=bool)
    trk._app_ok = True
    ids = [0, 1, 2, 3]
    lm = np.array([False, True, True, True])
    tracks = list(trk.tracks)

    # Reference: cfg.no_app_on_low=False (override=None)
    c_ref, g_ref = trk._build_cost(tracks, ids, apply_penalty_low=True, low_mask=lm)
    trk.cfg.no_app_on_low = True
    c_off, g_off = trk._build_cost(tracks, ids, apply_penalty_low=True, low_mask=lm)
    assert not np.array_equal(c_off[:, lm], c_ref[:, lm]), "no_app_on_low=True 应改变低分代价"

    # override=False under no_app_on_low=True must equal cfg.no_app_on_low=False result bit-for-bit
    c_ov, g_ov = trk._build_cost(tracks, ids, apply_penalty_low=True, low_mask=lm, no_app_on_low_override=False)
    assert np.array_equal(c_ov, c_ref) and np.array_equal(g_ov, g_ref)
    # override=True equals override=None when cfg.no_app_on_low=True
    c_ovt, g_ovt = trk._build_cost(tracks, ids, apply_penalty_low=True, low_mask=lm, no_app_on_low_override=True)
    assert np.array_equal(c_ovt, c_off) and np.array_equal(g_ovt, g_off)

    # Guard: non-inherit fusion rejects override even on empty inputs
    trk.cfg.low_app_fusion_mode = "min_only"
    with pytest.raises(ValueError, match="no_app_on_low_override"):
        trk._build_cost([], [], no_app_on_low_override=False)
    with pytest.raises(ValueError, match="no_app_on_low_override"):
        trk._match_pool([], [], 0.7, no_app_on_low_override=False)


def test_windowed_confirmation_lifecycle_contract():
    # 1) Non-consecutive hits (hit, miss, hit, hit) confirm inside 4-frame window; legacy kills on miss
    frames = [
        _det([[100, 100, 140, 160]], [0.9]),  # t0 born hc=1
        _empty(),                             # t1 miss (windowed survives misses=1; legacy removes)
        _det([[100, 100, 140, 160]], [0.9]),  # t2 hit hc=2 misses=0
        _det([[100, 100, 140, 160]], [0.9]),  # t3 hit hc=3 -> tracked, output!
        _det([[100, 100, 140, 160]], [0.9]),
    ]
    t_win = ConsensusMotTracker(_geo_cfg(confirm_mode="windowed"), 640, 480)
    o_win = _run_all(t_win, frames)
    t_inh = ConsensusMotTracker(_geo_cfg(confirm_mode="inherit"), 640, 480)
    o_inh = _run_all(t_inh, frames)
    assert o_win[0] == [] and o_win[1] == [] and o_win[2] == []
    assert len(o_win[3]) == 1 and len(o_win[4]) == 1
    tid_win = o_win[3][0][0]
    assert [t.track_id for t in t_win.tracks] == [tid_win]
    # Legacy: track 1 died at t1; t2 birth is a NEW id with hc=1, t3 hc=2 (<3) so still not output at t3
    assert all(len(o) == 0 for o in o_inh[:4]), f"legacy 不应在第 4 帧输出: {o_inh}"

    # 2) Consecutive miss cap (tentative_max_misses=1) removes on 2nd consecutive miss even inside window
    t_cap = ConsensusMotTracker(_geo_cfg(confirm_mode="windowed", tentative_max_misses=1, tentative_window=10), 640, 480)
    t_cap.update(_det([[100, 100, 140, 160]], [0.9]))
    t_cap.update(_empty())
    assert len(t_cap.tracks) == 1 and t_cap.tracks[0].misses == 1
    t_cap.update(_empty())
    assert t_cap.tracks == [], "连续 miss 超过 tentative_max_misses 应立即删除"

    # 3) Window age cap removes on tentative_window-th frame when unmatched
    t_w4 = ConsensusMotTracker(_geo_cfg(confirm_mode="windowed", tentative_max_misses=5, tentative_window=4), 640, 480)
    t_w4.update(_det([[100, 100, 140, 160]], [0.9]))  # age 1, hc 1
    t_w4.update(_empty())                             # age 2, miss 1
    t_w4.update(_det([[100, 100, 140, 160]], [0.9]))  # age 3, hc 2, miss 0
    assert len(t_w4.tracks) == 1 and t_w4.tracks[0].history_count == 2
    t_w4.update(_empty())                             # age 4 >= window 4 -> delete despite misses=1 <= 5
    assert t_w4.tracks == [], "窗口年龄达到 tentative_window 仍未成熟应删除"
    out_after = t_w4.update(_det([[100, 100, 140, 160]], [0.9]))
    assert out_after == [] and all(t.birth_frame > 4 for t in t_w4.tracks), "窗口外旧轨不得复活"

    # 4) Edge case min_track_len > tentative_window: matched on last window frame but still immature -> removed
    t_edge = ConsensusMotTracker(
        _geo_cfg(confirm_mode="windowed", min_track_len=6, tentative_max_misses=2, tentative_window=4),
        640, 480,
    )
    for k in range(4):
        out = t_edge.update(_det([[100, 100, 140, 160]], [0.9]))
        assert out == []
    assert t_edge.tracks == [], "窗口最后一帧匹配但仍未成熟也须在窗口结束时删除，防止次帧多配一次"

    # 5) strict_new_removal ignored under windowed
    seq = [
        _det([[100, 100, 140, 160]], [0.9]), _empty(), _det([[100, 100, 140, 160]], [0.9]),
        _det([[100, 100, 140, 160]], [0.9]), _empty(), _empty(), _empty(),
    ]
    t_s1 = ConsensusMotTracker(_geo_cfg(confirm_mode="windowed", strict_new_removal=True), 640, 480)
    t_s0 = ConsensusMotTracker(_geo_cfg(confirm_mode="windowed", strict_new_removal=False), 640, 480)
    for f in seq:
        _assert_outputs_equal(t_s1.update(f), t_s0.update(f))
    assert [(t.track_id, t.misses, t.history_count) for t in t_s1.tracks] == [
        (t.track_id, t.misses, t.history_count) for t in t_s0.tracks
    ]


def test_tentative_low_match_recovers_low_score_newborn():
    def run(flag):
        cfg = _geo_cfg(
            min_track_len=2, confirm_mode="inherit", strict_new_removal=True,
            tentative_low_match=flag, appearance_source="none",
        )
        trk = ConsensusMotTracker(cfg, 640, 480, fps=20.0)
        o0 = trk.update(_det([[100, 100, 140, 160]], [0.9]))     # birth on high, hc=1
        o1 = trk.update(_det([[102, 100, 142, 160]], [0.3]))     # low-score det, IoU ~0.90
        o2 = trk.update(_det([[104, 100, 144, 160]], [0.9]))     # subsequent high
        return trk, (o0, o1, o2)

    trk_f, (f0, f1, f2) = run(False)
    assert f0 == [] and f1 == [] and f2 == [], f"tentative_low_match=False 应在 t1 删除未确认轨: {(f0, f1, f2)}"
    assert trk_f.tracks and all(t.birth_frame > 1 for t in trk_f.tracks)

    trk_t, (t0, t1, t2) = run(True)
    assert t0 == [] and len(t1) == 1 and len(t2) == 1
    assert t1[0][0] == t2[0][0]  # same original track id confirmed via low-score stage T2


def _signature_of_outputs(outs):
    return tuple(
        tuple((int(tid), tuple(round(float(v), 4) for v in b)) for tid, b, _s in o)
        for o in outs
    )


def _scenario_pool_competition():
    """场景 A：上下两个互不相交（IoU=0）的子区域分别触发 Active/Lost 抢低分隔离与 Lost 池低分外观开关。"""
    frames = []
    ea = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
    eb = np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float32)
    e1 = np.array([0.0, 0.0, 1.0, 0.0], dtype=np.float32)
    e2 = np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32)

    for t in range(20):
        boxes, confs, fs = [], [], []
        # Band 1 (y=80..160): A1 (x=94) Active high t=0..9; L (x=126) mature high t=0..6 then Lost t>=7;
        # t=10..13: single low det at x=111 between them (Lost L has slightly lower geo cost than Active A1)
        if t <= 9:
            boxes.append([94.0, 80.0, 154.0, 160.0])
            confs.append(0.92)
            fs.append(ea)
        if t <= 6:
            boxes.append([126.0, 80.0, 186.0, 160.0])
            confs.append(0.92)
            fs.append(e1)
        elif 10 <= t <= 13:
            boxes.append([111.0, 80.0, 171.0, 160.0])
            confs.append(0.28)
            fs.append(e1)

        # Band 2 (y=220..300): Lost track L_app at x=500 (feat e1), mature t<=6, occluded t>=7;
        # t=10..13: low det at x=508 (IoU ~0.77 with L_app) but foreign feature e2 -> active_first matches it geometrically,
        # active_first_low_app rejects it due to d_app penalty.
        if t <= 6:
            boxes.append([500.0, 220.0, 560.0, 300.0])
            confs.append(0.92)
            fs.append(e1)
        elif 10 <= t <= 13:
            boxes.append([508.0, 220.0, 568.0, 300.0])
            confs.append(0.28)
            fs.append(e2)

        # Band 3 background (y=400..470, IoU=0 with bands above): bimodal scores for score_calib
        for k in range(6):
            x = 60.0 + 80.0 * k
            boxes.append([x, 400.0, x + 30.0, 470.0])
            confs.append(0.92 if (k + t) % 2 == 0 else 0.28)
            fs.append(eb)

        frames.append(_det(boxes, confs, fs))
    return frames


def _scenario_newborn_window():
    """场景 B：新生轨第 3 帧真空漏检（附近无任何框），随后恢复高分——区分 strict 首 miss 即删与窗口确认。"""
    frames = []
    ea = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    for t in range(32):
        boxes, confs, fs = [], [], []
        # Bimodal background (far from x=150)
        for k in range(6):
            x = 400.0 + 50.0 * k
            boxes.append([x, 320.0, x + 30.0, 400.0])
            confs.append(0.92 if (k + t) % 2 == 0 else 0.28)
            fs.append(ea)
        # Newborn M2: born t=5 (0.92), hit t=6 (0.92), TRUE MISS at t=7 (nothing near x=150), high again t=8..20
        if t in (5, 6) or (8 <= t <= 20):
            x = 150.0 + (0.5 * (t - 5) if t >= 8 else 0.0)
            boxes.append([x, 120.0, x + 40.0, 180.0])
            confs.append(0.92)
            fs.append(ea)
        frames.append(_det(boxes, confs, fs))
    return frames


def _scenario_newborn_low_second_frame():
    """场景 C：新生轨第 2 帧仅有一个 IoU 高、conf=0.32 的低分框（稳在 eff_low~0.165 与 eff_high~0.55 之间）。"""
    frames = []
    e1 = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
    e2 = np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float32)
    for t in range(28):
        boxes, confs, fs = [], [], []
        for k in range(6):
            x = 400.0 + 50.0 * k
            boxes.append([x, 320.0, x + 30.0, 400.0])
            confs.append(0.92 if (k + t) % 2 == 0 else 0.28)
            fs.append(e1)
        # Newborn N: born t=5 high (0.92), t=6 only low det (0.32, far from background so mature pools leave it), t>=7 high
        if t in (5,) or t >= 7:
            boxes.append([150.0, 100.0, 190.0, 180.0])
            confs.append(0.92)
            fs.append(e2)
        elif t == 6:
            boxes.append([151.0, 100.0, 191.0, 180.0])
            confs.append(0.32)
            fs.append(e2)
        frames.append(_det(boxes, confs, fs))
    return frames


def test_prereg_12_candidate_grid_non_degenerate():
    pool_modes = ("inherit", "active_first", "active_first_low_app")
    confirm_modes = ("inherit", "windowed")
    low_flags = (False, True)
    scenarios = [
        _scenario_pool_competition(),
        _scenario_newborn_window(),
        _scenario_newborn_low_second_frame(),
    ]
    # Verify scenario C's low det at t=6 is indeed inside [eff_low, eff_high) under BASE17 score_calib
    probe = ConsensusMotTracker(ConsensusMotConfig(**dict(BASE17)), 640, 480, fps=20.0)
    for idx, f in enumerate(scenarios[2]):
        probe.update(f)
        if idx == 6:
            assert probe._eff_low < 0.32 < probe._eff_high, (
                f"场景 C t=6 conf=0.32 不在低分区间 [{probe._eff_low}, {probe._eff_high})"
            )

    signatures = {}
    for pm in pool_modes:
        for cm in confirm_modes:
            for tl in low_flags:
                tag = f"{pm}|{cm}|{tl}"
                p = dict(BASE17)
                p.update({
                    "mature_pool_mode": pm, "confirm_mode": cm, "tentative_low_match": tl,
                    "low_conf_mode": "mixed_penalty", "second_iou_min": 0.5,
                    "low_app_fusion_mode": "inherit", "no_app_on_low": True, "w_angle": 0.0,
                    "tentative_max_misses": 1, "tentative_window": 4,
                })
                sig_parts = []
                for sc in scenarios:
                    trk = ConsensusMotTracker(ConsensusMotConfig(**p), 640, 480, fps=20.0)
                    outs = [trk.update(f) for f in sc]
                    sig_parts.append(_signature_of_outputs(outs))
                signatures[tag] = tuple(sig_parts)

    assert len(signatures) == 12
    tags = list(signatures.keys())
    collisions = [
        (tags[i], tags[j])
        for i in range(len(tags)) for j in range(i + 1, len(tags))
        if signatures[tags[i]] == signatures[tags[j]]
    ]
    assert not collisions, f"12 格存在空操作重复配置: {collisions}"

    # Anchor cm_qfix_z1 must differ from all 12
    ap = dict(BASE17)
    ap["min_track_len"] = 2
    anchor_sigs = []
    for sc in scenarios:
        trk = ConsensusMotTracker(ConsensusMotConfig(**ap), 640, 480, fps=20.0)
        anchor_sigs.append(_signature_of_outputs([trk.update(f) for f in sc]))
    assert tuple(anchor_sigs) not in signatures.values()


def test_top_level_import_no_heavy_side_effect():
    assert_import_clean(
        ["benchmark.mot_v2_proto.consensus_tracker"],
        ["torch", "cv2", "trackeval", "trackers"],
    )
