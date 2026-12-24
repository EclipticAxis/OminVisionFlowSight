# -*- coding: utf-8 -*-
"""低分外观非对称 / 门控融合模式（low_app_fusion_mode）精确契约测试（纯合成，<5s）。"""
from __future__ import annotations

import numpy as np
import pytest

from tests._runtime_checks import assert_import_clean
from benchmark.mot_v2_proto.consensus_tracker import ConsensusMotConfig, ConsensusMotTracker
from benchmark.mot_v2_types import DetFrame


def _prep_state(mode: str, *, no_app_on_low: bool = True, w_angle: float = 0.0,
               normalize: bool = True, seed: int = 7):
    """构造含外观库的多轨迹与一批高/低分检测内部状态，用于精确对拍 _build_cost。"""
    rng = np.random.default_rng(seed)
    cfg = ConsensusMotConfig(
        min_track_len=1, appearance_source="reid",
        w_iou=0.5, w_app=0.35, w_conf=0.1, w_angle=w_angle,
        normalize_cost_weights=normalize, penalty_low=0.2,
        score_calib_enabled=False, gmc_enabled=False, iou_min_gate=0.05,
        low_app_fusion_mode=mode, no_app_on_low=no_app_on_low,
    )
    trk = ConsensusMotTracker(cfg, 640, 480, fps=20.0)
    feats_seed = [np.array([1.0, 0.2, 0.0, 0.1]), np.array([0.0, 1.0, 0.2, 0.1])]
    for t in range(8):
        boxes = np.array([
            [80 + 3 * t, 100, 124 + 3 * t, 180],
            [240 - 2 * t, 105, 284 - 2 * t, 185],
        ], dtype=np.float32)
        fs = np.array([f / np.linalg.norm(f) for f in feats_seed], dtype=np.float32)
        trk.update(DetFrame(boxes, np.array([0.9, 0.85], dtype=np.float32), feat_reid=fs), gmc=None, dt=1.0)

    bases = [np.array([100, 100, 144, 180], float), np.array([96, 104, 140, 184], float),
             np.array([130, 118, 174, 198], float), np.array([210, 105, 254, 185], float),
             np.array([108, 98, 152, 178], float)]
    vecs = [
        np.array([1.0, 0.2, 0.0, 0.1]),
        np.array([-1.0, -0.2, 0.0, -0.1]),
        np.array([0.0, 1.0, 0.0, 0.0]),
        np.array([0.3, 0.9, 0.1, 0.2]),
        np.array([0.1, 0.0, 1.0, 0.0]),
    ]
    boxes, confs, fs = [], [], []
    for i, b in enumerate(bases):
        for j in range(3):
            bb = b + rng.normal(0, 1.5, size=4)
            v = vecs[(i + j) % len(vecs)]
            boxes.append(bb)
            confs.append(0.12 if j != 2 else 0.75)
            fs.append(v / np.linalg.norm(v))
    trk._xyxy = np.asarray(boxes, dtype=np.float64)
    trk._conf = np.asarray(confs, dtype=np.float64)
    trk._feat = np.asarray(fs, dtype=np.float64)
    trk._feat_valid = np.ones(len(boxes), dtype=bool)
    trk._app_ok = True
    det_ids = list(range(len(boxes)))
    low_mask = np.asarray(trk._conf[det_ids] < trk._eff_high, dtype=bool)
    mature = list(trk.tracks)
    for tr in mature:
        assert tr.app_bank is not None and tr.app_bank.count > 0
    return trk, mature, det_ids, low_mask


def _expected_emb_cost(trk, mature, det_ids, lm, penalty_low=0.2):
    """独立按公开 similarity_vec 计算期望 emb_cost（测试内独立公式参照）。"""
    det_feat = trk._feat[det_ids]
    pen = penalty_low
    rows = []
    for tr in mature:
        sim = tr.app_bank.similarity_vec(det_feat, trk.frame_idx)
        d_app = np.clip(1.0 - sim, 0.0, 1.0)
        rows.append(d_app + pen)
    return np.clip(np.asarray(rows, dtype=np.float64), 0.0, 0.999999)


def test_inherit_default_bit_identical_to_explicit():
    assert ConsensusMotConfig().low_app_fusion_mode == "inherit"
    assert ConsensusMotConfig().low_app_max_angle_dist == 0.5
    for wa in (0.0, 0.05):
        for norm in (True, False):
            for no_low in (True, False):
                t1, tr1, ids, lm = _prep_state("inherit", no_app_on_low=no_low, w_angle=wa, normalize=norm)
                t2, tr2, _, _ = _prep_state("inherit", no_app_on_low=no_low, w_angle=wa, normalize=norm)
                c1, g1 = t1._build_cost(tr1, ids, apply_penalty_low=True, low_mask=lm)
                c2, g2 = t2._build_cost(tr2, ids, apply_penalty_low=True, low_mask=lm)
                assert np.array_equal(c1, c2) and np.array_equal(g1, g2)


def test_min_only_exact_invariants_and_formula():
    for wa in (0.0, 0.05):
        for norm in (True, False):
            t_base, trb, ids, lm = _prep_state("inherit", no_app_on_low=True, w_angle=wa, normalize=norm)
            t_min, trm, _, _ = _prep_state("min_only", no_app_on_low=False, w_angle=wa, normalize=norm)

            c_base, g_base = t_base._build_cost(trb, ids, apply_penalty_low=True, low_mask=lm)
            c_min, g_min = t_min._build_cost(trm, ids, apply_penalty_low=True, low_mask=lm)
            emb = _expected_emb_cost(t_min, trm, ids, lm)
            emb_gated = np.where(g_base[:, lm], emb[:, lm], 1.0)
            expected_low = np.minimum(c_base[:, lm], emb_gated)

            assert np.all(c_min[:, lm] <= c_base[:, lm]), "外观不得抬高任何低分代价"
            assert np.array_equal(c_min[:, ~lm], c_base[:, ~lm]), "高分列必须严格保持 c_base"
            assert np.allclose(c_min[:, lm], expected_low, rtol=0.0, atol=1e-12), (c_min[:, lm], expected_low)
            assert np.array_equal(g_min, g_base)
            # 非门控（gate=True）低分对中应有相当比例被外观显著降代价
            n_gate_low = int(np.sum(g_base[:, lm]))
            n_lowered = int(np.sum(c_min[:, lm] < c_base[:, lm]))
            assert n_lowered >= max(3, int(0.2 * n_gate_low)), f"降代价触发率过低: {n_lowered}/{n_gate_low}"

    # 非 inherit 模式忽略 no_app_on_low
    t_a, tra, ids, lm = _prep_state("min_only", no_app_on_low=True, w_angle=0.05)
    t_b, trb, _, _ = _prep_state("min_only", no_app_on_low=False, w_angle=0.05)
    ca, ga = t_a._build_cost(tra, ids, apply_penalty_low=True, low_mask=lm)
    cb, gb = t_b._build_cost(trb, ids, apply_penalty_low=True, low_mask=lm)
    assert np.array_equal(ca, cb) and np.array_equal(ga, gb)


def test_gated_min_angle_gate_contract_and_threshold_limits():
    theta = 0.45
    t_base, trb, ids, lm = _prep_state("inherit", no_app_on_low=True, w_angle=0.0)
    t_g, trg, _, _ = _prep_state("gated_min", no_app_on_low=False, w_angle=0.0)
    t_g.cfg.low_app_max_angle_dist = theta

    c_base, g_base = t_base._build_cost(trb, ids, apply_penalty_low=True, low_mask=lm)
    c_g, g_g = t_g._build_cost(trg, ids, apply_penalty_low=True, low_mask=lm)
    t_m, trm, _, _ = _prep_state("min_only", no_app_on_low=False, w_angle=0.0)
    c_min, _ = t_m._build_cost(trm, ids, apply_penalty_low=True, low_mask=lm)

    tb = np.stack([tr.predicted_box for tr in trg])
    db = t_g._xyxy[ids]
    d_angle = t_g._angle_dists(trg, ids, tb, db)

    # 门控外严格回退 c_base；门控内与 min_only 完全一致；w_angle=0 不引入角度权重进代价
    expected_low = np.where(d_angle[:, lm] <= theta, c_min[:, lm], c_base[:, lm])
    assert np.allclose(c_g[:, lm], expected_low, rtol=0.0, atol=1e-12)
    assert np.array_equal(c_g[:, ~lm], c_base[:, ~lm])
    assert np.array_equal(g_g, g_base)
    assert np.all(c_g[:, lm] <= c_base[:, lm]), "gated_min 同样不得抬高任何低分代价"

    # theta 极大（>=1）时所有边过门 -> 严格等价于 min_only（w_angle=0）
    t_g.cfg.low_app_max_angle_dist = 2.0
    cg_max, _ = t_g._build_cost(trg, ids, apply_penalty_low=True, low_mask=lm)
    assert np.array_equal(cg_max, c_min)


def test_invalid_low_app_fusion_mode_raises():
    trk, trs, ids, lm = _prep_state("inherit")
    trk.cfg.low_app_fusion_mode = "bogus_mode"
    with pytest.raises(ValueError, match="low_app_fusion_mode"):
        trk._build_cost(trs, ids, apply_penalty_low=True, low_mask=lm)


def test_low_score_occlusion_rescue_and_determinism():
    """遮挡后只剩低分候选且外观确为本人时，非对称外观应带来 >= 基线的召回且不产生随机性。"""
    def run(mode: str):
        cfg = ConsensusMotConfig(
            min_track_len=1, appearance_source="reid", w_app=0.35,
            track_high_thresh=0.6, track_low_thresh=0.05, birth_conf_thresh=0.65,
            init_match_thr=0.70, penalty_low=0.2, score_calib_enabled=False, gmc_enabled=False,
            tai_enabled=False, strict_new_removal=True,
            low_app_fusion_mode=mode, low_app_max_angle_dist=0.5,
        )
        trk = ConsensusMotTracker(cfg, 640, 480, fps=20.0)
        e1 = np.array([1.0, 0.0, 0.0, 0.0], np.float32)
        out = []
        # 先 6 帧高分建立轨迹与外观记忆（向右匀速运动 4px/帧）
        for t in range(6):
            x = 100.0 + 4.0 * t
            out.append(trk.update(DetFrame(np.array([[x, 100, x + 40, 180]], np.float32), np.array([0.9], np.float32), feat_reid=e1[None])))
        # 接着 8 帧检测分数降低（0.2），同时位置偏移使 IoU 偏弱（模拟遮挡只露部分身体）
        for t in range(6, 14):
            x = 100.0 + 4.0 * t + 22.0  # 偏移 22px，框宽 40 -> IoU = 18/(62) ≈ 0.29 左右（低于高门，靠低分匹配）
            out.append(trk.update(DetFrame(np.array([[x, 100, x + 40, 180]], np.float32), np.array([0.2], np.float32), feat_reid=e1[None])))
        return out

    r_base = run("inherit")
    r_min1 = run("min_only")
    r_min2 = run("min_only")

    def eq(a, b):
        return all(
            len(x) == len(y) and all(ia == ib and np.array_equal(xa, ya) and sa == sb for (ia, xa, sa), (ib, ya, sb) in zip(x, y))
            for x, y in zip(a, b)
        )

    assert eq(r_min1, r_min2), "min_only 非确定性"
    n_base_late = sum(len(o) for o in r_base[6:])
    n_min_late = sum(len(o) for o in r_min1[6:])
    assert n_min_late >= n_base_late
    assert n_min_late > n_base_late, f"外观非对称救援在弱 IoU 低分找回段未产生增量（base={n_base_late}, min={n_min_late}）"
    # gated_min 在 theta=2.0 全过门时端到端也应与 min_only 一致
    # 由 test_gated_min... 已在代价矩阵层面对拍，此处确认低分找回确实非死代码即可


def test_top_level_import_no_heavy_side_effect():
    assert_import_clean(
        ["benchmark.mot_v2_proto.consensus_tracker"],
        ["torch", "cv2", "trackeval", "trackers"],
    )
