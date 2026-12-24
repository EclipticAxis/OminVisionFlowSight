# -*- coding: utf-8 -*-
"""行为契约单测：ConsensusMotConfig 的 no_app_on_low 与 w_angle（纯合成数据，<2s）。

这两个字段此前只在默认值集合中被锁定，补行为测试以保证消融调的是真实生效开关。
"""
from __future__ import annotations

import numpy as np

from benchmark.mot_v2_proto.consensus_tracker import ConsensusMotConfig, ConsensusMotTracker
from benchmark.mot_v2_types import DetFrame


def _make_trk(cfg: ConsensusMotConfig) -> ConsensusMotTracker:
    trk = ConsensusMotTracker(cfg, im_width=640, im_height=480, fps=30.0)
    e1 = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
    for t in range(4):
        x0 = 100.0 + 5.0 * t
        d = DetFrame(
            np.array([[x0, 100.0, x0 + 40.0, 180.0]], dtype=np.float32),
            np.array([0.9], dtype=np.float32),
            feat_reid=e1[None, :],
        )
        trk.update(d, gmc=None, dt=1.0)
    return trk


def test_no_app_on_low_controls_low_det_appearance():
    cfg = ConsensusMotConfig(
        min_track_len=1, appearance_source="reid", w_iou=0.5, w_app=0.5, w_conf=0.0,
        normalize_cost_weights=True, score_calib_enabled=False, gmc_enabled=False,
        no_app_on_low=True, iou_min_gate=0.1,
    )
    trk = _make_trk(cfg)
    mature = [t for t in trk.tracks if t.history_count >= cfg.min_track_len]
    assert mature

    # 一个与轨迹同向特征 e1 的低分检测，一个与轨迹正交特征 e2 的低分检测
    x0 = 105.0
    low_boxes = np.array([[x0, 100.0, x0 + 40.0, 180.0], [x0, 100.0, x0 + 40.0, 180.0]], dtype=np.float64)
    trk._xyxy = low_boxes
    trk._conf = np.array([0.05, 0.05], dtype=np.float64)
    trk._feat = np.array([[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]], dtype=np.float64)
    trk._feat_valid = np.array([True, True])
    trk._app_ok = True
    lmask = np.array([True, True])

    c_true, g_true = trk._build_cost(mature, [0, 1], apply_penalty_low=True, low_mask=lmask)
    assert g_true.all() and c_true[0, 0] == c_true[0, 1], (
        "no_app_on_low=True 时同位置不同外观的低分检测代价必须完全相同"
    )

    cfg.no_app_on_low = False
    c_false, g_false = trk._build_cost(mature, [0, 1], apply_penalty_low=True, low_mask=lmask)
    assert g_false.all()
    # 闭式验证（w_iou=w_app=0.5, w_conf=0, penalty_low=0.2, normalize=True）：
    # no_app_on_low=True 时仅几何+低分罚：c_true = d_geo + 0.2；
    # no_app_on_low=False 时两外观候选分别为 (0.5*d_geo)/1.0+0.2 与 (0.5*d_geo+0.5)/1.0+0.2，差恒为 0.5。
    assert c_false[0, 0] < c_true[0, 0] < c_false[0, 1], (c_true[0].tolist(), c_false[0].tolist())
    assert abs((c_false[0, 1] - c_false[0, 0]) - 0.5) < 1e-12


def test_w_angle_direction_cost_discriminates_motion_direction():
    cfg = ConsensusMotConfig(
        min_track_len=1, appearance_source="none", w_iou=0.5, w_app=0.0, w_conf=0.0,
        normalize_cost_weights=True, score_calib_enabled=False, gmc_enabled=False,
        angle_dt=3, iou_min_gate=0.0, w_angle=0.0,
    )
    trk = _make_trk(cfg)
    mature = [t for t in trk.tracks if t.history_count >= cfg.min_track_len]
    tb = mature[0].predicted_box
    cx, cy = (tb[0] + tb[2]) * 0.5, (tb[1] + tb[3]) * 0.5
    # 轨迹沿 +x 运动：b_right 在其前方，b_up 在其正上方（角度垂直）
    b_right = np.array([[cx + 8.0, cy - 40.0, cx + 48.0, cy + 40.0]], dtype=np.float64)
    b_up = np.array([[cx - 20.0, cy - 68.0, cx + 20.0, cy - 28.0]], dtype=np.float64)
    trk._xyxy = np.concatenate([b_right, b_up], axis=0)
    trk._conf = np.array([0.9, 0.9], dtype=np.float64)
    trk._feat = np.zeros((2, 4), dtype=np.float64)
    trk._feat_valid = np.array([False, False])

    trk.cfg.w_angle = 0.0
    c0, _ = trk._build_cost(mature, [0, 1])
    trk.cfg.w_angle = 0.5
    c1, _ = trk._build_cost(mature, [0, 1])
    assert np.isfinite(c1).all() and np.all((c1 >= 0.0) & (c1 <= 1.0))
    assert not np.allclose(c0, c1), "w_angle=0.5 必须改变代价矩阵"
    assert c1[0, 0] < c1[0, 1], "前方候选的方向代价必须低于垂直方向候选"


def _build_factorial_16_params(base: dict) -> list[dict]:
    out = []
    for ta in (False, True):
        for ti in (0.38, 0.55):
            for la in (0, 1):
                for wa in (0.0, 0.05):
                    p = dict(base)
                    p.update({
                        "tai_active_only": ta,
                        "tai_iou_thresh": ti,
                        "no_app_on_low": (la == 0),
                        "w_angle": wa,
                    })
                    out.append(p)
    return out


def test_factorial_16_configs_construct_and_deterministic():
    """完整 16 组 (tai_active_only, tai_iou_thresh, la, w_angle) 组合构造有效且双跑逐位一致。"""
    base = dict(
        min_track_len=2, score_calib_enabled=False, gmc_enabled=False,
        appearance_source="reid", w_app=0.35,
    )
    combos = _build_factorial_16_params(base)
    assert len(combos) == 16
    assert len({tuple(sorted(p.items())) for p in combos}) == 16

    def run(params):
        trk = ConsensusMotTracker(ConsensusMotConfig(**params), 640, 480, fps=20.0)
        outs = []
        for t in range(40):
            confs = np.array([0.85, 0.22 if t % 3 else 0.88], dtype=np.float32)
            b = np.array([
                [100.0 + 4 * t, 100.0, 140.0 + 4 * t, 180.0],
                [260.0 - 2 * t, 105.0, 300.0 - 2 * t, 185.0],
            ], dtype=np.float32)
            feats = np.array([[1.0, 0, 0, 0], [0, 1.0, 0, 0]], dtype=np.float32)
            if t % 4 != 3:
                # 与第一目标高度重叠但外观不同的低分候选，触发低分外观/方向/TAI 分支
                b = np.concatenate([b, np.array([[102.0 + 4 * t, 102.0, 142.0 + 4 * t, 178.0]], dtype=np.float32)], axis=0)
                confs = np.concatenate([confs, np.array([0.15], dtype=np.float32)], axis=0)
                feats = np.concatenate([feats, np.array([[0.0, 1.0, 0, 0]], dtype=np.float32)], axis=0)
            outs.append(trk.update(DetFrame(b, confs, feat_reid=feats)))
        return outs

    for params in combos:
        r1 = run(params)
        r2 = run(params)
        for a, b in zip(r1, r2):
            assert len(a) == len(b)
            for (ida, xa, sa), (idb, xb, sb) in zip(a, b):
                assert ida == idb and sa == sb and np.array_equal(xa, xb)
