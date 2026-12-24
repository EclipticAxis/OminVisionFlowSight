# -*- coding: utf-8 -*-
"""共识关联跟踪器（benchmark/mot_v2_proto/consensus_tracker.py）单元测试。

全部合成数据，不依赖 GPU / 外部数据集，运行 <10s。
"""

from __future__ import annotations

import time

import numpy as np
import pytest
from scipy.optimize import linear_sum_assignment

from benchmark.mot_v2_proto.consensus_tracker import (
    ConsensusMotConfig,
    ConsensusMotTracker,
    _ProtoBank,
    _consensus_peel,
)
from benchmark.mot_v2_types import DetFrame

EXPECTED_CONFIG_FIELDS = {
    "vel_tau_sec": 5.0, "q_pos_ratio": 0.05, "q_vel_ratio": 0.00625,
    "r_pos_ratio": 0.05, "r_size_ratio": 0.05, "nsa_conf_enabled": False,
    "use_maha_gate": False, "maha_gate": 13.277,
    "track_high_thresh": 0.6, "track_low_thresh": 0.1,
    "birth_conf_thresh": 0.7, "track_buffer": 60, "min_track_len": 3,
    "strict_new_removal": True, "max_output_misses": 0,
    "assoc_mode": "consensus_peel", "init_match_thr": 0.70,
    "reduce_step": 0.05, "w_iou": 0.5, "w_app": 0.5, "w_conf": 0.1,
    "w_angle": 0.0, "w_maha": 0.0, "normalize_cost_weights": True,
    "hmiou_strength": 1.0, "iou_min_gate": 0.1, "angle_dt": 3,
    "low_conf_mode": "mixed_penalty", "penalty_low": 0.2,
    "second_iou_min": 0.5, "no_app_on_low": True,
    "appearance_source": "reid", "proto_bank_size": 4, "proto_ema_base": 0.95,
    "proto_lr_scale": 4.0, "proto_merge_sim": 0.85, "proto_age_decay": 0.995,
    "app_update_min_conf": 0.2, "app_update_max_ioa": 0.35,
    "app_update_on_low": False,
    "tai_enabled": True, "tai_iou_thresh": 0.55, "tai_app_exempt_sim": 0.45,
    "tai_active_only": False,
    "ocr_enabled": False, "ocr_iou_thresh": 0.3, "oru_enabled": False,
    "gmc_enabled": True,
    "scale_q_unit_fix": False, "scale_q_size_ratio": 0.03,
    "scale_vel_tau_sec": 0.0, "nonactive_scale_vel_zero": False,
    "low_app_fusion_mode": "inherit", "low_app_max_angle_dist": 0.5,
}


def _frame(boxes, confs, feats=None):
    xyxy = np.asarray(boxes, dtype=np.float32).reshape(-1, 4)
    conf = np.asarray(confs, dtype=np.float32).reshape(-1)
    feat = None
    if feats is not None:
        feat = np.asarray(feats, dtype=np.float32).reshape(len(xyxy), -1)
    return DetFrame(xyxy=xyxy, conf=conf, feat_reid=feat)


def _empty_frame():
    return DetFrame(xyxy=np.zeros((0, 4), np.float32),
                    conf=np.zeros(0, dtype=np.float32))


def _moving_box(t, x0=100.0, y0=100.0, w=40.0, h=60.0, vx=2.0, vy=1.0):
    return [x0 + vx * t, y0 + vy * t, x0 + vx * t + w, y0 + vy * t + h]


def _run(tracker, frames):
    return [tracker.update(f) for f in frames]


def test_config_fields_and_defaults():
    cfg = ConsensusMotConfig()
    for name, default in EXPECTED_CONFIG_FIELDS.items():
        assert hasattr(cfg, name), f"缺字段 {name}"
        assert getattr(cfg, name) == default, f"{name} 默认值不符"


def test_single_target_min_track_len_3():
    trk = ConsensusMotTracker()
    frames = [_frame([_moving_box(t)], [0.9]) for t in range(20)]
    outs = _run(trk, frames)
    assert outs[0] == [] and outs[1] == []
    for t in range(2, 20):
        assert len(outs[t]) == 1
        assert outs[t][0][0] == 1
        assert np.allclose(outs[t][0][1], _moving_box(t), atol=3.0)
        assert outs[t][0][2] == pytest.approx(0.9)


def test_single_target_min_track_len_1():
    cfg = ConsensusMotConfig(min_track_len=1)
    trk = ConsensusMotTracker(cfg)
    out = trk.update(_frame([_moving_box(0)], [0.9]))
    assert len(out) == 1 and out[0][0] == 1


def test_single_frame_noise_removed_strict():
    trk = ConsensusMotTracker()
    frames = [_frame([_moving_box(t)], [0.9]) for t in range(20)]
    frames.append(_frame([_moving_box(20), [500.0, 500.0, 540.0, 560.0]],
                         [0.9, 0.95]))
    outs = _run(trk, frames)
    noise_out = [o for o in outs[20] if o[0] != 1]
    assert noise_out == []  # state='new' 未成熟轨出生当帧不输出
    # 出生当帧契约：噪声轨此刻仍在 tracks（history_count=1, misses=0,
    # state='new'）；strict_new_removal 只在后续帧未匹配时才触发删除。
    newborns = [tr for tr in trk.tracks if tr.history_count == 1]
    assert len(newborns) == 1
    assert newborns[0].misses == 0 and newborns[0].state == "new"
    noise_id = newborns[0].track_id
    # 再跑一帧空帧：未匹配且未成熟 + strict_new_removal -> 当帧立即删除
    _run(trk, [_empty_frame()])
    assert all(tr.track_id != noise_id for tr in trk.tracks)
    assert not any(tr.history_count == 1 for tr in trk.tracks)
    # 成熟轨（ID 1）仍保留，仅未匹配 misses+1（state -> 'lost'）
    assert any(tr.track_id == 1 and tr.misses == 1 for tr in trk.tracks)


def test_strict_new_removal_continuity():
    present = [_frame([_moving_box(t)], [0.9]) for t in range(2)]
    absent = [_empty_frame() for _ in range(3)]
    trk = ConsensusMotTracker()
    _run(trk, present + absent)
    assert trk.tracks == []  # 未成熟且 strict：立即删除
    cfg = ConsensusMotConfig(strict_new_removal=False)
    trk2 = ConsensusMotTracker(cfg)
    _run(trk2, present + absent)
    assert len(trk2.tracks) == 1  # 宽松：保留未成熟轨
    assert trk2.tracks[0].state == "new"
    assert trk2.tracks[0].misses == 3


def test_track_buffer_recover_vs_expire():
    box = [100.0, 100.0, 140.0, 160.0]
    cfg = ConsensusMotConfig(track_buffer=10)
    trk = ConsensusMotTracker(cfg)
    frames = [_frame([box], [0.9]) for _ in range(5)]
    frames += [_empty_frame() for _ in range(5)]  # N=5 < buffer
    frames.append(_frame([box], [0.9]))
    outs = _run(trk, frames)
    assert outs[-1][0][0] == 1  # 恢复原 ID
    cfg2 = ConsensusMotConfig(track_buffer=10)
    trk2 = ConsensusMotTracker(cfg2)
    frames2 = [_frame([box], [0.9]) for _ in range(5)]
    frames2 += [_empty_frame() for _ in range(15)]  # N=15 > buffer
    frames2.append(_frame([box], [0.9]))
    _run(trk2, frames2)
    assert trk2._next_id == 3  # ID 1 已删除，重生为 ID 2


@pytest.mark.parametrize("low_conf_mode", ["two_stage", "mixed_penalty"])
def test_low_conf_extension(low_conf_mode):
    cfg = ConsensusMotConfig(low_conf_mode=low_conf_mode)
    trk = ConsensusMotTracker(cfg)
    frames = []
    for t in range(20):
        conf = 0.9 if t < 10 or t >= 16 else 0.3  # 10..15 低分（>0.1 <0.6）
        frames.append(_frame([_moving_box(t)], [conf]))
    outs = _run(trk, frames)
    for t in range(9, 20):
        assert len(outs[t]) == 1 and outs[t][0][0] == 1, f"帧 {t} 丢 ID"


def test_consensus_peel_vs_hungarian():
    cost = np.array([[0.10, 0.15, 0.90],
                     [0.15, 0.10, 0.90],
                     [0.12, 0.90, 0.90]])
    gate = np.ones((3, 3), bool)
    pairs = _consensus_peel(cost, gate, init_thr=0.5, reduce_step=0.05)
    got = {(i, j) for i, j, _ in pairs}
    assert got == {(0, 0), (1, 1)}  # 只拿互为最优子集
    r, c = linear_sum_assignment(cost)
    hun = set(zip(r.tolist(), c.tolist()))
    assert (2, 2) in hun and (2, 2) not in got  # 匈牙利强行配妥协对
    # 确定性
    assert _consensus_peel(cost, gate, 0.5, 0.05) == pairs
    # gate 排除假配对
    gate2 = gate.copy(); gate2[1, 1] = False
    got2 = {(i, j) for i, j, _ in _consensus_peel(cost, gate2, 0.5, 0.05)}
    assert (1, 1) not in got2
    # --- 阈值行为（已与 _consensus_peel 实际实现逐例核对） ---
    # cost3：两对都是互为最优。(0,0)=0.55 < 0.6 第一轮立即成交；(1,1)=0.68
    # >= 0.6 被拒，而阈值只降不升，之后任何 reduce_step 都不会再接受它。
    cost3 = np.array([[0.55, 0.90], [0.90, 0.68]])
    g3 = np.ones((2, 2), bool)
    for step in (0.2, 0.05, 0.0):
        got3 = {(i, j) for i, j, _ in _consensus_peel(cost3, g3, 0.6, step)}
        assert got3 == {(0, 0)}
    # cost4：真正区分"降阈值"的用例。(1,0)=0.40 在第一轮并非互为最优
    # （col0 的最优行是 row0），第一轮 (0,1)=0.20 成交并移除行列后，
    # (1,0) 才在第二轮成为互为最优。
    cost4 = np.array([[0.30, 0.20, 0.90],
                      [0.40, 0.90, 0.45]])
    g4 = np.ones((2, 3), bool)
    pairs_small = _consensus_peel(cost4, g4, 0.6, 0.05)
    # 接受顺序即轮次顺序：先第一轮 (0,1)，后第二轮 (1,0)
    assert [(i, j) for i, j, _ in pairs_small] == [(0, 1), (1, 0)]
    assert [c for _, _, c in pairs_small] == [pytest.approx(0.20),
                                              pytest.approx(0.40)]
    # 大步长 reduce_step=0.2：第二轮阈值降到 0.4，0.40 不满足 < 0.4 -> 拒
    got_big = {(i, j) for i, j, _ in _consensus_peel(cost4, g4, 0.6, 0.2)}
    assert got_big == {(0, 1)}
    # 固定阈值 reduce_step=0.0：第二轮阈值保持 0.6，0.40 < 0.6 仍成交
    got_fix = {(i, j) for i, j, _ in _consensus_peel(cost4, g4, 0.6, 0.0)}
    assert got_fix == {(0, 1), (1, 0)}
    # 确定性：同输入同输出（逐字节一致）
    assert _consensus_peel(cost4, g4, 0.6, 0.05) == pairs_small


def _prepare_birth_direct(trk, boxes, confs, feats=None):
    """直接构造 _birth 入口的内部帧状态（隔离主关联对 lost 轨的重匹配干扰）。"""
    fr = _frame(boxes, confs, feats)
    trk._xyxy = fr.xyxy.astype(np.float64)
    trk._conf = fr.conf.astype(np.float64)
    trk._feat, trk._app_ok = trk._select_features(fr)
    trk._feat_valid = (
        np.linalg.norm(trk._feat, axis=1) >= 1e-8
        if trk._app_ok and trk._feat is not None
        else np.zeros(len(fr.xyxy), dtype=bool)
    )
    trk._safe_app = np.ones(len(fr.xyxy), dtype=bool)
    trk._det_matched = set()
    trk._matched = {}


def test_tai_active_only_filters_lost_and_unmatched_new_ghosts():
    # 先造一条确认轨（默认 appearance_source='reid' 但特征全零 -> 无外观库亦可测 IoU TAI）
    trk_old = ConsensusMotTracker(
        ConsensusMotConfig(min_track_len=1, track_high_thresh=0.5, birth_conf_thresh=0.5,
                           tai_iou_thresh=0.5, appearance_source="none"),
        100, 100, fps=30.0,
    )
    trk_new = ConsensusMotTracker(
        ConsensusMotConfig(min_track_len=1, track_high_thresh=0.5, birth_conf_thresh=0.5,
                           tai_iou_thresh=0.5, appearance_source="none",
                           tai_active_only=True),
        100, 100, fps=30.0,
    )
    for t in (trk_old, trk_new):
        t.update(_frame([[0.0, 0.0, 20.0, 20.0]], [0.9]))
        assert len(t.tracks) == 1 and t.tracks[0].misses == 0

    # 场景 A：轨因遮挡/未匹配成为 lost（misses=4, state='lost'），候选与其预测框 IoU≈0.90
    for t in (trk_old, trk_new):
        t.tracks[0].misses = 4
        t.tracks[0].state = "lost"
        _prepare_birth_direct(t, [[1.0, 0.0, 21.0, 20.0]], [0.95])
        t._birth(np.array([0]))
    assert len(trk_old.tracks) == 1  # 旧默认：lost 鬼影框照样拦截出生
    assert len(trk_new.tracks) == 2  # active_only=True：不对 lost 鬼影框抑制新生

    # 场景 B：strict_new_removal=False 留下的未匹配 new 轨（state='new' 但 misses=2）也不是活跃轨
    trk_b = ConsensusMotTracker(
        ConsensusMotConfig(min_track_len=3, track_high_thresh=0.5, birth_conf_thresh=0.5,
                           tai_iou_thresh=0.5, appearance_source="none",
                           tai_active_only=True),
        100, 100, fps=30.0,
    )
    trk_b.update(_frame([[0.0, 0.0, 20.0, 20.0]], [0.9]))
    assert trk_b.tracks[0].state == "new"
    trk_b.tracks[0].misses = 2
    _prepare_birth_direct(trk_b, [[1.0, 0.0, 21.0, 20.0]], [0.95])
    trk_b._birth(np.array([0]))
    assert len(trk_b.tracks) == 2


def test_tai_active_only_keeps_active_and_newborn_nms_and_app_exemption():
    # 活跃轨抑制 + 本帧新生轨之间仍做 NMS；同时验证外观豁免阈值语义
    def _make():
        t = ConsensusMotTracker(
            ConsensusMotConfig(min_track_len=1, track_high_thresh=0.5, birth_conf_thresh=0.5,
                               tai_iou_thresh=0.5, tai_app_exempt_sim=0.55,
                               appearance_source="reid", tai_active_only=True),
            100, 100, fps=30.0,
        )
        t.update(_frame([[0.0, 0.0, 20.0, 20.0]], [0.9], feats=[[1.0, 0.0]]))
        assert len(t.tracks) == 1 and t.tracks[0].app_bank is not None
        return t

    # 1) 活跃轨（misses=0）重叠、同人特征（cos=1.0 >= 0.55）-> 抑制
    t1 = _make()
    _prepare_birth_direct(t1, [[0.5, 0.0, 20.5, 20.0]], [0.95], feats=[[1.0, 0.0]])
    t1._birth(np.array([0]))
    assert len(t1.tracks) == 1

    # 2) 同样重叠活跃轨，但异人特征（cos=0.0 < 0.55）-> 外观豁免放行出生
    t2 = _make()
    _prepare_birth_direct(t2, [[0.5, 0.0, 20.5, 20.0]], [0.95], feats=[[0.0, 1.0]])
    t2._birth(np.array([0]))
    assert len(t2.tracks) == 2

    # 3) 远离活跃轨的两个互相重叠候选（IoU=1.0）：高分者出生，次分者被本帧新生轨（state='new', misses=0）NMS 拦截
    t3 = _make()
    _prepare_birth_direct(
        t3, [[50.0, 0.0, 70.0, 20.0], [50.0, 0.0, 70.0, 20.0]], [0.95, 0.90],
        feats=[[0.0, 1.0], [0.0, 1.0]],
    )
    t3._birth(np.array([0, 1]))
    assert len(t3.tracks) == 2
    assert t3.tracks[1].score == pytest.approx(0.95)  # 高分先出生，0.90 的同框候选被新生轨 NMS 拦截
