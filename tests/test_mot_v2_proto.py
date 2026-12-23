"""MotCore-V2 原型（benchmark/mot_v2_proto）单元测试。

全部使用合成数据，不依赖 GPU 或外部数据集，运行 <10s。
"""

from __future__ import annotations

import dataclasses

import numpy as np
import pytest

from benchmark.mot_v2_proto import MotV2Config, MotV2Prototype
from benchmark.mot_v2_proto.appearance import AppearanceMemory, cosine_sim
from benchmark.mot_v2_proto.kalman import ScaleDampedKalman
from benchmark.mot_v2_types import DetFrame

# 文档 §3.4 列出的全部字段与默认值（防漏字段回归）
EXPECTED_CONFIG_FIELDS = {
    "motion_type": "dkf", "vel_tau_sec": 2.0, "q_pos_ratio": 0.05,
    "q_vel_ratio": 0.00625, "r_pos_ratio": 0.05, "r_size_ratio": 0.05,
    "maha_gate": 13.277, "use_maha_gate": True, "nsa_conf_enabled": False,
    "qoe_occlusion_r_boost": 4.0, "qoe_overlap_thresh": 0.3,
    "track_high_thresh": 0.5, "track_low_thresh": 0.1, "new_track_thresh": 0.6,
    "track_buffer": 30, "match_thresh": 0.8, "second_match_thresh": 0.5,
    "fuse_score": True, "cost_maha_weight": 0.0, "ocm_enabled": False,
    "ocm_weight": 0.2, "ocm_delta_t": 3, "hmiou_enabled": False,
    "tcm_enabled": False, "tcm_weight": 0.1,
    "appearance_source": "none", "appearance_weight": 0.5,
    "use_adaptive_app_weight": True, "proto_bank_size": 4, "proto_ema": 0.9,
    "proto_age_decay": 0.995, "app_update_min_conf": 0.5,
    "app_update_max_overlap": 0.3, "appear_thresh": 0.7,
    "unconfirmed_policy": "next_frame", "tentative_window": 3,
    "tentative_required_hits": 2, "max_output_misses": 0, "tai_enabled": False,
    "tai_iou_thresh": 0.65, "tai_app_sim_thresh": 0.35, "defer_ambiguous": False,
    "defer_margin": 0.08, "defer_max_age": 1, "reassign_enabled": False,
    "reassign_app_sim_thresh": 0.75, "reassign_margin": 0.15,
    "reassign_max_per_frame": 1, "ocr_enabled": False, "ocr_iou_thresh": 0.3,
    "oru_enabled": False, "gmc_enabled": False, "seed": 0,
}


def make_frame(boxes, confs, feats=None, feat_name="feat_p3") -> DetFrame:
    xyxy = np.asarray(boxes, dtype=np.float32).reshape(-1, 4)
    conf = np.asarray(confs, dtype=np.float32).reshape(-1)
    kwargs = {}
    if feats is not None:
        kwargs[feat_name] = np.asarray(feats, dtype=np.float32).reshape(len(xyxy), -1)
    return DetFrame(xyxy=xyxy, conf=conf, **kwargs)


def run_sequence(tracker, frames, gmcs=None):
    outs = []
    for t, fr in enumerate(frames):
        g = gmcs[t] if gmcs is not None else None
        outs.append(tracker.update(fr, gmc=g))
    return outs


def moving_box(cx, cy, w=60.0, h=100.0):
    return [cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2]


def make_kf(box=(100.0, 100.0, 160.0, 200.0)) -> ScaleDampedKalman:
    kf = ScaleDampedKalman(60.0)
    kf.initial_state(*box)
    return kf


# --------------------------------------------------------------------- #
# 1. 配置字段契约
# --------------------------------------------------------------------- #
def test_config_fields_match_design_contract():
    cfg = MotV2Config()
    fields = {f.name: getattr(cfg, f.name) for f in dataclasses.fields(cfg)}
    for name, default in EXPECTED_CONFIG_FIELDS.items():
        assert name in fields, f"MotV2Config 缺少字段 {name}"
        assert fields[name] == default, f"{name} 默认值 {fields[name]!r} != 契约 {default!r}"


# --------------------------------------------------------------------- #
# 2. Kalman 收敛 / 阻尼 / 马氏距离
# --------------------------------------------------------------------- #
def test_kalman_converges_and_damps():
    kf = make_kf()
    cx_true, cy_true = 130.0, 150.0
    rng_boxes = []
    for _ in range(40):
        cx_true += 4.0  # 4 px / 帧 匀速
        rng_boxes.append(moving_box(cx_true, cy_true))
    err0 = None
    for b in rng_boxes:
        kf.predict(1.0)
        kf.correct(b, conf=0.9)
        err = abs(kf.current_xyxy()[0] + 30.0 - cx_true)  # x1 = cx - 30
        if err0 is None:
            err0 = err
    assert err < 0.5 * err0  # 稳态误差显著下降
    lw, lh = kf.x[2], kf.x[3]
    assert 2.0 < np.exp(lw) < 1e6 and 2.0 < np.exp(lh) < 1e6

    # 阻尼 vs 无阻尼：遮挡 5 帧预测位移更小
    kf_d = make_kf()
    kf_u = ScaleDampedKalman(1e9)  # 近似无阻尼
    kf_u.initial_state(100.0, 100.0, 160.0, 200.0)
    for kf in (kf_d, kf_u):
        for _ in range(10):  # 先建立速度
            kf.predict(1.0)
            kf.correct(moving_box(130.0 + 4.0 * (kf.age if hasattr(kf, "age") else 0), 150.0), conf=0.9)
    # 手动赋速度便于对照
    kf_d.x[4] = kf_u.x[4] = 20.0
    kf_d.x[5] = kf_u.x[5] = 0.0
    p0_d = kf_d.current_xyxy().copy()
    p0_u = kf_u.current_xyxy().copy()
    for _ in range(5):
        kf_d.predict(1.0)
        kf_u.predict(1.0)
    disp_d = np.linalg.norm(kf_d.current_xyxy()[:2] - p0_d[:2])
    disp_u = np.linalg.norm(kf_u.current_xyxy()[:2] - p0_u[:2])
    assert 0 < disp_d < disp_u


def test_kalman_maha_computed_before_correct():
    kf = make_kf()
    kf.predict(1.0)
    good = moving_box(130.0, 150.0)
    far = moving_box(430.0, 450.0)
    m_far = kf.maha_distance_sq(far)
    m_good = kf.maha_distance_sq(good)
    assert m_far > m_good
    assert not kf.gate_pass(far, 13.277, True)
    kf.correct(good, conf=0.9)
    # correct 之后对新观测的 maha 应变小（预测已贴近观测）
    assert kf.maha_distance_sq(good) < m_good + 1e-9


# --------------------------------------------------------------------- #
# 3. Kalman GMC 平移
# --------------------------------------------------------------------- #
def test_kalman_gmc_translation():
    kf = make_kf()
    kf.x[4] = 3.0  # vx
    kf.predict(1.0)
    cx0, cy0, vx0 = kf.x[0], kf.x[1], kf.x[4]
    M = np.array([[1.0, 0.0, 40.0], [0.0, 1.0, -25.0]])
    kf.apply_gmc(M)
    assert kf.x[0] == pytest.approx(cx0 + 40.0)
    assert kf.x[1] == pytest.approx(cy0 - 25.0)
    assert kf.x[4] == pytest.approx(vx0)  # 平移不影响速度
    kf.predict(1.0)
    a = 60.0 * (1.0 - np.exp(-1.0 / 60.0))  # 阻尼积分位移系数
    box = kf.current_xyxy()
    assert 0.5 * (box[0] + box[2]) == pytest.approx(cx0 + 40.0 + a * vx0, rel=1e-6)


# --------------------------------------------------------------------- #
# 4. 多原型外观记忆
# --------------------------------------------------------------------- #
def test_appearance_memory_multicluster():
    dim = 8
    e_a = np.zeros(dim); e_a[0] = 1.0   # 正面簇
    e_b = np.zeros(dim); e_b[1] = 1.0   # 背面簇（正交）
    bank = AppearanceMemory(bank_size=4, ema=0.9, age_decay=0.995)
    for f in range(6):
        bank.add_or_update(e_a + 0.01 * np.sin(f), frame_idx=f)
    for f in range(6, 12):
        bank.add_or_update(e_b + 0.01 * np.cos(f), frame_idx=f)
    assert len(bank) == 2
    assert bank.raw_max_sim(e_a) > 0.9
    assert bank.raw_max_sim(e_b) > 0.9
    assert cosine_sim(e_a, e_b) == pytest.approx(0.0, abs=1e-9)

    # bank_size=1 单均值记忆：背面覆盖正面后，正面向量匹配能力受限
    single = AppearanceMemory(bank_size=1, ema=0.5, age_decay=0.995)
    for f in range(10):
        single.add_or_update(e_a, frame_idx=f)
    assert single.raw_max_sim(e_a) > 0.99
    for f in range(10, 30):
        single.add_or_update(e_b, frame_idx=f)
    assert len(single) == 1
    assert single.raw_max_sim(e_a) < 0.5


# --------------------------------------------------------------------- #
# 5. 匀速单目标 20 帧 ID 稳定
# --------------------------------------------------------------------- #
def test_single_object_constant_id():
    trk = MotV2Prototype(MotV2Config())
    frames = [
        make_frame([moving_box(100 + 5 * t, 120)], [0.9]) for t in range(20)
    ]
    outs = run_sequence(trk, frames)
    assert all(len(o) == 1 for o in outs)
    assert all(o[0][0] == 1 for o in outs)
    # 输出框应贴近真实框
    last_box = outs[-1][0][1]
    assert abs(last_box[0] - (100 + 5 * 19 - 30)) < 5.0


# --------------------------------------------------------------------- #
# 6. 低置信遮挡找回（ByteTrack 二阶段语义）
# --------------------------------------------------------------------- #
def test_low_score_recovery_and_low_thresh_change():
    def build(low_thresh, buffer):
        cfg = MotV2Config()
        cfg.track_low_thresh = low_thresh
        cfg.track_buffer = buffer
        return MotV2Prototype(cfg)

    frames = []
    for t in range(20):
        c = 0.3 if 10 <= t < 15 else 0.9
        frames.append(make_frame([moving_box(200, 200)], [c]))

    outs = run_sequence(build(0.1, 30), frames)
    assert all(o[0][0] == 1 for o in outs)  # 低分阶段持续关联原 ID

    outs2 = run_sequence(build(0.4, 2), frames)
    late_ids = {o[0][0] for o in outs2[15:] if o}
    assert late_ids != {1}  # 低分被完全忽略 + 短 buffer → ID 发生变化


# --------------------------------------------------------------------- #
# 7. 未确认噪声轨抑制
# --------------------------------------------------------------------- #
def test_tentative_noise_not_output_and_cleaned():
    trk = MotV2Prototype(MotV2Config())
    frames = [make_frame([moving_box(100, 100)], [0.9]) for _ in range(19)]
    frames.append(make_frame([moving_box(100, 100), moving_box(500, 400)], [0.9, 0.9]))
    frames.append(make_frame([moving_box(100, 100)], [0.9]))
    outs = run_sequence(trk, frames)
    assert [o[0] for o in outs[19]] == [1]  # 第 20 帧噪声 tentative 不可见
    assert [o[0] for o in outs[20]] == [1]  # 第 21 帧噪声轨已被清理
    assert all(len(trk.tracks) == 1 for _ in [0])


# --------------------------------------------------------------------- #
# 8 / 9. TAI 抑制与外观豁免
# --------------------------------------------------------------------- #
def _tai_scene(cfg, tai=True):
    cfg.tai_enabled = tai
    trk = MotV2Prototype(cfg)
    frames = []
    for t in range(10):
        frames.append(make_frame([moving_box(100, 100)], [0.9]))
    for t in range(10, 20):
        # A 的真实检测 + 紧贴 A 的重复分裂检测（与 A 的 IoU 很高）
        frames.append(make_frame(
            [moving_box(100, 100), moving_box(105, 100)], [0.95, 0.9]))
    return trk, frames


def test_tai_suppresses_duplicate_birth():
    cfg = MotV2Config()
    trk, frames = _tai_scene(cfg)
    outs = run_sequence(trk, frames)
    ids_last = {tid for tid, _, _ in outs[-1]}
    assert ids_last == {1}

    cfg2 = MotV2Config()  # 对照：TAI 关闭 → 分裂检测长成新轨
    trk2, frames2 = _tai_scene(cfg2, tai=False)
    outs2 = run_sequence(trk2, frames2)
    assert len(outs2[-1]) >= 2


def test_tai_appearance_exemption():
    dim = 16
    e1 = np.zeros(dim); e1[0] = 1.0
    e2 = np.zeros(dim); e2[1] = 1.0  # 与 e1 正交
    cfg = MotV2Config()
    cfg.tai_enabled = True
    cfg.appearance_source = "p3"
    trk = MotV2Prototype(cfg)
    frames = []
    for t in range(10):
        frames.append(make_frame([moving_box(100, 100)], [0.9], feats=[e1]))
    for t in range(10, 20):
        # 新目标框与旧目标 IoU>0.7，但外观正交 → 应豁免 TAI 出生
        frames.append(make_frame(
            [moving_box(100, 100), moving_box(115, 100)], [0.9, 0.9],
            feats=[e1, e2]))
    outs = run_sequence(trk, frames)
    ids_last = {tid for tid, _, _ in outs[-1]}
    assert ids_last == {1, 2}


# --------------------------------------------------------------------- #
# 10. lost buffer 保持与恢复
# --------------------------------------------------------------------- #
def test_lost_buffer_recovery_and_expiry():
    def build(buffer):
        cfg = MotV2Config()
        cfg.track_buffer = buffer
        return MotV2Prototype(cfg)

    def frames_for(gap):
        frames = [make_frame([moving_box(300, 300)], [0.9]) for _ in range(10)]
        frames += [make_frame([], []) for _ in range(gap)]
        frames += [make_frame([moving_box(300, 300)], [0.9]) for _ in range(5)]
        return frames

    outs = run_sequence(build(30), frames_for(10))
    assert outs[-1][0][0] == 1  # 10 帧内恢复同 ID

    outs2 = run_sequence(build(3), frames_for(10))
    assert outs2[-1][0][0] != 1  # buffer 过期 → 新 ID


# --------------------------------------------------------------------- #
# 11. max_output_misses 输出策略
# --------------------------------------------------------------------- #
def test_max_output_misses():
    cfg0 = MotV2Config()  # 默认 0：丢失帧不输出
    frames = [make_frame([moving_box(150, 150)], [0.9]) for _ in range(10)]
    frames += [make_frame([], []) for _ in range(3)]
    frames += [make_frame([moving_frame := moving_box(150, 150)], [0.9]) for _ in range(3)]
    outs = run_sequence(MotV2Prototype(cfg0), frames)
    assert all(len(o) == 0 for o in outs[10:13])
    assert outs[13][0][0] == 1  # 内部保留并恢复同 ID

    cfg5 = MotV2Config()
    cfg5.max_output_misses = 5
    outs5 = run_sequence(MotV2Prototype(cfg5), frames)
    assert all(len(o) == 1 and o[0][0] == 1 for o in outs5[10:13])


# --------------------------------------------------------------------- #
# 12. GMC 补偿匹配
# --------------------------------------------------------------------- #
def test_gmc_compensation():
    n = 15
    shift = 60.0
    base = [moving_box(200, 200), moving_box(400, 300)]
    frames = []
    for t in range(n):
        off = shift * t  # 相机每帧 +shift px，图像坐标整体漂移
        frames.append(make_frame(
            [[b[0] + off, b[1], b[2] + off, b[3]] for b in base], [0.9, 0.9]))
    M = np.array([[1.0, 0.0, shift], [0.0, 1.0, 0.0]])
    gmcs = [np.eye(2, 3) if t == 0 else M for t in range(n)]

    cfg_on = MotV2Config()
    cfg_on.gmc_enabled = True
    outs_on = run_sequence(MotV2Prototype(cfg_on), frames, gmcs=gmcs)
    assert all(len(o) == 2 for o in outs_on)
    assert {tid for tid, _, _ in outs_on[-1]} == {1, 2}

    cfg_off = MotV2Config()  # 关闭 GMC：强平移 + 短 buffer → 断轨后新 ID
    cfg_off.track_buffer = 4
    cfg_off.track_high_thresh = 0.4
    cfg_off.max_output_misses = 2
    cfg_off.unconfirmed_policy = "immediate"  # 断轨重生即可见，便于观察 ID 膨胀
    outs_off = run_sequence(MotV2Prototype(cfg_off), frames)
    ids_off = {tid for o in outs_off for tid, _, _ in o}
    assert len(ids_off) > 2


# --------------------------------------------------------------------- #
# 13. 确定性
# --------------------------------------------------------------------- #
def test_determinism_all_enhancements():
    def build():
        cfg = MotV2Config()
        cfg.appearance_source = "p3"
        cfg.tai_enabled = True
        cfg.defer_ambiguous = True
        cfg.oru_enabled = True
        cfg.ocr_enabled = True
        cfg.reassign_enabled = True
        cfg.ocm_enabled = True
        cfg.hmiou_enabled = True
        cfg.tcm_enabled = True
        cfg.nsa_conf_enabled = True
        cfg.cost_maha_weight = 0.1
        cfg.gmc_enabled = True
        return MotV2Prototype(cfg)

    dim = 8
    rng = np.random.default_rng(7)
    emb_a = rng.normal(size=dim); emb_a /= np.linalg.norm(emb_a)
    emb_b = rng.normal(size=dim); emb_b /= np.linalg.norm(emb_b)
    frames = []
    n = 25
    for t in range(n):
        boxes = [
            moving_box(100 + 3 * t + (20 if t > 12 else 0), 100),
            moving_box(400 - 2 * t, 350),
        ]
        confs = [0.9, 0.85]
        feats = [emb_a, emb_b]
        if 8 <= t < 12:  # 目标 1 低分遮挡
            confs[0] = 0.3
        if t in (10, 18):  # 噪声分裂帧
            boxes.append(moving_box(105 + 3 * t + (20 if t > 12 else 0), 100))
            confs.append(0.8)
            feats.append(emb_a)
        frames.append(make_frame(boxes, confs, feats=feats))
    shift = 2.0
    gmcs = [np.eye(2, 3) if t == 0 else np.array([[1.0, 0.0, shift], [0.0, 1.0, 0.0]]) for t in range(n)]

    outs1 = run_sequence(build(), frames, gmcs=gmcs)
    outs2 = run_sequence(build(), frames, gmcs=gmcs)
    assert len(outs1) == len(outs2)
    for o1, o2 in zip(outs1, outs2):
        assert [x[0] for x in o1] == [x[0] for x in o2]
        for (_, b1, s1), (_, b2, s2) in zip(o1, o2):
            assert np.array_equal(b1, b2)
            assert s1 == s2


# --------------------------------------------------------------------- #
# 14. ORU 遮挡恢复
# --------------------------------------------------------------------- #
def test_oru_recovery():
    cfg = MotV2Config()
    cfg.oru_enabled = True
    trk = MotV2Prototype(cfg)
    frames = [make_frame([moving_box(100 + 5 * t, 150)], [0.9]) for t in range(10)]
    frames += [make_frame([], []) for _ in range(4)]
    frames += [make_frame([moving_box(100 + 5 * t, 150)], [0.9]) for t in range(14, 20)]
    outs = run_sequence(trk, frames)
    assert outs[-1][0][0] == 1
    box = outs[-1][0][1]
    assert np.all(np.isfinite(box))
    assert np.allclose(box, moving_box(100 + 5 * 19, 150), atol=8.0)
    assert trk.tracks[0].misses == 0


# --------------------------------------------------------------------- #
# 16+. 向量化等价回归（新增，2026-12：_associate / maha / appearance 向量化）
# --------------------------------------------------------------------- #
# 对拍策略：测试内嵌 _SlowRefTracker 子类，把 _associate 覆盖回向量化前的
# 逐 (track, det) 慢速路径（逐对 _box_iou_matrix + 单值 maha_distance_sq +
# 逐对 _pair_cost），其余逻辑（predict / correct / 生命周期 / 输出）与新版
# 共用同一份代码。两个实例在相同合成序列上逐帧对拍，断言输出完全一致。

import time

from scipy.optimize import linear_sum_assignment

from benchmark.mot_v2_proto.tracker import (
    _INVALID_COST,
    _IOC_GATE_HMIOU,
    _box_iou_matrix,
    cfg_hmiou,
)


class _SlowRefTracker(MotV2Prototype):
    """向量化前 _associate 的逐对参考实现（测试内嵌，对拍专用）。"""

    def _associate(self, tracks, det_ids, max_cost, iou_floor, allow_maha, use_app=True):
        if not tracks or not det_ids:
            return [], list(tracks), list(det_ids)
        n_t, n_d = len(tracks), len(det_ids)
        cost = np.full((n_t, n_d), _INVALID_COST, dtype=np.float64)
        accepted = np.zeros((n_t, n_d), dtype=bool)
        det_boxes = self._xyxy[np.asarray(det_ids)]
        for i, tr in enumerate(tracks):
            tb = tr.predicted_box if tr.predicted_box is not None else tr.box
            ious = _box_iou_matrix(np.asarray([tb]), det_boxes)[0]
            for j, di in enumerate(det_ids):
                iou = float(ious[j])
                if cfg_hmiou(self.config):
                    ha = tb[3] - tb[1]
                    hb = det_boxes[j][3] - det_boxes[j][1]
                    iou *= min(ha, hb) / max(ha, hb, 1e-6)
                m2 = tr.kf.maha_distance_sq(det_boxes[j])
                app_rescue = False
                if (
                    getattr(self.config, "app_fusion_mode", "blend") in ("botsort_min", "hybrid")
                    and (tr.misses > 0 or tr.state == "lost")
                    and self._app_enabled
                    and tr.app_mem is not None and len(tr.app_mem) > 0
                    and self._feat_at(di) is not None
                ):
                    raw_s = tr.app_mem.raw_max_sim(self._feat_at(di))
                    app_rescue = bool(raw_s >= self.config.appear_thresh)
                floor_ok = (iou >= iou_floor) or (app_rescue and iou >= 0.03)
                gate_ok = floor_ok and (
                    not self.config.use_maha_gate
                    or not allow_maha
                    or m2 <= self.config.maha_gate
                    or iou >= _IOC_GATE_HMIOU
                    or app_rescue
                )
                if not gate_ok:
                    continue
                accepted[i, j] = True
                c, _ = self._pair_cost(tr, di, iou, m2, use_app)
                cost[i, j] = c
        row, col = linear_sum_assignment(cost)
        matches = []
        matched_t, matched_d = set(), set()
        for i, j in zip(row, col):
            if accepted[i, j] and cost[i, j] <= max_cost:
                matches.append((tracks[i], int(det_ids[j])))
                matched_t.add(i)
                matched_d.add(j)
        matches.sort(key=lambda m: (m[0].track_id, m[1]))
        un_tr = [tracks[i] for i in range(n_t) if i not in matched_t]
        un_d = [int(det_ids[j]) for j in range(n_d) if j not in matched_d]
        return matches, un_tr, un_d


def _make_complex_sequence(seed: int, n_frames: int = 120, n_obj: int = 8):
    """复杂合成序列：对穿交叉重叠 + 随机丢检 + 高低分混杂 + 零特征。"""
    rng = np.random.default_rng(seed)
    feat_dim = 32
    obj_feats = rng.standard_normal((n_obj, feat_dim))
    # 两对高度相似外观（考验外观区分与 app_rescue）
    obj_feats[1] = obj_feats[0] + 0.03 * rng.standard_normal(feat_dim)
    obj_feats[3] = obj_feats[2] + 0.03 * rng.standard_normal(feat_dim)
    frames = []
    for t in range(n_frames):
        boxes, confs, feats = [], [], []
        for k in range(n_obj):
            if rng.random() < 0.12:  # 随机丢检（制造 lost / ORU / OCR 路径）
                continue
            lane = k // 2
            if k % 2 == 0:
                cx = 80 + 2.5 * t + 60 * lane
                cy = 180 + 25 * k
            else:
                cx = 480 - 2.5 * t + 60 * lane  # 与同 lane 的偶数号对穿
                cy = 180 + 25 * (k - 1)
            w = 40.0 + 5.0 * np.sin(0.2 * t + k)
            h = 70.0 + 5.0 * np.cos(0.15 * t + k)
            boxes.append([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2])
            confs.append(float(rng.uniform(0.3, 0.95)))  # 高低分混杂
            if rng.random() < 0.10:
                f = np.zeros(feat_dim)  # 零特征检测
            else:
                f = obj_feats[k] + 0.02 * rng.standard_normal(feat_dim)
            feats.append(f)
        frames.append(make_frame(boxes, confs, feats))
    return frames


def _make_gmc_sequence(seed: int, n_frames: int):
    """缓慢漂移的平移 GMC 矩阵序列。"""
    rng = np.random.default_rng(seed)
    gmcs = []
    dx = dy = 0.0
    for _ in range(n_frames):
        dx += rng.uniform(-0.4, 0.6)
        dy += rng.uniform(-0.3, 0.3)
        gmcs.append(np.array([[1.0, 0.0, dx], [0.0, 1.0, dy]], dtype=np.float64))
    return gmcs


def _run_pair_and_compare(config_overrides, seed, n_frames=120, use_gmc=False):
    """同序列同配置分别跑向量化版与 SlowRef 版，逐帧断言输出等价。"""
    cfg = MotV2Config(**config_overrides)
    frames = _make_complex_sequence(seed=seed, n_frames=n_frames)
    gmcs = _make_gmc_sequence(seed=seed + 1000, n_frames=n_frames) if use_gmc else None
    fast = MotV2Prototype(cfg)
    slow = _SlowRefTracker(cfg)
    outs_fast = run_sequence(fast, frames, gmcs)
    outs_slow = run_sequence(slow, frames, gmcs)
    assert len(outs_fast) == len(outs_slow) == n_frames
    max_box_err = 0.0
    max_score_err = 0.0
    n_out = 0
    for t, (f, s) in enumerate(zip(outs_fast, outs_slow)):
        assert len(f) == len(s), f"frame {t}: 输出条数不同 {len(f)} != {len(s)}"
        for (tid_f, box_f, sc_f), (tid_s, box_s, sc_s) in zip(f, s):
            assert tid_f == tid_s, f"frame {t}: track_id 分叉 {tid_f} != {tid_s}"
            be = float(np.max(np.abs(np.asarray(box_f, dtype=np.float64) - np.asarray(box_s, dtype=np.float64))))
            se = abs(float(sc_f) - float(sc_s))
            max_box_err = max(max_box_err, be)
            max_score_err = max(max_score_err, se)
            n_out += 1
    assert n_out > 0, "序列应产生非空输出"
    assert max_box_err < 1e-8, f"box 最大误差 {max_box_err} 超界"
    assert max_score_err < 1e-8, f"score 最大误差 {max_score_err} 超界"
    return max_box_err, max_score_err, n_out


def test_kalman_maha_distance_sq_batch_equivalence():
    rng = np.random.default_rng(42)
    for nsa in (False, True):
        kf = ScaleDampedKalman(60.0, nsa_conf_enabled=nsa)
        kf.initial_state(100.0, 120.0, 160.0, 220.0)
        for t in range(6):
            kf.predict(1.0, miss_count=t % 3)
            kf.correct(moving_box(130.0 + 3.0 * t, 170.0), conf=0.8 if nsa else None)
        for _ in range(4):
            kf.predict(1.0)
            boxes = []
            for _ in range(25):
                cx = float(rng.uniform(60, 220))
                cy = float(rng.uniform(100, 260))
                w = float(rng.uniform(1, 120))  # 含 w<2 的退化分支
                h = float(rng.uniform(1, 160))
                boxes.append([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2])
            boxes = np.asarray(boxes)
            batch = kf.maha_distance_sq_batch(boxes)
            assert batch.shape == (len(boxes),)
            single = np.array([kf.maha_distance_sq(b) for b in boxes])
            assert np.max(np.abs(batch - single)) < 1e-12
            # r_scale 数组形式（逐行不同）与逐行单值一致
            rs = np.linspace(0.5, 3.0, len(boxes))
            batch_rs = kf.maha_distance_sq_batch(boxes, r_scale=rs)
            single_rs = np.array([kf.maha_distance_sq(b, r_scale=float(r)) for b, r in zip(boxes, rs)])
            assert np.max(np.abs(batch_rs - single_rs)) < 1e-12


def test_appearance_similarity_vec_equivalence():
    rng = np.random.default_rng(7)
    mem = AppearanceMemory(bank_size=4, ema=0.9, age_decay=0.995)
    for t in range(12):
        mem.decay(1.0)
        for k in range(3):
            v = rng.standard_normal(16) + 3.0 * k
            mem.add_or_update(v, frame_idx=t)
    queries = rng.standard_normal((40, 16))
    queries[5] = 0.0  # 零向量查询
    queries[17] = 1e-13 * rng.standard_normal(16)  # 近零范数
    sim_vec = mem.similarity_vec(queries)
    raw_vec = mem.raw_max_sim_vec(queries)
    assert sim_vec.shape == raw_vec.shape == (40,)
    for m, (q, sv, rv) in enumerate(zip(queries, sim_vec, raw_vec)):
        s = mem.similarity(q)
        r = mem.raw_max_sim(q)
        assert abs(sv - s) < 1e-12, f"row {m}: similarity_vec {sv} != {s}"
        assert abs(rv - r) < 1e-12, f"row {m}: raw_max_sim_vec {rv} != {r}"
    # 空库行为
    empty = AppearanceMemory()
    assert np.all(empty.similarity_vec(queries) == 0.0)
    assert np.all(empty.raw_max_sim_vec(queries) == 0.0)


def test_vectorized_equivalence_blend_gmc_tai_defer():
    err = _run_pair_and_compare(
        dict(appearance_source="p3", app_fusion_mode="blend",
             gmc_enabled=True, tai_enabled=True, defer_ambiguous=True),
        seed=7, use_gmc=True,
    )
    print(f"blend+gmc+tai+defer: max_box_err={err[0]:.3e}, max_score_err={err[1]:.3e}, n_out={err[2]}")


def test_vectorized_equivalence_botsort_min_ocr_reassign_hmiou():
    err = _run_pair_and_compare(
        dict(appearance_source="p3", app_fusion_mode="botsort_min",
             ocr_enabled=True, reassign_enabled=True, hmiou_enabled=True,
             cost_maha_weight=0.5),
        seed=8,
    )
    print(f"botsort_min+ocr+reassign+hmiou: max_box_err={err[0]:.3e}, max_score_err={err[1]:.3e}, n_out={err[2]}")


def test_vectorized_equivalence_hybrid_oru_ocm_tcm_nsa():
    err = _run_pair_and_compare(
        dict(appearance_source="p3", app_fusion_mode="hybrid",
             oru_enabled=True, ocm_enabled=True, tcm_enabled=True,
             nsa_conf_enabled=True, max_output_misses=2),
        seed=9,
    )
    print(f"hybrid+oru+ocm+tcm+nsa: max_box_err={err[0]:.3e}, max_score_err={err[1]:.3e}, n_out={err[2]}")


def test_vectorized_equivalence_no_appearance_window_oru_ocr():
    err = _run_pair_and_compare(
        dict(appearance_source="none", ocr_enabled=True, oru_enabled=True,
             tcm_enabled=True, unconfirmed_policy="window"),
        seed=10,
    )
    print(f"no-appearance+window+oru+ocr: max_box_err={err[0]:.3e}, max_score_err={err[1]:.3e}, n_out={err[2]}")


def _make_benchmark_sequence(seed: int, n_frames: int, n_obj: int):
    """30 目标线性运动合成基准序列（含少量丢检与高低分）。"""
    rng = np.random.default_rng(seed)
    feat_dim = 32
    obj_feats = rng.standard_normal((n_obj, feat_dim))
    pos = rng.uniform([40, 40], [560, 420], size=(n_obj, 2))
    vel = rng.uniform(-2.5, 2.5, size=(n_obj, 2))
    frames = []
    for t in range(n_frames):
        boxes, confs, feats = [], [], []
        for k in range(n_obj):
            if rng.random() < 0.05:
                continue
            pos[k] += vel[k]
            pos[k] = np.clip(pos[k], [30, 30], [570, 430])
            w, h = 36.0, 64.0
            cx, cy = pos[k]
            boxes.append([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2])
            confs.append(float(rng.uniform(0.45, 0.95)))
            feats.append(obj_feats[k] + 0.02 * rng.standard_normal(feat_dim))
        frames.append(make_frame(boxes, confs, feats))
    return frames


def test_benchmark_fps_vectorized_vs_slowref():
    """200 帧 × 30 目标：混合外观 / 无外观两模式下向量化 vs 慢速参考 FPS。"""
    n_frames, n_obj = 200, 30
    frames = _make_benchmark_sequence(seed=99, n_frames=n_frames, n_obj=n_obj)
    results = {}
    for label, overrides in (
        ("blend+app", dict(appearance_source="p3", app_fusion_mode="blend")),
        ("no-app", dict(appearance_source="none")),
    ):
        cfg = MotV2Config(**overrides)
        fast = MotV2Prototype(cfg)
        t0 = time.perf_counter()
        outs = run_sequence(fast, frames)
        fps_fast = n_frames / (time.perf_counter() - t0)
        slow = _SlowRefTracker(cfg)
        n_slow = 60  # 慢速路径计时帧数（FPS 为每帧速率，与帧数无关）
        t0 = time.perf_counter()
        for fr in frames[:n_slow]:
            slow.update(fr)
        fps_slow = n_slow / (time.perf_counter() - t0)
        results[label] = (fps_fast, fps_slow)
        print(f"[mot-v2-bench] {label}: vectorized={fps_fast:.1f} FPS, "
              f"slowref={fps_slow:.1f} FPS, speedup={fps_fast / fps_slow:.1f}x, "
              f"mean_output={sum(len(o) for o in outs) / n_frames:.1f}")
    assert results["blend+app"][0] > 0 and results["no-app"][0] > 0
