# -*- coding: utf-8 -*-
"""MotCore-V2 尺度动力学可开关参数（scale dynamics switches）精确单测。

全部合成数据，不依赖 GPU / 外部数据集 / G: 盘 GT，运行 <10s。

契约要点：
- 开关全部默认关闭，默认路径与旧代码逐位一致（bit-identical）。
- 精确数学验证：Q 量纲修正、尺度速度独立时间常数、非活跃尺度速度清零。
- tracker 层验证：nonactive 标志与 tr.state != "tracked" 完全对应；
  消融组合可构造、确定、且接线非死参数。
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from benchmark.mot_v2_proto.consensus_tracker import (
    ConsensusMotConfig,
    ConsensusMotTracker,
)
from benchmark.mot_v2_proto.kalman import ScaleDampedKalman
from benchmark.mot_v2_types import DetFrame
from tests._runtime_checks import assert_import_clean

# 与 kalman.py 内部一致的状态布局（测试独立声明，避免触碰私有名）
_CX, _CY, _LW, _LH, _VX, _VY, _VLW, _VLH = range(8)
_POS = [_CX, _CY, _LW, _LH]
_VEL = [_VX, _VY, _VLW, _VLH]

# Round-2 冻结公共参数（复现历史结果的固定配置面）
_FROZEN_CFG = dict(
    appearance_source="reid", proto_bank_size=1, oru_enabled=False,
    gmc_enabled=True, track_low_thresh=0.1, min_track_len=2, track_buffer=60,
    score_calib_enabled=True, tai_app_exempt_sim=0.0,
    score_calib_high_ratio=0.5, score_calib_birth_ratio=0.65,
    score_calib_low_ratio=0.3, tai_iou_thresh=0.38, w_app=0.35,
    score_calib_alpha=0.12,
)


def _make_kf(**kw) -> ScaleDampedKalman:
    params = dict(
        vel_tau_frames=150.0, q_pos_ratio=0.05, q_vel_ratio=0.00625,
        r_pos_ratio=0.05, r_size_ratio=0.05, nsa_conf_enabled=False,
    )
    params.update(kw)
    return ScaleDampedKalman(**params)


def _assert_same_state(kfs) -> None:
    for kf in kfs[1:]:
        assert np.array_equal(kfs[0].x, kf.x)
        assert np.array_equal(kfs[0].P, kf.P)


def _expected_A(vel_tau: float, dt: float, scale_tau=None) -> np.ndarray:
    """手算转移矩阵（与 predict 同公式）。"""
    tau = max(float(vel_tau), 1e-6)
    d = float(np.exp(-dt / tau))
    a = tau * (1.0 - d)
    A = np.eye(8, dtype=np.float64)
    for p, v in zip(_POS, _VEL):
        A[p, v] = a
        A[v, v] = d
    if scale_tau is not None and scale_tau > 0:
        tau_s = max(float(scale_tau), 1e-6)
        d_s = float(np.exp(-dt / tau_s))
        a_s = tau_s * (1.0 - d_s)
        A[_LW, _VLW] = a_s
        A[_VLW, _VLW] = d_s
        A[_LH, _VLH] = a_s
        A[_VLH, _VLH] = d_s
    return A


def _feat(rng, base: np.ndarray, noise: float = 0.02) -> np.ndarray:
    v = base + rng.normal(0.0, noise, size=base.shape)
    return v / max(float(np.linalg.norm(v)), 1e-12)


def _synth_scene(seed: int, n_frames: int, reid_dim: int = 8):
    """合成多目标场景：遮挡、尺度变化、分数波动、GMC 小幅平移。"""
    rng = np.random.default_rng(seed)
    specs = [
        dict(x0=100.0, y0=100.0, w0=44.0, h0=60.0, vx=2.0, vy=1.0,
             vlogw=0.0, conf0=0.80, drop=(-1, -1)),
        dict(x0=400.0, y0=150.0, w0=50.0, h0=70.0, vx=-1.5, vy=0.8,
             vlogw=0.012, conf0=0.72, drop=(8, 10)),
        dict(x0=220.0, y0=380.0, w0=36.0, h0=48.0, vx=0.8, vy=-1.2,
             vlogw=-0.010, conf0=0.55, drop=(14, 15)),
    ]
    bases = []
    for _ in specs:
        b = rng.normal(0.0, 1.0, reid_dim)
        bases.append(b / np.linalg.norm(b))
    frames, gmcs = [], []
    for t in range(n_frames):
        boxes, confs, feats = [], [], []
        for i, s in enumerate(specs):
            a, b = s["drop"]
            if a <= t < b:
                continue
            x1 = s["x0"] + s["vx"] * t
            y1 = s["y0"] + s["vy"] * t
            w = s["w0"] * float(np.exp(s["vlogw"] * t))
            h = s["h0"] * float(np.exp(s["vlogw"] * t))
            boxes.append([x1, y1, x1 + w, y1 + h])
            c = s["conf0"] + 0.12 * np.sin(1.7 * t + 2.1 * i) + rng.normal(0.0, 0.02)
            confs.append(float(np.clip(c, 0.05, 0.97)))
            feats.append(_feat(rng, bases[i]))
        frames.append(DetFrame(
            xyxy=np.asarray(boxes, dtype=np.float32).reshape(-1, 4),
            conf=np.asarray(confs, dtype=np.float32),
            feat_reid=np.asarray(feats, dtype=np.float32).reshape(-1, reid_dim),
        ))
        if t % 6 == 3:
            gmcs.append(np.array([[1.0, 0.0, 0.8], [0.0, 1.0, -0.5]]))
        else:
            gmcs.append(np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]))
    return frames, gmcs


def _run_tracker(cfg_kwargs, frames, gmcs):
    tracker = ConsensusMotTracker(ConsensusMotConfig(**cfg_kwargs))
    return [tracker.update(f, gmc=m) for f, m in zip(frames, gmcs)]


def _assert_outputs_equal(o1, o2) -> None:
    assert len(o1) == len(o2)
    for f1, f2 in zip(o1, o2):
        assert len(f1) == len(f2)
        for (i1, b1, s1), (i2, b2, s2) in zip(f1, f2):
            assert i1 == i2
            assert b1.shape == b2.shape and b1.dtype == b2.dtype
            assert np.array_equal(b1, b2)
            assert s1 == s2


def _outputs_identical(o1, o2) -> bool:
    try:
        _assert_outputs_equal(o1, o2)
    except AssertionError:
        return False
    return True


# --------------------------------------------------------------------------- #
# 1. KF 默认路径逐位一致
# --------------------------------------------------------------------------- #
def test_kf_default_path_bit_identical():
    old_style = [_make_kf() for _ in range(2)]
    new_style = [
        _make_kf(scale_q_unit_fix=False, scale_q_size_ratio=0.03,
                 scale_q_miss_boost=0.1, scale_vel_tau_frames=None,
                 nonactive_scale_vel_zero=False)
        for _ in range(2)
    ]
    kfs = old_style + new_style
    rng = np.random.default_rng(20240517)
    init_box = [100.0, 120.0, 150.0, 200.0]
    for kf in kfs:
        kf.initial_state(*init_box)
    for _ in range(80):
        dt = float(rng.uniform(0.5, 1.5))
        miss = int(rng.integers(0, 4))
        nonactive = bool(rng.integers(0, 2))  # 故意传 True 验证默认忽略
        for kf in kfs:
            kf.predict(dt, miss_count=miss, nonactive=nonactive)
        _assert_same_state(kfs)
        base = kfs[0].current_xyxy()
        meas = base + rng.normal(0.0, 1.5, size=4)
        meas[2] = max(meas[2], meas[0] + 2.0)
        meas[3] = max(meas[3], meas[1] + 2.0)
        conf = float(rng.uniform(0.3, 0.95))
        for kf in kfs:
            kf.correct(meas, conf=conf)
        _assert_same_state(kfs)
        ang = float(rng.uniform(-0.02, 0.02))
        ca, sa = float(np.cos(ang)), float(np.sin(ang))
        tx, ty = rng.normal(0.0, 1.0, size=2)
        M = np.array([[ca, -sa, tx], [sa, ca, ty]], dtype=np.float64)
        for kf in kfs:
            kf.apply_gmc(M)
        _assert_same_state(kfs)


# --------------------------------------------------------------------------- #
# 2. tracker 默认输出逐位一致
# --------------------------------------------------------------------------- #
def test_tracker_default_outputs_bit_identical():
    frames, gmcs = _synth_scene(seed=7, n_frames=24)
    out_legacy = _run_tracker(dict(_FROZEN_CFG), frames, gmcs)
    out_explicit = _run_tracker(
        dict(_FROZEN_CFG, scale_q_unit_fix=False, scale_q_size_ratio=0.03,
             scale_vel_tau_sec=0.0, nonactive_scale_vel_zero=False),
        frames, gmcs,
    )
    _assert_outputs_equal(out_legacy, out_explicit)
    # 场景有效性：确有非空输出，且出现过遮挡帧
    assert any(len(o) for o in out_legacy)
    assert any(len(f) < 3 for f in frames)


# --------------------------------------------------------------------------- #
# 3. Q 的 log 尺寸量纲修正（精确公式）
# --------------------------------------------------------------------------- #
def test_scale_q_unit_fix_uses_dimensionless_size_noise():
    box = [0.0, 0.0, 100.0, 200.0]
    h_px = 200.0

    # fixed 模式：手算 A @ P0 @ A.T + diag(q*q) 精确对照
    kf = _make_kf(vel_tau_frames=100.0, scale_q_unit_fix=True)
    kf.initial_state(*box)
    x0, P0 = kf.x.copy(), kf.P.copy()
    kf.predict(1.0, miss_count=0)
    A = _expected_A(100.0, 1.0)
    std_pos = 0.05 * h_px * 1.0 * 1.0
    std_vel = 0.00625 * h_px
    std_vlog = 0.00625
    q = np.array([std_pos, std_pos, 0.03, 0.03,
                  std_vel, std_vel, std_vlog, std_vlog])
    P_exp = A @ P0 @ A.T + np.diag(q * q)
    assert np.allclose(kf.P, P_exp, atol=1e-12)
    assert np.allclose(kf.x, A @ x0, atol=1e-12)

    # legacy 模式：q[2],q[3] 用像素尺度 std_pos（历史 bug，默认保留）
    kf_legacy = _make_kf(vel_tau_frames=100.0)
    kf_legacy.initial_state(*box)
    P0l = kf_legacy.P.copy()
    kf_legacy.predict(1.0, miss_count=0)
    q_legacy = np.array([std_pos, std_pos, std_pos, std_pos,
                         std_vel, std_vel, std_vlog, std_vlog])
    P_legacy_exp = A @ P0l @ A.T + np.diag(q_legacy * q_legacy)
    assert np.allclose(kf_legacy.P, P_legacy_exp, atol=1e-12)
    # fixed 与 legacy 在 log 尺寸方差上确实不同；均值传播一致
    assert not np.isclose(kf.P[2, 2], kf_legacy.P[2, 2])
    assert np.array_equal(kf.x, kf_legacy.x)

    # fixed 模式：q_pos_ratio 不影响尺寸 Q 增量（量纲解耦）；legacy 会
    kf_a = _make_kf(vel_tau_frames=100.0, q_pos_ratio=0.01, scale_q_unit_fix=True)
    kf_b = _make_kf(vel_tau_frames=100.0, q_pos_ratio=0.20, scale_q_unit_fix=True)
    for k in (kf_a, kf_b):
        k.initial_state(*box)
        k.predict(1.0)
    assert kf_a.P[2, 2] == kf_b.P[2, 2]
    assert kf_a.P[3, 3] == kf_b.P[3, 3]
    assert kf_a.P[0, 0] != kf_b.P[0, 0]
    kf_la = _make_kf(vel_tau_frames=100.0, q_pos_ratio=0.01)
    kf_lb = _make_kf(vel_tau_frames=100.0, q_pos_ratio=0.20)
    for k in (kf_la, kf_lb):
        k.initial_state(*box)
        k.predict(1.0)
    assert kf_la.P[2, 2] != kf_lb.P[2, 2]

    # miss_count 对 std_size 按 1 + scale_q_miss_boost * miss 缩放
    for miss, boost in [(3, 0.1), (5, 0.25)]:
        kf_m = _make_kf(vel_tau_frames=100.0, scale_q_unit_fix=True,
                        scale_q_miss_boost=boost)
        kf_m.initial_state(*box)
        Pm0 = kf_m.P.copy()
        kf_m.predict(1.0, miss_count=miss)
        base_prop = (A @ Pm0 @ A.T)[2, 2]
        std_size = 0.03 * (1.0 + boost * miss)
        assert np.allclose(kf_m.P[2, 2], base_prop + std_size ** 2, atol=1e-12)
        # 像素位置分量仍按 legacy miss_boost 放大（原有行为保持）
        std_pos_m = 0.05 * h_px * (1.0 + 0.1 * miss)
        assert np.allclose(kf_m.P[0, 0], (A @ Pm0 @ A.T)[0, 0] + std_pos_m ** 2,
                           atol=1e-12)


# --------------------------------------------------------------------------- #
# 4. 尺度速度独立时间常数（精确公式）
# --------------------------------------------------------------------------- #
def test_scale_vel_tau_decouples_scale_velocity_from_pixel_velocity():
    box = [10.0, 20.0, 60.0, 80.0]
    kf = _make_kf(vel_tau_frames=100.0, scale_vel_tau_frames=10.0)
    kf.initial_state(*box)
    x0 = kf.x.copy()
    x0[_VX] = 2.0
    x0[_VLW] = 0.05
    kf.x = x0.copy()
    kf.predict(1.0)
    d_p = float(np.exp(-1.0 / 100.0))
    d_s = float(np.exp(-1.0 / 10.0))
    a_p = 100.0 * (1.0 - d_p)
    a_s = 10.0 * (1.0 - d_s)
    # 像素速度按 exp(-1/100) 衰减，log 尺寸速度按 exp(-1/10) 衰减
    assert np.allclose(kf.x[_VX], 2.0 * d_p, atol=1e-12)
    assert np.allclose(kf.x[_VLW], 0.05 * d_s, atol=1e-12)
    assert np.allclose(kf.x[_VLH], 0.0, atol=1e-12)
    # 积分位移系数分别为 100*(1-exp(-1/100)) 与 10*(1-exp(-1/10))
    assert np.allclose(kf.x[_CX], x0[_CX] + a_p * 2.0, atol=1e-12)
    assert np.allclose(kf.x[_LW], x0[_LW] + a_s * 0.05, atol=1e-12)
    # 手算 A @ x0 全向量对照
    A = _expected_A(100.0, 1.0, scale_tau=10.0)
    assert np.allclose(kf.x, A @ x0, atol=1e-12)

    # None / <=0 与默认逐位相同
    for sv in (None, 0.0, -7.5):
        ka = _make_kf(vel_tau_frames=100.0)
        kb = _make_kf(vel_tau_frames=100.0, scale_vel_tau_frames=sv)
        for k in (ka, kb):
            k.initial_state(*box)
            k.x[_VX] = 1.5
            k.x[_VLW] = 0.03
            k.x[_VLH] = -0.02
            k.predict(1.25, miss_count=2)
        assert np.array_equal(ka.x, kb.x)
        assert np.array_equal(ka.P, kb.P)


# --------------------------------------------------------------------------- #
# 5. 非活跃尺度速度清零语义 + tracker 层 nonactive 标志
# --------------------------------------------------------------------------- #
def test_nonactive_scale_vel_zero_semantics():
    box = [0.0, 0.0, 40.0, 60.0]
    vel_tau = 100.0
    d_p = float(np.exp(-1.0 / vel_tau))
    a_p = vel_tau * (1.0 - d_p)

    def _prepared(kf):
        kf.initial_state(*box)
        kf.x[_VLW] = 0.1
        kf.x[_VLH] = 0.08
        kf.x[_VX] = 2.0
        return kf

    # nonactive=True：尺寸位置不漂移、尺度速度清零、像素速度正常阻尼
    kf = _prepared(_make_kf(vel_tau_frames=vel_tau, nonactive_scale_vel_zero=True))
    lw0, lh0, cx0 = kf.x[_LW], kf.x[_LH], kf.x[_CX]
    kf.predict(1.0, nonactive=True)
    assert kf.x[_LW] == lw0
    assert kf.x[_LH] == lh0
    assert kf.x[_VLW] == 0.0
    assert kf.x[_VLH] == 0.0
    assert np.allclose(kf.x[_VX], 2.0 * d_p, atol=1e-12)
    assert np.allclose(kf.x[_CX], cx0 + a_p * 2.0, atol=1e-12)

    # nonactive=False：尺寸按原速度积分漂移
    kf2 = _prepared(_make_kf(vel_tau_frames=vel_tau, nonactive_scale_vel_zero=True))
    lw0b = kf2.x[_LW]
    kf2.predict(1.0, nonactive=False)
    assert np.allclose(kf2.x[_LW], lw0b + a_p * 0.1, atol=1e-12)
    assert np.allclose(kf2.x[_VLW], 0.1 * d_p, atol=1e-12)

    # 清零只动均值不动协方差；开关关闭时 nonactive=True 被忽略（逐位一致）
    kf3 = _prepared(_make_kf(vel_tau_frames=vel_tau))
    kf4 = _prepared(_make_kf(vel_tau_frames=vel_tau, nonactive_scale_vel_zero=True))
    kf3.predict(1.0, nonactive=True)
    kf4.predict(1.0, nonactive=False)
    assert np.array_equal(kf3.x, kf4.x)
    assert np.array_equal(kf3.P, kf4.P)
    # 清零只动均值不动协方差：与手动清零后走默认 predict 路径的滤波器逐位一致
    kf5 = _prepared(_make_kf(vel_tau_frames=vel_tau))
    kf5.x[_VLW] = 0.0
    kf5.x[_VLH] = 0.0
    kf5.predict(1.0)
    assert np.array_equal(kf.x, kf5.x)
    assert np.array_equal(kf.P, kf5.P)


def test_tracker_nonactive_flag_matches_track_state(monkeypatch):
    cfg_kwargs = dict(
        appearance_source="none", gmc_enabled=False, oru_enabled=False,
        min_track_len=3, track_high_thresh=0.5, birth_conf_thresh=0.6,
        track_buffer=30, max_output_misses=0,
    )

    def box_a(t):
        x = 100.0 + 3.0 * t
        return [x, 100.0, x + 40.0, 160.0]

    def box_b(t):
        x = 400.0 - 2.0 * t
        return [x, 300.0, x + 50.0, 360.0]

    frames = []
    for t in range(1, 8):
        boxes, confs = [], []
        if t != 5:  # A 在帧 5 遮挡丢失一帧 -> 帧 6 predict 时 state == "lost"
            boxes.append(box_a(t))
            confs.append(0.8)
        if t >= 4:  # B 帧 4 出生 -> 帧 5/6 predict 时 state == "new"
            boxes.append(box_b(t))
            confs.append(0.8)
        frames.append(DetFrame(
            xyxy=np.asarray(boxes, dtype=np.float32).reshape(-1, 4),
            conf=np.asarray(confs, dtype=np.float32),
        ))

    tracker = ConsensusMotTracker(ConsensusMotConfig(**cfg_kwargs))
    records = []     # (frame_idx, id(kf), nonactive)
    end_states = {}  # frame_idx -> {id(kf): state}
    orig_predict = ScaleDampedKalman.predict

    def _wrapped(self, dt=1.0, miss_count=0, nonactive=False):
        records.append((tracker.frame_idx, id(self), bool(nonactive)))
        return orig_predict(self, dt, miss_count=miss_count,
                            nonactive=nonactive)

    monkeypatch.setattr(ScaleDampedKalman, "predict", _wrapped)
    for f in frames:
        tracker.update(f)
        end_states[tracker.frame_idx] = {id(tr.kf): tr.state
                                         for tr in tracker.tracks}

    assert len(records) >= 6
    saw = set()
    for frame_idx, kf_id, nonactive in records:
        state = end_states[frame_idx - 1][kf_id]  # predict 时状态=上帧收尾状态
        assert nonactive == (state != "tracked")
        saw.add((state, nonactive))
    # New（True）、Lost（True）、上一帧匹配成功的成熟 tracked（False）均覆盖
    assert ("new", True) in saw
    assert ("lost", True) in saw
    assert ("tracked", False) in saw


# --------------------------------------------------------------------------- #
# 6. 消融组合可构造、确定、且接线非死参数
# --------------------------------------------------------------------------- #
def test_ablation_candidate_params_constructible_and_deterministic():
    frames, gmcs = _synth_scene(seed=11, n_frames=100)
    base = dict(
        appearance_source="reid", proto_bank_size=1, oru_enabled=False,
        gmc_enabled=True, track_low_thresh=0.1, min_track_len=2,
        track_buffer=60, use_maha_gate=True, tai_app_exempt_sim=0.0,
        w_app=0.35, tai_iou_thresh=0.45, score_calib_enabled=True,
        score_calib_alpha=0.12,
    )
    # (qfix, scale_vel_tau_sec, znon, scale_q_size_ratio) 代表组合
    combos = [
        (False, 0.0, False, 0.03),  # 默认
        (True, 0.0, False, 0.03),
        (False, 0.8, False, 0.03),
        (False, 0.0, True, 0.03),
        (True, 0.8, False, 0.03),
        (True, 0.0, True, 0.015),
        (True, 0.8, True, 0.06),
        (True, 0.0, False, 0.06),
    ]
    outputs = {}
    for combo in combos:
        qfix, stau, znon, sq = combo
        cfg_kwargs = dict(base, scale_q_unit_fix=qfix, scale_vel_tau_sec=stau,
                          nonactive_scale_vel_zero=znon, scale_q_size_ratio=sq)
        out1 = _run_tracker(cfg_kwargs, frames, gmcs)
        out2 = _run_tracker(cfg_kwargs, frames, gmcs)
        _assert_outputs_equal(out1, out2)  # 同配置两次运行逐位一致
        outputs[combo] = out1
    default_out = outputs[(False, 0.0, False, 0.03)]
    for combo, out in outputs.items():
        if combo == (False, 0.0, False, 0.03):
            continue
        assert not _outputs_identical(default_out, out), (
            f"组合 {combo} 与默认输出逐位相同：开关接线疑似死参数"
        )


# --------------------------------------------------------------------------- #
# 7. 顶层 import 不引入 torch / cv2
# --------------------------------------------------------------------------- #
def test_top_level_import_clean():
    assert_import_clean(
        ["benchmark.mot_v2_proto.kalman",
         "benchmark.mot_v2_proto.consensus_tracker"],
        ["torch", "cv2"],
    )
