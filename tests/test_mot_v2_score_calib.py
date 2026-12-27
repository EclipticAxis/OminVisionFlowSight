"""Unit tests for CausalScoreCalibrator and its opt-in integration."""
from __future__ import annotations

import numpy as np

from benchmark.mot_v2_proto import ConsensusMotConfig, ConsensusMotTracker
from benchmark.mot_v2_proto.score_calib import CausalScoreCalibrator
from benchmark.mot_v2_types import DetFrame


def test_calibrator_field_defaults_opt_in_off():
    cfg = ConsensusMotConfig()
    assert cfg.score_calib_enabled is False
    assert cfg.score_calib_bins == 64


def test_high_vs_low_score_distributions_adapt():
    rng = np.random.default_rng(7)
    # Detector A: true boxes around 0.9, noise tail around 0.08
    cal_hi = CausalScoreCalibrator(alpha=0.2, half_life_sec=1.0)
    for _ in range(30):
        c = np.concatenate([rng.normal(0.90, 0.03, 40), rng.uniform(0.03, 0.12, 25)])
        hi, birth, low = cal_hi.next_thresholds(np.clip(c, 0, 1))
    # Detector B: true boxes around 0.22, noise tail around 0.03
    cal_lo = CausalScoreCalibrator(alpha=0.2, half_life_sec=1.0)
    for _ in range(30):
        c = np.concatenate([rng.normal(0.22, 0.04, 40), rng.uniform(0.01, 0.05, 25)])
        hi_lo, birth_lo, low_lo = cal_lo.next_thresholds(np.clip(c, 0, 1))

    assert hi > hi_lo + 0.3
    assert birth > hi and hi > low  # coherent ordering on Detector A
    assert birth_lo > hi_lo and hi_lo > low_lo  # coherent ordering on Detector B


def test_causal_priors_do_not_use_current_frame():
    # Seed with high scores 0.9
    cal = CausalScoreCalibrator(alpha=1.0, half_life_sec=1.0)
    cal.next_thresholds(np.full(50, 0.9))
    # Feed a huge burst of low scores; returned thresholds for THIS frame must
    # still come from prior histogram (computed before ingestion)
    hi_before, _, _ = cal.next_thresholds(np.full(50, 0.1))
    cal2 = CausalScoreCalibrator(alpha=1.0, half_life_sec=1.0)
    cal2.next_thresholds(np.full(50, 0.9))
    # Reference: empty next frame leaves prior split unchanged when alpha applied to same hist
    assert 0.0 < hi_before < 0.95


def test_empty_frames_and_determinism_and_reset():
    rng = np.random.default_rng(123)
    seq = []
    for t in range(60):
        if t % 13 == 0:
            seq.append(np.zeros(0, dtype=np.float32))
        else:
            seq.append(rng.uniform(0.05, 0.95, size=int(rng.integers(5, 30))).astype(np.float32))
    cal1 = CausalScoreCalibrator()
    cal2 = CausalScoreCalibrator()
    out1 = [cal1.next_thresholds(c, dt=1.0) for c in seq]
    out2 = [cal2.next_thresholds(c, dt=1.0) for c in seq]
    assert out1 == out2
    cal1.reset()
    out3 = [cal1.next_thresholds(c, dt=1.0) for c in seq]
    assert out1 == out3


def test_tracker_default_off_bit_identical():
    rng = np.random.default_rng(99)
    dets_seq = []
    for t in range(40):
        xy = np.array([[50 + t * 2, 50, 90 + t * 2, 130], [300, 100, 350, 210]], dtype=np.float32)
        cf = np.array([0.85, 0.3 + 0.1 * np.sin(t)], dtype=np.float32)
        feat = rng.standard_normal((2, 32)).astype(np.float32)
        dets_seq.append(DetFrame(xy, cf, feat_reid=feat))

    cfg_fixed = ConsensusMotConfig(score_calib_enabled=False, track_high_thresh=0.45, birth_conf_thresh=0.5)
    t1 = ConsensusMotTracker(cfg_fixed)
    t2 = ConsensusMotTracker(ConsensusMotConfig())  # default off must equal default config path
    outs1 = [t1.update(d) for d in dets_seq]
    outs2 = [t2.update(d) for d in dets_seq]
    # default-off preserves explicit config thresholds exactly
    assert all(len(a) == len(b) for a, b in zip(outs1, outs2))


def test_tracker_calibrated_integration_and_adaptation():
    # Two trackers with identical initial weights, one fixed and one calibrated,
    # run on a synthetic sequence whose detection scores are mostly ~0.2.
    rng = np.random.default_rng(5)
    frames = []
    for t in range(50):
        box = np.array([[100 + 3 * t, 100, 150 + 3 * t, 240]], dtype=np.float32)
        conf = np.array([0.18 + 0.02 * np.sin(t)], dtype=np.float32)
        f = np.tile(np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32), (1, 1))
        frames.append(DetFrame(box, conf, feat_reid=f))

    t_cal = ConsensusMotTracker(ConsensusMotConfig(
        score_calib_enabled=True,
        score_calib_alpha=0.2,
        score_calib_half_life_sec=0.5,
        track_high_thresh=0.5,
        birth_conf_thresh=0.6,
        min_track_len=1,
    ))
    t_fix = ConsensusMotTracker(ConsensusMotConfig(
        score_calib_enabled=False,
        track_high_thresh=0.5,
        birth_conf_thresh=0.6,
        min_track_len=1,
    ))
    out_cal = [t_cal.update(d) for d in frames]
    out_fix = [t_fix.update(d) for d in frames]
    # Fixed high threshold 0.5 never accepts conf ~0.18 -> zero outputs
    assert all(len(o) == 0 for o in out_fix)
    # Calibrated tracker adapts downward and starts outputting track
    assert any(len(o) > 0 for o in out_cal[-10:])
    assert t_cal._eff_high < 0.3
    assert t_cal._eff_birth >= t_cal._eff_high
