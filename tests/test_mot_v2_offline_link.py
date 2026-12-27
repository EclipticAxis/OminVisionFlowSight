# -*- coding: utf-8 -*-
"""Pure synthetic unit tests for clean-room offline_link module (CPU, <3s)."""
from __future__ import annotations

import numpy as np
import pytest

from benchmark.mot_v2_proto.offline_link import (
    interpolate_gaps,
    link_tracklets,
    rows_to_mot_tuples,
)


def _mk_track(tid: int, f_start: int, f_end: int, x0: float, vx: float = 0.0, score: float = 0.9) -> list:
    rows = []
    for f in range(f_start, f_end + 1):
        x = x0 + vx * (f - f_start)
        rows.append((float(f), float(tid), x, 100.0, 40.0, 80.0, score))
    return rows


def test_link_broken_segments_of_same_trajectory():
    a = _mk_track(1, 1, 5, 100.0, vx=10.0)
    b = _mk_track(2, 11, 15, 200.0, vx=10.0)  # 延续 vx=10 的真实轨迹位置，gap = 6 帧
    rows = np.array(a + b, dtype=np.float64)
    feats = {1: np.array([1.0, 0.0]), 2: np.array([1.0, 0.0])}
    out = link_tracklets(rows, feats, max_gap=20, max_cost=0.55)
    assert len(out) == 10
    assert len(np.unique(out[:, 1])) == 1, f"同轨迹断段应合并为一个 ID: {out}"
    frames = sorted(out[:, 0].astype(int).tolist())
    assert frames == [1, 2, 3, 4, 5, 11, 12, 13, 14, 15]


def test_no_time_cycles_and_in_out_degree_one():
    rows = np.array(
        _mk_track(1, 1, 3, 50.0, vx=5.0)
        + _mk_track(2, 6, 8, 50.0, vx=5.0)
        + _mk_track(3, 11, 13, 50.0, vx=5.0),
        dtype=np.float64,
    )
    out = link_tracklets(rows, {1: np.array([1.0]), 2: np.array([1.0]), 3: np.array([1.0])}, max_gap=10, max_cost=0.6)
    assert len(out) == 9
    assert len(np.unique(out[:, 1])) == 1
    fr = out[:, 0].astype(int).tolist()
    assert fr == sorted(fr) and len(set(fr)) == len(fr), "链合并后时间必须严格递增且无重复帧"


def test_no_backward_time_link_and_gap_cap():
    # Overlapping in time (start_b <= end_a) must NOT link
    r1 = np.array(_mk_track(1, 1, 10, 50.0) + _mk_track(2, 5, 14, 50.0), dtype=np.float64)
    o1 = link_tracklets(r1, None, max_gap=20, max_cost=0.9)
    assert len(np.unique(o1[:, 1])) == 2

    # Gap > max_gap must NOT link
    r2 = np.array(_mk_track(1, 1, 3, 50.0) + _mk_track(2, 20, 22, 50.0), dtype=np.float64)
    o2 = link_tracklets(r2, None, max_gap=10, max_cost=0.9)
    assert len(np.unique(o2[:, 1])) == 2


def test_appearance_weight_changes_linking():
    # A1 at x=100, A2 at x=200 (frames 1..3); B1 at x=130, B2 at x=170 (frames 8..10), stationary.
    rows = np.array(
        _mk_track(1, 1, 3, 100.0)
        + _mk_track(2, 1, 3, 200.0)
        + _mk_track(3, 8, 10, 130.0)
        + _mk_track(4, 8, 10, 170.0),
        dtype=np.float64,
    )
    # Geometry-only: A1(100) links to B1(130, id=3), A2(200) links to B2(170, id=4)
    o_mot = link_tracklets(rows, None, max_gap=20, max_cost=0.9, w_iou=1.0, w_app=0.0, min_iou_mid=0.0)
    m = {}
    for r in o_mot:
        m.setdefault(int(r[1]), set()).add(int(round(r[2])))
    shared = [set(v) for v in m.values()]
    assert {100.0, 130.0} in shared and {200.0, 170.0} in shared, f"运动配对不符: {shared}"

    # Appearance dominant: A1 feat e1 matches B2 (id=4) feat e1; A2 feat e2 matches B1 (id=3) feat e2
    feats = {
        1: np.array([1.0, 0.0]), 2: np.array([0.0, 1.0]),
        3: np.array([0.0, 1.0]), 4: np.array([1.0, 0.0]),
    }
    o_app = link_tracklets(rows, feats, max_gap=20, max_cost=0.6, w_iou=0.05, w_app=0.95, min_iou_mid=0.0)
    m2 = {}
    for r in o_app:
        m2.setdefault(int(r[1]), set()).add(int(round(r[2])))
    shared2 = [set(v) for v in m2.values()]
    assert {100.0, 170.0} in shared2 and {200.0, 130.0} in shared2, f"外观配对不符: {shared2}"


def test_interpolate_gaps_linear_and_bounds():
    rows = np.array(_mk_track(5, 1, 1, 10.0) + _mk_track(5, 4, 4, 40.0), dtype=np.float64)
    # Set distinct y/score to verify all columns interpolate linearly
    rows[1, 3] = 50.0
    rows[0, 3] = 20.0
    rows[0, 6] = 0.8
    rows[1, 6] = 0.5

    o_cap = interpolate_gaps(rows, max_gap=1, enabled=True)
    assert len(o_cap) == 2  # n_missing=2 > max_gap=1 -> not interpolated

    o = interpolate_gaps(rows, max_gap=5, enabled=True)
    assert len(o) == 4
    assert o[:, 0].tolist() == [1.0, 2.0, 3.0, 4.0]
    np.testing.assert_allclose(o[:, 2], [10.0, 20.0, 30.0, 40.0], rtol=0.0, atol=1e-12)
    np.testing.assert_allclose(o[:, 3], [20.0, 30.0, 40.0, 50.0], rtol=0.0, atol=1e-12)
    np.testing.assert_allclose(o[:, 6], [0.8, 0.7, 0.6, 0.5], rtol=0.0, atol=1e-12)

    tuples = rows_to_mot_tuples(o)
    assert len(tuples) == 4 and all(len(t) == 7 for t in tuples)
    assert tuples[1][0] == 2 and tuples[1][1] == 5


def test_empty_and_invalid_inputs():
    assert link_tracklets(np.zeros((0, 7))).shape == (0, 7)
    assert interpolate_gaps([]).shape == (0, 7)
    with pytest.raises(ValueError):
        link_tracklets(np.zeros((0, 7)), max_cost=1.5)
