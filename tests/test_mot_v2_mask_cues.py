# -*- coding: utf-8 -*-
"""Unit tests for pure-math causal SAM2 mask-cue helpers (S4)."""
from __future__ import annotations

import itertools

import numpy as np
import pytest

from tests._runtime_checks import assert_import_clean
from benchmark.mot_v2_proto.mask_cues import (
    assign_mask_boxes,
    blend_geometry_cost,
    box_iou_matrix,
)


def test_import_clean_no_heavy_deps():
    assert_import_clean(
        ["benchmark.mot_v2_proto.mask_cues"],
        ["torch", "cv2", "trackeval", "trackers", "transformers", "sklearn"],
    )


def test_box_iou_matrix_exact_and_empty():
    a = np.array([[0, 0, 10, 10], [0, 0, 10, 10]], dtype=np.float32)
    b = np.array([[0, 0, 10, 10], [5, 0, 15, 10], [100, 100, 110, 110]], dtype=np.float32)
    iou = box_iou_matrix(a, b)
    assert iou.shape == (2, 3)
    assert iou[0, 0] == pytest.approx(1.0)
    assert iou[0, 1] == pytest.approx(50.0 / 150.0)
    assert iou[0, 2] == 0.0
    assert box_iou_matrix(np.zeros((0, 4)), b).shape == (0, 3)
    assert box_iou_matrix(a, np.zeros((0, 4))).shape == (2, 0)
    assert np.array_equal(box_iou_matrix(np.zeros((0, 4)), np.zeros((0, 4))), np.zeros((0, 0)))
    with pytest.raises(ValueError):
        box_iou_matrix(np.array([[0, 0, np.nan, 10]]), b)


def test_assign_mask_boxes_hungarian_global_optimum_vs_bruteforce():
    # 3x3 non-degenerate boxes -> compare returned assignment against exact brute-force optimum
    tb = np.array([[0, 0, 10, 10], [4, 0, 14, 10], [10, 2, 22, 12]], dtype=np.float64)
    cb = np.array([[0, 0, 10, 10], [6, 1, 16, 11], [18, 2, 28, 12]], dtype=np.float64)
    tids = [101, 102, 103]
    iou = box_iou_matrix(tb, cb)
    best_sum = -1.0
    for perm in itertools.permutations(range(3)):
        s = sum(float(iou[r, perm[r]]) for r in range(3))
        if s > best_sum:
            best_sum = s

    m = assign_mask_boxes(tb, tids, cb, cue_scores=[0.9, 0.8, 0.7], min_iou=0.0)
    assert set(m.keys()) == set(tids)
    # Every returned pair has exact matching box/score/iou from input
    used_cues = set()
    got_sum = 0.0
    for tid, (box, score, iou_val) in m.items():
        # Identify which cue index this is
        cidx = int(np.argmin(np.linalg.norm(cb - box[None, :], axis=1)))
        assert cidx not in used_cues, "1-to-1 assignment violated: same cue assigned to two tracks"
        used_cues.add(cidx)
        tidx = tids.index(tid)
        assert box.tolist() == cb[cidx].tolist()
        assert score == pytest.approx(float([0.9, 0.8, 0.7][cidx]))
        assert iou_val == pytest.approx(float(iou[tidx, cidx]))
        got_sum += float(iou[tidx, cidx])
    assert got_sum == pytest.approx(best_sum, abs=1e-12)

    # 1-to-1 constraint: two identical tracks competing for one cue produce only one match
    m_one = assign_mask_boxes(tb[:2], [5, 7], cb[:1], [0.9], min_iou=0.5)
    assert len(m_one) == 1 and list(m_one.keys())[0] in (5, 7)

    # min_iou & min_cue_score gates: disjoint pair with min_iou=0.1 not accepted even though min_cue_score passes
    m_none = assign_mask_boxes(np.array([[0, 0, 10, 10]]), [1], np.array([[100, 100, 110, 110]]), [0.99], min_iou=0.1)
    assert m_none == {}
    m_score_gate = assign_mask_boxes(np.array([[0, 0, 10, 10]]), [1], np.array([[0, 0, 10, 10]]), [0.2], min_iou=0.0, min_cue_score=0.5)
    assert m_score_gate == {}

    # Precondition checks before empty return + duplicate IDs refusal
    with pytest.raises(ValueError):
        assign_mask_boxes(np.zeros((0, 4)), [], np.zeros((0, 4)), min_iou=1.5)
    with pytest.raises(ValueError, match="重复"):
        assign_mask_boxes(tb[:2], [5, 5], cb)


def test_blend_geometry_cost_exact_noop_and_fallback():
    d_kf = np.array([[0.2, 0.8], [0.3, 0.7]], dtype=np.float64)
    d_kf_orig = d_kf.copy()
    out0 = blend_geometry_cost(d_kf, {}, [11, 12], np.array([[0, 0, 10, 10], [20, 0, 30, 10]]), mask_mix=0.0)
    assert out0 is d_kf and np.array_equal(d_kf, d_kf_orig)

    out = blend_geometry_cost(d_kf, {11: np.array([0, 0, 10, 10])}, [11, 12], np.array([[0, 0, 10, 10], [20, 0, 30, 10]]), mask_mix=0.5)
    assert np.allclose(out[0], [0.1, 0.9], atol=1e-12, rtol=0)
    assert np.array_equal(out[1], d_kf[1])
    assert np.array_equal(d_kf, d_kf_orig), "input d_kf must never be mutated"

    out_e = blend_geometry_cost(np.zeros((2, 0)), {11: np.array([0, 0, 10, 10])}, [11, 12], np.zeros((0, 4)), mask_mix=0.5)
    assert out_e.shape == (2, 0)
    with pytest.raises(ValueError):
        blend_geometry_cost(np.zeros((0, 0)), {}, [], np.zeros((0, 4)), mask_mix=-0.1)