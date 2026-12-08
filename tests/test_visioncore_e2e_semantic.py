"""Offline contract tests for real-camera A2 semantic evaluation."""
from __future__ import annotations

from tests._visioncore_e2e_support import evaluate_semantic


def det(track_id=7, label="person", **box):
    values = {"x1": 0.1, "y1": 0.1, "x2": 0.4, "y2": 0.5, **box}
    return {"label": label, "track_id": track_id, **values}


def test_semantic_requires_and_accepts_stable_track_everywhere():
    detections = [det(), det()]
    cell = [det()]
    targets = [{"track_id": 7}]
    verdict = evaluate_semantic(detections, cell, targets, "person")
    assert verdict["semantic_pass"] is True
    assert verdict["semantic_observed"] is True
    assert verdict["stable_track_ids"] == [7]
    assert verdict["target_verified"] and verdict["cell_verified"]


def test_semantic_rejects_single_frame_or_missing_track():
    verdict = evaluate_semantic([det()], [det()], [{"track_id": 7}], "person")
    assert verdict["semantic_pass"] is False
    assert verdict["semantic_observed"] is True
    verdict = evaluate_semantic(
        [det(track_id=None), det(track_id=None)],
        [det(track_id=None)], [{"track_id": 7}], "person",
    )
    assert verdict["semantic_pass"] is False


def test_semantic_rejects_invalid_bbox():
    verdict = evaluate_semantic(
        [det(x2=2.0), det(x2=2.0)], [det(x2=2.0)], [{"track_id": 7}], "person",
    )
    assert verdict["bbox_valid"] is False
    assert verdict["semantic_pass"] is False


def test_semantic_rejects_missing_target_or_cell_identity():
    detections = [det(), det()]
    assert evaluate_semantic(detections, [], [{"track_id": 7}], "person")["semantic_pass"] is False
    assert evaluate_semantic(detections, [det()], [{"track_id": 99}], "person")["semantic_pass"] is False


def test_predicted_only_frames_cannot_create_stable_track():
    real = det()
    predicted = det(predicted_only=True)
    verdict = evaluate_semantic([real, predicted], [real, predicted], [{"track_id": 7}], "person")
    assert verdict["predicted_excluded_count"] == 1
    assert verdict["semantic_observed"] is True
    assert verdict["semantic_pass"] is False
    verdict = evaluate_semantic([predicted, predicted], [predicted], [{"track_id": 7}], "person")
    assert verdict["semantic_observed"] is False
    assert verdict["semantic_pass"] is False
