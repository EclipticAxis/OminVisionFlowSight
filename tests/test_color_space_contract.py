from __future__ import annotations

import cv2
import numpy as np

from ai.head_classifier import HeadClassificationBackend
from ai.inference import InferWorker
from ai.onnx_yolo_backend import OnnxYoloBackend
from ai.tracker import _compute_hsv_hist
from ai.uhd_backend import UhdBackend
from ai.yolo26_backend import Yolo26Backend
from common.yolo_detector import YOLODetector


class _CaptureModel:
    def __init__(self):
        self.frame = None

    def __call__(self, frame, **kwargs):
        self.frame = frame.copy()
        return []


def _rgb_frame(value=(10, 20, 30), size=2):
    return np.full((size, size, 3), value, dtype=np.uint8)


def _assert_bgr(frame, expected=(30, 20, 10)):
    np.testing.assert_array_equal(frame[0, 0], expected)


def test_onnx_preprocess_preserves_runtime_rgb_channel_order():
    backend = OnnxYoloBackend.__new__(OnnxYoloBackend)
    backend.imgsz = 2

    tensor, _ = backend._preprocess(_rgb_frame())

    np.testing.assert_allclose(
        tensor[0, :, 0, 0],
        np.array([10, 20, 30], dtype=np.float32) / 255.0,
    )


def test_uhd_preprocess_preserves_runtime_rgb_channel_order():
    backend = UhdBackend.__new__(UhdBackend)

    tensor, _ = backend._preprocess(_rgb_frame(size=8))

    np.testing.assert_allclose(
        tensor[0, :, 0, 0],
        np.array([10, 20, 30], dtype=np.float32) / 255.0,
    )


def test_head_classifier_preserves_runtime_rgb_channel_order():
    backend = HeadClassificationBackend.__new__(HeadClassificationBackend)

    tensor = backend._norm_hwc(_rgb_frame(), (2, 2))

    np.testing.assert_allclose(
        tensor[:, 0, 0],
        np.array([10, 20, 30], dtype=np.float32) / 255.0,
    )


def test_yolo26_backend_converts_runtime_rgb_to_bgr_for_ultralytics():
    model = _CaptureModel()
    backend = Yolo26Backend.__new__(Yolo26Backend)
    backend._model = model
    backend.task = None

    assert backend.predict(_rgb_frame(), conf=0.25) == []
    _assert_bgr(model.frame)


def test_yolo_detector_converts_runtime_rgb_to_bgr_for_ultralytics():
    model = _CaptureModel()
    detector = YOLODetector.__new__(YOLODetector)
    detector._model = model
    detector._imgsz = 640
    detector._device = "cpu"

    assert detector.predict(_rgb_frame(), conf=0.25) == []
    _assert_bgr(model.frame)


def test_inferworker_converts_runtime_rgb_for_raw_ultralytics_models():
    model = _CaptureModel()
    worker = InferWorker.__new__(InferWorker)
    worker._model_imgsz = 640
    worker._device = "cpu"

    assert worker._predict_model(model, _rgb_frame(), 0.25) == []
    _assert_bgr(model.frame)


def test_tracker_hsv_hist_uses_rgb_hue_bins():
    red = _rgb_frame((255, 0, 0), size=8)
    blue = _rgb_frame((0, 0, 255), size=8)

    red_hist = _compute_hsv_hist(red)
    blue_hist = _compute_hsv_hist(blue)

    assert red_hist is not None and blue_hist is not None
    red_hs = red_hist[:512].reshape(32, 16)
    blue_hs = blue_hist[:512].reshape(32, 16)
    assert np.unravel_index(np.argmax(red_hs), red_hs.shape) == (0, 15)
    assert np.unravel_index(np.argmax(blue_hs), blue_hs.shape) == (21, 15)
