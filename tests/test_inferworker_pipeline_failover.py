"""VisionCore Pipeline 连续失败自动回退的 run 级契约测试。

覆盖 Worker 级连续失败计数、成功清零、禁用自动回退、异常防火带路径，
以及自动回退只在后续帧生效（不在失败帧重放 Legacy）的关键约束。
所有用例均使用真实 InferWorker QThread，不加载模型或摄像头。
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from PyQt6.QtWidgets import QApplication

from ai.inference import InferWorker
from test_inferworker_pipeline_contract import (
    FRAME,
    LegacyScenario,
    build_worker,
    person_det,
)
from test_inferworker_resilience import SignalSpy, _connect_spies, _wait_until


@pytest.fixture(scope="module")
def qapp():
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    return app


def _build_pipeline_worker(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(InferWorker, "_warmup", lambda self: None)
    scenario = LegacyScenario(
        raw_detections=[person_det()],
        tracker_output=[person_det()],
    )
    return build_worker(monkeypatch, scenario, pipeline_enabled=True)


def _stop(worker: InferWorker) -> None:
    worker.stop()
    assert worker.wait(3000), "InferWorker 未能在线程超时前停止"


def test_pipeline_fallback_defaults_and_next_frame_legacy(qapp, monkeypatch):
    """第 3 个失败帧只发回退信号；第 4 帧才走一次 Legacy。"""
    env = _build_pipeline_worker(monkeypatch)
    worker = env.worker
    assert worker._pipeline_enabled is True
    assert worker._pipeline_auto_fallback is True
    assert worker._pipeline_failure_threshold == 3

    spies = _connect_spies(worker)
    fallback = SignalSpy()
    worker.pipeline_fallback_occurred.connect(fallback)
    pipeline_calls: list[int] = []

    def _fail_pipeline(slot_id, frame_id, *args, **kwargs):
        pipeline_calls.append(frame_id)
        worker._pipeline_frame_error = RuntimeError("pipeline boom")
        return []

    monkeypatch.setattr(worker, "_run_pipeline_mode", _fail_pipeline)
    worker.start()
    try:
        for expected in (1, 2):
            worker.submit_frame(0, FRAME)
            assert _wait_until(
                lambda: worker._pipeline_consecutive_failures == expected
            )
            assert worker._pipeline_enabled is True

        worker.submit_frame(0, FRAME)
        assert _wait_until(lambda: fallback.count == 1)
        assert worker._pipeline_enabled is False
        assert worker._pipeline_fallback_count == 1
        assert len(pipeline_calls) == 3
        slot_id, message = fallback.calls[0]
        assert slot_id == 0
        assert "连续 3 个推理帧失败" in message
        assert "pipeline boom" in message

        # 自动回退不重放失败帧；下一提交帧使用 Legacy，正常产出检测。
        worker.submit_frame(0, FRAME)
        assert _wait_until(lambda: spies["detection"].count == 4)
        assert len(pipeline_calls) == 3
        assert spies["detection"].calls[-1][1]

        # 显式重开是新的灰度尝试，清零失败计数，但保留累计回退次数。
        worker.set_pipeline_enabled(True)
        assert worker._pipeline_consecutive_failures == 0
        assert worker._pipeline_fallback_count == 1
    finally:
        _stop(worker)


def test_pipeline_success_resets_consecutive_failures(qapp, monkeypatch):
    env = _build_pipeline_worker(monkeypatch)
    worker = env.worker
    spies = _connect_spies(worker)
    state = {"calls": 0}

    def _two_failures_then_success(*args, **kwargs):
        state["calls"] += 1
        worker._pipeline_frame_error = (
            RuntimeError("transient") if state["calls"] in (1, 2, 4) else None
        )
        return []

    monkeypatch.setattr(worker, "_run_pipeline_mode", _two_failures_then_success)
    worker.start()
    try:
        for frame in range(1, 5):
            worker.submit_frame(0, FRAME)
            assert _wait_until(lambda: spies["detection"].count == frame)
            expected = {1: 1, 2: 2, 3: 0, 4: 1}[frame]
            assert worker._pipeline_consecutive_failures == expected
        assert worker._pipeline_enabled is True
    finally:
        _stop(worker)


def test_pipeline_auto_fallback_can_be_disabled(qapp, monkeypatch):
    env = _build_pipeline_worker(monkeypatch)
    worker = env.worker
    worker.set_pipeline_auto_fallback(False)
    spies = _connect_spies(worker)
    fallback = SignalSpy()
    worker.pipeline_fallback_occurred.connect(fallback)

    def _fail_pipeline(*args, **kwargs):
        worker._pipeline_frame_error = RuntimeError("persistent")
        return []

    monkeypatch.setattr(worker, "_run_pipeline_mode", _fail_pipeline)
    worker.start()
    try:
        for frame in range(1, 4):
            worker.submit_frame(0, FRAME)
            assert _wait_until(lambda: spies["detection"].count == frame)
        assert worker._pipeline_consecutive_failures == 3
        assert worker._pipeline_enabled is True
        assert fallback.count == 0
    finally:
        _stop(worker)


def test_pipeline_raised_exception_counts_toward_fallback(qapp, monkeypatch):
    """共享后处理等异常经 run() 防火带时，也计入同一回退契约。"""
    env = _build_pipeline_worker(monkeypatch)
    worker = env.worker
    spies = _connect_spies(worker)
    fallback = SignalSpy()
    worker.pipeline_fallback_occurred.connect(fallback)

    def _raise_pipeline(*args, **kwargs):
        worker._pipeline_frame_error = ValueError("postprocess boom")
        raise worker._pipeline_frame_error

    monkeypatch.setattr(worker, "_run_pipeline_mode", _raise_pipeline)
    worker.start()
    try:
        for expected in (1, 2, 3):
            worker.submit_frame(0, FRAME)
            assert _wait_until(
                lambda: worker._slot_failure_counts.get(0) == expected
            )
        assert _wait_until(lambda: fallback.count == 1)
        assert worker._pipeline_enabled is False
        assert worker.isRunning() is True
        # 通用槽位错误仍按 1/30 节流，未因每帧异常重复上报。
        assert spies["error"].count == 1
    finally:
        _stop(worker)


def test_stale_failure_cannot_override_newer_user_generation(qapp, monkeypatch):
    env = _build_pipeline_worker(monkeypatch)
    worker = env.worker
    stale_generation = worker._pipeline_generation

    worker.set_pipeline_enabled(True)  # 用户新选择，推进 generation
    for _ in range(3):
        worker._record_pipeline_frame_failure(
            0, 1, RuntimeError("late failure"), stale_generation,
        )

    assert worker._pipeline_enabled is True
    assert worker._pipeline_consecutive_failures == 0
    assert worker._pipeline_fallback_count == 0


def test_enabling_auto_fallback_starts_a_new_failure_window(qapp, monkeypatch):
    env = _build_pipeline_worker(monkeypatch)
    worker = env.worker
    worker.set_pipeline_auto_fallback(False)
    generation = worker._pipeline_generation
    for _ in range(3):
        worker._record_pipeline_frame_failure(
            0, 1, RuntimeError("old policy failure"), generation,
        )
    assert worker._pipeline_consecutive_failures == 3

    worker.set_pipeline_auto_fallback(True)

    assert worker._pipeline_consecutive_failures == 0
    assert worker._pipeline_last_error is None
    assert worker._pipeline_enabled is True

