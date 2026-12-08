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
    worker._slot_last_success_mono[0] = 123.0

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
        assert worker._slot_last_success_mono[0] == 123.0
        slot_id, message = fallback.calls[0]
        assert slot_id == 0
        assert "连续 3 个推理帧失败" in message
        assert "pipeline boom" in message

        # 自动回退不重放失败帧；下一提交帧使用 Legacy，正常产出检测。
        worker.submit_frame(0, FRAME)
        assert _wait_until(lambda: spies["detection"].count == 4)
        assert len(pipeline_calls) == 3
        assert spies["detection"].calls[-1][1]
        assert worker._slot_last_success_mono[0] > 123.0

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

    worker.set_pipeline_enabled(False)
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


def test_repeated_settings_do_not_reset_failure_window_or_generation(qapp, monkeypatch):
    from visioncore.pipeline.policy import PIPELINE_FAILURE_THRESHOLD

    env = _build_pipeline_worker(monkeypatch)
    worker = env.worker
    generation = worker._pipeline_generation
    for _ in range(2):
        worker._record_pipeline_frame_failure(
            0, 1, RuntimeError("transient"), generation,
        )
    assert worker._pipeline_consecutive_failures == 2
    assert worker._pipeline_failure_threshold == PIPELINE_FAILURE_THRESHOLD

    worker.set_pipeline_enabled(True)
    worker.set_pipeline_auto_fallback(True)

    assert worker._pipeline_generation == generation
    assert worker._pipeline_consecutive_failures == 2

    worker.set_pipeline_enabled(False)
    assert worker._pipeline_generation == generation + 1
    assert worker._pipeline_consecutive_failures == 0


@pytest.mark.parametrize(
    "fault",
    ["runtime_create", "pipeline_run", "shared_postprocess"],
)
def test_real_pipeline_mode_faults_trigger_fallback(qapp, monkeypatch, fault):
    """真实 _run_pipeline_mode 的三条生产异常接线必须都能触发回退。

    本用例不替换 _run_pipeline_mode，也不手写 _pipeline_frame_error；
    删除生产实现中的错误标记赋值会直接导致本用例失败（变异验证）。
    """
    env = _build_pipeline_worker(monkeypatch)
    worker = env.worker
    spies = _connect_spies(worker)
    fallback = SignalSpy()
    worker.pipeline_fallback_occurred.connect(fallback)

    if fault == "runtime_create":
        def _fail_runtime_create(slot_id):
            raise RuntimeError("runtime create boom")

        monkeypatch.setattr(
            worker, "_get_or_create_pipeline_runtime", _fail_runtime_create,
        )
    elif fault == "pipeline_run":
        from visioncore.pipeline import Pipeline

        def _fail_pipeline_run(self, context):
            raise RuntimeError("pipeline run boom")

        monkeypatch.setattr(Pipeline, "run", _fail_pipeline_run)
    else:
        def _fail_shared_postprocess(*args, **kwargs):
            raise ValueError("shared postprocess boom")

        monkeypatch.setattr(
            worker, "_postprocess_slot_detections", _fail_shared_postprocess,
        )

    worker.start()
    try:
        for expected in (1, 2):
            worker.submit_frame(0, FRAME)
            assert _wait_until(
                lambda: worker._pipeline_consecutive_failures == expected
            ), f"{fault}: 第 {expected} 个真实故障未进入失败记账"
            assert worker._pipeline_enabled is True

        worker.submit_frame(0, FRAME)
        assert _wait_until(lambda: fallback.count == 1), (
            f"{fault}: 真实 _run_pipeline_mode 连续故障未触发回退"
        )
        assert worker._pipeline_consecutive_failures == 3
        assert worker._pipeline_frame_error is not None
        assert worker._pipeline_enabled is False
        if fault == "shared_postprocess":
            assert spies["error"].count == 1
    finally:
        _stop(worker)

