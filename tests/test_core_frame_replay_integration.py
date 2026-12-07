"""CaptureStage → submit_core_frame 的真实文件信封回放对拍。"""
from __future__ import annotations

import copy
import os
import sys
import time
from pathlib import Path

import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

from PyQt6.QtWidgets import QApplication

from test_file_source_replay_integration import (
    N_FRAMES,
    SLOT_IDS,
    SLOT_SOURCE_IDS,
    _event_snapshot,
    _geometry_snapshot,
    _make_worker,
    _rect_dets,
    _target_state_snapshot,
    _wait_until,
    _write_npz,
    make_frame,
)
from visioncore.pipeline import Pipeline, PipelineContext
from visioncore.pipeline.stages import CaptureStage
from visioncore.source.file_source import FileFrameSource


@pytest.fixture(scope="module")
def qapp():
    app = QApplication.instance()
    return app if app is not None else QApplication([])


def _write_slot_files(tmp_path: Path) -> dict[int, Path]:
    return {
        slot: _write_npz(
            tmp_path / f"core_replay_slot{slot}.npz",
            [make_frame(slot, index) for index in range(N_FRAMES)],
        )
        for slot in SLOT_IDS
    }


def _new_capture(path: Path, slot: int):
    source = FileFrameSource(str(path), source_id=SLOT_SOURCE_IDS[slot])
    stage = CaptureStage(source)
    pipeline = Pipeline()
    pipeline.add_stage(stage)
    pipeline.initialize()
    return source, pipeline


def _run_envelope(worker, pipeline_enabled: bool, paths: dict[int, Path]):
    worker.set_pipeline_enabled(pipeline_enabled)
    result = {
        "frames": {slot: [] for slot in SLOT_IDS},
        "envelopes": {slot: [] for slot in SLOT_IDS},
        "errors": [],
        "recovered": [],
        "events": [],
    }

    def on_detection(slot_id, detections):
        result["frames"][slot_id].append(copy.deepcopy(detections))

    worker.detection_ready.connect(on_detection)
    worker.error_occurred.connect(result["errors"].append)
    worker.processing_recovered.connect(result["recovered"].append)
    subscription = worker.event_bus.subscribe("*", result["events"].append)
    captures = {}
    sources = {}
    pipelines = {}

    def submit(slot):
        context = pipelines[slot].run(PipelineContext.empty())
        if context.metadata.get("capture.eof"):
            return context
        frame = context.frame
        assert frame is not None
        assert context.timestamp == frame.timestamp
        result["envelopes"][slot].append((frame.frame_id, frame.timestamp))
        before = len(result["frames"][slot])
        worker.submit_core_frame(slot, frame)
        assert _wait_until(lambda: len(result["frames"][slot]) > before), (
            f"slot{slot} 第 {len(result['envelopes'][slot])} 个 CoreFrame 未产出信号"
        )
        return context

    try:
        for slot in SLOT_IDS:
            captures[slot] = _new_capture(paths[slot], slot)
            sources[slot], pipelines[slot] = captures[slot]
            worker.register_slot(slot)

        worker.start()
        for _ in range(N_FRAMES - 1):
            for slot in SLOT_IDS:
                submit(slot)
        # slot0 先 EOF，slot1 的最后一帧仍必须正常处理。
        submit(0)
        eof0 = pipelines[0].run(PipelineContext.empty())
        assert eof0.frame is None and eof0.metadata["capture.eof"] is True
        submit(1)
        eof1 = pipelines[1].run(PipelineContext.empty())
        assert eof1.frame is None and eof1.metadata["capture.eof"] is True
    finally:
        worker.stop()
        worker.detection_ready.disconnect(on_detection)
        worker.error_occurred.disconnect(result["errors"].append)
        worker.processing_recovered.disconnect(result["recovered"].append)
        worker.event_bus.unsubscribe(subscription)
        for pipeline in pipelines.values():
            pipeline.shutdown()

    assert not worker.isRunning()
    assert all(not source.is_open() for source in sources.values())
    result["targets"] = copy.deepcopy(worker.target_manager.get_all_targets())
    return result


def test_capture_stage_core_frame_envelope_parity(tmp_path, qapp, monkeypatch):
    paths = _write_slot_files(tmp_path)
    legacy = _run_envelope(_make_worker(monkeypatch), False, paths)
    pipeline = _run_envelope(_make_worker(monkeypatch), True, paths)

    for name, result in (("legacy", legacy), ("pipeline", pipeline)):
        assert result["errors"] == []
        assert result["recovered"] == []
        assert sum(map(len, result["frames"].values())) == 2 * N_FRAMES
        for slot in SLOT_IDS:
            assert len(result["envelopes"][slot]) == N_FRAMES
            assert [item[0] for item in result["envelopes"][slot]] == list(range(N_FRAMES))
            for index, detections in enumerate(result["frames"][slot]):
                # stride=2：偶数源帧命中；奇数源帧复用上一命中帧的信封。
                hit_index = index - (index % 2)
                expected_id, expected_ts = result["envelopes"][slot][hit_index]
                for det in _rect_dets(detections):
                    assert det["source_frame_id"] == expected_id, name
                    assert det["source_ts"] == expected_ts, name
                    assert det["source_id"] == SLOT_SOURCE_IDS[slot]
                    # 跳帧复用命中 dict，predicted_only 沿用原值 False；
                    # 只有真实轨迹 miss（如后续空白输入）才应为 True。
                    assert det["predicted_only"] is False

            target = [t for t in result["targets"] if t.slot_id == slot]
            assert len(target) == 1
            # 输出检测在 frame 7 跳帧时复用 frame 6 的信封，但 TargetManager
            # 仍按当前 CoreFrame.submitted_ts 记录最近一次目标更新。
            assert target[0].last_seen == result["envelopes"][slot][7][1]

    for slot in SLOT_IDS:
        for index, (left, right) in enumerate(zip(legacy["frames"][slot], pipeline["frames"][slot])):
            assert _geometry_snapshot(left) == _geometry_snapshot(right), (
                f"slot{slot} 第 {index} 帧跨模式不一致"
            )
    assert _target_state_snapshot(legacy["targets"]) == _target_state_snapshot(pipeline["targets"])
    assert _event_snapshot(legacy["events"]) == _event_snapshot(pipeline["events"])


def test_capture_stage_eof_drives_real_stream_loss(tmp_path, qapp, monkeypatch):
    slot = 0
    path = _write_npz(
        tmp_path / "core_eof_slot0.npz",
        [make_frame(slot, index) for index in range(N_FRAMES)],
    )
    worker = _make_worker(monkeypatch)
    worker.register_slot(slot)
    worker.set_pipeline_enabled(False)
    source, pipeline = _new_capture(path, slot)
    signals = []
    lost_events = []
    worker.detection_ready.connect(lambda _slot, dets: signals.append(copy.deepcopy(dets)))
    subscription = worker.event_bus.subscribe("target.lost", lost_events.append)
    worker.start()
    try:
        for _ in range(N_FRAMES):
            context = pipeline.run(PipelineContext.empty())
            assert context.frame is not None
            before = len(signals)
            worker.submit_core_frame(slot, context.frame)
            assert _wait_until(lambda: len(signals) > before)

        eof = pipeline.run(PipelineContext.empty())
        assert eof.frame is None and eof.metadata["capture.eof"] is True
        targets = worker.target_manager.get_all_targets()
        assert len(targets) == 1 and targets[0].state.name == "ACTIVE"
        target_id = targets[0].target_id
        for target in targets:
            target.last_seen -= 10.0
        worker._slot_last_success_mono[slot] = time.monotonic() - 10.0
        worker._target_tick_interval = 0.05
        assert _wait_until(
            lambda: any(t.state.name == "LOST" for t in worker.target_manager.get_all_targets())
        )
        assert [event.target_id for event in lost_events] == [target_id]
    finally:
        worker.stop()
        pipeline.shutdown()
        worker.event_bus.unsubscribe(subscription)

    assert not worker.isRunning()
    assert not source.is_open()
