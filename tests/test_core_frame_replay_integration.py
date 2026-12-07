"""CaptureStage → submit_core_frame 的真实文件信封回放对拍。

B1/B2 正确语义（与生产侧一致，见 PROJECT_BIBLE / 契约文档）：

- Worker 每次接受提交**自增 frame_id**（1 起）并据此决定 stride；
  ``should_infer = (worker_frame_id % stride) == 0``。
- ``CoreFrame.frame_id``（FileFrameSource 会话内 0..7）只作
  ``det.source_frame_id`` / Pipeline 内部溯源，不参与跳帧相位。

回放 8 帧、stride=2 时的确定性期望（每 slot）：

- Worker id 1..8；偶数 id（提交索引 1/3/5/7）命中 → 源 id 1/3/5/7；
- 提交索引 0（Worker id 1，奇数）跳过头帧且输出为空信号；
- 提交索引 2/4/6 跳帧，复用前一命中帧的信封
  （source_frame_id / source_ts 停留在 1/3/5）；
- ``det.source_ts`` 只对应当前命中源时间；跳帧沿用上一命中值；
- ``TargetManager.last_seen`` 必须使用**到达 monotonic**
  （``submit_core_frame`` 内的 ``time.monotonic()``），
  而非 ``CoreFrame.timestamp``（源时间）——用 before/after
  到达窗口 + ``update_targets`` spy 证明。

EOF 断流用例（test_capture_stage_eof_drives_real_stream_loss）保持真实：
EOF 后不再喂帧，后移 ``_slot_last_success_mono`` / ``TargetManager``
时钟只是**加速**生命周期 tick，不替换任何生命周期逻辑。
"""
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
    """真实信封回放：双 slot 交错提交，逐帧有界等待，两模式各自独立 worker。

    采集内容：
        - ``envelopes``：源信封 ``(CoreFrame.frame_id, CoreFrame.timestamp)``
          （FileFrameSource 会话内 0..7，源时间戳严格递增）；
        - ``arrival_windows``：每次提交的 ``[before, after]`` monotonic
          窗口（before = submit 前、after = 该帧信号产出后）；
        - ``target_updates``：``TargetManager.update_targets`` spy 记录的
          ``(slot_id, timestamp)``——Legacy bypass 与 Pipeline
          TargetManagerAdapter 都汇聚到这一个方法（单写契约），
          因此两种模式可用同一 spy 证明 ``last_seen`` 的到达时间域。
    """
    worker.set_pipeline_enabled(pipeline_enabled)
    result = {
        "frames": {slot: [] for slot in SLOT_IDS},
        "envelopes": {slot: [] for slot in SLOT_IDS},
        "arrival_windows": {slot: [] for slot in SLOT_IDS},
        "target_updates": [],
        "errors": [],
        "recovered": [],
        "events": [],
        "arrival_ceiling": 0.0,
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

    # spy：在 TargetManager 类级包住 update_targets（__slots__ 类不支持
    # 实例级赋值；两次模式运行严格串行，finally 中恢复原方法）。
    # Legacy bypass 与 Pipeline TargetManagerAdapter 的每帧唯一生命周期
    # 写入都汇聚到 update_targets（单写契约），同一 spy 覆盖两种模式。
    target_manager_cls = type(worker.target_manager)
    orig_update_targets = target_manager_cls.update_targets

    def _spy_update_targets(self, tracks, **kwargs):
        result["target_updates"].append((kwargs.get("slot_id"), kwargs.get("timestamp")))
        return orig_update_targets(self, tracks, **kwargs)

    target_manager_cls.update_targets = _spy_update_targets

    def submit(slot):
        context = pipelines[slot].run(PipelineContext.empty())
        if context.metadata.get("capture.eof"):
            return context
        frame = context.frame
        assert frame is not None
        assert context.timestamp == frame.timestamp
        before = time.monotonic()
        before_signals = len(result["frames"][slot])
        worker.submit_core_frame(slot, frame)
        assert _wait_until(lambda: len(result["frames"][slot]) > before_signals), (
            f"slot{slot} 第 {len(result['envelopes'][slot]) + 1} 个 CoreFrame 未产出信号"
        )
        after = time.monotonic()
        result["envelopes"][slot].append((frame.frame_id, frame.timestamp))
        # 到达窗口：submit_core_frame 内的 arrival monotonic 必然落在其中。
        result["arrival_windows"][slot].append((before, after))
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
        # 等最后一帧的生命周期写入也落账（信号先于 bypass/adapter 写入），
        # 再记录到达天花板的 monotonic。
        assert _wait_until(
            lambda: len(result["target_updates"]) >= 2 * N_FRAMES
        ), f"生命周期写入次数不足: {len(result['target_updates'])}"
        result["arrival_ceiling"] = time.monotonic()
    finally:
        worker.stop()
        worker.detection_ready.disconnect(on_detection)
        worker.error_occurred.disconnect(result["errors"].append)
        worker.processing_recovered.disconnect(result["recovered"].append)
        worker.event_bus.unsubscribe(subscription)
        for pipeline in pipelines.values():
            pipeline.shutdown()
        target_manager_cls.update_targets = orig_update_targets

    assert not worker.isRunning()
    assert all(not source.is_open() for source in sources.values())
    result["targets"] = copy.deepcopy(worker.target_manager.get_all_targets())
    return result


def test_capture_stage_core_frame_envelope_parity(tmp_path, qapp, monkeypatch):
    """双模式对拍：Worker 相位 / 源编号 / source_ts / last_seen 到达时间域。"""
    paths = _write_slot_files(tmp_path)
    legacy = _run_envelope(_make_worker(monkeypatch), False, paths)
    pipeline = _run_envelope(_make_worker(monkeypatch), True, paths)

    for name, result in (("legacy", legacy), ("pipeline", pipeline)):
        assert result["errors"] == []
        assert result["recovered"] == []
        assert sum(map(len, result["frames"].values())) == 2 * N_FRAMES
        for slot in SLOT_IDS:
            envelopes = result["envelopes"][slot]
            assert len(envelopes) == N_FRAMES
            # 源信封保真：FileFrameSource 会话内 frame_id 0..7、时间戳严格递增。
            assert [item[0] for item in envelopes] == list(range(N_FRAMES))
            assert all(
                envelopes[i][1] < envelopes[i + 1][1] for i in range(N_FRAMES - 1)
            )
            for index, detections in enumerate(result["frames"][slot]):
                rect_dets = _rect_dets(detections)
                if index == 0:
                    # Worker id1（stride=2 奇数）跳过头帧：无命中缓存 → 空信号。
                    assert rect_dets == [], (name, slot, index, detections)
                    continue
                assert len(rect_dets) == 1, (name, slot, index, detections)
                # Worker 相位：Worker 自增 id 1..8，偶数 id 命中
                # （提交索引 1/3/5/7）→ 源 id 1/3/5/7；跳帧索引 2/4/6
                # 复用前一命中帧（1/3/5）的信封。注意源编号与 Worker
                # 相位在本用例中数值相同纯属巧合（偏移 1 恰好抵消），
                # 断言只依赖信封映射，不要求 Worker 相位与源 id 一致。
                hit = (index % 2) == 1
                src_index = index if hit else index - 1
                expected_id, expected_ts = envelopes[src_index]
                for det in rect_dets:
                    assert det["source_frame_id"] == expected_id, (
                        f"{name} slot{slot} 第 {index} 帧 source_frame_id: "
                        f"{det['source_frame_id']} != {expected_id}"
                    )
                    assert det["source_ts"] == expected_ts, (
                        f"{name} slot{slot} 第 {index} 帧 source_ts: "
                        f"{det['source_ts']} != {expected_ts}"
                    )
                    assert det["source_id"] == SLOT_SOURCE_IDS[slot]
                    # 跳帧复用命中 dict，predicted_only 沿用命中帧的 False；
                    # 只有真实轨迹 miss（如后续空白输入）才应为 True。
                    assert det["predicted_only"] is False

            # TargetManager.last_seen 必须落在到达 monotonic 域：
            # 末帧（索引 7，命中帧）提交窗口下界 <= last_seen <= 天花板。
            target = [t for t in result["targets"] if t.slot_id == slot]
            assert len(target) == 1
            last_before, _last_after = result["arrival_windows"][slot][N_FRAMES - 1]
            assert last_before <= target[0].last_seen <= result["arrival_ceiling"], (
                f"{name} slot{slot} last_seen={target[0].last_seen} 不在到达窗口 "
                f"[{last_before}, {result['arrival_ceiling']}] 内（疑似使用了源时间）"
            )

        # update_targets spy：每提交恰好一次生命周期写入，且写入时间戳
        # 属于该次提交的到达窗口（下界即判别条件——若生产误用源时间，
        # 源时间戳在提交前已产生，必然小于 before）。
        order = [(slot, index) for index in range(N_FRAMES) for slot in SLOT_IDS]
        updates = result["target_updates"]
        assert len(updates) == len(order), (name, len(updates))
        for (slot, index), (upd_slot, ts) in zip(order, updates):
            assert upd_slot == slot, (name, updates)
            before, _after = result["arrival_windows"][slot][index]
            assert before <= ts <= result["arrival_ceiling"], (
                f"{name} slot{slot} 第 {index} 帧 last_seen 时间戳 {ts} "
                f"不在到达窗口 [{before}, {result['arrival_ceiling']}] 内"
            )
        # 终态 last_seen 与末次写入的 spy 时间戳完全一致。
        for slot in SLOT_IDS:
            last_update_ts = [ts for (s, ts) in updates if s == slot][-1]
            target = [t for t in result["targets"] if t.slot_id == slot][0]
            assert target.last_seen == last_update_ts, name

    for slot in SLOT_IDS:
        for index, (left, right) in enumerate(zip(legacy["frames"][slot], pipeline["frames"][slot])):
            assert _geometry_snapshot(left) == _geometry_snapshot(right), (
                f"slot{slot} 第 {index} 帧跨模式不一致"
            )
    assert _target_state_snapshot(legacy["targets"]) == _target_state_snapshot(pipeline["targets"])
    assert _event_snapshot(legacy["events"]) == _event_snapshot(pipeline["events"])


def test_capture_stage_eof_drives_real_stream_loss(tmp_path, qapp, monkeypatch):
    """EOF 断流后目标真实 LOST；时钟后移只是加速生命周期，不替换逻辑。"""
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
        # EOF 后不再喂任何帧：断流真实发生，目标仍 ACTIVE。
        targets = worker.target_manager.get_all_targets()
        assert len(targets) == 1 and targets[0].state.name == "ACTIVE"
        target_id = targets[0].target_id
        # 仅加速生命周期：把 last_seen / slot 成功时钟整体后移并加快 tick，
        # 等价于真实等待 5s+，驱动真实 run 循环 tick 将目标置为 LOST；
        # 不替换 TargetManager / tick 的任何生命周期逻辑。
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
