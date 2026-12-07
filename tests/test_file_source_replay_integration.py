"""FileFrameSource 驱动的回放集成测试（Legacy / Pipeline 双模式对拍）。

与 ``tests/test_file_frame_source.py``（源单元测试，由 Source worker 交付）
和 ``tests/test_inferworker_real_frame_integration.py``（内存帧对拍）不同，
本测试走**真实文件回放链路**：

    tmp_path 生成小型 .npz（`frames` 数组，N,H,W,3 uint8 RGB，契约见
    docs/file-frame-source.md）→ 真实 ``FileFrameSource.open/read``
    （两 slot 各 8 帧、移动高对比矩形、位置不同）→ 交错
    ``InferWorker.submit_frame``（两 slot，``infer_stride=2``）→ 真实
    QThread run 循环 → 真实 RectangleDetector / RectangleTracker /
    TargetManager / EventBus。

确定性保障（不依赖摄像头 / 模型文件 / GPU）：
    - monkeypatch 仅禁 ``_initialize_backend`` / ``_warmup``，YOLO 主推理
      patch 为返回 ``[]``（Pipeline DetectorStage 适配器无条件调用
      ``_run_inference``，必须阻断其触碰真实模型）；RectangleDetector /
      RectangleTracker / TargetManager / ``_process_slot_frame`` 全部真实；
    - ``_person_enabled=False`` + 仅开启矩形检测；submit 节流间隔默认 0；
    - 每帧"提交 → 有界轮询等待该 slot detection_ready → 下一帧"，无无界 sleep；
    - Legacy 与 Pipeline 使用**独立 worker**（独立 TargetManager / tracker），
      防跨模式状态串扰；观察值一律深拷贝。

EOF 断流用例（test_eof_*）在源 read 耗尽（None）后，后移私有
``_slot_last_success_mono`` 并加速 ``_target_tick_interval`` 驱动**真实**
run 循环 tick 使目标 LOST，不用 fake TargetManager。注意
``TargetManager.tick`` 的 stale 判据是 ``now - Target.last_seen``，因此
同时把终态目标的 ``last_seen`` 后移以模拟断流时长（等价于真实等待 5s，
只动时钟数据、不替换任何生命周期逻辑）。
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
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from PyQt6.QtCore import QCoreApplication
from PyQt6.QtWidgets import QApplication

from ai.inference import InferWorker
from visioncore.source.file_source import FileFrameSource


# ----------------------------------------------------------------------
# 确定性合成帧：黑底 + 移动的白色高对比矩形（每 slot 不同位置/速度）
# ----------------------------------------------------------------------

FRAME_W, FRAME_H = 320, 240
RECT_W, RECT_H = 90, 70
N_FRAMES = 8
# slot 0：沿用已在真实帧集成测试验证过的参数（IoU 匹配稳定，track 不分裂）
SLOT0_BASE_X, SLOT0_BASE_Y, SLOT0_STEP_X, SLOT0_STEP_Y = 30, 60, 8, 4
# slot 1：不同的起点与速度，证明两 slot 独立检测/跟踪（几何不可互换）
SLOT1_BASE_X, SLOT1_BASE_Y, SLOT1_STEP_X, SLOT1_STEP_Y = 40, 110, 10, 2
SLOT_IDS = (0, 1)
SLOT_SOURCE_IDS = {0: "replay-slot0", 1: "replay-slot1"}
# 检出框与绘制位置的归一化容差（覆盖轮廓近似 + 卡尔曼平滑滞后）
POS_TOL = 0.05


def _rect_origin(slot_id: int, index: int) -> tuple[int, int]:
    if slot_id == 0:
        return SLOT0_BASE_X + index * SLOT0_STEP_X, SLOT0_BASE_Y + index * SLOT0_STEP_Y
    return SLOT1_BASE_X + index * SLOT1_STEP_X, SLOT1_BASE_Y + index * SLOT1_STEP_Y


def make_frame(slot_id: int, index: int) -> np.ndarray:
    """第 slot_id 槽第 index 帧：黑底 + 确定位置的白色实心矩形（RGB uint8）。"""
    x, y = _rect_origin(slot_id, index)
    frame = np.zeros((FRAME_H, FRAME_W, 3), dtype=np.uint8)
    frame[y:y + RECT_H, x:x + RECT_W] = (255, 255, 255)
    return frame


def make_blank_frame() -> np.ndarray:
    return np.zeros((FRAME_H, FRAME_W, 3), dtype=np.uint8)


def _write_npz(path: Path, frames: list[np.ndarray]) -> Path:
    """按 docs/file-frame-source.md 契约写 .npz：`frames`（N,H,W,3 uint8 RGB）。"""
    np.savez(str(path), frames=np.stack(frames, axis=0))
    return path


def _write_slot_files(tmp_path: Path) -> dict[int, Path]:
    """两个 slot 各 8 帧、矩形位置不同；返回 {slot_id: npz 路径}。"""
    paths: dict[int, Path] = {}
    for slot_id in SLOT_IDS:
        frames = [make_frame(slot_id, i) for i in range(N_FRAMES)]
        paths[slot_id] = _write_npz(tmp_path / f"replay_slot{slot_id}.npz", frames)
    return paths


# ----------------------------------------------------------------------
# 基础设施
# ----------------------------------------------------------------------


class SignalSpy:
    """极简信号记录器（等价 QSignalSpy）。"""

    def __init__(self) -> None:
        self.calls: list[tuple] = []

    def __call__(self, *args) -> None:
        self.calls.append(args)

    @property
    def count(self) -> int:
        return len(self.calls)


@pytest.fixture(scope="module")
def qapp():
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    return app


def _wait_until(predicate, timeout_s: float = 5.0) -> bool:
    """有界轮询：处理 Qt 事件 + 短 sleep，直到 predicate 为真或超时。"""
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        QCoreApplication.processEvents()
        if predicate():
            return True
        time.sleep(0.002)
    return predicate()


def _make_worker(monkeypatch, infer_stride: int = 2) -> InferWorker:
    """构造真实 InferWorker：仅禁模型初始化/warmup、YOLO 返回 []。

    RectangleDetector / RectangleTracker / DetectionTracker /
    TargetManager / _process_slot_frame 全部为真实生产实现。
    类级 patch 对多次构造幂等，便于一次测试创建多个独立 worker。
    """
    monkeypatch.setattr(
        InferWorker, "_initialize_backend", lambda self, model_path=None: None
    )
    monkeypatch.setattr(InferWorker, "_warmup", lambda self: None)
    w = InferWorker(model_path=None, conf=0.25, infer_stride=infer_stride, backend="cpu")
    # 禁用 debug HTTP 上报（与既有契约/弹性测试一致）
    w._debug_emit_reports = 20
    w._debug_submit_reports = 20
    w._debug_infer_reports = 20
    # YOLO 主推理替身：Pipeline DetectorStage 适配器无条件调用
    # _run_inference，必须阻断其加载真实 pose 模型；返回 [] 即"无 person"。
    # 矩形检测链路不经过该方法。
    w._run_inference = lambda frame: []
    # Pipeline 适配器 health_check 探针要求 _model 非 None（不加载模型）
    w._model = object()
    # 仅开启矩形检测：Legacy 命中帧不进入 YOLO 分支，矩形成为唯一检测来源。
    w.set_person_detection_enabled(False)
    w.set_rectangle_detection_enabled(True)
    return w


class ReplayResult:
    """一次回放运行的完整采集结果。"""

    def __init__(self) -> None:
        self.frames: dict[int, list[list[dict]]] = {s: [] for s in SLOT_IDS}
        self.read_images: dict[int, list[np.ndarray]] = {s: [] for s in SLOT_IDS}
        self.errors = SignalSpy()
        self.recovered = SignalSpy()
        self.events: list = []              # EventBus 事件（run 结束后归一化）
        self.targets: list = []             # stop 后 TargetManager 全量目标
        self.thread_stopped: bool = False


def _submit_next_frame(worker, result: ReplayResult, slot_id: int, src: FileFrameSource,
                       expected: list[np.ndarray]) -> None:
    """从真实 FileFrameSource 读下一帧（校验像素保真）并提交，有界等待信号。"""
    frame = src.read()
    assert frame is not None, f"slot {slot_id} 源意外提前 EOF"
    index = len(result.read_images[slot_id])
    assert index < len(expected)
    # 像素保真：NPZ(RGB) → CoreFrame.image 逐字节一致（颜色通道顺序正确性
    # 由逐字节对照保证，不依赖检测器对通道的敏感度）。
    assert np.array_equal(frame.image, expected[index]), (
        f"slot {slot_id} 第 {index} 帧像素与写入 NPZ 不一致"
    )
    result.read_images[slot_id].append(frame.image)

    before = len(result.frames[slot_id])
    worker.submit_frame(slot_id, frame.image)
    assert _wait_until(lambda: len(result.frames[slot_id]) > before), (
        f"slot {slot_id} 第 {index} 帧未在超时内产出 detection_ready"
    )


def _run_replay(worker: InferWorker, pipeline_enabled: bool,
                paths: dict[int, Path]) -> ReplayResult:
    """真实回放驱动：两 slot 交错提交（逐帧有界等待），真实 run 循环处理。

    交错顺序：slot0[i] → slot1[i]（i = 0..6），最后单独喂 slot0 第 8 帧
    （slot0 源 EOF），再喂 slot1 第 8 帧——证明单 slot EOF 后另一 slot
    仍被继续处理。finally 中 stop / 断开信号 / 退订事件 / 关闭源。
    """
    result = ReplayResult()
    worker.set_pipeline_enabled(pipeline_enabled)

    def _on_detection(slot_id, detections):
        # 深拷贝：后续帧不得回写本次跨模式对拍使用的观察值。
        result.frames[slot_id].append(copy.deepcopy(detections))

    worker.detection_ready.connect(_on_detection)
    worker.error_occurred.connect(result.errors)
    worker.processing_recovered.connect(result.recovered)
    sub = worker.event_bus.subscribe("*", result.events.append)

    expected = {s: [make_frame(s, i) for i in range(N_FRAMES)] for s in SLOT_IDS}
    sources = {
        s: FileFrameSource(str(paths[s]), source_id=SLOT_SOURCE_IDS[s])
        for s in SLOT_IDS
    }
    for s in SLOT_IDS:
        sources[s].open()
        assert sources[s].is_open() and sources[s].health_check()
        worker.register_slot(s)

    worker.start()
    try:
        for index in range(N_FRAMES - 1):
            for slot_id in SLOT_IDS:
                _submit_next_frame(
                    worker, result, slot_id, sources[slot_id], expected[slot_id],
                )
        # slot0 最后一帧：之后源 read 耗尽返回 None（EOF 断流）。
        _submit_next_frame(worker, result, 0, sources[0], expected[0])
        assert sources[0].read() is None, "slot0 源 8 帧后应 EOF（read 返回 None）"
        # slot0 已 EOF，slot1 的最后一帧仍须被正常处理。
        _submit_next_frame(worker, result, 1, sources[1], expected[1])
        assert sources[1].read() is None, "slot1 源 8 帧后应 EOF（read 返回 None）"
    finally:
        worker.stop()
        worker.detection_ready.disconnect(_on_detection)
        worker.error_occurred.disconnect(result.errors)
        worker.processing_recovered.disconnect(result.recovered)
        worker.event_bus.unsubscribe(sub)
        for s in SLOT_IDS:
            sources[s].close()
            assert not sources[s].is_open()
    result.thread_stopped = not worker.isRunning()
    # 线程结束后读取 TargetManager 终态（无并发写），深拷贝防串扰。
    result.targets = copy.deepcopy(worker.target_manager.get_all_targets())
    return result


def _rect_dets(detections: list[dict]) -> list[dict]:
    return [d for d in detections if d.get("label") == "rectangle"]


def _geometry_snapshot(detections: list[dict]) -> list[dict]:
    """剥离时序字段（latency_ms/source_ts），保留跨模式可比的全部字段。"""
    keys = (
        "label", "track_id", "track_hits", "track_misses", "predicted_only",
        "source_frame_id",
        "x1", "y1", "x2", "y2", "confidence",
    )
    return [{k: d.get(k) for k in keys} for d in detections]


def _event_snapshot(events: list) -> list[tuple]:
    """生命周期事件归一化：类型/身份/槽位（时间戳不参与比较）。

    Pipeline 的 EventStage 还会发出无 target_id 属性的通用 target.snapshot
    CoreEvent；本对拍聚焦 TargetManager 生命周期事件，通用快照另行观察，
    不把两类事件的身份模型混为一谈。
    """
    return sorted(
        (ev.event_type, ev.target_id, ev.slot_id)
        for ev in events
        if hasattr(ev, "target_id")
    )


def _target_state_snapshot(targets: list) -> list[dict]:
    """TargetManager 终态的可比快照（剔除 last_seen 等时钟字段）。"""
    snap = []
    for target in targets:
        snap.append(
            {
                "target_id": target.target_id,
                "state": target.state.name,
                "slot_id": target.slot_id,
                "track_id": target.track.track_id if target.track else None,
                "label": target.track.detection.class_name if target.track else None,
                "source": target.source,
            }
        )
    return sorted(snap, key=lambda d: d["target_id"])


# ----------------------------------------------------------------------
# 用例 1：双 slot 文件回放双模式对拍
# ----------------------------------------------------------------------


def _assert_mode_invariants(name: str, result: ReplayResult) -> None:
    """单模式内部断言：16 信号、stride=2 跳帧模式、像素驱动几何。"""
    assert result.errors.count == 0, f"{name} 不应产生 error_occurred"
    assert result.recovered.count == 0, f"{name} 不应触发 processing_recovered"
    assert result.thread_stopped, f"{name} 线程应正常退出"

    total = sum(len(v) for v in result.frames.values())
    assert total == 2 * N_FRAMES, f"{name} 应恰有 16 个信号, 实际 {total}"

    for slot_id in SLOT_IDS:
        signals = result.frames[slot_id]
        assert len(signals) == N_FRAMES, f"{name} slot{slot_id} 信号数不符"
        prev_geo: list[dict] | None = None
        for index, detections in enumerate(signals):
            rects = _rect_dets(detections)
            if index == 0:
                # 首帧 frame_id=1 为奇数，stride=2 跳帧且无前值可复用 → 空
                assert rects == [], f"{name} slot{slot_id} 首帧不应有检测"
                continue
            assert len(rects) == 1, (
                f"{name} slot{slot_id} 第 {index} 帧应恰好 1 个矩形检测: {detections}"
            )
            det = rects[0]
            frame_id = index + 1  # 该 slot 提交序号即 worker frame_id（首帧=1）
            inferred = (frame_id % 2) == 0
            # 跳帧路径复用上一命中帧的检测 dict：source_frame_id 停留在
            # 上一个偶数帧 → 2,2,4,4,6,6,8,8；track_hits 只在命中帧递增。
            assert det["source_frame_id"] == index + (index % 2), (
                f"{name} slot{slot_id} 第 {index} 帧 source_frame_id 异常: {det}"
            )
            assert det["track_hits"] == (index + 1) // 2, (
                f"{name} slot{slot_id} 第 {index} 帧 track_hits 异常: {det}"
            )
            assert det["track_misses"] == 0
            assert det["track_id"] >= 1
            geo = _geometry_snapshot(detections)
            if inferred:
                # 命中帧：检出框跟随本帧绘制位置（像素内容驱动检测）
                x, y = _rect_origin(slot_id, index)
                assert det["x1"] == pytest.approx(x / FRAME_W, abs=POS_TOL)
                assert det["y1"] == pytest.approx(y / FRAME_H, abs=POS_TOL)
                assert det["x2"] == pytest.approx((x + RECT_W) / FRAME_W, abs=POS_TOL)
                assert det["y2"] == pytest.approx((y + RECT_H) / FRAME_H, abs=POS_TOL)
                assert det["confidence"] > 0.60
                assert det["predicted_only"] is False
            else:
                # 跳帧帧：几何与上一信号逐字段相等（同一检测被复用，非重检）
                assert geo == prev_geo, (
                    f"{name} slot{slot_id} 第 {index} 帧跳帧复用几何变化: "
                    f"{geo} != {prev_geo}"
                )
            prev_geo = geo

        # 全程单一 track：匀速移动不分裂、不换 id
        track_ids = {_rect_dets(d)[0]["track_id"] for d in signals[1:]}
        assert len(track_ids) == 1, f"{name} slot{slot_id} track_id 不连续: {track_ids}"


def test_file_replay_dual_slot_parity(tmp_path, qapp, monkeypatch):
    """同一对 NPZ 文件分别经 Legacy / Pipeline 独立 worker 回放，逐帧对拍。

    断言：
        - 两模式各 16 个 detection_ready、无 error_occurred / recovered；
        - 真实 FileFrameSource 像素保真（NPZ RGB → CoreFrame.image 逐字节）；
        - slot0 EOF（read 返回 None）后 slot1 最后一帧仍被处理；
        - stride=2 跳帧确实发生（source_frame_id 停留 2,2,4,4,...、跳帧帧
          几何与上一帧相等、track_hits 只在命中帧递增）；
        - 每 slot 逐帧几何 / track 字段 / source_frame_id 跨模式一致；
        - TargetManager 终态（2 个 ACTIVE 目标，分属两 slot）跨模式相等；
        - EventBus 生命周期事件（target.created ×2，身份 S{slot}-T{track}）
          跨模式一致，且无 target.lost 等异常事件。
    """
    paths = _write_slot_files(tmp_path)
    # 两模式使用独立 worker：TargetManager / tracker / pipeline runtime
    # 各自独立，杜绝跨模式状态串扰（不 unregister 复用）。
    legacy = _run_replay(_make_worker(monkeypatch), pipeline_enabled=False, paths=paths)
    pipeline = _run_replay(_make_worker(monkeypatch), pipeline_enabled=True, paths=paths)

    _assert_mode_invariants("legacy", legacy)
    _assert_mode_invariants("pipeline", pipeline)

    # --- 跨模式逐帧对拍（每 slot 8 帧） ---
    for slot_id in SLOT_IDS:
        legacy_signals = legacy.frames[slot_id]
        pipeline_signals = pipeline.frames[slot_id]
        assert len(legacy_signals) == len(pipeline_signals)
        for index, (l_dets, p_dets) in enumerate(zip(legacy_signals, pipeline_signals)):
            l_snap = _geometry_snapshot(l_dets)
            p_snap = _geometry_snapshot(p_dets)
            assert len(l_snap) == len(p_snap), (
                f"slot{slot_id} 第 {index} 帧检测数跨模式不一致"
            )
            for l_det, p_det in zip(l_snap, p_snap):
                for key, l_val in l_det.items():
                    p_val = p_det[key]
                    if isinstance(l_val, float):
                        assert l_val == pytest.approx(p_val, abs=1e-6), (
                            f"slot{slot_id} 第 {index} 帧字段 {key} 跨模式不一致: "
                            f"legacy={l_val} pipeline={p_val}"
                        )
                    else:
                        assert l_val == p_val, (
                            f"slot{slot_id} 第 {index} 帧字段 {key} 跨模式不一致: "
                            f"legacy={l_val} pipeline={p_val}"
                        )

    # --- 跨模式 TargetManager 终态相等：2 个 ACTIVE 目标，分属两 slot ---
    legacy_snap = _target_state_snapshot(legacy.targets)
    pipeline_snap = _target_state_snapshot(pipeline.targets)
    assert legacy_snap == pipeline_snap, (
        f"TargetManager 终态跨模式不一致: legacy={legacy_snap} pipeline={pipeline_snap}"
    )
    assert len(legacy_snap) == 2
    assert {t["slot_id"] for t in legacy_snap} == set(SLOT_IDS)
    assert all(t["state"] == "ACTIVE" for t in legacy_snap)
    for slot_id in SLOT_IDS:
        matching = [t for t in legacy_snap if t["slot_id"] == slot_id]
        assert len(matching) == 1
        assert matching[0]["target_id"].startswith(f"S{slot_id}-T")
        assert matching[0]["label"] == "rectangle"

    # --- 跨模式事件类型 / 身份一致：恰 2 个 target.created，无 lost/removed ---
    legacy_events = _event_snapshot(legacy.events)
    pipeline_events = _event_snapshot(pipeline.events)
    assert legacy_events == pipeline_events, (
        f"事件流跨模式不一致: legacy={legacy_events} pipeline={pipeline_events}"
    )
    assert len(legacy_events) == 2
    assert all(ev_type == "target.created" for ev_type, _tid, _sid in legacy_events)
    assert {sid for _t, _id, sid in legacy_events} == set(SLOT_IDS)
    for ev_type, target_id, sid in legacy_events:
        assert target_id.startswith(f"S{sid}-T")


# ----------------------------------------------------------------------
# 用例 2：EOF 断流 —— 真实 tick 使目标 LOST
# ----------------------------------------------------------------------


def test_eof_stream_loss_via_real_target_tick(tmp_path, qapp, monkeypatch):
    """源 EOF（read 耗尽返回 None）后，真实 run 循环 tick 将目标置为 LOST。

    加速手段（避免真实等待 5s）：
        - ``_slot_last_success_mono[slot]`` 后移 → slot 退出 tick 活跃集合
          （`_snapshot_active_tick_slots` 的 5s 活跃窗口判定）；
        - 终态目标的 ``last_seen`` 后移 → 满足 tick 的
          ``now - last_seen >= stale_threshold(5s)`` 判据（仅把时钟数据
          拨回断流时长，等价于真实等待；mark_lost / 事件发布等生命周期
          逻辑全部真实，未 fake TargetManager）；
        - ``_target_tick_interval`` 收紧到 50ms → tick 仍由 run 循环真实
          调度（不经新帧驱动）。
    断言：目标 ACTIVE → LOST、EventBus 收到对应 ``target.lost`` 事件、
    全程无 error_occurred，finally stop。
    """
    slot_id = 0
    path = _write_npz(
        tmp_path / "eof_slot0.npz",
        [make_frame(slot_id, i) for i in range(N_FRAMES)],
    )
    worker = _make_worker(monkeypatch)
    worker.register_slot(slot_id)

    result = ReplayResult()
    worker.error_occurred.connect(result.errors)
    def _on_detection(det_slot_id, detections):
        assert det_slot_id == slot_id
        result.frames[slot_id].append(copy.deepcopy(detections))

    worker.detection_ready.connect(_on_detection)
    lost_events: list = []
    sub = worker.event_bus.subscribe("target.lost", lost_events.append)

    src = FileFrameSource(str(path), source_id=SLOT_SOURCE_IDS[slot_id])
    src.open()
    worker.start()
    try:
        expected = [make_frame(slot_id, i) for i in range(N_FRAMES)]
        for index in range(N_FRAMES):
            _submit_next_frame(worker, result, slot_id, src, expected)
        # 目标已建立且 ACTIVE
        targets = worker.target_manager.get_all_targets()
        assert len(targets) == 1
        assert targets[0].state.name == "ACTIVE"
        target_id = targets[0].target_id

        # EOF：源耗尽，之后不再提交任何帧
        assert src.read() is None

        # 时钟后移 + tick 加速（见 docstring）；run 循环仍在空转驱动 tick
        worker._slot_last_success_mono[slot_id] = time.monotonic() - 10.0
        for target in worker.target_manager.get_all_targets():
            target.last_seen -= 10.0
        worker._target_tick_interval = 0.05

        assert _wait_until(
            lambda: any(
                t.state.name == "LOST"
                for t in worker.target_manager.get_all_targets()
            ),
            timeout_s=5.0,
        ), "EOF 断流后真实 tick 未在超时内将目标置为 LOST"

        lost_targets = worker.target_manager.get_lost_targets()
        assert [t.target_id for t in lost_targets] == [target_id]
        assert _wait_until(lambda: len(lost_events) >= 1, timeout_s=2.0)
        assert [ev.target_id for ev in lost_events] == [target_id]
        assert all(ev.slot_id == slot_id for ev in lost_events)
    finally:
        worker.stop()
        worker.error_occurred.disconnect(result.errors)
        worker.detection_ready.disconnect(_on_detection)
        worker.event_bus.unsubscribe(sub)
        src.close()

    assert not worker.isRunning()
    assert result.errors.count == 0, "EOF 断流过程不应产生 error_occurred"


# ----------------------------------------------------------------------
# 用例 3：源像素对照（空白帧零检出 / 矩形帧有检出）
# ----------------------------------------------------------------------


def test_replay_pixel_changes_drive_detection(tmp_path, qapp, monkeypatch):
    """经真实 FileFrameSource 回放 [空白, 矩形, 空白]：检测完全由像素驱动。

    与 ``test_file_frame_source.py`` 的源单元覆盖不重复（不测 open/read/
    EOF 生命周期，只证源 → worker 链路的像素真实性）；与内存帧版
    ``test_pixel_changes_drive_detection`` 不同之处在于帧来自磁盘 NPZ。
    使用 infer_stride=1 的独立 worker，避免跳帧复用使空白帧继承前值。
    """
    slot_id = 1
    frames = [make_blank_frame(), make_frame(slot_id, 1), make_blank_frame()]
    path = _write_npz(tmp_path / "pixel_slot1.npz", frames)

    worker = _make_worker(monkeypatch, infer_stride=1)
    worker.register_slot(slot_id)
    worker.set_pipeline_enabled(False)

    detections_log: list[list[dict]] = []
    errors = SignalSpy()

    def _on_detection(det_slot_id, detections):
        assert det_slot_id == slot_id
        detections_log.append(copy.deepcopy(list(detections)))

    worker.detection_ready.connect(_on_detection)
    worker.error_occurred.connect(errors)

    src = FileFrameSource(str(path), source_id=SLOT_SOURCE_IDS[slot_id])
    src.open()
    worker.start()
    try:
        for index in range(len(frames)):
            before = len(detections_log)
            frame = src.read()
            assert frame is not None
            assert np.array_equal(frame.image, frames[index])
            worker.submit_frame(slot_id, frame.image)
            assert _wait_until(lambda: len(detections_log) > before), (
                f"第 {index} 帧未在超时内产出 detection_ready"
            )
    finally:
        worker.stop()
        worker.detection_ready.disconnect(_on_detection)
        worker.error_occurred.disconnect(errors)
        src.close()

    assert not worker.isRunning()
    assert errors.count == 0
    assert len(detections_log) == 3
    assert _rect_dets(detections_log[0]) == [], "空白帧不应检出矩形"
    trailing = _rect_dets(detections_log[2])
    # 矩形后的空白帧没有新的轮廓检测，但 RectangleTracker 会按既有契约
    # 输出 predicted_only 轨迹，不能把合法的预测误当成原始误检。
    assert len(trailing) == 1
    assert trailing[0]["predicted_only"] is True
    rects = _rect_dets(detections_log[1])
    assert len(rects) == 1, f"矩形帧应恰好检出 1 个矩形: {detections_log[1]}"
    det = rects[0]
    assert det["source_frame_id"] == 2  # stride=1 首帧=1，第二帧命中
    x, y = _rect_origin(slot_id, 1)
    assert det["x1"] == pytest.approx(x / FRAME_W, abs=POS_TOL)
    assert det["y1"] == pytest.approx(y / FRAME_H, abs=POS_TOL)
