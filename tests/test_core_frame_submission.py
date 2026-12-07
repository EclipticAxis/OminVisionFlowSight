"""CoreFrame 入口（InferWorker.submit_core_frame）提交语义测试。

真实 QThread run() 循环 + 真实矩形检测路径（真实 RectangleDetector /
RectangleTracker / TargetManager），验证 CoreFrame 入口与裸 submit_frame
的统一语义：

    - source_frame_id / source_ts / source_id 精确传播（Legacy 与
      Pipeline 双模式同断言）；
    - Pipeline 内部源身份（ctx.frame.source_id / timestamp）；
    - latency_ms 以到达时刻（submitted_ts, time.monotonic 域）为基准，
      与源时间 frame.timestamp 无关（NEW-1：arrival_ts 已整体移除，
      submitted_ts 是两条入口统一的到达 monotonic）；
    - stride=2 跳帧复用上一命中帧的旧 dict（行为不变）；
    - 同 slot 混用 CoreFrame / 裸数组后，裸帧检测无 source_id 残留；
    - throttle 只看到达时刻，极老 / 未来 frame.timestamp 不影响节流；
    - TargetManager 写入的 last_seen 语义两模式一致（均等于 submitted_ts）。

确定性保障：monkeypatch 仅禁掉 _initialize_backend / _warmup（不加载
模型）与模型推理边界 _run_inference（返回空）；矩形检测 / 跟踪 / 后处理 /
TargetManager / run() 循环全部为真实组件。frame.timestamp 一律取
time.monotonic 同域值（极老/未来时间戳用例除外，其只验证 throttle）。
"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pytest

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from PyQt6.QtCore import QCoreApplication, Qt
from PyQt6.QtWidgets import QApplication

from ai.inference import InferWorker
from visioncore.core.frame import Frame as CoreFrame


def rect_image() -> np.ndarray:
    """黑底白矩形的真实测试帧（真实 RectangleDetector 可检出）。"""
    img = np.zeros((240, 320, 3), dtype=np.uint8)
    img[60:180, 80:240] = (255, 255, 255)
    return img


def make_frame(frame_id: int, source_id: str, timestamp: float) -> CoreFrame:
    return CoreFrame(
        frame_id=frame_id,
        timestamp=timestamp,
        source_id=source_id,
        image=rect_image(),
    )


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


def build_worker(monkeypatch, *, pipeline_enabled: bool, stride: int = 1) -> InferWorker:
    """真实 InferWorker：禁模型加载/预热/推理，保留真实矩形全链路。"""
    monkeypatch.setattr(
        InferWorker, "_initialize_backend", lambda self, model_path=None: None
    )
    monkeypatch.setattr(InferWorker, "_warmup", lambda self: None)
    w = InferWorker(model_path=None, conf=0.25, infer_stride=stride, backend="cpu")
    w._model = object()  # 满足 Pipeline 适配器 health_check（不加载模型）
    w.set_pipeline_enabled(pipeline_enabled)
    # 关闭 YOLO 人物路径 -> _should_run_yolo_inference() False；
    # 帧处理只剩真实矩形检测/跟踪 + 共享后处理（不 fake 矩形组件）。
    w.set_person_detection_enabled(False)
    w.set_rectangle_detection_enabled(True)
    monkeypatch.setattr(w, "_run_inference", lambda frame: [])
    w.register_slot(0)
    return w


def connect_detection_spy(w: InferWorker) -> SignalSpy:
    """DirectConnection：spy 在 worker 线程收到 emit 的原始对象。

    跨线程 queued 连接会把 list 参数深拷贝为 QVariantList（dict 变为
    副本），无法断言跳帧路径"复用旧 dict"的对象身份；DirectConnection
    拿到的是 run() 实际 emit 的同一批 dict 对象。
    """
    spy = SignalSpy()
    w.detection_ready.connect(spy, type=Qt.ConnectionType.DirectConnection)
    return spy


def run_one_frame(qapp, monkeypatch, *, pipeline_enabled: bool, frame: CoreFrame):
    """真实 QThread 跑一帧 CoreFrame，返回 (worker, spy)。"""
    w = build_worker(monkeypatch, pipeline_enabled=pipeline_enabled)
    spy = connect_detection_spy(w)
    w.start()
    try:
        w.submit_core_frame(0, frame)
        assert _wait_until(lambda: spy.count == 1), "CoreFrame 未被处理"
    finally:
        w.stop()
        w.wait(3000)
    return w, spy


# ======================================================================
# 1. source_frame_id / source_ts / source_id 精确传播（双模式）
# ======================================================================

@pytest.mark.parametrize("pipeline_enabled", [False, True])
def test_core_frame_source_marks_propagate(qapp, monkeypatch, pipeline_enabled):
    """Legacy / Pipeline 输出 dict 的 source 标记精确等于 CoreFrame 字段。"""
    ts_src = time.monotonic() - 10.0  # 源时间（过去）：latency 必须仍以到达时刻为基准
    frame = make_frame(frame_id=7, source_id="camA", timestamp=ts_src)
    w, spy = run_one_frame(
        qapp, monkeypatch, pipeline_enabled=pipeline_enabled, frame=frame
    )

    slot_id, detections = spy.calls[0]
    assert slot_id == 0
    assert detections, "真实矩形路径应产生检测"
    for det in detections:
        assert det["source_frame_id"] == 7
        assert det["source_ts"] == ts_src
        assert det["source_id"] == "camA"
        # latency 以 submitted_ts（到达 monotonic）为基准：到达时刻距
        # 处理完成仅毫秒级，故远小于 10s；若误用源时间 ts_src（now-10s），
        # latency 将 >= 10000ms。
        assert 0.0 <= det["latency_ms"] < 5000.0, det["latency_ms"]


# ======================================================================
# 2. Pipeline 内部源身份（ctx.frame / ctx.timestamp）
# ======================================================================

def test_pipeline_internal_source_identity(qapp, monkeypatch):
    """Pipeline 内 CoreFrame.source_id/timestamp 与 ctx.timestamp 精确传播。"""
    from visioncore.pipeline import Pipeline

    ts_src = time.monotonic() - 3.0
    frame = make_frame(frame_id=11, source_id="camB", timestamp=ts_src)
    seen_ctx = []
    real_run = Pipeline.run

    def _spy_run(self, ctx):
        seen_ctx.append(ctx)
        return real_run(self, ctx)

    monkeypatch.setattr(Pipeline, "run", _spy_run)
    arrival_before = time.monotonic()
    run_one_frame(qapp, monkeypatch, pipeline_enabled=True, frame=frame)
    arrival_after = time.monotonic()

    assert len(seen_ctx) == 1
    ctx = seen_ctx[0]
    assert arrival_before <= ctx.timestamp <= arrival_after
    assert ctx.frame.frame_id == 11
    assert ctx.frame.timestamp == ts_src
    assert ctx.frame.source_id == "camB"


def test_pipeline_default_source_identity_is_slot(qapp, monkeypatch):
    """旧签名直调 _process_slot_frame（无 CoreFrame 上下文）：
    Pipeline 内部 CoreFrame 默认源身份 slotN，检测 dict 不新增键。"""
    from visioncore.pipeline import Pipeline

    w = build_worker(monkeypatch, pipeline_enabled=True)
    seen_ctx = []
    real_run = Pipeline.run

    def _spy_run(self, ctx):
        seen_ctx.append(ctx)
        return real_run(self, ctx)

    monkeypatch.setattr(Pipeline, "run", _spy_run)
    ts = time.monotonic()
    detections = w._process_slot_frame(0, 5, ts, rect_image())
    assert seen_ctx[0].frame.source_id == "slot0"
    assert seen_ctx[0].frame.timestamp == ts
    assert seen_ctx[0].timestamp == ts
    assert detections
    # 旧签名（无 CoreFrame 上下文）不新增 source_id 键
    for det in detections:
        assert "source_id" not in det


# ======================================================================
# 3. timestamp 源时间原样保留（包括 PTS=0）
# ======================================================================

@pytest.mark.parametrize("pipeline_enabled", [False, True])
def test_core_frame_zero_timestamp_is_preserved_as_metadata(qapp, monkeypatch, pipeline_enabled):
    frame = make_frame(frame_id=3, source_id="camC", timestamp=0.0)
    t0 = time.monotonic()
    w, spy = run_one_frame(
        qapp, monkeypatch, pipeline_enabled=pipeline_enabled, frame=frame
    )
    t1 = time.monotonic()

    _, detections = spy.calls[0]
    for det in detections:
        assert det["source_ts"] == 0.0  # 源 PTS 原样保留，不回退、不进入生命周期
        assert det["source_frame_id"] == 3
        assert det["source_id"] == "camC"


# ======================================================================
# 4. stride=2 跳帧复用旧 dict（行为不变）
# ======================================================================

@pytest.mark.parametrize("pipeline_enabled", [False, True])
def test_core_frame_stride_skip_reuses_hit_frame_dicts(qapp, monkeypatch, pipeline_enabled):
    w = build_worker(monkeypatch, pipeline_enabled=pipeline_enabled, stride=2)
    spy = connect_detection_spy(w)
    w.start()
    try:
        # Worker id1 为奇数相位：即使源 id=0 也先跳过，不由源决定节奏。
        w.submit_core_frame(0, make_frame(frame_id=0, source_id="camD", timestamp=time.monotonic()))
        assert _wait_until(lambda: spy.count == 1)
        assert spy.calls[0][1] == []

        hit_ts = time.monotonic() - 1.0
        w.submit_core_frame(0, make_frame(frame_id=1, source_id="camD", timestamp=hit_ts))
        assert _wait_until(lambda: spy.count == 2), "命中帧未被处理"
        # 命中帧存入 _last_detections 的 dict 对象快照
        # （跨线程信号会把 list 参数拷贝为 QVariantList，
        # 对象身份必须在 worker 内部状态上断言）
        hit_stored = list(w._last_detections[0])
        assert hit_stored and all(d["source_id"] == "camD" for d in hit_stored)
        assert spy.calls[1][1], "命中帧应 emit 矩形检测"

        w.submit_frame(0, rect_image())  # Worker id3：裸数组触发跳帧
        assert _wait_until(lambda: spy.count == 3), "跳帧未 emit"
        # 跳帧路径复用上一命中帧的旧 dict（同一对象），不重新打标
        skip_stored = w._last_detections[0]
        assert len(skip_stored) == len(hit_stored)
        for old_det, skip_det in zip(hit_stored, skip_stored):
            assert skip_det is old_det
            assert skip_det["source_frame_id"] == 1
            assert skip_det["source_ts"] == hit_ts
            assert skip_det["source_id"] == "camD"
        # emit 内容与复用的旧 dict 完全一致（值层面）
        skip_dets = spy.calls[2][1]
        assert skip_dets == skip_stored
    finally:
        w.stop()
        w.wait(3000)


# ======================================================================
# 5. 同 slot 混用：裸数组帧无 source_id 残留
# ======================================================================

def test_mixed_core_then_bare_array_leaves_no_source_id(qapp, monkeypatch):
    w = build_worker(monkeypatch, pipeline_enabled=False)
    spy = connect_detection_spy(w)
    w.start()
    try:
        w.submit_core_frame(0, make_frame(frame_id=7, source_id="camE", timestamp=time.monotonic()))
        assert _wait_until(lambda: spy.count == 1)
        core_dets = spy.calls[0][1]
        assert all(d["source_id"] == "camE" for d in core_dets)

        w.submit_frame(0, rect_image())
        assert _wait_until(lambda: spy.count == 2), "裸数组帧未被处理"
        bare_dets = spy.calls[1][1]
        assert bare_dets
        for det in bare_dets:
            # 裸数组路径绝不新增 source_id 键（含上一 CoreFrame 残留）
            assert "source_id" not in det
            # 旧 schema 标记不变
            assert det["source_frame_id"] == 2  # Worker 拥有调度序号（1 -> 2）
            # 裸数组帧没有独立源时间戳：det["source_ts"] 回退为 submitted_ts
            # （Worker 到达 monotonic），即采集侧的源时间语义（到达即源时
            # 间），与 CoreFrame 入口保留 frame.timestamp 的分工不同——这是
            # 定义行为而非 bug；latency 与 TargetManager.last_seen 共用同一
            # 到达基准。
            assert "source_ts" in det and "latency_ms" in det
    finally:
        w.stop()
        w.wait(3000)


# ======================================================================
# 6. throttle 只看到达时刻（极老 / 未来 frame.timestamp 不影响）
# ======================================================================

def test_throttle_ignores_extreme_frame_timestamps(qapp, monkeypatch):
    w = build_worker(monkeypatch, pipeline_enabled=False)
    w._startup_ai_interval = 5.0
    w._target_ai_interval = 5.0

    ancient = 1e-6  # 极老时间戳（只作源元数据，不进入生命周期）
    before = time.monotonic()
    w.submit_core_frame(0, make_frame(frame_id=100, source_id="camF", timestamp=ancient))
    after = time.monotonic()
    with w._lock:
        slot = w._buffers[0]
        assert slot.frame_id == 1  # Worker 拥有相位，源 frame_id=100 只溯源
        assert before <= slot.submitted_ts <= after
        assert slot.source_frame_id == 100
        assert slot.source_ts == ancient
        first_image = slot.frame
    assert first_image is not None

    # 未来 wall-clock 时间戳：throttle 若误用 frame.timestamp 会立即放行
    future = time.time() + 1e9
    w.submit_core_frame(0, make_frame(frame_id=101, source_id="camF", timestamp=future))
    with w._lock:
        slot = w._buffers[0]
        assert slot.frame_id == 1, "第二帧应被节流（throttle 不得用 frame.timestamp）"
        assert slot.frame is first_image
    assert not w.isRunning()  # 本用例未启动线程，纯提交侧语义


# ======================================================================
# 7. TargetManager last_seen 语义两模式一致
# ======================================================================

@pytest.mark.parametrize("pipeline_enabled", [False, True])
def test_target_manager_last_seen_same_semantics(qapp, monkeypatch, pipeline_enabled):
    """两模式写入 TargetManager 的 timestamp 均为到达 monotonic。"""
    mgr_cls = type(build_worker(monkeypatch, pipeline_enabled=pipeline_enabled)._target_mgr)
    real_update = mgr_cls.update_targets
    seen: list[tuple[float, object]] = []

    def _spy(self, tracks, **kwargs):
        seen.append((kwargs.get("timestamp"), kwargs.get("slot_id")))
        return real_update(self, tracks, **kwargs)

    monkeypatch.setattr(mgr_cls, "update_targets", _spy)

    ts_src = time.monotonic() - 2.0
    frame = make_frame(frame_id=9, source_id="camG", timestamp=ts_src)
    arrival_before = time.monotonic()
    run_one_frame(qapp, monkeypatch, pipeline_enabled=pipeline_enabled, frame=frame)
    arrival_after = time.monotonic()

    assert seen, "TargetManager.update_targets 未被调用"
    for timestamp, slot_id in seen:
        assert arrival_before <= timestamp <= arrival_after, (
            "last_seen 必须使用到达 monotonic，而非 CoreFrame.timestamp"
        )
        assert slot_id == 0


@pytest.mark.parametrize("pipeline_enabled", [False, True])
@pytest.mark.parametrize("source_kind", ["relative_zero", "wall_epoch", "monotonic"])
def test_source_timestamp_never_controls_target_lifecycle(
    qapp, monkeypatch, pipeline_enabled, source_kind,
):
    """PTS=0 / wall-clock / monotonic 均只作元数据，不得触发生命周期错位。"""
    if source_kind == "relative_zero":
        source_ts = 0.0
    elif source_kind == "wall_epoch":
        source_ts = time.time()
    else:
        source_ts = time.monotonic() - 10.0

    frame = make_frame(frame_id=7, source_id=f"cam-{source_kind}", timestamp=source_ts)
    arrival_before = time.monotonic()
    worker, spy = run_one_frame(
        qapp, monkeypatch, pipeline_enabled=pipeline_enabled, frame=frame,
    )
    arrival_after = time.monotonic()

    targets = worker.target_manager.get_all_targets()
    assert len(targets) == 1
    target = targets[0]
    assert target.state.name == "ACTIVE"
    assert arrival_before <= target.last_seen <= arrival_after
    for det in spy.calls[0][1]:
        assert det["source_ts"] == source_ts
        assert det["source_frame_id"] == 7
        assert det["source_id"] == f"cam-{source_kind}"


def test_source_reopen_does_not_reset_worker_phase(qapp, monkeypatch):
    """源 frame_id 重置不影响 Worker 连续相位或首帧行为。"""
    w = build_worker(monkeypatch, pipeline_enabled=False, stride=2)
    spy = connect_detection_spy(w)
    w.start()
    try:
        w.submit_core_frame(0, make_frame(frame_id=0, source_id="camReset", timestamp=0.0))
        assert _wait_until(lambda: spy.count == 1)
        assert spy.calls[0][1] == []  # Worker id1 跳帧

        # 模拟源 close/open 后编号从 0 重来：Worker id2 应命中，而非被重置。
        w.submit_core_frame(0, make_frame(frame_id=0, source_id="camReset", timestamp=0.0))
        assert _wait_until(lambda: spy.count == 2)
        hit = spy.calls[1][1]
        assert hit
        assert all(det["source_frame_id"] == 0 for det in hit)
        assert all(det["source_id"] == "camReset" for det in hit)
    finally:
        w.stop()
        w.wait(3000)


# ======================================================================
# 8. S1：invoke_with_frame_context 兼容矩阵（NEW-2 单一实现）
# ======================================================================


def test_frame_context_single_implementation_alias():
    """NEW-2：ai.inference 的别名与 stage 使用的实现是同一函数对象。"""
    import ai.inference as inference_mod
    from visioncore.pipeline.frame_context import invoke_with_frame_context
    from visioncore.pipeline.stages.inferworker_postprocess_stage import (
        InferWorkerSharedPostprocessStage,
    )
    import inspect as _inspect

    assert inference_mod._invoke_with_frame_context is invoke_with_frame_context
    src = _inspect.getsource(InferWorkerSharedPostprocessStage.process)
    assert "_invoke_postprocess" not in src


def _make_subset_stub(declared):
    """构造显式声明 ``declared`` 上下文字段（KEYWORD_ONLY）、无 **kwargs 的 stub。

    运行时本身接受 **kwargs（记录实际收到的一切），但
    ``__signature__`` 只暴露声明的子集——兼容层仅通过
    ``inspect.signature`` 预选 kwarg，这精确模拟"只接受某子集"的旧签名
    替身；若兼容层多传任何未声明的上下文字段，记录会暴露它。
    """
    import inspect as _inspect

    parameters = [
        _inspect.Parameter("a", _inspect.Parameter.POSITIONAL_OR_KEYWORD),
        _inspect.Parameter("b", _inspect.Parameter.POSITIONAL_OR_KEYWORD),
    ] + [
        _inspect.Parameter(name, _inspect.Parameter.KEYWORD_ONLY, default=None)
        for name in declared
    ]
    calls = []

    def _stub(a, b, **kwargs):
        calls.append((a, b, dict(kwargs)))
        return "stub-result"

    _stub.__signature__ = _inspect.Signature(parameters)
    _stub.calls = calls
    return _stub


@pytest.mark.parametrize("declared", [
    ("source_ts",),
    ("source_frame_id",),
    ("source_id",),
    ("source_ts", "source_frame_id"),
    ("source_ts", "source_id"),
    ("source_frame_id", "source_id"),
])
def test_frame_context_passes_only_declared_subset(declared):
    """S1：stub 只收到它声明的上下文字段；无 unexpected keyword；单次执行。"""
    from visioncore.pipeline.frame_context import (
        FRAME_CONTEXT_KWARGS,
        invoke_with_frame_context,
    )

    stub = _make_subset_stub(declared)
    context_values = {"source_ts": 10.5, "source_frame_id": 42, "source_id": "camS"}
    result = invoke_with_frame_context(
        stub, 1, 2,
        source_ts=context_values["source_ts"],
        source_frame_id=context_values["source_frame_id"],
        source_id=context_values["source_id"],
        extra="kept",
    )
    assert result == "stub-result"
    assert len(stub.calls) == 1, "函数体必须恰好执行一次（无 TypeError 重试）"
    a, b, kw = stub.calls[0]
    assert (a, b) == (1, 2)
    expected = {name: context_values[name] for name in declared}
    assert kw == {**expected, "extra": "kept"}, kw
    # 未声明的上下文字段一个都不许多传（否则旧签名替身会
    # unexpected keyword argument）。
    for name in FRAME_CONTEXT_KWARGS:
        if name not in declared:
            assert name not in kw, f"未声明的 {name} 不应下发"


def test_frame_context_full_kwargs_stub_receives_all_context():
    """S1：声明 **kwargs 的 stub 接收全部三个上下文字段，且恰好执行一次。"""
    from visioncore.pipeline.frame_context import invoke_with_frame_context

    calls = []

    def _stub(a, b, **kwargs):
        calls.append((a, b, dict(kwargs)))
        return "full-result"

    result = invoke_with_frame_context(
        _stub, 1, 2, source_ts=1.5, source_frame_id=9, source_id="camK",
    )
    assert result == "full-result"
    assert len(calls) == 1
    a, b, kw = calls[0]
    assert (a, b) == (1, 2)
    assert kw == {"source_ts": 1.5, "source_frame_id": 9, "source_id": "camK"}


def test_frame_context_zero_field_stub_uses_legacy_call():
    """S1：一个上下文字段都不声明的 stub 走旧调用，上下文字键全部不下发。

    该 stub 无 **kwargs：兼容层若误传任何上下文字段，这里会立刻
    TypeError（unexpected keyword argument）。
    """
    from visioncore.pipeline.frame_context import invoke_with_frame_context

    calls = []

    def _stub(a, b):  # 无 **kwargs
        calls.append((a, b))
        return "legacy-result"

    result = invoke_with_frame_context(
        _stub, 1, 2, source_ts=1.5, source_frame_id=9, source_id="camZ",
    )
    assert result == "legacy-result"
    assert calls == [(1, 2)]


def test_invoke_frame_context_internal_type_error_runs_once():
    """内部 TypeError 不得被兼容层吞掉或引发第二次函数体执行。"""
    from ai.inference import _invoke_with_frame_context

    calls = []

    def _nested_failure(*args, **kwargs):
        calls.append((args, kwargs))
        raise TypeError("helper() got an unexpected keyword argument 'source_id'")

    with pytest.raises(TypeError, match="unexpected keyword argument"):
        _invoke_with_frame_context(_nested_failure, 1, 2, source_id="camX")
    assert len(calls) == 1, "内部 TypeError 原样传播且函数体只执行一次"


def test_mixed_core_skip_then_bare_hit_source_id_semantics(qapp, monkeypatch):
    """source_id 描述检测来源，而不是最近一次 submit 使用的入口类型。"""
    w = build_worker(monkeypatch, pipeline_enabled=False, stride=2)
    spy = connect_detection_spy(w)
    w.start()
    try:
        w.submit_core_frame(
            0, make_frame(frame_id=0, source_id="camMixed", timestamp=time.monotonic())
        )
        assert _wait_until(lambda: spy.count == 1)
        assert spy.calls[0][1] == []  # Worker id1 跳帧

        w.submit_core_frame(
            0, make_frame(frame_id=1, source_id="camMixed", timestamp=time.monotonic())
        )
        assert _wait_until(lambda: spy.count == 2)

        # 裸数组触发跳帧，但输出仍是 CoreFrame 命中帧的检测，保留其来源。
        w.submit_frame(0, rect_image())
        assert _wait_until(lambda: spy.count == 3)
        skipped = spy.calls[2][1]
        assert skipped
        assert all(det["source_id"] == "camMixed" for det in skipped)

        # 下一次裸数组命中帧才是新检测，必须清除 CoreFrame 的来源标记。
        w.submit_frame(0, rect_image())
        assert _wait_until(lambda: spy.count == 4)
        bare_hit = spy.calls[3][1]
        assert bare_hit
        assert all("source_id" not in det for det in bare_hit)
    finally:
        w.stop()
        w.wait(3000)
