"""InferWorker 真实图像帧双模式集成测试（Legacy / Pipeline run 级对拍）。

与 ``test_inferworker_resilience.py``（fake ``_process_slot_frame``）和
``test_inferworker_pipeline_contract.py``（fake backend/tracker/矩形组件、
直接调用 ``_process_slot_frame``）不同，本测试走**完全真实**的处理链路：

    合成 RGB 帧 → ``submit_frame`` → QThread ``run()`` → 真
    ``_process_slot_frame`` → 真 ``RectangleDetector`` / ``RectangleTracker``
    （含卡尔曼平滑与 track 管理）→ ``detection_ready`` Qt 信号 → 真
    ``TargetManager``（Legacy 经 run 尾部 bypass；Pipeline 经 TargetStage）。

确定性保障（不依赖摄像头 / 模型文件 / GPU）：
    - monkeypatch 禁掉 ``_initialize_backend`` / ``_warmup``（不加载任何模型）；
    - YOLO 主推理 patch 为返回 ``[]``（契约允许的唯一模型替身；Pipeline 模式
      DetectorStage 适配器会无条件调用 ``_run_inference``，必须阻断其触碰
      真实 pose 模型加载）；
    - ``_person_enabled=False`` + 仅开启矩形检测，使 Legacy 命中帧不进入
      YOLO 分支；``infer_stride=1`` 使每帧都是推理帧（无跳帧预测路径）；
    - ``_debug_*_reports`` 置满，禁用 debug HTTP 上报；
    - 帧驱动为"提交一帧 → 有界轮询等待该帧 ``detection_ready`` → 再提交
      下一帧"，天然规避 ``submit_frame`` 单槽位覆盖与节流丢帧，无任何
      无界 sleep；``finally`` 中 ``stop()`` 并断言线程退出。

像素真实性（非 fake 场景）证明：
    - 合成帧为黑底 + 移动的高对比白色矩形，真实 ``RectangleDetector``
      （Canny/轮廓/几何评分）逐帧检出，检出框与绘制位置在容差内一致且
      随帧单调移动；
    - 空白帧（无任何矩形像素）产出空检测，矩形帧产出检测——检测结果
      完全由像素内容驱动。

TargetManager 接缝对齐（共享后处理 Stage）：
    Pipeline 模式的每 slot Pipeline 现为 Detector → Tracker → 共享后处理
    Stage（``InferWorkerSharedPostprocessStage``，内部调用与 Legacy 相同的
    ``_postprocess_slot_detections``）→ Target → Event，因此 TargetManager
    与 Legacy bypass 一样看到**最终**检测（含矩形等后处理追加项），且每帧
    ``update_targets`` 仍恰好一次（单写契约不变）。本测试断言双模式
    TargetManager 最终状态**相等**，并逐帧核对写入次数与写入内容。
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


# ----------------------------------------------------------------------
# 确定性合成帧：黑底 + 移动的白色高对比矩形
# ----------------------------------------------------------------------

FRAME_W, FRAME_H = 320, 240
RECT_W, RECT_H = 90, 70
N_FRAMES = 8
# 每帧向右 8px、向下 4px 匀速移动（IoU 匹配稳定，track 不分裂）
STEP_X, STEP_Y = 8, 4
BASE_X, BASE_Y = 30, 60

SLOT_ID = 0
# 检出框与绘制位置的归一化容差（覆盖轮廓近似 + 卡尔曼平滑滞后）
POS_TOL = 0.05


def _rect_origin(index: int) -> tuple[int, int]:
    return BASE_X + index * STEP_X, BASE_Y + index * STEP_Y


def make_frame(index: int) -> np.ndarray:
    """第 index 帧：黑底 + 位于确定位置的白色实心矩形（RGB uint8）。"""
    x, y = _rect_origin(index)
    frame = np.zeros((FRAME_H, FRAME_W, 3), dtype=np.uint8)
    frame[y:y + RECT_H, x:x + RECT_W] = (255, 255, 255)
    return frame


def make_blank_frame() -> np.ndarray:
    return np.zeros((FRAME_H, FRAME_W, 3), dtype=np.uint8)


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


@pytest.fixture
def worker(qapp, monkeypatch):
    """构造真实 InferWorker：仅禁模型初始化/warmup、YOLO 返回 []。

    RectangleDetector / RectangleTracker / DetectionTracker /
    TargetManager / _process_slot_frame 全部为真实生产实现。
    """
    monkeypatch.setattr(
        InferWorker, "_initialize_backend", lambda self, model_path=None: None
    )
    monkeypatch.setattr(InferWorker, "_warmup", lambda self: None)
    w = InferWorker(model_path=None, conf=0.25, infer_stride=1, backend="cpu")
    # 禁用 debug HTTP 上报（与既有契约/弹性测试一致）
    w._debug_emit_reports = 20
    w._debug_submit_reports = 20
    w._debug_infer_reports = 20
    # YOLO 主推理替身：Pipeline DetectorStage 适配器无条件调用
    # _run_inference，必须阻断其加载真实 pose 模型；返回 [] 即"画面中
    # 无 person"。矩形检测链路不经过该方法。
    w._run_inference = lambda frame: []
    # Pipeline 适配器 health_check 探针要求 _model 非 None（不加载模型）
    w._model = object()
    # 仅开启矩形检测：Legacy 命中帧不进入 YOLO 分支，postprocess 的
    # person 分支同步短路，矩形成为唯一检测来源。
    w.set_person_detection_enabled(False)
    w.set_rectangle_detection_enabled(True)
    w.register_slot(SLOT_ID)
    yield w
    if w.isRunning():
        w.stop()
    w.wait(3000)


class ModeResult:
    """一次 run 级序列运行的完整采集结果。"""

    def __init__(self) -> None:
        self.frames: list[list[dict]] = []   # 每次 detection_ready 的检测列表
        self.errors = SignalSpy()
        self.recovered = SignalSpy()
        self.targets: list = []              # stop 后 TargetManager 全量目标
        self.thread_stopped: bool = False


def _run_sequence(worker: InferWorker, pipeline_enabled: bool, frames: list[np.ndarray]) -> ModeResult:
    """真实 QThread run 级驱动：逐帧提交并等待对应 detection_ready。

    每帧"提交 → 有界等待信号"串行推进：既保证帧序确定（slot 缓冲为
    单帧覆盖语义），又天然规避 submit_frame 节流（默认 AI 间隔为 0，
    且上一帧处理完毕后时间戳窗口早已过去）。
    """
    result = ModeResult()
    worker.set_pipeline_enabled(pipeline_enabled)

    def _on_detection(_slot_id, detections):
        # Freeze both the list and its dicts: later frames must never mutate
        # the observations used for cross-mode comparison.
        result.frames.append(copy.deepcopy(detections))

    worker.detection_ready.connect(_on_detection)
    worker.error_occurred.connect(result.errors)
    worker.processing_recovered.connect(result.recovered)

    worker.start()
    try:
        for index, frame in enumerate(frames):
            before = len(result.frames)
            worker.submit_frame(SLOT_ID, frame)
            assert _wait_until(lambda: len(result.frames) > before), (
                f"pipeline={pipeline_enabled} 第 {index} 帧未在超时内产出 detection_ready"
            )
    finally:
        worker.stop()
        # 断开本次运行的处理器：同一 worker 复跑第二模式时，旧处理器
        # 不得继续吞食新序列的信号（否则帧计数跨序列串扰）。
        worker.detection_ready.disconnect(_on_detection)
        worker.error_occurred.disconnect(result.errors)
        worker.processing_recovered.disconnect(result.recovered)
    result.thread_stopped = not worker.isRunning()
    # 线程结束后读取 TargetManager 最终状态（无并发写）。Target 是可变
    # 对象，而本文件会在同一 worker 上继续跑另一模式；深拷贝防止第二次
    # 运行回写第一次运行保存的观察值，造成终态相等假阳性。
    result.targets = copy.deepcopy(worker.target_manager.get_all_targets())
    return result


def _rect_dets(detections: list[dict]) -> list[dict]:
    return [d for d in detections if d.get("label") == "rectangle"]


def _geometry_snapshot(detections: list[dict]) -> list[dict]:
    """剥离时序字段（latency/source_ts），保留跨模式可比的检测几何与 track 字段。"""
    keys = (
        "label", "track_id", "track_hits", "track_misses", "predicted_only",
        "x1", "y1", "x2", "y2", "confidence",
    )
    return [{k: d.get(k) for k in keys} for d in detections]


# ----------------------------------------------------------------------
# 用例
# ----------------------------------------------------------------------


def test_dual_mode_real_frame_parity_and_track_continuity(worker):
    """同一确定性移动矩形序列在 Legacy / Pipeline 双模式 run 级对拍。

    断言：
        - 两模式均无 error_occurred / processing_recovered，线程正常退出；
        - 每帧恰好 1 个矩形检测（真实 RectangleDetector 检出）；
        - 逐帧检测几何与 track 字段跨模式一致（parity 契约 run 级证明）；
        - track 连续性：全程同一 track_id、hits 逐帧递增、无 miss；
        - 检出框跟随绘制位置（像素内容驱动检测，非 fake 场景）。
    """
    frames = [make_frame(i) for i in range(N_FRAMES)]

    legacy = _run_sequence(worker, pipeline_enabled=False, frames=frames)
    assert legacy.thread_stopped
    # 重置 slot 后复用同一 worker 跑 Pipeline（register_slot 重建真实
    # tracker/TargetManager 之外的组件；TargetManager 状态按模式各自断言，
    # 这里重新注册以确保 tracker/缓存干净）。
    worker.unregister_slot(SLOT_ID)
    worker.register_slot(SLOT_ID)
    pipeline = _run_sequence(worker, pipeline_enabled=True, frames=frames)
    assert pipeline.thread_stopped

    for name, result in (("legacy", legacy), ("pipeline", pipeline)):
        assert result.errors.count == 0, f"{name} 模式不应产生 error_occurred"
        assert result.recovered.count == 0, f"{name} 模式不应触发 processing_recovered"
        assert len(result.frames) == N_FRAMES, f"{name} 模式逐帧信号数不符"

        track_ids: list[int] = []
        for index, detections in enumerate(result.frames):
            rects = _rect_dets(detections)
            assert len(rects) == 1, f"{name} 第 {index} 帧应恰好 1 个矩形检测: {detections}"
            det = rects[0]
            # 像素驱动证明 1：检出框与绘制位置一致（容差覆盖平滑滞后）
            x, y = _rect_origin(index)
            exp_x1, exp_y1 = x / FRAME_W, y / FRAME_H
            exp_x2, exp_y2 = (x + RECT_W) / FRAME_W, (y + RECT_H) / FRAME_H
            assert det["x1"] == pytest.approx(exp_x1, abs=POS_TOL)
            assert det["y1"] == pytest.approx(exp_y1, abs=POS_TOL)
            assert det["x2"] == pytest.approx(exp_x2, abs=POS_TOL)
            assert det["y2"] == pytest.approx(exp_y2, abs=POS_TOL)
            assert det["confidence"] > 0.60  # low 灵敏度输出阈值
            # track 连续性：无丢失、无预测填充、hits 逐帧递增
            assert det["track_misses"] == 0
            assert det["predicted_only"] is False
            assert det["track_hits"] == index + 1
            track_ids.append(det["track_id"])
        # 全程单一 track：矩形匀速移动不分裂、不换 id
        assert len(set(track_ids)) == 1, f"{name} track_id 不连续: {track_ids}"

    # 跨模式逐帧对拍：几何 / 置信度 / track 字段完全一致
    assert len(legacy.frames) == len(pipeline.frames)
    for index, (legacy_dets, pipeline_dets) in enumerate(zip(legacy.frames, pipeline.frames)):
        legacy_snap = _geometry_snapshot(legacy_dets)
        pipeline_snap = _geometry_snapshot(pipeline_dets)
        assert len(legacy_snap) == len(pipeline_snap), f"第 {index} 帧检测数跨模式不一致"
        for l_det, p_det in zip(legacy_snap, pipeline_snap):
            assert l_det["label"] == p_det["label"]
            assert l_det["track_id"] == p_det["track_id"]
            assert l_det["track_hits"] == p_det["track_hits"]
            assert l_det["track_misses"] == p_det["track_misses"]
            assert l_det["predicted_only"] == p_det["predicted_only"]
            for key in ("x1", "y1", "x2", "y2", "confidence"):
                assert l_det[key] == pytest.approx(p_det[key], abs=1e-6), (
                    f"第 {index} 帧字段 {key} 跨模式不一致: "
                    f"legacy={l_det[key]} pipeline={p_det[key]}"
                )

    # 像素驱动证明 2：检出位置随帧单调移动（跟随绘制的匀速运动）
    centers_x = [
        (_rect_dets(dets)[0]["x1"] + _rect_dets(dets)[0]["x2"]) / 2
        for dets in legacy.frames
    ]
    assert all(b > a for a, b in zip(centers_x, centers_x[1:])), (
        f"检出中心未随像素移动单调推进: {centers_x}"
    )


@pytest.mark.parametrize("pipeline_enabled", [False, True], ids=["legacy", "pipeline"])
def test_pixel_changes_drive_detection(worker, pipeline_enabled):
    """空白帧零检出、矩形帧有检出——检测结果完全由像素内容驱动。

    若链路被 fake（如固定返回缓存检测），空白帧也会"检出"；真实
    RectangleDetector 对无边缘/轮廓的黑帧必然返回空。
    """
    result_errors = SignalSpy()
    worker.error_occurred.connect(result_errors)
    worker.set_pipeline_enabled(pipeline_enabled)

    detections_log: list[list[dict]] = []
    worker.detection_ready.connect(lambda _s, d: detections_log.append(list(d)))

    worker.start()
    try:
        # 首帧：纯黑（无任何矩形像素）
        worker.submit_frame(SLOT_ID, make_blank_frame())
        assert _wait_until(lambda: len(detections_log) >= 1), "空白帧未产出 detection_ready"
        assert _rect_dets(detections_log[0]) == [], (
            f"空白帧不应检出矩形: {detections_log[0]}"
        )

        # 次帧：同一 slot 出现矩形像素
        worker.submit_frame(SLOT_ID, make_frame(0))
        assert _wait_until(lambda: len(detections_log) >= 2), "矩形帧未产出 detection_ready"
        rects = _rect_dets(detections_log[1])
        assert len(rects) == 1, f"矩形帧应检出 1 个矩形: {detections_log[1]}"
        x, y = _rect_origin(0)
        assert rects[0]["x1"] == pytest.approx(x / FRAME_W, abs=POS_TOL)
        assert rects[0]["y1"] == pytest.approx(y / FRAME_H, abs=POS_TOL)
    finally:
        worker.stop()
    assert not worker.isRunning()
    assert result_errors.count == 0


def test_target_manager_final_state_legacy(worker):
    """Legacy 模式：run 尾部 bypass 将最终检测（含矩形 track）写入 TargetManager。

    最终状态应恰好持有 1 个 ACTIVE 矩形目标，target_id 形如 S0-T{track_id}，
    slot_id=0，且 back-reference track 指向矩形 track。
    """
    frames = [make_frame(i) for i in range(N_FRAMES)]
    result = _run_sequence(worker, pipeline_enabled=False, frames=frames)
    assert result.errors.count == 0

    assert len(result.targets) == 1, f"Legacy TargetManager 应持有 1 个目标: {result.targets}"
    target = result.targets[0]
    last_track_id = _rect_dets(result.frames[-1])[0]["track_id"]
    assert target.target_id == f"S0-T{last_track_id:04d}"
    assert target.slot_id == SLOT_ID
    assert target.state.name == "ACTIVE"
    assert target.track is not None
    assert target.track.track_id == last_track_id
    assert target.track.detection.class_name == "rectangle"
    # F1：矩形 track 经 label 回退推导为独立 source 并保存到 Target
    assert target.source == "rectangle"
    assert target.track.source == "rectangle"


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


def _spy_target_manager_updates(worker: InferWorker, monkeypatch) -> list:
    """类级包装 TargetManager.update_targets（slotted 类），记录每次写入。"""
    calls: list = []
    mgr_cls = type(worker.target_manager)
    real_update = mgr_cls.update_targets

    def _spy(self, tracks, **kwargs):
        calls.append((list(tracks), dict(kwargs)))
        return real_update(self, tracks, **kwargs)

    monkeypatch.setattr(mgr_cls, "update_targets", _spy)
    return calls


def test_target_manager_final_state_parity_across_modes(worker, monkeypatch):
    """跨模式 TargetManager 终态相等：Pipeline 与 Legacy 看到同一份最终检测。

    接缝对齐后，Pipeline 的 TargetStage 位于共享后处理 Stage 之后，
    ``update_targets`` 的输入与 Legacy run 尾部 bypass 完全一致（同一
    ``detections_to_tracks`` 转换、同一最终 dicts）。断言：

    - 两模式每帧 ``update_targets`` 恰好一次（单写契约保持）；
    - 每次写入的 tracks 均含与 detection_ready 一致的矩形 track；
    - 两模式 TargetManager 最终状态相等，且为预期的单一 ACTIVE 矩形目标。
    """
    calls = _spy_target_manager_updates(worker, monkeypatch)
    frames = [make_frame(i) for i in range(N_FRAMES)]

    legacy = _run_sequence(worker, pipeline_enabled=False, frames=frames)
    legacy_calls, calls[:] = list(calls), []
    worker.unregister_slot(SLOT_ID)
    worker.register_slot(SLOT_ID)
    pipeline = _run_sequence(worker, pipeline_enabled=True, frames=frames)
    pipeline_calls = list(calls)

    assert legacy.errors.count == 0
    assert pipeline.errors.count == 0

    # 单写契约：两模式每帧 update_targets 恰好一次
    assert len(legacy_calls) == N_FRAMES, f"Legacy 写入次数异常: {len(legacy_calls)}"
    assert len(pipeline_calls) == N_FRAMES, f"Pipeline 写入次数异常: {len(pipeline_calls)}"

    # 每次写入均含矩形 track，且 track_id 与该帧 detection_ready 一致
    for mode, mode_calls, result in (
        ("legacy", legacy_calls, legacy),
        ("pipeline", pipeline_calls, pipeline),
    ):
        for index, (tracks, kwargs) in enumerate(mode_calls):
            rect = _rect_dets(result.frames[index])[0]
            matching = [tr for tr in tracks if tr.track_id == rect["track_id"]]
            assert matching, (
                f"{mode} 第 {index} 帧写入 TargetManager 缺少矩形 track: {tracks}"
            )
            assert matching[0].detection.class_name == "rectangle"
            assert kwargs.get("slot_id") == SLOT_ID

    # 跨模式终态相等，且为预期的单一 ACTIVE 矩形目标
    legacy_snap = _target_state_snapshot(legacy.targets)
    pipeline_snap = _target_state_snapshot(pipeline.targets)
    assert legacy_snap == pipeline_snap, (
        f"TargetManager 终态跨模式不一致: legacy={legacy_snap} pipeline={pipeline_snap}"
    )
    last_track_id = _rect_dets(legacy.frames[-1])[0]["track_id"]
    assert pipeline_snap == [
        {
            "target_id": f"S0-T{last_track_id:04d}",
            "state": "ACTIVE",
            "slot_id": SLOT_ID,
            "track_id": last_track_id,
            "label": "rectangle",
            "source": "rectangle",
        }
    ]
