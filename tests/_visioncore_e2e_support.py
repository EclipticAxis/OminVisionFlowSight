"""真实摄像头 E2E 验收测试的支持设施（仅被 tests/test_visioncore_real_camera_e2e.py 使用）。

本模块刻意**不在模块级导入 gui.*/ai.*/av**（torch 链很重，默认跳过路径
不得为此付出 import 成本）；MainWindow / SettingsDialog / av 全部延迟到
函数内部导入。

设计要点（与 tests/test_inferworker_real_frame_integration.py 对齐）：

- 真实链路零替身：SingleCameraWorker(dshow) → MainWindow 信号槽调度 →
  InferWorker.submit_frame（Legacy / Pipeline 双模式）→ detection_ready →
  CameraCell.update_frame / update_detections；UI 驱动走真实控件信号
  （combo.currentIndexChanged / QCheckBox.toggled / QPushButton.clicked），
  不直接调用内部方法替代信号路径。
- 用户文件零接触：所有 SettingsDialog.save_* 打桩为 no-op（QSettings 不写
  用户注册表/INI），录像输出目录重定向到 pytest tmp 目录（仅新增文件，
  用后即弃）；摄像头只读打开。
- 有界等待：wait_until 轮询 + processEvents，无任何无界 sleep。
- 可诊断：全流程日志捕获（ListLogHandler），断言消息附带日志尾部、
  设备清单、模式、计数统计。
"""
from __future__ import annotations

import logging
import os
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

# 必须在任何 PyQt6 import 之前设置（同现有 Qt 集成测试约定）。
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from PyQt6.QtCore import QCoreApplication  # noqa: E402

# stdlib-only 证据采集（benchmark/evidence.py 与 benchmark/e2e_evidence.py
# 不引入 numpy/PyQt/torch，模块级导入保持轻量）。
from benchmark.e2e_evidence import build_document, save_report, utc_now_iso  # noqa: E402
from benchmark.evidence import git_info, model_file_provenance  # noqa: E402

# ---------------------------------------------------------------------------
# 环境变量契约
# ---------------------------------------------------------------------------
# VDP_E2E_CAMERA=1        主开关；未设置则整个测试模块在 collection 期跳过。
# VDP_E2E_DEVICE=<name>   指定 DirectShow 设备名（默认取枚举第一个可用设备）。
# VDP_E2E_MODEL=<path>    指定检测模型（默认 models/yolo26s.pt，缺失时走
#                         InferWorker 自动回退，即空串）。
# VDP_E2E_TIMEOUT_S=<n>   各环节有界等待秒数（默认 60，含模型加载余量）。
# VDP_E2E_RECORD=0        关闭录像启停子用例（默认开启，输出到 pytest tmp）。
# VDP_E2E_REPORT_DIR=<dir> E2E JSON artifact 输出目录（默认空 = 不写盘；
#                         single 测试写 single.json，multi 测试写 multi.json）。


def e2e_enabled() -> bool:
    return os.environ.get("VDP_E2E_CAMERA", "0") == "1"


def e2e_timeout_s() -> float:
    try:
        return max(10.0, float(os.environ.get("VDP_E2E_TIMEOUT_S", "60")))
    except ValueError:
        return 60.0


def e2e_record_enabled() -> bool:
    return os.environ.get("VDP_E2E_RECORD", "1") != "0"


def e2e_require_detection() -> bool:
    """是否要求画面必须检出真实目标（默认开启）。

    验收语义：E2E 不止验证链路通（detection_ready 也会发出空列表），
    还要求真实检测内容到达 CameraCell。空画面（无人/无目标）时
    用 VDP_E2E_REQUIRE_DETECTION=0 显式放宽。
    """
    return os.environ.get("VDP_E2E_REQUIRE_DETECTION", "1") != "0"


def e2e_model_path() -> str:
    override = os.environ.get("VDP_E2E_MODEL", "").strip()
    if override:
        return override
    for candidate in (PROJECT_ROOT / "models" / "yolo26s.pt",):
        if candidate.exists():
            return str(candidate)
    return ""  # InferWorker 自动回退（_resolve_artifact_path）


def e2e_required_label() -> str:
    return os.environ.get("VDP_E2E_REQUIRED_LABEL", "person").strip() or "person"


def e2e_report_dir() -> Path | None:
    """VDP_E2E_REPORT_DIR：E2E JSON artifact 输出目录（默认空 = 不写盘）。"""
    raw = os.environ.get("VDP_E2E_REPORT_DIR", "").strip()
    return Path(raw) if raw else None


def write_e2e_evidence(scope: str, reports: list, out_dir: Path) -> Path:
    """把一次验收的模式报告（E2EReport/MultiE2EReport）组装为 JSON artifact 落盘。

    文件名固定为 ``<scope>.json``（single.json / multi.json），单路/多路测试
    各写各的文件，互不覆盖。返回落盘路径。
    """
    document = build_document(scope, [report.to_dict() for report in reports])
    return save_report(document, Path(out_dir) / f"{scope}.json")


# ---------------------------------------------------------------------------
# 基础设施
# ---------------------------------------------------------------------------


class SignalSpy:
    """极简信号记录器（等价 QSignalSpy），线程安全（Qt queued 连接投递到主线程）。"""

    def __init__(self) -> None:
        self.calls: list[tuple] = []

    def __call__(self, *args) -> None:
        self.calls.append(args)

    @property
    def count(self) -> int:
        return len(self.calls)


class ListLogHandler(logging.Handler):
    """捕获根日志用于失败诊断（E2E 断言消息附带日志尾部）。"""

    def __init__(self, capacity: int = 500) -> None:
        super().__init__(level=logging.INFO)
        self.capacity = capacity
        self.records: list[str] = []

    def emit(self, record: logging.LogRecord) -> None:
        self.records.append(self.format(record))
        if len(self.records) > self.capacity:
            del self.records[: len(self.records) - self.capacity]

    def tail(self, n: int = 30) -> str:
        return "\n".join(self.records[-n:])


def wait_until(predicate, timeout_s: float, interval_s: float = 0.02) -> bool:
    """有界轮询：驱动 Qt 事件循环 + 短 sleep，直到 predicate 为真或超时。"""
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        QCoreApplication.processEvents()
        if predicate():
            return True
        time.sleep(interval_s)
    QCoreApplication.processEvents()
    return predicate()


def resolve_target_device() -> tuple[str, list[str]]:
    """枚举并验证真实摄像头，返回 (目标设备名, 全部已验证设备名)。

    走与 MainWindow _ctor 相同的 camera.enumerator.scan_cameras 路径
    （含 PyAV 真实拉流 + 亮度验证），失败时给出完整设备清单便于诊断。
    """
    from camera.enumerator import scan_cameras

    infos = scan_cameras()
    names = [info.name for info in infos]
    requested = os.environ.get("VDP_E2E_DEVICE", "").strip()
    if requested:
        if requested not in names:
            raise RuntimeError(
                f"VDP_E2E_DEVICE={requested!r} 不在已验证设备列表中: {names}"
            )
        return requested, names
    if not names:
        raise RuntimeError("scan_cameras() 未验证到任何可用摄像头（0 个设备）")
    return names[0], names


def resolve_target_devices() -> tuple[list[str], list[str]]:
    """解析 VDP_E2E_DEVICES（逗号分隔），保持单设备变量兼容。"""
    from camera.enumerator import scan_cameras

    names = [info.name for info in scan_cameras()]
    raw = os.environ.get("VDP_E2E_DEVICES", "").strip()
    if not raw:
        requested_single = os.environ.get("VDP_E2E_DEVICE", "").strip()
        if requested_single:
            if requested_single not in names:
                raise RuntimeError(
                    f"VDP_E2E_DEVICE={requested_single!r} 不在已验证设备列表中: {names}"
                )
            return [requested_single], names
        if not names:
            raise RuntimeError("scan_cameras() 未验证到任何可用摄像头（0 个设备）")
        return [names[0]], names
    requested = [item.strip() for item in raw.split(",") if item.strip()]
    if not 1 <= len(requested) <= 4:
        raise RuntimeError("VDP_E2E_DEVICES 必须包含 1..4 个设备名")
    if len(set(requested)) != len(requested):
        raise RuntimeError(f"VDP_E2E_DEVICES 不得重复: {requested}")
    missing = [name for name in requested if name not in names]
    if missing:
        raise RuntimeError(f"设备不在已验证列表 {names} 中: {missing}")
    return requested, names


# ---------------------------------------------------------------------------
# QSettings 隔离：加载项固定为验收所需默认值，所有 save_* 打桩 no-op
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class E2ESettings:
    """一次 E2E 运行的设置覆盖（全部只影响本进程内存，不写用户配置）。"""

    recording_dir: Path
    pipeline_enabled: bool
    model_path: str
    required_label: str = "person"


def patch_settings_dialog(monkeypatch, settings: E2ESettings) -> None:
    """把 SettingsDialog 的加载项固定为 E2E 默认值、所有保存项打桩为 no-op。

    加载项覆盖原则：只固定与验收确定性/用户文件安全相关的键（输出目录、
    Pipeline 开关、模型、stride、各检测特性开关），其余读取项保持真实
    实现（只读，无副作用）。save_* 全量打桩，杜绝 QSettings 写用户配置。
    """
    from gui.settings_dialog import SettingsDialog

    overrides = {
        "load_output_dir": lambda: str(settings.recording_dir),
        "load_pipeline_enabled": lambda: settings.pipeline_enabled,
        "load_ai_model_path": lambda: settings.model_path,
        "load_ai_conf": lambda: 0.25,
        "load_ai_stride": lambda: 1,
        "load_ai_person_enabled": lambda: True,
        "load_ai_skeleton_enabled": lambda: False,
        "load_ai_depth_enabled": lambda: False,
        "load_ai_gesture_mode": lambda: "off",
        "load_ai_rectangle_enabled": lambda: False,
        "load_ai_head_classifier_enabled": lambda: False,
    }
    for name, fn in overrides.items():
        if hasattr(SettingsDialog, name):
            monkeypatch.setattr(SettingsDialog, name, staticmethod(fn))

    blocked_saves = [
        name
        for name in dir(SettingsDialog)
        if name.startswith("save_") and callable(getattr(SettingsDialog, name, None))
    ]
    for name in blocked_saves:
        monkeypatch.setattr(SettingsDialog, name, staticmethod(lambda *a, **k: None))


# ---------------------------------------------------------------------------
# E2E 场景运行器：真实 MainWindow 全链路
# ---------------------------------------------------------------------------

SLOT_ID = 0


def snapshot_targets(target_manager) -> list[dict]:
    """TargetManager 终态的可比快照（剔除 last_seen 等时钟字段）。"""
    snap = []
    for target in target_manager.get_all_targets():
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


def _json_safe(value):
    """把信号参数等任意对象转成可 JSON 序列化结构（未知对象退化为 repr）。"""
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_json_safe(item) for item in value]
    return repr(value)


def _capture_provenance(report, model_path: str) -> None:
    """在场景开始时固定 git 状态与模型内容身份（读取失败即抛错，不静默降级）。"""
    report.git = git_info()
    report.model_provenance = (
        model_file_provenance(model_path) if model_path else None
    )


@dataclass
class E2EReport:
    """一次 E2E 运行的可诊断结果汇总。"""

    mode: str
    device_name: str = ""
    frames_to_cell: int = 0
    cell_frame_size: tuple[int, int] = (0, 0)
    detection_ready_count: int = 0
    cell_detection_updates: int = 0
    labels_seen: set[str] = field(default_factory=set)
    infer_errors: list[tuple] = field(default_factory=list)
    pipeline_fallback_count: int = 0
    camera_errors: list[tuple] = field(default_factory=list)
    targets: list[dict] = field(default_factory=list)
    recorded_file: str | None = None
    recorded_frame_count: int = 0
    record_start_error: str | None = None
    recorder_stop_error: str | None = None
    elapsed_s: float = 0.0
    semantic_verified: bool = False
    semantic_details: dict = field(default_factory=dict)
    started_at_utc: str = ""
    finished_at_utc: str = ""
    git: dict = field(default_factory=dict)
    model_provenance: dict | None = None

    def to_dict(self) -> dict:
        """无损 JSON 快照（含 verdict 所需的 device/provenance/UTC 时间字段）。

        semantic_enforced 直接来自 semantic_details（由 e2e_require_detection()
        决定）；VDP_E2E_REQUIRE_DETECTION=0 的放宽运行只会得到 false/false，
        绝不会把放宽写成 semantic_verified=True。
        """
        return {
            "mode": self.mode,
            "pipeline_enabled": self.mode == "pipeline",
            "device_name": self.device_name,
            "device": {"names": [self.device_name], "slot_count": 1},
            "frames_to_cell": self.frames_to_cell,
            "cell_frame_size": list(self.cell_frame_size),
            "detection_ready_count": self.detection_ready_count,
            "cell_detection_updates": self.cell_detection_updates,
            "labels_seen": sorted(self.labels_seen),
            "infer_errors": _json_safe(self.infer_errors),
            "pipeline_fallback_count": self.pipeline_fallback_count,
            "camera_errors": _json_safe(self.camera_errors),
            "targets": _json_safe(self.targets),
            "recorded_file": self.recorded_file,
            "recorded_frame_count": self.recorded_frame_count,
            "record_start_error": self.record_start_error,
            "recorder_stop_error": self.recorder_stop_error,
            "elapsed_s": self.elapsed_s,
            "semantic_verified": self.semantic_verified,
            "semantic_details": _json_safe(self.semantic_details),
            "semantic_enforced": bool(
                self.semantic_details.get("semantic_enforced", False)
            ),
            "git": self.git,
            "model_provenance": self.model_provenance,
            "started_at_utc": self.started_at_utc,
            "finished_at_utc": self.finished_at_utc,
        }

    def summary(self) -> str:
        return (
            f"mode={self.mode} device={self.device_name!r} "
            f"frames_to_cell={self.frames_to_cell} "
            f"detection_ready={self.detection_ready_count} "
            f"cell_det_updates={self.cell_detection_updates} "
            f"labels={sorted(self.labels_seen)} "
            f"targets={len(self.targets)} "
            f"recorded={self.recorded_file}({self.recorded_frame_count}f) "
            f"record_start_error={self.record_start_error} "
            f"recorder_stop_error={self.recorder_stop_error} "
            f"pipeline_fallbacks={self.pipeline_fallback_count} "
            f"semantic_verified={self.semantic_verified} "
            f"infer_errors={self.infer_errors} camera_errors={self.camera_errors} "
            f"elapsed={self.elapsed_s:.1f}s"
        )


@dataclass
class MultiE2EReport:
    mode: str
    device_names: list[str]
    slots: dict[int, E2EReport] = field(default_factory=dict)
    infer_errors: list[tuple] = field(default_factory=list)
    camera_errors: list[tuple] = field(default_factory=list)
    pipeline_fallback_count: int = 0
    elapsed_s: float = 0.0
    started_at_utc: str = ""
    finished_at_utc: str = ""
    git: dict = field(default_factory=dict)
    model_provenance: dict | None = None

    @property
    def semantic_enforced(self) -> bool:
        """所有 slot 均强制语义验收才为真（任一放宽即为 False）。"""
        return bool(self.slots) and all(
            bool(report.semantic_details.get("semantic_enforced", False))
            for report in self.slots.values()
        )

    @property
    def semantic_verified(self) -> bool:
        return bool(self.slots) and all(
            report.semantic_verified for report in self.slots.values()
        )

    def to_dict(self) -> dict:
        """无损 JSON 快照：聚合字段（verdict 读取）+ 每 slot 完整明细。"""
        slot_dicts = []
        for slot, report in sorted(self.slots.items()):
            entry = report.to_dict()
            entry["slot"] = slot
            slot_dicts.append(entry)
        return {
            "mode": self.mode,
            "pipeline_enabled": self.mode == "pipeline",
            "device_names": list(self.device_names),
            "device": {
                "names": list(self.device_names),
                "slot_count": len(self.device_names),
            },
            "frames_to_cell": sum(r.frames_to_cell for r in self.slots.values()),
            "detection_ready_count": sum(
                r.detection_ready_count for r in self.slots.values()
            ),
            "cell_detection_updates": sum(
                r.cell_detection_updates for r in self.slots.values()
            ),
            "labels_seen": sorted(
                {label for r in self.slots.values() for label in r.labels_seen}
            ),
            "infer_errors": _json_safe(self.infer_errors),
            "camera_errors": _json_safe(self.camera_errors),
            "pipeline_fallback_count": self.pipeline_fallback_count,
            "elapsed_s": self.elapsed_s,
            "semantic_enforced": self.semantic_enforced,
            "semantic_verified": self.semantic_verified,
            "git": self.git,
            "model_provenance": self.model_provenance,
            "started_at_utc": self.started_at_utc,
            "finished_at_utc": self.finished_at_utc,
            "slots": slot_dicts,
        }

    def summary(self) -> str:
        return (
            f"mode={self.mode} devices={self.device_names} "
            f"fallbacks={self.pipeline_fallback_count} "
            f"infer_errors={self.infer_errors} camera_errors={self.camera_errors} "
            + " | ".join(
                f"slot{slot}[{report.summary()}]"
                for slot, report in sorted(self.slots.items())
            )
        )


def evaluate_semantic(
    detections: list[dict],
    cell_detections: list[dict],
    targets: list[dict],
    required_label: str,
) -> dict:
    """A2 语义：标签 + 合法框 + 多帧 track + Target/Cell 同一身份。"""
    required = [d for d in detections if d.get("label") == required_label]
    real = [d for d in required if not d.get("predicted_only")]

    def valid_bbox(det: dict) -> bool:
        try:
            x1, y1, x2, y2 = (
                float(det[key]) for key in ("x1", "y1", "x2", "y2")
            )
        except (KeyError, TypeError, ValueError):
            return False
        values = (x1, y1, x2, y2)
        return (
            all(value == value and abs(value) != float("inf") for value in values)
            and 0.0 <= x1 < x2 <= 1.0
            and 0.0 <= y1 < y2 <= 1.0
        )

    track_counts: dict[int, int] = {}
    for det in real:
        track_id = det.get("track_id")
        if isinstance(track_id, int) and track_id >= 0:
            track_counts[track_id] = track_counts.get(track_id, 0) + 1
    stable_ids = {track_id for track_id, count in track_counts.items() if count >= 2}
    target_ids = {row.get("track_id") for row in targets}
    cell_ids = {
        det.get("track_id")
        for det in cell_detections
        if det.get("label") == required_label
    }
    bbox_ok = bool(real) and all(valid_bbox(det) for det in real)
    target_ok = bool(stable_ids & target_ids)
    cell_ok = bool(stable_ids & cell_ids)
    observed = bool(real and bbox_ok and track_counts)
    return {
        "required_label": required_label,
        "required_detections": len(required),
        "real_detections": len(real),
        "predicted_excluded_count": len(required) - len(real),
        "bbox_valid": bbox_ok,
        "stable_track_ids": sorted(stable_ids),
        "target_track_ids": sorted(target_ids & stable_ids),
        "cell_track_ids": sorted(cell_ids & stable_ids),
        "target_verified": target_ok,
        "cell_verified": cell_ok,
        "semantic_observed": observed,
        "semantic_pass": bool(observed and stable_ids and target_ok and cell_ok),
    }


def _require(condition: bool, message: str, logs: ListLogHandler) -> None:
    """带日志尾部诊断的断言。"""
    assert condition, f"{message}\n--- 日志尾部 ---\n{logs.tail()}"


def run_e2e_scenario(
    qapp,
    monkeypatch,
    *,
    settings: E2ESettings,
    device_name: str,
    enable_ai: bool,
    enable_recording: bool,
    min_frames: int = 10,
    min_detections: int = 3,
    timeout_s: float = 60.0,
) -> E2EReport:
    """跑一遍完整真实链路并返回诊断报告。

    链路（全部真实生产代码，零 mock）：
        MainWindow 构造（scan_cameras + InferWorker 线程启动 + 真实模型加载）
        → combo.setCurrentIndex 触发 currentIndexChanged → _on_camera_selected
        → CameraCapture.start_camera → SingleCameraWorker(dshow) 采帧
        → frame_ready → CameraCell.update_frame（显示）
        → [enable_ai] _ai_toggle.setChecked → _on_ai_toggled → frame_ready 直连
          submit_frame → InferWorker run（Legacy 或 Pipeline）→ detection_ready
          → CameraCell.update_detections（叠加显示）
        → [enable_recording] _record_btn.click ×2 → VideoRecorder 启停 + mp4 落盘
        → combo 复位"未分配"→ 摄像头断开
        → 最终诊断快照（零 infer 错误、Pipeline 零 Legacy 回退且开关
          保持开启，防"实际回退 Legacy 却通过 parity"假阳性）
        → window.close() → closeEvent 全子系统收口

    清理断言（finally 中执行，失败即测试失败）：
        InferWorker QThread 退出、CameraCapture 无残留 worker、
        VideoRecorder 无残留录制线程。
    """
    from gui.camera_cell import CameraCell
    from gui.main_window import MainWindow

    mode = "pipeline" if settings.pipeline_enabled else "legacy"
    report = E2EReport(mode=mode, device_name=device_name)
    logs = ListLogHandler()
    logging.getLogger().addHandler(logs)
    start = time.monotonic()
    report.started_at_utc = utc_now_iso()
    _capture_provenance(report, settings.model_path)

    patch_settings_dialog(monkeypatch, settings)

    window: MainWindow | None = None
    try:
        # 1. 构造主窗口：真实模型加载 + InferWorker 线程启动 + 设备枚举。
        window = MainWindow()
        window.show()
        _require(window._infer_worker.isRunning(), "InferWorker 线程未在构造后运行", logs)

        # 2. 通过真实下拉框信号选择摄像头（combo.currentIndexChanged 路径）。
        combo = window._combos[SLOT_ID]
        idx = combo.findData(device_name)
        _require(idx >= 0, f"设备 {device_name!r} 不在 slot {SLOT_ID} 下拉列表", logs)
        combo.setCurrentIndex(idx)
        QCoreApplication.processEvents()

        camera_worker = window._camera_capture.get_worker(SLOT_ID)
        _require(camera_worker is not None, "CameraCapture 未为 slot 创建 worker", logs)
        _require(
            wait_until(lambda: camera_worker.isRunning(), 10.0),
            "SingleCameraWorker 线程 10s 内未进入运行", logs,
        )

        frame_spy = SignalSpy()
        camera_worker.frame_ready.connect(frame_spy)
        cam_error_spy = SignalSpy()
        camera_worker.error_occurred.connect(cam_error_spy)

        # InferWorker 诊断 spy：挂在任何运行阶段之前，且错误/回退快照
        # 延迟到所有阶段结束后再取（见步骤 7），避免漏记后续错误。
        infer_error_spy = SignalSpy()
        window._infer_worker.error_occurred.connect(infer_error_spy)
        fallback_spy = SignalSpy()
        window._infer_worker.pipeline_fallback_occurred.connect(fallback_spy)

        cell = window._cells[SLOT_ID]
        _require(
            wait_until(
                lambda: frame_spy.count >= min_frames and cell._current_frame is not None,
                timeout_s,
            ),
            f"摄像头 {timeout_s:.0f}s 内未送达 {min_frames} 帧到 CameraCell", logs,
        )
        report.frames_to_cell = frame_spy.count
        report.cell_frame_size = (cell._current_frame.width(), cell._current_frame.height())
        _require(report.cell_frame_size[0] > 0, "CameraCell 未持有可显示 QImage", logs)

        # 3. [可选] 启用 AI：走真实 toggled 信号 → 信号槽直连 submit_frame。
        if enable_ai:
            detect_spy = SignalSpy()
            window._infer_worker.detection_ready.connect(detect_spy)

            cell_det_calls: list[list[dict]] = []
            real_update_detections = CameraCell.update_detections

            def _spy_update_detections(self, slot_id, detections):
                if slot_id == SLOT_ID:
                    cell_det_calls.append([dict(det) for det in detections])
                return real_update_detections(self, slot_id, detections)

            monkeypatch.setattr(
                CameraCell, "update_detections", _spy_update_detections
            )

            window._ai_toggle.setChecked(True)
            QCoreApplication.processEvents()
            _require(window._is_ai_enabled, "AI 开关未生效", logs)

            _require(
                wait_until(lambda: detect_spy.count >= min_detections, timeout_s),
                f"AI 启用后 {timeout_s:.0f}s 内 detection_ready 未达 {min_detections} 次"
                f"（模型冷启动可能较慢，可调大 VDP_E2E_TIMEOUT_S）",
                logs,
            )
            # 额外有界采样窗口：凑满 min_detections+12 次 emission 或
            # 任一 emission 携带真实检出标签即提前结束，避免刚凑够
            # min_detections 就停导致空画面误判。
            wait_until(
                lambda: detect_spy.count >= min_detections + 12
                or any(
                    det.get("label")
                    for (_s, dets) in detect_spy.calls
                    for det in dets
                ),
                min(timeout_s, 15.0),
            )
            report.detection_ready_count = detect_spy.count
            report.cell_detection_updates = len(cell_det_calls)
            report.labels_seen = {
                det.get("label")
                for (_slot, detections) in detect_spy.calls
                for det in detections
                if det.get("label")
            }

        # 4. [可选] 录像启停：真实 clicked 信号 → VideoRecorder（输出重定向 tmp）。
        if enable_recording:
            recorder = window._video_recorder
            before = set(settings.recording_dir.glob("*.mp4"))
            frames_before = frame_spy.count

            # 真实按钮 → clicked → _on_record_toggled：覆盖 Qt 派发、
            # CameraCell 录制动画状态与 VideoRecorder 启动的完整路径。
            window._record_btn.click()
            QCoreApplication.processEvents()
            _require(window._is_recording, "录制开关未生效", logs)
            _require(
                wait_until(lambda: recorder.is_recording(SLOT_ID), 10.0),
                "VideoRecorder 10s 内未进入录制态", logs,
            )
            _require(
                wait_until(lambda: frame_spy.count >= frames_before + min_frames, timeout_s),
                f"录制期间 {timeout_s:.0f}s 内未推入 {min_frames} 帧", logs,
            )

            # 停止同样走真实按钮路径；stop_all 等待编码 flush 与容器关闭。
            window._record_btn.click()
            QCoreApplication.processEvents()
            _require(
                wait_until(lambda: not recorder.is_recording(SLOT_ID), 10.0),
                "VideoRecorder 10s 内未退出录制态（录制线程可能卡住）", logs,
            )

            new_files = sorted(set(settings.recording_dir.glob("*.mp4")) - before)
            _require(len(new_files) == 1, f"录制应恰好产出 1 个 mp4，实际: {new_files}", logs)
            recorded = new_files[0]
            _require(recorded.stat().st_size > 0, f"录像文件为空: {recorded}", logs)

            # 真实可解码校验：PyAV 重新打开产物，轮询（容器 finalize 在线程
            # 池内异步完成）直到至少解出 1 帧。
            import av

            decoded = 0
            decode_deadline = time.monotonic() + 10.0
            while time.monotonic() < decode_deadline and decoded < 1:
                try:
                    container = av.open(str(recorded))
                    try:
                        for _frame in container.decode(container.streams.video[0]):
                            decoded += 1
                            break
                    finally:
                        container.close()
                except Exception:
                    time.sleep(0.2)
            _require(decoded >= 1, f"录像文件无法解码出任何帧: {recorded}", logs)
            report.recorded_file = str(recorded)
            report.recorded_frame_count = decoded

        # 5. 断开摄像头：combo 复位"未分配"（真实信号路径）。
        combo.setCurrentIndex(0)
        QCoreApplication.processEvents()
        _require(
            wait_until(
                lambda: (window._camera_capture.get_worker(SLOT_ID) is None)
                or (not camera_worker.isRunning()),
                10.0,
            ),
            "摄像头断开后 worker 10s 内未停止", logs,
        )
        report.camera_errors = list(cam_error_spy.calls)

        # 6. TargetManager 终态快照（断开 + 短暂事件处理后取，双模式可比）。
        wait_until(lambda: False, 0.5)  # 有界 settle：驱动事件循环 0.5s
        report.targets = snapshot_targets(window._infer_worker.target_manager)
        if enable_ai:
            report.semantic_details = evaluate_semantic(
                [
                    dict(det)
                    for (_slot, detections) in detect_spy.calls
                    for det in detections
                ],
                [det for detections in cell_det_calls for det in detections],
                report.targets,
                settings.required_label,
            )
            report.semantic_details["semantic_enforced"] = e2e_require_detection()
            report.semantic_verified = (
                report.semantic_details["semantic_pass"] and e2e_require_detection()
            )
            if e2e_require_detection():
                _require(
                    report.semantic_verified,
                    "A2 真实语义未通过（required label/bbox/stable track/Target/Cell）: "
                    f"{report.semantic_details} | {report.summary()}",
                    logs,
                )

        # 7. 最终诊断快照：必须在采集/AI/录像/断开全部阶段结束之后才记录，
        #    否则后续阶段的 error_occurred / fallback 会漏记导致假阳性。
        report.infer_errors = list(infer_error_spy.calls)
        report.pipeline_fallback_count = fallback_spy.count

        # Pipeline 模式防假阳性：parity 的前提是 Pipeline 真实跑完——
        # 必须零 Legacy 回退（信号与内部计数双证），且收口前开关仍开启；
        # 否则实际按 Legacy 处理却通过 Pipeline parity 即假阳性。
        if settings.pipeline_enabled:
            _require(
                fallback_spy.count == 0,
                f"Pipeline 模式发生 Legacy 回退: {list(fallback_spy.calls)} | {report.summary()}",
                logs,
            )
            _require(
                getattr(window._infer_worker, "_pipeline_fallback_count", 0) == 0,
                "Pipeline 模式内部回退计数非零（实际曾回退 Legacy） | "
                f"{report.summary()}",
                logs,
            )
            _require(
                window._infer_worker._pipeline_enabled is True,
                "Pipeline 开关运行中被关闭（parity 前提已失效） | " f"{report.summary()}",
                logs,
            )

        _require(
            not report.camera_errors,
            f"SingleCameraWorker 上报错误: {report.camera_errors}", logs,
        )
        if enable_ai:
            _require(
                not report.infer_errors,
                f"InferWorker 上报错误: {report.infer_errors}", logs,
            )

    finally:
        # 7. 收口：closeEvent 停止 recorder / camera / infer / depth 全子系统。
        if window is not None:
            window.close()
            QCoreApplication.processEvents()
            _require(
                not window._infer_worker.isRunning(),
                "closeEvent 后 InferWorker QThread 仍在运行", logs,
            )
            _require(
                window._camera_capture.get_all_workers() == [],
                f"closeEvent 后 CameraCapture 残留 worker: {window._camera_capture.get_all_workers()}",
                logs,
            )
            _require(
                not window._video_recorder._recorders,
                f"closeEvent 后 VideoRecorder 残留录制: {list(window._video_recorder._recorders)}",
                logs,
            )
            window.deleteLater()
            QCoreApplication.processEvents()
        logging.getLogger().removeHandler(logs)

    report.elapsed_s = time.monotonic() - start
    report.finished_at_utc = utc_now_iso()
    return report


def run_multi_e2e_scenario(
    qapp,
    monkeypatch,
    *,
    settings: E2ESettings,
    device_names: list[str],
    min_frames: int = 5,
    min_detections: int = 3,
    timeout_s: float = 60.0,
) -> MultiE2EReport:
    """同一 MainWindow/InferWorker 的 2..4 路真实并发验收。"""
    if not 2 <= len(device_names) <= 4:
        raise ValueError("多路验收需要 2..4 个设备")
    from gui.camera_cell import CameraCell
    from gui.main_window import MainWindow

    mode = "pipeline" if settings.pipeline_enabled else "legacy"
    report = MultiE2EReport(mode=mode, device_names=list(device_names))
    for slot, name in enumerate(device_names):
        report.slots[slot] = E2EReport(mode=mode, device_name=name)
    logs = ListLogHandler()
    logging.getLogger().addHandler(logs)
    start = time.monotonic()
    report.started_at_utc = utc_now_iso()
    _capture_provenance(report, settings.model_path)
    patch_settings_dialog(monkeypatch, settings)
    window: MainWindow | None = None
    try:
        window = MainWindow()
        window.show()
        worker = window._infer_worker
        _require(worker.isRunning(), "InferWorker 未启动", logs)

        frame_spies: dict[int, SignalSpy] = {}
        camera_error_spies: dict[int, SignalSpy] = {}
        camera_workers: dict[int, object] = {}
        cell_det_calls: dict[int, list[list[dict]]] = {
            slot: [] for slot in range(len(device_names))
        }

        for slot, name in enumerate(device_names):
            combo = window._combos[slot]
            index = combo.findData(name)
            _require(index >= 0, f"slot{slot} 找不到设备 {name!r}", logs)
            combo.setCurrentIndex(index)
            QCoreApplication.processEvents()
            camera = window._camera_capture.get_worker(slot)
            _require(camera is not None, f"slot{slot} 未创建采集 worker", logs)
            camera_workers[slot] = camera
            _require(
                wait_until(lambda camera=camera: camera.isRunning(), 10.0),
                f"slot{slot} 采集线程未启动", logs,
            )
            frame_spies[slot] = SignalSpy()
            camera_error_spies[slot] = SignalSpy()
            camera.frame_ready.connect(frame_spies[slot])
            camera.error_occurred.connect(camera_error_spies[slot])

        for slot in range(len(device_names)):
            cell = window._cells[slot]
            _require(
                wait_until(
                    lambda slot=slot, cell=cell: (
                        frame_spies[slot].count >= min_frames
                        and cell._current_frame is not None
                    ),
                    timeout_s,
                ),
                f"slot{slot} 未收到真实帧/QImage", logs,
            )
            slot_report = report.slots[slot]
            slot_report.frames_to_cell = frame_spies[slot].count
            slot_report.cell_frame_size = (
                cell._current_frame.width(), cell._current_frame.height(),
            )

        infer_error_spy = SignalSpy()
        fallback_spy = SignalSpy()
        detect_spy = SignalSpy()
        worker.error_occurred.connect(infer_error_spy)
        worker.pipeline_fallback_occurred.connect(fallback_spy)
        worker.detection_ready.connect(detect_spy)

        real_update_detections = CameraCell.update_detections

        def _spy_update_detections(self, slot_id, detections):
            if slot_id in cell_det_calls:
                cell_det_calls[slot_id].append([dict(det) for det in detections])
            return real_update_detections(self, slot_id, detections)

        monkeypatch.setattr(CameraCell, "update_detections", _spy_update_detections)
        window._ai_toggle.setChecked(True)
        QCoreApplication.processEvents()
        _require(window._is_ai_enabled, "多路 AI 开关未生效", logs)

        def _slot_detection_count(slot: int) -> int:
            return sum(1 for source, _ in detect_spy.calls if source == slot)

        _require(
            wait_until(
                lambda: all(
                    _slot_detection_count(slot) >= min_detections
                    for slot in range(len(device_names))
                ),
                timeout_s,
            ),
            "多路 detection_ready 未在每 slot 达到次数要求: "
            + str({slot: _slot_detection_count(slot) for slot in range(len(device_names))}),
            logs,
        )
        wait_until(
            lambda: all(
                _slot_detection_count(slot) >= min_detections + 6
                or any(
                    det.get("label") == settings.required_label
                    for source, detections in detect_spy.calls
                    if source == slot
                    for det in detections
                )
                for slot in range(len(device_names))
            ),
            min(timeout_s, 15.0),
        )

        for slot in range(len(device_names)):
            slot_report = report.slots[slot]
            slot_report.detection_ready_count = _slot_detection_count(slot)
            slot_report.cell_detection_updates = len(cell_det_calls[slot])
            slot_report.labels_seen = {
                det.get("label")
                for source, detections in detect_spy.calls
                if source == slot
                for det in detections
                if det.get("label")
            }
            _require(
                slot_report.cell_detection_updates > 0,
                f"slot{slot} 检测未到达 CameraCell", logs,
            )

        for slot in range(len(device_names)):
            window._combos[slot].setCurrentIndex(0)
            QCoreApplication.processEvents()
        _require(
            wait_until(
                lambda: all(
                    not camera.isRunning() for camera in camera_workers.values()
                ),
                10.0,
            ),
            "多路摄像头断开后仍有 worker 运行", logs,
        )
        wait_until(lambda: False, 0.5)
        targets = snapshot_targets(worker.target_manager)
        for slot in range(len(device_names)):
            slot_report = report.slots[slot]
            slot_report.targets = [row for row in targets if row["slot_id"] == slot]
            detections = [
                dict(det)
                for source, items in detect_spy.calls
                if source == slot
                for det in items
            ]
            cell_detections = [
                det for items in cell_det_calls[slot] for det in items
            ]
            slot_report.semantic_details = evaluate_semantic(
                detections, cell_detections, slot_report.targets,
                settings.required_label,
            )
            slot_report.semantic_details["semantic_enforced"] = e2e_require_detection()
            slot_report.semantic_verified = (
                slot_report.semantic_details["semantic_pass"] and e2e_require_detection()
            )
            if e2e_require_detection():
                _require(
                    slot_report.semantic_verified,
                    f"slot{slot} A2 语义未通过: {slot_report.semantic_details}",
                    logs,
                )

        report.infer_errors = list(infer_error_spy.calls)
        report.pipeline_fallback_count = fallback_spy.count
        report.camera_errors = [
            call for spy in camera_error_spies.values() for call in spy.calls
        ]
        if settings.pipeline_enabled:
            _require(fallback_spy.count == 0, "多路 Pipeline 发生回退", logs)
            _require(worker._pipeline_fallback_count == 0, "多路 Pipeline 内部回退计数非零", logs)
            _require(worker._pipeline_enabled is True, "多路 Pipeline 运行中被关闭", logs)
        _require(not report.infer_errors, f"多路 InferWorker 错误: {report.infer_errors}", logs)
        _require(not report.camera_errors, f"多路摄像头错误: {report.camera_errors}", logs)
    finally:
        if window is not None:
            cleanup_errors: list[Exception] = []
            try:
                window.close()
                QCoreApplication.processEvents()
                _require(not window._infer_worker.isRunning(), "多路 InferWorker 未停止", logs)
                _require(
                    window._camera_capture.get_all_workers() == [],
                    "多路 CameraCapture 有残留 worker",
                    logs,
                )
                _require(
                    not window._video_recorder._recorders,
                    "多路 VideoRecorder 有残留录制",
                    logs,
                )
                window.deleteLater()
                QCoreApplication.processEvents()
            except Exception as exc:  # noqa: BLE001 - 清理异常不得掩盖原始失败
                cleanup_errors.append(exc)
            if cleanup_errors:
                if sys.exc_info()[0] is None:
                    raise AssertionError(f"多路清理失败: {cleanup_errors}")
                logging.error("多路清理也出现异常（保留原始异常）: %s", cleanup_errors)
        logging.getLogger().removeHandler(logs)
    report.elapsed_s = time.monotonic() - start
    report.finished_at_utc = utc_now_iso()
    # slot 明细与父报告共享同一次运行的 provenance/UTC 时间
    for slot_report in report.slots.values():
        slot_report.started_at_utc = report.started_at_utc
        slot_report.finished_at_utc = report.finished_at_utc
        slot_report.git = report.git
        slot_report.model_provenance = report.model_provenance
    return report



