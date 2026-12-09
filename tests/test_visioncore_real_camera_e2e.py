"""真实硬件 E2E 验收入口：真实摄像头 → InferWorker（Legacy/Pipeline）→ detection_ready → MainWindow/CameraCell 显示。

与 ``tests/test_inferworker_real_frame_integration.py``（合成帧、无 GUI）不同，
本测试走**完全真实的生产链路**：DirectShow 摄像头采集（camera/capture.py
SingleCameraWorker）→ MainWindow 信号槽调度（gui/main_window.py，真实
combo/toggle/button 控件信号触发）→ InferWorker QThread（真实模型推理，
Legacy 与 Pipeline 双模式各跑一遍）→ detection_ready →
CameraCell 画面与检测叠加显示（gui/camera_cell.py），并可选覆盖
VideoRecorder 录像启停（产物仅写入 pytest tmp 目录并做真实解码校验）。

零 mock 承诺：测试中没有任何对生产代码的 monkeypatch 替身；唯一的
monkeypatch 是 (1) SettingsDialog 加载项固定为确定性默认值 + 所有 save_*
打桩 no-op（保护用户 QSettings 与录像目录），(2) 对 CameraCell.update_detections
的类级包装仅用于计数（内部仍调用真实实现）。摄像头、模型、推理、跟踪、
显示、录像全部真实。

默认跳过：未设置 ``VDP_E2E_CAMERA=1`` 时整个模块在 collection 期跳过
（import 轻量，不加载 torch/av/gui 链）。

=====================================================================
硬件运行方法（Windows + 本仓库 venv，需真实摄像头）：
---------------------------------------------------------------------
:: 1. 枚举确认设备（可选，测试自身也会枚举并报出清单）
venv\\Scripts\\python.exe -c "from camera.enumerator import scan_cameras; print([c.name for c in scan_cameras()])"

:: 2. 双模式 E2E（Legacy + Pipeline 对比）
set VDP_E2E_CAMERA=1
venv\\Scripts\\python.exe -m pytest tests/test_visioncore_real_camera_e2e.py -v -s

:: 3. 指定设备 / 模型 / 更长超时（模型 CPU 冷启动慢时）
set VDP_E2E_DEVICE=USB Camera
set VDP_E2E_MODEL=models\\yolo26s.pt
set VDP_E2E_TIMEOUT_S=120

:: 多设备（slot 0..3）与语义标签
set VDP_E2E_DEVICES=Camera A,Camera B
set VDP_E2E_REQUIRED_LABEL=person

:: 4. 跳过录像启停子用例
set VDP_E2E_RECORD=0

// 5. 画面无目标时放宽“必须检出”硬断言（默认要求检出真实目标）
set VDP_E2E_REQUIRE_DETECTION=0

// 6. 落盘机器可读 JSON artifact（verdict 见 benchmark/e2e_evidence.py）
set VDP_E2E_REPORT_DIR=benchmark\results\e2e
=====================================================================

环境变量契约（详见 tests/_visioncore_e2e_support.py 模块 docstring）。

剩余手工验收点（自动化未覆盖、需人眼确认）：
    - 叠加框位置与实际目标的视觉对齐（offscreen 平台只能验证数据到达
      CameraCell 与 QImage/检测缓存更新，不能验证像素级绘制观感）；
    - 真实窗口模式下主题/动画/布局观感；
    - 多摄像头并发需要 VDP_E2E_DEVICES 至少两个已验证设备，缺设备时明确跳过；
    - 设置 VDP_E2E_REQUIRE_DETECTION=0 时只证明真实帧/推理链到达，
      不证明画面中真实目标的识别语义；需有目标画面另行复验。
"""
from __future__ import annotations

import os
import sys
import time
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pytest

# 模块级 import 必须保持轻量（support 模块不加载 torch/av/gui 链）。
from tests._visioncore_e2e_support import (
    E2ESettings,
    e2e_enabled,
    e2e_model_path,
    e2e_record_enabled,
    e2e_report_dir,
    e2e_require_detection,
    e2e_required_label,
    e2e_timeout_s,
    resolve_target_device,
    resolve_target_devices,
    run_e2e_scenario,
    run_multi_e2e_scenario,
    write_e2e_evidence,
)

if not e2e_enabled():
    pytest.skip(
        "真实摄像头 E2E：设置 VDP_E2E_CAMERA=1 并连接摄像头后运行"
        "（见文件头 docstring 的硬件运行方法）",
        allow_module_level=True,
    )

if sys.platform != "win32":
    pytest.skip(
        "真实摄像头 E2E 仅支持 Windows（DirectShow/PyAV dshow 采集）",
        allow_module_level=True,
    )


@pytest.fixture(scope="module")
def qapp():
    from PyQt6.QtWidgets import QApplication

    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    return app


@pytest.fixture(scope="module")
def target_device():
    """解析目标摄像头（模块级一次枚举；失败给出完整设备清单）。"""
    try:
        device_name, all_names = resolve_target_device()
    except RuntimeError as err:
        pytest.fail(f"摄像头解析失败: {err}")
    return device_name, all_names


@pytest.fixture(scope="module")
def target_devices():
    try:
        return resolve_target_devices()
    except RuntimeError as err:
        pytest.fail(f"多摄像头解析失败: {err}")


def _make_settings(tmp_path, *, pipeline_enabled: bool) -> E2ESettings:
    rec_dir = tmp_path / ("rec_pipeline" if pipeline_enabled else "rec_legacy")
    rec_dir.mkdir(parents=True, exist_ok=True)
    return E2ESettings(
        recording_dir=rec_dir,
        pipeline_enabled=pipeline_enabled,
        model_path=e2e_model_path(),
        required_label=e2e_required_label(),
    )


def test_real_camera_mainwindow_e2e_legacy_pipeline_parity(
    qapp, target_device, tmp_path, monkeypatch
):
    """真实摄像头全链路 E2E：Legacy 与 Pipeline 双模式对拍。

    每模式独立构造 MainWindow 完整跑一遍（采集 → 显示 → AI 推理 →
    detection_ready → 检测叠加 → 断开 → closeEvent 收口），然后跨模式对比：

    - 双模式摄像头帧均真实到达 CameraCell 并持有可显示 QImage；
    - 双模式 detection_ready 均真实发出且 CameraCell.update_detections
      均被真实调用（叠加显示数据到达）；
    - 双模式 required label 检出状态一致（非 required 的偶发标签不用于对拍）；
    - TargetManager 终态结构可比（schema 一致、是否持有目标一致；
      track_id 依赖真实画面时序，跨独立运行不做逐字段相等断言——
      逐帧精确 parity 已由 test_inferworker_real_frame_integration.py
      在合成帧下覆盖）；
    - 检测帧数差异在容差内（真实硬件定时抖动，容差 50%）；
    - 双模式均零 InferWorker / 摄像头错误。
    """
    device_name, all_names = target_device
    timeout = e2e_timeout_s()

    reports = {}
    for pipeline_enabled in (False, True):
        reports[pipeline_enabled] = run_e2e_scenario(
            qapp,
            monkeypatch,
            settings=_make_settings(tmp_path, pipeline_enabled=pipeline_enabled),
            device_name=device_name,
            enable_ai=True,
            enable_recording=False,
            min_frames=10,
            min_detections=3,
            timeout_s=timeout,
        )

    legacy = reports[False]
    pipeline = reports[True]
    header = (
        f"device={device_name!r} all_devices={all_names} | "
        f"legacy[{legacy.summary()}] | pipeline[{pipeline.summary()}]"
    )

    # 单模式结论由 run_e2e_scenario 内部断言保证（帧到达、检测到达、零错误、
    # 资源收口）；此处聚焦跨模式 parity。
    assert legacy.detection_ready_count > 0, f"Legacy 无检测输出 | {header}"
    assert pipeline.detection_ready_count > 0, f"Pipeline 无检测输出 | {header}"
    assert legacy.cell_detection_updates > 0, f"Legacy 检测未到达 CameraCell | {header}"
    assert pipeline.cell_detection_updates > 0, f"Pipeline 检测未到达 CameraCell | {header}"

    # 真实硬件采样时序不同，非 required 的偶发标签（如 tie）不得造成
    # 假回归；语义一致性由下方 required label + stable track 专项保证。
    required_label = e2e_required_label()
    assert (required_label in legacy.labels_seen) == (
        required_label in pipeline.labels_seen
    ), f"双模式 required label={required_label!r} 检出状态不一致 | {header}"

    assert bool(legacy.targets) == bool(pipeline.targets), (
        f"双模式 TargetManager 持有目标状态不一致 | {header}"
    )
    if legacy.targets or pipeline.targets:
        legacy_keys = {key for row in legacy.targets for key in row}
        pipeline_keys = {key for row in pipeline.targets for key in row}
        assert legacy_keys == pipeline_keys, (
            f"双模式 TargetManager 快照 schema 不一致: {legacy_keys} vs {pipeline_keys} | {header}"
        )
        assert legacy_keys == {"target_id", "state", "slot_id", "track_id", "label", "source"}, (
            f"TargetManager 快照字段集异常: {legacy_keys} | {header}"
        )

    if e2e_require_detection():
        assert legacy.semantic_verified, f"Legacy A2 语义未通过 | {header}"
        assert pipeline.semantic_verified, f"Pipeline A2 语义未通过 | {header}"

    det_diff = abs(legacy.detection_ready_count - pipeline.detection_ready_count)
    det_tol = max(5, 0.5 * max(legacy.detection_ready_count, pipeline.detection_ready_count))
    assert det_diff <= det_tol, (
        f"双模式检测帧数差异超容差: diff={det_diff} tol={det_tol} | {header}"
    )

    # 全部断言通过后才落盘证据 artifact（VDP_E2E_REPORT_DIR 默认空 = 不写）。
    out_dir = e2e_report_dir()
    if out_dir is not None:
        evidence_path = write_e2e_evidence("single", [legacy, pipeline], out_dir)
        print(f"E2E JSON artifact: {evidence_path}")


def test_real_camera_recording_start_stop(
    qapp, target_device, tmp_path, monkeypatch
):
    """真实摄像头录像启停 E2E（输出重定向 pytest tmp，零用户文件接触）。

    真实 _record_btn.clicked → VideoRecorder.start_record（H.264 mux）
    → 采帧推流 → 再次 clicked → stop_all（线程 join、容器 finalize）
    → 断言产物恰好 1 个非空 mp4 且可被 PyAV 真实解码。
    AI 保持关闭以隔离录像链路（AI 链路已由 parity 用例覆盖）。
    """
    if not e2e_record_enabled():
        pytest.skip("VDP_E2E_RECORD=0：跳过录像启停子用例")

    device_name, all_names = target_device
    settings = _make_settings(tmp_path / "record_case", pipeline_enabled=False)
    settings.recording_dir.mkdir(parents=True, exist_ok=True)

    report = run_e2e_scenario(
        qapp,
        monkeypatch,
        settings=settings,
        device_name=device_name,
        enable_ai=False,
        enable_recording=True,
        min_frames=10,
        timeout_s=e2e_timeout_s(),
    )

    header = f"device={device_name!r} all_devices={all_names} | {report.summary()}"
    assert report.recorded_file is not None, f"未产出录像文件 | {header}"
    assert report.recorded_frame_count >= 1, f"录像无可解码帧 | {header}"
    # 产物必须落在 pytest tmp 目录内（绝不写用户录像目录）。
    assert str(settings.recording_dir) in report.recorded_file, header
    assert report.record_start_error is None, header
    assert report.recorder_stop_error is None, header


def test_real_camera_multi_slot_legacy_pipeline(
    qapp, target_devices, tmp_path, monkeypatch
):
    """同一 MainWindow/InferWorker 的 2..4 路真实并发与逐 slot 语义。"""
    device_names, all_names = target_devices
    if len(device_names) < 2:
        pytest.skip(
            "多路真实验收需要 VDP_E2E_DEVICES 指定至少 2 个已验证摄像头；"
            f"当前仅 {device_names}（已验证列表 {all_names}）"
        )

    reports = {}
    for pipeline_enabled in (False, True):
        reports[pipeline_enabled] = run_multi_e2e_scenario(
            qapp,
            monkeypatch,
            settings=_make_settings(tmp_path, pipeline_enabled=pipeline_enabled),
            device_names=device_names,
            timeout_s=e2e_timeout_s(),
        )

    legacy, pipeline = reports[False], reports[True]
    header = f"legacy[{legacy.summary()}] | pipeline[{pipeline.summary()}]"
    for slot in range(len(device_names)):
        left, right = legacy.slots[slot], pipeline.slots[slot]
        assert left.frames_to_cell > 0 and right.frames_to_cell > 0, header
        assert left.detection_ready_count > 0 and right.detection_ready_count > 0, header
        assert left.cell_detection_updates > 0 and right.cell_detection_updates > 0, header
        required_label = e2e_required_label()
        assert (required_label in left.labels_seen) == (
            required_label in right.labels_seen
        ), f"slot{slot} required label={required_label!r} 不一致 | {header}"
        if e2e_require_detection():
            assert left.semantic_verified and right.semantic_verified, (
                f"slot{slot} A2 语义未通过 | {header}"
            )

    # 与 single 分开落盘（multi.json），互不覆盖。
    out_dir = e2e_report_dir()
    if out_dir is not None:
        evidence_path = write_e2e_evidence("multi", [legacy, pipeline], out_dir)
        print(f"E2E JSON artifact: {evidence_path}")

