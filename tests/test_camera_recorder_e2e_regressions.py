"""camera_cell 录制态切换 + VideoRecorder 启停的确定性回归测试（零摄像头依赖）。

回归对象（生产缺陷，曾由 tests/test_visioncore_real_camera_e2e.py 以 xfail 记录）：

[bug-A] gui/camera_cell.py::CameraCell.set_stream_state(recording=True) 调用
    QVariantAnimation 不存在的 isActive()（Qt6 应为 state()），开始/停止
    录制都会在状态同步时抛 AttributeError，Qt 槽内未处理即 qAbort 崩进程。
[bug-B] camera/recorder.py::_RecorderThread 由 VideoRecorder 线程池执行
    run()、Thread 本体从未 start()；stop() 内 join() 对未 start 的线程
    抛 RuntimeError，录像停止路径同样崩进程。

本模块全部用合成数据（QWidget 状态机 + numpy 纯色帧），不需要摄像头、
模型或 GUI 显示；Qt 走 offscreen 平台。
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pytest

from camera.recorder import VideoRecorder, _RecorderThread
from gui.camera_cell import CameraCell

pytest.importorskip("PyQt6.QtWidgets", reason="GUI 回归需要 PyQt6")


@pytest.fixture(scope="module")
def qapp():
    from PyQt6.QtWidgets import QApplication

    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    return app


@pytest.fixture()
def cell(qapp):
    widget = CameraCell(slot_id=0, label="regression")
    yield widget
    widget.set_stream_state(recording=False)
    widget._record_breathe_anim.stop()
    widget.deleteLater()
    # 让 deleteLater 真正生效，避免存活 widget 的持续动画干扰后续 GUI 测试。
    qapp.processEvents()


class TestBugARecordBreatheAnimation:
    """bug-A 回归：set_stream_state 录制分支不得再抛 AttributeError。"""

    def test_recording_toggle_starts_and_stops_animation(self, cell):
        from PyQt6.QtCore import QAbstractAnimation

        # 开始录制：旧实现在此抛 AttributeError: ''QVariantAnimation'' object
        # has no attribute ''isActive''。
        cell.set_stream_state(recording=True)
        assert cell._is_recording is True
        assert (
            cell._record_breathe_anim.state()
            == QAbstractAnimation.State.Running
        )

        # 重复设置 recording=True 不应重启动画（幂等，且覆盖
        # state() != Running 分支在动画已运行时的行为）。
        cell.set_stream_state(recording=True)
        assert (
            cell._record_breathe_anim.state()
            == QAbstractAnimation.State.Running
        )

        # 停止录制：动画停止、呼吸值复位。
        cell.set_stream_state(recording=False)
        assert cell._is_recording is False
        assert (
            cell._record_breathe_anim.state()
            == QAbstractAnimation.State.Stopped
        )
        assert cell._record_breathe == 0.0

    def test_recording_toggle_twice_full_cycle(self, cell):
        from PyQt6.QtCore import QAbstractAnimation

        # 完整双周期：开→关→开→关，每次都应静默通过（旧实现第一拍即崩）。
        for expected_recording in (True, False, True, False):
            cell.set_stream_state(recording=expected_recording)
            assert cell._is_recording is expected_recording

        assert (
            cell._record_breathe_anim.state()
            == QAbstractAnimation.State.Stopped
        )


class TestBugBRecorderStop:
    """bug-B 回归：池化执行的 RecorderThread stop() 不得抛 RuntimeError。"""

    def _push_frames(self, recorder: VideoRecorder, slot_id: int, n: int) -> None:
        frame = np.zeros((48, 64, 3), dtype=np.uint8)
        frame[:, :, 0] = 128  # 纯色帧即可驱动真实 H.264 编码
        for _ in range(n):
            recorder.push_frame(slot_id, frame.copy())

    def test_stop_record_flushes_and_produces_decodable_mp4(self, tmp_path):
        av = pytest.importorskip("av", reason="产物解码校验需要 PyAV")
        recorder = VideoRecorder(output_dir=tmp_path / "rec")
        slot_id = 0
        recorder.start_record(slot_id, width=64, height=48, fps=10)
        assert recorder.is_recording(slot_id) is True

        self._push_frames(recorder, slot_id, n=5)

        # 旧实现：run 由线程池执行、Thread 未 start()，此处 join() 抛
        # RuntimeError: cannot join thread before it is started。
        recorder.stop_record(slot_id)
        assert recorder.is_recording(slot_id) is False
        recorder.shutdown()

        mp4s = sorted((tmp_path / "rec").glob("*.mp4"))
        assert len(mp4s) == 1, f"应恰好产出 1 个 mp4，实际: {mp4s}"
        assert mp4s[0].stat().st_size > 0

        # 真实解码校验：flush 后的产物至少能解出 1 帧。
        container = av.open(str(mp4s[0]))
        try:
            decoded = sum(1 for _ in container.decode(video=0))
        finally:
            container.close()
        assert decoded >= 1, f"mp4 无可解码帧: {mp4s[0]}"

    def test_stop_all_and_double_stop_are_safe(self, tmp_path):
        recorder = VideoRecorder(output_dir=tmp_path / "rec2")
        for slot_id in (0, 1):
            recorder.start_record(slot_id, width=64, height=48, fps=10)
            self._push_frames(recorder, slot_id, n=2)

        recorder.stop_all()
        assert not recorder._recorders
        # 二次 stop_all 幂等，不再有任何 recorder 可操作。
        recorder.stop_all()

        # 同 slot 重录：start_record 会先 stop 旧 recorder（旧实现同样崩）。
        recorder.start_record(0, width=64, height=48, fps=10)
        self._push_frames(recorder, 0, n=2)
        recorder.stop_record(0)
        recorder.shutdown()

    def test_recorder_thread_done_event_marked_after_run(self, tmp_path):
        # 直接构造线程：先投 sentinel 再同步执行 run（与池化执行同一入口），
        # run 收口后 _done 必须置位，stop 不得抛 join 错误。
        thread = _RecorderThread(0, str(tmp_path / "t.mp4"), 64, 48, 10)
        thread._queue.put(thread._sentinel)
        thread.run()
        assert thread._done.is_set()
        thread.stop()  # _done 已置位 + ident is None：不得抛 join 错误

    def test_shutdown_waits_for_pool_and_stops_all(self, tmp_path):
        recorder = VideoRecorder(output_dir=tmp_path / "rec3")
        recorder.start_record(0, width=64, height=48, fps=10)
        self._push_frames(recorder, 0, n=2)
        recorder.shutdown()
        assert not recorder._recorders
