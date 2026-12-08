"""camera_cell 录制态切换 + VideoRecorder 启停的确定性回归测试（零摄像头依赖）。

回归对象（生产缺陷，曾由 tests/test_visioncore_real_camera_e2e.py 以 xfail 记录）：

[bug-A] gui/camera_cell.py::CameraCell.set_stream_state(recording=True) 调用
    QVariantAnimation 不存在的 isActive()（Qt6 应为 state()），开始/停止
    录制都会在状态同步时抛 AttributeError，Qt 槽内未处理即 qAbort 崩进程。
[bug-B] camera/recorder.py::_RecorderThread 由 VideoRecorder 线程池执行
    run()、Thread 本体从未 start()；stop() 内 join() 对未 start 的线程
    抛 RuntimeError，录像停止路径同样崩进程。
[P3-1] camera/recorder.py::stop() 旧实现 _done.wait(5)+join(5) 最坏 10s；
    VideoRecorder.start_record 持全局锁调 existing.stop()，阻塞所有录像路径。
    要求 stop 总等待预算 ≤5s（deadline/剩余时间），start_record 锁外停止旧
    recorder，并发 start 不泄漏被替换的池任务。

本模块全部用合成数据（QWidget 状态机 + numpy 纯色帧），不需要摄像头、
模型或 GUI 显示；Qt 走 offscreen 平台。
"""
from __future__ import annotations

import itertools
import os
import sys
import threading
import time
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


class TestP3StopBudgetAndLockFreeStart:
    """P3-1 回归：stop 预算 ≤5s；start_record 锁外停止旧 recorder 且并发不泄漏。"""

    def test_stop_uses_shared_deadline_budget(self, tmp_path, monkeypatch):
        thread = _RecorderThread(0, str(tmp_path / "budget.mp4"), 64, 48, 10)
        waits: list[float] = []
        joins: list[float] = []

        def fake_wait(timeout=None):
            waits.append(timeout)
            time.sleep(0.2)  # 消耗预算，验证 join 拿到的是剩余额度而非新的 5s
            return False

        monkeypatch.setattr(thread._done, "wait", fake_wait)
        monkeypatch.setattr(thread, "join", lambda timeout=None: joins.append(timeout))
        # 模拟 Thread 本体已 start 的防御性 join 分支（池化模式下 ident 恒为 None）。
        thread._ident = 12345

        thread.stop()

        assert len(waits) == 1
        assert waits[0] <= 5.0
        assert len(joins) == 1
        # join 必须拿到剩余预算：wait 已消耗 ~0.2s，给 0.5s 调度容差。
        assert 0.0 < joins[0] <= 5.0 - 0.2 + 0.5
        assert joins[0] < waits[0]

    def test_stop_budget_exhausted_skips_join(self, tmp_path, monkeypatch):
        thread = _RecorderThread(0, str(tmp_path / "exhausted.mp4"), 64, 48, 10)
        joins: list[float] = []
        monkeypatch.setattr(thread._done, "wait", lambda timeout=None: False)
        monkeypatch.setattr(thread, "join", lambda timeout=None: joins.append(timeout))
        thread._ident = 12345
        # 可控时钟：stop() 前两次读返回 1000.0（deadline=1005），之后跳到
        # 1006.0——预算耗尽。不能用整体偏移的假时钟，deadline 也读同一时钟，
        # remaining 会恒为 +5。链尾 repeat 防止代码多读导致 StopIteration。
        ticks = itertools.chain([1000.0, 1000.0, 1006.0], itertools.repeat(1006.0))
        monkeypatch.setattr(time, "monotonic", lambda: next(ticks))

        thread.stop()
        assert joins == []

    def test_start_record_stops_previous_outside_lock(self, tmp_path, monkeypatch):
        recorder = VideoRecorder(output_dir=tmp_path / "rec")
        lock_states: list[bool] = []
        real_stop = _RecorderThread.stop

        def spy_stop(self):
            lock_states.append(recorder._lock.locked())
            return real_stop(self)

        monkeypatch.setattr(_RecorderThread, "stop", spy_stop)

        recorder.start_record(0, path=str(tmp_path / "a.mp4"), width=64, height=48, fps=10)
        recorder.start_record(0, path=str(tmp_path / "b.mp4"), width=64, height=48, fps=10)
        recorder.shutdown()

        assert lock_states, "start_record 必须先停止同 slot 旧 recorder"
        assert all(locked is False for locked in lock_states), (
            f"stop 必须在全局锁外执行，实际持锁状态: {lock_states}"
        )

    def test_concurrent_start_record_does_not_leak_recorder(self, tmp_path, monkeypatch):
        created: list[_RecorderThread] = []
        stopped: list[_RecorderThread] = []
        # patch 之前捕获真实实现：类属性被替换后再调 _RecorderThread.stop
        # 会解析到 spy 自身，造成无限递归并杀死工作线程。
        orig_init = _RecorderThread.__init__
        real_stop = _RecorderThread.stop

        def init_spy(self, *args, **kwargs):
            orig_init(self, *args, **kwargs)
            created.append(self)

        def stop_spy(self):
            stopped.append(self)
            return real_stop(self)

        monkeypatch.setattr(_RecorderThread, "__init__", init_spy)
        monkeypatch.setattr(_RecorderThread, "stop", stop_spy)

        recorder = VideoRecorder(output_dir=tmp_path / "rec")
        barrier = threading.Barrier(2)

        def worker() -> None:
            barrier.wait()
            recorder.start_record(0, width=64, height=48, fps=10)

        threads = [threading.Thread(target=worker) for _ in range(2)]
        try:
            for t in threads:
                t.start()
            for t in threads:
                t.join(timeout=30.0)
            assert all(not t.is_alive() for t in threads), "并发 start 工作线程未收敛"

            with recorder._lock:
                live = dict(recorder._recorders)

            # 并发双 start：恰好创建 2 个 recorder、字典内恰好存活 1 个、
            # 另一个必须已被 stop（池任务不泄漏）。两种交错（串行/竞态）均满足。
            assert len(created) == 2
            assert len(live) == 1
            assert len(stopped) == 1
            assert next(iter(live.values())) not in stopped
        finally:
            # 断言失败也必须收口：停掉全部已创建 recorder 并关池，
            # 避免池任务阻塞 queue.get() 导致解释器退出挂起。
            for r in created:
                real_stop(r)
            recorder._pool.shutdown(wait=True)


class TestN1StopRequestOrdering:
    """N1：start_record 重启窗口中的 stop_record 不得静默丢失。"""

    def test_stop_record_waits_and_stops_new_instance(self, tmp_path, monkeypatch):
        recorder = VideoRecorder(output_dir=tmp_path / "rec")
        old_stop_started = threading.Event()
        release_old_stop = threading.Event()
        new_stop_called = threading.Event()
        stop_returned = threading.Event()

        class FakeOldRecorder:
            def stop(self):
                old_stop_started.set()
                assert release_old_stop.wait(timeout=2.0)

        class FakeNewRecorder:
            def __init__(self, *args, **kwargs):
                pass

            def run(self):
                pass

            def stop(self):
                new_stop_called.set()

        recorder._recorders[0] = FakeOldRecorder()
        monkeypatch.setattr("camera.recorder._RecorderThread", FakeNewRecorder)

        start_thread = threading.Thread(
            target=recorder.start_record,
            args=(0,),
            kwargs={"path": str(tmp_path / "new.mp4"), "width": 64, "height": 48, "fps": 10},
        )

        def request_stop():
            recorder.stop_record(0)
            stop_returned.set()

        stop_thread = threading.Thread(target=request_stop)
        try:
            start_thread.start()
            assert old_stop_started.wait(timeout=2.0)
            stop_thread.start()

            # 旧 recorder 尚未停止完成时，stop_record 不得提前返回；
            # 过渡窗口字典暂时为空是可观察但已文档化的行为。
            assert stop_returned.wait(timeout=0.05) is False
            assert new_stop_called.is_set() is False
            assert recorder.is_recording(0) is False

            release_old_stop.set()
            assert stop_returned.wait(timeout=2.0)
            assert new_stop_called.is_set()
            assert recorder.is_recording(0) is False
        finally:
            release_old_stop.set()
            for thread in (start_thread, stop_thread):
                if thread.is_alive():
                    thread.join(timeout=2.0)
            recorder.shutdown()
