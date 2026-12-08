"""SettingsDialog Pipeline 灰度开关（pipeline_enabled / pipeline_auto_fallback）契约测试（offscreen）。

契约（QSettings 键 ``ai/pipeline_enabled``（默认 False = Legacy）、
``ai/pipeline_auto_fallback``（默认 True））：
- 缺省时 loader 分别返回 False / True（不翻转默认模式）；
- 设置对话框 AI 区提供两个标为实验性的开关，``get_ai_settings`` 透出两键；
- 确认时持久化两键，取消（reject）不写键；
- ``MainWindow._apply_ai_settings`` 将两键透传到
  ``InferWorker.set_pipeline_enabled`` / ``set_pipeline_auto_fallback``；
- ``MainWindow._on_pipeline_fallback`` 持久化 pipeline_enabled=False，
  用 ``_refresh_dashboard`` 显示中文警告，且不重复调用 worker setter。
"""
from __future__ import annotations

import os

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")


@pytest.fixture(scope="module")
def qapp():
    from PyQt6.QtWidgets import QApplication

    app = QApplication.instance() or QApplication([])
    yield app


@pytest.fixture()
def isolated_settings(qapp, monkeypatch):
    """以内存假 QSettings 替换 gui.settings_dialog.QSettings（每测试独立）。"""
    from gui import settings_dialog as sd

    store: dict = {}

    class _FakeQSettings:
        def __init__(self, *args, **kwargs):
            pass

        def value(self, key, default=None):
            return store.get(key, default)

        def setValue(self, key, value):
            store[key] = value

        def contains(self, key):
            return key in store

        def remove(self, key):
            store.pop(key, None)

        def allKeys(self):
            return list(store)

        def sync(self):
            pass

    monkeypatch.setattr(sd, "QSettings", _FakeQSettings)
    return store


@pytest.fixture()
def dialog(qapp, isolated_settings):
    from gui.settings_dialog import SettingsDialog

    dlg = SettingsDialog()
    yield dlg
    for animation in (dlg._open_animation, dlg._close_animation):
        if animation is not None:
            animation.stop()
    dlg.close()
    dlg.deleteLater()
    qapp.processEvents()


# ------------------------------------------------------------- 默认值


def test_loader_defaults(isolated_settings) -> None:
    from gui.settings_dialog import SettingsDialog

    assert SettingsDialog.load_pipeline_enabled() is False
    assert SettingsDialog.load_pipeline_auto_fallback() is True


def test_checkboxes_reflect_loader_defaults(dialog) -> None:
    assert dialog._pipeline_check.isChecked() is False
    assert dialog._pipeline_auto_fallback_check.isChecked() is True


def test_checkboxes_marked_experimental_with_tooltips(dialog) -> None:
    assert "实验性" in dialog._pipeline_check.text()
    assert "实验性" in dialog._pipeline_auto_fallback_check.text()
    assert dialog._pipeline_check.toolTip()
    assert dialog._pipeline_auto_fallback_check.toolTip()


def test_save_then_load_roundtrip(isolated_settings) -> None:
    from gui.settings_dialog import SettingsDialog

    SettingsDialog.save_pipeline_enabled(True)
    SettingsDialog.save_pipeline_auto_fallback(False)
    assert SettingsDialog.load_pipeline_enabled() is True
    assert SettingsDialog.load_pipeline_auto_fallback() is False


# ------------------------------------------------- UI payload / 持久化


def test_get_ai_settings_exposes_both_keys(dialog) -> None:
    dialog._pipeline_check.setChecked(True)
    dialog._pipeline_auto_fallback_check.setChecked(False)
    cfg = dialog.get_ai_settings()
    assert cfg["pipeline_enabled"] is True
    assert cfg["pipeline_auto_fallback"] is False
    # 既有键不受影响
    assert "conf" in cfg


def test_confirm_persists_both_switches(dialog, isolated_settings, monkeypatch) -> None:
    from gui.settings_dialog import SettingsDialog

    dialog._pipeline_check.setChecked(True)
    dialog._pipeline_auto_fallback_check.setChecked(False)
    monkeypatch.setattr(dialog, "_animate_close", lambda _decision: None)

    dialog._on_confirm()

    assert SettingsDialog.load_pipeline_enabled() is True
    assert SettingsDialog.load_pipeline_auto_fallback() is False


def test_cancel_does_not_persist(dialog, isolated_settings, monkeypatch) -> None:
    dialog._pipeline_check.setChecked(True)
    # 本用例只验证取消不写 QSettings；关闭动画由独立 GUI 契约覆盖，
    # 不让跨用例动画影响后续 MainWindow 测试。
    monkeypatch.setattr(dialog, "_animate_close", lambda _decision: None)

    dialog.reject()

    store = isolated_settings
    assert "ai/pipeline_enabled" not in store
    assert "ai/pipeline_auto_fallback" not in store


def test_restore_recommended_resets_pipeline_group(dialog) -> None:
    dialog._pipeline_check.setChecked(True)
    dialog._pipeline_auto_fallback_check.setChecked(False)

    dialog._restore_recommended_ai_params()

    assert dialog._pipeline_check.isChecked() is False
    assert dialog._pipeline_auto_fallback_check.isChecked() is True


# ------------------------------------------------- MainWindow 透传


class _WorkerStub:
    def __init__(self) -> None:
        self.calls: list[tuple[str, tuple]] = []
        self.pipeline_enabled = False

    def __getattr__(self, name):
        def _record(*args, **kwargs):
            self.calls.append((name, args))

        return _record


class _WindowHarness:
    """只承载 _apply_ai_settings / _on_pipeline_fallback 所需属性。"""

    _MAX_SLOTS = 4

    def __init__(self, worker: _WorkerStub) -> None:
        self._infer_worker = worker
        self._ai_model_path = ""
        self._cells = {}
        self.dashboard_messages: list[str] = []

    def _apply_ai_settings(self, cfg: dict) -> None:
        from gui.main_window import MainWindow

        MainWindow._apply_ai_settings(self, cfg)

    def _on_pipeline_fallback(self, slot_id: int, detail: str) -> None:
        from gui.main_window import MainWindow

        MainWindow._on_pipeline_fallback(self, slot_id, detail)

    def _apply_feature_flags_to_worker(self) -> None:
        pass

    def _resolve_special_model_path(self, path: str) -> str:
        return path

    def _refresh_dashboard(self, message=None) -> None:
        self.dashboard_messages.append(message)


@pytest.fixture()
def window():
    worker = _WorkerStub()
    return _WindowHarness(worker)


def _base_cfg(window) -> dict:
    return {
        "conf": 0.25,
        "stride": 2,
        "smooth": 0.85,
        "hide_ms": 1500,
        # 与当前模型一致，避免触发模型切换分支
        "model_path": window._ai_model_path,
    }


def _worker_calls(window, name: str) -> list[tuple]:
    return [args for call, args in window._infer_worker.calls if call == name]


def test_apply_ai_settings_passes_both_switches(window) -> None:
    window._apply_ai_settings({
        **_base_cfg(window),
        "pipeline_enabled": True,
        "pipeline_auto_fallback": False,
    })

    assert _worker_calls(window, "set_pipeline_enabled") == [(True,)]
    assert _worker_calls(window, "set_pipeline_auto_fallback") == [(False,)]


def test_apply_ai_settings_defaults_when_keys_absent(window) -> None:
    """缺键时保持契约默认：pipeline_enabled=False、auto_fallback=True。"""
    window._apply_ai_settings(_base_cfg(window))

    assert _worker_calls(window, "set_pipeline_enabled") == [(False,)]
    assert _worker_calls(window, "set_pipeline_auto_fallback") == [(True,)]


# ------------------------------------------------- fallback handler


def test_fallback_handler_persists_off_and_warns(window, isolated_settings) -> None:
    from gui.settings_dialog import SettingsDialog

    SettingsDialog.save_pipeline_enabled(True)

    window._on_pipeline_fallback(1, "连续 3 帧 Pipeline 推理失败")

    assert SettingsDialog.load_pipeline_enabled() is False
    assert len(window.dashboard_messages) == 1
    msg = window.dashboard_messages[0]
    assert "警告" in msg
    assert "自动回退" in msg
    assert "Legacy" in msg
    assert "所有采集位" in msg
    assert "采集位 2" in msg
    # 不重复调用 worker setter（worker 已自行关闭 Pipeline）
    assert _worker_calls(window, "set_pipeline_enabled") == []
    assert _worker_calls(window, "set_pipeline_auto_fallback") == []


def test_fallback_handler_ignores_out_of_range_slot(window, isolated_settings) -> None:
    from gui.settings_dialog import SettingsDialog

    window._on_pipeline_fallback(99, "diagnostic")

    assert "ai/pipeline_enabled" not in isolated_settings
    assert window.dashboard_messages == []


def test_fallback_handler_ignores_stale_signal_after_user_reenable(
    window, isolated_settings,
) -> None:
    from gui.settings_dialog import SettingsDialog

    SettingsDialog.save_pipeline_enabled(True)
    window._infer_worker.pipeline_enabled = True

    window._on_pipeline_fallback(0, "上一代 Pipeline 的迟到回退")

    assert SettingsDialog.load_pipeline_enabled() is True
    assert window.dashboard_messages == []
    assert _worker_calls(window, "set_pipeline_enabled") == []
