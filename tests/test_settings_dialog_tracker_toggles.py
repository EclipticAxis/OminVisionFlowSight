"""SettingsDialog 跟踪增强六开关（NSA-KF / OCM / HMIoU / ORU / OCR / TCM）GUI 链路契约测试（offscreen）。

契约（QSettings 键 ``ai/nsa_enabled`` ``ai/ocm_enabled`` ``ai/hmiou_enabled``
``ai/oru_enabled`` ``ai/ocr_enabled`` ``ai/tcm_enabled``）：
- 六键缺省时 loader 默认 False（与 DetectionTracker opt-in 默认一致）；
- ``get_ai_settings`` 透出六键；``_save_ai_settings`` 写键后可回读；
- ``MainWindow._apply_ai_settings`` 将六开关透传到
  ``InferWorker.set_tracker_params(...)``，缺键时默认 False；
- InferWorker 运行时透传到已注册 DetectionTracker，且先于 register_slot
  设置的开关会被新注册 slot 的 tracker 构造携带（Python 端断言内部状态，
  Rust 端在 omintrack 可用时断言双端一致生效）。
"""
from __future__ import annotations

import os

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

TOGGLES = ("nsa", "ocm", "hmiou", "oru", "ocr", "tcm")
KEYS = {name: f"ai/{name}_enabled" for name in TOGGLES}


@pytest.fixture(scope="module")
def qapp():
    from PyQt6.QtWidgets import QApplication

    app = QApplication.instance() or QApplication([])
    yield app


@pytest.fixture()
def isolated_settings(qapp, monkeypatch):
    """以内存假 QSettings 替换 gui.settings_dialog.QSettings（每测试独立）。

    严禁写真实配置：Qt6/Windows 下 QSettings(org, app) 构造器忽略
    setDefaultFormat/setPath 重定向（仍走注册表），因此采用与
    tests/test_default_backends.py 相同的 monkeypatch 方案。
    """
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
    dlg.close()
    dlg.deleteLater()


def _loader(name: str):
    from gui.settings_dialog import SettingsDialog

    return getattr(SettingsDialog, f"load_ai_{name}_enabled")


# ---------------------------------------------------------------- loaders


@pytest.mark.parametrize("name", TOGGLES)
def test_loader_defaults_to_false_when_key_missing(isolated_settings, name) -> None:
    assert _loader(name)() is False


@pytest.mark.parametrize("name", TOGGLES)
def test_save_then_load_roundtrip(dialog, name) -> None:
    from gui.settings_dialog import SettingsDialog

    dialog._save_ai_settings(0.25, 2, 0.85, 1500, **{f"{name}_enabled": True})
    assert _loader(name)() is True


def test_checkboxes_default_unchecked(dialog) -> None:
    for attr, *_ in dialog._TRACKER_ENHANCEMENTS:
        assert getattr(dialog, attr).isChecked() is False


def test_checkboxes_have_tooltips(dialog) -> None:
    for attr, *_ in dialog._TRACKER_ENHANCEMENTS:
        assert getattr(dialog, attr).toolTip()


def test_confirm_persists_checkbox_states(dialog, monkeypatch) -> None:
    from gui.settings_dialog import SettingsDialog

    dialog._nsa_check.setChecked(True)
    dialog._oru_check.setChecked(True)
    monkeypatch.setattr(dialog, "_animate_close", lambda _decision: None)

    dialog._on_confirm()

    assert SettingsDialog.load_ai_nsa_enabled() is True
    assert SettingsDialog.load_ai_oru_enabled() is True
    assert SettingsDialog.load_ai_ocm_enabled() is False
    assert SettingsDialog.load_ai_hmiou_enabled() is False
    assert SettingsDialog.load_ai_ocr_enabled() is False
    assert SettingsDialog.load_ai_tcm_enabled() is False


def test_restore_recommended_unchecks_all(dialog) -> None:
    dialog._nsa_check.setChecked(True)
    dialog._tcm_check.setChecked(True)

    dialog._restore_recommended_ai_params()

    for attr, *_ in dialog._TRACKER_ENHANCEMENTS:
        assert getattr(dialog, attr).isChecked() is False


def test_get_ai_settings_exposes_six_keys(dialog) -> None:
    dialog._ocm_check.setChecked(True)
    cfg = dialog.get_ai_settings()
    for name in TOGGLES:
        assert f"{name}_enabled" in cfg
    assert cfg["ocm_enabled"] is True
    assert cfg["nsa_enabled"] is False
    # 既有键不受影响
    assert "filter_type" in cfg


# ------------------------------------------------- MainWindow._apply_ai_settings


class _WorkerStub:
    def __getattr__(self, _name):
        return lambda *args, **kwargs: None


class _WindowHarness:
    """只承载 _apply_ai_settings 所需属性，避免创建额外真实 MainWindow。"""

    def __init__(self) -> None:
        self._infer_worker = _WorkerStub()
        self._ai_model_path = ""
        self._cells = {}

    def _apply_ai_settings(self, cfg: dict) -> None:
        from gui.main_window import MainWindow

        MainWindow._apply_ai_settings(self, cfg)

    def _apply_feature_flags_to_worker(self) -> None:
        pass

    def _resolve_special_model_path(self, path: str) -> str:
        return path

    def _refresh_dashboard(self, _message: str) -> None:
        pass


@pytest.fixture()
def window():
    return _WindowHarness()


def _base_cfg(window) -> dict:
    return {
        "conf": 0.25,
        "stride": 2,
        "smooth": 0.85,
        "hide_ms": 1500,
        # 与当前模型一致，避免触发模型切换分支
        "model_path": window._ai_model_path,
    }


def test_apply_ai_settings_passes_six_toggles(window, monkeypatch) -> None:
    captured: dict = {}
    monkeypatch.setattr(
        window._infer_worker, "set_tracker_params", lambda **kw: captured.update(kw)
    )

    window._apply_ai_settings({
        **_base_cfg(window),
        "nsa_enabled": True,
        "ocm_enabled": True,
        "hmiou_enabled": True,
        "oru_enabled": True,
        "ocr_enabled": True,
        "tcm_enabled": True,
    })
    for name in TOGGLES:
        assert captured[f"{name}_enabled"] is True


def test_apply_ai_settings_defaults_to_false_when_keys_absent(window, monkeypatch) -> None:
    captured: dict = {}
    monkeypatch.setattr(
        window._infer_worker, "set_tracker_params", lambda **kw: captured.update(kw)
    )

    window._apply_ai_settings(_base_cfg(window))
    for name in TOGGLES:
        assert captured[f"{name}_enabled"] is False


# ------------------------------------------------- InferWorker → DetectionTracker


@pytest.fixture()
def worker(qapp, monkeypatch):
    """构造不加载模型的真实 InferWorker（backend=cpu 跳过设备探测）。"""
    from ai.inference import InferWorker

    monkeypatch.setattr(
        InferWorker, "_initialize_backend", lambda self, model_path=None: None
    )
    monkeypatch.setattr(InferWorker, "_warmup", lambda self: None)
    w = InferWorker(model_path=None, conf=0.25, infer_stride=1, backend="cpu")
    w.set_tracker_backend("python")
    yield w
    if w.isRunning():
        w.stop()
    w.wait(3000)


def test_worker_defaults_all_off(worker) -> None:
    for name in TOGGLES:
        assert getattr(worker, f"_{name}_enabled") is False


def test_set_tracker_params_forwards_to_existing_tracker(worker) -> None:
    worker.register_slot(0)
    tracker = worker._trackers[0]

    worker.set_tracker_params(
        nsa_enabled=True, ocm_enabled=True, hmiou_enabled=True,
        oru_enabled=True, ocr_enabled=True, tcm_enabled=True,
    )

    for name in TOGGLES:
        assert getattr(worker, f"_{name}_enabled") is True
        assert getattr(tracker, f"_{name}_enabled") is True


def test_register_slot_carries_preconfigured_toggles(worker) -> None:
    """先于 register_slot 设置的开关，由新 slot 的 tracker 构造携带。"""
    worker.set_tracker_params(nsa_enabled=True, tcm_enabled=True)
    worker.register_slot(1)
    tracker = worker._trackers[1]

    assert tracker._nsa_enabled is True
    assert tracker._tcm_enabled is True
    assert tracker._ocm_enabled is False


def test_rust_backend_receives_toggles(worker) -> None:
    """omintrack 可用时，六开关经 facade 透传到 Rust 核并跑通一帧更新。

    Python/Rust 开启路径的行为等价由 tests/test_tracker_enhancements.py
    的双后端对拍锁定；此处验证 GUI 配置链末端（Rust facade）接受六开关
    且增强开启后的 update 路径不抛错。
    """
    import importlib.util

    if importlib.util.find_spec("omintrack") is None:
        pytest.skip("omintrack 未构建，跳过 Rust 端断言")

    worker.set_tracker_backend("rust")
    worker.register_slot(2)
    tracker = worker._trackers[2]
    assert type(tracker).__module__ == "ai.tracker_backend"

    worker.set_tracker_params(
        nsa_enabled=True, ocm_enabled=True, hmiou_enabled=True,
        oru_enabled=True, ocr_enabled=True, tcm_enabled=True,
    )

    det = {"x1": 0.1, "y1": 0.1, "x2": 0.3, "y2": 0.5,
           "confidence": 0.9, "label": "person"}
    out = tracker.update([det])
    assert len(out) == 1
    assert out[0]["label"] == "person"


def test_confirm_persists_advanced_params(dialog, isolated_settings, monkeypatch) -> None:
    """Issue #34：高级参数（matching_strategy/iou_threshold/velocity_clip/
    high_conf_thresh/redetect_budget/reid_*）确认后必须保存 GUI 当前值，
    不得被重置为默认值（既有 bug：_on_confirm 漏传这些形参）。"""
    from gui import settings_dialog as sd

    idx = dialog._matching_strategy_combo.findData("cascade")
    if idx >= 0:
        dialog._matching_strategy_combo.setCurrentIndex(idx)
    dialog._iou_threshold_spin.setValue(0.42)
    dialog._velocity_clip_spin.setValue(0.45)
    dialog._high_conf_thresh_spin.setValue(0.77)
    dialog._redetect_budget_spin.setValue(3)
    dialog._reid_min_tracks_spin.setValue(5)
    dialog._reid_stride_spin.setValue(7)
    monkeypatch.setattr(dialog, "_animate_close", lambda _d: None)

    dialog._on_confirm()

    store = isolated_settings
    cls = sd.SettingsDialog
    assert store[cls._KEY_AI_MATCHING_STRATEGY] == "cascade"
    assert abs(store[cls._KEY_AI_IOU_THRESHOLD] - 0.42) < 1e-9
    assert abs(store[cls._KEY_AI_VELOCITY_CLIP] - 0.45) < 1e-9
    assert abs(store[cls._KEY_AI_HIGH_CONF_THRESH] - 0.77) < 1e-9
    assert store[cls._KEY_AI_REDETECT_BUDGET] == 3
    assert store[cls._KEY_AI_REID_MIN_TRACKS] == 5
    assert store[cls._KEY_AI_REID_STRIDE] == 7
