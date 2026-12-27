"""Pytest options for the snapshot test suite."""
from __future__ import annotations

import pytest

# 持有 session 级 QApplication 引用直到解释器退出，避免 Qt 原生实例在
# pytest 模块/会话 fixture teardown 中途析构（offscreen 图像插件清理崩溃）。
_SHARED_QAPP = None


def pytest_addoption(parser):
    parser.addoption(
        "--update-golden",
        action="store_true",
        default=False,
        help="Regenerate golden snapshots in tests/golden/tracker/ instead of comparing.",
    )


@pytest.fixture(scope="session")
def _shared_qapp():
    """整个 pytest 会话共享一个 QApplication（对齐 pytest-qt 的 qapp 生命周期）。

    原生库（如进程内 trackeval/scipy/OpenBLAS）加载与分配后，在模块结束处
    反复销毁并重建 Qt 应用会触发 offscreen 平台析构访问冲突；会话内统一复用
    同一个 QApplication 实例，既避免中途析构，又保证后续模块创建 QWidget 时
    拿到的是完整 QApplication 而非 QGuiApplication。
    """
    global _SHARED_QAPP
    from PyQt6.QtWidgets import QApplication

    if _SHARED_QAPP is None:
        existing = QApplication.instance()
        _SHARED_QAPP = existing if existing is not None else QApplication([])
    return _SHARED_QAPP
