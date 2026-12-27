"""侧栏 AI 子选项面板折叠/展开动画契约测试（offscreen）。

契约见 docs/sidebar-options-animation.md：
- 展开/收起为"瞬时几何 + 透明度渐变"（禁止逐帧 maximumHeight 动画）；
- 动画结束后落在稳定终态（可见性、maximumHeight、无残留 graphicsEffect、句柄清空）；
- 已处目标状态时重复调用为 no-op（不重启动画）。
"""
from __future__ import annotations

import os

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")


@pytest.fixture(scope="module")
def qapp(_shared_qapp):
    # 复用 conftest 的 session 级共享 QApplication，避免模块结束中途销毁原生 Qt 状态。
    return _shared_qapp


@pytest.fixture(scope="module")
def window(qapp):
    """共享 MainWindow；不启动 InferWorker 线程（动画契约与推理无关，避免模型加载拖慢套件）。"""
    from PyQt6.QtCore import QCoreApplication, QEvent
    from gui import main_window as mw

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(mw.InferWorker, "start", lambda self: None)
        win = mw.MainWindow()
    yield win
    win.close()
    win.deleteLater()
    # 在本模块内同步冲刷 DeferredDelete，不把延迟销毁的 MainWindow 留给后续测试的事件循环。
    QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
    qapp.processEvents()


def _settle(ms: int = 400) -> None:
    from PyQt6.QtTest import QTest

    QTest.qWait(ms)


def test_expand_reaches_stable_state(window) -> None:
    panel = window._rectangle_options_panel
    window._set_rectangle_options_visible(False, animated=False)
    assert panel.isHidden() and panel.maximumHeight() == 0

    window._set_rectangle_options_visible(True, animated=True)
    # 瞬时几何：调用后立即可见且高度一次到位（不再逐帧生长）
    assert not panel.isHidden()
    assert panel.maximumHeight() > 0

    _settle()
    assert not panel.isHidden() and panel.maximumHeight() > 0
    assert panel.graphicsEffect() is None
    assert window._rectangle_options_animation is None


def test_collapse_reaches_stable_state(window) -> None:
    panel = window._rectangle_options_panel
    window._set_rectangle_options_visible(True, animated=False)

    window._set_rectangle_options_visible(False, animated=True)
    _settle()

    assert panel.isHidden()
    assert panel.maximumHeight() == 0
    assert panel.graphicsEffect() is None
    assert window._rectangle_options_animation is None


def test_repeated_same_state_call_is_noop(window) -> None:
    # _sync_feature_toggle_states 每次开关变化都会调用两个面板的可见性方法，
    # 已处目标状态时必须 no-op，否则会反复重启动画（卡顿来源之一）。
    window._set_rectangle_options_visible(True, animated=False)
    window._set_rectangle_options_visible(True, animated=True)
    assert window._rectangle_options_animation is None

    window._set_rectangle_options_visible(False, animated=False)
    window._set_rectangle_options_visible(False, animated=True)
    assert window._rectangle_options_animation is None


def test_gesture_panel_parity(window) -> None:
    panel = window._gesture_options_panel
    window._set_gesture_options_visible(True, animated=True)
    _settle()
    assert not panel.isHidden() and panel.maximumHeight() > 0
    assert panel.graphicsEffect() is None
    assert window._gesture_options_animation is None

    window._set_gesture_options_visible(False, animated=True)
    _settle()
    assert panel.isHidden() and panel.maximumHeight() == 0
    assert window._gesture_options_animation is None


def test_depth_panel_parity(window) -> None:
    panel = window._depth_options_panel
    window._set_depth_options_visible(False, animated=False)
    assert panel.isHidden() and panel.maximumHeight() == 0

    window._set_depth_options_visible(True, animated=True)
    _settle()
    assert not panel.isHidden() and panel.maximumHeight() > 0
    assert panel.graphicsEffect() is None
    assert window._depth_options_animation is None

    window._set_depth_options_visible(False, animated=True)
    _settle()
    assert panel.isHidden() and panel.maximumHeight() == 0
    assert window._depth_options_animation is None


def test_expand_not_squeezed_by_stale_parent_clamp(window) -> None:
    """回归：AI 面板在选项收起状态下展开后，再展开选项不得被旧 maxHeight 钳制挤压。

    复现路径：_animate_ai_feature_panel 曾把 AI 面板钳制在展开瞬间的 sizeHint，
    之后选项面板展开时无处生长，各行被压成几像素高（视觉上文字重叠）。
    修复后两级面板展开均为 QWIDGETSIZE_MAX（取消钳制，布局自适应）。
    """
    from PyQt6.QtWidgets import QWIDGETSIZE_MAX

    aip = window._ai_feature_panel
    rect = window._rectangle_options_panel

    window._set_rectangle_options_visible(False, animated=False)
    window._animate_ai_feature_panel(True)
    _settle()

    window._set_rectangle_options_visible(True, animated=True)
    _settle()

    assert aip.maximumHeight() == QWIDGETSIZE_MAX
    assert rect.maximumHeight() == QWIDGETSIZE_MAX

    window.show()
    try:
        _settle(300)
        # 真实布局后每行都分得完整 sizeHint 高度（允许少量取整误差）
        assert rect.height() >= rect.sizeHint().height() - 12
    finally:
        window.hide()

    # 收尾复位，避免影响同模块其他用例
    window._set_rectangle_options_visible(False, animated=False)
    window._animate_ai_feature_panel(False)
    _settle()


def test_animation_callbacks_safe_after_cpp_destroy(qapp) -> None:
    """动画清理/延迟启动回调在底层 C++ 对象析构后必须安全 no-op（不碰悬垂指针）。"""
    from PyQt6 import sip
    from PyQt6.QtCore import QAbstractAnimation, QCoreApplication, QEvent
    from PyQt6.QtWidgets import QWidget
    from gui.animations import (
        AnimationHelper,
        _clear_opacity_effect,
        _reverse_and_restart_if_alive,
        _set_label_text_if_alive,
        _start_animation_if_alive,
        apply_hover_scale,
    )

    # 1) 存活路径契约不变：_clear_opacity_effect 恢复 1.0 并移除 graphicsEffect
    alive_w = QWidget()
    fade = AnimationHelper.fade_in(alive_w, duration=1000)
    eff = alive_w.graphicsEffect()
    assert eff is not None and fade is not None
    _clear_opacity_effect(eff, alive_w)
    assert alive_w.graphicsEffect() is None
    assert sip.isdeleted(eff)  # Qt setGraphicsEffect(None) 接管并删除旧 effect
    alive_w.deleteLater()
    QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)

    # 2) 先销毁 C++ 控件与 effect（Python 闭包仍持有包装器引用），再调清理函数
    w = QWidget()
    a = AnimationHelper.fade_in(w, duration=5000)
    e = w.graphicsEffect()
    sip.delete(w)
    assert sip.isdeleted(w) and sip.isdeleted(e) and sip.isdeleted(a)
    _clear_opacity_effect(e, w)
    _set_label_text_if_alive(w, "after-delete")
    _start_animation_if_alive(a, w)

    # 3) 悬停缩放值回调在目标销毁后也不应触碰 widget
    w2 = QWidget()
    enter_anim, _leave_anim = apply_hover_scale(w2)
    sip.delete(w2)
    assert sip.isdeleted(enter_anim)  # parent 为 w2，随子对象一起析构
    _reverse_and_restart_if_alive(enter_anim, w2)

    # 4) 端到端：staggered 延迟启动排入事件队列后立即销毁父控件并推进时间，
    #    延迟定时器到期时只能命中存活守卫（旧实现会 start 已析构动画/触发 _cleanup 崩溃）
    from PyQt6.QtTest import QTest

    holder = QWidget()
    children = [QWidget(holder) for _ in range(4)]
    AnimationHelper.staggered_slide_in(children, base_duration=80, stagger_delay=30)
    AnimationHelper.staggered_fade_in(children, base_duration=80, stagger_delay=20)
    holder.deleteLater()
    QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
    QTest.qWait(150)
