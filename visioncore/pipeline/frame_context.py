"""Frame-context invocation helper —— CoreFrame 兼容调用的单一实现。

NEW-2：``ai.inference`` 的 ``_invoke_with_frame_context`` 与
``visioncore.pipeline.stages.inferworker_postprocess_stage`` 的本地副本
（``_invoke_postprocess``）合并为本模块的唯一实现
:func:`invoke_with_frame_context`；``ai.inference`` 仅保留
``_invoke_with_frame_context`` 别名（既有测试导入路径），stage 直接使用
本实现，两份兼容逻辑不再分叉。

语义契约（S1）：

* 帧上下文只含 ``source_ts`` / ``source_frame_id`` / ``source_id`` 三个
  源元数据 kwarg（NEW-1：``arrival_ts`` 已整体移除，``submitted_ts`` 由
  调用方以位置参数直传，是两条入口统一的到达 ``time.monotonic``）；
* 只声明其中任意子集的 callable 只收到它声明的 kwarg——绝不产生
  ``unexpected keyword argument``；
* 声明 ``**kwargs`` 的 callable 接收全部三个上下文字段；
* 一个上下文字段都不声明的 callable 走旧调用（上下文字键全部不下发）；
* :func:`inspect.signature` **只用于预选**兼容调用，函数体恰好执行一次：
  不做 TypeError 重试，callable 函数体内部抛出的 TypeError 原样传播
  （不得被吞掉、不得重放副作用）。

签名决策缓存（S2）：

* ``inspect.signature`` 每次调用约 10us，对热路径不可忽略；签名选择结果
  （legacy 旧调用 / ``**kwargs`` 全量 / 声明子集）按 callable 缓存；
* 缓存键为**底层函数或稳定 callable**：绑定方法取其 ``__func__``（每次
  属性访问都会新建 bound method 对象，但底层函数稳定），其余 callable
  （普通函数、实例 lambda、``functools.partial`` 实例等）取对象自身；
* 缓存容器为 :class:`weakref.WeakKeyDictionary` + 模块级锁：callable
  被回收后条目自动消失，不产生强引用泄漏；monkeypatch / 替换 callable
  产生新对象（或新 ``__func__``），自然得到新决策；
* 不可弱引用（或不可哈希）的 callable 回退为每次现算，不缓存；
* ``inspect.signature`` 抛 ``TypeError`` / ``ValueError`` 时本次回退旧
  调用，但失败决策**不写入缓存**——下一次调用重新分析，签名能力恢复后
  自动自愈回正常下发；只有成功得到的决策（含"无上下文字段"的旧调用
  决策）才按 callable 缓存。
"""

from __future__ import annotations

import inspect
import threading
import weakref

__all__ = [
    "FRAME_CONTEXT_KWARGS",
    "invoke_with_frame_context",
]

#: 帧上下文源元数据 kwarg 集合（顺序即下发顺序）。
FRAME_CONTEXT_KWARGS = ("source_ts", "source_frame_id", "source_id")

#: 决策哨兵：callable 声明 ``**kwargs``，接收全部上下文字段。
_ACCEPT_ALL = object()

#: 分析哨兵：``inspect.signature`` 抛 TypeError/ValueError，本次回退旧
#: 调用但不缓存，下次调用重新分析（可自愈）。
_SIGNATURE_FAILED = object()

#: 签名决策缓存：底层函数 / 稳定 callable -> 决策
#: （``_ACCEPT_ALL`` | frozenset(已声明上下文字段) | ``None`` 旧调用）。
#: WeakKeyDictionary 键为弱引用，callable 回收后条目自动清除。
_decision_cache: "weakref.WeakKeyDictionary" = weakref.WeakKeyDictionary()
_decision_cache_lock = threading.Lock()


def _cache_key(func):
    """返回 *func* 的缓存键：绑定方法取底层函数，其余取对象自身。"""
    if inspect.ismethod(func):
        return func.__func__
    return func


def _compute_decision(func):
    """现算签名决策：``_ACCEPT_ALL`` / frozenset(声明子集) / ``None``。

    ``inspect.signature`` 抛 ``TypeError`` / ``ValueError`` 时返回
    :data:`_SIGNATURE_FAILED` 哨兵（区别于"成功分析但无上下文字段"的
    ``None``），由调用方决定回退且不写缓存。
    """
    try:
        parameters = tuple(inspect.signature(func).parameters.values())
    except (TypeError, ValueError):
        return _SIGNATURE_FAILED
    has_var_keyword = False
    accepted: set[str] = set()
    for parameter in parameters:
        if parameter.kind == inspect.Parameter.VAR_KEYWORD:
            has_var_keyword = True
        elif (
            parameter.kind
            in (
                inspect.Parameter.POSITIONAL_OR_KEYWORD,
                inspect.Parameter.KEYWORD_ONLY,
            )
            and parameter.name in FRAME_CONTEXT_KWARGS
        ):
            accepted.add(parameter.name)
    if has_var_keyword:
        return _ACCEPT_ALL
    if accepted:
        return frozenset(accepted)
    return None


def _lookup_decision(func):
    """查缓存的签名决策；不可弱引用/不可哈希的 callable 回退现算。

    签名分析失败（TypeError/ValueError）时本次回退旧调用（``None``），
    但失败决策不写入缓存——下一次调用重新分析，签名能力恢复后自动
    自愈；成功得到的决策（含旧调用决策）仍按 callable 弱引用缓存。
    """
    key = _cache_key(func)
    try:
        with _decision_cache_lock:
            return _decision_cache[key]
    except KeyError:
        pass
    except TypeError:
        # 不可弱引用或不可哈希：不缓存；with 已退出，签名分析仍在锁外。
        decision = _compute_decision(func)
        return None if decision is _SIGNATURE_FAILED else decision
    # 锁外现算（inspect.signature 可能回调用户代码，避免持锁重入）；
    # 并发重复计算结果一致，后写覆盖无妨。
    decision = _compute_decision(func)
    if decision is _SIGNATURE_FAILED:
        # 失败决策不固化：本次回退旧调用，下次调用重新分析（可自愈）。
        return None
    with _decision_cache_lock:
        try:
            _decision_cache[key] = decision
        except TypeError:
            pass  # 不可弱引用/不可哈希：放弃缓存。
    return decision


def invoke_with_frame_context(func, /, *args, **kwargs):
    """以 *func* 声明的帧上下文 kwarg 调用它，且函数体恰好执行一次。

    Parameters:
        func: 帧处理 callable（真实方法或测试替身）。
        *args: 位置参数（slot_id / frame_id / submitted_ts / ...），原样透传。
        **kwargs: 其余关键字参数；其中属于 :data:`FRAME_CONTEXT_KWARGS`
            的键按 *func* 签名预筛后下发，其余原样透传。

    Returns:
        ``func`` 的返回值。

    Raises:
        TypeError: *func* 函数体内部抛出的 TypeError 原样传播——本函数
            不做基于 TypeError 的重试，单次执行，副作用不重放。
    """
    context = {name: kwargs.pop(name, None) for name in FRAME_CONTEXT_KWARGS}
    decision = _lookup_decision(func)
    if decision is _ACCEPT_ALL:
        # **kwargs 接收全部三个上下文字段（含 None，值语义由接收方决定）。
        selected = context
    elif decision:
        # 只下发声明的子集；声明即契约，None 也按声明原样传入。
        selected = {
            name: context[name] for name in FRAME_CONTEXT_KWARGS if name in decision
        }
    else:
        # 一个上下文字段都不声明：旧调用，上下文字键全部不下发。
        selected = {}
    return func(*args, **kwargs, **selected)
