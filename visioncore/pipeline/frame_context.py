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
"""

from __future__ import annotations

import inspect

__all__ = [
    "FRAME_CONTEXT_KWARGS",
    "invoke_with_frame_context",
]

#: 帧上下文源元数据 kwarg 集合（顺序即下发顺序）。
FRAME_CONTEXT_KWARGS = ("source_ts", "source_frame_id", "source_id")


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
    try:
        parameters = tuple(inspect.signature(func).parameters.values())
    except (TypeError, ValueError):
        parameters = ()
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
        # **kwargs 接收全部三个上下文字段（含 None，值语义由接收方决定）。
        selected = context
    elif accepted:
        # 只下发声明的子集；声明即契约，None 也按声明原样传入。
        selected = {
            name: context[name] for name in FRAME_CONTEXT_KWARGS if name in accepted
        }
    else:
        # 一个上下文字段都不声明：旧调用，上下文字键全部不下发。
        selected = {}
    return func(*args, **kwargs, **selected)
