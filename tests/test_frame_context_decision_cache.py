"""invoke_with_frame_context 签名决策缓存（S2）专项测试。

覆盖：
    - inspect.signature 计数：同一 callable 重复调用只算一次签名；
    - 缓存命中后行为与首算一致（窄签名子集 / **kwargs / 旧调用）；
    - 绑定方法以 __func__ 为键：同类多实例共享决策；
    - functools.partial / 实例 lambda 的决策与缓存；
    - monkeypatch / 替换 callable 必须得到新决策（新键）；
    - inspect.signature 失败回退（ValueError / TypeError）：本次旧调用回退、
      失败决策不缓存、逐次重算；签名能力恢复后自愈并缓存成功决策；
    - 函数体内部 TypeError 单次执行、原样传播、不重放（含缓存命中后）；
    - 不可弱引用 / 不可哈希 callable 回退现算、不进缓存；
    - 弱引用回收：callable 死亡后缓存条目自动清除，无强引用泄漏。

隔离：每个用例前清空私有缓存 ``_fc._decision_cache``（直接操作私有
容器，不引入公开清理 API）。
"""
from __future__ import annotations

import functools
import gc
import inspect
import weakref
from pathlib import Path

import pytest

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from visioncore.pipeline import frame_context as _fc
from visioncore.pipeline.frame_context import (
    FRAME_CONTEXT_KWARGS,
    invoke_with_frame_context,
)


@pytest.fixture(autouse=True)
def _clean_decision_cache():
    """用例间隔离：清空签名决策缓存（私有容器，非公开 API）。"""
    _fc._decision_cache.clear()
    yield
    _fc._decision_cache.clear()


def _count_signature_calls(monkeypatch, predicate):
    """包装 inspect.signature，仅统计 predicate 命中的调用，返回列表。"""
    real_signature = inspect.signature
    hits: list = []

    def _counting(func, *args, **kwargs):
        if predicate(func):
            hits.append(func)
        return real_signature(func, *args, **kwargs)

    monkeypatch.setattr(inspect, "signature", _counting)
    return hits


# ---------------------------------------------------------------------------
# 缓存命中与 inspect.signature 计数
# ---------------------------------------------------------------------------


def test_signature_computed_once_for_repeated_calls(monkeypatch):
    """同一函数重复调用：inspect.signature 只算一次，行为不变。"""
    calls = []

    def _stub(a, b, source_id=None):
        calls.append((a, b, source_id))
        return "ok"

    hits = _count_signature_calls(monkeypatch, lambda f: f is _stub)
    ctx = dict(source_ts=1.5, source_frame_id=9, source_id="camA")

    assert invoke_with_frame_context(_stub, 1, 2, **ctx) == "ok"
    assert invoke_with_frame_context(_stub, 3, 4, **ctx) == "ok"
    assert invoke_with_frame_context(_stub, 5, 6, **ctx) == "ok"

    assert len(hits) == 1, "同一 callable 的签名决策必须命中缓存"
    assert calls == [(1, 2, "camA"), (3, 4, "camA"), (5, 6, "camA")]


def test_cache_hit_preserves_subset_and_extra_kwargs(monkeypatch):
    """缓存命中后仍只下发声明子集，非上下文 kwargs 原样透传。"""
    calls = []

    def _stub(a, source_ts=None, extra=None):
        calls.append((a, source_ts))
        return a

    _count_signature_calls(monkeypatch, lambda f: f is _stub)
    ctx = dict(source_ts=7.5, source_frame_id=1, source_id="camB")

    for i in range(3):
        assert invoke_with_frame_context(_stub, i, extra="kept", **ctx) == i
    assert calls == [(0, 7.5), (1, 7.5), (2, 7.5)]


def test_var_keyword_decision_cached(monkeypatch):
    """**kwargs 决策缓存后仍接收全部三个上下文字段。"""
    calls = []

    def _stub(a, **kwargs):
        calls.append((a, dict(kwargs)))
        return "full"

    hits = _count_signature_calls(monkeypatch, lambda f: f is _stub)
    ctx = dict(source_ts=1.0, source_frame_id=2, source_id="camC")

    assert invoke_with_frame_context(_stub, 0, **ctx) == "full"
    assert invoke_with_frame_context(_stub, 1, **ctx) == "full"
    assert len(hits) == 1
    expected = {"source_ts": 1.0, "source_frame_id": 2, "source_id": "camC"}
    assert calls == [(0, expected), (1, expected)]


def test_legacy_decision_cached(monkeypatch):
    """旧调用（零上下文字段）决策缓存后仍不下发任何上下文字段。"""
    calls = []

    def _stub(a):
        calls.append(a)
        return a * 2

    hits = _count_signature_calls(monkeypatch, lambda f: f is _stub)
    ctx = dict(source_ts=1.0, source_frame_id=2, source_id="camD")

    assert invoke_with_frame_context(_stub, 3, **ctx) == 6
    assert invoke_with_frame_context(_stub, 4, **ctx) == 8
    assert len(hits) == 1
    assert calls == [3, 4]


def test_distinct_functions_have_distinct_decisions():
    """不同 callable 各自缓存决策，互不串扰。"""
    def _legacy(a):
        return ("legacy", a)

    def _full(a, **kwargs):
        return ("full", a, dict(kwargs))

    ctx = dict(source_ts=1.0, source_frame_id=2, source_id="camE")
    assert invoke_with_frame_context(_legacy, 1, **ctx) == ("legacy", 1)
    assert invoke_with_frame_context(_full, 2, **ctx) == (
        "full", 2,
        {"source_ts": 1.0, "source_frame_id": 2, "source_id": "camE"},
    )
    # 再次交替调用，命中各自缓存，结果不变。
    assert invoke_with_frame_context(_full, 3, **ctx)[0] == "full"
    assert invoke_with_frame_context(_legacy, 4, **ctx) == ("legacy", 4)


# ---------------------------------------------------------------------------
# 绑定方法 / partial / 实例 lambda
# ---------------------------------------------------------------------------


class _Handler:
    def __init__(self) -> None:
        self.calls: list = []

    def on_frame(self, slot, submitted_ts, source_id=None):
        self.calls.append((slot, submitted_ts, source_id))
        return "method-result"


def test_bound_method_cached_by_underlying_function(monkeypatch):
    """绑定方法以 __func__ 为键：同类多实例共享一次签名计算。"""
    hits = _count_signature_calls(
        monkeypatch,
        lambda f: getattr(f, "__func__", f) is _Handler.on_frame,
    )
    ctx = dict(source_ts=1.0, source_frame_id=2, source_id="camM")

    h1, h2 = _Handler(), _Handler()
    assert invoke_with_frame_context(h1.on_frame, 0, 10.0, **ctx) == "method-result"
    assert invoke_with_frame_context(h1.on_frame, 1, 11.0, **ctx) == "method-result"
    assert invoke_with_frame_context(h2.on_frame, 2, 12.0, **ctx) == "method-result"

    assert len(hits) == 1, "同一底层函数的绑定方法必须共享缓存决策"
    assert h1.calls == [(0, 10.0, "camM"), (1, 11.0, "camM")]
    assert h2.calls == [(2, 12.0, "camM")]


def test_partial_cached_and_receives_declared_subset(monkeypatch):
    """functools.partial 以实例自身为键，按被包装函数签名选子集。"""
    calls = []

    def _impl(a, b, source_frame_id=None):
        calls.append((a, b, source_frame_id))
        return "partial-result"

    p = functools.partial(_impl, 100)
    hits = _count_signature_calls(monkeypatch, lambda f: f is p)
    ctx = dict(source_ts=1.0, source_frame_id=42, source_id="camP")

    assert invoke_with_frame_context(p, 200, **ctx) == "partial-result"
    assert invoke_with_frame_context(p, 300, **ctx) == "partial-result"
    assert len(hits) == 1
    assert calls == [(100, 200, 42), (100, 300, 42)]


def test_partial_with_var_keyword_receives_all_context():
    """声明 **kwargs 的 partial 接收全部三个上下文字段。"""
    calls = []

    def _impl(prefix, **kwargs):
        calls.append((prefix, dict(kwargs)))
        return "partial-full"

    p = functools.partial(_impl, "P")
    ctx = dict(source_ts=1.0, source_frame_id=2, source_id="camQ")
    assert invoke_with_frame_context(p, **ctx) == "partial-full"
    assert invoke_with_frame_context(p, **ctx) == "partial-full"
    expected = {"source_ts": 1.0, "source_frame_id": 2, "source_id": "camQ"}
    assert calls == [("P", expected), ("P", expected)]


class _LambdaOwner:
    def __init__(self) -> None:
        self.calls: list = []
        self.cb = lambda slot, source_frame_id=None: self._record(
            slot, source_frame_id
        )

    def _record(self, slot, source_frame_id):
        self.calls.append((slot, source_frame_id))
        return "lambda-result"


def test_instance_lambda_cached(monkeypatch):
    """实例属性 lambda 以函数对象自身为键，重复调用只算一次签名。"""
    owner = _LambdaOwner()
    hits = _count_signature_calls(monkeypatch, lambda f: f is owner.cb)
    ctx = dict(source_ts=1.0, source_frame_id=7, source_id="camL")

    assert invoke_with_frame_context(owner.cb, 0, **ctx) == "lambda-result"
    assert invoke_with_frame_context(owner.cb, 1, **ctx) == "lambda-result"
    assert len(hits) == 1
    assert owner.calls == [(0, 7), (1, 7)]


# ---------------------------------------------------------------------------
# monkeypatch / 替换 callable 得到新决策
# ---------------------------------------------------------------------------


def test_replacing_class_method_yields_new_decision(monkeypatch):
    """monkeypatch 替换类方法（新 __func__）必须得到新决策。"""
    ctx = dict(source_ts=1.0, source_frame_id=2, source_id="camR")
    h = _Handler()
    assert invoke_with_frame_context(h.on_frame, 0, 10.0, **ctx) == "method-result"
    assert h.calls == [(0, 10.0, "camR")]

    def _replacement(self, slot, submitted_ts, source_ts=None):
        self.calls.append((slot, submitted_ts, source_ts))
        return "replaced-result"

    monkeypatch.setattr(_Handler, "on_frame", _replacement)
    assert invoke_with_frame_context(h.on_frame, 1, 11.0, **ctx) == "replaced-result"
    # 新决策只下发 source_ts，不带旧的 source_id。
    assert h.calls[-1] == (1, 11.0, 1.0)


def test_replacing_instance_callable_yields_new_decision():
    """替换实例上的 callable（新对象）得到新决策。"""
    owner = _LambdaOwner()
    ctx = dict(source_ts=1.0, source_frame_id=7, source_id="camS")
    assert invoke_with_frame_context(owner.cb, 0, **ctx) == "lambda-result"
    assert owner.calls == [(0, 7)]

    owner.cb = lambda slot: ("zero-field", slot)
    assert invoke_with_frame_context(owner.cb, 5, **ctx) == ("zero-field", 5)


# ---------------------------------------------------------------------------
# inspect.signature 失败回退
# ---------------------------------------------------------------------------


def test_signature_value_error_fallback_not_cached(monkeypatch):
    """signature 抛 ValueError：回退旧调用，但失败决策不缓存，逐次重算。"""
    calls = []

    def _stub(a, source_id=None):
        calls.append((a, source_id))
        return "fallback-result"

    real_signature = inspect.signature
    hits: list = []

    def _raising(func, *args, **kwargs):
        if func is _stub:
            hits.append(func)
            raise ValueError("no signature")
        return real_signature(func, *args, **kwargs)

    monkeypatch.setattr(inspect, "signature", _raising)
    ctx = dict(source_ts=1.0, source_frame_id=2, source_id="camF")

    assert invoke_with_frame_context(_stub, 1, **ctx) == "fallback-result"
    assert invoke_with_frame_context(_stub, 2, **ctx) == "fallback-result"
    # 回退旧调用：上下文字段一个都不下发（source_id 保持默认 None）。
    assert calls == [(1, None), (2, None)]
    assert len(hits) == 2, "失败决策不得固化：每次调用重新分析"
    assert len(_fc._decision_cache) == 0, "失败决策不得写入缓存"


def test_signature_failure_then_recovery_self_heals(monkeypatch):
    """首次分析失败回退旧调用；恢复后重新分析、正确下发声明子集并缓存。

    证明瞬时失败（如 monkeypatch 探测、签名暂时不可用）不会把 callable
    永久钉在旧调用路径上：无永久退化。
    """
    calls = []

    def _stub(a, source_ts=None):
        calls.append((a, source_ts))
        return "healed-result"

    real_signature = inspect.signature
    state = {"fail": True}
    hits: list = []

    def _flaky(func, *args, **kwargs):
        if func is _stub:
            hits.append(func)
            if state["fail"]:
                raise ValueError("signature temporarily unavailable")
        return real_signature(func, *args, **kwargs)

    monkeypatch.setattr(inspect, "signature", _flaky)
    ctx = dict(source_ts=1.0, source_frame_id=2, source_id="camHeal")

    # 第一次：分析失败，旧调用回退（上下文字段不下发），决策不缓存。
    assert invoke_with_frame_context(_stub, 1, **ctx) == "healed-result"
    assert calls == [(1, None)]
    assert len(_fc._decision_cache) == 0

    # 签名能力恢复：重新分析得到成功决策，按声明子集下发 source_ts。
    state["fail"] = False
    assert invoke_with_frame_context(_stub, 2, **ctx) == "healed-result"
    assert calls[-1] == (2, 1.0), "恢复后必须按声明下发 source_ts"
    assert len(hits) == 2, "失败后下一次调用必须重新分析"

    # 成功决策已缓存：后续命中缓存，不再重复分析，行为一致。
    assert invoke_with_frame_context(_stub, 3, **ctx) == "healed-result"
    assert calls[-1] == (3, 1.0)
    assert len(hits) == 2, "成功决策必须缓存，不再重复分析"


def test_signature_type_error_fallback_uncached_callable():
    """signature 抛 TypeError 且 callable 不可弱引用：每次现算仍回退旧调用。"""
    calls = []

    class _NoWeakref:
        __slots__ = ()

        def __call__(self, a, source_id=None):
            calls.append((a, source_id))
            return "no-weakref-result"

    stub = _NoWeakref()
    real_signature = inspect.signature

    def _raising(func, *args, **kwargs):
        if func is stub:
            raise TypeError("unsupported")
        return real_signature(func, *args, **kwargs)

    import unittest.mock as mock
    with mock.patch.object(inspect, "signature", _raising):
        ctx = dict(source_ts=1.0, source_frame_id=2, source_id="camG")
        assert invoke_with_frame_context(stub, 1, **ctx) == "no-weakref-result"
        assert invoke_with_frame_context(stub, 2, **ctx) == "no-weakref-result"
    assert calls == [(1, None), (2, None)]
    assert len(_fc._decision_cache) == 0


# ---------------------------------------------------------------------------
# 函数体 TypeError：单次执行、原样传播、不重放
# ---------------------------------------------------------------------------


def test_internal_type_error_propagates_once_per_call_with_cache():
    """内部 TypeError 在缓存命中后仍逐次原样传播，函数体不重放。"""
    calls = []

    def _nested_failure(a, **kwargs):
        calls.append((a, dict(kwargs)))
        raise TypeError("helper() got an unexpected keyword argument 'source_id'")

    ctx = dict(source_ts=1.0, source_frame_id=2, source_id="camX")
    for i in range(2):
        with pytest.raises(TypeError, match="unexpected keyword argument"):
            invoke_with_frame_context(_nested_failure, i, **ctx)
    assert len(calls) == 2, "每次调用函数体恰好执行一次（无 TypeError 重试）"
    assert [c[0] for c in calls] == [0, 1]


# ---------------------------------------------------------------------------
# 不可弱引用 / 不可哈希 callable：回退现算
# ---------------------------------------------------------------------------


def test_non_weakrefable_callable_bypasses_cache(monkeypatch):
    """不可弱引用 callable：行为正确、不进缓存、每次现算签名。"""
    calls = []

    class _SlotCallable:
        __slots__ = ()

        def __call__(self, a, source_id=None):
            calls.append((a, source_id))
            return "slot-result"

    stub = _SlotCallable()
    with pytest.raises(TypeError):
        weakref.ref(stub)  # 确认前提：确实不可弱引用

    hits = _count_signature_calls(monkeypatch, lambda f: f is stub)
    ctx = dict(source_ts=1.0, source_frame_id=2, source_id="camW")

    assert invoke_with_frame_context(stub, 1, **ctx) == "slot-result"
    assert invoke_with_frame_context(stub, 2, **ctx) == "slot-result"
    assert calls == [(1, "camW"), (2, "camW")]
    assert len(hits) == 2, "不可弱引用 callable 不缓存，每次现算"
    assert len(_fc._decision_cache) == 0


def test_non_weakrefable_signature_fallback_runs_outside_lock(monkeypatch):
    """不可缓存对象的回退签名分析也不得持锁回调用户代码。"""
    class _SlotCallable:
        __slots__ = ()

        def __call__(self, a, source_id=None):
            return a, source_id

    stub = _SlotCallable()
    real_signature = inspect.signature
    lock_states = []

    def _checking_signature(func, *args, **kwargs):
        if func is stub:
            lock_states.append(_fc._decision_cache_lock.locked())
        return real_signature(func, *args, **kwargs)

    monkeypatch.setattr(inspect, "signature", _checking_signature)
    ctx = dict(source_ts=1.0, source_frame_id=2, source_id="camLock")
    assert invoke_with_frame_context(stub, 1, **ctx) == (1, "camLock")
    assert invoke_with_frame_context(stub, 2, **ctx) == (2, "camLock")
    assert lock_states == [False, False]


def test_unhashable_callable_bypasses_cache():
    """可弱引用但不可哈希的 callable：回退现算，行为正确，不进缓存。"""
    calls = []

    class _Unhashable:
        __hash__ = None  # 定义 __eq__ 后显式置 None 的等价写法

        def __eq__(self, other):  # noqa: D105 - 仅为制造不可哈希
            return self is other

        def __call__(self, a, **kwargs):
            calls.append((a, dict(kwargs)))
            return "unhashable-result"

    stub = _Unhashable()
    ctx = dict(source_ts=1.0, source_frame_id=2, source_id="camU")
    expected = {"source_ts": 1.0, "source_frame_id": 2, "source_id": "camU"}

    assert invoke_with_frame_context(stub, 1, **ctx) == "unhashable-result"
    assert invoke_with_frame_context(stub, 2, **ctx) == "unhashable-result"
    assert calls == [(1, expected), (2, expected)]
    assert len(_fc._decision_cache) == 0


# ---------------------------------------------------------------------------
# 弱引用回收：无强引用泄漏
# ---------------------------------------------------------------------------


def _make_ephemeral_callable():
    def _ephemeral(a, source_id=None):
        return ("ephemeral", a, source_id)

    return _ephemeral


def test_dead_callable_entries_are_collected():
    """callable 回收后缓存条目自动清除，缓存不持有强引用。"""
    stub = _make_ephemeral_callable()
    ref = weakref.ref(stub)
    ctx = dict(source_ts=1.0, source_frame_id=2, source_id="camEph")

    assert invoke_with_frame_context(stub, 1, **ctx) == ("ephemeral", 1, "camEph")
    assert len(_fc._decision_cache) == 1

    del stub
    gc.collect()
    assert ref() is None, "缓存不得强引用 callable"
    assert len(_fc._decision_cache) == 0, "死键条目应被 WeakKeyDictionary 自动清除"


def _make_owner_instance():
    """工厂：类对象只被实例引用，实例死亡后 __func__ 一并回收。"""
    class _Owner:
        def handle(self, slot, source_ts=None):
            return ("owned", slot, source_ts)

    return _Owner()


def test_dead_bound_method_owner_entries_are_collected():
    """绑定方法所属实例回收后，其 __func__ 缓存条目随函数死亡清除。"""
    owner = _make_owner_instance()
    func = owner.handle.__func__
    ref = weakref.ref(func)
    ctx = dict(source_ts=3.0, source_frame_id=2, source_id="camOwn")

    assert invoke_with_frame_context(owner.handle, 0, **ctx) == ("owned", 0, 3.0)
    assert len(_fc._decision_cache) == 1

    del owner
    del func
    gc.collect()
    assert ref() is None
    assert len(_fc._decision_cache) == 0
