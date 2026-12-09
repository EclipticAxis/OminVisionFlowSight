r"""VisionCore 接管准备：Legacy / Pipeline 双模式性能 A/B 与 soak 基准。

目的
====
为 VisionCore 接管（cutover）提供**本地可复现**的性能对照数据：同一批
确定性合成帧（黑底 + 移动白色矩形，与
``tests/test_file_source_replay_integration.py`` 对拍用例同源）、同一
InferWorker 配置、同一 stride / slot 布局，分别以 Legacy
（``set_pipeline_enabled(False)``）与 Pipeline
（``set_pipeline_enabled(True)``）模式真实回放，输出机器可读 JSON。

默认完全不依赖摄像头 / GPU / 真实模型文件：YOLO 主推理被桩化为
``[]``（仅矩形检测链路为真实生产实现），因此**默认测的是编排开销**
（FileFrameSource → CaptureStage → submit_core_frame → run 循环 →
detection_ready 信号投递的端到端帧时延），**不是模型推理性能**。
JSON 中 ``measurement.scope == "orchestration"`` 明确标注这一点；
只有显式传入 ``--real-model <path>`` 时才切换为
``"model_inference"``（此时数字包含真实模型在当前硬件上的推理耗时，
但仍不声称任何 GPU 结论）。本工具只报告测量结果，不产出性能结论。

用法
====
    venv\Scripts\python.exe benchmark\benchmark_visioncore_cutover.py
    venv\Scripts\python.exe benchmark\benchmark_visioncore_cutover.py \
        --frames 120 --slots 4 --stride 2 --warmup 10 \
        --output benchmark/results/cutover/cutover_ab.json
    # soak：按持续时间循环回放（源 loop=True），忽略 --frames
    venv\Scripts\python.exe benchmark\benchmark_visioncore_cutover.py \
        --duration 300 --output benchmark/results/cutover/cutover_soak.json
    # 真实模型（显式 opt-in；数字含模型推理，硬件相关）
    venv\Scripts\python.exe benchmark\benchmark_visioncore_cutover.py \
        --real-model models/yolo26s.pt --frames 60
    # 聚合摘要：省略每模式逐帧快照，只留聚合指标与双模式对比
    venv\Scripts\python.exe benchmark\benchmark_visioncore_cutover.py \
        --compact --frames 120

输出 JSON schema（schema_version "1.3"）
=======================================
{
  "schema_version": "1.3",
  "git":     {"revision", "short", "branch", "dirty"},
  "model_provenance": null | {"path", "size_bytes", "sha256"},
  "config":  {"frames", "slots", "stride", "warmup", "duration_s",
              "seed", "real_model", "inference_stub", "tag", "compact"},
  "measurement": {"scope": "orchestration" | "model_inference",
                  "notes": [ ... 明确说明测了什么、没测什么 ... ]},
  "modes": {
    "<legacy|pipeline>": {
      "frames_submitted", "frames_processed", "frames_hit",
      "frames_skipped", "frames_rejected", "wall_time_s", "fps",
      "latency_s": {"count", "mean", "p50", "p95", "p99", "min", "max"},
      "memory": {"start_rss_bytes", "end_rss_bytes", "peak_rss_bytes",
                 "delta_rss_bytes", "sample_count", "scope", "note"},
      "snapshot": {"per_frame": [{"slot", "det_count", "geometry": [[x1,y1,x2,y2], ...]}]}
                    # compact=true 时省略 per_frame，仅留元数据（comparison 不受影响）
    }
  },
  "comparison": {"ran_both", "frames_compared", "consistent",
                 "mismatch_frames", "max_position_delta", "notes"}
}

帧时延口径
==========
t0 = ``submit_core_frame`` 调用前的 perf_counter；信号回调内记录 t1；
latency = t1 - t0（含提交锁、队列等待、处理与跨线程信号投递）。
warmup 帧照常回放但不计入时延统计。

hit / skip 口径
===============
``frames_hit`` / ``frames_skipped`` 按**每 slot 实际被接受的 frame_id**
独立相位统计：Worker 每次接受 ``submit_core_frame`` 后该 slot 自增
frame_id（1 起），``frame_id % stride == 0`` 为命中帧（真正跑推理），
其余为跳帧（卡尔曼预测填充）。测量窗从 warmup 结束后逐 slot 重置
计数再汇总；**不得用全局 submitted 推算**——多 slot 相位不重合时
旧公式会把别的 slot 的命中帧错算进来。提交被 throttle 拒绝
（frame_id 未推进）计入 ``frames_rejected``：该帧不产生信号，
也不挂起等待。

soak 模式下 FPS 与帧数仍使用全量；时延百分位使用固定种子的有界蓄水池
样本，几何一致性只比较固定长度前缀。JSON 分别记录 population_count、
sample_size、captured_frames/total_frames 与 truncated，不把采样冒充全量。
每模式另记录测量窗 RSS start/end/peak/delta；peak 是窗口采样峰值，不是
进程历史峰值。内存趋势只用于门槛证据，不等于泄漏证明。
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import random
import shutil
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass
from dataclasses import replace as dataclass_replace
from statistics import median
from pathlib import Path

if sys.platform == "win32":
    # Windows 中文系统默认 GBK 控制台：避免 JSON / 中文说明乱码
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

SCHEMA_VERSION = "1.3"

# 与 tests/test_file_source_replay_integration.py 相同的高对比几何参数
# （IoU 匹配稳定、track 不分裂，且已在真实帧对拍中验证可检出）。
FRAME_W, FRAME_H = 320, 240
RECT_W, RECT_H = 90, 70
SLOT_GEOMETRY = {
    0: (30, 60, 8, 4),
    1: (40, 110, 10, 2),
    2: (20, 30, 6, 6),
    3: (50, 140, 12, 3),
}
MAX_SLOTS = 4
# soak 必须有界内存：时延用确定性蓄水池，几何对比保留固定前缀。
SOAK_LATENCY_SAMPLE_LIMIT = 4096
SOAK_SNAPSHOT_PREFIX_LIMIT = 1024
# 检出框归一化容差（与回放对拍测试一致）
POS_TOL = 0.05


# ---------------------------------------------------------------------------
# 配置
# ---------------------------------------------------------------------------

@dataclass
class BenchmarkConfig:
    """一次基准运行的全部确定性输入。"""

    frames: int = 60                # 每 slot 测量窗帧数（duration 模式忽略）
    slots: int = 2                  # 1..4
    stride: int = 2                 # infer_stride
    warmup: int = 5                 # 每 slot 预热帧数（不计入时延）
    duration_s: float | None = None  # 可选 soak 时长；设置后循环回放到时长耗尽
    seed: int = 20261208
    real_model: str | None = None   # 默认 None → 桩化 YOLO，只测编排开销
    tag: str | None = None
    compact: bool = False           # True → 省略每模式 snapshot.per_frame，
                                    # 只提交聚合摘要（comparison 不受影响）
    repeat: int = 1                 # 独立 A/B 次数；>1 时强制 compact
    alternate_order: bool = True    # 重复时交替首发，降低同进程顺序偏差

    def validate(self) -> None:
        if not 1 <= self.slots <= MAX_SLOTS:
            raise ValueError(f"slots 必须在 1..{MAX_SLOTS}，得到 {self.slots}")
        if self.frames < 1 and self.duration_s is None:
            raise ValueError("frames 必须 >= 1")
        if self.stride < 1:
            raise ValueError("stride 必须 >= 1")
        if self.warmup < 0:
            raise ValueError("warmup 必须 >= 0")
        if self.duration_s is not None and self.duration_s <= 0:
            raise ValueError("duration 必须 > 0")
        if not isinstance(self.compact, bool):
            raise ValueError("compact 必须是 bool")
        if self.repeat < 1:
            raise ValueError("repeat 必须 >= 1")
        if not isinstance(self.alternate_order, bool):
            raise ValueError("alternate_order 必须是 bool")


# ---------------------------------------------------------------------------
# 小工具：指标 / git
# ---------------------------------------------------------------------------

def _percentile(sorted_values: list[float], pct: float) -> float:
    """线性插值百分位（pct ∈ [0,100]），输入必须已升序排序。"""
    if not sorted_values:
        raise ValueError("percentile of empty sequence")
    if len(sorted_values) == 1:
        return float(sorted_values[0])
    rank = (pct / 100.0) * (len(sorted_values) - 1)
    lo = int(rank)
    hi = min(lo + 1, len(sorted_values) - 1)
    frac = rank - lo
    return float(sorted_values[lo] + (sorted_values[hi] - sorted_values[lo]) * frac)


def latency_stats(latencies: list[float]) -> dict:
    """帧时延（秒）统计；空列表返回 count=0 的占位结构。"""
    if not latencies:
        return {"count": 0, "mean": None, "p50": None, "p95": None,
                "p99": None, "min": None, "max": None}
    ordered = sorted(latencies)
    return {
        "count": len(ordered),
        "mean": float(sum(ordered) / len(ordered)),
        "p50": _percentile(ordered, 50),
        "p95": _percentile(ordered, 95),
        "p99": _percentile(ordered, 99),
        "min": float(ordered[0]),
        "max": float(ordered[-1]),
    }


def _append_reservoir(
    values: list[float], value: float, population_count: int,
    rng: random.Random, limit: int,
) -> None:
    """以确定性蓄水池保存全量总体中的有界样本（population 从 1 起）。"""
    if population_count < 1:
        raise ValueError("population_count 必须从 1 开始")
    if limit < 1:
        raise ValueError("reservoir limit 必须 >= 1")
    if len(values) < limit:
        values.append(value)
        return
    index = rng.randrange(population_count)
    if index < limit:
        values[index] = value


def git_info(repo: Path = ROOT) -> dict:
    """采集 git revision / 分支 / 脏标记。

    git 命令失败时 revision/short/branch 回退 "unknown"；dirty 回退
    None（JSON null）——"无法判断"不得与"确定干净"（False）混淆。
    """
    def _git(*args: str) -> str | None:
        """成功返回 stripped stdout（可能为空串），任何失败返回 None。"""
        try:
            out = subprocess.run(
                ["git", *args], cwd=str(repo), capture_output=True, text=True,
                timeout=10,
            )
        except (OSError, subprocess.SubprocessError):
            return None
        if out.returncode != 0:
            return None
        return out.stdout.strip()

    revision = _git("rev-parse", "HEAD")
    status = _git("status", "--porcelain", "--untracked-files=no")
    untracked = _git("ls-files", "--others", "--exclude-standard")
    return {
        "revision": revision or "unknown",
        "short": (revision[:8] if revision else "unknown"),
        "branch": _git("rev-parse", "--abbrev-ref", "HEAD") or "unknown",
        "dirty": (len(status) > 0) if status is not None else None,
        "untracked_count": (
            len([line for line in untracked.splitlines() if line.strip()])
            if untracked is not None else None
        ),
    }


def model_file_provenance(model_path: str | None) -> dict | None:
    """流式计算模型文件自身 provenance：path / size_bytes / sha256。

    仅在 --real-model 显式启用时记录；orchestration（桩化）模式返回
    None。``path`` 原样保留用户传入写法（绝对路径也会记录，入库/公开
    artifact 推荐相对路径）；SHA-256 按 1 MiB 块流式读取，内存占用与
    模型大小无关。报告记录的是模型文件内容身份，不依赖 git clean。
    """
    if model_path is None:
        return None
    digest = hashlib.sha256()
    size = 0
    with open(model_path, "rb") as fh:
        while True:
            chunk = fh.read(1 << 20)
            if not chunk:
                break
            digest.update(chunk)
            size += len(chunk)
    return {
        "path": model_path,
        "size_bytes": size,
        "sha256": digest.hexdigest(),
    }


def process_rss() -> tuple[int | None, str]:
    """返回当前进程 RSS（bytes）与测量范围；不可用时返回 (None, scope)。"""
    try:
        import psutil

        return int(psutil.Process().memory_info().rss), "psutil_process_rss"
    except ImportError:
        if sys.platform == "win32":
            # 不伪造 Windows 内存数据；--require-memory 会据此拒绝签收。
            return None, "psutil_unavailable"
    try:
        with open("/proc/self/statm", encoding="utf-8") as statm:
            resident_pages = int(statm.read().split()[1])
        return resident_pages * os.sysconf("SC_PAGE_SIZE"), "linux_proc_statm"
    except (OSError, ValueError, IndexError):
        pass
    try:
        import resource

        # ru_maxrss 是历史高水位而非当前 RSS，不能用于 start/end 增量。
        return None, "ru_maxrss_not_current_rss"
    except (ImportError, OSError, ValueError):
        return None, "unavailable"


class ProcessMemoryTracker:
    """测量窗内有界 RSS 采样；peak 是窗口采样峰值，不是进程历史峰值。"""

    def __init__(self) -> None:
        self.start: int | None = None
        self.end: int | None = None
        self.peak: int | None = None
        self.sample_count = 0
        self.scope = "unavailable"
        self._last_sample = 0.0

    def sample(self, *, force: bool = False) -> None:
        now = time.monotonic()
        if not force and now - self._last_sample < 0.25:
            return
        value, scope = process_rss()
        if value is None:
            self.scope = scope
            return
        if self.start is None:
            self.start = value
        self.end = value
        self.peak = value if self.peak is None else max(self.peak, value)
        self.scope = scope
        self.sample_count += 1
        self._last_sample = now

    def reset_baseline(self) -> None:
        """warmup 后将当前 RSS 设为测量基线，排除模型首次加载成本。"""
        self.start = self.end
        self.peak = self.end

    def report(self) -> dict:
        delta = (
            self.end - self.start
            if self.start is not None and self.end is not None
            else None
        )
        return {
            "start_rss_bytes": self.start,
            "end_rss_bytes": self.end,
            "peak_rss_bytes": self.peak,
            "delta_rss_bytes": delta,
            "sample_count": self.sample_count,
            "scope": self.scope,
            "baseline": "post_warmup",
            "note": "同进程 warmup 后测量窗 RSS 趋势；不等于内存泄漏证明。",
        }


class Profiler:
    """Benchmark-local Pipeline/Worker 计时，全部 monkeypatch 必须成对恢复。"""

    def __init__(self) -> None:
        self.stage_values: dict[str, list[float]] = {}
        self.worker_values: dict[str, list[float]] = {}
        self._originals: list[tuple[object, str, object]] = []
        self._wrapped: set[tuple[int, str]] = set()
        self._pipeline_original = None

    @staticmethod
    def _record(values: dict[str, list[float]], name: str, duration: float) -> None:
        values.setdefault(name, []).append(float(duration))

    def _wrap(self, obj: object, name: str, bucket: dict[str, list[float]], label: str) -> None:
        key = (id(obj), name)
        if key in self._wrapped:
            return
        original = getattr(obj, name)

        def timed(*args, **kwargs):
            start = time.perf_counter()
            try:
                return original(*args, **kwargs)
            finally:
                self._record(bucket, label, time.perf_counter() - start)

        try:
            setattr(obj, name, timed)
        except (AttributeError, TypeError):
            target = type(obj)
            class_key = (id(target), name)
            if class_key in self._wrapped:
                return
            class_original = getattr(target, name)
            profiler = self

            def timed_class(self, *args, **kwargs):
                start = time.perf_counter()
                try:
                    return class_original(self, *args, **kwargs)
                finally:
                    profiler._record(bucket, label, time.perf_counter() - start)

            try:
                setattr(target, name, timed_class)
            except (AttributeError, TypeError):
                return
            self._originals.append((target, name, class_original))
            self._wrapped.add(class_key)
        else:
            self._wrapped.add(key)
            self._originals.append((obj, name, original))

    def instrument_worker(self, worker, slot: int) -> None:
        for name in ("_run_inference", "_postprocess_slot_detections", "_denoise_frame"):
            self._wrap(worker, name, self.worker_values, name)
        tracker = worker._trackers.get(slot)
        if tracker is not None:
            self._wrap(tracker, "update", self.worker_values, "tracker.update")
            self._wrap(
                tracker, "update_appearance", self.worker_values,
                "tracker.update_appearance",
            )

    def instrument_pipeline(self) -> None:
        from visioncore.pipeline import Pipeline

        self._pipeline_original = Pipeline.add_stage
        profiler = self

        def profiled_add_stage(pipeline, stage):
            # 只包装 Stage.process；生产 Pipeline.run（含 DEBUG 守卫）原样执行。
            profiler._wrap(stage, "process", profiler.stage_values, stage.name)
            return profiler._pipeline_original(pipeline, stage)

        Pipeline.add_stage = profiled_add_stage

    def restore(self) -> None:
        from visioncore.pipeline import Pipeline

        if self._pipeline_original is not None:
            Pipeline.add_stage = self._pipeline_original
        for obj, name, original in reversed(self._originals):
            setattr(obj, name, original)
        self._originals.clear()
        self._wrapped.clear()

    def report(self) -> dict:
        return {
            "stage_latency_s": {
                name: latency_stats(values) for name, values in self.stage_values.items()
            },
            "worker_latency_s": {
                name: latency_stats(values) for name, values in self.worker_values.items()
            },
        }


# ---------------------------------------------------------------------------
# 确定性合成帧
# ---------------------------------------------------------------------------

def make_frame(slot_id: int, index: int, seed: int = 20261208) -> np.ndarray:
    """第 slot 槽第 index 帧：黑底（含 seeded 微小传感器噪声）+ 确定性白色矩形。"""
    base_x, base_y, step_x, step_y = SLOT_GEOMETRY[slot_id % MAX_SLOTS]
    x = base_x + index * step_x
    y = base_y + index * step_y
    frame = np.zeros((FRAME_H, FRAME_W, 3), dtype=np.uint8)
    # σ=3/255 的 seeded 高斯噪声：验证对检测的稳健性，不改变确定性
    rng = np.random.default_rng(seed + slot_id * 100003 + index)
    noise = rng.normal(0, 3.0, size=(FRAME_H, FRAME_W, 3))
    frame = np.clip(noise, 0, 255).astype(np.uint8)
    frame[y:y + RECT_H, x:x + RECT_W] = (255, 255, 255)
    return frame


def _write_npz(path: Path, frames: list[np.ndarray]) -> Path:
    """按 docs/file-frame-source.md 契约写 .npz（N,H,W,3 uint8 RGB）。"""
    np.savez(str(path), frames=np.stack(frames, axis=0))
    return path


# ---------------------------------------------------------------------------
# Worker 构造（默认桩化模型，绝不触碰摄像头 / GPU / 模型文件）
# ---------------------------------------------------------------------------

def build_worker(cfg: BenchmarkConfig):
    """构造真实 InferWorker；real_model 为 None 时桩化 YOLO 主推理。

    真实组件：FileFrameSource / CaptureStage / Pipeline / run 循环 /
    RectangleDetector / RectangleTracker / DetectionTracker / TargetManager。
    桩化组件（仅 inference_stub 模式）：``_initialize_backend`` /
    ``_warmup`` / ``_run_inference``（返回 []，即"无 person"）。
    类级 patch 在 run_mode 的 finally 中恢复。
    """
    from ai.inference import InferWorker

    if cfg.real_model is None:
        InferWorker._initialize_backend = lambda self, model_path=None: None
        InferWorker._warmup = lambda self: None

    worker = InferWorker(
        model_path=cfg.real_model,
        conf=0.25,
        infer_stride=cfg.stride,
        backend="cpu",
    )
    # 禁用 debug HTTP 上报（与既有对拍测试一致）
    worker._debug_emit_reports = 20
    worker._debug_submit_reports = 20
    worker._debug_infer_reports = 20
    if cfg.real_model is None:
        # YOLO 主推理替身：Pipeline DetectorStage 适配器无条件调用
        # _run_inference，必须阻断其加载真实模型；矩形检测链路不经过该方法。
        worker._run_inference = lambda frame: []
        # Pipeline 适配器 health_check 探针要求 _model 非 None（不加载模型）
        worker._model = object()
        # 仅开启矩形检测：Legacy 命中帧不进入 YOLO 分支，矩形为唯一检测来源
        worker.set_person_detection_enabled(False)
    worker.set_rectangle_detection_enabled(True)
    return worker


# ---------------------------------------------------------------------------
# 单模式回放运行
# ---------------------------------------------------------------------------

def _wait_for_detection(
    pending: dict[int, int], wait_loops: dict[int, object], slot: int, timeout_s: float,
) -> bool:
    """用 Qt 事件循环等待 detection_ready，回调负责唤醒对应 slot。"""
    from PyQt6.QtCore import QEventLoop, QTimer

    loop = QEventLoop()
    wait_loops[slot] = loop
    if pending[slot] == 0:
        wait_loops.pop(slot, None)
        return True
    timer = QTimer()
    timer.setSingleShot(True)
    timer.timeout.connect(loop.quit)
    timer.start(max(1, int(timeout_s * 1000)))
    loop.exec()
    wait_loops.pop(slot, None)
    return pending[slot] == 0


def run_mode(mode: str, cfg: BenchmarkConfig, paths: dict[int, Path],
             qapp) -> dict:
    """以指定模式（"legacy" / "pipeline"）回放一组 npz，采集性能指标。

    返回机器可读 dict（见模块 docstring 的 schema）。同时采集逐帧检测
    快照（归一化几何），供双模式一致性对比；快照只存归一化 float，
    soak 长跑的内存占用有界。
    """
    if mode not in ("legacy", "pipeline"):
        raise ValueError(f"mode 必须是 legacy/pipeline，得到 {mode!r}")
    from ai.inference import InferWorker
    from visioncore.pipeline import Pipeline, PipelineContext
    from visioncore.pipeline.stages import CaptureStage
    from visioncore.source.file_source import FileFrameSource

    pipeline_enabled = mode == "pipeline"
    soak = cfg.duration_s is not None
    slot_ids = list(range(cfg.slots))

    # 必须先捕获真实类方法，再让 build_worker 做默认模式的类级桩化；
    # 否则 finally 会把桩本身当成“原函数”恢复，污染同进程后续测试。
    patched = cfg.real_model is None
    orig_init = getattr(InferWorker, "_initialize_backend", None)
    orig_warmup = getattr(InferWorker, "_warmup", None)
    worker = build_worker(cfg)
    worker.set_pipeline_enabled(pipeline_enabled)
    # 基准必须测声明的模式，不能在中途自动回退后仍把 Legacy 数字标成 Pipeline。
    worker.set_pipeline_auto_fallback(False)
    profiler = Profiler()
    profiler.instrument_pipeline()
    memory = ProcessMemoryTracker()
    memory.sample(force=True)

    latencies: list[float] = []           # 全量或有界蓄水池时延样本（秒）
    snapshots: list[dict] = []            # 全量或有界前缀几何快照
    latency_population = 0
    reservoir_rng = random.Random(cfg.seed)
    # P1-2：hit/skip 按每 slot 实际被接受的 frame_id 独立相位统计，
    # 不能用全局 submitted 推算（多 slot 相位不重合会算错）。
    slot_frame_id: dict[int, int] = {s: 0 for s in slot_ids}  # 最近被接受的 frame_id
    slot_hit: dict[int, int] = {s: 0 for s in slot_ids}
    slot_skip: dict[int, int] = {s: 0 for s in slot_ids}
    counters = {"processed": 0, "submitted": 0,
                "attempts": 0, "rejected": 0}
    pending: dict[int, int] = {s: 0 for s in slot_ids}
    wait_loops: dict[int, object] = {}
    measuring = {"active": False}  # False = warmup 窗，丢弃时延/快照/相位计数

    def _on_detection(slot_id, detections):
        nonlocal latency_population
        wait_loop = wait_loops.pop(slot_id, None)
        if wait_loop is not None:
            wait_loop.quit()
        t1 = time.perf_counter()
        pending[slot_id] -= 1
        if not measuring["active"]:
            return
        counters["processed"] += 1
        latency_population += 1
        latency = t1 - _on_detection._t0[slot_id]
        if soak:
            _append_reservoir(
                latencies, latency, latency_population,
                reservoir_rng, SOAK_LATENCY_SAMPLE_LIMIT,
            )
        else:
            latencies.append(latency)
        if not soak or len(snapshots) < SOAK_SNAPSHOT_PREFIX_LIMIT:
            snapshots.append({
                "slot": slot_id,
                "det_count": len(detections),
                "geometry": [
                    [float(d["x1"]), float(d["y1"]), float(d["x2"]), float(d["y2"])]
                    for d in detections
                ],
            })

    _on_detection._t0 = {s: 0.0 for s in slot_ids}

    sources: dict[int, FileFrameSource] = {}
    pipelines: dict[int, Pipeline] = {}
    worker_started = False

    def _last_accepted_frame_id(slot: int) -> int | None:
        """提交后该 slot 实际被接受的 frame_id；未被接受（frame_id 未推进）返回 None。"""
        with worker._lock:
            buf = worker._buffers.get(slot)
            fid = buf.frame_id if buf is not None else 0
        return fid if fid > slot_frame_id[slot] else None

    def _submit(slot: int) -> None:
        context = pipelines[slot].run(PipelineContext.empty())
        if context.metadata.get("capture.eof"):
            return
        frame = context.frame
        assert frame is not None
        _on_detection._t0[slot] = time.perf_counter()
        counters["attempts"] += 1
        # 先挂账再提交：worker 线程极快产出信号时回调只可能把 pending
        # 减回 0，绝不出现 -1；拒绝路径再回滚，计数不变量不依赖时序。
        pending[slot] += 1
        worker.submit_core_frame(slot, frame)
        fid = _last_accepted_frame_id(slot)
        if fid is None:
            # 提交未被接受（throttle 拒绝等）：不会产出信号，不得挂起等待
            pending[slot] -= 1
            counters["rejected"] += 1
            return
        slot_frame_id[slot] = fid
        if measuring["active"]:
            counters["submitted"] += 1
            if fid % cfg.stride == 0:
                slot_hit[slot] += 1
            else:
                slot_skip[slot] += 1
        # 有界等待该帧信号：保证逐帧背靠背，队列不积压
        assert _wait_for_detection(
            pending, wait_loops, slot, timeout_s=60.0 if cfg.real_model else 5.0,
        ), (
            f"[{mode}] slot{slot} 第 {counters['attempts']} 次提交"
            f"（frame_id={fid}）未在超时内产出信号"
        )
        memory.sample()

    wall0 = wall1 = 0.0
    try:
        for slot in slot_ids:
            sources[slot] = FileFrameSource(
                str(paths[slot]), source_id=f"bench-slot{slot}", loop=soak,
            )
            pipeline = Pipeline()
            pipeline.add_stage(CaptureStage(sources[slot]))
            pipeline.initialize()
            pipelines[slot] = pipeline
            worker.register_slot(slot)
            profiler.instrument_worker(worker, slot)

        worker.detection_ready.connect(_on_detection)
        worker.start()
        worker_started = True

        # ---- warmup：照常回放，丢弃时延与快照，让 tracker / 管线进入稳态
        measuring["active"] = False
        for _ in range(cfg.warmup):
            for slot in slot_ids:
                _submit(slot)
        memory.sample(force=True)
        memory.reset_baseline()

        # ---- 测量窗（warmup 后逐 slot 相位计数随 measuring 开启自然生效，
        #      无需再重置全局 submitted）
        measuring["active"] = True
        wall0 = time.perf_counter()
        if soak:
            deadline = time.monotonic() + float(cfg.duration_s)
            while time.monotonic() < deadline:
                for slot in slot_ids:
                    _submit(slot)
        else:
            for _ in range(cfg.frames):
                for slot in slot_ids:
                    _submit(slot)
        # 等测量窗最后一帧的信号全部落账（_submit 已逐帧有界等待）
        wall1 = time.perf_counter()
        memory.sample(force=True)
    finally:
        measuring["active"] = False
        try:
            worker.detection_ready.disconnect(_on_detection)
        except (TypeError, RuntimeError):
            pass
        if worker_started:
            worker.stop()
        for pl in pipelines.values():
            try:
                pl.shutdown()
            except Exception:  # noqa: BLE001 - 清理路径不掩蔽主结果
                pass
        if patched:
            InferWorker._initialize_backend = orig_init
            InferWorker._warmup = orig_warmup
        profiler.restore()

    # 每 slot 独立相位汇总：frame_id % stride == 0 的命中帧才真跑推理
    frames_hit = sum(slot_hit.values())
    frames_skipped = sum(slot_skip.values())
    wall_s = wall1 - wall0
    processed = counters["processed"]
    latency = latency_stats(latencies)
    if soak:
        latency.update({
            "sampling": "deterministic_reservoir",
            "sample_size": len(latencies),
            "population_count": latency_population,
        })
    return {
        "mode": mode,
        "pipeline_enabled": worker._pipeline_enabled,
        "pipeline_fallback_count": worker._pipeline_fallback_count,
        "frames_submitted": counters["submitted"],
        "frames_processed": processed,
        "frames_hit": frames_hit,
        "frames_skipped": frames_skipped,
        "frames_rejected": counters["rejected"],
        "wall_time_s": wall_s,
        "fps": (processed / wall_s) if wall_s > 0 and processed else 0.0,
        "latency_s": latency,
        "memory": memory.report(),
        "profiling": profiler.report(),
        "snapshot": {
            "per_frame": snapshots,
            "strategy": "prefix" if soak else "all",
            "captured_frames": len(snapshots),
            "total_frames": processed,
            "truncated": len(snapshots) < processed,
        },
    }


# ---------------------------------------------------------------------------
# 双模式一致性对比
# ---------------------------------------------------------------------------

def compare_runs(legacy: dict, pipeline: dict,
                 pos_tol: float = POS_TOL) -> dict:
    """对比两次运行的逐帧检测快照（归一化几何，pos_tol 容差）。

    返回一致性结论；只在双模式都跑过时调用。任何帧数 / 检出数 /
    几何超差都记为不一致，但不抛出——对比结果是数据，不是断言。
    """
    notes: list[str] = []
    # compact 模式省略 per_frame：.get 容错，对比退化为空（notes 说明）
    a = legacy["snapshot"].get("per_frame") or []
    b = pipeline["snapshot"].get("per_frame") or []
    n = min(len(a), len(b))
    total_a = legacy.get("frames_processed", len(a))
    total_b = pipeline.get("frames_processed", len(b))
    if total_a != total_b:
        notes.append(
            f"两模式总信号帧数不同 legacy={total_a} pipeline={total_b}，"
            f"几何快照只对比重叠前缀 {n} 帧"
        )
    if n == 0:
        notes.append("没有可对比的几何快照")
    mismatch_frames = 0
    max_delta = 0.0
    for i in range(n):
        fa, fb = a[i], b[i]
        if fa["slot"] != fb["slot"] or fa["det_count"] != fb["det_count"]:
            mismatch_frames += 1
            continue
        for ga, gb in zip(fa["geometry"], fb["geometry"]):
            delta = max(abs(x - y) for x, y in zip(ga, gb))
            max_delta = max(max_delta, delta)
            if delta > pos_tol:
                mismatch_frames += 1
                break
    consistent = mismatch_frames == 0 and n > 0
    return {
        "ran_both": True,
        "frames_compared": n,
        "lengths_matched": total_a == total_b,
        "consistent": consistent,
        "mismatch_frames": mismatch_frames,
        "max_position_delta": max_delta,
        "position_tolerance": pos_tol,
        "notes": notes,
    }


# ---------------------------------------------------------------------------
# 顶层入口
# ---------------------------------------------------------------------------

def _run_benchmark_once(
    cfg: BenchmarkConfig, workdir: Path | None = None,
    mode_order: list[str] | None = None,
) -> dict:
    """按配置跑一次（或双模式）基准，返回完整 JSON 结构。"""
    cfg.validate()
    from PyQt6.QtWidgets import QApplication

    qapp = QApplication.instance() or QApplication([])
    # 在模型加载前固定内容身份；成功测量后再复核，防止运行中换模型。
    model_provenance = model_file_provenance(cfg.real_model)

    scope = "orchestration" if cfg.real_model is None else "model_inference"
    notes = [
        "帧时延口径：submit_core_frame 前的 perf_counter → detection_ready "
        "回调内的 perf_counter，含提交锁、队列等待、处理与跨线程信号投递。",
    ]
    if scope == "orchestration":
        notes.append(
            "inference_stub=true：YOLO 主推理被桩化为返回 []（无模型文件、"
            "无 GPU/摄像头参与）。本结果测量的是采集→管线→调度的编排开销，"
            "不代表任何模型推理性能，不得据此得出 VisionCore 性能结论。"
        )
        notes.append(
            "主推理无人时可能触发 person_conf=0 健康回退；该状态与日志保留，"
            "解释 FPS/p95 时不得忽略。"
        )
    else:
        notes.append(
            f"inference_stub=false：使用真实模型 {cfg.real_model}，数字包含"
            "当前硬件上的完整推理耗时；跨硬件/跨后端不可直接比较，"
            "本工具不声称 GPU 结论。"
        )
    if cfg.duration_s is not None:
        notes.append(
            f"soak 模式：源 loop=True 循环回放，测量窗按 --duration "
            f"{cfg.duration_s}s 截止，frames 参数被忽略。FPS/帧数使用全量；"
            f"时延百分位使用至多 {SOAK_LATENCY_SAMPLE_LIMIT} 个确定性蓄水池样本，"
            f"几何一致性使用至多 {SOAK_SNAPSHOT_PREFIX_LIMIT} 帧前缀。"
        )
    if cfg.compact:
        notes.append(
            "--compact：comparison 在内存基于完整逐帧快照完成后，输出省略每模式 "
            "snapshot.per_frame，仅保留 snapshot 元数据与聚合指标。"
        )

    # 生成确定性输入（双模式共用同一批文件，消除输入差异）
    owns_tmp = workdir is None
    tmp = workdir or Path(tempfile.mkdtemp(prefix="visioncore_bench_"))
    # 每槽文件需覆盖 warmup + 测量窗；soak 模式 loop=True 回绕不受帧数限制
    frames_per_slot = (cfg.warmup + cfg.frames
                       if cfg.duration_s is None
                       else max(cfg.warmup + cfg.frames, 8))
    paths = {
        slot: _write_npz(
            tmp / f"bench_slot{slot}.npz",
            [make_frame(slot, i, cfg.seed) for i in range(frames_per_slot)],
        )
        for slot in range(cfg.slots)
    }

    modes_to_run = mode_order or ["legacy", "pipeline"]
    if sorted(modes_to_run) != ["legacy", "pipeline"]:
        raise ValueError(f"非法 mode_order: {modes_to_run}")
    results: dict[str, dict] = {}
    try:
        for mode in modes_to_run:
            results[mode] = run_mode(mode, cfg, paths, qapp)
    finally:
        if owns_tmp:
            shutil.rmtree(tmp, ignore_errors=True)

    if model_provenance is not None and model_file_provenance(
        cfg.real_model
    ) != model_provenance:
        raise RuntimeError("真实模型文件在 benchmark 运行期间发生变化，证据无效")

    # comparison 必须基于内存中的完整快照先完成，再按 compact 剥离输出
    comparison = compare_runs(results["legacy"], results["pipeline"])
    if cfg.compact:
        for mode_result in results.values():
            snapshot = dict(mode_result["snapshot"])
            snapshot.pop("per_frame", None)
            snapshot["per_frame_omitted"] = True
            mode_result["snapshot"] = snapshot
    report = {
        "schema_version": SCHEMA_VERSION,
        "git": git_info(),
        "model_provenance": model_provenance,
        "config": {
            "frames": cfg.frames,
            "slots": cfg.slots,
            "stride": cfg.stride,
            "warmup": cfg.warmup,
            "duration_s": cfg.duration_s,
            "seed": cfg.seed,
            "real_model": cfg.real_model,
            "inference_stub": cfg.real_model is None,
            "tag": cfg.tag,
            "compact": cfg.compact,
            "repeat": cfg.repeat,
            "alternate_order": cfg.alternate_order,
        },
        "measurement": {
            "scope": scope,
            "notes": notes,
            "timing": {
                "wait_strategy": "qt_event_loop",
                "latency_clock": "perf_counter",
                "wall_clock": "perf_counter",
                "deadline_clock": "monotonic",
                "note": "FPS 受轮询量子影响；短样本需结合 min_latency_samples 与重复测量解读。",
            },
            "mode_order": modes_to_run,
            "memory_execution": "legacy_then_pipeline_same_process",
        },
        "modes": results,
        "comparison": comparison,
    }
    return report


def _aggregate_repetitions(reports: list[dict]) -> dict:
    """保留全部单次报告，另附中位数汇总；gate 逐次判定而非只看均值。"""
    base = copy.deepcopy(reports[-1])
    base["schema_version"] = "1.4"
    base["repetitions"] = reports
    aggregate_modes = {}

    def _memory_growth(run):
        memory = run["memory"]
        start, delta = memory.get("start_rss_bytes"), memory.get("delta_rss_bytes")
        if not start or delta is None:
            return None
        return delta / start

    for mode in ("legacy", "pipeline"):
        runs = [report["modes"][mode] for report in reports]
        deltas = [run["memory"].get("delta_rss_bytes") for run in runs]
        deltas = [value for value in deltas if value is not None]
        growths = [_memory_growth(run) for run in runs]
        growths = [value for value in growths if value is not None]
        aggregate_modes[mode] = {
            "fps_median": float(median(run["fps"] for run in runs)),
            "wall_time_s_median": float(median(run["wall_time_s"] for run in runs)),
            "latency_p50_s_median": float(median(
                run["latency_s"]["p50"] for run in runs
            )),
            "latency_p95_s_median": float(median(
                run["latency_s"]["p95"] for run in runs
            )),
            "latency_p99_s_median": float(median(
                run["latency_s"]["p99"] for run in runs
            )),
            "memory_delta_rss_bytes_max": max(deltas) if deltas else None,
            "memory_growth_ratio_max": max(growths) if growths else None,
        }
    comparisons = [report["comparison"] for report in reports]
    for mode, aggregate in aggregate_modes.items():
        top = base["modes"][mode]
        # 顶层也使用聚合值，避免末次运行与 aggregate 同名不同义。
        top["fps"] = aggregate["fps_median"]
        top["wall_time_s"] = aggregate["wall_time_s_median"]
        top["latency_s"]["p50"] = aggregate["latency_p50_s_median"]
        top["latency_s"]["p95"] = aggregate["latency_p95_s_median"]
        top["latency_s"]["p99"] = aggregate["latency_p99_s_median"]
        top["latency_s"]["aggregation"] = "median_of_independent_runs"
        top["pipeline_fallback_count"] = sum(
            report["modes"][mode]["pipeline_fallback_count"] for report in reports
        )
        top["memory"]["delta_rss_bytes_max"] = aggregate["memory_delta_rss_bytes_max"]
        top["memory"]["growth_ratio_max"] = aggregate["memory_growth_ratio_max"]
        top["memory"]["aggregation"] = "max_growth_across_runs"
        top["frame_accounting"] = "last_run_only"
    base["comparison"] = {
        "ran_both": True,
        "frames_compared": sum(item["frames_compared"] for item in comparisons),
        "lengths_matched": all(item["lengths_matched"] for item in comparisons),
        "consistent": all(item["consistent"] for item in comparisons),
        "mismatch_frames": sum(item["mismatch_frames"] for item in comparisons),
        "max_position_delta": max(item["max_position_delta"] for item in comparisons),
        "position_tolerance": comparisons[0]["position_tolerance"],
        "notes": ["consistent 要求每次独立 A/B 都一致，未用中位数掩盖单次失败。"],
    }
    base["config"]["repeat"] = len(reports)
    base["aggregate"] = {
        "strategy": "median_of_independent_runs",
        "repeat": len(reports),
        "modes": aggregate_modes,
    }
    base["measurement"]["aggregation"] = "median_of_independent_runs"
    base["measurement"]["notes"].append(
        "repeat>1：每次独立 A/B 都保留并逐次过 gate；汇总 FPS/p95 使用中位数，"
        "内存使用单次最大增长率。多次运行强制 compact。"
    )
    return base


def run_benchmark(cfg: BenchmarkConfig, workdir: Path | None = None) -> dict:
    cfg.validate()
    if cfg.repeat == 1:
        return _run_benchmark_once(cfg, workdir=workdir)
    reports = []
    root = workdir or Path(tempfile.mkdtemp(prefix="visioncore_bench_repeat_"))
    try:
        for index in range(cfg.repeat):
            run_dir = root / f"run_{index + 1:02d}"
            run_dir.mkdir(parents=True, exist_ok=True)
            order = (
                ["pipeline", "legacy"]
                if cfg.alternate_order and index % 2 == 1
                else ["legacy", "pipeline"]
            )
            reports.append(_run_benchmark_once(
                dataclass_replace(cfg, compact=True), workdir=run_dir,
                mode_order=order,
            ))
    finally:
        if workdir is None:
            shutil.rmtree(root, ignore_errors=True)
    return _aggregate_repetitions(reports)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="VisionCore 接管准备：Legacy/Pipeline 双模式性能 A/B 与 soak 基准",
    )
    parser.add_argument("--frames", type=int, default=60, help="每 slot 测量窗帧数")
    parser.add_argument("--slots", type=int, default=2, help="并行 slot 数 1..4")
    parser.add_argument("--stride", type=int, default=2, help="infer_stride")
    parser.add_argument("--warmup", type=int, default=5, help="每 slot 预热帧数（不计入时延）")
    parser.add_argument("--duration", type=float, default=None,
                        help="soak 时长（秒）；设置后循环回放至时长耗尽，忽略 --frames")
    parser.add_argument("--seed", type=int, default=20261208, help="合成帧噪声种子")
    parser.add_argument("--real-model", default=None, metavar="PATH",
                        help="显式启用真实模型推理（默认桩化，只测编排开销）")
    parser.add_argument("--output", default=None, metavar="PATH",
                        help="JSON 落盘路径（同时打印到 stdout）")
    parser.add_argument("--tag", default=None, help="本次运行的自由标签（写入 JSON）")
    parser.add_argument("--repeat", type=int, default=1,
                        help="独立 A/B 重复次数；>1 时强制 compact")
    parser.add_argument("--compact", action="store_true",
                        help="聚合摘要模式：JSON 省略每模式 snapshot.per_frame"
                             "（comparison 仍在内存基于完整快照完成）")
    args = parser.parse_args(argv)

    cfg = BenchmarkConfig(
        frames=args.frames, slots=args.slots, stride=args.stride,
        warmup=args.warmup, duration_s=args.duration, seed=args.seed,
        real_model=args.real_model, tag=args.tag, compact=args.compact,
        repeat=args.repeat,
    )
    report = run_benchmark(cfg)

    text = json.dumps(report, ensure_ascii=False, indent=2)
    print(text)
    if args.output:
        out = Path(args.output)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(text + "\n", encoding="utf-8")
        print(f"[written] {out}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
