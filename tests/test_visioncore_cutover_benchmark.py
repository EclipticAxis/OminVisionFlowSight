"""VisionCore 接管基准（benchmark/benchmark_visioncore_cutover.py）单元测试。

覆盖：
  - 指标纯函数：百分位 / 帧时延统计（p50/p95/p99、空输入占位）；
  - 配置校验（slots / stride / warmup / duration 非法值）；
  - JSON schema 顶层结构、config/measurement/git 字段类型；
  - 双模式真实小回放（FileFrameSource → CaptureStage → submit_core_frame
    → 真实 run 循环，YOLO 桩化、矩形检测真实）：
      * 双模式都产出信号帧，processed == submitted；
      * stride 相位：frames_hit / frames_skipped 按每 slot 实际 frame_id
        独立相位计数正确（含非重合多 slot 回归与 throttle 拒绝不挂起）；
      * warmup 帧不计入时延统计；
      * 确定性输入 → 双模式检测一致（consistent=true，几何零差异）；
      * measurement.scope="orchestration" 明确标注非模型推理；
  - soak 短时长模式（duration 模式循环回放到时长截止）；
  - git_info 容错：git 失败时 dirty 为 None（JSON null）而非 False，
    并可区分"确定干净"（False）与"有改动"（True）；
  - --compact 聚合摘要模式：省略每模式 snapshot.per_frame，保留快照
    元数据与 comparison；
  - CLI main()：--output 落盘 JSON 可被重新加载并过 schema（含 --compact）。
  - --real-model 模型 provenance：流式 SHA-256 / 大小 / 原始路径写入报告，
    repeat 每次与顶层保留同一身份，orchestration 模式明确为 null。

不依赖摄像头 / GPU / 真实模型文件（YOLO 主推理桩化为返回 []）。

运行: venv/Scripts/python.exe -m pytest tests/test_visioncore_cutover_benchmark.py
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from benchmark import benchmark_visioncore_cutover as bvc  # noqa: E402


# ---------------------------------------------------------------------------
# fixtures
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def qapp():
    from PyQt6.QtWidgets import QApplication

    app = QApplication.instance()
    return app if app is not None else QApplication([])


@pytest.fixture(scope="module")
def report_small(qapp, tmp_path_factory):
    """一次完整的双模式小回放（2 slot x 8 帧，stride=2，warmup=2）。"""
    cfg = bvc.BenchmarkConfig(frames=8, slots=2, stride=2, warmup=2)
    workdir = tmp_path_factory.mktemp("bench_small")
    return bvc.run_benchmark(cfg, workdir=workdir)


# ---------------------------------------------------------------------------
# 指标纯函数
# ---------------------------------------------------------------------------

def test_percentile_known_values():
    data = [float(i) for i in range(1, 101)]  # 1..100
    assert bvc._percentile(data, 50) == pytest.approx(50.5)
    assert bvc._percentile(data, 95) == pytest.approx(95.05)
    assert bvc._percentile(data, 99) == pytest.approx(99.01)
    assert bvc._percentile(data, 0) == pytest.approx(1.0)
    assert bvc._percentile(data, 100) == pytest.approx(100.0)


def test_percentile_single_element():
    assert bvc._percentile([0.42], 99) == pytest.approx(0.42)


def test_percentile_empty_raises():
    with pytest.raises(ValueError):
        bvc._percentile([], 50)


def test_latency_stats_metrics():
    # 100 帧时延：1..100 ms → 已知 p50/p95/p99
    lat = [i / 1000.0 for i in range(1, 101)]
    stats = bvc.latency_stats(lat)
    assert stats["count"] == 100
    assert stats["mean"] == pytest.approx(0.0505)
    assert stats["p50"] == pytest.approx(0.0505)
    assert stats["p95"] == pytest.approx(0.09505)
    assert stats["p99"] == pytest.approx(0.09901)
    assert stats["min"] == pytest.approx(0.001)
    assert stats["max"] == pytest.approx(0.100)


def test_latency_stats_empty_is_placeholder():
    stats = bvc.latency_stats([])
    assert stats["count"] == 0
    assert stats["p50"] is None and stats["mean"] is None


def test_reservoir_is_bounded_and_deterministic():
    import random

    left, right = [], []
    rng_left, rng_right = random.Random(7), random.Random(7)
    for population in range(1, 101):
        bvc._append_reservoir(left, population / 1000, population, rng_left, 8)
        bvc._append_reservoir(right, population / 1000, population, rng_right, 8)
    assert len(left) == len(right) == 8
    assert left == right


# ---------------------------------------------------------------------------
# 配置校验
# ---------------------------------------------------------------------------

def test_config_validate_rejects_bad_values():
    with pytest.raises(ValueError):
        bvc.BenchmarkConfig(slots=0).validate()
    with pytest.raises(ValueError):
        bvc.BenchmarkConfig(slots=5).validate()
    with pytest.raises(ValueError):
        bvc.BenchmarkConfig(stride=0).validate()
    with pytest.raises(ValueError):
        bvc.BenchmarkConfig(warmup=-1).validate()
    with pytest.raises(ValueError):
        bvc.BenchmarkConfig(duration_s=0.0).validate()
    with pytest.raises(ValueError):
        bvc.BenchmarkConfig(compact="yes").validate()


def test_config_defaults_are_valid():
    bvc.BenchmarkConfig().validate()


# ---------------------------------------------------------------------------
# JSON schema 结构
# ---------------------------------------------------------------------------

REQUIRED_TOP = {"schema_version", "git", "config", "measurement",
                "modes", "comparison"}


def _check_mode_block(m: dict):
    required = {"mode", "pipeline_enabled", "frames_submitted",
                "frames_processed", "frames_hit", "frames_skipped",
                "wall_time_s", "fps", "latency_s", "snapshot"}
    assert required <= set(m)
    lat = m["latency_s"]
    assert {"count", "mean", "p50", "p95", "p99", "min", "max"} <= set(lat)
    assert m["wall_time_s"] > 0
    assert m["fps"] > 0
    assert len(m["snapshot"]["per_frame"]) == m["frames_processed"]


def test_report_top_level_schema(report_small):
    assert REQUIRED_TOP <= set(report_small)
    assert report_small["schema_version"] == bvc.SCHEMA_VERSION
    git = report_small["git"]
    assert isinstance(git["revision"], str) and len(git["revision"]) >= 7
    assert isinstance(git["branch"], str) and git["branch"]
    cfg = report_small["config"]
    assert cfg["inference_stub"] is True and cfg["real_model"] is None
    assert cfg["slots"] == 2 and cfg["stride"] == 2 and cfg["warmup"] == 2
    # 明确报告测量编排开销而非模型推理
    assert report_small["measurement"]["scope"] == "orchestration"
    assert any("编排开销" in n for n in report_small["measurement"]["notes"])


def test_report_mode_blocks_schema(report_small):
    for mode in ("legacy", "pipeline"):
        assert mode in report_small["modes"]
        _check_mode_block(report_small["modes"][mode])
    assert report_small["modes"]["legacy"]["pipeline_enabled"] is False
    assert report_small["modes"]["pipeline"]["pipeline_enabled"] is True
    assert report_small["modes"]["pipeline"]["pipeline_fallback_count"] == 0


def test_report_includes_bounded_memory_measurements(report_small):
    for mode in ("legacy", "pipeline"):
        memory = report_small["modes"][mode]["memory"]
        assert memory["sample_count"] >= 2
        assert memory["start_rss_bytes"] > 0
        assert memory["end_rss_bytes"] > 0
        assert memory["peak_rss_bytes"] >= memory["end_rss_bytes"]
        assert memory["delta_rss_bytes"] == (
            memory["end_rss_bytes"] - memory["start_rss_bytes"]
        )
        assert memory["scope"]
        assert memory["baseline"] == "post_warmup"
        assert "不等于内存泄漏证明" in memory["note"]


def test_pipeline_stage_and_worker_profiling(report_small):
    profiling = report_small["modes"]["pipeline"]["profiling"]
    assert {
        "detect", "track", "shared_postprocess", "targets", "events",
    } <= set(profiling["stage_latency_s"])
    assert all(
        item["count"] > 0 for item in profiling["stage_latency_s"].values()
    )
    # C1 门控：inference_stub 配置 person 关闭（rectangle-only），
    # Pipeline 命中帧与 Legacy 一致——不再调用 _run_inference /
    # tracker.update / update_appearance；共享后处理仍每命中帧一次。
    worker = profiling["worker_latency_s"]
    assert worker.get("_run_inference", {}).get("count", 0) == 0
    assert worker.get("tracker.update", {}).get("count", 0) == 0
    assert worker.get("tracker.update_appearance", {}).get("count", 0) == 0
    assert worker["_postprocess_slot_detections"]["count"] > 0
    # 双模式对齐：Legacy 同样无推理 / tracker 采样
    legacy_worker = report_small["modes"]["legacy"]["profiling"]["worker_latency_s"]
    assert legacy_worker.get("_run_inference", {}).get("count", 0) == 0
    assert legacy_worker.get("tracker.update", {}).get("count", 0) == 0


def test_worker_probe_counts_are_not_nested(report_small):
    mode = report_small["modes"]["pipeline"]
    # C1 后 stub 配置（person 关）不再产生 _run_inference 采样；改用
    # 每命中帧恰好一次的共享后处理探针验证计数不嵌套。
    assert mode["profiling"]["worker_latency_s"]["_postprocess_slot_detections"]["count"] == (
        mode["frames_hit"] + report_small["config"]["warmup"]
    )


def test_stage_probe_counts_are_not_nested(report_small):
    mode = report_small["modes"]["pipeline"]
    expected = mode["frames_hit"] + report_small["config"]["warmup"]
    for name in ("detect", "track", "shared_postprocess", "targets", "events"):
        assert mode["profiling"]["stage_latency_s"][name]["count"] == expected


def test_slots_only_stage_probe_does_not_nest():
    class SlotsStage:
        __slots__ = ()

        def process(self):
            return object()

    first, second = SlotsStage(), SlotsStage()
    profiler = bvc.Profiler()
    for stage in (first, second):
        profiler._wrap(stage, "process", profiler.stage_values, "slots")
    first.process()
    second.process()
    assert len(profiler.stage_values["slots"]) == 2
    profiler.restore()


def test_repeat_aggregates_independent_runs(qapp, tmp_path):
    cfg = bvc.BenchmarkConfig(frames=2, slots=1, stride=1, warmup=1, repeat=2)
    report = bvc.run_benchmark(cfg, workdir=tmp_path)
    assert report["schema_version"] == "1.4"
    assert report["config"]["repeat"] == 2
    assert len(report["repetitions"]) == 2
    assert report["aggregate"]["repeat"] == 2
    assert report["aggregate"]["strategy"] == "median_of_independent_runs"
    assert report["aggregate"]["modes"]["pipeline"]["fps_median"] > 0
    assert report["modes"]["pipeline"]["fps"] == (
        report["aggregate"]["modes"]["pipeline"]["fps_median"]
    )
    assert report["comparison"]["consistent"] is True
    json.dumps(report)  # 不得因 repetitions 自引用而循环
    assert report["repetitions"][0]["measurement"]["mode_order"] == ["legacy", "pipeline"]
    assert report["repetitions"][1]["measurement"]["mode_order"] == ["pipeline", "legacy"]
    for repetition in report["repetitions"]:
        assert repetition["modes"]["pipeline"]["snapshot"]["per_frame_omitted"] is True


def test_benchmark_restores_inferworker_class_patches(qapp, tmp_path):
    from ai.inference import InferWorker

    original_init = InferWorker._initialize_backend
    original_warmup = InferWorker._warmup
    cfg = bvc.BenchmarkConfig(frames=2, slots=1, stride=1, warmup=1)
    bvc.run_benchmark(cfg, workdir=tmp_path)
    assert InferWorker._initialize_backend is original_init
    assert InferWorker._warmup is original_warmup


# ---------------------------------------------------------------------------
# 双模式回放行为
# ---------------------------------------------------------------------------

def test_both_modes_process_every_submitted_frame(report_small):
    for mode in ("legacy", "pipeline"):
        m = report_small["modes"][mode]
        assert m["frames_processed"] == m["frames_submitted"] > 0


def test_stride_phase_hit_skip_counts(report_small):
    # 每 slot 提交 frames=8 帧，stride=2，相位 1 起：偶数相位命中 → 4 中 4 跳
    for mode in ("legacy", "pipeline"):
        m = report_small["modes"][mode]
        assert m["frames_submitted"] == 8 * 2  # 2 slot
        assert m["frames_hit"] == 4 * 2
        assert m["frames_skipped"] == 4 * 2
        assert m["frames_hit"] + m["frames_skipped"] == m["frames_submitted"]


def test_stride_phase_non_coincident_multi_slot(qapp, tmp_path):
    """P1-2 回归：多 slot 相位不重合时必须按每 slot 实际 frame_id 计数。

    frames=3, slots=4, stride=2, warmup=0：每 slot 接受 frame_id 1,2,3，
    仅 id=2 命中 → 每 slot hit=1 / skip=2 → 全局 hit=4 / skip=8。
    旧的全局 submitted 公式会给出 hit=6 / skip=6，本用例即其失败证据。
    """
    cfg = bvc.BenchmarkConfig(frames=3, slots=4, stride=2, warmup=0)
    report = bvc.run_benchmark(cfg, workdir=tmp_path)
    for mode in ("legacy", "pipeline"):
        m = report["modes"][mode]
        assert m["frames_submitted"] == 3 * 4
        assert m["frames_hit"] == 4
        assert m["frames_skipped"] == 8
        assert m["frames_hit"] + m["frames_skipped"] == m["frames_submitted"]
        assert m["frames_processed"] == m["frames_submitted"]


def test_rejected_submission_does_not_hang(qapp, tmp_path, monkeypatch):
    """P1-2：提交未被接受（throttle 拒绝）时不挂起等待信号，计入 frames_rejected。"""

    real_build_worker = bvc.build_worker

    def _throttled_build_worker(cfg):
        worker = real_build_worker(cfg)
        worker._startup_guard_until = 0.0    # 关闭 startup guard，走 target interval
        worker._target_ai_interval = 3600.0  # 任意相邻提交都会被 throttle 拒绝
        orig_register = worker.register_slot

        def _register_then_seed(slot_id):
            orig_register(slot_id)
            # register_slot 会清空节流记忆；重新预置上次提交时刻，
            # 使该 slot 的第一次提交也被拒绝
            worker._last_submit_ts_by_slot[slot_id] = time.monotonic()

        worker.register_slot = _register_then_seed
        return worker

    monkeypatch.setattr(bvc, "build_worker", _throttled_build_worker)
    cfg = bvc.BenchmarkConfig(frames=3, slots=2, stride=2, warmup=1)
    report = bvc.run_benchmark(cfg, workdir=tmp_path)
    for mode in ("legacy", "pipeline"):
        m = report["modes"][mode]
        assert m["frames_rejected"] > 0
        assert m["frames_submitted"] == 0
        assert m["frames_hit"] == 0 and m["frames_skipped"] == 0
        assert m["frames_hit"] + m["frames_skipped"] == m["frames_submitted"]


def test_warmup_excluded_from_latency_stats(report_small):
    # warmup=2/槽 × 2 槽被丢弃：时延样本数 = 测量窗 submitted（16），不是 24
    for mode in ("legacy", "pipeline"):
        m = report_small["modes"][mode]
        assert m["latency_s"]["count"] == m["frames_processed"]


def test_deterministic_input_modes_consistent(report_small):
    cmp_res = report_small["comparison"]
    assert cmp_res["ran_both"] is True
    assert cmp_res["frames_compared"] > 0
    # 确定性合成帧 + 同配置 → 双模式检出完全一致
    assert cmp_res["consistent"] is True
    assert cmp_res["mismatch_frames"] == 0
    assert cmp_res["max_position_delta"] < cmp_res["position_tolerance"]


def test_detections_actually_produced(report_small):
    # 矩形检测链路为真实实现：命中帧必须有检出（否则基准测的是空转）
    for mode in ("legacy", "pipeline"):
        snaps = report_small["modes"][mode]["snapshot"]["per_frame"]
        assert all(s["det_count"] == 1 for s in snaps), (
            f"{mode}: 存在无检出帧（矩形应每帧检出 1 个）"
        )


def test_compare_runs_flags_geometry_mismatch():
    legacy = {"snapshot": {"per_frame": [
        {"slot": 0, "det_count": 1, "geometry": [[0.1, 0.1, 0.2, 0.2]]},
    ]}}
    pipeline = {"snapshot": {"per_frame": [
        {"slot": 0, "det_count": 1, "geometry": [[0.5, 0.1, 0.6, 0.2]]},
    ]}}
    res = bvc.compare_runs(legacy, pipeline)
    assert res["consistent"] is False
    assert res["mismatch_frames"] == 1
    assert res["max_position_delta"] == pytest.approx(0.4)


def test_compare_runs_flags_detection_count_mismatch():
    legacy = {"snapshot": {"per_frame": [
        {"slot": 0, "det_count": 2, "geometry": []},
    ]}}
    pipeline = {"snapshot": {"per_frame": [
        {"slot": 0, "det_count": 1, "geometry": []},
    ]}}
    res = bvc.compare_runs(legacy, pipeline)
    assert res["consistent"] is False
    assert res["mismatch_frames"] == 1


# ---------------------------------------------------------------------------
# git_info 容错（P2-2）
# ---------------------------------------------------------------------------

class _FakeCompleted:
    def __init__(self, stdout: str, returncode: int = 0):
        self.stdout = stdout
        self.returncode = returncode


def _fake_git_run_factory(status_stdout=None, status_returncode=0):
    """按 git 子命令分流的伪 subprocess.run；status_stdout=None 表示整体失败。"""

    def _fake_run(cmd, **kwargs):
        args = list(cmd)[1:]
        if args[:2] == ["rev-parse", "HEAD"]:
            return _FakeCompleted("abc123def4567890\n")
        if args[:2] == ["rev-parse", "--abbrev-ref"]:
            return _FakeCompleted("main\n")
        if args[:2] == ["status", "--porcelain"]:
            if status_stdout is None:
                return _FakeCompleted("", returncode=status_returncode)
            return _FakeCompleted(status_stdout)
        return _FakeCompleted("", returncode=1)

    return _fake_run


def test_git_info_dirty_is_none_when_git_fails(monkeypatch):
    """git 完全不可用时 dirty 必须是 None（JSON null），不得回退 False。"""

    def _boom(*args, **kwargs):
        raise OSError("git not found")

    monkeypatch.setattr(bvc.subprocess, "run", _boom)
    info = bvc.git_info()
    assert info["dirty"] is None
    assert info["revision"] == "unknown"
    assert info["short"] == "unknown"
    assert info["branch"] == "unknown"


def test_git_info_dirty_is_none_when_status_fails(monkeypatch):
    monkeypatch.setattr(
        bvc.subprocess, "run",
        _fake_git_run_factory(status_stdout=None, status_returncode=128),
    )
    info = bvc.git_info()
    assert info["dirty"] is None
    # revision/branch 成功路径不受影响
    assert info["revision"] == "abc123def4567890"
    assert info["branch"] == "main"


def test_git_info_dirty_distinguishes_clean_and_dirty(monkeypatch):
    monkeypatch.setattr(bvc.subprocess, "run",
                        _fake_git_run_factory(status_stdout=""))
    info = bvc.git_info()
    assert info["dirty"] is False
    assert info["short"] == "abc123de"

    dirty_run = _fake_git_run_factory(status_stdout=" M benchmark/x.py\n")
    monkeypatch.setattr(bvc.subprocess, "run", dirty_run)
    assert bvc.git_info()["dirty"] is True


# ---------------------------------------------------------------------------
# soak（duration）模式
# ---------------------------------------------------------------------------

def test_soak_duration_mode_runs_and_reports(qapp, tmp_path):
    cfg = bvc.BenchmarkConfig(frames=8, slots=1, stride=1, warmup=1,
                              duration_s=0.5)
    report = bvc.run_benchmark(cfg, workdir=tmp_path)
    assert report["config"]["duration_s"] == 0.5
    assert any("soak" in n for n in report["measurement"]["notes"])
    for mode in ("legacy", "pipeline"):
        m = report["modes"][mode]
        # 0.5s 内应处理相当多帧（编排开销毫秒级），且按 duration 截止
        assert m["frames_processed"] > 10
        assert m["wall_time_s"] >= cfg.duration_s - 0.05
        assert m["latency_s"]["count"] == m["frames_processed"]
    # soak 双模式帧数可能不同（时间截止），但重叠前缀必须一致
    assert report["comparison"]["consistent"] is True


def test_soak_metrics_and_snapshots_are_bounded(qapp, tmp_path, monkeypatch):
    monkeypatch.setattr(bvc, "SOAK_LATENCY_SAMPLE_LIMIT", 8)
    monkeypatch.setattr(bvc, "SOAK_SNAPSHOT_PREFIX_LIMIT", 4)
    cfg = bvc.BenchmarkConfig(
        frames=8, slots=1, stride=1, warmup=1, duration_s=0.3,
    )
    report = bvc.run_benchmark(cfg, workdir=tmp_path)
    for mode in ("legacy", "pipeline"):
        m = report["modes"][mode]
        total = m["frames_processed"]
        assert total > 8
        latency = m["latency_s"]
        assert latency["count"] == latency["sample_size"] == 8
        assert latency["population_count"] == total
        assert latency["sampling"] == "deterministic_reservoir"
        snapshot = m["snapshot"]
        assert len(snapshot["per_frame"]) == snapshot["captured_frames"] == 4
        assert snapshot["total_frames"] == total
        assert snapshot["strategy"] == "prefix"
        assert snapshot["truncated"] is True
        assert m["wall_time_s"] < 1.0  # deadline 与 wall 不得混用时间纪元
    assert report["comparison"]["frames_compared"] == 4


def test_profiler_preserves_production_pipeline_run(qapp, tmp_path):
    from visioncore.pipeline import Pipeline

    original_run = Pipeline.run
    original_add_stage = Pipeline.add_stage
    cfg = bvc.BenchmarkConfig(frames=2, slots=1, stride=1, warmup=1)
    bvc.run_benchmark(cfg, workdir=tmp_path)
    assert Pipeline.run is original_run
    assert Pipeline.add_stage is original_add_stage


# ---------------------------------------------------------------------------
# --compact 聚合摘要模式（P3-3）
# ---------------------------------------------------------------------------

def test_compact_mode_omits_per_frame_but_keeps_comparison(qapp, tmp_path):
    cfg = bvc.BenchmarkConfig(frames=6, slots=2, stride=2, warmup=1,
                              compact=True)
    report = bvc.run_benchmark(cfg, workdir=tmp_path)
    assert report["schema_version"] == bvc.SCHEMA_VERSION
    assert report["config"]["compact"] is True
    assert any("--compact" in n for n in report["measurement"]["notes"])
    cmp_res = report["comparison"]
    # comparison 在内存基于完整快照完成，不得因输出省略而退化
    assert cmp_res["ran_both"] is True
    assert cmp_res["frames_compared"] > 0
    assert cmp_res["consistent"] is True
    for mode in ("legacy", "pipeline"):
        m = report["modes"][mode]
        snap = m["snapshot"]
        assert "per_frame" not in snap
        assert snap["per_frame_omitted"] is True
        assert {"strategy", "captured_frames", "total_frames",
                "truncated", "per_frame_omitted"} <= set(snap)
        # 快照元数据仍与聚合指标自洽
        assert snap["total_frames"] == m["frames_processed"] > 0
        assert snap["captured_frames"] > 0


def test_compare_runs_tolerates_omitted_per_frame():
    legacy = {"frames_processed": 3,
              "snapshot": {"total_frames": 3, "per_frame_omitted": True}}
    pipeline = {"frames_processed": 3,
                "snapshot": {"total_frames": 3, "per_frame_omitted": True}}
    res = bvc.compare_runs(legacy, pipeline)
    assert res["frames_compared"] == 0
    assert res["consistent"] is False
    assert res["notes"]


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def test_cli_writes_loadable_json(qapp, tmp_path, capsys):
    out = tmp_path / "report.json"
    rc = bvc.main(["--frames", "6", "--warmup", "1", "--slots", "1",
                   "--stride", "1", "--output", str(out), "--tag", "pytest"])
    assert rc == 0
    data = json.loads(out.read_text(encoding="utf-8"))
    assert REQUIRED_TOP <= set(data)
    assert data["config"]["tag"] == "pytest"
    # stdout 同样打印 JSON（机器可读输出契约）
    printed = json.loads(capsys.readouterr().out)
    assert printed["schema_version"] == bvc.SCHEMA_VERSION


def test_cli_compact_flag_writes_summary_json(qapp, tmp_path, capsys):
    out = tmp_path / "compact.json"
    rc = bvc.main(["--frames", "6", "--warmup", "1", "--slots", "1",
                   "--stride", "1", "--compact", "--output", str(out)])
    assert rc == 0
    data = json.loads(out.read_text(encoding="utf-8"))
    assert data["schema_version"] == bvc.SCHEMA_VERSION
    assert data["config"]["compact"] is True
    assert "per_frame" not in data["modes"]["legacy"]["snapshot"]
    assert "per_frame" not in data["modes"]["pipeline"]["snapshot"]
    # comparison 仍基于完整内存快照产出
    assert data["comparison"]["frames_compared"] > 0
    assert data["comparison"]["consistent"] is True


def test_make_frame_deterministic():
    a = bvc.make_frame(0, 3)
    b = bvc.make_frame(0, 3)
    c = bvc.make_frame(1, 3)
    import numpy as np
    assert np.array_equal(a, b), "同 slot 同帧必须逐字节一致"
    assert not np.array_equal(a, c), "不同 slot 的几何必须不同"


# ---------------------------------------------------------------------------
# 模型文件 provenance（--real-model 记录模型内容身份，不依赖 git clean）
# ---------------------------------------------------------------------------

def _fake_mode_result(mode: str) -> dict:
    """绕过真实模型加载的最小 run_mode 结果（仅供 provenance 测试）。"""
    return {
        "mode": mode,
        "pipeline_enabled": mode == "pipeline",
        "pipeline_fallback_count": 0,
        "frames_submitted": 2,
        "frames_processed": 2,
        "frames_hit": 2,
        "frames_skipped": 0,
        "frames_rejected": 0,
        "wall_time_s": 0.1,
        "fps": 20.0,
        "latency_s": {
            "count": 2, "mean": 0.01, "p50": 0.01,
            "p95": 0.02, "p99": 0.02, "min": 0.01, "max": 0.02,
        },
        "memory": {
            "start_rss_bytes": 1000, "end_rss_bytes": 1100,
            "peak_rss_bytes": 1100, "delta_rss_bytes": 100,
            "sample_count": 2,
        },
        "profiling": {},
        "snapshot": {
            "per_frame": [
                {"slot": 0, "det_count": 0, "geometry": []},
                {"slot": 0, "det_count": 0, "geometry": []},
            ],
            "strategy": "all", "captured_frames": 2,
            "total_frames": 2, "truncated": False,
        },
    }


def _stub_run_mode(monkeypatch):
    """桩掉 run_mode，避免 provenance 测试真的加载 YOLO 模型。"""
    monkeypatch.setattr(
        bvc, "run_mode",
        lambda mode, cfg, paths, qapp: _fake_mode_result(mode),
    )


def test_model_file_provenance_hashes_and_sizes(tmp_path):
    import hashlib

    payload = bytes(range(256)) * 10
    model = tmp_path / "tiny-model.bin"
    model.write_bytes(payload)
    prov = bvc.model_file_provenance(str(model))
    assert prov == {
        "path": str(model),
        "size_bytes": len(payload),
        "sha256": hashlib.sha256(payload).hexdigest(),
    }


def test_model_file_provenance_preserves_relative_path(tmp_path, monkeypatch):
    import hashlib

    monkeypatch.chdir(tmp_path)
    payload = b"relative-model-bytes"
    (tmp_path / "tiny.pt").write_bytes(payload)
    prov = bvc.model_file_provenance("tiny.pt")
    # path 原样保留用户传入的相对路径，不转绝对路径（不写用户目录）
    assert prov["path"] == "tiny.pt"
    assert prov["size_bytes"] == len(payload)
    assert prov["sha256"] == hashlib.sha256(payload).hexdigest()


def test_model_file_provenance_none_in_orchestration():
    assert bvc.model_file_provenance(None) is None


def test_report_records_model_provenance(qapp, tmp_path, monkeypatch):
    import hashlib

    payload = b"fake-model-bytes-for-hash-only"
    model = tmp_path / "tiny.pt"
    model.write_bytes(payload)
    _stub_run_mode(monkeypatch)
    cfg = bvc.BenchmarkConfig(frames=2, slots=1, stride=1, warmup=1,
                              real_model=str(model))
    report = bvc.run_benchmark(cfg, workdir=tmp_path)
    assert report["schema_version"] == bvc.SCHEMA_VERSION  # schema 版本不变
    assert report["measurement"]["scope"] == "model_inference"
    assert report["model_provenance"] == {
        "path": str(model),
        "size_bytes": len(payload),
        "sha256": hashlib.sha256(payload).hexdigest(),
    }
    json.dumps(report)


def test_repeat_report_keeps_model_provenance(qapp, tmp_path, monkeypatch):
    import hashlib

    payload = b"repeat-model-identity"
    model = tmp_path / "tiny.pt"
    model.write_bytes(payload)
    _stub_run_mode(monkeypatch)
    cfg = bvc.BenchmarkConfig(frames=2, slots=1, stride=1, warmup=1,
                              repeat=2, real_model=str(model))
    report = bvc.run_benchmark(cfg, workdir=tmp_path)
    expected = {
        "path": str(model),
        "size_bytes": len(payload),
        "sha256": hashlib.sha256(payload).hexdigest(),
    }
    assert report["schema_version"] == "1.4"
    # 顶层与每次重复都保留同一模型身份
    assert report["model_provenance"] == expected
    assert len(report["repetitions"]) == 2
    for repetition in report["repetitions"]:
        assert repetition["model_provenance"] == expected
    json.dumps(report)


def test_report_rejects_model_changed_during_benchmark(qapp, tmp_path, monkeypatch):
    import pytest

    model = tmp_path / "mutable.pt"
    model.write_bytes(b"before-benchmark")

    def _mutating_run_mode(mode, cfg, paths, qapp):
        if mode == "legacy":
            model.write_bytes(b"after-benchmark")
        return _fake_mode_result(mode)

    monkeypatch.setattr(bvc, "run_mode", _mutating_run_mode)
    cfg = bvc.BenchmarkConfig(
        frames=2, slots=1, stride=1, warmup=1, real_model=str(model)
    )
    with pytest.raises(RuntimeError, match="模型文件.*发生变化"):
        bvc.run_benchmark(cfg, workdir=tmp_path)


def test_orchestration_report_provenance_is_none(report_small):
    assert report_small["model_provenance"] is None


def test_benchmark_main_script_reexports_evidence_helpers():
    """共享 helper 迁移后，原 bvc 名称仍引用同一函数对象。"""
    from benchmark import evidence

    assert bvc.git_info is evidence.git_info
    assert bvc.model_file_provenance is evidence.model_file_provenance
