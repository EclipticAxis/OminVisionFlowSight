"""Validate a VisionCore Legacy/Pipeline cutover report against release budgets.

The gate is deliberately separate from measurement: benchmark produces evidence,
this script decides whether that evidence satisfies an explicit acceptance policy.
Exit code 0 means all required checks pass; 1 means evidence/budget failure;
2 means the report or CLI arguments could not be evaluated.
"""
from __future__ import annotations

import argparse
import json
import math
import re
import sys
from pathlib import Path

SUPPORTED_REPORT_SCHEMAS = {"1.3", "1.4"}


def _check(name: str, passed: bool, actual, threshold=None, *, status=None) -> dict:
    return {
        "name": name,
        "passed": bool(passed),
        "status": status or ("pass" if passed else "fail"),
        "actual": actual,
        "threshold": threshold,
    }


def _finite_number(value) -> float | None:
    """Fail-closed 数值解析：只接受有限的 int/float（bool 除外）。

    字符串（如 "12.3"）、bool、None、NaN、inf 一律返回 None，
    绝不经过 float()/int() 被洗成可通过的数值。
    """
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    if not math.isfinite(value):
        return None
    return float(value)


def _model_provenance_check(report: dict, expected_sha256: str, name: str) -> dict:
    """校验真实模型内容身份；启用后缺失/错 scope/哈希不符均失败。"""
    provenance = report.get("model_provenance")
    actual_sha256 = (
        provenance.get("sha256") if isinstance(provenance, dict) else None
    )
    scope = (report.get("measurement") or {}).get("scope")
    matched = (
        scope == "model_inference"
        and isinstance(actual_sha256, str)
        and actual_sha256.lower() == expected_sha256
    )
    return _check(
        name,
        matched,
        {
            "scope": scope,
            "model_provenance": provenance,
        },
        {"expected_model_sha256": expected_sha256},
    )


def _evaluate_repetitions(report: dict, **options) -> dict:
    verdicts = [evaluate_report(item, **options) for item in report["repetitions"]]
    schema = report.get("schema_version")
    foundation_pass = all(
        check["passed"]
        for verdict in verdicts
        for check in verdict["checks"]
    )
    aggregate = report.get("aggregate") or {}
    aggregate_modes = aggregate.get("modes") or {}

    def metric(mode: str, aggregate_key: str, per_run_path: tuple):
        """Return (value, valid, raw)：优先 report 顶层聚合口径，否则逐次中位数。

        Fail-closed：字符串 / bool / NaN / inf / None / 缺失字段都不会经
        float() 洗成数值，也不会抛出未处理的 TypeError/KeyError；
        畸形数据令 valid=False，由上层检查判定失败。
        """
        aggregate_value = (aggregate_modes.get(mode) or {}).get(aggregate_key)
        if aggregate_value is not None:
            parsed = _finite_number(aggregate_value)
            return parsed, parsed is not None, aggregate_value
        from statistics import median

        raw_values = []
        for run in report["repetitions"]:
            node = (run.get("modes") or {}).get(mode) or {}
            for key in per_run_path:
                node = node.get(key) if isinstance(node, dict) else None
            raw_values.append(node)
        parsed_values = [_finite_number(value) for value in raw_values]
        if not parsed_values or any(value is None for value in parsed_values):
            return None, False, raw_values
        return float(median(parsed_values)), True, raw_values

    legacy_fps, legacy_fps_ok, legacy_fps_raw = metric("legacy", "fps_median", ("fps",))
    pipeline_fps, pipeline_fps_ok, pipeline_fps_raw = metric("pipeline", "fps_median", ("fps",))
    fps_metrics_ok = legacy_fps_ok and pipeline_fps_ok
    fps_actual = {
        "legacy_fps_median": legacy_fps if legacy_fps_ok else legacy_fps_raw,
        "pipeline_fps_median": pipeline_fps if pipeline_fps_ok else pipeline_fps_raw,
    }
    fps_floor = (
        legacy_fps * (1.0 - options["max_fps_regression"]) if fps_metrics_ok else None
    )
    aggregate_fps = _check(
        "aggregate_fps_regression",
        fps_metrics_ok and legacy_fps > 0 and pipeline_fps >= fps_floor,
        fps_actual,
        {"pipeline_min_fps": fps_floor, "max_regression": options["max_fps_regression"]},
    )
    legacy_p95, legacy_p95_ok, legacy_p95_raw = metric(
        "legacy", "latency_p95_s_median", ("latency_s", "p95"))
    pipeline_p95, pipeline_p95_ok, pipeline_p95_raw = metric(
        "pipeline", "latency_p95_s_median", ("latency_s", "p95"))
    p95_metrics_ok = legacy_p95_ok and pipeline_p95_ok
    p95_ceiling = (
        legacy_p95 * (1.0 + options["max_p95_regression"]) if p95_metrics_ok else None
    )
    aggregate_p95 = _check(
        "aggregate_p95_latency_regression",
        p95_metrics_ok and pipeline_p95 <= p95_ceiling,
        {
            "legacy_p95_s_median": legacy_p95 if legacy_p95_ok else legacy_p95_raw,
            "pipeline_p95_s_median": pipeline_p95 if pipeline_p95_ok else pipeline_p95_raw,
        },
        {"pipeline_max_p95_s": p95_ceiling, "max_regression": options["max_p95_regression"]},
    )
    # min_fps 与 FPS 回归同层处理：除逐次检查（随 repetition verdict 传播、
    # 保持每次全过）外，再对 report 顶层 aggregate/median 口径设一次发布级
    # 下限，两层都须通过，避免相对回归掩盖两种模式都很慢的情况。
    aggregate_min_fps = None
    if options.get("min_fps") is not None:
        min_fps = options["min_fps"]
        aggregate_min_fps = _check(
            "aggregate_min_fps",
            fps_metrics_ok
            and legacy_fps >= min_fps
            and pipeline_fps >= min_fps,
            fps_actual,
            {"min_fps": min_fps, "applies_to": ["legacy", "pipeline"], "scope": "aggregate"},
        )
    passed = (
        schema in SUPPORTED_REPORT_SCHEMAS
        and foundation_pass
        and aggregate_fps["passed"]
        and aggregate_p95["passed"]
        and (aggregate_min_fps is None or aggregate_min_fps["passed"])
    )
    checks = [
        _check("schema_version", schema in SUPPORTED_REPORT_SCHEMAS, schema,
               sorted(SUPPORTED_REPORT_SCHEMAS)),
        _check(
            "repetition_foundation", foundation_pass,
            {
                "repeat": len(verdicts),
                "failed_checks": [
                    check["name"]
                    for verdict in verdicts
                    for check in verdict["checks"]
                    if not check["passed"]
                ],
            },
            "每次所有检查均须通过；中位数仅作汇总，不能掩盖单次失败",
        ),
        aggregate_fps,
        aggregate_p95,
    ]
    if aggregate_min_fps is not None:
        checks.append(aggregate_min_fps)
    aggregate_model_provenance = None
    if options.get("expected_model_sha256") is not None:
        aggregate_model_provenance = _model_provenance_check(
            report,
            options["expected_model_sha256"],
            "aggregate_model_provenance",
        )
        checks.append(aggregate_model_provenance)
        passed = passed and aggregate_model_provenance["passed"]
    summary = {
        "total": len(checks),
        "pass": sum(check["status"] == "pass" for check in checks),
        "fail": sum(check["status"] == "fail" for check in checks),
        "not_measured": sum(v["summary"]["not_measured"] for v in verdicts),
        "repetitions_total": len(verdicts),
    }
    return {
        "schema_version": "1.1",
        "passed": passed,
        "summary": summary,
        "budget": verdicts[0]["budget"] if verdicts else options,
        "source": {
            "schema_version": schema,
            "scope": (report.get("measurement") or {}).get("scope"),
            "config": report.get("config"),
            "git": report.get("git"),
            "model_provenance": report.get("model_provenance"),
            "aggregate": report.get("aggregate"),
        },
        "checks": checks,
        "repetition_verdicts": verdicts,
    }


def evaluate_report(
    report: dict,
    *,
    max_fps_regression: float = 0.05,
    max_p95_regression: float = 0.10,
    max_memory_growth: float = 0.10,
    require_memory: bool = False,
    min_duration: float = 0.0,
    require_clean_git: bool = True,
    expected_revision: str | None = None,
    min_latency_samples: int = 30,
    min_fps: float | None = None,
    expected_model_sha256: str | None = None,
) -> dict:
    """Return a machine-readable acceptance verdict for one A/B report."""
    for name, value in (
        ("max_fps_regression", max_fps_regression),
        ("max_p95_regression", max_p95_regression),
        ("max_memory_growth", max_memory_growth),
    ):
        if value < 0:
            raise ValueError(f"{name} 必须 >= 0")
    if min_duration < 0:
        raise ValueError("min_duration 必须 >= 0")
    if min_latency_samples < 1:
        raise ValueError("min_latency_samples 必须 >= 1")
    if min_fps is not None and (not math.isfinite(min_fps) or min_fps < 0):
        raise ValueError("min_fps 必须为有限非负浮点数（None 表示不启用）")
    if expected_model_sha256 is not None:
        expected_model_sha256 = expected_model_sha256.strip().lower()
        if re.fullmatch(r"[0-9a-f]{64}", expected_model_sha256) is None:
            raise ValueError("expected_model_sha256 必须为 64 位十六进制 SHA-256")

    if report.get("repetitions"):
        return _evaluate_repetitions(
            report,
            max_fps_regression=max_fps_regression,
            max_p95_regression=max_p95_regression,
            max_memory_growth=max_memory_growth,
            require_memory=require_memory,
            min_duration=min_duration,
            require_clean_git=require_clean_git,
            expected_revision=expected_revision,
            min_latency_samples=min_latency_samples,
            min_fps=min_fps,
            expected_model_sha256=expected_model_sha256,
        )

    modes = report.get("modes") or {}
    legacy = modes.get("legacy") or {}
    pipeline = modes.get("pipeline") or {}
    comparison = report.get("comparison") or {}
    checks: list[dict] = []

    schema = report.get("schema_version")
    checks.append(_check(
        "schema_version", schema in SUPPORTED_REPORT_SCHEMAS, schema,
        sorted(SUPPORTED_REPORT_SCHEMAS),
    ))

    git = report.get("git") or {}
    dirty = git.get("dirty")
    revision = str(git.get("revision") or "unknown")
    if require_clean_git:
        # 发布口径：dirty 或未知（None）工作区一律不合格。
        if dirty is False:
            git_ok, git_status = True, "pass"
        else:
            git_ok, git_status = False, "fail"
    else:
        # 开发口径（--no-require-clean-git）：dirty/unknown 放行，
        # 但记为 not_measured，绝不声称已验证干净。
        if dirty is False:
            git_ok, git_status = True, "pass"
        else:
            git_ok, git_status = True, "not_measured"
    if expected_revision:
        expected = expected_revision.strip()
        revision_match = (
            len(expected) >= 7
            and revision != "unknown"
            and (revision.startswith(expected) or expected.startswith(revision))
        )
        git_ok = git_ok and revision_match
        if not revision_match:
            git_status = "fail"
    checks.append(_check(
        "git_provenance", git_ok,
        {
            "dirty": dirty,
            "revision": revision,
            "expected_revision": expected_revision,
        },
        {"require_clean_git": require_clean_git},
        status=git_status,
    ))
    if expected_model_sha256 is not None:
        checks.append(_model_provenance_check(
            report,
            expected_model_sha256,
            "model_provenance",
        ))

    consistent = bool(comparison.get("consistent")) and comparison.get("frames_compared", 0) > 0
    checks.append(_check(
        "comparison_consistent", consistent,
        {
            "consistent": comparison.get("consistent"),
            "frames_compared": comparison.get("frames_compared", 0),
        },
    ))

    frame_details = {}
    frames_ok = True
    for name, mode in (("legacy", legacy), ("pipeline", pipeline)):
        submitted = mode.get("frames_submitted", 0)
        processed = mode.get("frames_processed", 0)
        hit = mode.get("frames_hit", 0)
        skipped = mode.get("frames_skipped", 0)
        valid = submitted > 0 and processed == submitted and hit + skipped == submitted
        frames_ok = frames_ok and valid
        frame_details[name] = {
            "submitted": submitted,
            "processed": processed,
            "hit": hit,
            "skipped": skipped,
            "valid": valid,
        }
    checks.append(_check("frame_accounting", frames_ok, frame_details))

    checks.append(_check(
        "pipeline_mode_and_fallback",
        pipeline.get("pipeline_enabled") is True
        and legacy.get("pipeline_enabled") is False
        and pipeline.get("pipeline_fallback_count") == 0,
        {
            "legacy_enabled": legacy.get("pipeline_enabled"),
            "pipeline_enabled": pipeline.get("pipeline_enabled"),
            "pipeline_fallback_count": pipeline.get("pipeline_fallback_count"),
        },
        0,
    ))

    legacy_fps_raw = legacy.get("fps")
    pipeline_fps_raw = pipeline.get("fps")
    legacy_fps = _finite_number(legacy_fps_raw)
    pipeline_fps = _finite_number(pipeline_fps_raw)
    fps_metrics_ok = legacy_fps is not None and pipeline_fps is not None
    fps_floor = (
        legacy_fps * (1.0 - max_fps_regression) if fps_metrics_ok else None
    )
    checks.append(_check(
        "fps_regression",
        fps_metrics_ok and legacy_fps > 0 and pipeline_fps >= fps_floor,
        {
            "legacy_fps": legacy_fps if legacy_fps is not None else legacy_fps_raw,
            "pipeline_fps": pipeline_fps if pipeline_fps is not None else pipeline_fps_raw,
        },
        {"pipeline_min_fps": fps_floor, "max_regression": max_fps_regression},
    ))

    if min_fps is not None:
        checks.append(_check(
            "min_fps",
            fps_metrics_ok
            and legacy_fps >= min_fps
            and pipeline_fps >= min_fps,
            {"legacy_fps": legacy_fps_raw, "pipeline_fps": pipeline_fps_raw},
            {"min_fps": min_fps, "applies_to": ["legacy", "pipeline"]},
        ))

    legacy_p95_raw = (legacy.get("latency_s") or {}).get("p95")
    pipeline_p95_raw = (pipeline.get("latency_s") or {}).get("p95")
    legacy_p95 = _finite_number(legacy_p95_raw)
    pipeline_p95 = _finite_number(pipeline_p95_raw)
    latency_sample_count = int(min(
        _finite_number((legacy.get("latency_s") or {}).get("count")) or 0.0,
        _finite_number((pipeline.get("latency_s") or {}).get("count")) or 0.0,
    ))
    checks.append(_check(
        "latency_sample_count",
        latency_sample_count >= min_latency_samples,
        latency_sample_count,
        {"min_latency_samples": min_latency_samples},
        status="pass" if latency_sample_count >= min_latency_samples else "not_measured",
    ))
    p95_ceiling = (
        legacy_p95 * (1.0 + max_p95_regression)
        if legacy_p95 is not None and legacy_p95 > 0
        else None
    )
    checks.append(_check(
        "p95_latency_regression",
        p95_ceiling is not None
        and pipeline_p95 is not None
        and pipeline_p95 <= p95_ceiling,
        {"legacy_p95_s": legacy_p95_raw, "pipeline_p95_s": pipeline_p95_raw},
        {"pipeline_max_p95_s": p95_ceiling, "max_regression": max_p95_regression},
    ))

    for mode_name, mode in (("legacy", legacy), ("pipeline", pipeline)):
        memory = mode.get("memory") or {}
        start_raw = memory.get("start_rss_bytes")
        end_raw = memory.get("end_rss_bytes")
        start = _finite_number(start_raw)
        end = _finite_number(end_raw)
        malformed = (start_raw is not None and start is None) or (
            end_raw is not None and end is None
        )
        if malformed:
            # 存在但畸形（字符串 / bool / NaN / inf）的数据不得当作 not_measured 放过
            checks.append(_check(
                f"memory_growth_{mode_name}",
                False,
                {
                    "start_rss_bytes": start_raw,
                    "end_rss_bytes": end_raw,
                    "scope": memory.get("scope"),
                },
                {"max_growth": max_memory_growth, "require_memory": require_memory},
                status="fail",
            ))
            continue
        measured = start is not None and start > 0 and end is not None
        if not measured:
            checks.append(_check(
                f"memory_growth_{mode_name}",
                not require_memory,
                {"scope": memory.get("scope", "not_measured")},
                {"max_growth": max_memory_growth, "require_memory": require_memory},
                status="not_measured" if not require_memory else "fail",
            ))
            continue
        growth = (end - start) / start
        checks.append(_check(
            f"memory_growth_{mode_name}",
            growth <= max_memory_growth,
            {
                "start_rss_bytes": start_raw,
                "end_rss_bytes": end_raw,
                "growth": growth,
                "scope": memory.get("scope"),
            },
            {"max_growth": max_memory_growth, "require_memory": True},
        ))

    legacy_duration = _finite_number(legacy.get("wall_time_s"))
    pipeline_duration = _finite_number(pipeline.get("wall_time_s"))
    duration_ok = legacy_duration is not None and pipeline_duration is not None
    measured_duration = (
        min(legacy_duration, pipeline_duration) if duration_ok else None
    )
    checks.append(_check(
        "minimum_duration",
        duration_ok and measured_duration >= min_duration,
        {"legacy_s": legacy.get("wall_time_s"), "pipeline_s": pipeline.get("wall_time_s")},
        {"min_duration_s": min_duration},
    ))

    summary = {
        "total": len(checks),
        "pass": sum(1 for check in checks if check["status"] == "pass"),
        "fail": sum(1 for check in checks if check["status"] == "fail"),
        "not_measured": sum(1 for check in checks if check["status"] == "not_measured"),
    }
    return {
        "schema_version": "1.1",
        "passed": all(check["passed"] for check in checks),
        "summary": summary,
        "budget": {
            "max_fps_regression": max_fps_regression,
            "max_p95_regression": max_p95_regression,
            "max_memory_growth": max_memory_growth,
            "require_memory": bool(require_memory),
            "min_duration_s": min_duration,
            "require_clean_git": bool(require_clean_git),
            "expected_revision": expected_revision,
            "min_latency_samples": min_latency_samples,
            "min_fps": min_fps,
            "expected_model_sha256": expected_model_sha256,
        },
        "source": {
            "schema_version": report.get("schema_version"),
            "scope": (report.get("measurement") or {}).get("scope"),
            "config": report.get("config"),
            "git": report.get("git"),
            "model_provenance": report.get("model_provenance"),
        },
        "checks": checks,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", help="benchmark_visioncore_cutover.py JSON 报告")
    parser.add_argument("--max-fps-regression", type=float, default=0.05,
                        help="Pipeline FPS 相对 Legacy 最大回归（0.05=5%%）")
    parser.add_argument("--max-p95-regression", type=float, default=0.10,
                        help="Pipeline p95 相对 Legacy 最大回归（0.10=10%%）")
    parser.add_argument("--max-memory-growth", type=float, default=0.10,
                        help="每模式 start→end RSS 最大增长（0.10=10%%）")
    parser.add_argument("--require-memory", action="store_true",
                        help="缺少内存数据时判定失败")
    parser.add_argument("--min-duration", type=float, default=0.0,
                        help="两种模式都必须达到的最短测量秒数")
    parser.add_argument("--require-clean-git", action=argparse.BooleanOptionalAction,
                        default=True,
                        help="要求证据来自干净且可归因的代码提交（默认开启）；"
                             "--no-require-clean-git 仅供本地开发：dirty/unknown 工作区"
                             "放行并记为 not_measured，不再声称已验证干净")
    parser.add_argument("--expected-revision", default=None,
                        help="被测代码 commit SHA（支持短 SHA，至少 7 字符）；"
                             "显式提供时无论 --require-clean-git 开关如何都必须匹配")
    parser.add_argument("--min-latency-samples", type=int, default=30,
                        help="p95 最小样本数，不足则证据不合格")
    parser.add_argument("--min-fps", type=float, default=None,
                        help="Legacy 与 Pipeline 都必须达到的绝对 FPS 下限"
                             "（默认不启用；重复测量时逐次与聚合口径都检查）")
    parser.add_argument("--expected-model-sha256", default=None,
                        help="真实模型文件的预期 SHA-256；启用后逐次与聚合均校验")
    parser.add_argument("--output", help="可选：将 verdict JSON 写入路径")
    args = parser.parse_args(argv)

    try:
        report = json.loads(Path(args.report).read_text(encoding="utf-8"))
        verdict = evaluate_report(
            report,
            max_fps_regression=args.max_fps_regression,
            max_p95_regression=args.max_p95_regression,
            max_memory_growth=args.max_memory_growth,
            require_memory=args.require_memory,
            min_duration=args.min_duration,
            require_clean_git=args.require_clean_git,
            expected_revision=args.expected_revision,
            min_latency_samples=args.min_latency_samples,
            min_fps=args.min_fps,
            expected_model_sha256=args.expected_model_sha256,
        )
        verdict["source"]["report_path"] = str(args.report)
    except (OSError, ValueError, TypeError) as exc:
        verdict = {
            "schema_version": "1.0",
            "passed": False,
            "error": f"{type(exc).__name__}: {exc}",
        }
        text = json.dumps(verdict, ensure_ascii=False, indent=2)
        print(text)
        return 2

    text = json.dumps(verdict, ensure_ascii=False, indent=2)
    print(text)
    if args.output:
        output = Path(args.output)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(text + "\n", encoding="utf-8")
    return 0 if verdict["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
