"""Validate a VisionCore Legacy/Pipeline cutover report against release budgets.

The gate is deliberately separate from measurement: benchmark produces evidence,
this script decides whether that evidence satisfies an explicit acceptance policy.
Exit code 0 means all required checks pass; 1 means evidence/budget failure;
2 means the report or CLI arguments could not be evaluated.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def _check(name: str, passed: bool, actual, threshold=None, *, status=None) -> dict:
    return {
        "name": name,
        "passed": bool(passed),
        "status": status or ("pass" if passed else "fail"),
        "actual": actual,
        "threshold": threshold,
    }


def evaluate_report(
    report: dict,
    *,
    max_fps_regression: float = 0.05,
    max_p95_regression: float = 0.10,
    max_memory_growth: float = 0.10,
    require_memory: bool = False,
    min_duration: float = 0.0,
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

    modes = report.get("modes") or {}
    legacy = modes.get("legacy") or {}
    pipeline = modes.get("pipeline") or {}
    comparison = report.get("comparison") or {}
    checks: list[dict] = []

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

    legacy_fps = float(legacy.get("fps") or 0.0)
    pipeline_fps = float(pipeline.get("fps") or 0.0)
    fps_floor = legacy_fps * (1.0 - max_fps_regression)
    checks.append(_check(
        "fps_regression",
        legacy_fps > 0 and pipeline_fps >= fps_floor,
        {"legacy_fps": legacy_fps, "pipeline_fps": pipeline_fps},
        {"pipeline_min_fps": fps_floor, "max_regression": max_fps_regression},
    ))

    legacy_p95 = (legacy.get("latency_s") or {}).get("p95")
    pipeline_p95 = (pipeline.get("latency_s") or {}).get("p95")
    p95_ceiling = (
        legacy_p95 * (1.0 + max_p95_regression)
        if isinstance(legacy_p95, (int, float)) and legacy_p95 > 0
        else None
    )
    checks.append(_check(
        "p95_latency_regression",
        p95_ceiling is not None
        and isinstance(pipeline_p95, (int, float))
        and pipeline_p95 <= p95_ceiling,
        {"legacy_p95_s": legacy_p95, "pipeline_p95_s": pipeline_p95},
        {"pipeline_max_p95_s": p95_ceiling, "max_regression": max_p95_regression},
    ))

    for mode_name, mode in (("legacy", legacy), ("pipeline", pipeline)):
        memory = mode.get("memory") or {}
        start = memory.get("start_rss_bytes")
        end = memory.get("end_rss_bytes")
        measured = isinstance(start, (int, float)) and start > 0 and isinstance(end, (int, float))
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
                "start_rss_bytes": start,
                "end_rss_bytes": end,
                "growth": growth,
                "scope": memory.get("scope"),
            },
            {"max_growth": max_memory_growth, "require_memory": True},
        ))

    legacy_duration = float(legacy.get("wall_time_s") or 0.0)
    pipeline_duration = float(pipeline.get("wall_time_s") or 0.0)
    measured_duration = min(legacy_duration, pipeline_duration)
    checks.append(_check(
        "minimum_duration",
        measured_duration >= min_duration,
        {"legacy_s": legacy_duration, "pipeline_s": pipeline_duration},
        {"min_duration_s": min_duration},
    ))

    summary = {
        "pass": sum(1 for check in checks if check["status"] == "pass"),
        "fail": sum(1 for check in checks if check["status"] == "fail"),
        "not_measured": sum(1 for check in checks if check["status"] == "not_measured"),
    }
    return {
        "schema_version": "1.0",
        "passed": all(check["passed"] for check in checks),
        "summary": summary,
        "budget": {
            "max_fps_regression": max_fps_regression,
            "max_p95_regression": max_p95_regression,
            "max_memory_growth": max_memory_growth,
            "require_memory": bool(require_memory),
            "min_duration_s": min_duration,
        },
        "source": {
            "schema_version": report.get("schema_version"),
            "scope": (report.get("measurement") or {}).get("scope"),
            "config": report.get("config"),
            "git": report.get("git"),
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
        )
        verdict["source"]["report_path"] = str(args.report)
    except (OSError, ValueError, TypeError, json.JSONDecodeError) as exc:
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
