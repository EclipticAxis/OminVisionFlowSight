"""Machine acceptance gate for VisionCore A/B reports."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from benchmark.check_visioncore_cutover import evaluate_report, main


def make_report() -> dict:
    def mode(enabled: bool) -> dict:
        return {
            "pipeline_enabled": enabled,
            "pipeline_fallback_count": 0,
            "frames_submitted": 100,
            "frames_processed": 100,
            "frames_hit": 50,
            "frames_skipped": 50,
            "wall_time_s": 100.0,
            "fps": 100.0,
            "latency_s": {"count": 100, "p95": 0.01},
            "memory": {
                "start_rss_bytes": 1000,
                "end_rss_bytes": 1000,
                "scope": "unit_test",
            },
        }

    return {
        "schema_version": "1.3",
        "config": {"compact": True},
        "measurement": {"scope": "orchestration"},
        "git": {"revision": "abc", "dirty": False},
        "comparison": {"consistent": True, "frames_compared": 100},
        "modes": {"legacy": mode(False), "pipeline": mode(True)},
    }


def test_gate_passes_within_default_budgets():
    assert evaluate_report(make_report())["passed"] is True


def test_gate_rejects_fps_regression():
    report = make_report()
    report["modes"]["pipeline"]["fps"] = 94.0
    verdict = evaluate_report(report)
    assert verdict["passed"] is False
    assert next(c for c in verdict["checks"] if c["name"] == "fps_regression")["passed"] is False


def test_gate_rejects_p95_regression():
    report = make_report()
    report["modes"]["pipeline"]["latency_s"]["p95"] = 0.0111
    assert evaluate_report(report)["passed"] is False


def test_gate_rejects_inconsistent_comparison():
    report = make_report()
    report["comparison"]["consistent"] = False
    assert evaluate_report(report)["passed"] is False


def test_gate_rejects_pipeline_fallback():
    report = make_report()
    report["modes"]["pipeline"]["pipeline_fallback_count"] = 1
    assert evaluate_report(report)["passed"] is False


def test_missing_memory_is_explicitly_optional_by_default():
    report = make_report()
    for mode in report["modes"].values():
        del mode["memory"]
    verdict = evaluate_report(report)
    assert verdict["passed"] is True
    assert verdict["summary"]["not_measured"] == 2


def test_missing_memory_fails_when_required():
    report = make_report()
    del report["modes"]["pipeline"]["memory"]
    verdict = evaluate_report(report, require_memory=True)
    assert verdict["passed"] is False
    assert next(
        c for c in verdict["checks"] if c["name"] == "memory_growth_pipeline"
    )["status"] == "fail"


def test_gate_rejects_memory_growth():
    report = make_report()
    report["modes"]["pipeline"]["memory"]["end_rss_bytes"] = 1200
    assert evaluate_report(report)["passed"] is False


def test_gate_enforces_minimum_duration():
    report = make_report()
    report["modes"]["pipeline"]["wall_time_s"] = 20.0
    verdict = evaluate_report(report, min_duration=30.0)
    assert verdict["passed"] is False
    assert next(c for c in verdict["checks"] if c["name"] == "minimum_duration")["passed"] is False


def test_gate_rejects_bad_frame_accounting():
    report = make_report()
    report["modes"]["pipeline"]["frames_hit"] = 49
    assert evaluate_report(report)["passed"] is False


def test_cli_writes_machine_readable_verdict(tmp_path: Path):
    source = tmp_path / "report.json"
    output = tmp_path / "verdict.json"
    source.write_text(json.dumps(make_report()), encoding="utf-8")
    assert main([str(source), "--require-memory", "--output", str(output)]) == 0
    verdict = json.loads(output.read_text(encoding="utf-8"))
    assert verdict["passed"] is True
    assert verdict["source"]["report_path"] == str(source)


def test_invalid_budget_is_rejected():
    with pytest.raises(ValueError):
        evaluate_report(make_report(), max_fps_regression=-0.01)


def test_gate_rejects_unknown_schema():
    report = make_report()
    report["schema_version"] = "1.2"
    verdict = evaluate_report(report)
    assert verdict["passed"] is False
    assert next(c for c in verdict["checks"] if c["name"] == "schema_version")["passed"] is False


def test_gate_rejects_dirty_git_and_revision_mismatch():
    report = make_report()
    report["git"]["dirty"] = True
    assert evaluate_report(report)["passed"] is False
    report = make_report()
    report["git"]["revision"] = "deadbeef"
    assert evaluate_report(report, expected_revision="abc1234")["passed"] is False
    assert evaluate_report(report, expected_revision="deadbee")["passed"] is True


def test_unknown_git_is_not_clean():
    report = make_report()
    report["git"]["dirty"] = None
    verdict = evaluate_report(report)
    assert verdict["passed"] is False
    verdict = evaluate_report(report, require_clean_git=False)
    assert verdict["passed"] is True
    assert next(c for c in verdict["checks"] if c["name"] == "git_provenance")["status"] == "not_measured"


def test_latency_sample_minimum():
    report = make_report()
    for mode in report["modes"].values():
        mode["latency_s"]["count"] = 5
    verdict = evaluate_report(report)
    assert verdict["passed"] is False
    check = next(c for c in verdict["checks"] if c["name"] == "latency_sample_count")
    assert check["status"] == "not_measured"
    assert verdict["summary"]["total"] == len(verdict["checks"])


def test_repeated_gate_requires_every_run_to_pass():
    first = make_report()
    second = make_report()
    second["modes"]["pipeline"]["fps"] = 80.0
    report = {
        "schema_version": "1.4",
        "measurement": {"scope": "orchestration"},
        "config": {"repeat": 2},
        "git": first["git"],
        "repetitions": [first, second],
        "aggregate": {"repeat": 2},
    }
    verdict = evaluate_report(report)
    assert verdict["passed"] is False
    assert verdict["summary"]["total"] == 4
    assert verdict["summary"]["repetitions_total"] == 2
    assert len(verdict["repetition_verdicts"]) == 2

    report["repetitions"] = [make_report(), make_report()]
    assert evaluate_report(report)["passed"] is True


def test_repeated_gate_rejects_catastrophic_single_run_regression():
    runs = []
    for fps in (100.0, 100.0, 20.0):
        item = make_report()
        item["modes"]["pipeline"]["fps"] = fps
        runs.append(item)
    report = {
        "schema_version": "1.4",
        "measurement": {"scope": "orchestration"},
        "config": {"repeat": 3},
        "git": runs[0]["git"],
        "repetitions": runs,
        "aggregate": {"repeat": 3},
    }
    verdict = evaluate_report(report)
    assert verdict["passed"] is False
    assert any(
        check["name"] == "fps_regression" and not check["passed"]
        for verdict_item in verdict["repetition_verdicts"]
        for check in verdict_item["checks"]
    )

def test_min_fps_disabled_by_default():
    report = make_report()
    for mode in report["modes"].values():
        mode["fps"] = 1.0
    verdict = evaluate_report(report)
    assert verdict["passed"] is True
    assert all(c["name"] != "min_fps" for c in verdict["checks"])
    assert verdict["budget"]["min_fps"] is None


def test_min_fps_passes_when_both_modes_above_floor():
    verdict = evaluate_report(make_report(), min_fps=50.0)
    assert verdict["passed"] is True
    check = next(c for c in verdict["checks"] if c["name"] == "min_fps")
    assert check["passed"] is True
    assert check["actual"] == {"legacy_fps": 100.0, "pipeline_fps": 100.0}
    assert check["threshold"]["min_fps"] == 50.0
    assert verdict["budget"]["min_fps"] == 50.0


def test_min_fps_catches_slow_legacy_and_pipeline_that_regression_misses():
    # 两种模式同样慢：相对回归检查通过，但绝对下限必须失败
    report = make_report()
    for mode in report["modes"].values():
        mode["fps"] = 10.0
    verdict = evaluate_report(report, min_fps=30.0)
    assert verdict["passed"] is False
    assert next(c for c in verdict["checks"] if c["name"] == "fps_regression")["passed"] is True
    check = next(c for c in verdict["checks"] if c["name"] == "min_fps")
    assert check["passed"] is False
    assert check["threshold"] == {
        "min_fps": 30.0,
        "applies_to": ["legacy", "pipeline"],
    }


def test_min_fps_applies_to_each_mode_independently():
    for slow_mode in ("legacy", "pipeline"):
        report = make_report()
        report["modes"][slow_mode]["fps"] = 40.0
        # 40 vs 100：legacy 慢时回归检查也会失败，故单独验证 min_fps 检查本身
        verdict = evaluate_report(report, min_fps=50.0)
        check = next(c for c in verdict["checks"] if c["name"] == "min_fps")
        assert verdict["passed"] is False
        assert check["passed"] is False


def test_min_fps_rejects_missing_or_nan_metric():
    report = make_report()
    del report["modes"]["pipeline"]["fps"]
    verdict = evaluate_report(report, min_fps=0.0)
    check = next(c for c in verdict["checks"] if c["name"] == "min_fps")
    assert verdict["passed"] is False
    assert check["passed"] is False
    assert check["actual"]["pipeline_fps"] is None

    report = make_report()
    report["modes"]["legacy"]["fps"] = float("nan")
    verdict = evaluate_report(report, min_fps=0.0)
    check = next(c for c in verdict["checks"] if c["name"] == "min_fps")
    assert verdict["passed"] is False
    assert check["passed"] is False


def test_min_fps_rejects_invalid_config():
    with pytest.raises(ValueError):
        evaluate_report(make_report(), min_fps=-1.0)
    with pytest.raises(ValueError):
        evaluate_report(make_report(), min_fps=float("nan"))
    with pytest.raises(ValueError):
        evaluate_report(make_report(), min_fps=float("inf"))


def test_repeated_gate_enforces_min_fps_per_run_and_aggregate():
    runs = [make_report(), make_report()]
    runs[1]["modes"]["pipeline"]["fps"] = 40.0
    runs[1]["modes"]["legacy"]["fps"] = 40.0
    report = {
        "schema_version": "1.4",
        "measurement": {"scope": "orchestration"},
        "config": {"repeat": 2},
        "git": runs[0]["git"],
        "repetitions": runs,
        "aggregate": {"repeat": 2},
    }
    verdict = evaluate_report(report, min_fps=50.0)
    # 逐次门槛保持“每次全过”：median(100, 40)=70 仍高于下限，
    # 聚合层通过，但单次失败必须让整体 verdict 失败。
    assert verdict["passed"] is False
    per_run = [
        next(c for c in item["checks"] if c["name"] == "min_fps")
        for item in verdict["repetition_verdicts"]
    ]
    assert per_run[0]["passed"] is True
    assert per_run[1]["passed"] is False
    aggregate_check = next(
        c for c in verdict["checks"] if c["name"] == "aggregate_min_fps"
    )
    assert aggregate_check["passed"] is True
    assert aggregate_check["threshold"] == {
        "min_fps": 50.0,
        "applies_to": ["legacy", "pipeline"],
        "scope": "aggregate",
    }
    assert verdict["budget"]["min_fps"] == 50.0

    report["repetitions"] = [make_report(), make_report()]
    verdict = evaluate_report(report, min_fps=50.0)
    assert verdict["passed"] is True
    aggregate_check = next(
        c for c in verdict["checks"] if c["name"] == "aggregate_min_fps"
    )
    assert aggregate_check["passed"] is True
    assert aggregate_check["actual"] == {
        "legacy_fps_median": 100.0,
        "pipeline_fps_median": 100.0,
    }


def test_repeated_gate_aggregate_min_fps_uses_report_aggregate_modes():
    runs = [make_report(), make_report()]
    report = {
        "schema_version": "1.4",
        "measurement": {"scope": "orchestration"},
        "config": {"repeat": 2},
        "git": runs[0]["git"],
        "repetitions": runs,
        "aggregate": {
            "repeat": 2,
            "modes": {
                "legacy": {"fps_median": 100.0, "latency_p95_s_median": 0.01},
                "pipeline": {"fps_median": 20.0, "latency_p95_s_median": 0.01},
            },
        },
    }
    verdict = evaluate_report(report, min_fps=50.0)
    assert verdict["passed"] is False
    aggregate_check = next(
        c for c in verdict["checks"] if c["name"] == "aggregate_min_fps"
    )
    assert aggregate_check["passed"] is False
    assert aggregate_check["actual"]["pipeline_fps_median"] == 20.0


def test_repeated_gate_without_min_fps_has_no_aggregate_check():
    report = {
        "schema_version": "1.4",
        "measurement": {"scope": "orchestration"},
        "config": {"repeat": 2},
        "git": make_report()["git"],
        "repetitions": [make_report(), make_report()],
        "aggregate": {"repeat": 2},
    }
    verdict = evaluate_report(report)
    assert verdict["passed"] is True
    assert all(c["name"] != "aggregate_min_fps" for c in verdict["checks"])


def test_cli_min_fps(tmp_path: Path):
    source = tmp_path / "report.json"
    source.write_text(json.dumps(make_report()), encoding="utf-8")
    assert main([str(source), "--min-fps", "50"]) == 0
    assert main([str(source), "--min-fps", "150"]) == 1
    # 负值 / NaN 配置在 CLI 层被拒绝（exit 2，而非静默通过）
    assert main([str(source), "--min-fps", "-1"]) == 2
    assert main([str(source), "--min-fps", "nan"]) == 2
