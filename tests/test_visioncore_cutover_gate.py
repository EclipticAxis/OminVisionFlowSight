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


# ---------------------------------------------------------------------------
# Issue #43: require_clean_git=False 时 dirty/unknown 放行（not_measured），
# expected_revision 无论开关都必须匹配
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("dirty", [True, False, None])
@pytest.mark.parametrize("require_clean", [True, False])
def test_git_provenance_dirty_switch_matrix(dirty, require_clean):
    report = make_report()
    report["git"]["dirty"] = dirty
    verdict = evaluate_report(report, require_clean_git=require_clean)
    check = next(c for c in verdict["checks"] if c["name"] == "git_provenance")
    if require_clean:
        # 发布口径保持现状：只有明确干净才通过
        expected_ok = dirty is False
        expected_status = "pass" if dirty is False else "fail"
    else:
        # 开发口径：dirty/unknown 放行但不声称已验证干净
        expected_ok = True
        expected_status = "pass" if dirty is False else "not_measured"
    assert check["passed"] is expected_ok
    assert check["status"] == expected_status
    assert check["actual"]["dirty"] is dirty
    assert check["threshold"] == {"require_clean_git": require_clean}
    # 其余检查在默认预算内均通过，verdict 完全由 git_provenance 决定
    assert verdict["passed"] is expected_ok


@pytest.mark.parametrize("require_clean", [True, False])
@pytest.mark.parametrize("dirty", [True, False, None])
def test_expected_revision_mismatch_fails_regardless_of_clean_switch(
    dirty, require_clean
):
    report = make_report()
    report["git"]["dirty"] = dirty
    report["git"]["revision"] = "abc1234def"
    verdict = evaluate_report(
        report,
        require_clean_git=require_clean,
        expected_revision="deadbeef",
    )
    check = next(c for c in verdict["checks"] if c["name"] == "git_provenance")
    assert verdict["passed"] is False
    assert check["passed"] is False
    assert check["status"] == "fail"


@pytest.mark.parametrize("require_clean", [True, False])
def test_expected_revision_match_obeys_clean_switch(require_clean):
    report = make_report()
    report["git"]["dirty"] = True
    report["git"]["revision"] = "abc1234def"
    verdict = evaluate_report(
        report,
        require_clean_git=require_clean,
        expected_revision="abc1234",
    )
    check = next(c for c in verdict["checks"] if c["name"] == "git_provenance")
    if require_clean:
        # 开关开启时 revision 匹配也不能洗白 dirty 工作区
        assert verdict["passed"] is False
        assert check["status"] == "fail"
    else:
        assert verdict["passed"] is True
        assert check["status"] == "not_measured"


@pytest.mark.parametrize("dirty", [True, None])
def test_cli_no_require_clean_git_allows_dirty_or_unknown(tmp_path: Path, dirty):
    report = make_report()
    report["git"]["dirty"] = dirty
    source = tmp_path / "report.json"
    source.write_text(json.dumps(report), encoding="utf-8")
    # 默认（要求 clean）→ exit 1
    assert main([str(source)]) == 1
    # 开发模式显式关闭 → exit 0 且 git_provenance 记为 not_measured
    output = tmp_path / "verdict.json"
    assert main([
        str(source), "--no-require-clean-git", "--output", str(output),
    ]) == 0
    verdict = json.loads(output.read_text(encoding="utf-8"))
    check = next(c for c in verdict["checks"] if c["name"] == "git_provenance")
    assert check["status"] == "not_measured"
    assert verdict["budget"]["require_clean_git"] is False


def test_cli_expected_revision_enforced_without_clean_git(tmp_path: Path):
    report = make_report()
    report["git"]["dirty"] = True
    report["git"]["revision"] = "abc1234def"
    source = tmp_path / "report.json"
    source.write_text(json.dumps(report), encoding="utf-8")
    assert main([
        str(source), "--no-require-clean-git",
        "--expected-revision", "abc1234",
    ]) == 0
    assert main([
        str(source), "--no-require-clean-git",
        "--expected-revision", "deadbeef",
    ]) == 1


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


# ---------------------------------------------------------------------------
# P3：数值口径 fail-closed —— 字符串 / bool / NaN / inf / None 不得经
# float()/int() 被洗成通过；单次与 repeat/聚合路径行为一致。
# ---------------------------------------------------------------------------

#: 畸形数值样本：可被 float()/int() 洗白的字符串与 bool、非有限值、缺失值。
MALFORMED_NUMBERS = ["12.3", True, float("nan"), float("inf"), None]


def _repeated_report(runs: list[dict], aggregate: dict | None = None) -> dict:
    return {
        "schema_version": "1.4",
        "measurement": {"scope": "orchestration"},
        "config": {"repeat": len(runs)},
        "git": runs[0]["git"],
        "repetitions": runs,
        "aggregate": aggregate if aggregate is not None else {"repeat": len(runs)},
    }


@pytest.mark.parametrize("bad", MALFORMED_NUMBERS)
def test_single_run_malformed_fps_fails_closed(bad):
    for mode_name in ("legacy", "pipeline"):
        report = make_report()
        report["modes"][mode_name]["fps"] = bad
        verdict = evaluate_report(report)
        assert verdict["passed"] is False
        check = next(c for c in verdict["checks"] if c["name"] == "fps_regression")
        assert check["passed"] is False


@pytest.mark.parametrize("bad", MALFORMED_NUMBERS)
def test_single_run_malformed_p95_fails_closed(bad):
    for mode_name in ("legacy", "pipeline"):
        report = make_report()
        report["modes"][mode_name]["latency_s"]["p95"] = bad
        verdict = evaluate_report(report)
        assert verdict["passed"] is False
        check = next(c for c in verdict["checks"] if c["name"] == "p95_latency_regression")
        assert check["passed"] is False


@pytest.mark.parametrize("bad", MALFORMED_NUMBERS)
def test_single_run_malformed_wall_time_fails_closed(bad):
    # 即使默认 min_duration=0，畸形 wall_time_s 也不得被 float() 洗成 0.0 通过
    report = make_report()
    report["modes"]["pipeline"]["wall_time_s"] = bad
    verdict = evaluate_report(report)
    assert verdict["passed"] is False
    check = next(c for c in verdict["checks"] if c["name"] == "minimum_duration")
    assert check["passed"] is False


@pytest.mark.parametrize("bad", MALFORMED_NUMBERS)
def test_single_run_malformed_latency_count_is_not_measured(bad):
    # int("100")/int(True) 曾把畸形样本数洗成通过；现在必须 not_measured 且失败
    report = make_report()
    for mode in report["modes"].values():
        mode["latency_s"]["count"] = bad
    verdict = evaluate_report(report)
    assert verdict["passed"] is False
    check = next(c for c in verdict["checks"] if c["name"] == "latency_sample_count")
    assert check["passed"] is False
    assert check["status"] == "not_measured"


@pytest.mark.parametrize("bad", ["1000", True, float("nan"), float("inf")])
def test_single_run_malformed_memory_fails_closed(bad):
    # 存在但畸形（字符串/bool/NaN/inf）的 RSS 不得当作 not_measured 放过
    report = make_report()
    report["modes"]["pipeline"]["memory"]["end_rss_bytes"] = bad
    verdict = evaluate_report(report)
    assert verdict["passed"] is False
    check = next(c for c in verdict["checks"] if c["name"] == "memory_growth_pipeline")
    assert check["passed"] is False
    assert check["status"] == "fail"


@pytest.mark.parametrize("bad", MALFORMED_NUMBERS)
def test_repeated_gate_malformed_aggregate_fps_fails_closed(bad):
    # 顶层 aggregate 口径畸形：不得 float() 洗白，也不得抛未处理异常
    report = _repeated_report(
        [make_report(), make_report()],
        aggregate={
            "repeat": 2,
            "modes": {
                "legacy": {"fps_median": 100.0, "latency_p95_s_median": 0.01},
                "pipeline": {"fps_median": bad, "latency_p95_s_median": 0.01},
            },
        },
    )
    if bad is None:
        # aggregate 值为 None 表示未提供，按既有语义回退逐次中位数（合法数据）
        assert evaluate_report(report)["passed"] is True
        return
    verdict = evaluate_report(report)
    assert verdict["passed"] is False
    check = next(c for c in verdict["checks"] if c["name"] == "aggregate_fps_regression")
    assert check["passed"] is False


@pytest.mark.parametrize("bad", MALFORMED_NUMBERS)
def test_repeated_gate_malformed_aggregate_p95_fails_closed(bad):
    report = _repeated_report(
        [make_report(), make_report()],
        aggregate={
            "repeat": 2,
            "modes": {
                "legacy": {"fps_median": 100.0, "latency_p95_s_median": 0.01},
                "pipeline": {"fps_median": 100.0, "latency_p95_s_median": bad},
            },
        },
    )
    if bad is None:
        # aggregate 值为 None 时回退逐次中位数（合法数据），口径仍须通过
        assert evaluate_report(report)["passed"] is True
        return
    verdict = evaluate_report(report)
    assert verdict["passed"] is False
    check = next(
        c for c in verdict["checks"] if c["name"] == "aggregate_p95_latency_regression"
    )
    assert check["passed"] is False


@pytest.mark.parametrize("bad", MALFORMED_NUMBERS)
def test_repeated_gate_malformed_repetition_fps_fails_closed(bad):
    # 无顶层聚合口径时走逐次中位数：任一 repetition 畸形即 fail-closed，
    # 且不得因 median()/float() 抛未处理 TypeError
    runs = [make_report(), make_report()]
    runs[1]["modes"]["pipeline"]["fps"] = bad
    verdict = evaluate_report(_repeated_report(runs))
    assert verdict["passed"] is False
    check = next(c for c in verdict["checks"] if c["name"] == "aggregate_fps_regression")
    assert check["passed"] is False


@pytest.mark.parametrize("bad", MALFORMED_NUMBERS)
def test_repeated_gate_malformed_repetition_p95_fails_closed(bad):
    runs = [make_report(), make_report()]
    runs[1]["modes"]["pipeline"]["latency_s"]["p95"] = bad
    verdict = evaluate_report(_repeated_report(runs))
    assert verdict["passed"] is False
    check = next(
        c for c in verdict["checks"] if c["name"] == "aggregate_p95_latency_regression"
    )
    assert check["passed"] is False


def test_single_and_repeated_malformed_types_consistently_fail():
    # 单次与 repeat 路径对同一畸形值必须同判失败（类型口径一致）
    for bad in MALFORMED_NUMBERS:
        single = make_report()
        single["modes"]["pipeline"]["fps"] = bad
        assert evaluate_report(single)["passed"] is False

        runs = [make_report(), make_report()]
        runs[1]["modes"]["pipeline"]["fps"] = bad
        assert evaluate_report(_repeated_report(runs))["passed"] is False

        if bad is not None:
            # 顶层聚合口径的畸形值同样 fail-closed（None 表示未提供，回退逐次中位数）
            aggregated = _repeated_report(
                [make_report(), make_report()],
                aggregate={
                    "repeat": 2,
                    "modes": {
                        "legacy": {"fps_median": 100.0, "latency_p95_s_median": 0.01},
                        "pipeline": {"fps_median": bad, "latency_p95_s_median": 0.01},
                    },
                },
            )
            assert evaluate_report(aggregated)["passed"] is False


def test_cli_malformed_report_values_fail_closed(tmp_path: Path):
    # CLI 端到端：畸形 FPS 字符串报告必须 exit 1（证据不合格）而非被洗白通过
    report = make_report()
    report["modes"]["pipeline"]["fps"] = "12.3"
    source = tmp_path / "report.json"
    source.write_text(json.dumps(report), encoding="utf-8")
    assert main([str(source)]) == 1


# ---------------------------------------------------------------------------
# 真实模型文件 provenance（git clean 之外的模型内容身份）
# ---------------------------------------------------------------------------

MODEL_SHA256 = "0123456789abcdef" * 4


def _with_model_provenance(report: dict, sha256: str = MODEL_SHA256) -> dict:
    report["measurement"]["scope"] = "model_inference"
    report["config"]["real_model"] = "tiny.pt"
    report["model_provenance"] = {
        "path": "tiny.pt",
        "size_bytes": 128,
        "sha256": sha256,
    }
    return report


def _repeated_model_reports() -> dict:
    runs = [
        _with_model_provenance(make_report()),
        _with_model_provenance(make_report()),
    ]
    report = _repeated_report(runs)
    report["measurement"]["scope"] = "model_inference"
    report["model_provenance"] = runs[0]["model_provenance"]
    return report


def test_model_provenance_disabled_by_default():
    verdict = evaluate_report(make_report())
    assert verdict["passed"] is True
    assert verdict["budget"]["expected_model_sha256"] is None
    assert all(c["name"] != "model_provenance" for c in verdict["checks"])


def test_model_provenance_single_pass_and_case_insensitive():
    report = _with_model_provenance(make_report(), MODEL_SHA256.upper())
    verdict = evaluate_report(report, expected_model_sha256=MODEL_SHA256)
    assert verdict["passed"] is True
    check = next(c for c in verdict["checks"] if c["name"] == "model_provenance")
    assert check["passed"] is True
    assert verdict["budget"]["expected_model_sha256"] == MODEL_SHA256


@pytest.mark.parametrize("missing", [False, True])
def test_model_provenance_single_missing_or_wrong_fails(missing):
    report = make_report()
    if not missing:
        report = _with_model_provenance(report, "b" * 64)
    else:
        report["measurement"]["scope"] = "model_inference"
    verdict = evaluate_report(report, expected_model_sha256=MODEL_SHA256)
    assert verdict["passed"] is False
    check = next(c for c in verdict["checks"] if c["name"] == "model_provenance")
    assert check["passed"] is False


def test_model_provenance_rejects_orchestration_scope():
    report = _with_model_provenance(make_report())
    report["measurement"]["scope"] = "orchestration"
    verdict = evaluate_report(report, expected_model_sha256=MODEL_SHA256)
    assert verdict["passed"] is False


@pytest.mark.parametrize("bad", ["abc", "g" * 64, "", "x"])
def test_model_provenance_rejects_invalid_expected_sha(bad):
    with pytest.raises(ValueError, match="SHA-256"):
        evaluate_report(make_report(), expected_model_sha256=bad)


def test_model_provenance_repeated_passes_per_run_and_aggregate():
    verdict = evaluate_report(
        _repeated_model_reports(),
        expected_model_sha256=MODEL_SHA256,
    )
    assert verdict["passed"] is True
    assert next(
        c for c in verdict["checks"] if c["name"] == "aggregate_model_provenance"
    )["passed"] is True
    assert all(
        next(c for c in run["checks"] if c["name"] == "model_provenance")["passed"]
        for run in verdict["repetition_verdicts"]
    )


def test_model_provenance_repeated_rejects_changed_repetition():
    report = _repeated_model_reports()
    report["repetitions"][1]["model_provenance"]["sha256"] = "b" * 64
    verdict = evaluate_report(report, expected_model_sha256=MODEL_SHA256)
    assert verdict["passed"] is False
    assert "model_provenance" in verdict["checks"][1]["actual"]["failed_checks"]


def test_model_provenance_repeated_rejects_changed_top_level():
    report = _repeated_model_reports()
    report["model_provenance"]["sha256"] = "b" * 64
    verdict = evaluate_report(report, expected_model_sha256=MODEL_SHA256)
    assert verdict["passed"] is False
    assert next(
        c for c in verdict["checks"] if c["name"] == "aggregate_model_provenance"
    )["passed"] is False


def test_cli_expected_model_sha256(tmp_path: Path):
    source = tmp_path / "model-report.json"
    source.write_text(
        json.dumps(_with_model_provenance(make_report())),
        encoding="utf-8",
    )
    assert main([str(source), "--expected-model-sha256", MODEL_SHA256]) == 0
    assert main([str(source), "--expected-model-sha256", "b" * 64]) == 1
    assert main([str(source), "--expected-model-sha256", "short"]) == 2
