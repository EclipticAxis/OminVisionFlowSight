#!/usr/bin/env python3
"""benchmark/check_regression.py 单元测试（合成报告，不依赖真实数据集与 trackeval）。

覆盖：
  - validate：合法报告通过；缺字段/指标越界/空或重复 evaluated_sequences 各自 fail；
    -dirty revision 触发 warning（不 fail）；
  - validate-dir：批量校验、--exclude 显式排除；
  - compare：同配置 HOTA/AssA 回退超容差 fail、IDSW 上升 fail、DetA 回退仅 warn、
    配置不匹配 NO COMPARE（退出码 2，不误判）、--allow-idsw-increase / --hota-tol 放行；
  - import 无副作用守护（子进程，禁 trackeval/torch）。

运行: venv/Scripts/python.exe -m pytest tests/test_benchmark_regression.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from benchmark import check_regression as cr
from tests._runtime_checks import assert_import_clean


# ---------------------------------------------------------------------------
# 合成报告构造
# ---------------------------------------------------------------------------

FLAGS_ALL_OFF = {
    "nsa_enabled": False, "ocm_enabled": False, "hmiou_enabled": False,
    "oru_enabled": False, "ocr_enabled": False, "tcm_enabled": False,
}


def make_report(
    *,
    tag: str = "t1",
    hota: float = 0.40,
    assa: float = 0.38,
    deta: float = 0.42,
    idf1: float = 0.46,
    mota: float = 0.45,
    idsw: float = 100,
    revision: str = "a" * 40,
    tracker_revision: str = "b" * 40,
    sequences: list[str] | None = None,
    flags: dict | None = None,
    det_cache_version: str = "det_yolov8n_v1",
    stride: int = 1,
) -> dict:
    seqs = sequences if sequences is not None else ["SYNTH-01", "SYNTH-02"]
    return {
        "meta": {
            "tag": "synth",
            "report_schema_version": 2,
            "date": "2026-12-03T00:00:00+00:00",
            "dataset": "mot17",
            "split": "train",
            "det_protocol": "public_frcnn",
            "det_cache_version": det_cache_version,
            "stride": stride,
            "filter_type": "ukf",
            "backend": "rust",
            "revision": revision,
            "tracker_revisions": {tag: tracker_revision},
            "iou_threshold": 0.25,
            "tracker_flags": {tag: dict(flags if flags is not None else FLAGS_ALL_OFF)},
            "trackeval_version": "1.0.dev1",
            "evaluated_sequences": seqs,
        },
        "trackers": {
            tag: {
                "combined": {
                    "HOTA": hota, "AssA": assa, "DetA": deta,
                    "IDF1": idf1, "MOTA": mota, "IDSW": idsw,
                },
                "per_sequence": {},
            }
        },
    }


def write_report(path: Path, report: dict) -> Path:
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return path


# ---------------------------------------------------------------------------
# import 无副作用守护
# ---------------------------------------------------------------------------

def test_import_clean_no_heavy_side_effects():
    assert_import_clean("benchmark.check_regression", ["trackeval", "torch", "cv2"])


# ---------------------------------------------------------------------------
# validate
# ---------------------------------------------------------------------------

def test_validate_ok():
    errors, warnings = cr.validate_report(make_report())
    assert errors == []
    assert warnings == []


def test_validate_missing_schema_version_fails():
    report = make_report()
    del report["meta"]["report_schema_version"]
    errors, _ = cr.validate_report(report)
    assert any("report_schema_version" in e for e in errors)


def test_validate_wrong_schema_version_fails():
    report = make_report()
    report["meta"]["report_schema_version"] = 1
    errors, _ = cr.validate_report(report)
    assert any("report_schema_version" in e for e in errors)


def test_validate_missing_metric_fails():
    report = make_report()
    del report["trackers"]["t1"]["combined"]["HOTA"]
    errors, _ = cr.validate_report(report)
    assert any("HOTA" in e for e in errors)


@pytest.mark.parametrize("metric,bad", [
    ("HOTA", 1.5), ("AssA", -0.1), ("DetA", float("nan")),
    ("IDF1", 2.0), ("MOTA", -1.0),
])
def test_validate_ratio_metric_out_of_range_fails(metric, bad):
    report = make_report()
    report["trackers"]["t1"]["combined"][metric] = bad
    errors, _ = cr.validate_report(report)
    assert any(metric in e for e in errors)


@pytest.mark.parametrize("bad", [-1, float("inf"), "many"])
def test_validate_idsw_invalid_fails(bad):
    report = make_report()
    report["trackers"]["t1"]["combined"]["IDSW"] = bad
    errors, _ = cr.validate_report(report)
    assert any("IDSW" in e for e in errors)


def test_validate_empty_sequences_fails():
    errors, _ = cr.validate_report(make_report(sequences=[]))
    assert any("evaluated_sequences" in e for e in errors)


def test_validate_duplicate_sequences_fail():
    errors, _ = cr.validate_report(make_report(sequences=["SYNTH-01", "SYNTH-01"]))
    assert any("重复" in e for e in errors)


def test_validate_missing_revision_fails():
    report = make_report()
    del report["meta"]["revision"]
    errors, _ = cr.validate_report(report)
    assert any("revision" in e for e in errors)


def test_validate_missing_tracker_revisions_fails():
    report = make_report()
    report["meta"]["tracker_revisions"] = {}
    errors, _ = cr.validate_report(report)
    assert any("tracker_revisions" in e for e in errors)


def test_validate_dirty_revision_warns_but_passes():
    dirty = "a" * 40 + "-dirty"
    errors, warnings = cr.validate_report(make_report(revision=dirty))
    assert errors == []
    assert any("-dirty" in w for w in warnings)


def test_validate_dirty_tracker_revision_warns():
    dirty = "b" * 40 + "-dirty"
    errors, warnings = cr.validate_report(make_report(tracker_revision=dirty))
    assert errors == []
    assert any("tracker_revisions" in w and "-dirty" in w for w in warnings)


# ---------------------------------------------------------------------------
# validate / validate-dir CLI
# ---------------------------------------------------------------------------

def test_cli_validate_ok(tmp_path: Path, capsys):
    path = write_report(tmp_path / "r.json", make_report())
    assert cr.main(["validate", str(path)]) == 0
    assert "校验通过" in capsys.readouterr().out


def test_cli_validate_fail_lists_reasons(tmp_path: Path, capsys):
    report = make_report(sequences=[])
    report["trackers"]["t1"]["combined"]["HOTA"] = 9.9
    path = write_report(tmp_path / "bad.json", report)
    assert cr.main(["validate", str(path)]) == 1
    err = capsys.readouterr().err
    assert "evaluated_sequences" in err and "HOTA" in err


def test_cli_validate_dirty_warns_but_exit_zero(tmp_path: Path, capsys):
    path = write_report(tmp_path / "d.json", make_report(revision="c" * 40 + "-dirty"))
    assert cr.main(["validate", str(path)]) == 0
    out = capsys.readouterr().out
    assert "-dirty" in out


def test_cli_validate_dir_batches_all_json(tmp_path: Path, capsys):
    write_report(tmp_path / "ok.json", make_report())
    bad = make_report(sequences=[])
    write_report(tmp_path / "bad.json", bad)
    assert cr.main(["validate-dir", str(tmp_path)]) == 1
    err = capsys.readouterr().err
    assert "bad.json" in err


def test_cli_validate_dir_exclude_is_explicit(tmp_path: Path, capsys):
    write_report(tmp_path / "ok.json", make_report())
    write_report(tmp_path / "legacy_v1.json", {"meta": {}, "trackers": {}})
    assert cr.main(["validate-dir", str(tmp_path), "--exclude", "legacy_*"]) == 0
    out = capsys.readouterr().out
    assert "legacy_v1.json" in out and "跳过" in out  # 排除必须可见
    assert "校验通过" in out


def test_cli_validate_dir_empty_dir_fails(tmp_path: Path, capsys):
    assert cr.main(["validate-dir", str(tmp_path)]) == 1


# ---------------------------------------------------------------------------
# compare
# ---------------------------------------------------------------------------

def _pair_reports(**curr_overrides):
    return make_report(), make_report(**curr_overrides)


def test_compare_identical_passes():
    base, curr = _pair_reports()
    result = cr.compare_reports(base, curr)
    assert result.ok
    assert len(result.pairs) == 1
    assert result.pairs[0].deltas["HOTA"][2] == pytest.approx(0.0)


def test_compare_hota_regression_fails():
    base, curr = _pair_reports(hota=0.40 - 0.003)  # 回退 > 0.002
    result = cr.compare_reports(base, curr)
    assert not result.ok
    assert any("HOTA" in f and "回退" in f for f in result.failures)


def test_compare_hota_within_tolerance_passes():
    base, curr = _pair_reports(hota=0.40 - 0.001)  # 回退 < 0.002
    result = cr.compare_reports(base, curr)
    assert result.ok


def test_compare_hota_tol_parameter():
    base, curr = _pair_reports(hota=0.40 - 0.003)
    result = cr.compare_reports(base, curr, hota_tol=0.005)
    assert result.ok


def test_compare_assa_regression_fails():
    base, curr = _pair_reports(assa=0.38 - 0.0025)
    result = cr.compare_reports(base, curr)
    assert not result.ok
    assert any("AssA" in f for f in result.failures)


def test_compare_idsw_increase_fails():
    base, curr = _pair_reports(idsw=105)  # +5，无幅度门槛默认即 fail
    result = cr.compare_reports(base, curr)
    assert not result.ok
    assert any("IDSW" in f for f in result.failures)


def test_compare_allow_idsw_increase_passes():
    base, curr = _pair_reports(idsw=105)
    result = cr.compare_reports(base, curr, allow_idsw_increase=5)
    assert result.ok


def test_compare_deta_regression_only_warns():
    base, curr = _pair_reports(deta=0.42 - 0.01)
    result = cr.compare_reports(base, curr)
    assert result.ok  # DetA 回退不 fail
    assert any("DetA" in w for w in result.warnings)


def test_compare_config_mismatch_no_compare_not_misjudged():
    # det_cache_version 不同 → 不同配置，不得误判为回归
    base, curr = _pair_reports(det_cache_version="det_yolo26s_v2", hota=0.10)
    result = cr.compare_reports(base, curr)
    assert result.pairs == []
    assert any("配置" in n for n in result.notes)


def test_compare_flags_mismatch_no_pair():
    other_flags = dict(FLAGS_ALL_OFF, ocm_enabled=True)
    base, curr = _pair_reports(flags=other_flags)
    result = cr.compare_reports(base, curr)
    assert result.pairs == []


def test_compare_missing_tracker_flags_is_unknown_not_equal():
    # 基线无 tracker_flags（早期 v2 报告）：None != False，不得当作同配置
    base, curr = _pair_reports()
    del base["meta"]["tracker_flags"]
    result = cr.compare_reports(base, curr)
    assert result.pairs == []


def test_cli_compare_exit_codes(tmp_path: Path, capsys):
    base = write_report(tmp_path / "base.json", make_report())
    same = write_report(tmp_path / "same.json", make_report())
    regressed = write_report(tmp_path / "reg.json", make_report(hota=0.30))
    mismatched = write_report(tmp_path / "mis.json",
                              make_report(det_cache_version="other"))
    assert cr.main(["compare", str(base), str(same)]) == 0
    assert cr.main(["compare", str(base), str(regressed)]) == 1
    assert "FAIL" in capsys.readouterr().out
    # 配置不匹配：退出码 2（NO COMPARE），且不误报回归
    assert cr.main(["compare", str(base), str(mismatched)]) == 2
    out = capsys.readouterr().out
    assert "NO COMPARE" in out


def test_cli_compare_rejects_invalid_report(tmp_path: Path, capsys):
    bad = write_report(tmp_path / "bad.json", make_report(sequences=[]))
    good = write_report(tmp_path / "good.json", make_report())
    assert cr.main(["compare", str(bad), str(good)]) == 1
    assert "schema" in capsys.readouterr().err


def test_cli_compare_renders_delta_table(tmp_path: Path, capsys):
    base = write_report(tmp_path / "b.json", make_report())
    curr = write_report(tmp_path / "c.json", make_report(hota=0.401))
    assert cr.main(["compare", str(base), str(curr)]) == 0
    out = capsys.readouterr().out
    assert "HOTA" in out and "+0.001000" in out and "PASS" in out
