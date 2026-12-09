"""真实摄像头 E2E JSON artifact verdict（benchmark/e2e_evidence.py）单元测试。

CI 轻量守护：只依赖标准库 + benchmark.e2e_evidence / benchmark.evidence，
**不得** import PyQt6 / numpy / torch / tests._visioncore_e2e_support（后者
模块级依赖 PyQt6）。报告字典全部手工构造，覆盖：

  - build_document → save_report → 重新加载 → evaluate 的 round-trip；
  - 单路（legacy + pipeline 两份）通过路径；
  - 语义未强制 / 未 verified / Pipeline 回退 / 缺字段 / 类型错误 fail-closed；
  - 多路：--require-multi、--require-slots N（2/4 slot）、slots[] 逐 slot
    明细校验（id 连续唯一 / 数量与 slot_count 一致 / mode 一致 / 语义与
    计数逐 slot 为正，防聚合掩盖单路空数据）；slot 内 git/model/时间戳
    不重复校验；
  - legacy/pipeline 各恰好 1 份（重复模式 fail）；scope=single 要求
    slot_count==1；elapsed_s 必须 finite（NaN/±inf fail）；
  - git provenance：dirty/unknown 默认 fail，--no-require-clean-git 记
    not_measured 不 fail；
  - --expected-revision / --expected-model-sha256 精确匹配（大小写不敏感）；
  - CLI 退出码：0 通过 / 1 证据失败 / 2 参数或读取错误；
  - benchmark.evidence 迁移后 model_file_provenance 行为与 stdlib-only
    import 无副作用守护。

运行: venv/Scripts/python.exe -m pytest tests/test_visioncore_e2e_evidence.py
"""
from __future__ import annotations

import copy
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from benchmark import e2e_evidence as eve  # noqa: E402
from benchmark import evidence  # noqa: E402
from tests._runtime_checks import assert_import_clean  # noqa: E402

GOOD_SHA = "b" * 64
GOOD_REVISION = "a" * 40


# ---------------------------------------------------------------------------
# 报告构造助手（纯字典，模拟 E2EReport/MultiE2EReport.to_dict() 输出）
# ---------------------------------------------------------------------------


def _git(dirty=False, revision=GOOD_REVISION, branch="codex/e2e"):
    return {
        "revision": revision,
        "short": revision[:8],
        "branch": branch,
        "dirty": dirty,
        "untracked_count": 0,
    }


def _model(sha=GOOD_SHA, path="models/yolo26s.pt", size=1234567):
    return {"path": path, "size_bytes": size, "sha256": sha}


def _mode_entry(pipeline_enabled=False, /, *, slot_count=1, **overrides):
    names = [f"Camera {i}" for i in range(slot_count)]
    entry = {
        "mode": "pipeline" if pipeline_enabled else "legacy",
        "pipeline_enabled": pipeline_enabled,
        "device": {"names": names, "slot_count": slot_count},
        "semantic_enforced": True,
        "semantic_verified": True,
        "pipeline_fallback_count": 0,
        "frames_to_cell": 42,
        "detection_ready_count": 12,
        "cell_detection_updates": 12,
        "labels_seen": ["person"],
        "git": _git(),
        "model_provenance": _model(),
        "started_at_utc": "2026-12-09T01:00:00.000Z",
        "finished_at_utc": "2026-12-09T01:00:30.000Z",
        "elapsed_s": 30.0,
    }
    entry.update(overrides)
    return entry


def _document(scope="single", entries=None):
    if entries is None:
        entries = [_mode_entry(False), _mode_entry(True)]
    return eve.build_document(scope, entries)


def _failed_names(verdict):
    return {c["name"] for c in verdict["checks"] if c["status"] == "fail"}


# ---------------------------------------------------------------------------
# round-trip 与通过路径
# ---------------------------------------------------------------------------


def test_roundtrip_save_load_evaluate_pass(tmp_path):
    document = _document()
    path = eve.save_report(document, tmp_path / "single.json")
    loaded = json.loads(path.read_text(encoding="utf-8"))
    assert loaded == document
    assert loaded["schema_version"] == "1.0"
    assert loaded["kind"] == "visioncore_real_camera_e2e"
    assert loaded["scope"] == "single"
    assert len(loaded["reports"]) == 2
    verdict = eve.evaluate_report(loaded)
    assert verdict["verdict"] == "pass", _failed_names(verdict)
    assert verdict["failed_count"] == 0
    assert verdict["not_measured_count"] == 0


def test_build_document_rejects_unknown_scope():
    with pytest.raises(ValueError):
        eve.build_document("triple", [])


def test_missing_mode_entry_fails():
    verdict = eve.evaluate_report(_document(entries=[_mode_entry(False)]))
    assert verdict["verdict"] == "fail"
    assert "modes.pipeline_exactly_one" in _failed_names(verdict)


@pytest.mark.parametrize("dup_mode", [False, True])
def test_duplicate_mode_entry_fails(dup_mode):
    """legacy/pipeline 必须各恰好 1 份：重复模式不得借多数条目蒙混过关。"""
    entries = [_mode_entry(False), _mode_entry(True), _mode_entry(dup_mode)]
    verdict = eve.evaluate_report(_document(entries=entries))
    assert verdict["verdict"] == "fail"
    expected = (
        "modes.pipeline_exactly_one" if dup_mode else "modes.legacy_exactly_one"
    )
    assert expected in _failed_names(verdict)


# ---------------------------------------------------------------------------
# 语义 / 回退 fail-closed
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("field", ["semantic_enforced", "semantic_verified"])
def test_relaxed_semantics_cannot_pass(field):
    """VDP_E2E_REQUIRE_DETECTION=0 只会得到 False —— verdict 必须拒绝签收。"""
    entries = [_mode_entry(False), _mode_entry(True, **{field: False})]
    verdict = eve.evaluate_report(_document(entries=entries))
    assert verdict["verdict"] == "fail"
    assert f"reports[1](pipeline).{field}" in _failed_names(verdict)


def test_pipeline_fallback_fails():
    entries = [_mode_entry(False), _mode_entry(True, pipeline_fallback_count=1)]
    verdict = eve.evaluate_report(_document(entries=entries))
    assert verdict["verdict"] == "fail"
    assert "reports[1](pipeline).pipeline_fallback_count" in _failed_names(verdict)


def test_zero_counters_fail():
    entries = [_mode_entry(False, frames_to_cell=0), _mode_entry(True)]
    verdict = eve.evaluate_report(_document(entries=entries))
    assert verdict["verdict"] == "fail"
    assert "reports[0](legacy).frames_to_cell" in _failed_names(verdict)


# ---------------------------------------------------------------------------
# 缺字段 / 类型错误 fail-closed
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "field",
    [
        "pipeline_enabled", "mode", "device", "semantic_enforced",
        "semantic_verified", "pipeline_fallback_count", "frames_to_cell",
        "detection_ready_count", "cell_detection_updates", "git",
        "model_provenance", "started_at_utc", "finished_at_utc", "elapsed_s",
    ],
)
def test_missing_field_fails_closed(field):
    entries = [_mode_entry(False), _mode_entry(True)]
    del entries[1][field]
    verdict = eve.evaluate_report(_document(entries=entries))
    assert verdict["verdict"] == "fail"
    assert any(
        name.startswith("reports[1]") for name in _failed_names(verdict)
    ), f"删除 {field} 后未产生对应 fail: {_failed_names(verdict)}"


@pytest.mark.parametrize(
    "field,value",
    [
        ("pipeline_enabled", "yes"),
        ("pipeline_fallback_count", "0"),
        ("pipeline_fallback_count", True),  # bool 不是 int 计数
        ("frames_to_cell", 3.5),
        ("semantic_verified", 1),
        ("elapsed_s", "30"),
        ("git", []),
        ("model_provenance", "sha"),
        ("started_at_utc", "not-a-timestamp"),
    ],
)
def test_wrong_type_fails_closed(field, value):
    entries = [_mode_entry(False), _mode_entry(True, **{field: value})]
    verdict = eve.evaluate_report(_document(entries=entries))
    assert verdict["verdict"] == "fail"
    assert any(
        name.startswith("reports[1]") for name in _failed_names(verdict)
    ), f"{field}={value!r} 未触发 fail: {_failed_names(verdict)}"


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), float("-inf")])
def test_elapsed_s_must_be_finite(bad):
    entries = [_mode_entry(False), _mode_entry(True, elapsed_s=bad)]
    verdict = eve.evaluate_report(_document(entries=entries))
    assert verdict["verdict"] == "fail"
    assert "reports[1](pipeline).elapsed_s" in _failed_names(verdict)


def test_mode_and_pipeline_enabled_must_agree():
    entry = _mode_entry(True)
    entry["pipeline_enabled"] = False  # mode='pipeline' 与开关矛盾
    verdict = eve.evaluate_report(_document(entries=[_mode_entry(False), entry]))
    assert verdict["verdict"] == "fail"
    assert "reports[1](pipeline).mode" in _failed_names(verdict)


def test_finished_before_started_fails():
    entry = _mode_entry(True, finished_at_utc="2026-12-09T00:59:59.000Z")
    verdict = eve.evaluate_report(_document(entries=[_mode_entry(False), entry]))
    assert verdict["verdict"] == "fail"
    assert "reports[1](pipeline).timestamps" in _failed_names(verdict)


def test_top_level_schema_violations_fail():
    verdict = eve.evaluate_report({"schema_version": "9.9"})
    assert verdict["verdict"] == "fail"
    names = _failed_names(verdict)
    assert {"schema_version", "kind", "generated_at_utc", "scope", "reports"} <= names
    verdict = eve.evaluate_report("not a dict")
    assert verdict["verdict"] == "fail"


# ---------------------------------------------------------------------------
# 多路：--require-multi / --require-slots
# ---------------------------------------------------------------------------


def _slot_entry(mode, slot_id, **overrides):
    """逐 slot 明细条目：git/model/时间戳刻意留空（verdict 以父级为准）。"""
    entry = {
        "slot": slot_id,
        "mode": mode,
        "pipeline_enabled": mode == "pipeline",
        "device_name": f"Camera {slot_id}",
        "semantic_enforced": True,
        "semantic_verified": True,
        "frames_to_cell": 21,
        "detection_ready_count": 6,
        "cell_detection_updates": 6,
        "git": {},
        "model_provenance": None,
        "started_at_utc": "",
        "finished_at_utc": "",
    }
    entry.update(overrides)
    return entry


def _multi_mode_entry(pipeline_enabled, slot_count, slots=None, **overrides):
    mode = "pipeline" if pipeline_enabled else "legacy"
    if slots is None:
        slots = [_slot_entry(mode, i) for i in range(slot_count)]
    return _mode_entry(
        pipeline_enabled, slot_count=slot_count, slots=slots, **overrides
    )


def _multi_document(slot_count, entries=None):
    if entries is None:
        entries = [
            _multi_mode_entry(False, slot_count),
            _multi_mode_entry(True, slot_count),
        ]
    return _document(scope="multi", entries=entries)


def test_require_multi_rejects_single_scope():
    verdict = eve.evaluate_report(_document(), require_multi=True)
    assert verdict["verdict"] == "fail"
    assert "multi.scope" in _failed_names(verdict)


def test_multi_two_slots_pass_require_multi():
    verdict = eve.evaluate_report(_multi_document(2), require_multi=True)
    assert verdict["verdict"] == "pass", _failed_names(verdict)


@pytest.mark.parametrize("slots", [2, 4])
def test_require_slots_threshold(slots):
    verdict = eve.evaluate_report(_multi_document(slots), require_slots=4)
    if slots >= 4:
        assert verdict["verdict"] == "pass", _failed_names(verdict)
    else:
        assert verdict["verdict"] == "fail"
        assert "slots.required" in _failed_names(verdict)


def test_require_slots_also_applies_to_single():
    verdict = eve.evaluate_report(_document(), require_slots=2)
    assert verdict["verdict"] == "fail"
    assert "slots.required" in _failed_names(verdict)


def test_single_scope_requires_slot_count_one():
    entries = [_mode_entry(False), _multi_mode_entry(True, 2)]
    verdict = eve.evaluate_report(_document(entries=entries))
    assert verdict["verdict"] == "fail"
    assert "reports[1].single_slot_count" in _failed_names(verdict)


def test_multi_requires_slots_list():
    entries = [
        _multi_mode_entry(False, 2),
        _mode_entry(True, slot_count=2),  # 无 slots 明细
    ]
    verdict = eve.evaluate_report(_multi_document(2, entries=entries))
    assert verdict["verdict"] == "fail"
    assert "reports[1](pipeline).slots" in _failed_names(verdict)


def test_multi_slot_count_must_be_at_least_two():
    entries = [
        _multi_mode_entry(False, 1),
        _multi_mode_entry(True, 1),
    ]
    verdict = eve.evaluate_report(_multi_document(1, entries=entries))
    assert verdict["verdict"] == "fail"
    names = _failed_names(verdict)
    assert "reports[0](legacy).multi_slot_count" in names
    assert "reports[1](pipeline).multi_slot_count" in names


def test_multi_slots_length_must_match_device_slot_count():
    entry = _multi_mode_entry(
        True, 3, slots=[_slot_entry("pipeline", i) for i in range(2)]
    )
    verdict = eve.evaluate_report(
        _multi_document(3, entries=[_multi_mode_entry(False, 3), entry])
    )
    assert verdict["verdict"] == "fail"
    assert "reports[1](pipeline).slots.count" in _failed_names(verdict)


@pytest.mark.parametrize(
    "ids", [[0, 0], [0, 2], [1, 2], ["0", 1]],
    ids=["duplicate", "gap", "not_zero_based", "non_int"],
)
def test_multi_slot_ids_must_be_contiguous_unique(ids):
    slots = [_slot_entry("pipeline", i) for i in ids]
    entry = _multi_mode_entry(True, 2, slots=slots)
    verdict = eve.evaluate_report(
        _multi_document(2, entries=[_multi_mode_entry(False, 2), entry])
    )
    assert verdict["verdict"] == "fail"
    assert "reports[1](pipeline).slots.ids" in _failed_names(verdict)


def test_multi_slot_mode_must_match_parent():
    slots = [_slot_entry("pipeline", 0), _slot_entry("legacy", 1)]
    entry = _multi_mode_entry(True, 2, slots=slots)
    verdict = eve.evaluate_report(
        _multi_document(2, entries=[_multi_mode_entry(False, 2), entry])
    )
    assert verdict["verdict"] == "fail"
    assert "reports[1](pipeline).slots[1].mode" in _failed_names(verdict)


@pytest.mark.parametrize("field", ["semantic_enforced", "semantic_verified"])
def test_multi_slot_semantics_cannot_be_masked_by_aggregate(field):
    """父级聚合 semantic_*=true 时，任一 slot 为 false 仍必须 fail。"""
    slots = [_slot_entry("pipeline", 0), _slot_entry("pipeline", 1, **{field: False})]
    entry = _multi_mode_entry(True, 2, slots=slots)
    verdict = eve.evaluate_report(
        _multi_document(2, entries=[_multi_mode_entry(False, 2), entry])
    )
    assert verdict["verdict"] == "fail"
    assert f"reports[1](pipeline).slots[1].{field}" in _failed_names(verdict)


@pytest.mark.parametrize(
    "counter", ["frames_to_cell", "detection_ready_count", "cell_detection_updates"]
)
def test_multi_slot_zero_counters_cannot_be_masked_by_aggregate(counter):
    """父级聚合计数为正时，任一 slot 空数据（计数 0）仍必须 fail。"""
    slots = [_slot_entry("pipeline", 0), _slot_entry("pipeline", 1, **{counter: 0})]
    entry = _multi_mode_entry(True, 2, slots=slots)
    verdict = eve.evaluate_report(
        _multi_document(2, entries=[_multi_mode_entry(False, 2), entry])
    )
    assert verdict["verdict"] == "fail"
    assert f"reports[1](pipeline).slots[1].{counter}" in _failed_names(verdict)


def test_multi_slot_provenance_fields_not_revalidated():
    """slot 内 git/model/timestamps 留空不重复校验（以父级条目为准）。"""
    verdict = eve.evaluate_report(_multi_document(2), require_multi=True)
    assert verdict["verdict"] == "pass", _failed_names(verdict)


# ---------------------------------------------------------------------------
# git provenance：clean 默认强制，开发开关记 not_measured
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("dirty", [True, None])
def test_dirty_or_unknown_git_fails_by_default(dirty):
    entries = [_mode_entry(False), _mode_entry(True, git=_git(dirty=dirty))]
    verdict = eve.evaluate_report(_document(entries=entries))
    assert verdict["verdict"] == "fail"
    assert "reports[1](pipeline).git" in _failed_names(verdict)


def test_unknown_revision_fails_by_default():
    entries = [_mode_entry(False), _mode_entry(True, git=_git(revision="unknown"))]
    verdict = eve.evaluate_report(_document(entries=entries))
    assert verdict["verdict"] == "fail"
    assert "reports[1](pipeline).git" in _failed_names(verdict)


def test_dirty_string_cannot_impersonate_missing_sentinel_in_development_mode():
    entries = [
        _mode_entry(False, git=_git(dirty="<missing>")),
        _mode_entry(True),
    ]
    verdict = eve.evaluate_report(_document(entries=entries), require_clean_git=False)
    assert verdict["verdict"] == "fail"
    assert "reports[0](legacy).git" in _failed_names(verdict)


@pytest.mark.parametrize("git_value", [_git(dirty=True), _git(dirty=None), _git(revision="unknown")])
def test_relaxed_clean_git_records_not_measured(git_value):
    entries = [_mode_entry(False), _mode_entry(True, git=git_value)]
    verdict = eve.evaluate_report(
        _document(entries=entries), require_clean_git=False,
    )
    assert verdict["verdict"] == "pass", _failed_names(verdict)
    assert verdict["not_measured_count"] == 1
    statuses = {
        c["name"]: c["status"] for c in verdict["checks"]
    }
    assert statuses["reports[1](pipeline).git"] == "not_measured"
    # legacy 条目 git 干净，仍是 pass
    assert statuses["reports[0](legacy).git"] == "pass"


def test_relaxed_clean_git_still_fails_on_missing_git_fields():
    git_value = _git()
    del git_value["dirty"]
    entries = [_mode_entry(False), _mode_entry(True, git=git_value)]
    verdict = eve.evaluate_report(
        _document(entries=entries), require_clean_git=False,
    )
    assert verdict["verdict"] == "fail"
    assert "reports[1](pipeline).git" in _failed_names(verdict)


# ---------------------------------------------------------------------------
# 精确身份匹配：revision / model sha256
# ---------------------------------------------------------------------------


def test_expected_revision_match_and_mismatch():
    ok = eve.evaluate_report(_document(), expected_revision=GOOD_REVISION)
    assert ok["verdict"] == "pass", _failed_names(ok)
    bad = eve.evaluate_report(_document(), expected_revision="c" * 40)
    assert bad["verdict"] == "fail"
    assert "reports[0](legacy).git.expected_revision" in _failed_names(bad)


def test_expected_model_sha256_match_case_insensitive_and_mismatch():
    ok = eve.evaluate_report(_document(), expected_model_sha256=GOOD_SHA.upper())
    assert ok["verdict"] == "pass", _failed_names(ok)
    bad = eve.evaluate_report(_document(), expected_model_sha256="d" * 64)
    assert bad["verdict"] == "fail"
    assert "reports[0](legacy).model_provenance.expected_sha256" in _failed_names(bad)


def test_missing_model_provenance_fails_closed():
    entries = [_mode_entry(False, model_provenance=None), _mode_entry(True)]
    verdict = eve.evaluate_report(_document(entries=entries))
    assert verdict["verdict"] == "fail"
    assert "reports[0](legacy).model_provenance" in _failed_names(verdict)


# ---------------------------------------------------------------------------
# CLI 退出码
# ---------------------------------------------------------------------------


def _write(tmp_path, document, name="single.json"):
    return eve.save_report(document, tmp_path / name)


def test_cli_exit_zero_on_pass(tmp_path, capsys):
    path = _write(tmp_path, _document())
    assert eve.main([str(path)]) == 0
    printed = json.loads(capsys.readouterr().out)
    assert printed["kind"] == "visioncore_real_camera_e2e_verdict"
    assert printed["verdict"] == "pass"


def test_cli_exit_one_on_evidence_failure(tmp_path, capsys):
    path = _write(tmp_path, _document(entries=[_mode_entry(False)]))
    assert eve.main([str(path)]) == 1
    printed = json.loads(capsys.readouterr().out)
    assert printed["verdict"] == "fail"
    assert printed["failed_count"] >= 1


def test_cli_exit_two_on_missing_file(tmp_path, capsys):
    assert eve.main([str(tmp_path / "nope.json")]) == 2
    assert "无法读取报告" in capsys.readouterr().err


def test_cli_exit_two_on_bad_json(tmp_path, capsys):
    path = tmp_path / "broken.json"
    path.write_text("{not json", encoding="utf-8")
    assert eve.main([str(path)]) == 2
    assert "不是合法 JSON" in capsys.readouterr().err


def test_cli_exit_two_on_non_object_json(tmp_path, capsys):
    path = tmp_path / "list.json"
    path.write_text("[1, 2]", encoding="utf-8")
    assert eve.main([str(path)]) == 2
    assert "顶层必须是 JSON 对象" in capsys.readouterr().err


def test_cli_exit_two_on_bad_args(tmp_path, capsys):
    path = _write(tmp_path, _document())
    assert eve.main([str(path), "--require-slots", "0"]) == 2
    assert "--require-slots" in capsys.readouterr().err
    assert eve.main([str(path), "--expected-model-sha256", "xyz"]) == 2
    assert "--expected-model-sha256" in capsys.readouterr().err


def test_cli_output_file_and_relaxed_flag(tmp_path):
    entries = [_mode_entry(False), _mode_entry(True, git=_git(dirty=True))]
    path = _write(tmp_path, _document(entries=entries))
    out = tmp_path / "verdict.json"
    rc = eve.main([str(path), "--no-require-clean-git", "--output", str(out)])
    assert rc == 0
    saved = json.loads(out.read_text(encoding="utf-8"))
    assert saved["verdict"] == "pass"
    assert saved["not_measured_count"] == 1
    assert saved["options"]["require_clean_git"] is False


def test_cli_end_to_end_via_subprocess(tmp_path):
    """以真实子进程走 __main__ 入口，确认退出码契约不依赖 pytest 进程状态。"""
    path = _write(tmp_path, _document())
    proc = subprocess.run(
        [sys.executable, str(ROOT / "benchmark" / "e2e_evidence.py"), str(path)],
        capture_output=True, text=True, cwd=str(ROOT), timeout=60,
    )
    assert proc.returncode == 0, proc.stderr
    assert json.loads(proc.stdout)["verdict"] == "pass"
    proc = subprocess.run(
        [sys.executable, str(ROOT / "benchmark" / "e2e_evidence.py"),
         str(tmp_path / "missing.json")],
        capture_output=True, text=True, cwd=str(ROOT), timeout=60,
    )
    assert proc.returncode == 2


# ---------------------------------------------------------------------------
# benchmark.evidence：迁移后的行为与轻量守护
# ---------------------------------------------------------------------------


def test_model_file_provenance_streams_hash_and_size(tmp_path):
    payload = b"e2e-evidence-model" * 1000
    model = tmp_path / "tiny.pt"
    model.write_bytes(payload)
    prov = evidence.model_file_provenance(str(model))
    assert prov == {
        "path": str(model),
        "size_bytes": len(payload),
        "sha256": hashlib.sha256(payload).hexdigest(),
    }


def test_model_file_provenance_none_passthrough():
    assert evidence.model_file_provenance(None) is None


def test_git_info_shape():
    info = evidence.git_info()
    assert set(info) == {"revision", "short", "branch", "dirty", "untracked_count"}
    assert isinstance(info["revision"], str) and info["revision"]
    assert info["dirty"] is None or isinstance(info["dirty"], bool)


def test_benchmark_main_script_reexports_evidence_helpers():
    """bvc.git_info / bvc.model_file_provenance 必须是同一函数对象（迁移兼容）。"""
    code = (
        "import sys; sys.path.insert(0, '.')\n"
        "from benchmark import benchmark_visioncore_cutover as bvc\n"
        "from benchmark import evidence\n"
        "assert bvc.git_info is evidence.git_info\n"
        "assert bvc.model_file_provenance is evidence.model_file_provenance\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True, text=True, cwd=str(ROOT), timeout=120,
    )
    assert proc.returncode == 0, proc.stderr


def test_e2e_evidence_modules_are_stdlib_only():
    """CI 轻量守护：导入 verdict/evidence 模块不得带入 numpy/PyQt/torch。"""
    assert_import_clean(
        ["benchmark.e2e_evidence", "benchmark.evidence"],
        ["numpy", "PyQt6", "torch", "cv2", "av"],
    )
