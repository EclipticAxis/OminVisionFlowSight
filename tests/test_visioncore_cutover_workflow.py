"""Guard rails for the VisionCore cutover CI workflow.

The cutover gate compares the Legacy and Pipeline inference paths, whose
shared post-processing lives in ``ai/inference.py``.  This test locks the
release-engineering contract:

* both trigger zones (``pull_request`` and ``push``) react to changes in
  ``ai/inference.py`` so the gate cannot be skipped by such edits;
* the CI smoke budget stays 2 slots / 10% FPS / 20% P95, and those values
  remain *explicit* CLI overrides so the stricter pre-release defaults in
  ``benchmark/check_visioncore_cutover.py`` (5% / 10%) are never rewritten
  by the CI smoke configuration;
* the gate keeps an explicit ``--min-fps 15`` absolute floor (a backstop
  only — it complements, never replaces, the 2-slot / 10% / 20% smoke
  budgets and the per-run/aggregate regression checks);
* a lightweight guard-test step (pytest + PyYAML only) runs this file and
  the gate tests *before* the heavy benchmark dependencies are installed,
  so contract regressions fail fast.
"""
from __future__ import annotations

import inspect
from fnmatch import fnmatchcase
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
WORKFLOW_PATH = REPO_ROOT / ".github" / "workflows" / "visioncore-cutover.yml"

#: CI smoke budgets, deliberately looser than the pre-release defaults.
CI_MAX_FPS_REGRESSION = "0.10"
CI_MAX_P95_REGRESSION = "0.20"
CI_SLOTS = "2"

#: Absolute FPS backstop enforced by the CI gate (both modes, per-run and
#: aggregate).  It is a floor against "both paths equally slow", not a
#: replacement for the relative regression budgets above.
CI_MIN_FPS = "15"

#: Guard tests that must run in CI before the heavy benchmark dependencies.
GUARD_TEST_FILES = (
    "tests/test_visioncore_cutover_workflow.py",
    "tests/test_visioncore_cutover_gate.py",
    "tests/test_visioncore_e2e_evidence.py",
)

#: Pre-release strict budgets owned by the gate script defaults.
STRICT_MAX_FPS_REGRESSION = 0.05
STRICT_MAX_P95_REGRESSION = 0.10


def _load_workflow() -> dict:
    assert WORKFLOW_PATH.is_file(), f"missing workflow: {WORKFLOW_PATH}"
    with WORKFLOW_PATH.open("r", encoding="utf-8") as fh:
        doc = yaml.safe_load(fh)
    assert isinstance(doc, dict), "workflow YAML must parse to a mapping"
    return doc


def _trigger(doc: dict, name: str) -> dict:
    # YAML 1.1 parses the bare key ``on`` as boolean True.
    triggers = doc.get("on", doc.get(True))
    assert isinstance(triggers, dict), "workflow must define trigger zones"
    zone = triggers.get(name)
    assert isinstance(zone, dict), f"workflow must define a '{name}' trigger with paths"
    return zone


def _step_runs(doc: dict) -> list[str]:
    jobs = doc.get("jobs")
    assert isinstance(jobs, dict) and jobs, "workflow must define jobs"
    runs: list[str] = []
    for job in jobs.values():
        for step in job.get("steps", []):
            run = step.get("run")
            if run:
                runs.append(run)
    return runs


def test_both_triggers_cover_shared_inference_module():
    doc = _load_workflow()
    for zone_name in ("pull_request", "push"):
        paths = _trigger(doc, zone_name).get("paths")
        assert isinstance(paths, list), f"'{zone_name}' trigger must filter by paths"
        assert "ai/inference.py" in paths, (
            f"'{zone_name}' paths must include ai/inference.py so edits to the "
            "Legacy/Pipeline shared post-processing re-run the cutover gate"
        )


def test_ci_smoke_benchmark_budget_stays_two_slots():
    doc = _load_workflow()
    bench = [r for r in _step_runs(doc) if "benchmark_visioncore_cutover.py" in r]
    assert len(bench) == 1, "expected exactly one benchmark step"
    assert f"--slots {CI_SLOTS}" in bench[0], (
        f"CI smoke benchmark must run with --slots {CI_SLOTS}"
    )


def test_ci_smoke_gate_budget_stays_explicit_and_loose():
    doc = _load_workflow()
    gate = [r for r in _step_runs(doc) if "check_visioncore_cutover.py" in r]
    assert len(gate) == 1, "expected exactly one gate step"
    # Budgets must stay explicit CLI overrides, not implicit script defaults.
    assert f"--max-fps-regression {CI_MAX_FPS_REGRESSION}" in gate[0]
    assert f"--max-p95-regression {CI_MAX_P95_REGRESSION}" in gate[0]


def test_ci_gate_keeps_explicit_min_fps_backstop():
    doc = _load_workflow()
    gate = [r for r in _step_runs(doc) if "check_visioncore_cutover.py" in r]
    assert len(gate) == 1, "expected exactly one gate step"
    assert f"--min-fps {CI_MIN_FPS}" in gate[0], (
        "CI gate must keep the explicit --min-fps 15 absolute backstop so a "
        "both-modes-equally-slow run cannot pass on relative regression alone"
    )


def test_ci_runs_guard_tests_before_heavy_dependencies():
    doc = _load_workflow()
    runs = _step_runs(doc)

    guard = [
        r for r in runs
        if "pytest" in r and all(path in r for path in GUARD_TEST_FILES)
    ]
    assert len(guard) == 1, (
        "expected exactly one step running the cutover guard tests "
        f"({', '.join(GUARD_TEST_FILES)})"
    )

    heavy = [i for i, r in enumerate(runs) if "ultralytics" in r or "torch" in r]
    assert heavy, "expected a heavy benchmark dependency install step"
    first_heavy = min(heavy)

    light_install = [
        i for i, r in enumerate(runs)
        if "pip install" in r and "pytest" in r and "PyYAML" in r
    ]
    assert light_install, (
        "expected a lightweight step installing only pytest + PyYAML for the "
        "guard tests"
    )
    assert all(i < first_heavy for i in light_install), (
        "lightweight pytest/PyYAML install must run before heavy dependencies"
    )

    assert runs.index(guard[0]) < first_heavy, (
        "guard tests must run before heavy benchmark dependencies are installed"
    )
    # 轻量步骤自身不得偷渡重型依赖
    assert "ultralytics" not in guard[0] and "torch" not in guard[0]
    for i in light_install:
        assert "ultralytics" not in runs[i] and "torch" not in runs[i]


def test_all_guard_test_files_are_covered_by_trigger_paths():
    doc = _load_workflow()
    for zone_name in ("pull_request", "push"):
        patterns = _trigger(doc, zone_name).get("paths")
        assert isinstance(patterns, list)
        assert "benchmark/**" in patterns, (
            f"{zone_name} must keep benchmark/** so benchmark-only changes trigger CI"
        )
        for test_file in GUARD_TEST_FILES:
            assert any(fnmatchcase(test_file, pattern) for pattern in patterns), (
                f"{test_file} must trigger the {zone_name} workflow; otherwise "
                "its guard can change without running in CI"
            )


def test_benchmark_compatibility_tests_run_after_heavy_dependencies():
    doc = _load_workflow()
    runs = _step_runs(doc)
    heavy = [i for i, r in enumerate(runs) if "ultralytics" in r or "torch" in r]
    compatibility = [
        i for i, r in enumerate(runs)
        if "pytest" in r and "tests/test_visioncore_cutover_benchmark.py" in r
    ]
    assert heavy and len(compatibility) == 1
    assert compatibility[0] > min(heavy), (
        "benchmark compatibility tests must run after numpy/Qt/model dependencies"
    )


def test_strict_prerelease_budgets_not_rewritten_by_ci_defaults():
    from benchmark.check_visioncore_cutover import evaluate_report

    params = inspect.signature(evaluate_report).parameters
    assert params["max_fps_regression"].default == STRICT_MAX_FPS_REGRESSION
    assert params["max_p95_regression"].default == STRICT_MAX_P95_REGRESSION
    # Guard the invariant itself: the CI smoke budget must stay strictly
    # looser than the pre-release defaults it overrides.
    assert float(CI_MAX_FPS_REGRESSION) > STRICT_MAX_FPS_REGRESSION
    assert float(CI_MAX_P95_REGRESSION) > STRICT_MAX_P95_REGRESSION
