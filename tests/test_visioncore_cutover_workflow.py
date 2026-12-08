"""Guard rails for the VisionCore cutover CI workflow.

The cutover gate compares the Legacy and Pipeline inference paths, whose
shared post-processing lives in ``ai/inference.py``.  This test locks the
release-engineering contract:

* both trigger zones (``pull_request`` and ``push``) react to changes in
  ``ai/inference.py`` so the gate cannot be skipped by such edits;
* the CI smoke budget stays 2 slots / 10% FPS / 20% P95, and those values
  remain *explicit* CLI overrides so the stricter pre-release defaults in
  ``benchmark/check_visioncore_cutover.py`` (5% / 10%) are never rewritten
  by the CI smoke configuration.
"""
from __future__ import annotations

import inspect
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
WORKFLOW_PATH = REPO_ROOT / ".github" / "workflows" / "visioncore-cutover.yml"

#: CI smoke budgets, deliberately looser than the pre-release defaults.
CI_MAX_FPS_REGRESSION = "0.10"
CI_MAX_P95_REGRESSION = "0.20"
CI_SLOTS = "2"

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


def test_strict_prerelease_budgets_not_rewritten_by_ci_defaults():
    from benchmark.check_visioncore_cutover import evaluate_report

    params = inspect.signature(evaluate_report).parameters
    assert params["max_fps_regression"].default == STRICT_MAX_FPS_REGRESSION
    assert params["max_p95_regression"].default == STRICT_MAX_P95_REGRESSION
    # Guard the invariant itself: the CI smoke budget must stay strictly
    # looser than the pre-release defaults it overrides.
    assert float(CI_MAX_FPS_REGRESSION) > STRICT_MAX_FPS_REGRESSION
    assert float(CI_MAX_P95_REGRESSION) > STRICT_MAX_P95_REGRESSION
