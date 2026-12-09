r"""真实摄像头 E2E JSON artifact 的轻量 verdict（stdlib-only）。

本模块定义真实摄像头 E2E（``tests/test_visioncore_real_camera_e2e.py``，
经 ``tests/_visioncore_e2e_support.py`` 落盘）报告文档的 schema、写盘
助手与机器验收 verdict。与 ``benchmark/check_visioncore_cutover.py``
（A/B 性能 gate）互补：本 gate 只管**真实硬件功能证据**是否完整可信，
不做任何性能判断。

报告 schema（schema_version "1.0"）
==================================
{
  "schema_version": "1.0",
  "kind": "visioncore_real_camera_e2e",
  "generated_at_utc": "<ISO-8601 UTC, Z 结尾>",
  "scope": "single" | "multi",
  "reports": [ <模式条目>, ... ]   // 默认必须同时含 legacy 与 pipeline
}

每个模式条目至少包含：
  pipeline_enabled (bool) / mode ("legacy"|"pipeline")、
  device {"names": [str, ...], "slot_count": int}、
  semantic_enforced (bool)、semantic_verified (bool)、
  pipeline_fallback_count (int)、
  frames_to_cell / detection_ready_count / cell_detection_updates (int)、
  git（benchmark.evidence.git_info 形状）、
  model_provenance（benchmark.evidence.model_file_provenance 形状）、
  started_at_utc / finished_at_utc / elapsed_s。

verdict 规则（fail-closed：缺字段 / 类型错误 / 计数不足一律 fail）
=================================================================
默认要求：
  - legacy 与 pipeline 模式条目各恰好 1 份（重复/缺失均 fail）；
  - semantic_enforced 与 semantic_verified 均为 true
    （VDP_E2E_REQUIRE_DETECTION=0 的放宽运行只能得到 false，不能签收）；
  - pipeline_fallback_count == 0；
  - 帧/显示计数（frames_to_cell / detection_ready_count /
    cell_detection_updates）均为正整数；
  - device / 时间（started<=finished, elapsed_s>=0）/ git / model
    provenance 字段完整且类型正确；
  - git 干净（dirty == false 且 revision 已知）。--no-require-clean-git
    用于开发期：unknown / dirty provenance 降级为 "not_measured" 记录，
    不再 fail（字段缺失/类型错误仍然 fail-closed）。
  - elapsed_s 必须 finite（NaN/±inf 一律 fail）；
  - scope=single 时每模式 device.slot_count 必须恰好为 1；
  - scope=multi 时每模式必须携带 slots[] 明细：slot id 从 0 连续唯一、
    数量 == device.slot_count >= 2、每 slot mode 与父一致、
    semantic_enforced/semantic_verified 为 true、
    frames_to_cell/detection_ready_count/cell_detection_updates 为正整数
    （防止聚合计数掩盖单路空数据）；slot 内 git/model/timestamps 不重复
    校验，以父级条目为准。

CLI
===
    venv\\Scripts\\python.exe benchmark\\e2e_evidence.py <report.json> \
        [--require-multi] [--require-slots N] \
        [--require-clean-git | --no-require-clean-git] \
        [--expected-revision <sha>] [--expected-model-sha256 <hex>] \
        [--output verdict.json]

退出码：0 = verdict pass；1 = 证据失败（verdict fail）；
2 = 参数或读取错误（文件缺失 / JSON 解析失败 / 顶层非对象 / 非法参数）。
"""
from __future__ import annotations

import argparse
import json
import math
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

SCHEMA_VERSION = "1.0"
KIND = "visioncore_real_camera_e2e"
VERDICT_KIND = "visioncore_real_camera_e2e_verdict"
SCOPES = ("single", "multi")
MAX_SLOTS = 4

_SHA256_RE = re.compile(r"^[0-9a-fA-F]{64}$")
_MISSING = object()


# ---------------------------------------------------------------------------
# 文档构造 / 落盘
# ---------------------------------------------------------------------------


def utc_now_iso() -> str:
    """当前 UTC 时间的 ISO-8601 表示（毫秒精度，Z 结尾）。"""
    return (
        datetime.now(timezone.utc)
        .isoformat(timespec="milliseconds")
        .replace("+00:00", "Z")
    )


def build_document(scope: str, reports: list[dict]) -> dict:
    """组装顶层报告文档。reports 为各模式条目（E2EReport/MultiE2EReport.to_dict()）。"""
    if scope not in SCOPES:
        raise ValueError(f"非法 scope: {scope!r}（期望 {SCOPES}）")
    return {
        "schema_version": SCHEMA_VERSION,
        "kind": KIND,
        "generated_at_utc": utc_now_iso(),
        "scope": scope,
        "reports": list(reports),
    }


def save_report(document: dict, path: Path | str) -> Path:
    """把报告文档写入 JSON（UTF-8、父目录自动创建），返回落盘路径。"""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        json.dumps(document, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return out


# ---------------------------------------------------------------------------
# verdict
# ---------------------------------------------------------------------------


def _parse_utc(value) -> datetime | None:
    """解析 ISO-8601 UTC 时间戳；任何不符返回 None（fail-closed 由调用方决定）。"""
    if not isinstance(value, str) or not value:
        return None
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return None
    if parsed.tzinfo is None or parsed.utcoffset() != timezone.utc.utcoffset(None):
        return None
    return parsed


def _is_int(value) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


class _Checks:
    """check 记录器：fail 计数决定是否通过；not_measured 只记录不 fail。"""

    def __init__(self) -> None:
        self.items: list[dict] = []

    def record(self, name: str, status: str, detail: str = "") -> None:
        assert status in ("pass", "fail", "not_measured")
        self.items.append({"name": name, "status": status, "detail": detail})

    def require(self, name: str, condition: bool, detail: str = "") -> bool:
        self.record(name, "pass" if condition else "fail", detail)
        return condition

    @property
    def failed(self) -> int:
        return sum(1 for item in self.items if item["status"] == "fail")

    @property
    def not_measured(self) -> int:
        return sum(1 for item in self.items if item["status"] == "not_measured")


def _check_git(
    checks: _Checks, label: str, git, *, require_clean: bool,
    expected_revision: str | None,
) -> None:
    name = f"{label}.git"
    if not isinstance(git, dict):
        checks.record(name, "fail", f"git 必须是对象，得到 {type(git).__name__}")
        return
    revision = git.get("revision")
    branch = git.get("branch")
    dirty = git.get("dirty", _MISSING)
    if not isinstance(revision, str) or not isinstance(branch, str) or (
        dirty is not _MISSING and dirty is not None and not isinstance(dirty, bool)
    ) or "dirty" not in git:
        checks.record(
            name, "fail",
            f"git 字段缺失或类型错误: revision={revision!r} branch={branch!r} dirty={dirty!r}",
        )
        return
    known = bool(revision) and revision != "unknown" and dirty is not None
    clean = known and dirty is False
    detail = f"revision={revision!r} branch={branch!r} dirty={dirty!r}"
    if require_clean:
        checks.record(
            name, "pass" if clean else "fail",
            detail if clean else f"git provenance 不满足 clean 要求: {detail}",
        )
    elif clean:
        checks.record(name, "pass", detail)
    else:
        checks.record(name, "not_measured", f"clean-git 检查已关闭: {detail}")
    if expected_revision is not None:
        checks.require(
            f"{name}.expected_revision",
            revision == expected_revision,
            f"revision={revision!r} 期望 {expected_revision!r}",
        )


def _check_model_provenance(
    checks: _Checks, label: str, provenance,
    expected_model_sha256: str | None,
) -> None:
    name = f"{label}.model_provenance"
    if not isinstance(provenance, dict):
        checks.record(
            name, "fail",
            f"model_provenance 必须是对象，得到 {type(provenance).__name__}",
        )
        return
    path = provenance.get("path")
    size = provenance.get("size_bytes")
    sha = provenance.get("sha256")
    if (
        not isinstance(path, str) or not path
        or not _is_int(size) or size <= 0
        or not isinstance(sha, str) or not _SHA256_RE.match(sha)
    ):
        checks.record(
            name, "fail",
            f"model_provenance 字段缺失或类型错误: path={path!r} size_bytes={size!r} sha256={sha!r}",
        )
        return
    checks.record(name, "pass", f"path={path!r} sha256={sha[:12]}… size_bytes={size}")
    if expected_model_sha256 is not None:
        checks.require(
            f"{name}.expected_sha256",
            sha.lower() == expected_model_sha256.lower(),
            f"sha256={sha!r} 期望 {expected_model_sha256!r}",
        )


def _check_mode_entry(
    checks: _Checks, index: int, entry,
    *, require_clean_git: bool, expected_revision: str | None,
    expected_model_sha256: str | None,
) -> None:
    label = f"reports[{index}]"
    if not isinstance(entry, dict):
        checks.record(label, "fail", f"模式条目必须是对象，得到 {type(entry).__name__}")
        return
    label = f"reports[{index}]({entry.get('mode', '?')})"

    pipeline_enabled = entry.get("pipeline_enabled")
    mode = entry.get("mode")
    if not isinstance(pipeline_enabled, bool) or mode not in ("legacy", "pipeline"):
        checks.record(
            f"{label}.mode", "fail",
            f"pipeline_enabled/mode 缺失或类型错误: {pipeline_enabled!r}/{mode!r}",
        )
    else:
        checks.require(
            f"{label}.mode",
            pipeline_enabled == (mode == "pipeline"),
            f"pipeline_enabled={pipeline_enabled} 与 mode={mode!r} 不一致",
        )

    device = entry.get("device")
    if not isinstance(device, dict):
        checks.record(f"{label}.device", "fail", f"device 必须是对象: {device!r}")
    else:
        names = device.get("names")
        slot_count = device.get("slot_count")
        if (
            not isinstance(names, list) or not names
            or not all(isinstance(n, str) and n for n in names)
            or not _is_int(slot_count) or slot_count < 1
        ):
            checks.record(
                f"{label}.device", "fail",
                f"device 字段缺失或类型错误: names={names!r} slot_count={slot_count!r}",
            )
        else:
            checks.require(
                f"{label}.device",
                slot_count == len(names),
                f"slot_count={slot_count} 与 names={names!r} 数量不一致",
            )

    for field_name in ("semantic_enforced", "semantic_verified"):
        value = entry.get(field_name)
        if not isinstance(value, bool):
            checks.record(
                f"{label}.{field_name}", "fail", f"必须是 bool: {value!r}"
            )
        else:
            checks.require(
                f"{label}.{field_name}", value is True, f"{field_name}={value!r}"
            )

    fallback = entry.get("pipeline_fallback_count")
    if not _is_int(fallback):
        checks.record(
            f"{label}.pipeline_fallback_count", "fail",
            f"必须是 int: {fallback!r}",
        )
    else:
        checks.require(
            f"{label}.pipeline_fallback_count", fallback == 0,
            f"pipeline_fallback_count={fallback}",
        )

    for counter in ("frames_to_cell", "detection_ready_count", "cell_detection_updates"):
        value = entry.get(counter)
        if not _is_int(value):
            checks.record(f"{label}.{counter}", "fail", f"必须是 int: {value!r}")
        else:
            checks.require(f"{label}.{counter}", value > 0, f"{counter}={value}")

    started = _parse_utc(entry.get("started_at_utc"))
    finished = _parse_utc(entry.get("finished_at_utc"))
    if started is None or finished is None:
        checks.record(
            f"{label}.timestamps", "fail",
            "started_at_utc/finished_at_utc 缺失或不是 ISO-8601 UTC 时间戳: "
            f"{entry.get('started_at_utc')!r} / {entry.get('finished_at_utc')!r}",
        )
    else:
        checks.require(
            f"{label}.timestamps", finished >= started,
            f"finished_at_utc 早于 started_at_utc: {started} -> {finished}",
        )
    elapsed = entry.get("elapsed_s")
    if isinstance(elapsed, bool) or not isinstance(elapsed, (int, float)):
        checks.record(f"{label}.elapsed_s", "fail", f"必须是数字: {elapsed!r}")
    else:
        checks.require(
            f"{label}.elapsed_s",
            math.isfinite(elapsed) and elapsed >= 0,
            f"elapsed_s={elapsed}（必须 finite 且 >= 0）",
        )

    _check_git(
        checks, label, entry.get("git"),
        require_clean=require_clean_git, expected_revision=expected_revision,
    )
    _check_model_provenance(
        checks, label, entry.get("model_provenance"), expected_model_sha256,
    )


def _slot_count_of(entry) -> int | None:
    if not isinstance(entry, dict):
        return None
    device = entry.get("device")
    if not isinstance(device, dict):
        return None
    slot_count = device.get("slot_count")
    return slot_count if _is_int(slot_count) else None


def _check_multi_slots(checks: _Checks, index: int, entry: dict) -> None:
    """scope=multi 的逐 slot 明细校验（防聚合计数掩盖单路空数据）。

    校验：slots 为列表且数量 == device.slot_count >= 2；slot id 从 0 起
    连续唯一；每 slot mode 与父一致、semantic_enforced/semantic_verified
    为 true、frames_to_cell/detection_ready_count/cell_detection_updates
    为正整数。slot 内 git/model/timestamps 不重复校验，以父级条目为准。
    """
    label = f"reports[{index}]({entry.get('mode', '?')})"
    slot_count = _slot_count_of(entry)
    if slot_count is not None:
        checks.require(
            f"{label}.multi_slot_count", slot_count >= 2,
            f"scope=multi 要求 device.slot_count >= 2，得到 {slot_count}",
        )
    slots = entry.get("slots")
    if not isinstance(slots, list):
        checks.record(
            f"{label}.slots", "fail",
            f"scope=multi 要求 slots 为非空列表，得到 {type(slots).__name__}",
        )
        return
    checks.require(
        f"{label}.slots.count",
        slot_count is not None and len(slots) == slot_count,
        f"slots 数量 {len(slots)} 与 device.slot_count {slot_count} 不一致",
    )
    seen_ids: list[int] = []
    for pos, slot in enumerate(slots):
        slabel = f"{label}.slots[{pos}]"
        if not isinstance(slot, dict):
            checks.record(
                slabel, "fail", f"slot 条目必须是对象: {type(slot).__name__}"
            )
            continue
        slot_id = slot.get("slot")
        if not _is_int(slot_id):
            checks.record(f"{slabel}.slot", "fail", f"slot id 必须是 int: {slot_id!r}")
        else:
            seen_ids.append(slot_id)
        checks.require(
            f"{slabel}.mode", slot.get("mode") == entry.get("mode"),
            f"slot mode={slot.get('mode')!r} 与父模式 {entry.get('mode')!r} 不一致",
        )
        for field_name in ("semantic_enforced", "semantic_verified"):
            value = slot.get(field_name)
            if not isinstance(value, bool):
                checks.record(
                    f"{slabel}.{field_name}", "fail", f"必须是 bool: {value!r}"
                )
            else:
                checks.require(
                    f"{slabel}.{field_name}", value is True, f"{field_name}={value!r}"
                )
        for counter in (
            "frames_to_cell", "detection_ready_count", "cell_detection_updates",
        ):
            value = slot.get(counter)
            if not _is_int(value):
                checks.record(f"{slabel}.{counter}", "fail", f"必须是 int: {value!r}")
            else:
                checks.require(
                    f"{slabel}.{counter}", value > 0,
                    f"{counter}={value}（聚合计数不得掩盖单路空数据）",
                )
    checks.require(
        f"{label}.slots.ids",
        len(seen_ids) == len(slots) and sorted(seen_ids) == list(range(len(slots))),
        f"slot id 必须从 0 连续唯一，得到 {sorted(seen_ids)}（共 {len(slots)} 条）",
    )


def evaluate_report(
    document,
    *,
    require_multi: bool = False,
    require_slots: int | None = None,
    require_clean_git: bool = True,
    expected_revision: str | None = None,
    expected_model_sha256: str | None = None,
) -> dict:
    """对报告文档做 fail-closed 机器验收，返回 verdict 字典（可 JSON 序列化）。"""
    checks = _Checks()

    if not isinstance(document, dict):
        checks.record("document", "fail", f"顶层必须是对象: {type(document).__name__}")
        document = {}

    checks.require(
        "schema_version", document.get("schema_version") == SCHEMA_VERSION,
        f"schema_version={document.get('schema_version')!r} 期望 {SCHEMA_VERSION!r}",
    )
    checks.require(
        "kind", document.get("kind") == KIND,
        f"kind={document.get('kind')!r} 期望 {KIND!r}",
    )
    checks.require(
        "generated_at_utc", _parse_utc(document.get("generated_at_utc")) is not None,
        f"generated_at_utc={document.get('generated_at_utc')!r} 不是 ISO-8601 UTC 时间戳",
    )
    scope = document.get("scope")
    checks.require("scope", scope in SCOPES, f"scope={scope!r} 期望 {SCOPES}")

    reports = document.get("reports")
    if not isinstance(reports, list) or not reports:
        checks.record(
            "reports", "fail",
            f"reports 必须是非空列表: {type(reports).__name__} len="
            f"{len(reports) if isinstance(reports, list) else 'n/a'}",
        )
        reports = []
    else:
        checks.record("reports", "pass", f"{len(reports)} 份模式条目")

    def _mode_count(name: str) -> int:
        return sum(
            1 for entry in reports
            if isinstance(entry, dict) and entry.get("mode") == name
        )

    checks.require(
        "modes.legacy_exactly_one", _mode_count("legacy") == 1,
        f"legacy 模式条目必须恰好 1 份，得到 {_mode_count('legacy')}",
    )
    checks.require(
        "modes.pipeline_exactly_one", _mode_count("pipeline") == 1,
        f"pipeline 模式条目必须恰好 1 份，得到 {_mode_count('pipeline')}",
    )

    for index, entry in enumerate(reports):
        _check_mode_entry(
            checks, index, entry,
            require_clean_git=require_clean_git,
            expected_revision=expected_revision,
            expected_model_sha256=expected_model_sha256,
        )
        if not isinstance(entry, dict):
            continue
        if scope == "single":
            checks.require(
                f"reports[{index}].single_slot_count",
                _slot_count_of(entry) == 1,
                f"scope=single 要求 device.slot_count == 1，"
                f"得到 {_slot_count_of(entry)}",
            )
        elif scope == "multi":
            _check_multi_slots(checks, index, entry)

    if require_multi:
        checks.require(
            "multi.scope", scope == "multi",
            f"--require-multi 要求 scope='multi'，得到 {scope!r}",
        )
        if reports:
            too_small = [
                i for i, entry in enumerate(reports)
                if (_slot_count_of(entry) or 0) < 2
            ]
            checks.require(
                "multi.slots>=2", not too_small,
                f"多路验收要求每模式至少 2 slot，不足条目索引 {too_small}",
            )
    if require_slots is not None:
        if reports:
            too_small = [
                i for i, entry in enumerate(reports)
                if (_slot_count_of(entry) or 0) < require_slots
            ]
            checks.require(
                "slots.required", not too_small,
                f"要求每模式至少 {require_slots} slot，不足条目索引 {too_small}",
            )

    return {
        "kind": VERDICT_KIND,
        "schema_version": SCHEMA_VERSION,
        "checked_at_utc": utc_now_iso(),
        "verdict": "pass" if checks.failed == 0 else "fail",
        "failed_count": checks.failed,
        "not_measured_count": checks.not_measured,
        "options": {
            "require_multi": require_multi,
            "require_slots": require_slots,
            "require_clean_git": require_clean_git,
            "expected_revision": expected_revision,
            "expected_model_sha256": expected_model_sha256,
        },
        "checks": checks.items,
    }


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="真实摄像头 E2E JSON artifact 的轻量 verdict（0 通过 / 1 证据失败 / 2 参数或读取错误）",
    )
    parser.add_argument("report", help="E2E 报告 JSON 路径（single.json / multi.json）")
    parser.add_argument(
        "--require-multi", action="store_true",
        help="要求 scope=multi 且每模式至少 2 slot",
    )
    parser.add_argument(
        "--require-slots", type=int, default=None, metavar="N",
        help=f"要求每模式至少 N 个 slot（1..{MAX_SLOTS}）",
    )
    parser.add_argument(
        "--require-clean-git", action=argparse.BooleanOptionalAction, default=True,
        help="要求 git 干净（默认开启；--no-require-clean-git 时 unknown/dirty 记 not_measured）",
    )
    parser.add_argument("--expected-revision", default=None, help="期望的 git revision（完整 SHA）")
    parser.add_argument(
        "--expected-model-sha256", default=None,
        help="期望的模型文件 SHA-256（64 位十六进制，大小写不敏感）",
    )
    parser.add_argument("--output", default=None, help="verdict JSON 落盘路径（默认仅打印到 stdout）")
    args = parser.parse_args(argv)

    if args.require_slots is not None and not 1 <= args.require_slots <= MAX_SLOTS:
        print(f"--require-slots 必须在 1..{MAX_SLOTS} 之间: {args.require_slots}", file=sys.stderr)
        return 2
    if args.expected_model_sha256 is not None and not _SHA256_RE.match(
        args.expected_model_sha256
    ):
        print(
            f"--expected-model-sha256 必须是 64 位十六进制: {args.expected_model_sha256!r}",
            file=sys.stderr,
        )
        return 2

    try:
        raw = Path(args.report).read_text(encoding="utf-8")
    except OSError as exc:
        print(f"无法读取报告 {args.report!r}: {exc}", file=sys.stderr)
        return 2
    try:
        document = json.loads(raw)
    except json.JSONDecodeError as exc:
        print(f"报告不是合法 JSON {args.report!r}: {exc}", file=sys.stderr)
        return 2
    if not isinstance(document, dict):
        print(f"报告顶层必须是 JSON 对象: {type(document).__name__}", file=sys.stderr)
        return 2

    verdict = evaluate_report(
        document,
        require_multi=args.require_multi,
        require_slots=args.require_slots,
        require_clean_git=args.require_clean_git,
        expected_revision=args.expected_revision,
        expected_model_sha256=args.expected_model_sha256,
    )
    rendered = json.dumps(verdict, ensure_ascii=False, indent=2) + "\n"
    if args.output:
        out = Path(args.output)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(rendered, encoding="utf-8")
    sys.stdout.write(rendered)
    return 0 if verdict["verdict"] == "pass" else 1


if __name__ == "__main__":
    raise SystemExit(main())
