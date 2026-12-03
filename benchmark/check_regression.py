#!/usr/bin/env python3
"""MOT 基准自动回归网：报告 schema 校验 + 同配置回归对比（P2-7）。

职责（docs/tracking-quality-benchmark.md §6.2）：
  - ``validate``      单份/多份报告 schema v2 校验（缺字段/指标越界/空序列 → fail，
                      ``-dirty`` revision → warning 不强制 fail）；
  - ``validate-dir``  目录下全部 *.json 报告批量校验（供 CI 静态校验入库报告，
                      不需数据集/GPU）；
  - ``compare``       两份报告按 tracker 配置对齐后做回归对比：
                      HOTA/AssA 绝对回退 > 容差（默认 0.002）→ fail；
                      IDSW 上升超过 --allow-idsw-increase（默认 0）→ fail；
                      DetA 回退仅 warn；MOTA 仅打印参考。

对齐键（同配置才对比）：det_protocol + det_cache_version + stride +
filter_type + backend + tracker_flags（六开关）+ iou_threshold。

退出码：0=通过；1=校验失败或存在超门槛回归；2=NO COMPARE（compare 无任何
同配置 tracker 对，零对比不允许静默通过）。

纯离线：仅标准库，无 trackeval/torch import 副作用；argparse 在 main() 内。
"""
from __future__ import annotations

import argparse
import fnmatch
import json
import math
import sys
from dataclasses import dataclass, field
from pathlib import Path

# §4 报告字段契约（report_schema_version=2）
REPORT_SCHEMA_VERSION = 2
METRIC_KEYS = ("HOTA", "AssA", "DetA", "IDF1", "MOTA", "IDSW")
# [0,1] 区间指标；IDSW 单独校验（>=0 且有限）
RATIO_METRICS = ("HOTA", "AssA", "DetA", "IDF1", "MOTA")
# 对齐键中的 tracker 六开关（与 evaluate_trackeval 落盘的 _FLAG_KEYS 一致）
FLAG_KEYS = ("nsa_enabled", "ocm_enabled", "hmiou_enabled",
             "oru_enabled", "ocr_enabled", "tcm_enabled")

DEFAULT_HOTA_TOL = 0.002


# ---------------------------------------------------------------------------
# 加载
# ---------------------------------------------------------------------------

def load_report(path: Path) -> dict:
    """读取并解析报告 JSON；结构非法时抛 ValueError。"""
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"无法读取/解析 JSON: {exc}") from exc
    if not isinstance(data, dict):
        raise ValueError("报告顶层必须是 JSON object")
    return data


# ---------------------------------------------------------------------------
# validate
# ---------------------------------------------------------------------------

def validate_report(report: dict, name: str = "<report>") -> tuple[list[str], list[str]]:
    """校验单份报告，返回 (errors, warnings)。errors 非空即 fail。"""
    errors: list[str] = []
    warnings: list[str] = []

    meta = report.get("meta")
    if not isinstance(meta, dict):
        return [f"{name}: 缺少 meta 对象"], warnings

    if meta.get("report_schema_version") != REPORT_SCHEMA_VERSION:
        errors.append(
            f"{name}: meta.report_schema_version 应为 {REPORT_SCHEMA_VERSION}，"
            f"实际为 {meta.get('report_schema_version')!r}"
        )

    seqs = meta.get("evaluated_sequences")
    if not isinstance(seqs, list) or not seqs:
        errors.append(f"{name}: meta.evaluated_sequences 缺失或为空列表")
    else:
        if any(not isinstance(s, str) or not s for s in seqs):
            errors.append(f"{name}: meta.evaluated_sequences 含非字符串/空序列名")
        if len(set(seqs)) != len(seqs):
            dupes = sorted({s for s in seqs if seqs.count(s) > 1})
            errors.append(f"{name}: meta.evaluated_sequences 存在重复序列: {dupes}")

    revision = meta.get("revision")
    if not revision or not isinstance(revision, str):
        errors.append(f"{name}: meta.revision 缺失或非法")
    elif revision.endswith("-dirty"):
        warnings.append(f"{name}: meta.revision 含 -dirty 脏指纹（{revision}），不可作为复现锚点")

    tracker_revisions = meta.get("tracker_revisions")
    if not isinstance(tracker_revisions, dict) or not tracker_revisions:
        errors.append(f"{name}: meta.tracker_revisions 缺失或为空")
    else:
        for tag, rev in tracker_revisions.items():
            if isinstance(rev, str) and rev.endswith("-dirty"):
                warnings.append(
                    f"{name}: tracker_revisions[{tag}] 含 -dirty 脏指纹（{rev}）"
                )

    trackers = report.get("trackers")
    if not isinstance(trackers, dict) or not trackers:
        errors.append(f"{name}: trackers 缺失或为空")
        return errors, warnings

    for tag, entry in trackers.items():
        where = f"{name}: trackers[{tag}]"
        if not isinstance(entry, dict):
            errors.append(f"{where} 不是对象")
            continue
        combined = entry.get("combined")
        if not isinstance(combined, dict):
            errors.append(f"{where}.combined 缺失或不是对象")
            continue
        for key in METRIC_KEYS:
            if key not in combined:
                errors.append(f"{where}.combined 缺少指标 {key}")
        for key in RATIO_METRICS:
            val = combined.get(key)
            if val is None:
                continue  # 缺字段已单独报错
            if not isinstance(val, (int, float)) or isinstance(val, bool) \
                    or not math.isfinite(val) or not (0.0 <= val <= 1.0):
                errors.append(
                    f"{where}.combined.{key} 应为 [0,1] 有限数，实际为 {val!r}"
                )
        idsw = combined.get("IDSW")
        if idsw is not None:
            if not isinstance(idsw, (int, float)) or isinstance(idsw, bool) \
                    or not math.isfinite(idsw) or idsw < 0:
                errors.append(
                    f"{where}.combined.IDSW 应为 >=0 的有限数，实际为 {idsw!r}"
                )

    return errors, warnings


# ---------------------------------------------------------------------------
# compare
# ---------------------------------------------------------------------------

def _config_key(meta: dict, flags: dict | None) -> tuple:
    """tracker 配置对齐键：同配置才允许回归对比。"""
    flag_vals = tuple((flags or {}).get(k) for k in FLAG_KEYS)
    return (
        meta.get("det_protocol"),
        meta.get("det_cache_version"),
        meta.get("stride"),
        meta.get("filter_type"),
        meta.get("backend"),
        flag_vals,
        meta.get("iou_threshold"),
    )


def _format_key(key: tuple) -> str:
    det_protocol, det_cache, stride, filt, backend, flags, iou = key
    flag_str = ",".join(
        f"{k.split('_')[0]}={'on' if v else ('off' if v is False else '?')}"
        for k, v in zip(FLAG_KEYS, flags)
    )
    return (f"det={det_protocol}/{det_cache} stride={stride} filter={filt} "
            f"backend={backend} flags[{flag_str}] iou={iou}")


@dataclass
class PairResult:
    """一对同配置 tracker 的对比结果。"""
    baseline_tag: str
    current_tag: str
    key: tuple
    deltas: dict = field(default_factory=dict)      # metric -> (base, curr, delta)
    failures: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


@dataclass
class CompareResult:
    pairs: list[PairResult] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)   # 配置不匹配等提示（不影响结论）
    failures: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.failures


def compare_reports(
    baseline: dict,
    current: dict,
    *,
    hota_tol: float = DEFAULT_HOTA_TOL,
    allow_idsw_increase: float = 0,
) -> CompareResult:
    """按配置键对齐 baseline/current 的 tracker 并做回归对比。"""
    result = CompareResult()

    b_meta, c_meta = baseline.get("meta", {}), current.get("meta", {})
    b_trackers = baseline.get("trackers", {}) or {}
    c_trackers = current.get("trackers", {}) or {}
    b_flags = b_meta.get("tracker_flags") or {}
    c_flags = c_meta.get("tracker_flags") or {}

    # 按配置键分组
    def group(trackers: dict, meta: dict, flags_by_tag: dict) -> dict[tuple, list[str]]:
        groups: dict[tuple, list[str]] = {}
        for tag in trackers:
            key = _config_key(meta, flags_by_tag.get(tag))
            groups.setdefault(key, []).append(tag)
        return groups

    b_groups = group(b_trackers, b_meta, b_flags)
    c_groups = group(c_trackers, c_meta, c_flags)

    for key in sorted(set(b_groups) | set(c_groups), key=repr):
        label = _format_key(key)
        if key not in c_groups:
            result.notes.append(f"配置仅存在于基线（current 无同配置 tracker）: {label} "
                                f"({', '.join(sorted(b_groups[key]))})")
            continue
        if key not in b_groups:
            result.notes.append(f"配置仅存在于 current（无同配置基线，跳过对比）: {label} "
                                f"({', '.join(sorted(c_groups[key]))})")
            continue

        b_tags = sorted(b_groups[key])
        c_tags = sorted(c_groups[key])
        # 同配置组内配对：优先同名 tag，其余按排序后顺序配对
        pairs: list[tuple[str, str]] = []
        remaining_c = list(c_tags)
        for tag in b_tags:
            if tag in remaining_c:
                pairs.append((tag, tag))
                remaining_c.remove(tag)
        remaining_b = [t for t in b_tags if all(t != p[0] for p in pairs)]
        for b_tag, c_tag in zip(remaining_b, remaining_c):
            pairs.append((b_tag, c_tag))
        paired_b = {p[0] for p in pairs}
        paired_c = {p[1] for p in pairs}
        for tag in b_tags:
            if tag not in paired_b:
                result.notes.append(f"基线 tracker 无配对（同配置下 current 数量不足）: "
                                    f"{tag} [{label}]")
        for tag in c_tags:
            if tag not in paired_c:
                result.notes.append(f"current tracker 无配对（同配置下基线数量不足）: "
                                    f"{tag} [{label}]")

        for b_tag, c_tag in pairs:
            pair = _compare_pair(
                b_tag, c_tag, key,
                b_trackers[b_tag].get("combined") or {},
                c_trackers[c_tag].get("combined") or {},
                hota_tol=hota_tol,
                allow_idsw_increase=allow_idsw_increase,
            )
            result.pairs.append(pair)
            result.failures.extend(pair.failures)
            result.warnings.extend(pair.warnings)

    return result


def _compare_pair(
    b_tag: str,
    c_tag: str,
    key: tuple,
    base: dict,
    curr: dict,
    *,
    hota_tol: float,
    allow_idsw_increase: float,
) -> PairResult:
    pair = PairResult(b_tag, c_tag, key)
    label = f"{b_tag} -> {c_tag} [{_format_key(key)}]"

    for metric in METRIC_KEYS:
        b_val, c_val = base.get(metric), curr.get(metric)
        if not isinstance(b_val, (int, float)) or not isinstance(c_val, (int, float)):
            pair.failures.append(f"{label}: 指标 {metric} 缺失或非法（基线 {b_val!r} / current {c_val!r}）")
            continue
        delta = c_val - b_val
        pair.deltas[metric] = (b_val, c_val, delta)

        if metric in ("HOTA", "AssA") and -delta > hota_tol:
            pair.failures.append(
                f"{label}: {metric} 绝对回退 {-delta:.6f} > 容差 {hota_tol} "
                f"({b_val:.6f} -> {c_val:.6f})"
            )
        elif metric == "IDSW" and delta > allow_idsw_increase:
            pair.failures.append(
                f"{label}: IDSW 上升 {delta:+.0f} 超过允许值 {allow_idsw_increase:+.0f} "
                f"({b_val:.0f} -> {c_val:.0f})"
            )
        elif metric == "DetA" and -delta > hota_tol:
            pair.warnings.append(
                f"{label}: DetA 回退 {-delta:.6f}（{b_val:.6f} -> {c_val:.6f}），"
                f"仅告警——检测器变更属预期路径，须在 PR 中说明"
            )
    return pair


def render_compare(result: CompareResult) -> str:
    """渲染 Δ 表 + 总结论（人读）。"""
    lines: list[str] = []
    for pair in result.pairs:
        lines.append(f"== {pair.baseline_tag} -> {pair.current_tag} ==")
        lines.append(f"   配置: {_format_key(pair.key)}")
        lines.append(f"   {'指标':<6} {'基线':>12} {'current':>12} {'Δ':>12}")
        for metric in METRIC_KEYS:
            if metric not in pair.deltas:
                continue
            b_val, c_val, delta = pair.deltas[metric]
            lines.append(f"   {metric:<6} {b_val:>12.6f} {c_val:>12.6f} {delta:>+12.6f}")
        lines.append("")
    for note in result.notes:
        lines.append(f"提示: {note}")
    for warn in result.warnings:
        lines.append(f"警告: {warn}")
    lines.append("")
    if not result.pairs:
        lines.append("结论: NO COMPARE（无同配置 tracker 对，未做任何指标对比；"
                     "检查两份报告的对齐键，或以 --hota-tol/--allow-idsw-increase 之外的方式确认口径）")
    elif result.failures:
        lines.append(f"结论: FAIL（{len(result.failures)} 项回归）")
        for failure in result.failures:
            lines.append(f"  - {failure}")
    else:
        lines.append(f"结论: PASS（{len(result.pairs)} 对同配置 tracker 无超门槛回归）")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# 子命令
# ---------------------------------------------------------------------------

def _validate_paths(paths: list[Path]) -> int:
    total_errors: list[str] = []
    total_warnings: list[str] = []
    for path in paths:
        try:
            report = load_report(path)
        except ValueError as exc:
            total_errors.append(f"{path}: {exc}")
            continue
        errors, warnings = validate_report(report, str(path))
        total_errors.extend(errors)
        total_warnings.extend(warnings)
    for warning in total_warnings:
        print(f"警告: {warning}")
    if total_errors:
        print(f"校验失败（{len(total_errors)} 项）:", file=sys.stderr)
        for error in total_errors:
            print(f"  - {error}", file=sys.stderr)
        return 1
    print(f"校验通过: {len(paths)} 份报告 schema v2 合规"
          f"（{len(total_warnings)} 条警告）")
    return 0


def cmd_validate(args: argparse.Namespace) -> int:
    return _validate_paths([Path(p) for p in args.reports])


def cmd_validate_dir(args: argparse.Namespace) -> int:
    directory = Path(args.directory)
    if not directory.is_dir():
        print(f"错误: 目录不存在: {directory}", file=sys.stderr)
        return 1
    paths = [p for p in sorted(directory.glob("*.json"))
             if not any(fnmatch.fnmatchcase(p.name, pat) for pat in args.exclude)]
    skipped = [p for p in sorted(directory.glob("*.json")) if p not in paths]
    for path in skipped:
        # 显式排除必须可见（防静默收窄），并说明原因由调用方在 --exclude 注释中给出
        print(f"跳过（--exclude 显式排除）: {path.name}")
    if not paths:
        print(f"错误: 目录下没有待校验的 *.json 报告: {directory}", file=sys.stderr)
        return 1
    return _validate_paths(paths)


def cmd_compare(args: argparse.Namespace) -> int:
    base_path, curr_path = Path(args.baseline), Path(args.current)
    reports = []
    for path in (base_path, curr_path):
        try:
            report = load_report(path)
        except ValueError as exc:
            print(f"错误: {path}: {exc}", file=sys.stderr)
            return 1
        # compare 前先过 schema 校验：坏报告不参与对比，避免误判
        errors, warnings = validate_report(report, str(path))
        for warning in warnings:
            print(f"警告: {warning}")
        if errors:
            print(f"错误: {path} schema 校验未通过，无法对比:", file=sys.stderr)
            for error in errors:
                print(f"  - {error}", file=sys.stderr)
            return 1
        reports.append(report)

    result = compare_reports(
        reports[0], reports[1],
        hota_tol=args.hota_tol,
        allow_idsw_increase=args.allow_idsw_increase,
    )
    print(render_compare(result))
    if not result.pairs:
        return 2  # NO COMPARE：对齐键无一匹配，区别于回归 FAIL(1)，防止"零对比静默通过"
    return 0 if result.ok else 1


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="check_regression",
        description="MOT 基准报告 schema 校验与回归对比（docs/tracking-quality-benchmark.md §6.2）",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_val = sub.add_parser("validate", help="校验一份或多份报告（schema v2）")
    p_val.add_argument("reports", nargs="+", help="报告 JSON 路径")
    p_val.set_defaults(func=cmd_validate)

    p_dir = sub.add_parser("validate-dir", help="批量校验目录下全部 *.json 报告")
    p_dir.add_argument("directory", help="报告目录（如 benchmark/results）")
    p_dir.add_argument("--exclude", action="append", default=[],
                       metavar="GLOB",
                       help="按文件名 glob 显式排除（可重复；排除项逐条打印，不静默）")
    p_dir.set_defaults(func=cmd_validate_dir)

    p_cmp = sub.add_parser("compare", help="同配置回归对比 baseline vs current")
    p_cmp.add_argument("baseline", help="基线报告 JSON")
    p_cmp.add_argument("current", help="当前报告 JSON")
    p_cmp.add_argument("--hota-tol", type=float, default=DEFAULT_HOTA_TOL,
                       help=f"HOTA/AssA 绝对回退容差（默认 {DEFAULT_HOTA_TOL}）")
    p_cmp.add_argument("--allow-idsw-increase", type=float, default=0,
                       help="允许的 IDSW 上升幅度（默认 0，即任何上升均 fail）")
    p_cmp.set_defaults(func=cmd_compare)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
