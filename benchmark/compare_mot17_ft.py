#!/usr/bin/env python3
r"""微调检测器 A/B 对比（跨 det_cache_version 的显式对照，#1 域微调管线第 3 步）。

背景（docs/detector-upgrade-eval.md §7.3）：``check_regression.py compare``
的对齐键含 ``det_cache_version``（防止检测口径不同被静默混比）。域微调的
**目的本身就是换检测器**——微调报告（det_yolo26s_mot17ft_v1）与基线报告
（det_yolov8n_v1）直接 compare 必然 NO COMPARE（退出码 2）。本脚本把
"检测器是受试变量"这一意图显式化：

  - 两份报告先过 check_regression 的 schema v2 校验（坏报告不参与对比）；
  - 将两份报告 meta.det_cache_version 归一为 ``cross-detector-ab`` 后复用
    check_regression.compare_reports 的全部对齐/门槛/渲染逻辑——
    det_protocol / stride / filter / backend / 六开关 / iou_threshold
    仍严格对齐，任一不匹配照旧 NO COMPARE；
  - 可选 --baseline-tracker / --current-tracker 限定参与对比的 tracker
    （如基线报告含多检测器时只取 yolo26s 行）。

退出码与 check_regression compare 一致：0=通过；1=存在超门槛回归；
2=NO COMPARE（无任何同配置 tracker 对）。

注意：HOTA/AssA 回退 > 容差、IDSW 上升超允许值仍判 FAIL——微调模型
相对基线**不允许**出现超门槛回退；预期是全面提升，DetA 提升为主要收益。

运行示例：
    venv/Scripts/python.exe benchmark/compare_mot17_ft.py \
        --baseline benchmark/results/20261127_detector_mot17_private.json \
        --current benchmark/results/20261210_detector_mot17_ft.json \
        --baseline-tracker auto_all_yolo26s_s1_frcnn \
        --current-tracker auto_all_yolo26s_mot17ft_s1_priv
"""
from __future__ import annotations

import argparse
import copy
import sys
from pathlib import Path

# 项目根目录入 sys.path，保证从任意 cwd 运行都能 import benchmark.*
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from benchmark import check_regression as cr

# 归一化标记：声明"检测器差异是受试变量"，绕过 det_cache_version 对齐
CROSS_DETECTOR_TOKEN = "cross-detector-ab"


def normalize_for_cross_detector(report: dict) -> dict:
    """深拷贝报告并把 meta.det_cache_version 归一为跨检测器标记。"""
    out = copy.deepcopy(report)
    meta = out.setdefault("meta", {})
    meta["det_cache_version"] = CROSS_DETECTOR_TOKEN
    return out


def restrict_trackers(report: dict, tags: list[str], *, side: str) -> dict:
    """只保留指定 tracker（同步裁剪溯源字段）；tag 缺失时报错（不静默）。"""
    trackers = report.get("trackers", {}) or {}
    missing = [t for t in tags if t not in trackers]
    if missing:
        raise ValueError(
            f"{side} 报告不含指定 tracker: {missing}（可选: {sorted(trackers)}）"
        )
    out = copy.deepcopy(report)
    keep = set(tags)
    out["trackers"] = {t: v for t, v in trackers.items() if t in keep}
    meta = out.setdefault("meta", {})
    for key in ("tracker_revisions", "tracker_flags", "iou_threshold_by_tracker"):
        mapping = meta.get(key)
        if isinstance(mapping, dict):
            meta[key] = {t: v for t, v in mapping.items() if t in keep}
    return out


def run_compare(
    baseline: dict,
    current: dict,
    *,
    hota_tol: float = cr.DEFAULT_HOTA_TOL,
    allow_idsw_increase: float = 0,
) -> cr.CompareResult:
    """跨检测器对比：归一 det_cache_version 后复用 check_regression 逻辑。"""
    return cr.compare_reports(
        normalize_for_cross_detector(baseline),
        normalize_for_cross_detector(current),
        hota_tol=hota_tol,
        allow_idsw_increase=allow_idsw_increase,
    )


def _load_validated(path: Path) -> dict | None:
    """加载 + schema 校验；失败打印并返回 None。"""
    try:
        report = cr.load_report(path)
    except ValueError as exc:
        print(f"错误: {path}: {exc}", file=sys.stderr)
        return None
    errors, warnings = cr.validate_report(report, str(path))
    for warning in warnings:
        print(f"警告: {warning}")
    if errors:
        print(f"错误: {path} schema 校验未通过，无法对比:", file=sys.stderr)
        for error in errors:
            print(f"  - {error}", file=sys.stderr)
        return None
    return report


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="compare_mot17_ft",
        description="微调检测器 A/B 对比（跨 det_cache_version 显式对照；"
                    "其余对齐键与门槛同 check_regression compare）",
    )
    p.add_argument("--baseline", required=True, type=Path, help="基线报告 JSON")
    p.add_argument("--current", required=True, type=Path, help="微调报告 JSON")
    p.add_argument("--baseline-tracker", default=None,
                   help="只对比基线中的指定 tracker（逗号分隔，默认全部）")
    p.add_argument("--current-tracker", default=None,
                   help="只对比 current 中的指定 tracker（逗号分隔，默认全部）")
    p.add_argument("--hota-tol", type=float, default=cr.DEFAULT_HOTA_TOL,
                   help=f"HOTA/AssA 绝对回退容差（默认 {cr.DEFAULT_HOTA_TOL}）")
    p.add_argument("--allow-idsw-increase", type=float, default=0,
                   help="允许的 IDSW 上升幅度（默认 0）")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    baseline = _load_validated(args.baseline)
    current = _load_validated(args.current)
    if baseline is None or current is None:
        return 1
    try:
        if args.baseline_tracker:
            baseline = restrict_trackers(
                baseline,
                [t.strip() for t in args.baseline_tracker.split(",") if t.strip()],
                side="baseline",
            )
        if args.current_tracker:
            current = restrict_trackers(
                current,
                [t.strip() for t in args.current_tracker.split(",") if t.strip()],
                side="current",
            )
    except ValueError as exc:
        print(f"错误: {exc}", file=sys.stderr)
        return 1

    result = run_compare(
        baseline, current,
        hota_tol=args.hota_tol,
        allow_idsw_increase=args.allow_idsw_increase,
    )
    print(f"说明: 跨检测器对比——det_cache_version 已归一为 "
          f"{CROSS_DETECTOR_TOKEN!r}（检测器为受试变量）；"
          f"det_protocol/stride/filter/backend/六开关/iou 仍严格对齐。")
    print(cr.render_compare(result))
    if not result.pairs:
        return 2  # NO COMPARE：与 check_regression compare 语义一致
    return 0 if result.ok else 1


if __name__ == "__main__":
    sys.exit(main())
