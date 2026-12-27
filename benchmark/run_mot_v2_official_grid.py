#!/usr/bin/env python3
r"""官方外部基线全局参数网格运行器（MotCore-V2，确定性 / 可断点 / 可复用）。

硬安全契约：
- 外部官方代码只由本脚本用 ThreadPoolExecutor + subprocess.run 启动
  仓库外 runner 子进程（绝不用 ProcessPoolExecutor，绝不在仓库内 import
  外部跟踪器代码）；adapter 白名单映射到 runner/run_external*.py；
- TrackEval 只在主进程顺序调用一次 benchmark.mot_v2_eval.run_trackeval_for_tags，
  不并行起 TrackEval 进程；
- 绝不修改原始 GT；half_dev/half_val 用 materialize_subset_gt +
  filter_rows_for_mode 派生（half_val 帧号平移、tracker 不断链冷启动）；
- reuse 目录只读（复制/重裁进本次统一 TrackEval，绝不写回）；
- 模块顶层轻量（仅标准库），torch/cv2/TrackEval 均函数内延迟 import。

Python API：
    run_grid(spec: dict, *, python_executable=None, external_root=None, resume=None) -> dict

spec 字段见 validate_and_normalize_spec docstring。
"""
from __future__ import annotations

import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# 外部官方 tracker 仓库根（仓库外沙盒，禁止 import，只能 subprocess 调用）
EXTERNAL_ROOT = Path(r"G:\基准测试\_external_trackers")

# adapter → runner 脚本（白名单，仅此 5 个 adapter）
ADAPTER_SCRIPTS: dict[str, str] = {
    "bytetrack_official": "runner/run_external.py",
    "botsort_official": "runner/run_external.py",
    "vdp_legacy": "runner/run_external.py",
    "tracktrack_official": "runner/run_external_more.py",
    "ocsort_official": "runner/run_external_more.py",
}

VALID_APP_SOURCES = ("none", "reid", "p3")
VALID_MODES = ("full", "half_dev", "half_val")

JOB_SPEC_FILENAME = "mot_v2_job_spec.json"

# 排行榜数值列的格式化规则：指标键 → ("float" 两位小数 | "int" 整数)
_LEADERBOARD_FLOAT_KEYS = ("HOTA", "AssA", "DetA", "IDF1", "MOTA")
_LEADERBOARD_INT_KEYS = ("IDSW", "Frag")


# ---------------------------------------------------------------------------
# spec 校验与规范化（纯函数，不碰文件系统，除 seq_names="auto" 读 meta.json）
# ---------------------------------------------------------------------------

def _validate_tag(tag: Any, *, context: str) -> str:
    """校验 tag：非空字符串、非 "." / ".."、不含 "/" 或 "\\"。"""
    if not isinstance(tag, str) or not tag:
        raise ValueError(f"{context}: tag 必须是非空字符串，实际 {tag!r}")
    if tag in (".", "..") or "/" in tag or "\\" in tag:
        raise ValueError(f"{context}: tag 非法 {tag!r}（不允许 . / .. / 路径分隔符）")
    return tag


def validate_and_normalize_spec(spec: dict, meta_sequences: list[str] | None = None) -> dict:
    """校验并补全 spec 缺省字段，返回规范化 dict（不修改入参）。

    spec 字段：
    - cache_dir / gt_base_dir / out_dir（必填，str 或 Path，统一转 str）；
    - benchmark（必填，str）；
    - split（默认 "train"）、mode（full|half_dev|half_val，默认 "half_dev"）；
    - seq_names：显式 list[str] 或 "auto"（默认；meta_sequences 为 None 时
      读 <cache_dir>/meta.json 的 sequences）；
    - jobs：list[{tag, adapter, app_source="none", params={}}]，校验
      adapter ∈ ADAPTER_SCRIPTS、app_source ∈ VALID_APP_SOURCES、tag 合法
      且在 jobs 内唯一；
    - reuse：可选 {tag: 既有 external_full/<tag> 目录}，key 不得与 jobs 的
      tag 重名（防止同名参数歧义）；
    - workers（默认 6）、resume（默认 False）。
    """
    if not isinstance(spec, dict):
        raise TypeError(f"spec 必须是 dict，实际 {type(spec).__name__}")

    norm: dict[str, Any] = {}
    for key in ("cache_dir", "gt_base_dir", "out_dir"):
        value = spec.get(key)
        if value is None or str(value) == "":
            raise ValueError(f"spec 缺少必填字段 {key!r}")
        norm[key] = str(Path(value))
    benchmark = spec.get("benchmark")
    if not isinstance(benchmark, str) or not benchmark:
        raise ValueError(f"spec.benchmark 必须是非空字符串，实际 {benchmark!r}")
    norm["benchmark"] = benchmark

    split = spec.get("split", "train")
    if not isinstance(split, str) or not split:
        raise ValueError(f"spec.split 必须是非空字符串，实际 {split!r}")
    norm["split"] = split

    mode = spec.get("mode", "half_dev")
    if mode not in VALID_MODES:
        raise ValueError(f"spec.mode 必须是 {VALID_MODES} 之一，实际 {mode!r}")
    norm["mode"] = mode

    seq_names = spec.get("seq_names", "auto")
    if isinstance(seq_names, str):
        if seq_names != "auto":
            raise ValueError(f"spec.seq_names 字符串只支持 'auto'，实际 {seq_names!r}")
        if meta_sequences is None:
            meta_path = Path(norm["cache_dir"]) / "meta.json"
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            meta_sequences = list(meta.get("sequences") or [])
        if not meta_sequences:
            raise ValueError("spec.seq_names='auto' 但未发现任何序列（meta.json sequences 为空）")
        seq_names = list(meta_sequences)
    elif isinstance(seq_names, (list, tuple)):
        seq_names = [str(s) for s in seq_names]
    else:
        raise TypeError(f"spec.seq_names 必须是 list 或 'auto'，实际 {type(seq_names).__name__}")
    if not seq_names:
        raise ValueError("spec.seq_names 不能为空列表")
    norm["seq_names"] = seq_names

    raw_jobs = spec.get("jobs")
    if not isinstance(raw_jobs, list) or not raw_jobs:
        raise ValueError("spec.jobs 必须是非空 list")
    jobs: list[dict[str, Any]] = []
    seen_tags: set[str] = set()
    for i, raw in enumerate(raw_jobs):
        if not isinstance(raw, dict):
            raise TypeError(f"spec.jobs[{i}] 必须是 dict，实际 {type(raw).__name__}")
        tag = _validate_tag(raw.get("tag"), context=f"spec.jobs[{i}]")
        if tag in seen_tags:
            raise ValueError(f"spec.jobs: tag 重复 {tag!r}")
        seen_tags.add(tag)
        adapter = raw.get("adapter")
        if adapter not in ADAPTER_SCRIPTS:
            raise ValueError(
                f"spec.jobs[{i}]: adapter 必须是 {sorted(ADAPTER_SCRIPTS)} 之一，实际 {adapter!r}"
            )
        app_source = raw.get("app_source", "none")
        if app_source not in VALID_APP_SOURCES:
            raise ValueError(
                f"spec.jobs[{i}]: app_source 必须是 {VALID_APP_SOURCES} 之一，实际 {app_source!r}"
            )
        params = raw.get("params", {})
        if not isinstance(params, dict):
            raise TypeError(f"spec.jobs[{i}]: params 必须是 dict，实际 {type(params).__name__}")
        jobs.append({"tag": tag, "adapter": adapter, "app_source": app_source, "params": dict(params)})
    norm["jobs"] = jobs

    raw_reuse = spec.get("reuse") or {}
    if not isinstance(raw_reuse, dict):
        raise TypeError(f"spec.reuse 必须是 dict，实际 {type(raw_reuse).__name__}")
    reuse: dict[str, str] = {}
    for tag, src in raw_reuse.items():
        tag = _validate_tag(tag, context="spec.reuse")
        if tag in seen_tags:
            raise ValueError(f"spec.reuse: tag {tag!r} 与 jobs 重名（防止同名参数歧义）")
        if not isinstance(src, (str, Path)) or str(src) == "":
            raise ValueError(f"spec.reuse[{tag!r}]: 目录必须是非空字符串/Path，实际 {src!r}")
        reuse[tag] = str(Path(src))
    norm["reuse"] = reuse

    workers = spec.get("workers", 6)
    if not isinstance(workers, int) or isinstance(workers, bool) or workers < 1:
        raise ValueError(f"spec.workers 必须是正整数，实际 {workers!r}")
    norm["workers"] = workers

    resume = spec.get("resume", False)
    if not isinstance(resume, bool):
        raise TypeError(f"spec.resume 必须是 bool，实际 {type(resume).__name__}")
    norm["resume"] = resume
    return norm


# ---------------------------------------------------------------------------
# 子进程命令构造与断点续跑（纯函数，方便单测）
# ---------------------------------------------------------------------------

def build_external_command(
    job: dict,
    *,
    python_executable: str,
    script_path: Path,
    cache_dir: str,
    seq_names: list[str],
    out_sub: Path,
) -> list[str]:
    """按硬契约构造外部 runner 子进程命令（逐参数对应，顺序固定）。"""
    return [
        python_executable,
        "-X", "utf8",
        str(script_path),
        "--adapter", job["adapter"],
        "--cache-dir", str(cache_dir),
        "--seqs", ",".join(seq_names),
        "--out-dir", str(out_sub),
        "--params-json", json.dumps(job["params"], ensure_ascii=False),
        "--app-source", job["app_source"],
    ]


def _job_spec_payload(job: dict, cache_dir: str, seq_names: list[str]) -> dict:
    """断点续跑比对的规范 job 描述（字段集合与取值精确匹配才允许跳过）。"""
    return {
        "adapter": job["adapter"],
        "app_source": job["app_source"],
        "params": job["params"],
        "cache_dir": str(cache_dir),
        "seq_names": list(seq_names),
    }


def _resume_matches(out_sub: Path, payload: dict, seq_names: list[str]) -> bool:
    """resume=True 时判断是否允许跳过子进程：spec 文件内容精确相等且全序列输出齐全。"""
    spec_path = out_sub / JOB_SPEC_FILENAME
    if not spec_path.is_file():
        return False
    try:
        saved = json.loads(spec_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False
    if saved != payload:
        return False
    return all((out_sub / f"{seq}.txt").is_file() for seq in seq_names)


def _run_one_job(
    job: dict,
    *,
    python_executable: str,
    script_path: Path,
    cache_dir: str,
    seq_names: list[str],
    out_dir: Path,
    resume: bool,
) -> str:
    """单 job：断点命中则跳过；否则 subprocess 跑外部 runner 并写 spec 文件。

    返回 tag。子进程非零退出抛 RuntimeError（附 stderr 末尾 ≤1500 字）。
    """
    out_sub = Path(out_dir) / "external_full" / job["tag"]
    payload = _job_spec_payload(job, cache_dir, seq_names)
    if resume and _resume_matches(out_sub, payload, seq_names):
        print(f"[grid skip (resume)] {job['tag']}", flush=True)
        return job["tag"]

    cmd = build_external_command(
        job,
        python_executable=python_executable,
        script_path=script_path,
        cache_dir=cache_dir,
        seq_names=seq_names,
        out_sub=out_sub,
    )
    proc = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
    if proc.returncode != 0:
        raise RuntimeError(f"{job['tag']} 外部 runner 失败 (exit={proc.returncode}):\n{(proc.stderr or '')[-1500:]}")
    # 成功后写 spec 文件（mkdir 后直写；该文件仅用于断点比对，覆盖无害）
    out_sub.mkdir(parents=True, exist_ok=True)
    (out_sub / JOB_SPEC_FILENAME).write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"[grid done] {job['tag']}", flush=True)
    return job["tag"]


# ---------------------------------------------------------------------------
# Pareto 非支配筛选（纯函数）
# ---------------------------------------------------------------------------

def pareto_tags(results: dict) -> list[str]:
    """五维 Pareto 非支配筛选：HOTA↑、AssA↑、IDF1↑、MOTA↑、IDSW↓。

    对每个 tag 取 results[tag]["combined"]；缺失指标按该维方向的最劣值处理
    （最大化维用 -inf，最小化维 IDSW 用 +inf），即缺失不会靠"没有数据"占优；
    A 支配 B 当且仅当 A 在所有五维不劣于 B 且至少一维严格更好。
    返回非支配 tag 列表：按 HOTA 降序（缺失视为 -inf）、tag 字典序 tie-break，
    保证确定性。
    """
    dims: list[tuple[str, bool]] = [("HOTA", True), ("AssA", True), ("IDF1", True), ("MOTA", True), ("IDSW", False)]

    def _val(tag: str, key: str) -> float:
        v = (results.get(tag) or {}).get("combined", {}).get(key)
        if v is None:
            return float("-inf") if key != "IDSW" else float("inf")
        return float(v)

    def _dominates(a: str, b: str) -> bool:
        if a == b:
            return False
        not_worse = True
        strictly_better = False
        for key, maximize in dims:
            va, vb = _val(a, key), _val(b, key)
            if maximize:
                if va < vb:
                    not_worse = False
                    break
                if va > vb:
                    strictly_better = True
            else:
                if va > vb:
                    not_worse = False
                    break
                if va < vb:
                    strictly_better = True
        return not_worse and strictly_better

    tags = sorted(results.keys())
    nondominated = [t for t in tags if not any(_dominates(o, t) for o in tags)]
    return sorted(nondominated, key=lambda t: (-_val(t, "HOTA"), t))


# ---------------------------------------------------------------------------
# 结果行解析 / 排行榜写出
# ---------------------------------------------------------------------------

def _read_mot_rows(path: Path) -> list[tuple[int, int, float, float, float, float, float]]:
    """读取外部全序列 <seq>.txt：仅保留 7+ 列行，转为 MOT 行元组。"""
    raw: list[tuple[int, int, float, float, float, float, float]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            parts = line.strip().split(",")
            if len(parts) >= 7:
                raw.append(
                    (int(float(parts[0])), int(float(parts[1]))) + tuple(float(x) for x in parts[2:7])
                )
    return raw


def _fmt_metric(value: Any, kind: str) -> str:
    """排行榜单元格格式化：float 两位小数、int 整数、缺失 "-"。"""
    if value is None:
        return "-"
    if kind == "int":
        return str(int(round(float(value))))
    return f"{float(value):.2f}"


def _write_leaderboard(
    out_dir: Path,
    *,
    ranked: list[str],
    results: dict,
    adapter_of: dict[str, str],
    pareto: list[str],
) -> None:
    """写 leaderboard.md / leaderboard.csv：rank, tag, adapter, Pareto, HOTA, AssA,
    DetA, IDF1, MOTA, IDSW, Frag；按 HOTA 降序（并列按 tag 字典序），缺失显示 "-"。
    """
    pareto_set = set(pareto)
    header = ["rank", "tag", "adapter", "Pareto", "HOTA", "AssA", "DetA", "IDF1", "MOTA", "IDSW", "Frag"]

    def _row(i: int, tag: str) -> list[str]:
        combined = (results.get(tag) or {}).get("combined", {})
        cells = [str(i), tag, adapter_of.get(tag, "-"), "yes" if tag in pareto_set else "-"]
        for key in _LEADERBOARD_FLOAT_KEYS:
            cells.append(_fmt_metric(combined.get(key), "float"))
        for key in _LEADERBOARD_INT_KEYS:
            cells.append(_fmt_metric(combined.get(key), "int"))
        return cells

    rows = [_row(i, t) for i, t in enumerate(ranked, 1)]

    # markdown
    md_lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    md_lines += ["| " + " | ".join(r) + " |" for r in rows]
    md_lines.append("")
    (out_dir / "leaderboard.md").write_text("\n".join(md_lines), encoding="utf-8")

    # csv（stdlib csv 模块，逗号分隔、标题一行）
    import csv

    with (out_dir / "leaderboard.csv").open("w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(header)
        writer.writerows(rows)


# ---------------------------------------------------------------------------
# 网格主入口
# ---------------------------------------------------------------------------

def run_grid(
    spec: dict,
    *,
    python_executable: str | None = None,
    external_root: Path | str | None = None,
    resume: bool | None = None,
) -> dict:
    """跑官方外部基线参数网格并统一 TrackEval 评测（确定性、可断点、可复用）。

    流程：规范化 spec → 落盘 grid_spec.json → ThreadPoolExecutor 并行 subprocess
    跑外部 runner（resume 精确匹配可跳过；reuse 目录只读校验）→ 每个 tag 的全序列
    输出经 filter_rows_for_mode 裁切写 trackers/<tag>/ → 非 full 模式物化派生 GT →
    主进程顺序调一次 run_trackeval_for_tags → 落盘 ranked_summary.json /
    leaderboard.md / leaderboard.csv / pareto_summary.json。

    参数：
    - spec：见 validate_and_normalize_spec docstring；
    - python_executable：子进程 Python（默认 sys.executable）；
    - external_root：外部沙盒根（默认模块常量 EXTERNAL_ROOT）；
    - resume：覆盖 spec["resume"]（None 用 spec 值，默认 False）。

    返回 {"results", "ranked", "pareto", "tags", "out_dir", "mode", "benchmark"}。
    """
    norm = validate_and_normalize_spec(spec)
    if resume is not None:
        norm["resume"] = bool(resume)
    resume_flag = norm["resume"]

    cache_dir = norm["cache_dir"]
    gt_base_dir = Path(norm["gt_base_dir"])
    out_dir = Path(norm["out_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    # 落盘规范化完整 spec，保证可复现
    (out_dir / "grid_spec.json").write_text(
        json.dumps(norm, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    ext_root = Path(external_root) if external_root is not None else EXTERNAL_ROOT
    py = python_executable or sys.executable
    seq_names = norm["seq_names"]
    jobs = norm["jobs"]
    reuse = norm["reuse"]
    mode = norm["mode"]

    # 序列长度（供 filter_rows_for_mode；seqinfo.ini 为准）
    from benchmark.mot_v2_cache import read_seq_meta

    seq_lengths = {s: read_seq_meta(gt_base_dir / s).seq_length for s in seq_names}

    # reuse 目录只读校验：所有 <seq>.txt 必须存在（绝不写回）
    for tag, src in reuse.items():
        src_path = Path(src)
        missing = [s for s in seq_names if not (src_path / f"{s}.txt").is_file()]
        if missing:
            raise FileNotFoundError(f"reuse[{tag!r}] 缺少序列输出: {missing}（目录 {src_path}）")

    # 1) 并行跑需要执行的 jobs（ThreadPoolExecutor + subprocess，绝不 import 外部代码）
    todo = [j for j in jobs]
    if todo:
        with ThreadPoolExecutor(max_workers=norm["workers"]) as pool:
            futures = [
                pool.submit(
                    _run_one_job,
                    job,
                    python_executable=py,
                    script_path=ext_root / ADAPTER_SCRIPTS[job["adapter"]],
                    cache_dir=cache_dir,
                    seq_names=seq_names,
                    out_dir=out_dir,
                    resume=resume_flag,
                )
                for job in todo
            ]
            for fut in futures:
                fut.result()  # 任一失败立即抛错（RuntimeError），不进入评测阶段

    # 2) 汇总每个 tag 的全序列输出源：新跑/断点 → external_full/<tag>；reuse → 原目录
    tag_source: dict[str, Path] = {j["tag"]: out_dir / "external_full" / j["tag"] for j in jobs}
    for tag, src in reuse.items():
        tag_source[tag] = Path(src)
    all_tags = [j["tag"] for j in jobs] + list(reuse.keys())  # 保序：jobs 在前

    # 3) 裁切写正式 trackers 目录（reuse 原目录绝不修改）
    from benchmark.mot_v2_eval import filter_rows_for_mode, write_mot_results

    trackers_root = out_dir / "trackers"
    for tag in all_tags:
        src_dir = tag_source[tag]
        for seq in seq_names:
            raw = _read_mot_rows(src_dir / f"{seq}.txt")
            filtered = filter_rows_for_mode(raw, seq_lengths[seq], mode)
            write_mot_results(filtered, trackers_root / tag / f"{seq}.txt")

    # 4) 派生 GT（绝不触碰原始 GT）+ 主进程顺序调一次 TrackEval
    from benchmark.mot_v2_eval import materialize_subset_gt, run_trackeval_for_tags

    gt_eval = gt_base_dir
    if mode != "full":
        gt_eval = materialize_subset_gt(gt_base_dir, seq_names, out_dir / f"gt_{mode}", mode)

    results = run_trackeval_for_tags(
        gt_dir=gt_eval,
        trackers_root=trackers_root,
        tags=all_tags,
        out_dir=out_dir / "eval",
        benchmark=norm["benchmark"],
        split=norm["split"],
        seq_names=seq_names,
    )

    # 5) 落盘：ranked_summary.json（run_trackeval_for_tags 返回值同 schema）
    (out_dir / "ranked_summary.json").write_text(
        json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    # 排序：HOTA 降序（缺失视为 0.0），并列按 tag 字典序，保证确定性
    ranked = sorted(
        all_tags,
        key=lambda t: (-float((results.get(t) or {}).get("combined", {}).get("HOTA") or 0.0), t),
    )
    pareto = pareto_tags(results)
    adapter_of = {j["tag"]: j["adapter"] for j in jobs}
    _write_leaderboard(out_dir, ranked=ranked, results=results, adapter_of=adapter_of, pareto=pareto)

    pareto_summary = {
        "pareto_nondominated_tags": pareto,
        "dimensions": "HOTA↑, AssA↑, IDF1↑, MOTA↑, IDSW↓（缺失指标按方向取 -inf/+inf，不参与占优）",
        "ordering": "HOTA 降序，tag 字典序 tie-break（确定性）",
    }
    (out_dir / "pareto_summary.json").write_text(
        json.dumps(pareto_summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    return {
        "results": results,
        "ranked": ranked,
        "pareto": pareto,
        "tags": all_tags,
        "out_dir": str(out_dir),
        "mode": mode,
        "benchmark": norm["benchmark"],
    }


def main(argv: list[str] | None = None) -> int:
    """CLI 入口：从 JSON spec 文件跑网格（供人工/自动化复用）。"""
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spec", type=Path, required=True, help="grid spec JSON 文件路径")
    parser.add_argument("--python-executable", default=None, help="子进程 Python（默认 sys.executable）")
    parser.add_argument("--external-root", type=Path, default=None, help="外部沙盒根（默认内置 EXTERNAL_ROOT）")
    parser.add_argument("--resume", action="store_true", help="断点续跑（覆盖 spec.resume）")
    args = parser.parse_args(argv)

    spec = json.loads(args.spec.read_text(encoding="utf-8"))
    summary = run_grid(
        spec,
        python_executable=args.python_executable,
        external_root=args.external_root,
        resume=True if args.resume else None,
    )
    print(f"[grid eval done] ranked={summary['ranked']} pareto={summary['pareto']}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
