#!/usr/bin/env python3
"""并行消融与统一排行运行器（MOT V2 研发漏斗阶段 1/2 工具）。

支持在同一协议（full / half_dev / half_val）与同一检测/特征缓存下，并行运行多组
`mot_v2_proto`、`consensus_mot` 或 `legacy_vdp` 参数配置，并合并已由外部子进程写入的 tracker 结果
（--external-results <tag_dir_parent>），统一用 TrackEval COMBINED 口径排名。

因果切片说明：half_dev 只依赖第 1..H 帧，因此 half_dev 仅运行前 H 帧与运行全序列后
裁剪结果严格逐字节等价；half_val 会从第 1 帧连续运行到 L 帧再裁第 H+1..L 帧。
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

# 小矩阵多进程并行时限制单进程 BLAS 线程数，避免 N 进程 x 多线程互相争抢
for _env_k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_env_k, "1")

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

_W_SEQS: dict[str, object] = {}
_W_CTX: dict[str, object] = {}


def _load_one_seq(ctx: dict, s: str):
    from benchmark.mot_v2_cache import load_mot_det_txt, load_sequence, read_seq_meta
    from benchmark.mot_v2_types import DetFrame, SequenceInput

    if ctx["det_source"] == "cache":
        return load_sequence(ctx["cache_dir"], s)
    sdir = Path(ctx["gt_base_dir"]) / s
    meta = read_seq_meta(sdir)
    by_f = load_mot_det_txt(sdir / ctx.get("public_det_rel", "det/det.txt"), meta.seq_length)
    dets = []
    for f in range(1, meta.seq_length + 1):
        rows = by_f.get(f, [])
        xy = np.array([r[0] for r in rows], dtype=np.float32).reshape(-1, 4)
        cf = np.array([r[1] for r in rows], dtype=np.float32)
        dets.append(DetFrame(xy, cf))
    return SequenceInput(meta, dets)


def _init_worker(ctx: dict, seq_names: list[str]) -> None:
    global _W_SEQS, _W_CTX
    _W_CTX = ctx
    _W_SEQS = {s: _load_one_seq(ctx, s) for s in seq_names}


def _run_one_config(job: tuple[str, str, dict]) -> tuple[str, float, int]:
    from benchmark.mot_v2_eval import LegacyVDPAdapter, filter_rows_for_mode, run_tracker_sequence, write_mot_results

    tag, tracker_type, params = job
    out_root = Path(_W_CTX["out_dir"]) / "trackers"
    mode = _W_CTX["mode"]
    t0 = time.time()
    n_rows = 0
    for s, seq in _W_SEQS.items():
        meta = seq.meta
        H = meta.seq_length // 2
        if mode == "half_dev":
            from benchmark.mot_v2_types import SeqMeta, SequenceInput
            sub_meta = SeqMeta(s, meta.im_width, meta.im_height, H, meta.frame_rate)
            run_seq = SequenceInput(sub_meta, seq.dets[:H], gmc=(seq.gmc[:H] if seq.gmc is not None else None))
        else:
            run_seq = seq
        if tracker_type == "mot_v2_proto":
            from benchmark.mot_v2_proto import MotV2Config, MotV2Prototype
            trk = MotV2Prototype(MotV2Config(**params), meta.im_width, meta.im_height)
        elif tracker_type == "consensus_mot":
            from benchmark.mot_v2_proto.consensus_tracker import (
                ConsensusMotConfig,
                ConsensusMotTracker,
            )
            trk = ConsensusMotTracker(
                ConsensusMotConfig(**params),
                meta.im_width,
                meta.im_height,
                fps=meta.frame_rate,
            )
        elif tracker_type == "legacy_vdp":
            trk = LegacyVDPAdapter(im_width=meta.im_width, im_height=meta.im_height, **params)
        else:
            raise ValueError(f"未知 tracker_type: {tracker_type}")
        rows = run_tracker_sequence(trk, run_seq)
        rows_f = filter_rows_for_mode(rows, meta.seq_length, mode)
        write_mot_results(rows_f, out_root / tag / f"{s}.txt")
        n_rows += len(rows_f)
    return tag, time.time() - t0, n_rows


def _eval_part(job: tuple) -> dict:
    from benchmark.mot_v2_eval import run_trackeval_for_tags

    gt_sub, trackers_root, group_tags, out_dir, benchmark, split, seq_names = job
    return run_trackeval_for_tags(
        gt_dir=Path(gt_sub),
        trackers_root=Path(trackers_root),
        tags=group_tags,
        out_dir=Path(out_dir),
        benchmark=benchmark,
        split=split,
        seq_names=list(seq_names),
    )


def run_experiment(spec: dict) -> dict:
    from benchmark.mot_v2_eval import filter_rows_for_mode, materialize_subset_gt

    out_dir = Path(spec["out_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "spec.json").write_text(json.dumps(spec, indent=2, ensure_ascii=False), encoding="utf-8")

    seq_names = list(spec["seq_names"])
    mode = spec.get("mode", "half_dev")
    ctx = {
        "det_source": spec.get("det_source", "cache"),
        "cache_dir": spec.get("cache_dir"),
        "gt_base_dir": spec["gt_base_dir"],
        "public_det_rel": spec.get("public_det_rel", "det/det.txt"),
        "mode": mode,
        "out_dir": str(out_dir),
    }
    configs = list(spec["configs"])
    jobs = [(c["tag"], c["tracker_type"], c.get("params", {})) for c in configs]

    # 如提供外部结果目录（<dir>/<tag>/<seq>.txt 为全序列输出），按 mode 过滤后并入 trackers_root
    for ext in spec.get("external_results", []):
        src_dir = Path(ext["dir"])
        for tag in ext["tags"]:
            dst_dir = out_dir / "trackers" / tag
            dst_dir.mkdir(parents=True, exist_ok=True)
            for s in seq_names:
                src_f = src_dir / tag / f"{s}.txt"
                raw_rows = []
                with src_f.open("r", encoding="utf-8") as fh:
                    for line in fh:
                        parts = line.strip().split(",")
                        if len(parts) >= 6:
                            raw_rows.append((int(float(parts[0])), int(float(parts[1]))) + tuple(float(x) for x in parts[2:7]))
                # 从缓存/meta 拿 seq_length
                if ctx["det_source"] == "cache":
                    meta_json = json.loads((Path(ctx["cache_dir"]) / "meta.json").read_text(encoding="utf-8"))
                    L = int(meta_json["seq_meta"][s]["seq_length"])
                else:
                    from benchmark.mot_v2_cache import read_seq_meta
                    L = read_seq_meta(Path(ctx["gt_base_dir"]) / s).seq_length
                write_rows = filter_rows_for_mode(raw_rows, L, mode)
                from benchmark.mot_v2_eval import write_mot_results
                write_mot_results(write_rows, dst_dir / f"{s}.txt")

    t0 = time.time()
    track_workers = int(spec.get("track_workers", 8))
    if jobs:
        with ProcessPoolExecutor(max_workers=track_workers, initializer=_init_worker, initargs=(ctx, seq_names)) as pool:
            for tag, dt, nr in pool.map(_run_one_config, jobs):
                print(f"[track done] {tag}: {dt:.2f}s, rows={nr}", flush=True)
    t_track = time.time() - t0

    gt_sub = Path(spec["gt_base_dir"])
    if mode != "full":
        gt_sub = materialize_subset_gt(gt_sub, seq_names, out_dir / f"gt_{mode}", mode)

    all_tags = [c["tag"] for c in configs] + [t for ext in spec.get("external_results", []) for t in ext["tags"]]
    # 保留同时存在于 trackers_root 中的 tag（去重保序）
    seen = set()
    all_tags = [t for t in all_tags if (Path(out_dir) / "trackers" / t).is_dir() and not (t in seen or seen.add(t))]

    eval_workers = max(1, int(spec.get("eval_workers", 4)))
    groups = [all_tags[i::eval_workers] for i in range(eval_workers) if all_tags[i::eval_workers]]
    eval_jobs = [
        (str(gt_sub), str(out_dir / "trackers"), g, str(out_dir / "eval_parts" / f"part_{i}"), spec["benchmark"], spec["split"], seq_names)
        for i, g in enumerate(groups)
    ]
    t1 = time.time()
    merged: dict = {}
    if len(eval_jobs) == 1:
        merged.update(_eval_part(eval_jobs[0]))
    else:
        with ProcessPoolExecutor(max_workers=len(eval_jobs)) as pool:
            for part_res in pool.map(_eval_part, eval_jobs):
                merged.update(part_res)
    t_eval = time.time() - t1

    (out_dir / "metrics.json").write_text(json.dumps(merged, indent=2, ensure_ascii=False), encoding="utf-8")

    ranked = sorted(all_tags, key=lambda t: -(merged.get(t, {}).get("combined", {}).get("HOTA") or 0.0))
    md = [
        f"# 实验排行（{spec.get('name', '')} | {spec['benchmark']}/{spec['split']} mode={mode} 序列数={len(seq_names)}）",
        "",
        f"跟踪并行耗时 {t_track:.1f}s，TrackEval 并行耗时 {t_eval:.1f}s。统一全局参数、禁止按序列调参。",
        "",
        "| 排名 | tag | HOTA | AssA | DetA | IDF1 | MOTA | IDSW | Frag |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for rank, tag in enumerate(ranked, 1):
        c = merged.get(tag, {}).get("combined", {})
        def f(k):
            v = c.get(k)
            if v is None:
                return "-"
            return f"{v:.0f}" if k in ("IDSW", "Frag") else f"{v:.2f}"
        md.append(f"| {rank} | {tag} | {f('HOTA')} | {f('AssA')} | {f('DetA')} | {f('IDF1')} | {f('MOTA')} | {f('IDSW')} | {f('Frag')} |")
    md_text = "\n".join(md) + "\n"
    (out_dir / "leaderboard.md").write_text(md_text, encoding="utf-8")
    print(md_text, flush=True)
    return merged


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--spec", type=Path, required=True, help="实验规格 JSON 路径")
    args = p.parse_args(argv)
    spec = json.loads(args.spec.read_text(encoding="utf-8"))
    run_experiment(spec)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
