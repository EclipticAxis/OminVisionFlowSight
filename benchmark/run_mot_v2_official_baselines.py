#!/usr/bin/env python3
"""One-command official baseline benchmark on MotCore-V2 caches (external sandbox).

Safety:
- External official repos run via subprocess.run inside ThreadPoolExecutor (no
  multiprocessing re-import of this script; __main__ guard still present).
- TrackEval runs sequentially in the main process via mot_v2_eval.
- Official post-filters replicated by external runners; uniform global params.
- Original GT never modified; half_dev/half_val filtered from continuous runs.

Usage:
  venv\\Scripts\\python.exe benchmark/run_mot_v2_official_baselines.py ^
    --cache-dir "G:\\基准测试\\_mot_v2_cache\\mot17\\train\\yolo26s_i1440_c03" ^
    --gt-base-dir "G:\\基准测试\\MOTChallenge\\MOT17\\train" ^
    --benchmark MOT17 --split train --mode half_dev ^
    --out-dir "G:\\基准测试\\_mot_v2_runs\\baselines_yolo26s_i1440_half_dev"
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

EXTERNAL_ROOT = Path(r"G:\基准测试\_external_trackers")
RUNNER_ONE = EXTERNAL_ROOT / "runner" / "run_external.py"
RUNNER_MORE = EXTERNAL_ROOT / "runner" / "run_external_more.py"


def default_jobs(has_gmc: bool, is_mot20: bool) -> list[tuple]:
    cmc = "cache" if has_gmc else "none"
    mot20 = bool(is_mot20)
    bt_match = 0.7 if mot20 else 0.8
    tt_det, tt_init, tt_match = (0.4, 0.4, 0.55) if mot20 else (0.6, 0.7, 0.7)
    bt_params_base = {
        "track_thresh": 0.6,
        "track_buffer": 30,
        "match_thresh": 0.7 if mot20 else 0.9,
        "mot20": mot20,
    }
    btsort_params = {
        "track_high_thresh": 0.6,
        "track_low_thresh": 0.1,
        "new_track_thresh": 0.7,
        "track_buffer": 30,
        "match_thresh": bt_match,
        "proximity_thresh": 0.5,
        "appearance_thresh": 0.25,
        "mot20": mot20,
        "cmc_method": cmc,
    }
    tt_params = {
        "det_thr": tt_det,
        "init_thr": tt_init,
        "match_thr": tt_match,
        "tai_thr": 0.55,
        "min_len": 3,
        "min_box_area": 100.0,
        "max_time_lost": 50 if mot20 else 60,
        "data_path": "MOT20" if mot20 else "MOT17",
        # 显式声明数据集语义（与 data_path 一致）：控制官方 TrackTrack 的
        # 数据集分支（track.py:92 Dance 速度清零、run.py:72 aspect 过滤）。
        "dataset": "MOT20" if mot20 else "MOT17",
    }
    ocsort_params = {
        "det_thresh": 0.4,
        "max_age": 30,
        "min_hits": 3,
        "iou_threshold": 0.3,
        "delta_t": 3,
        "asso_func": "iou",
        "inertia": 0.2,
        "use_byte": False,
    }
    return [
        ("bytetrack_official", RUNNER_ONE, "bytetrack_official", "none", bt_params_base),
        ("botsort_official_motion", RUNNER_ONE, "botsort_official", "none", {**btsort_params, "cmc_method": "none"}),
        (f"botsort_official_{cmc}gmc_osnet", RUNNER_ONE, "botsort_official", "reid", btsort_params),
        ("ocsort_official", RUNNER_MORE, "ocsort_official", "none", ocsort_params),
        ("tracktrack_official_osnet", RUNNER_MORE, "tracktrack_official", "reid", tt_params),
    ]


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache-dir", type=Path, required=True)
    p.add_argument("--gt-base-dir", type=Path, required=True)
    p.add_argument("--benchmark", required=True)
    p.add_argument("--split", default="train")
    p.add_argument("--mode", choices=("full", "half_dev", "half_val"), default="half_dev")
    p.add_argument("--seqs", default=None)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--params-overrides", default=None)
    a = p.parse_args(argv)

    meta = json.loads((a.cache_dir / "meta.json").read_text(encoding="utf-8"))
    seq_names = [s.strip() for s in a.seqs.split(",")] if a.seqs else list(meta["sequences"])
    has_gmc = bool(meta.get("has_gmc"))
    is_mot20 = a.benchmark.upper() == "MOT20"
    jobs = default_jobs(has_gmc, is_mot20)
    if a.params_overrides:
        ov_map = json.loads(a.params_overrides)
        jobs = [(tag, sc, ad, ap_src, {**params, **ov_map.get(tag, {})}) for (tag, sc, ad, ap_src, params) in jobs]

    out_dir = a.out_dir
    ext_full = out_dir / "external_full"
    trackers_root = out_dir / "trackers"
    trackers_root.mkdir(parents=True, exist_ok=True)
    py = sys.executable

    def run_one(job):
        tag, script, adapter, app_src, params = job
        out_sub = ext_full / tag
        cmd = [
            py, "-X", "utf8", str(script), "--adapter", adapter,
            "--cache-dir", str(a.cache_dir), "--seqs", ",".join(seq_names),
            "--out-dir", str(out_sub), "--params-json", json.dumps(params),
            "--app-source", app_src,
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
        if proc.returncode != 0:
            raise RuntimeError(f"{tag} failed:\n{proc.stderr[-1500:]}")
        return tag

    with ThreadPoolExecutor(max_workers=a.workers) as pool:
        for done_tag in pool.map(run_one, jobs):
            print(f"[external done] {done_tag}", flush=True)

    from benchmark.mot_v2_cache import read_seq_meta
    from benchmark.mot_v2_eval import (
        filter_rows_for_mode, materialize_subset_gt, run_trackeval_for_tags, write_mot_results,
    )

    seq_L = {s: read_seq_meta(a.gt_base_dir / s).seq_length for s in seq_names}
    for tag, *_ in jobs:
        for seq in seq_names:
            raw = []
            with (ext_full / tag / f"{seq}.txt").open("r", encoding="utf-8") as fh:
                for line in fh:
                    parts = line.strip().split(",")
                    if len(parts) >= 7:
                        raw.append((int(float(parts[0])), int(float(parts[1]))) + tuple(float(x) for x in parts[2:7]))
            write_mot_results(filter_rows_for_mode(raw, seq_L[seq], a.mode), trackers_root / tag / f"{seq}.txt")

    gt_eval = a.gt_base_dir
    if a.mode != "full":
        gt_eval = materialize_subset_gt(a.gt_base_dir, seq_names, out_dir / f"gt_{a.mode}", a.mode)
    tags = [j[0] for j in jobs]
    res = run_trackeval_for_tags(
        gt_dir=gt_eval, trackers_root=trackers_root, tags=tags, out_dir=out_dir / "eval",
        benchmark=a.benchmark, split=a.split, seq_names=seq_names,
    )
    ranked = sorted(tags, key=lambda t: -res[t]["combined"].get("HOTA", 0.0))
    lines = ["| rank | tag | HOTA | AssA | DetA | IDF1 | MOTA | IDSW |", "|---|---|---|---|---|---|---|---|"]
    for i, t in enumerate(ranked, 1):
        c = res[t]["combined"]
        lines.append(
            f"| {i} | {t} | {c.get('HOTA', 0):.2f} | {c.get('AssA', 0):.2f} | {c.get('DetA', 0):.2f} "
            f"| {c.get('IDF1', 0):.2f} | {c.get('MOTA', 0):.2f} | {int(c.get('IDSW', 0))} |"
        )
    table = "\n".join(lines) + "\n"
    (out_dir / "leaderboard.md").write_text(table, encoding="utf-8")
    print(table, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
