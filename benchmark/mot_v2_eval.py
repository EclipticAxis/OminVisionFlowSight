#!/usr/bin/env python3
r"""MOT V2 离线评测基建（docs/mot-v2-tracker-design.md §3.3 契约实现）。

- run_tracker_sequence: 连续从第 1 帧驱动 tracker 到 seq_length，帧号 1 起输出；
- LegacyVDPAdapter: 把 ai.tracker.DetectionTracker（归一化坐标、旧 schema）
  包装成 §3.1 标准 tracker 协议（像素 DetFrame 输入、像素 xyxy 三元组输出）；
- materialize_subset_gt / filter_rows_for_mode: full / half_dev / half_val
  帧段半分协议，GT 与 tracker 输出同步裁切（half_val 帧号 -= H，不断链冷启动）；
- run_trackeval_for_tags: TrackEval（HOTA/Identity/CLEAR）端到端评测，
  绝不触碰原始 GT 目录（自定义 seqmap 放输出目录）；
- run_trackers_and_eval: 缓存 → 全序列跟踪 → mode 过滤 → GT 物化 → 评测 一站式；
- resolve_protocol: 冻结协议文件 mot_v2_protocols.json 解析（auto_* 序列自动发现）。

顶层只 import 标准库/numpy/benchmark.mot_v2_cache/benchmark.mot_v2_types；
ai.tracker 与 benchmark.evaluate_trackeval 均函数内延迟 import。
"""
from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any, Callable

import numpy as np

from benchmark.mot_v2_cache import load_sequence
from benchmark.mot_v2_types import DetFrame, SeqMeta, SequenceInput

VALID_MODES = ("full", "half_dev", "half_val")

# TrackEval summary/detailed 中需要提取的指标键（存在才提取）
_METRIC_KEYS = ("HOTA", "AssA", "DetA", "IDF1", "MOTA", "IDSW", "Frag", "LocA")


# ---------------------------------------------------------------------------
# 跟踪器驱动
# ---------------------------------------------------------------------------

def run_tracker_sequence(
    tracker: Any,
    seq: SequenceInput,
    im_clip: bool = True,
) -> list[tuple[int, int, float, float, float, float, float]]:
    """tracker 连续从第 1 帧跑到 seq_length，返回 MOT 输出行。

    每帧调 tracker.update(seq.dets[t], gmc=seq.gmc[t] 或 None, dt=1.0)；
    tracker 返回 (track_id, xyxy像素, score) 三元组列表 →
    (frame_1based, track_id, left, top, width, height, conf)。
    im_clip=True 时裁剪到 [0,im_width]x[0,im_height]，width/height=max(0, x2-x1)，
    退化框（宽或高为 0）跳过。
    """
    tracker.reset()
    meta = seq.meta
    rows: list[tuple[int, int, float, float, float, float, float]] = []
    for t in range(meta.seq_length):
        gmc = seq.gmc[t] if seq.gmc is not None else None
        tracks = tracker.update(seq.dets[t], gmc=gmc, dt=1.0)
        frame = t + 1
        for track_id, xyxy, score in tracks:
            x1, y1, x2, y2 = (float(v) for v in np.asarray(xyxy, dtype=np.float64).reshape(4))
            if im_clip:
                x1 = min(max(x1, 0.0), float(meta.im_width))
                y1 = min(max(y1, 0.0), float(meta.im_height))
                x2 = min(max(x2, 0.0), float(meta.im_width))
                y2 = min(max(y2, 0.0), float(meta.im_height))
            width = max(0.0, x2 - x1)
            height = max(0.0, y2 - y1)
            if width <= 0.0 or height <= 0.0:
                continue
            rows.append((frame, int(track_id), x1, y1, width, height, float(score)))
    return rows


class LegacyVDPAdapter:
    """把 ai.tracker.DetectionTracker 适配为 §3.1 标准 tracker 协议。

    DetectionTracker 输入为归一化 [0,1] dict（x1/y1/x2/y2/confidence/label/
    keypoints），输出同样归一化；本适配器负责像素 DetFrame ↔ 归一化 dict 的
    往返转换（im_width/im_height 已知时按像素处理，未知时按已归一化处理）。

    GMC 不被旧 DetectionTracker 消费（无相机补偿入口），按统一签名接受但忽略。
    """

    def __init__(self, im_width: int | None = None, im_height: int | None = None, **tracker_kwargs: Any):
        from ai.tracker import DetectionTracker  # 延迟 import，避免顶层依赖 ai

        if (im_width is None) != (im_height is None):
            raise ValueError("im_width 与 im_height 必须同时提供或同时为 None")
        self._im_width = im_width
        self._im_height = im_height
        self.tracker = DetectionTracker(**tracker_kwargs)

    # -- 帧形状 ------------------------------------------------------------
    def attach_seq_meta(self, im_width: int, im_height: int) -> None:
        """绑定序列帧尺寸（像素模式）。"""
        self._im_width = int(im_width)
        self._im_height = int(im_height)

    def set_frame_shape(self, im_width: int, im_height: int) -> None:
        """attach_seq_meta 的别名，便于 runner 统一调用。"""
        self.attach_seq_meta(im_width, im_height)

    @property
    def im_width(self) -> int | None:
        return self._im_width

    @property
    def im_height(self) -> int | None:
        return self._im_height

    def _has_shape(self) -> bool:
        return self._im_width is not None and self._im_height is not None

    # -- 坐标转换（单元测试覆盖往返误差 <1e-4） -----------------------------
    def _to_normalized(self, dets: DetFrame) -> list[dict]:
        """像素 DetFrame → DetectionTracker 归一化 dict 列表。"""
        xyxy = np.asarray(dets.xyxy, dtype=np.float64).reshape(-1, 4)
        conf = np.asarray(dets.conf, dtype=np.float64).reshape(-1)
        if self._has_shape():
            scale = np.array(
                [float(self._im_width), float(self._im_height),
                 float(self._im_width), float(self._im_height)],
                dtype=np.float64,
            )
            xyxy = xyxy / scale
        out = []
        for i in range(xyxy.shape[0]):
            out.append(
                {
                    "x1": float(xyxy[i, 0]),
                    "y1": float(xyxy[i, 1]),
                    "x2": float(xyxy[i, 2]),
                    "y2": float(xyxy[i, 3]),
                    "confidence": float(conf[i]),
                    "label": "person",
                    "keypoints": [],
                }
            )
        return out

    def _to_pixel(self, tracks: list[dict]) -> list[tuple[int, np.ndarray, float]]:
        """DetectionTracker 归一化输出 dict → (track_id, xyxy像素float32, score)。"""
        res: list[tuple[int, np.ndarray, float]] = []
        for trk in tracks:
            x1, y1 = float(trk["x1"]), float(trk["y1"])
            x2, y2 = float(trk["x2"]), float(trk["y2"])
            if self._has_shape():
                x1 *= float(self._im_width)
                x2 *= float(self._im_width)
                y1 *= float(self._im_height)
                y2 *= float(self._im_height)
            res.append(
                (
                    int(trk["track_id"]),
                    np.array([x1, y1, x2, y2], dtype=np.float32),
                    float(trk.get("confidence", 1.0)),
                )
            )
        return res

    # -- 标准协议 -----------------------------------------------------------
    def reset(self) -> None:
        self.tracker.reset()

    def update(
        self, dets: DetFrame, *, gmc: np.ndarray | None = None, dt: float = 1.0
    ) -> list[tuple[int, np.ndarray, float]]:
        # gmc/dt 为统一签名的一部分；旧 DetectionTracker 无对应入口，按契约忽略
        return self._to_pixel(self.tracker.update(self._to_normalized(dets)))


# ---------------------------------------------------------------------------
# MOT 结果写盘
# ---------------------------------------------------------------------------

def write_mot_results(
    rows: list[tuple[int, int, float, float, float, float, float]], path: Path | str
) -> Path:
    """写 TrackEval 兼容 MOT 结果（与 run_tracking_offline.py 格式一致）：
    frame,id,left:.2f,top:.2f,width:.2f,height:.2f,conf:.4f,-1,-1,-1。"""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as f:
        for r in rows:
            frame, track_id, left, top, width, height, conf = r
            f.write(
                f"{frame},{track_id},{left:.2f},{top:.2f},{width:.2f},"
                f"{height:.2f},{conf:.4f},-1,-1,-1\n"
            )
    return path


# ---------------------------------------------------------------------------
# Half-split 协议：GT 物化 + tracker 输出过滤
# ---------------------------------------------------------------------------

def _read_seq_length(seq_dir: Path) -> int:
    import configparser

    ini_path = seq_dir / "seqinfo.ini"
    if not ini_path.is_file():
        raise FileNotFoundError(f"缺少 seqinfo.ini: {ini_path}")
    parser = configparser.ConfigParser()
    parser.read(ini_path, encoding="utf-8")
    return int(parser["Sequence"]["seqLength"])


def _write_subset_seqinfo(src_seq_dir: Path, out_seq_dir: Path, new_length: int) -> None:
    """复制 seqinfo.ini 并只改写 seqLength，其余字段原样保留。"""
    src_ini = src_seq_dir / "seqinfo.ini"
    if src_ini.is_file():
        out_lines = []
        in_seq_section = False
        replaced = False
        for ln in src_ini.read_text(encoding="utf-8").splitlines():
            stripped = ln.strip()
            if stripped.startswith("[") and stripped.endswith("]"):
                in_seq_section = stripped == "[Sequence]"
                out_lines.append(ln)
                continue
            if in_seq_section and "=" in ln and stripped.lower().startswith("seqlength"):
                # 只替换值，保留原 key 一侧的空白风格（如 "seqLength = "）
                key_part = ln.split("=", 1)[0]
                out_lines.append(f"{key_part}= {new_length}")
                replaced = True
            else:
                out_lines.append(ln)
        if not replaced:
            out_lines.append(f"seqLength= {new_length}")
        out_text = "\n".join(out_lines) + "\n"
    else:
        # 原始目录缺 seqinfo 时合成最小可用版本（仅调用方显式给 override 时才会走到）
        out_text = (
            f"[Sequence]\nname= {out_seq_dir.name}\nimWidth= 1920\nimHeight= 1080\n"
            f"seqLength= {new_length}\nframeRate= 30\n"
        )
    (out_seq_dir / "seqinfo.ini").write_text(out_text, encoding="utf-8")


def materialize_subset_gt(
    gt_base_dir: Path,
    seq_names: list[str],
    out_gt_dir: Path,
    mode: str,
    seq_length_overrides: dict[str, int] | None = None,
) -> Path:
    """按 full/half_dev/half_val 物化派生 GT 目录（绝不触碰原始 GT）。

    - full:      保留 1..L，帧号不变；
    - half_dev:  保留 1..H（H=L//2），帧号不变；
    - half_val:  保留 H+1..L，帧号统一减 H；
    gt.txt 各列保留原始字符串只改第 1 列整数（避免浮点重排精度损失）；
    seqinfo.ini 的 seqLength 改为保留段长度，其他字段保留；
    TrackEval MotChallenge2DBox 只读 gt/gt.txt 与 seqinfo.ini，无需复制图像；
    seqmap 写在 <out_gt_dir>/seqmaps/<gt_base_dir.name>_seqmap.txt。
    返回 out_gt_dir。
    """
    if mode not in VALID_MODES:
        raise ValueError(f"mode 必须是 {VALID_MODES} 之一，实际 {mode!r}")
    gt_base_dir = Path(gt_base_dir)
    out_gt_dir = Path(out_gt_dir)
    overrides = seq_length_overrides or {}

    for seq in seq_names:
        src_seq = gt_base_dir / seq
        gt_file = src_seq / "gt" / "gt.txt"
        if not gt_file.is_file():
            raise FileNotFoundError(f"缺少 GT 文件: {gt_file}")
        L = int(overrides[seq]) if seq in overrides else _read_seq_length(src_seq)
        H = L // 2

        out_lines = []
        for raw in gt_file.read_text(encoding="utf-8").splitlines():
            stripped = raw.strip()
            if not stripped:
                continue
            parts = stripped.split(",")
            frame = int(float(parts[0].strip()))
            if mode == "full":
                if not (1 <= frame <= L):
                    continue
                new_frame = frame
            elif mode == "half_dev":
                if not (1 <= frame <= H):
                    continue
                new_frame = frame
            else:  # half_val
                if not (H < frame <= L):
                    continue
                new_frame = frame - H
            parts[0] = str(new_frame)
            out_lines.append(",".join(parts))

        out_seq = out_gt_dir / seq
        (out_seq / "gt").mkdir(parents=True, exist_ok=True)
        text = "\n".join(out_lines) + ("\n" if out_lines else "")
        (out_seq / "gt" / "gt.txt").write_text(text, encoding="utf-8")
        kept = L if mode == "full" else (H if mode == "half_dev" else L - H)
        _write_subset_seqinfo(src_seq, out_seq, kept)

    seqmap_dir = out_gt_dir / "seqmaps"
    seqmap_dir.mkdir(parents=True, exist_ok=True)
    (seqmap_dir / f"{gt_base_dir.name}_seqmap.txt").write_text(
        "name\n" + "\n".join(seq_names) + "\n", encoding="utf-8"
    )
    return out_gt_dir


def filter_rows_for_mode(
    rows: list[tuple[int, int, float, float, float, float, float]],
    seq_length: int,
    mode: str,
) -> list[tuple[int, int, float, float, float, float, float]]:
    """按与 materialize_subset_gt 完全一致的规则筛选 tracker 输出行并平移帧号。

    tracker 全程从第 1 帧连续跑到 seq_length（half_val 不冷启动），
    评测前才裁切：half_dev 保留 frame<=H，half_val 保留 H<frame<=L 且 frame-=H。
    """
    if mode not in VALID_MODES:
        raise ValueError(f"mode 必须是 {VALID_MODES} 之一，实际 {mode!r}")
    H = seq_length // 2
    out = []
    for r in rows:
        frame = int(r[0])
        if mode == "full":
            if not (1 <= frame <= seq_length):
                continue
            new_frame = frame
        elif mode == "half_dev":
            if not (1 <= frame <= H):
                continue
            new_frame = frame
        else:  # half_val
            if not (H < frame <= seq_length):
                continue
            new_frame = frame - H
        out.append((new_frame,) + tuple(r[1:]))
    return out


# ---------------------------------------------------------------------------
# TrackEval 评测
# ---------------------------------------------------------------------------

def run_trackeval_for_tags(
    gt_dir: Path,
    trackers_root: Path,
    tags: list[str],
    out_dir: Path,
    benchmark: str,
    split: str,
    seq_names: list[str],
) -> dict:
    """TrackEval（HOTA/Identity/CLEAR）端到端评测，绝不修改原始 GT 目录。

    - seqmap 写在 <out_dir>/seqmaps/eval_seqmap.txt（首行 name + seq_names）；
    - 配置与 §3.3 一致：TRACKER_SUB_FOLDER="" / SKIP_SPLIT_FOL / DO_PREPROC /
      CLASSES_TO_EVAL=["pedestrian"]，TRACKERS_TO_EVAL=tags；
    - 从 <out_dir>/eval_out/<tag>/pedestrian_summary.txt 解析 COMBINED 指标
      （首行键、次行值），从 pedestrian_detailed.csv 解析每序列行（跳过 COMBINED）；
    - 汇总写 <out_dir>/metrics.json 与人读 <out_dir>/summary.md；
    返回 {tag: {"combined": {...}, "per_sequence": {seq: {...}}}}。
    """
    from benchmark.evaluate_trackeval import import_trackeval

    trackeval = import_trackeval(None)
    gt_dir = Path(gt_dir)
    trackers_root = Path(trackers_root)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    seqmap = out_dir / "seqmaps" / "eval_seqmap.txt"
    seqmap.parent.mkdir(parents=True, exist_ok=True)
    seqmap.write_text("name\n" + "\n".join(seq_names) + "\n", encoding="utf-8")

    eval_config = trackeval.Evaluator.get_default_eval_config()
    eval_config["DISPLAY_LESS_PROGRESS"] = True
    eval_config["PRINT_CONFIG"] = False
    eval_config["PRINT_RESULTS"] = False
    eval_config["SHOW_PROGRESS"] = False

    dataset_config = trackeval.datasets.MotChallenge2DBox.get_default_dataset_config()
    dataset_config["GT_FOLDER"] = str(gt_dir)
    dataset_config["TRACKERS_FOLDER"] = str(trackers_root)
    dataset_config["OUTPUT_FOLDER"] = str(out_dir / "eval_out")
    dataset_config["SEQMAP_FILE"] = str(seqmap)
    dataset_config["SEQMAP_FOLDER"] = None
    dataset_config["TRACKER_SUB_FOLDER"] = ""
    dataset_config["SKIP_SPLIT_FOL"] = True
    dataset_config["DO_PREPROC"] = True
    dataset_config["CLASSES_TO_EVAL"] = ["pedestrian"]
    dataset_config["PRINT_CONFIG"] = False
    dataset_config["TRACKERS_TO_EVAL"] = list(tags)
    dataset_config["BENCHMARK"] = benchmark
    dataset_config["SPLIT_TO_EVAL"] = split

    def _quiet(metric_cls: Any) -> Any:
        # Identity/CLEAR 默认 PRINT_CONFIG=True，静默之；HOTA 无 config 直接构造
        get_cfg = getattr(metric_cls, "get_default_config", None)
        if get_cfg is None:
            return metric_cls()
        cfg = get_cfg()
        cfg["PRINT_CONFIG"] = False
        return metric_cls(cfg)

    metrics = [
        _quiet(trackeval.metrics.HOTA),
        _quiet(trackeval.metrics.Identity),
        _quiet(trackeval.metrics.CLEAR),
    ]
    dataset = trackeval.datasets.MotChallenge2DBox(dataset_config)
    evaluator = trackeval.Evaluator(eval_config)
    # 忽略返回值（不同版本为 (res, msg) 或 (res, msg, csv)），统一从落盘文件解析
    evaluator.evaluate([dataset], metrics, [dataset_config])

    results: dict[str, dict] = {}
    for tag in tags:
        tag_dir = out_dir / "eval_out" / tag
        combined: dict[str, float] = {}
        summary_file = tag_dir / "pedestrian_summary.txt"
        if summary_file.is_file():
            lines = [
                ln.split()
                for ln in summary_file.read_text(encoding="utf-8").splitlines()
                if ln.strip()
            ]
            if len(lines) >= 2:
                for key, val in zip(lines[0], lines[1]):
                    if key in _METRIC_KEYS:
                        try:
                            combined[key] = float(val)
                        except ValueError:
                            pass
        per_sequence: dict[str, dict[str, float]] = {}
        detail_file = tag_dir / "pedestrian_detailed.csv"
        if detail_file.is_file():
            with detail_file.open("r", encoding="utf-8", newline="") as fh:
                reader = csv.DictReader(fh)
                seq_col = "seq" if (reader.fieldnames and "seq" in reader.fieldnames) else (
                    reader.fieldnames[0] if reader.fieldnames else "seq"
                )
                for row in reader:
                    seq_name = (row.get(seq_col) or "").strip()
                    if not seq_name or seq_name == "COMBINED":
                        continue
                    per_sequence[seq_name] = {}
                    for key in _METRIC_KEYS:
                        val = row.get(key)
                        if val in (None, "") and key in ("HOTA", "AssA", "DetA"):
                            # detailed csv 中 HOTA 系为按阈值展开的数组，取 ___AUC 均值列
                            val = row.get(key + "___AUC")
                        if val not in (None, ""):
                            try:
                                fval = float(val)
                            except ValueError:
                                continue
                            # detailed csv 浮点指标为原始分数，统一换算成 summary 的百分数口径
                            if key not in ("IDSW", "Frag"):
                                fval *= 100.0
                            per_sequence[seq_name][key] = fval
        results[tag] = {"combined": combined, "per_sequence": per_sequence}

    (out_dir / "metrics.json").write_text(
        json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    md_lines = [
        f"# MOT V2 评测汇总（{benchmark}/{split}，{len(seq_names)} 序列）",
        "",
        "| tag | HOTA | AssA | DetA | IDF1 | MOTA | IDSW | Frag |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for tag in tags:
        c = results[tag]["combined"]

        def _fmt(key: str) -> str:
            v = c.get(key)
            if v is None:
                return "-"
            return f"{v:.0f}" if key == "IDSW" else f"{v:.2f}"

        md_lines.append(
            f"| {tag} | {_fmt('HOTA')} | {_fmt('AssA')} | {_fmt('DetA')} "
            f"| {_fmt('IDF1')} | {_fmt('MOTA')} | {_fmt('IDSW')} | {_fmt('Frag')} |"
        )
    md_lines.append("")
    (out_dir / "summary.md").write_text("\n".join(md_lines), encoding="utf-8")
    return results


# ---------------------------------------------------------------------------
# 一站式：缓存 → 跟踪 → mode 过滤 → GT 物化 → 评测
# ---------------------------------------------------------------------------

def run_trackers_and_eval(
    *,
    cache_dir: Path,
    seq_names: list[str],
    gt_base_dir: Path,
    mode: str,
    trackers: dict[str, Callable[[SeqMeta], Any]],
    benchmark: str,
    split: str,
    out_dir: Path,
) -> dict:
    """按冻结协议跑一批 tracker 并评测（§3.3 全链路）。

    每个 tracker 用 factory(seq.meta) 构造，连续跑整条序列（1..L，不冷启动），
    全帧 rows 先写 <out_dir>/_full_rows/<tag>/<seq>.txt 留档，
    再按 mode 用 filter_rows_for_mode 裁切写正式 <out_dir>/trackers/<tag>/<seq>.txt；
    GT 用 materialize_subset_gt 物化到 <out_dir>/gt（不碰原始 GT）；
    最后 run_trackeval_for_tags 评测并返回指标 dict。
    """
    if mode not in VALID_MODES:
        raise ValueError(f"mode 必须是 {VALID_MODES} 之一，实际 {mode!r}")
    cache_dir = Path(cache_dir)
    out_dir = Path(out_dir)
    trackers_root = out_dir / "trackers"
    full_dir = out_dir / "_full_rows"
    seq_lengths: dict[str, int] = {}

    for tag, factory in trackers.items():
        for seq_name in seq_names:
            seq = load_sequence(cache_dir, seq_name)
            seq_lengths[seq_name] = seq.meta.seq_length
            tracker = factory(seq.meta)
            rows = run_tracker_sequence(tracker, seq, im_clip=True)
            write_mot_results(rows, full_dir / tag / f"{seq_name}.txt")
            filtered = filter_rows_for_mode(rows, seq.meta.seq_length, mode)
            write_mot_results(filtered, trackers_root / tag / f"{seq_name}.txt")

    gt_out = materialize_subset_gt(
        gt_base_dir, seq_names, out_dir / "gt", mode, seq_length_overrides=seq_lengths
    )
    return run_trackeval_for_tags(
        gt_dir=gt_out,
        trackers_root=trackers_root,
        tags=list(trackers),
        out_dir=out_dir,
        benchmark=benchmark,
        split=split,
        seq_names=seq_names,
    )


# ---------------------------------------------------------------------------
# 冻结协议解析
# ---------------------------------------------------------------------------

def resolve_protocol(protocols_path: Path | str, name: str, cache_dataset_dir: Path | str | None = None) -> dict:
    """解析 benchmark/mot_v2_protocols.json 中的冻结协议。

    - 校验 dataset/benchmark/split/mode/seqs/tuning_allowed 字段齐全，
      mode ∈ {full,half_dev,half_val}，tuning_allowed 为 bool；
    - seqs 为 "auto_*" 时从 <cache_dataset_dir>/meta.json 的 sequences 自动发现
      （mot20/dancetrack 数据落地后由缓存 meta 核对），需提供 cache_dataset_dir；
    返回协议 dict 副本（附加 name 字段，seqs 解析为列表）。
    """
    protocols_path = Path(protocols_path)
    data = json.loads(protocols_path.read_text(encoding="utf-8"))
    if data.get("version") != 1:
        raise ValueError(f"{protocols_path}: version 须为 1，实际 {data.get('version')!r}")
    proto = (data.get("protocols") or {}).get(name)
    if proto is None:
        raise KeyError(f"{protocols_path}: 未知协议 {name!r}")
    for key in ("dataset", "benchmark", "split", "mode", "seqs", "tuning_allowed"):
        if key not in proto:
            raise ValueError(f"协议 {name!r} 缺少字段 {key!r}")
    if proto["mode"] not in VALID_MODES:
        raise ValueError(f"协议 {name!r}: mode 非法 {proto['mode']!r}")
    if not isinstance(proto["tuning_allowed"], bool):
        raise ValueError(f"协议 {name!r}: tuning_allowed 必须为 bool")

    out = dict(proto)
    out["name"] = name
    seqs = proto["seqs"]
    if isinstance(seqs, str):
        if not seqs.startswith("auto"):
            raise ValueError(f"协议 {name!r}: seqs 字符串须以 auto 开头，实际 {seqs!r}")
        if cache_dataset_dir is None:
            raise ValueError(f"协议 {name!r}: seqs={seqs!r} 需要 cache_dataset_dir 自动发现序列")
        meta_path = Path(cache_dataset_dir) / "meta.json"
        if not meta_path.is_file():
            raise FileNotFoundError(f"自动发现序列缺少缓存 meta.json: {meta_path}")
        cache_meta = json.loads(meta_path.read_text(encoding="utf-8"))
        out["seqs"] = sorted(cache_meta.get("sequences") or [])
    else:
        out["seqs"] = list(seqs)
    return out