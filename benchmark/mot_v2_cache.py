#!/usr/bin/env python3
r"""MOT V2 检测/特征/GMC 磁盘缓存基建（docs/mot-v2-tracker-design.md §3.2 契约实现）。

目录布局：<cache_root>/<dataset>/<split>/<det_key>/
  - meta.json           数据集级元信息（schema_version/sequences/seq_meta/...）
  - <seq>/detections.npz  xyxy/conf/frame_offsets[/feat_p3/feat_reid]
  - <seq>/gmc.npz        可选，M (seq_length,2,3)

顶层只 import 标准库 + numpy + benchmark.mot_v2_types，保证外部隔离 Python 环境
（不同 numpy/torch）可直接复用本模块加载同一缓存；configparser 等按约定函数内延迟 import。
所有 npz/json 写入均先写临时文件再 os.replace 原子替换，避免半截文件。
"""
from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

import numpy as np

from benchmark.mot_v2_types import (
    CACHE_SCHEMA_VERSION,
    DetFrame,
    SeqMeta,
    SequenceInput,
)

DEFAULT_P3_DIM = 64
DEFAULT_REID_DIM = 512


# ---------------------------------------------------------------------------
# seqinfo / det 文本解析
# ---------------------------------------------------------------------------

def read_seq_meta(seq_dir: Path | str) -> SeqMeta:
    """解析 <seq_dir>/seqinfo.ini → SeqMeta（frameRate 转 float）。"""
    import configparser

    seq_dir = Path(seq_dir)
    ini_path = seq_dir / "seqinfo.ini"
    if not ini_path.is_file():
        raise FileNotFoundError(f"缺少 seqinfo.ini: {ini_path}")
    parser = configparser.ConfigParser()
    parser.read(ini_path, encoding="utf-8")
    sec = parser["Sequence"]
    return SeqMeta(
        name=seq_dir.name,
        im_width=int(sec["imWidth"]),
        im_height=int(sec["imHeight"]),
        seq_length=int(sec["seqLength"]),
        frame_rate=float(sec["frameRate"]),
    )


def load_mot_det_txt(
    path: Path | str, seq_length: int | None = None
) -> dict[int, list[tuple[np.ndarray, float]]]:
    """解析 MOT det 格式（7 列或 >=7 列，尾部列忽略）→ {1 起帧号: [(xyxy, conf)]}。

    坐标映射与 benchmark/run_tracking_offline.py 完全一致：
    x2 = left + width、y2 = top + height（像素坐标，float32 (4,)）。
    width<=0 或 height<=0 的退化框跳过；frame < 1 视为格式错误；
    seq_length 提供时忽略超出范围的帧。
    """
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"检测文件不存在: {path}")
    by_frame: dict[int, list[tuple[np.ndarray, float]]] = {}
    with path.open("r", encoding="utf-8") as f:
        for lineno, raw in enumerate(f, start=1):
            line = raw.strip()
            if not line:
                continue
            parts = [p.strip() for p in line.split(",")]
            if len(parts) < 7:
                raise ValueError(f"{path}:{lineno}: 至少需要 7 列，实际 {len(parts)} 列: {line!r}")
            try:
                frame = int(float(parts[0]))
                left = float(parts[2])
                top = float(parts[3])
                width = float(parts[4])
                height = float(parts[5])
                conf = float(parts[6])
            except ValueError as exc:
                raise ValueError(f"{path}:{lineno}: 数值解析失败: {line!r}") from exc
            if frame < 1:
                raise ValueError(f"{path}:{lineno}: 帧号必须 >= 1（MOT 1 起）: {line!r}")
            if width <= 0 or height <= 0:
                continue  # 退化框跳过，不视为格式错误
            if seq_length is not None and frame > seq_length:
                continue
            xyxy = np.array([left, top, left + width, top + height], dtype=np.float32)
            by_frame.setdefault(frame, []).append((xyxy, conf))
    return by_frame


# ---------------------------------------------------------------------------
# 原子写入工具
# ---------------------------------------------------------------------------

def _save_npz_atomic(path: Path, arrays: dict[str, np.ndarray]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    try:
        with open(tmp, "wb") as fh:
            np.savez(fh, **arrays)
        os.replace(tmp, path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def _write_json_atomic(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    try:
        tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        os.replace(tmp, path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


# ---------------------------------------------------------------------------
# 序列级缓存写/读
# ---------------------------------------------------------------------------

def _concat_feature(frames: list[DetFrame], name: str) -> np.ndarray | None:
    """把各帧同名列特征拼成 (N_total, dim)；无特征帧必须为空帧。

    返回 float16（§3.2：可选 feat_p3/feat_reid 以 float16 落盘）；
    全部帧无该特征时返回 None；维度不一致或空帧缺特征抛 ValueError。
    """
    dims = [int(getattr(fr, name).shape[1]) for fr in frames if getattr(fr, name) is not None]
    if not dims:
        return None
    dim = dims[0]
    if any(d != dim for d in dims):
        raise ValueError(f"{name} 维度不一致: {sorted(set(dims))}")
    out = []
    for fr in frames:
        v = getattr(fr, name)
        if v is None:
            if len(fr) != 0:
                raise ValueError(f"{name} 缺失但帧内存在 {len(fr)} 个检测")
            v = np.zeros((0, dim), dtype=np.float32)
        out.append(np.asarray(v, dtype=np.float32))
    return np.concatenate(out, axis=0).astype(np.float16)


def save_sequence_cache(
    seq_dir_out: Path | str,
    meta: SeqMeta,
    frames: list[DetFrame],
    gmc: np.ndarray | None = None,
    source_fingerprints: dict | None = None,
) -> dict:
    """把一条序列的检测/特征（可选 GMC）原子写入 <seq_dir_out>/。

    返回序列级元信息 dict（供 build_cache_from_det_files 合并进 meta.json）：
      {seq_meta: {...}, has_p3, p3_dim, has_reid, reid_dim, has_gmc,
       source_fingerprints: <回显入参或 {}>}
    """
    seq_dir = Path(seq_dir_out)
    if len(frames) != meta.seq_length:
        raise ValueError(
            f"{meta.name}: frames 长度 {len(frames)} != seq_length {meta.seq_length}"
        )
    offsets = np.zeros(meta.seq_length + 1, dtype=np.int64)
    for t, fr in enumerate(frames):
        offsets[t + 1] = offsets[t] + len(fr)
    xyxy = np.concatenate(
        [np.asarray(fr.xyxy, dtype=np.float32) for fr in frames], axis=0
    ).reshape(-1, 4)
    conf = np.concatenate(
        [np.asarray(fr.conf, dtype=np.float32).reshape(-1) for fr in frames], axis=0
    )
    n_total = int(offsets[-1])
    if xyxy.shape[0] != n_total or conf.shape[0] != n_total:
        raise ValueError(f"{meta.name}: 拼接行数与 frame_offsets 不一致")

    feat_p3 = _concat_feature(frames, "feat_p3")
    feat_reid = _concat_feature(frames, "feat_reid")

    arrays: dict[str, np.ndarray] = {
        "xyxy": xyxy,
        "conf": conf,
        "frame_offsets": offsets,
    }
    if feat_p3 is not None:
        arrays["feat_p3"] = feat_p3
    if feat_reid is not None:
        arrays["feat_reid"] = feat_reid
    _save_npz_atomic(seq_dir / "detections.npz", arrays)

    has_gmc = gmc is not None
    gmc_path = seq_dir / "gmc.npz"
    if gmc is not None:
        gmc_arr = np.asarray(gmc, dtype=np.float32)
        if gmc_arr.shape != (meta.seq_length, 2, 3):
            raise ValueError(
                f"{meta.name}: gmc 形状须为 ({meta.seq_length},2,3)，实际 {gmc_arr.shape}"
            )
        _save_npz_atomic(gmc_path, {"M": gmc_arr})
    else:
        # 覆盖写时清掉旧 GMC，避免陈旧数据
        gmc_path.unlink(missing_ok=True)

    return {
        "seq_meta": {
            "im_width": int(meta.im_width),
            "im_height": int(meta.im_height),
            "seq_length": int(meta.seq_length),
            "frame_rate": float(meta.frame_rate),
        },
        "has_p3": feat_p3 is not None,
        "p3_dim": int(feat_p3.shape[1]) if feat_p3 is not None else None,
        "has_reid": feat_reid is not None,
        "reid_dim": int(feat_reid.shape[1]) if feat_reid is not None else None,
        "has_gmc": has_gmc,
        "source_fingerprints": dict(source_fingerprints or {}),
    }


def write_cache_meta(dataset_dir: Path | str, meta_dict: dict) -> Path:
    """原子写 <dataset_dir>/meta.json，返回路径。"""
    path = Path(dataset_dir) / "meta.json"
    _write_json_atomic(path, meta_dict)
    return path


def load_sequence(
    cache_dataset_dir: Path | str,
    seq_name: str,
    require_p3: bool = False,
    require_reid: bool = False,
) -> SequenceInput:
    """从 <cache_dataset_dir>/<seq_name>/ 载入序列缓存并校验 §3.2 全部不变量。

    - meta.json 的 schema_version 必须 == 1，并含该序列的 seq_meta；
    - frame_offsets 长度 seq_length+1、单调非减、首尾 0 / N_total；
    - xyxy/conf/特征行数与 N_total 一致，特征转 float32 供 DetFrame；
    - require_p3/require_reid 要求特征存在，缺失抛清晰 ValueError；
    - gmc.npz 存在则载入并校验 (seq_length,2,3)，否则 None。
    """
    dataset_dir = Path(cache_dataset_dir)
    meta_path = dataset_dir / "meta.json"
    if not meta_path.is_file():
        raise FileNotFoundError(f"缺少缓存 meta.json: {meta_path}")
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    if meta.get("schema_version") != CACHE_SCHEMA_VERSION:
        raise ValueError(
            f"{meta_path}: schema_version 须为 {CACHE_SCHEMA_VERSION}，实际 {meta.get('schema_version')!r}"
        )
    seq_meta_entry = (meta.get("seq_meta") or {}).get(seq_name)
    if seq_meta_entry is None:
        raise ValueError(f"{meta_path}: sequences 中不存在序列 {seq_name!r}")
    sm = SeqMeta(
        name=seq_name,
        im_width=int(seq_meta_entry["im_width"]),
        im_height=int(seq_meta_entry["im_height"]),
        seq_length=int(seq_meta_entry["seq_length"]),
        frame_rate=float(seq_meta_entry["frame_rate"]),
    )

    det_path = dataset_dir / seq_name / "detections.npz"
    if not det_path.is_file():
        raise FileNotFoundError(f"缺少序列缓存: {det_path}")
    with np.load(det_path) as z:
        names = set(z.files)
        xyxy = z["xyxy"]
        conf = z["conf"]
        offsets = z["frame_offsets"].astype(np.int64)
        feat_p3 = z["feat_p3"] if "feat_p3" in names else None
        feat_reid = z["feat_reid"] if "feat_reid" in names else None

    n_total = int(conf.shape[0])
    if xyxy.ndim != 2 or xyxy.shape != (n_total, 4):
        raise ValueError(f"{det_path}: xyxy 形状须为 ({n_total},4)，实际 {xyxy.shape}")
    if offsets.shape[0] != sm.seq_length + 1:
        raise ValueError(
            f"{det_path}: frame_offsets 长度须为 {sm.seq_length + 1}，实际 {offsets.shape[0]}"
        )
    if offsets[0] != 0 or offsets[-1] != n_total:
        raise ValueError(
            f"{det_path}: frame_offsets 首尾须为 0 与 N_total={n_total}，"
            f"实际 {offsets[0]} 与 {offsets[-1]}"
        )
    if np.any(np.diff(offsets) < 0):
        raise ValueError(f"{det_path}: frame_offsets 非单调递增")
    for feat_name, feat in (("feat_p3", feat_p3), ("feat_reid", feat_reid)):
        if feat is not None and feat.shape[0] != n_total:
            raise ValueError(
                f"{det_path}: {feat_name} 行数 {feat.shape[0]} != N_total={n_total}"
            )
    if require_p3 and feat_p3 is None:
        raise ValueError(f"{det_path}: 缓存不含 feat_p3（require_p3=True）")
    if require_reid and feat_reid is None:
        raise ValueError(f"{det_path}: 缓存不含 feat_reid（require_reid=True）")

    dets: list[DetFrame] = []
    for t in range(sm.seq_length):
        sl = slice(int(offsets[t]), int(offsets[t + 1]))
        dets.append(
            DetFrame(
                xyxy=xyxy[sl].astype(np.float32),
                conf=conf[sl].astype(np.float32),
                feat_p3=(feat_p3[sl].astype(np.float32) if feat_p3 is not None else None),
                feat_reid=(feat_reid[sl].astype(np.float32) if feat_reid is not None else None),
            )
        )

    gmc: np.ndarray | None = None
    gmc_path = dataset_dir / seq_name / "gmc.npz"
    if gmc_path.is_file():
        with np.load(gmc_path) as z:
            gmc = np.asarray(z["M"], dtype=np.float64)
        if gmc.shape != (sm.seq_length, 2, 3):
            raise ValueError(
                f"{gmc_path}: M 形状须为 ({sm.seq_length},2,3)，实际 {gmc.shape}"
            )

    extra: dict[str, Any] = {}
    fp = (meta.get("source_fingerprints") or {}).get(seq_name)
    if fp:
        extra["source_fingerprint"] = fp
    return SequenceInput(meta=sm, dets=dets, gmc=gmc, extra=extra)


# ---------------------------------------------------------------------------
# 从 det 文本批量构建缓存（支持断点追加序列）
# ---------------------------------------------------------------------------

def build_cache_from_det_files(
    dataset: str,
    split: str,
    det_key: str,
    det_paths: dict[str, Path],
    gt_base_dir: Path,
    out_root: Path,
    det_description: str = "",
    min_conf: float | None = None,
    feature_callback: Callable[
        [str, int, np.ndarray, np.ndarray], dict | None
    ] | None = None,
    gmc_callback: Callable[[str], np.ndarray | None] | None = None,
    overwrite: bool = False,
) -> Path:
    """从 {seq_name: det_txt} 构建 <out_root>/<dataset>/<split>/<det_key>/ 缓存。

    - 每序列 seqinfo 从 <gt_base_dir>/<seq>/seqinfo.ini 读取；
    - feature_callback(seq_name, frame_1based, xyxy_px_float32, conf_float32)
      逐帧返回 {"feat_p3": ..., "feat_reid": ...} 或 None（batch 在 callback 内部做）；
    - gmc_callback(seq_name) 返回整段 (seq_length,2,3) GMC 或 None；
    - 断点续跑：序列目录已存在且非 overwrite 时跳过写盘，但仍登记进 meta.json；
    - meta.json 合并已存在内容（sequences/seq_meta/source_fingerprints），
      source_fingerprints 记录 det 文件 size 与 mtime_ns。
    返回 det_key 缓存目录。
    """
    gt_base_dir = Path(gt_base_dir)
    dataset_dir = Path(out_root) / dataset / split / det_key
    dataset_dir.mkdir(parents=True, exist_ok=True)

    meta_path = dataset_dir / "meta.json"
    if meta_path.is_file():
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            meta = {}
    else:
        meta = {}
    created_at = meta.get("created_at") or datetime.now(timezone.utc).isoformat()
    seq_meta_all: dict[str, dict] = dict(meta.get("seq_meta") or {})
    fingerprints: dict[str, dict] = dict(meta.get("source_fingerprints") or {})
    has_p3 = bool(meta.get("has_p3", False))
    has_reid = bool(meta.get("has_reid", False))
    has_gmc = bool(meta.get("has_gmc", False))
    p3_dim = meta.get("p3_dim")
    reid_dim = meta.get("reid_dim")

    for seq_name, det_path_raw in det_paths.items():
        det_path = Path(det_path_raw)
        sm = read_seq_meta(gt_base_dir / seq_name)
        st = det_path.stat()
        fingerprints[seq_name] = {"size": st.st_size, "mtime_ns": st.st_mtime_ns}
        seq_dir = dataset_dir / seq_name
        det_npz = seq_dir / "detections.npz"

        if seq_dir.is_dir() and det_npz.is_file() and not overwrite:
            # 断点续跑：复用已缓存内容，仅登记元信息
            with np.load(det_npz) as z:
                names = set(z.files)
            has_p3 = has_p3 or ("feat_p3" in names)
            has_reid = has_reid or ("feat_reid" in names)
            has_gmc = has_gmc or (seq_dir / "gmc.npz").is_file()
        else:
            by_frame = load_mot_det_txt(det_path, sm.seq_length)
            frames: list[DetFrame] = []
            for f in range(1, sm.seq_length + 1):
                rows = by_frame.get(f, [])
                if min_conf is not None:
                    rows = [r for r in rows if r[1] >= min_conf]
                n = len(rows)
                if n:
                    xyxy = np.stack([r[0] for r in rows]).astype(np.float32)
                    conf = np.array([r[1] for r in rows], dtype=np.float32)
                else:
                    xyxy = np.zeros((0, 4), dtype=np.float32)
                    conf = np.zeros((0,), dtype=np.float32)
                feat_p3 = None
                feat_reid = None
                if feature_callback is not None and n:
                    out = feature_callback(seq_name, f, xyxy, conf)
                    if out:
                        if out.get("feat_p3") is not None:
                            feat_p3 = np.asarray(out["feat_p3"], dtype=np.float32)
                        if out.get("feat_reid") is not None:
                            feat_reid = np.asarray(out["feat_reid"], dtype=np.float32)
                frames.append(
                    DetFrame(xyxy=xyxy, conf=conf, feat_p3=feat_p3, feat_reid=feat_reid)
                )
            gmc = gmc_callback(seq_name) if gmc_callback is not None else None
            info = save_sequence_cache(
                seq_dir,
                sm,
                frames,
                gmc=gmc,
                source_fingerprints=fingerprints[seq_name],
            )
            has_p3 = has_p3 or info["has_p3"]
            has_reid = has_reid or info["has_reid"]
            has_gmc = has_gmc or info["has_gmc"]
            p3_dim = p3_dim or info["p3_dim"]
            reid_dim = reid_dim or info["reid_dim"]

        seq_meta_all[seq_name] = {
            "im_width": int(sm.im_width),
            "im_height": int(sm.im_height),
            "seq_length": int(sm.seq_length),
            "frame_rate": float(sm.frame_rate),
        }

    meta.update(
        {
            "schema_version": CACHE_SCHEMA_VERSION,
            "dataset": dataset,
            "split": split,
            "det_key": det_key,
            "det_description": det_description or meta.get("det_description", ""),
            "has_p3": bool(has_p3),
            "p3_dim": int(p3_dim) if p3_dim else DEFAULT_P3_DIM,
            "has_reid": bool(has_reid),
            "reid_dim": int(reid_dim) if reid_dim else DEFAULT_REID_DIM,
            "has_gmc": bool(has_gmc),
            "created_at": created_at,
            "sequences": sorted(seq_meta_all),
            "seq_meta": seq_meta_all,
            "source_fingerprints": fingerprints,
        }
    )
    write_cache_meta(dataset_dir, meta)
    return dataset_dir