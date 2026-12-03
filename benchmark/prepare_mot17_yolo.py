#!/usr/bin/env python3
r"""MOT17 → YOLO 行人检测微调数据集准备（#1 域微调管线第 1 步）。

职责（docs/detector-upgrade-eval.md §7）：
  - 解析 MOT17 train 序列 ``gt/gt.txt``，筛选行人框：**class==1（pedestrian）
    且 conf==1**（conf=0 为 ignore/distractor，排除；其余类别排除）；
  - 像素 xywh → YOLO 归一化 ``cx cy w h``（按各序列 seqinfo.ini 的
    imWidth/imHeight，先 clamp 到图像边界，退化框丢弃）；
  - 输出 YOLO 数据集布局::

      <out>/images/{train,val}/<SEQ>_000001.jpg   # 硬链接（失败回退复制）
      <out>/labels/{train,val}/<SEQ>_000001.txt   # 每图一 txt；无行人帧写空 txt
      <out>/data.yaml                             # 单类 person，nc=1
      <out>/prepare_manifest.json                 # 口径审计清单

  - 划分：**按序列**划分 train/val（默认 5 序列 train / 2 序列 val，
    见 DEFAULT_TRAIN_SEQS / DEFAULT_VAL_SEQS），避免同序列帧级泄漏；
    划分可在命令行用 --train-seqs/--val-seqs 覆盖，口径记入 manifest。

设计约定：
  - 脚本间只通过文件与命令行参数耦合（与 benchmark/ 既有脚本一致，独立维护
    seqinfo 解析副本）；模块 import 无副作用（不 import cv2/ultralytics）；
  - 图像默认硬链接（NTFS 同卷零拷贝），跨卷/权限失败自动回退复制，
    --copy 强制复制；重跑幂等（已存在图像默认跳过，--force 重建）；
  - Windows 中文/空格路径统一走 pathlib；data.yaml 内路径写 POSIX 风格。

运行示例：
    venv/Scripts/python.exe benchmark/prepare_mot17_yolo.py
    venv/Scripts/python.exe benchmark/prepare_mot17_yolo.py --out D:/tmp/mot17_yolo --copy
"""
from __future__ import annotations

import argparse
import configparser
import json
import os
import shutil
import sys
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable

DEFAULT_ROOT = Path(r"G:\基准测试\MOTChallenge\MOT17")
DEFAULT_OUT = Path(r"G:\基准测试\_finetune\mot17_yolo")

# 默认按序列划分（docs/detector-upgrade-eval.md §7.1）：
# train = 02/04/05/09/10（5 序列），val = 11/13（2 序列，室内密集 + 室外各一）。
DEFAULT_TRAIN_SEQS = (
    "MOT17-02-FRCNN",
    "MOT17-04-FRCNN",
    "MOT17-05-FRCNN",
    "MOT17-09-FRCNN",
    "MOT17-10-FRCNN",
)
DEFAULT_VAL_SEQS = (
    "MOT17-11-FRCNN",
    "MOT17-13-FRCNN",
)

# MOT GT 筛选口径：class==1（pedestrian）且 conf==1（conf=0 为 ignore/distractor）
PERSON_CLASS_ID = 1
VALID_CONF = 1.0

DATASET_YAML_NAME = "data.yaml"
MANIFEST_NAME = "prepare_manifest.json"


# ---------------------------------------------------------------------------
# 数据结构
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class SeqInfo:
    name: str
    im_dir: str
    seq_length: int
    im_width: int
    im_height: int
    im_ext: str


@dataclass(frozen=True)
class GtBox:
    """一条筛选后的行人 GT 框（像素 xywh，未 clamp）。"""
    x: float
    y: float
    w: float
    h: float


@dataclass
class SeqStats:
    name: str
    split: str
    frames: int = 0
    gt_rows: int = 0
    kept_boxes: int = 0
    dropped_ignore: int = 0       # class==1 但 conf!=1（ignore/distractor）
    dropped_other_class: int = 0  # 非行人
    malformed_lines: int = 0
    degenerate_boxes: int = 0     # clamp 后宽/高 <= 0
    empty_label_frames: int = 0
    images_linked: int = 0
    images_copied: int = 0
    images_skipped: int = 0


# ---------------------------------------------------------------------------
# seqinfo / GT 解析
# ---------------------------------------------------------------------------

def read_seqinfo(seq_dir: Path) -> SeqInfo:
    ini_path = seq_dir / "seqinfo.ini"
    if not ini_path.is_file():
        raise FileNotFoundError(f"缺少 seqinfo.ini: {ini_path}")
    parser = configparser.ConfigParser()
    parser.read(ini_path, encoding="utf-8")
    sec = parser["Sequence"]
    return SeqInfo(
        name=sec.get("name", seq_dir.name).strip(),
        im_dir=sec.get("imDir", "img1").strip(),
        seq_length=int(sec["seqLength"]),
        im_width=int(sec["imWidth"]),
        im_height=int(sec["imHeight"]),
        im_ext=sec.get("imExt", ".jpg").strip(),
    )


def parse_gt_text(text: str) -> tuple[dict[int, list[GtBox]], dict[str, int]]:
    """解析 gt.txt 文本，筛选行人框（class==1 且 conf==1）。

    返回 (frame_1based -> [GtBox], 统计计数)。格式：
    ``frame,id,x,y,w,h,conf,class,visibility``（允许第 10 列空尾）。
    列数不足或数值非法的行计入 malformed_lines，不静默丢弃。
    """
    boxes_by_frame: dict[int, list[GtBox]] = {}
    counts = {
        "gt_rows": 0,
        "kept_boxes": 0,
        "dropped_ignore": 0,
        "dropped_other_class": 0,
        "malformed_lines": 0,
    }
    for raw in text.splitlines():
        line = raw.strip()
        if not line:
            continue
        counts["gt_rows"] += 1
        fields = [f.strip() for f in line.split(",")]
        if len(fields) < 9:
            counts["malformed_lines"] += 1
            continue
        try:
            frame = int(float(fields[0]))
            x, y, w, h = (float(fields[i]) for i in range(2, 6))
            conf = float(fields[6])
            cls = int(float(fields[7]))
        except ValueError:
            counts["malformed_lines"] += 1
            continue
        if cls != PERSON_CLASS_ID:
            counts["dropped_other_class"] += 1
            continue
        if conf != VALID_CONF:
            counts["dropped_ignore"] += 1
            continue
        boxes_by_frame.setdefault(frame, []).append(GtBox(x=x, y=y, w=w, h=h))
        counts["kept_boxes"] += 1
    return boxes_by_frame, counts


def mot_xywh_to_yolo(
    box: GtBox, im_width: int, im_height: int
) -> tuple[float, float, float, float] | None:
    """像素 xywh → YOLO 归一化 (cx, cy, w, h)，先 clamp 到图像边界。

    完全出界或 clamp 后退化（宽/高 <= 0）的框返回 None（调用方计数）。
    """
    x1 = min(max(box.x, 0.0), float(im_width))
    y1 = min(max(box.y, 0.0), float(im_height))
    x2 = min(max(box.x + box.w, 0.0), float(im_width))
    y2 = min(max(box.y + box.h, 0.0), float(im_height))
    w = x2 - x1
    h = y2 - y1
    if w <= 0.0 or h <= 0.0:
        return None
    cx = (x1 + x2) / 2.0 / im_width
    cy = (y1 + y2) / 2.0 / im_height
    return (cx, cy, w / im_width, h / im_height)


def format_yolo_label(rows: Iterable[tuple[float, float, float, float]]) -> str:
    """YOLO 标签文本：每行 ``0 cx cy w h``（单类 person=0），6 位小数。"""
    return "".join(f"0 {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}\n" for cx, cy, w, h in rows)


# ---------------------------------------------------------------------------
# 序列转换
# ---------------------------------------------------------------------------

def list_frames(seq_dir: Path, info: SeqInfo) -> list[Path]:
    """按文件名排序列出图像帧；数量与 seqLength 不一致时抛错（防静默错位）。"""
    img_dir = seq_dir / info.im_dir
    if not img_dir.is_dir():
        raise FileNotFoundError(f"缺少图像目录: {img_dir}")
    frames = sorted(
        (p for p in img_dir.iterdir() if p.suffix.lower() == info.im_ext.lower()),
        key=lambda p: p.name,
    )
    if len(frames) != info.seq_length:
        raise ValueError(
            f"{seq_dir.name}: 图像帧数 {len(frames)} 与 seqinfo seqLength "
            f"{info.seq_length} 不一致（{img_dir}）"
        )
    return frames


def _link_or_copy(src: Path, dst: Path, *, force_copy: bool, force: bool) -> str:
    """图像落盘：默认硬链接（零拷贝），失败回退复制。返回 linked/copied/skipped。"""
    if dst.exists():
        if not force:
            return "skipped"
        dst.unlink()
    if not force_copy:
        try:
            os.link(src, dst)
            return "linked"
        except OSError:
            pass  # 跨卷/权限等 → 回退复制
    shutil.copy2(src, dst)
    return "copied"


def convert_sequence(
    seq_dir: Path,
    *,
    split: str,
    out_dir: Path,
    force_copy: bool = False,
    force: bool = False,
) -> SeqStats:
    """转换单个序列为 YOLO images/labels 布局（按序列名前缀避免跨序列重名）。"""
    info = read_seqinfo(seq_dir)
    gt_path = seq_dir / "gt" / "gt.txt"
    if not gt_path.is_file():
        raise FileNotFoundError(f"缺少 GT: {gt_path}（仅 train 序列含 GT）")
    boxes_by_frame, counts = parse_gt_text(gt_path.read_text(encoding="utf-8"))
    frames = list_frames(seq_dir, info)

    stats = SeqStats(name=info.name, split=split, frames=len(frames))
    for key, val in counts.items():
        setattr(stats, key, val)

    images_out = out_dir / "images" / split
    labels_out = out_dir / "labels" / split
    images_out.mkdir(parents=True, exist_ok=True)
    labels_out.mkdir(parents=True, exist_ok=True)

    for frame_path in frames:
        stem = frame_path.stem  # 000001
        frame_no = int(stem)  # MOT 帧号即文件名（1 起）
        out_stem = f"{info.name}_{stem}"
        yolo_rows: list[tuple[float, float, float, float]] = []
        for box in boxes_by_frame.get(frame_no, []):
            row = mot_xywh_to_yolo(box, info.im_width, info.im_height)
            if row is None:
                stats.degenerate_boxes += 1
                continue
            yolo_rows.append(row)
        if not yolo_rows:
            stats.empty_label_frames += 1
        # 每图一 txt；无行人帧写空 txt（YOLO 约定：背景帧）
        (labels_out / f"{out_stem}.txt").write_text(
            format_yolo_label(yolo_rows), encoding="utf-8", newline="\n",
        )
        result = _link_or_copy(
            frame_path, images_out / f"{out_stem}{frame_path.suffix}",
            force_copy=force_copy, force=force,
        )
        if result == "linked":
            stats.images_linked += 1
        elif result == "copied":
            stats.images_copied += 1
        else:
            stats.images_skipped += 1
    return stats


def write_data_yaml(out_dir: Path) -> Path:
    """写 data.yaml（单类 person，nc=1；路径 POSIX 风格，兼容中文目录）。"""
    yaml_path = out_dir / DATASET_YAML_NAME
    root_posix = out_dir.resolve().as_posix()
    yaml_path.write_text(
        "# MOT17 行人单类检测数据集（benchmark/prepare_mot17_yolo.py 生成，勿手改）\n"
        f'path: "{root_posix}"\n'
        "train: images/train\n"
        "val: images/val\n"
        "nc: 1\n"
        "names:\n"
        "  0: person\n",
        encoding="utf-8",
        newline="\n",
    )
    return yaml_path


# ---------------------------------------------------------------------------
# 编排
# ---------------------------------------------------------------------------

def run(
    *,
    root: Path,
    split: str,
    out_dir: Path,
    train_seqs: list[str],
    val_seqs: list[str],
    force_copy: bool,
    force: bool,
) -> dict:
    overlap = sorted(set(train_seqs) & set(val_seqs))
    if overlap:
        raise ValueError(f"train/val 序列重叠（按序列划分必须互斥）: {overlap}")
    split_dir = root / split
    if not split_dir.is_dir():
        raise FileNotFoundError(f"数据集划分目录不存在: {split_dir}")

    assignments = [(s, "train") for s in train_seqs] + [(s, "val") for s in val_seqs]
    stats_list: list[SeqStats] = []
    for seq_name, seq_split in assignments:
        seq_dir = split_dir / seq_name
        if not seq_dir.is_dir():
            raise FileNotFoundError(f"序列不存在: {seq_dir}")
        stats = convert_sequence(
            seq_dir, split=seq_split, out_dir=out_dir,
            force_copy=force_copy, force=force,
        )
        stats_list.append(stats)
        print(f"[done] {stats.name} -> {stats.split}: {stats.frames} 帧, "
              f"{stats.kept_boxes} 行人框, {stats.empty_label_frames} 空标签帧 "
              f"(ignore 丢弃 {stats.dropped_ignore}, 他类丢弃 "
              f"{stats.dropped_other_class}, 畸形行 {stats.malformed_lines})")

    yaml_path = write_data_yaml(out_dir)
    manifest = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "source_root": str(root),
        "source_split": split,
        "gt_filter": f"class=={PERSON_CLASS_ID} and conf=={VALID_CONF:g}"
                     "（MOT 行人；conf=0 为 ignore/distractor，排除）",
        "split_strategy": "sequence-level（按序列互斥划分，避免帧级泄漏）",
        "image_mode": "copy" if force_copy else "hardlink（失败回退 copy）",
        "train_seqs": list(train_seqs),
        "val_seqs": list(val_seqs),
        "data_yaml": str(yaml_path),
        "sequences": {
            s.name: {
                "split": s.split,
                "frames": s.frames,
                "gt_rows": s.gt_rows,
                "kept_boxes": s.kept_boxes,
                "dropped_ignore": s.dropped_ignore,
                "dropped_other_class": s.dropped_other_class,
                "malformed_lines": s.malformed_lines,
                "degenerate_boxes": s.degenerate_boxes,
                "empty_label_frames": s.empty_label_frames,
                "images_linked": s.images_linked,
                "images_copied": s.images_copied,
                "images_skipped": s.images_skipped,
            }
            for s in stats_list
        },
        "totals": {
            "frames": sum(s.frames for s in stats_list),
            "kept_boxes": sum(s.kept_boxes for s in stats_list),
            "empty_label_frames": sum(s.empty_label_frames for s in stats_list),
        },
    }
    manifest_path = out_dir / MANIFEST_NAME
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8",
    )
    print(f"[done] data.yaml -> {yaml_path}")
    print(f"[done] manifest -> {manifest_path}")
    print(f"[done] 合计 {manifest['totals']['frames']} 帧 / "
          f"{manifest['totals']['kept_boxes']} 行人框 "
          f"(train {len(train_seqs)} 序列, val {len(val_seqs)} 序列)")
    return manifest


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="prepare_mot17_yolo",
        description="MOT17 → YOLO 行人检测微调数据集准备（docs/detector-upgrade-eval.md §7）",
    )
    p.add_argument("--root", type=Path, default=DEFAULT_ROOT,
                   help=f"MOT17 数据集根（含 train/）（默认 {DEFAULT_ROOT}）")
    p.add_argument("--split", default="train",
                   help="源数据划分（默认 train；MOT17 仅 train 含 GT）")
    p.add_argument("--out", type=Path, default=DEFAULT_OUT,
                   help=f"YOLO 数据集输出目录（默认 {DEFAULT_OUT}）")
    p.add_argument("--train-seqs", default=",".join(DEFAULT_TRAIN_SEQS),
                   help="逗号分隔 train 序列（默认 02/04/05/09/10-FRCNN）")
    p.add_argument("--val-seqs", default=",".join(DEFAULT_VAL_SEQS),
                   help="逗号分隔 val 序列（默认 11/13-FRCNN）")
    p.add_argument("--copy", action="store_true",
                   help="强制复制图像（默认硬链接，失败自动回退复制）")
    p.add_argument("--force", action="store_true",
                   help="重建已存在的图像链接/副本（标签总是重写）")
    return p


def main(argv: Iterable[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    train_seqs = [s.strip() for s in args.train_seqs.split(",") if s.strip()]
    val_seqs = [s.strip() for s in args.val_seqs.split(",") if s.strip()]
    if not train_seqs or not val_seqs:
        print("错误: train/val 序列列表均不能为空", file=sys.stderr)
        return 2
    try:
        run(
            root=args.root, split=args.split, out_dir=args.out,
            train_seqs=train_seqs, val_seqs=val_seqs,
            force_copy=args.copy, force=args.force,
        )
    except (FileNotFoundError, ValueError) as exc:
        print(f"错误: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
