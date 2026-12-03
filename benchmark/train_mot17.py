#!/usr/bin/env python3
r"""MOT17 行人域微调训练（#1 域微调管线第 2 步）。

基于随仓库 ``models/yolo26s.pt`` 在 MOT17 行人域（prepare_mot17_yolo.py
产物）上微调。训练产物（ultralytics run 目录）含 weights/best.pt、
results.csv、args.yaml；本脚本另写 ``train_manifest.json``（配置/指标/
路径/时间戳/代码 revision），供审计与评估接入。

默认配置（docs/detector-upgrade-eval.md §7.2）：
  epochs=40、imgsz=640、batch=-1（AutoBatch 自适应显存）、device=0、
  cos_lr=True（余弦学习率）、patience=15（早停）、optimizer=auto、seed=0。

冒烟模式（--smoke）：epochs=1、fraction=0.02（仅 2% 训练图）、batch=8、
patience=1、run 名加 ``_smoke`` 后缀——只验证管线端到端可跑通，
产物不得用于评估（评估缓存版本须用正式训练的 best.pt 生成）。

运行示例：
    venv/Scripts/python.exe benchmark/train_mot17.py --smoke
    venv/Scripts/python.exe benchmark/train_mot17.py --epochs 40 --batch -1

模块 import 无副作用（ultralytics 延迟导入）。
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DEFAULT_DATA = Path(r"G:\基准测试\_finetune\mot17_yolo\data.yaml")
DEFAULT_MODEL = "models/yolo26s.pt"  # 相对仓库根
DEFAULT_OUT = Path(r"G:\基准测试\_finetune\runs")
DEFAULT_NAME = "mot17_ft_yolo26s"

SMOKE_EPOCHS = 1
SMOKE_FRACTION = 0.02
SMOKE_BATCH = 8


@dataclass(frozen=True)
class TrainOptions:
    data: Path
    model: str
    epochs: int
    imgsz: int
    batch: float
    device: str
    workers: int
    patience: int
    out: Path
    name: str
    seed: int
    smoke: bool
    lr0: float = 0.0001   # 微调初始学习率（默认 0.0001，小数据域适配；auto 的 0.002 会破坏预训练权重）
    freeze: int = 10      # 冻结 backbone 前 N 层（小数据域适配只训检测头，防预训练特征退化）


def resolve_model_path(model: str) -> str:
    """相对路径按仓库根解析（models/yolo26s.pt 随仓库分发）。"""
    p = Path(model)
    if p.is_absolute():
        return str(p)
    candidate = PROJECT_ROOT / p
    return str(candidate) if candidate.is_file() else model


def build_train_kwargs(opts: TrainOptions) -> dict:
    """组装 YOLO.train() 参数（纯函数，便于测试；smoke 覆盖在此收口）。"""
    name = opts.name + ("_smoke" if opts.smoke else "")
    kwargs = {
        "data": str(opts.data),
        "epochs": SMOKE_EPOCHS if opts.smoke else opts.epochs,
        "imgsz": opts.imgsz,
        "batch": SMOKE_BATCH if opts.smoke else opts.batch,
        "device": opts.device,
        "workers": 0 if opts.smoke else opts.workers,
        "patience": 1 if opts.smoke else opts.patience,
        "lr0": opts.lr0,            # 微调初始学习率（覆盖 optimizer=auto 的过大默认）
        "freeze": opts.freeze,      # 冻结 backbone 前 N 层（只训检测头）
        "cos_lr": True,               # 余弦学习率
        "optimizer": "auto",
        "seed": opts.seed,
        "project": str(opts.out),
        "name": name,
        "exist_ok": True,
        "verbose": True,
    }
    if opts.smoke:
        kwargs["fraction"] = SMOKE_FRACTION  # 仅用 2% 训练图验证管线
        kwargs["plots"] = False
    return kwargs


def git_revision(cwd: Path) -> str:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=cwd,
            capture_output=True, text=True, timeout=10,
        )
        rev = out.stdout.strip() if out.returncode == 0 else "unknown"
    except (OSError, subprocess.SubprocessError):
        return "unknown"
    try:
        dirty = subprocess.run(
            ["git", "status", "--porcelain"], cwd=cwd,
            capture_output=True, text=True, timeout=10,
        )
        if dirty.returncode == 0 and dirty.stdout.strip():
            rev += "-dirty"
    except (OSError, subprocess.SubprocessError):
        pass
    return rev


def run_training(opts: TrainOptions) -> dict:
    """执行训练并落盘 train_manifest.json，返回 manifest。"""
    try:
        from ultralytics import YOLO
    except ImportError as exc:
        raise RuntimeError(
            "需要 ultralytics（pip install ultralytics>=8.0.0）才能训练"
        ) from exc

    if not opts.data.is_file():
        raise FileNotFoundError(
            f"data.yaml 不存在: {opts.data}\n"
            f"请先运行 benchmark/prepare_mot17_yolo.py 生成数据集。"
        )
    model_path = resolve_model_path(opts.model)
    kwargs = build_train_kwargs(opts)

    started = datetime.now(timezone.utc)
    print(f"[train] model={model_path} data={opts.data} "
          f"epochs={kwargs['epochs']} imgsz={opts.imgsz} batch={kwargs['batch']} "
          f"smoke={opts.smoke}")
    model = YOLO(model_path)
    model.train(**kwargs)
    finished = datetime.now(timezone.utc)

    trainer = getattr(model, "trainer", None)
    save_dir = Path(trainer.save_dir) if trainer is not None else (
        opts.out / kwargs["name"]
    )
    best = Path(trainer.best) if trainer is not None else save_dir / "weights" / "best.pt"
    metrics = dict(getattr(trainer, "metrics", {}) or {})

    manifest = {
        "started_at": started.isoformat(),
        "finished_at": finished.isoformat(),
        "elapsed_sec": round((finished - started).total_seconds(), 1),
        "smoke": opts.smoke,
        "model": model_path,
        "data": str(opts.data),
        "train_kwargs": {k: (str(v) if isinstance(v, Path) else v)
                         for k, v in kwargs.items()},
        "save_dir": str(save_dir),
        "best_weights": str(best),
        "best_weights_exists": best.is_file(),
        "final_metrics": {k: (round(float(v), 6) if isinstance(v, (int, float)) else str(v))
                          for k, v in metrics.items()},
        "revision": git_revision(PROJECT_ROOT),
    }
    manifest_path = save_dir / "train_manifest.json"
    save_dir.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8",
    )
    print(f"[done] best.pt: {best}（存在={best.is_file()}）")
    print(f"[done] manifest: {manifest_path}")
    if not opts.smoke and best.is_file():
        print("[next] 评估接入（docs/detector-upgrade-eval.md §7.3）：")
        print(f"  venv/Scripts/python.exe benchmark/run_detection_cache.py "
              f"--dataset mot17 --split train --model \"{best}\" "
              f"--det-version det_yolo26s_mot17ft_v1 --device 0")
        print("  venv/Scripts/python.exe benchmark/run_tracking_offline.py "
              "--dataset mot17 --split train --det-version det_yolo26s_mot17ft_v1 "
              "--filter auto --backend rust --stride 1 "
              "--nsa --ocm --hmiou --oru --ocr --tcm "
              "--tracker-tag auto_all_yolo26s_mot17ft_s1_priv")
        print("  venv/Scripts/python.exe benchmark/evaluate_trackeval.py "
              "--dataset mot17 --split train --results-dir benchmark/results/runs "
              "--trackers auto_all_yolo26s_mot17ft_s1_priv "
              "--tag detector_mot17_ft --det-protocol private")
        print("  venv/Scripts/python.exe benchmark/compare_mot17_ft.py "
              "--baseline benchmark/results/20261127_detector_mot17_private.json "
              "--current benchmark/results/<date>_detector_mot17_ft.json "
              "--baseline-tracker auto_all_yolo26s_s1_frcnn")
    return manifest


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="train_mot17",
        description="MOT17 行人域微调训练（yolo26s，docs/detector-upgrade-eval.md §7）",
    )
    p.add_argument("--data", type=Path, default=DEFAULT_DATA,
                   help=f"YOLO data.yaml（默认 {DEFAULT_DATA}）")
    p.add_argument("--model", default=DEFAULT_MODEL,
                   help=f"预训练权重（默认 {DEFAULT_MODEL}，相对仓库根）")
    p.add_argument("--epochs", type=int, default=40, help="训练轮数（默认 40）")
    p.add_argument("--imgsz", type=int, default=640, help="训练边长（默认 640）")
    p.add_argument("--batch", type=float, default=-1,
                   help="batch（默认 -1 = AutoBatch 自适应显存；可给 8/16 等）")
    p.add_argument("--device", default="0", help="训练设备（默认 0；cpu 可传 cpu）")
    p.add_argument("--workers", type=int, default=0, help="dataloader workers（默认 0：Windows 上多进程 DataLoader 易崩溃致训练中止，单进程最稳；Linux 可调大）")
    p.add_argument("--patience", type=int, default=15, help="早停 patience（默认 15）")
    p.add_argument("--out", type=Path, default=DEFAULT_OUT,
                   help=f"训练产物根目录（默认 {DEFAULT_OUT}）")
    p.add_argument("--name", default=DEFAULT_NAME, help=f"run 名（默认 {DEFAULT_NAME}）")
    p.add_argument("--seed", type=int, default=0, help="随机种子（默认 0）")
    p.add_argument("--lr0", type=float, default=0.0001,
                   help="初始学习率（默认 0.0001，微调友好；optimizer=auto 默认 0.002 对微调过大，会退化预训练权重）")
    p.add_argument("--freeze", type=int, default=10,
                   help="冻结 backbone 前 N 层（默认 10，小数据域适配只训检测头）")
    p.add_argument("--smoke", action="store_true",
                   help="冒烟模式：1 epoch + 2%% 数据 + batch 8，仅验证管线")
    return p


def main(argv: Iterable[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    opts = TrainOptions(
        data=args.data, model=args.model, epochs=args.epochs, imgsz=args.imgsz,
        batch=args.batch, device=args.device, workers=args.workers,
        patience=args.patience, out=args.out, name=args.name, seed=args.seed, lr0=args.lr0,
        freeze=args.freeze,
        smoke=args.smoke,
    )
    try:
        manifest = run_training(opts)
    except (FileNotFoundError, RuntimeError) as exc:
        print(f"错误: {exc}", file=sys.stderr)
        return 1
    return 0 if manifest["best_weights_exists"] else 1


if __name__ == "__main__":
    sys.exit(main())
