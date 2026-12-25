r"""Track B clean-room detector fixed-epoch training (last.pt only, zero validation metrics) and label prep.

Hard contract (Track B protocol `mot-trackb-system-sota-protocol.md` §3.3 / §8.5):
- Fixed hyperparameters and fixed `epochs` from a pre-written manifest. NEVER use
  `best.pt` for inference or checkpoint selection; `best.pt` (if Ultralytics writes it)
  is ONLY byte-hashed to prove `sha256(best.pt) == sha256(last.pt)`.
- Ultralytics 8.4.148 runs `validate()` on `final_epoch` even when `val=False`, calls
  `final_eval()` after the loop, and builds `test_loader` from `data.yaml` `val:` at setup.
  Our `FixedLastEpochDetectionTrainer` overrides `validate()` to return `({}, None)`
  WITHOUT calling `super()` or touching `test_loader`/`self.validator`, and overrides
  `final_eval()` to a no-op. Consequently `trainer.best_fitness` and `trainer.fitness`
  stay `None`, `results.csv` contains only train loss/lr columns, and EarlyStopping
  never triggers on None fitness.
- Person GT whitelist: `class == 1` and `conf > 0` (delegates to
  `benchmark.mot_v2_reid.parse_gt_person_boxes` which also enforces `min_visibility` and
  `>=2px` size). Image paths are resolved by integer filename stem (supports 6-digit MOT
  and 8-digit DanceTrack) and must cover exact 1..seqLength. Label `.txt` stem always
  equals the hardlinked image file stem.
- Top-level imports are stdlib + numpy ONLY (`torch`/`ultralytics`/`yaml`/`cv2` lazy).
"""
from __future__ import annotations

import hashlib
import math
import os
import shutil
from pathlib import Path
from typing import Any

import numpy as np

_FORBIDDEN_SEGMENTS = {"val", "test", "train_blind_input", "train_blind", "_sealed_blind_gt", "_sealed"}
_FORBIDDEN_SUBSTRINGS = ("train_blind", "_sealed", "half_val", "test_input")
_ALLOWED_IMG_SUFFIXES = (".jpg", ".jpeg", ".png")


def sha256_file(path: Path | str) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for b in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(b)
    return h.hexdigest().upper()


def assert_path_not_forbidden(p: Path | str, *, label: str = "path") -> None:
    s = str(Path(p))
    parts = {part.lower() for part in Path(p).parts}
    bad_seg = parts & _FORBIDDEN_SEGMENTS
    if bad_seg:
        raise ValueError(f"{label} 含禁用路径段 {sorted(bad_seg)}: {s}")
    low = s.lower()
    for tok in _FORBIDDEN_SUBSTRINGS:
        if tok in low:
            raise ValueError(f"{label} 含禁用路径子串 {tok}: {s}")


def _resolve_data_path(base: Path, value: str | Path) -> Path:
    p = Path(str(value))
    return p.resolve() if p.is_absolute() else (base / p).resolve()


def validate_detector_data_yaml(
    data_yaml: Path | str,
    *,
    allowed_train_roots: list[Path | str],
) -> dict[str, Any]:
    """Validate data.yaml for zero-validation training (val must alias train inside allowed roots)."""
    import yaml

    data_yaml = Path(data_yaml)
    if not data_yaml.is_file():
        raise FileNotFoundError(f"data.yaml 不存在: {data_yaml}")
    data = yaml.safe_load(data_yaml.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"data.yaml 不是字典: {data_yaml}")
    if "train" not in data or "val" not in data:
        raise ValueError(f"data.yaml 必须含 train 与 val 键: {data_yaml}")
    if "nc" in data and int(data["nc"]) != 1:
        raise ValueError(f"行人单类训练要求 nc=1: {data.get('nc')}")

    base = _resolve_data_path(data_yaml.parent, data["path"]) if data.get("path") else data_yaml.parent.resolve()
    train_p = _resolve_data_path(base, str(data["train"]))
    val_p = _resolve_data_path(base, str(data["val"]))
    if train_p != val_p:
        raise ValueError(f"零验证契约要求 val 与 train 解析到同一目录: train={train_p} val={val_p}")
    assert_path_not_forbidden(train_p, label="训练图像目录")
    assert train_p.is_dir(), f"训练图像目录不存在: {train_p}"

    roots = [Path(r).resolve() for r in allowed_train_roots]
    assert roots, "allowed_train_roots 不得为空"
    inside = any(train_p == r or r in train_p.parents for r in roots)
    if not inside:
        raise ValueError(f"训练图像目录不在允许训练根内: {train_p} not under {roots}")

    imgs = [p for p in train_p.iterdir() if p.is_file() and p.suffix.lower() in _ALLOWED_IMG_SUFFIXES]
    labels_dir = train_p.parent.parent / "labels" / train_p.name
    if not labels_dir.is_dir():
        raise FileNotFoundError(f"标签目录不存在（应遵循 images->labels 布局）: {labels_dir}")
    labels = [p for p in labels_dir.iterdir() if p.is_file() and p.suffix.lower() == ".txt"]
    if not imgs or len(imgs) != len(labels):
        raise ValueError(f"图像数与标签 txt 数不一致或为空: imgs={len(imgs)} labels={len(labels)} dir={train_p}")
    label_stems = {p.stem for p in labels}
    if {p.stem for p in imgs} != label_stems:
        raise ValueError("图像 stem 集合与标签 stem 集合不完全一致")

    return {
        "data_yaml": str(data_yaml.resolve()),
        "data_yaml_sha256": sha256_file(data_yaml),
        "train_images_dir": str(train_p),
        "val_alias_resolves_to_train": True,
        "num_images": len(imgs),
        "num_label_files": len(labels),
        "allowed_roots_checked": [str(r) for r in roots],
    }


def build_yolo_person_dataset(
    *,
    seq_root: Path | str,
    seq_names: list[str],
    out_dir: Path | str,
    min_visibility: float = 0.2,
) -> dict[str, Any]:
    """Convert MOT-style train GT (`gt/gt.txt`) into a single-class YOLO dataset on a new dir."""
    import configparser
    import json
    import yaml

    from benchmark.mot_v2_reid import _resolve_seq_frame_paths, parse_gt_person_boxes

    seq_root = Path(seq_root)
    assert_path_not_forbidden(seq_root, label="seq_root")
    if not seq_root.is_dir():
        raise FileNotFoundError(f"seq_root 不存在: {seq_root}")
    out_dir = Path(out_dir)
    assert_path_not_forbidden(out_dir, label="out_dir")
    if out_dir.exists():
        raise FileExistsError(f"目标数据集目录已存在（拒绝覆盖）: {out_dir}")
    assert seq_names and len(set(seq_names)) == len(seq_names), "seq_names 不能为空或有重复"

    img_out = out_dir / "images" / "train"
    lbl_out = out_dir / "labels" / "train"
    img_out.mkdir(parents=True, exist_ok=False)
    lbl_out.mkdir(parents=True, exist_ok=False)

    total_boxes = 0
    hardlinked = 0
    copied = 0
    per_seq: dict[str, Any] = {}

    for seq in sorted(seq_names):
        sdir = seq_root / seq
        ini = sdir / "seqinfo.ini"
        gt_path = sdir / "gt" / "gt.txt"
        if not ini.is_file() or not gt_path.is_file():
            raise FileNotFoundError(f"缺少 seqinfo.ini 或 gt/gt.txt: {sdir}")
        assert_path_not_forbidden(gt_path, label="GT 路径")
        cp = configparser.ConfigParser()
        cp.read(str(ini), encoding="utf-8")
        sec = cp.sections()[0]
        seq_len = int(cp.get(sec, "seqLength"))
        im_w = float(cp.get(sec, "imWidth"))
        im_h = float(cp.get(sec, "imHeight"))
        assert im_w > 0 and im_h > 0 and seq_len > 0

        fmap = _resolve_seq_frame_paths(sdir / "img1")
        expected_frames = set(range(1, seq_len + 1))
        if set(fmap.keys()) != expected_frames:
            missing = sorted(expected_frames - set(fmap.keys()))[:5]
            extra = sorted(set(fmap.keys()) - expected_frames)[:5]
            raise ValueError(f"{seq} 图像整数帧号集合不等于 1..seqLength: missing={missing} extra={extra}")

        parsed = parse_gt_person_boxes(gt_path, min_visibility=float(min_visibility))
        seq_boxes = 0
        for f in range(1, seq_len + 1):
            src_img = fmap[f]
            dst_img = img_out / f"{seq}__{src_img.name}"
            try:
                os.link(src_img, dst_img)
                hardlinked += 1
            except OSError:
                shutil.copy2(src_img, dst_img)
                copied += 1

            lines = []
            for (_gt_id, x, y, w, h) in parsed.get(f, []):
                x1 = max(0.0, min(im_w, float(x)))
                y1 = max(0.0, min(im_h, float(y)))
                x2 = max(0.0, min(im_w, float(x + w)))
                y2 = max(0.0, min(im_h, float(y + h)))
                if x2 - x1 < 2.0 or y2 - y1 < 2.0:
                    continue
                cx = ((x1 + x2) / 2.0) / im_w
                cy = ((y1 + y2) / 2.0) / im_h
                nw = (x2 - x1) / im_w
                nh = (y2 - y1) / im_h
                vals = (cx, cy, nw, nh)
                if not all(math.isfinite(v) and 0.0 < v <= 1.0 for v in vals):
                    raise ValueError(f"归一化标签数值非法: seq={seq} f={f} vals={vals}")
                row = f"0 {cx:.6f} {cy:.6f} {nw:.6f} {nh:.6f}"
                lines.append(row)
            seq_boxes += len(lines)
            lbl_path = lbl_out / f"{dst_img.stem}.txt"
            text = ("\n".join(lines) + "\n") if lines else ""
            with lbl_path.open("x", encoding="utf-8", newline="\n") as fh:
                fh.write(text)
        total_boxes += seq_boxes
        per_seq[seq] = {
            "seq_length": seq_len,
            "im_width": im_w,
            "im_height": im_h,
            "valid_person_boxes": seq_boxes,
        }

    data_yaml = out_dir / "data.yaml"
    yaml_obj = {
        "path": str(out_dir.resolve()).replace("\\", "/"),
        "train": "images/train",
        "val": "images/train",
        "nc": 1,
        "names": ["person"],
    }
    with data_yaml.open("x", encoding="utf-8", newline="\n") as fh:
        yaml.safe_dump(yaml_obj, fh, allow_unicode=True, sort_keys=False)

    summary = {
        "out_dir": str(out_dir.resolve()),
        "data_yaml": str(data_yaml.resolve()),
        "data_yaml_sha256": sha256_file(data_yaml),
        "seq_root": str(seq_root.resolve()),
        "seq_count": len(seq_names),
        "num_images": sum(v["seq_length"] for v in per_seq.values()),
        "num_label_files": sum(v["seq_length"] for v in per_seq.values()),
        "total_valid_person_boxes": total_boxes,
        "hardlinked_images": hardlinked,
        "copied_images": copied,
        "min_visibility": float(min_visibility),
        "gt_rule": "class==1 and conf>0 (via parse_gt_person_boxes), min_visibility as recorded, >=2px after clamp",
        "per_seq": per_seq,
    }
    with (out_dir / "dataset_build_summary.json").open("x", encoding="utf-8", newline="\n") as fh:
        json.dump(summary, fh, ensure_ascii=False, indent=2)
        fh.write("\n")
    return summary

_FIXED_TRAINER_CLS = None


def build_fixed_last_epoch_trainer_class():
    """Return (and cache) the DetectionTrainer subclass with all validation disabled."""
    global _FIXED_TRAINER_CLS
    if _FIXED_TRAINER_CLS is not None:
        return _FIXED_TRAINER_CLS
    from ultralytics.models.yolo.detect.train import DetectionTrainer

    class FixedLastEpochDetectionTrainer(DetectionTrainer):
        """Fixed-epoch trainer that never computes validation metrics or picks checkpoints."""

        def get_validator(self):
            # BaseTrainer._setup_train only reads `self.validator.metrics.keys` during setup
            # (plus our no-op validate/final_eval never call self.validator). Returning an
            # empty-key stub keeps `self.metrics == {}` from epoch 1 and makes any attempt
            # to actually invoke validation raise immediately.
            class _NeverCallMetrics:
                keys: list = []

            class _NeverCallValidator:
                metrics = _NeverCallMetrics()

                @property
                def args(self):
                    raise AssertionError("validator.args must NEVER be accessed in zero-validation training")

                def __call__(self, *args, **kwargs):
                    raise AssertionError("validator(...) must NEVER be called in zero-validation training")

            return _NeverCallValidator()

        def label_loss_items(self, loss_items=None, prefix="train"):
            if loss_items is None and prefix == "val":
                # Prevent BaseTrainer from pre-populating `self.metrics` with val/* keys at
                # setup and on first-batch loss_names discovery.
                return []
            return super().label_loss_items(loss_items=loss_items, prefix=prefix)

        def validate(self):
            self._fixed_last_epoch_validate_calls = int(getattr(self, "_fixed_last_epoch_validate_calls", 0)) + 1
            return {}, None

        def final_eval(self):
            self._fixed_last_epoch_final_eval_calls = int(getattr(self, "_fixed_last_epoch_final_eval_calls", 0)) + 1
            return None

    FixedLastEpochDetectionTrainer.__name__ = "FixedLastEpochDetectionTrainer"
    FixedLastEpochDetectionTrainer.__qualname__ = "FixedLastEpochDetectionTrainer"
    _FIXED_TRAINER_CLS = FixedLastEpochDetectionTrainer
    return _FIXED_TRAINER_CLS


def train_detector_fixed_last_epoch(
    *,
    weights_path: Path | str,
    expected_weights_sha256: str,
    data_yaml: Path | str,
    allowed_train_roots: list[Path | str],
    project_dir: Path | str,
    name: str,
    epochs: int,
    imgsz: int,
    batch: int,
    lr0: float,
    seed: int,
    workers: int = 4,
    device: str = "0",
    amp: bool = True,
    close_mosaic: int = 3,
    warmup_epochs: float = 1.0,
) -> dict[str, Any]:
    """Train detector for fixed `epochs` using local `weights_path`; only `last.pt` is valid."""
    import json  # noqa: F401
    import time
    import torch

    weights_path = Path(weights_path)
    if not weights_path.is_file() or weights_path.suffix.lower() != ".pt":
        raise FileNotFoundError(f"本地预训练权重不存在或不是 .pt: {weights_path}")
    if weights_path.name.lower() == "best.pt" or "_finetune" in [p.lower() for p in weights_path.parts]:
        raise ValueError(f"严禁使用 best.pt 或历史 _finetune 权重: {weights_path}")
    actual_w_sha = sha256_file(weights_path)
    if actual_w_sha != str(expected_weights_sha256).upper():
        raise ValueError(f"预训练权重 SHA-256 不匹配: {actual_w_sha} != {expected_weights_sha256}")

    project_dir = Path(project_dir).resolve()
    if not str(project_dir).upper().startswith("G:\\"):
        raise ValueError(f"检测器训练 project_dir 必须放在 G: 盘: {project_dir}")
    if not name or "/" in name or "\\" in name or name in (".", ".."):
        raise ValueError(f"非法实验名 name: {name}")
    run_dir = project_dir / name
    if run_dir.exists():
        raise FileExistsError(f"训练输出 run 目录已存在（拒绝覆盖/改名续跑）: {run_dir}")

    if int(epochs) < 1 or int(imgsz) < 32 or int(batch) < 2 or float(lr0) <= 0:
        raise ValueError(f"训练超参非法: epochs={epochs} imgsz={imgsz} batch={batch} lr0={lr0}")
    data_info = validate_detector_data_yaml(data_yaml, allowed_train_roots=allowed_train_roots)

    yolo_cfg_dir = Path(r"G:\基准测试\_yolo_cfg_trackb")
    yolo_cfg_dir.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("YOLO_CONFIG_DIR", str(yolo_cfg_dir))

    cls = build_fixed_last_epoch_trainer_class()
    overrides = {
        "model": str(weights_path.resolve()),
        "data": str(Path(data_yaml).resolve()),
        "project": str(project_dir),
        "name": str(name),
        "exist_ok": False,
        "epochs": int(epochs),
        "imgsz": int(imgsz),
        "batch": int(batch),
        "lr0": float(lr0),
        "lrf": 0.01,
        "optimizer": "SGD",
        "momentum": 0.937,
        "weight_decay": 0.0005,
        "warmup_epochs": float(warmup_epochs),
        "cos_lr": False,
        "patience": 100,
        "pretrained": True,
        "val": False,
        "save": True,
        "save_period": -1,
        "plots": False,
        "seed": int(seed),
        "deterministic": True,
        "amp": bool(amp),
        "workers": int(workers),
        "device": str(device),
        "close_mosaic": int(close_mosaic),
        "mosaic": 1.0,
        "mixup": 0.0,
        "copy_paste": 0.0,
        "hsv_h": 0.015,
        "hsv_s": 0.7,
        "hsv_v": 0.4,
        "degrees": 0.0,
        "translate": 0.1,
        "scale": 0.5,
        "shear": 0.0,
        "perspective": 0.0,
        "fliplr": 0.5,
        "flipud": 0.0,
    }

    trainer = cls(overrides=overrides)
    if Path(trainer.save_dir).resolve() != run_dir:
        raise AssertionError(f"Ultralytics save_dir 与目标 run_dir 不一致（拒绝静默改名）: {trainer.save_dir} != {run_dir}")

    t0 = time.perf_counter()
    trainer.train()
    elapsed_s = time.perf_counter() - t0

    last_pt = run_dir / "weights" / "last.pt"
    best_pt = run_dir / "weights" / "best.pt"
    if not last_pt.is_file():
        raise FileNotFoundError(f"训练结束未生成 last.pt: {last_pt}")
    last_sha = sha256_file(last_pt)
    best_sha = sha256_file(best_pt) if best_pt.is_file() else None
    if best_sha is not None and best_sha != last_sha:
        raise AssertionError("best.pt 与 last.pt 字节不同——出现非固定轮次 checkpoint 分叉，拒绝接受！")

    v_calls = int(getattr(trainer, "_fixed_last_epoch_validate_calls", 0))
    f_calls = int(getattr(trainer, "_fixed_last_epoch_final_eval_calls", 0))
    if v_calls != 1 or f_calls != 1:
        raise AssertionError(f"validate/final_eval 调用次数异常: validate={v_calls} final_eval={f_calls}（预期各 1 次且均为空实现）")

    ckpt = torch.load(str(last_pt), map_location="cpu", weights_only=False)
    ckpt_epoch = int(ckpt["epoch"])
    ckpt_best_fitness = ckpt.get("best_fitness")
    ckpt_train_metrics = ckpt.get("train_metrics")
    ckpt_train_args = dict(ckpt.get("train_args", {}))
    del ckpt
    if ckpt_epoch != int(epochs) - 1:
        raise AssertionError(f"last.pt 内 epoch={ckpt_epoch} != 固定最后轮索引 {int(epochs) - 1}")
    if ckpt_best_fitness is not None or ckpt_train_metrics != {"fitness": None}:
        raise AssertionError(f"last.pt 内出现验证指标/fitness: best_fitness={ckpt_best_fitness} train_metrics={ckpt_train_metrics}")

    csv_path = run_dir / "results.csv"
    if not csv_path.is_file():
        raise FileNotFoundError(f"缺少训练 results.csv: {csv_path}")
    csv_lines = csv_path.read_text(encoding="utf-8").splitlines()
    header_cols = [c.strip() for c in csv_lines[0].split(",")]
    forbidden_cols = [c for c in header_cols if ("metrics/" in c or "val" in c.lower() or "map" in c.lower())]
    if forbidden_cols:
        raise AssertionError(f"results.csv 出现验证/精度列: {forbidden_cols}")
    if len(csv_lines) - 1 != int(epochs):
        raise AssertionError(f"results.csv 训练轮数行数 {len(csv_lines) - 1} != 固定 epochs {epochs}")
    bad_rows = [i for i, ln in enumerate(csv_lines[1:], start=2) if len(ln.split(",")) != len(header_cols)]
    if bad_rows:
        raise AssertionError(f"results.csv 存在列数与表头不一致的行: {bad_rows[:5]}")

    args_yaml = run_dir / "args.yaml"
    return {
        "record_type": "track_b_det_train_fixed_last_result",
        "project_dir": str(project_dir),
        "name": name,
        "run_dir": str(run_dir),
        "last_pt_path": str(last_pt.resolve()),
        "last_pt_sha256": last_sha,
        "last_pt_epoch_index": ckpt_epoch,
        "best_pt_byte_sha256_if_present": best_sha,
        "best_pt_byte_equal_to_last_pt": (best_sha == last_sha) if best_sha is not None else None,
        "best_pt_ever_loaded_for_inference": False,
        "best_pt_only_byte_hashed": True,
        "validate_override_calls": v_calls,
        "final_eval_override_calls": f_calls,
        "ckpt_best_fitness": ckpt_best_fitness,
        "ckpt_train_metrics": ckpt_train_metrics,
        "results_csv_header_columns": header_cols,
        "results_csv_epoch_rows": len(csv_lines) - 1,
        "args_yaml_sha256": sha256_file(args_yaml) if args_yaml.is_file() else None,
        "init_weights_path": str(weights_path.resolve()),
        "init_weights_sha256": actual_w_sha,
        "data_yaml_info": data_info,
        "fixed_hyperparams": {k: overrides[k] for k in ("epochs", "imgsz", "batch", "lr0", "lrf", "optimizer", "momentum", "weight_decay", "warmup_epochs", "seed", "deterministic", "amp", "close_mosaic")},
        "torch_version": torch.__version__,
        "ultralytics_version": __import__("ultralytics").__version__,
        "elapsed_seconds": round(elapsed_s, 2),
        "train_args_snapshot_from_ckpt": {k: ckpt_train_args.get(k) for k in ("epochs", "imgsz", "batch", "lr0", "seed", "val")},
    }
