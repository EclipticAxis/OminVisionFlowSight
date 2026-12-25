# -*- coding: utf-8 -*-
"""Unit tests for Track B zero-validation fixed-last detector training & YOLO label prep."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from tests._runtime_checks import assert_import_clean
from benchmark.mot_v2_det_train import (
    build_fixed_last_epoch_trainer_class,
    build_yolo_person_dataset,
    validate_detector_data_yaml,
)


def _mk_seq(root: Path, seq: str, *, n_frames: int = 4, pad: int = 8, im_w: int = 100, im_h: int = 80) -> None:
    import cv2

    sdir = root / seq
    (sdir / "img1").mkdir(parents=True)
    (sdir / "gt").mkdir(parents=True)
    (sdir / "seqinfo.ini").write_text(
        f"[Sequence]\nname={seq}\nimDir=img1\nframeRate=20\nseqLength={n_frames}\n"
        f"imWidth={im_w}\nimHeight={im_h}\nimExt=.jpg\n",
        encoding="utf-8",
    )
    rng = np.random.default_rng(abs(hash(seq)) % 10000)
    gt_lines = []
    for f in range(1, n_frames + 1):
        img = rng.integers(0, 255, size=(im_h, im_w, 3), dtype=np.uint8)
        ok, buf = cv2.imencode(".jpg", cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
        assert ok
        (sdir / "img1" / f"{f:0{pad}d}.jpg").write_bytes(buf.tobytes())
        # Valid person moving
        gt_lines.append(f"{f},1,10,10,30,40,1,1,0.95")
        # conf=0 ignore distractor (must be excluded)
        gt_lines.append(f"{f},50,20,20,20,30,0,1,1.0")
        # non-person class=4 (must be excluded)
        gt_lines.append(f"{f},60,50,20,20,30,1,4,1.0")
    # One frame has a partially out-of-bounds person box (clamped) and a tiny/degenerate box (<2px, filtered by parser)
    gt_lines.append(f"2,2,-10,5,20,30,1,1,0.9")
    gt_lines.append(f"2,3,30,30,0.5,20,1,1,0.9")
    (sdir / "gt" / "gt.txt").write_text("\n".join(gt_lines) + "\n", encoding="utf-8")


def test_top_level_import_clean():
    assert_import_clean(
        ["benchmark.mot_v2_det_train"],
        ["torch", "cv2", "ultralytics", "transformers", "sklearn", "trackeval", "trackers"],
    )


def test_fixed_last_epoch_trainer_override_never_touches_validator():
    pytest.importorskip("torch")
    cls = build_fixed_last_epoch_trainer_class()
    from ultralytics.models.yolo.detect.train import DetectionTrainer
    assert issubclass(cls, DetectionTrainer)
    assert build_fixed_last_epoch_trainer_class() is cls

    t = cls.__new__(cls)

    class Boom:
        def __getattr__(self, item):
            raise AssertionError(f"validator/test_loader must NEVER be accessed, attempted: {item}")

        def __call__(self, *a, **k):
            raise AssertionError("validator callable must NEVER be called")

    t.test_loader = Boom()
    t.validator = Boom()
    t.best = Path("nonexistent_best_should_not_be_read.pt")
    t.last = Path("nonexistent_last.pt")

    assert t.validate() == ({}, None)
    assert t.validate() == ({}, None)
    assert t._fixed_last_epoch_validate_calls == 2
    assert t.final_eval() is None
    assert t._fixed_last_epoch_final_eval_calls == 1

    # Setup-time metric placeholders must also be empty so results.csv stays pure train/lr
    assert t.label_loss_items(None, prefix="val") == []
    assert t.label_loss_items({"box": 1.234567}, prefix="train") == {"train/box": 1.23457}
    stub = t.get_validator()
    assert list(stub.metrics.keys) == []
    with pytest.raises(AssertionError):
        stub()
    with pytest.raises(AssertionError):
        _ = stub.args


def test_build_yolo_person_dataset_8digit_and_6digit_unicode(tmp_path: Path):
    root = tmp_path / "基准测试_检测数据"
    _mk_seq(root, "seq8", n_frames=4, pad=8)
    _mk_seq(root, "seq6", n_frames=4, pad=6)
    out = root / "yolo_ds"

    info = build_yolo_person_dataset(seq_root=root, seq_names=["seq8", "seq6"], out_dir=out, min_visibility=0.2)
    assert info["num_images"] == 8 and info["num_label_files"] == 8
    assert info["total_valid_person_boxes"] == 2 * (4 * 1 + 1)  # 2 seqs x (4 base boxes + 1 extra partial box on frame 2)
    assert (out / "dataset_build_summary.json").is_file()

    imgs = sorted((out / "images" / "train").iterdir())
    lbls = sorted((out / "labels" / "train").iterdir())
    assert len(imgs) == len(lbls) == 8
    assert {p.stem for p in imgs} == {p.stem for p in lbls}
    # DanceTrack 8-digit and MOT 6-digit original names preserved after prefix
    assert any("__00000001.jpg" in p.name for p in imgs)
    assert any("__000001.jpg" in p.name for p in imgs)

    for lp in lbls:
        txt = lp.read_text(encoding="utf-8").strip()
        if not txt:
            continue
        for line in txt.splitlines():
            parts = line.split()
            assert len(parts) == 5 and parts[0] == "0"
            vals = [float(x) for x in parts[1:]]
            assert all(0.0 < v <= 1.0 for v in vals)

    # Frame 1 has 1 valid person box (conf=0 and class=4 excluded); frame 2 has 2 (incl clamped partial, degenerate filtered)
    f1_lbl = [p for p in lbls if p.name.startswith("seq8__") and p.stem.endswith("00000001")][0]
    f2_lbl = [p for p in lbls if p.name.startswith("seq8__") and p.stem.endswith("00000002")][0]
    assert len(f1_lbl.read_text(encoding="utf-8").strip().splitlines()) == 1
    assert len(f2_lbl.read_text(encoding="utf-8").strip().splitlines()) == 2

    # data.yaml contract passes with val aliasing train
    dy = validate_detector_data_yaml(out / "data.yaml", allowed_train_roots=[out / "images" / "train"])
    assert dy["val_alias_resolves_to_train"] is True and dy["num_images"] == 8

    # Refuses overwrite and blind/val/test paths
    with pytest.raises(FileExistsError):
        build_yolo_person_dataset(seq_root=root, seq_names=["seq8"], out_dir=out)
    with pytest.raises(ValueError, match="禁用"):
        build_yolo_person_dataset(seq_root=Path(r"G:\基准测试\DanceTrack\train_blind_input"), seq_names=["x"], out_dir=tmp_path / "never_created_blind")
    assert not (tmp_path / "never_created_blind").exists()
    with pytest.raises(ValueError, match="允许训练根"):
        validate_detector_data_yaml(out / "data.yaml", allowed_train_roots=[tmp_path / "other_root"])


def test_data_yaml_rejects_val_different_from_train(tmp_path: Path):
    import yaml

    root = tmp_path / "data_root"
    (root / "images" / "train").mkdir(parents=True)
    (root / "images" / "val").mkdir(parents=True)
    (root / "labels" / "train").mkdir(parents=True)
    (root / "labels" / "val").mkdir(parents=True)
    # Minimal files so existence passes if checks reach them
    (root / "images" / "train" / "a.jpg").write_bytes(b"x")
    (root / "labels" / "train" / "a.txt").write_text("", encoding="utf-8")
    (root / "images" / "val" / "b.jpg").write_bytes(b"x")
    (root / "labels" / "val" / "b.txt").write_text("", encoding="utf-8")
    dy = root / "data.yaml"
    dy.write_text(yaml.safe_dump({"path": str(root), "train": "images/train", "val": "images/val", "nc": 1}), encoding="utf-8")
    with pytest.raises(ValueError, match="同一目录"):
        validate_detector_data_yaml(dy, allowed_train_roots=[root / "images" / "train"])
