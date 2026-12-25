# -*- coding: utf-8 -*-
"""Unit tests for clean-room ReID data/training/cache-reembed contracts (pure CPU)."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from tests._runtime_checks import assert_import_clean
from benchmark.mot_v2_reid import (
    collect_tracklet_samples,
    extract_reid_into_new_cache,
    parse_gt_person_boxes,
    train_reid_sgd,
)


def _write_synthetic_gt(path: Path, n_frames: int = 6, include_ignore: bool = True):
    lines = []
    for f in range(1, n_frames + 1):
        # Person id 1 moving right
        lines.append(f"{f},1,{10 + 2 * f},10,20,40,1,1,0.95")
        if include_ignore and f == 2:
            # conf=0 ignore distractor with class 1 -> must be excluded
            lines.append(f"{f},99,100,100,20,40,0,1,1.0")
        # Non-person class 4 -> excluded
        lines.append(f"{f},77,200,10,20,40,1,4,1.0")
        # Very low visibility 0.05 (< default 0.2) -> excluded
        lines.append(f"{f},88,300,10,20,40,1,1,0.05")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def test_gt_parse_and_namespaced_identity_collection(tmp_path):
    s1_gt = tmp_path / "s1" / "gt" / "gt.txt"
    s2_gt = tmp_path / "s2" / "gt" / "gt.txt"
    _write_synthetic_gt(s1_gt)
    _write_synthetic_gt(s2_gt)

    parsed = parse_gt_person_boxes(s1_gt, min_visibility=0.2)
    assert 2 in parsed and len(parsed[2]) == 1, f"conf=0/class!=1/低可见度框必须剔除: {parsed.get(2)}"
    assert parsed[2][0][0] == 1

    samples, stats = collect_tracklet_samples(
        {"seqA": s1_gt, "seqB": s2_gt},
        min_track_frames=4, min_visibility=0.2, seed=0,
    )
    # Both sequences have numeric gt_id=1, must map to TWO DISTINCT ReID classes
    assert stats["num_classes"] == 2, f"跨序列同名 gt_id 必须分不同身份类: {stats}"
    cls_a = {s.class_idx for s in samples if s.seq_name == "seqA"}
    cls_b = {s.class_idx for s in samples if s.seq_name == "seqB"}
    assert len(cls_a) == 1 and len(cls_b) == 1 and cls_a != cls_b
    assert stats["num_samples"] == 12  # 6 frames x 2 sequences


def test_batch_hard_triplet_exact_and_pk_batches(tmp_path: Path):
    torch = pytest.importorskip("torch")
    from benchmark.mot_v2_reid import batch_hard_triplet_loss, build_pk_batches

    # Two well-separated 2D classes: class 0 at (1,0), class 1 at (-1,0) -> distance between = 2
    emb = torch.tensor([[1.0, 0.0], [1.0, 0.0], [-1.0, 0.0], [-1.0, 0.0]])
    lbl = torch.tensor([0, 0, 1, 1])
    # pos_d = 0, neg_d = 2 -> relu(0 - 2 + 0.3) = 0 for all anchors
    loss_zero = batch_hard_triplet_loss(emb, lbl, margin=0.3)
    assert float(loss_zero.item()) == pytest.approx(0.0, abs=1e-7)

    # Exact hand-computable hard positives/negatives:
    # class 0 = {[1,0], [0,1]} (pos_d = sqrt(2)), class 1 = {[0.8,0.6]} (unit vector)
    emb2 = torch.tensor([[1.0, 0.0], [0.0, 1.0], [0.8, 0.6]])
    lbl2 = torch.tensor([0, 0, 1])
    loss2 = batch_hard_triplet_loss(emb2, lbl2, margin=0.3)
    import math
    exp_a0 = math.sqrt(2.0) - math.sqrt(0.4) + 0.3
    exp_a1 = math.sqrt(2.0) - math.sqrt(0.8) + 0.3
    expected_loss2 = (exp_a0 + exp_a1) / 2.0
    assert float(loss2.item()) == pytest.approx(expected_loss2, abs=1e-5)

    samples, _ = collect_tracklet_samples(
        {f"seq{i}": _mk_gt_file(tmp_path / f"s{i}.txt") for i in range(3)},
        min_track_frames=2,
    )
    batches = build_pk_batches(samples, num_classes_per_batch=2, num_instances_per_class=3, num_batches=5, seed=1)
    assert len(batches) == 5
    for b in batches:
        assert len(b) == 6
        cls_in_b = {samples[i].class_idx for i in b}
        assert len(cls_in_b) == 2  # exactly 2 identities per PK batch


def _mk_gt_file(path: Path, n_frames: int = 4) -> Path:
    lines = [f"{f},1,10,10,20,30,1,1,1.0" for f in range(1, n_frames + 1)]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def test_end_to_end_cpu_smoke_train_lastpt_and_cache_reembed(tmp_path):
    """End-to-end tiny CPU smoke: synthetic JPEGs + mini cache -> 1-epoch random-init ReID
    (writes ONLY last.pt) -> extract_reid_into_new_cache into NEW dir with exact box/GMC parity.
    """
    torch = pytest.importorskip("torch")
    cv2 = pytest.importorskip("cv2")
    from benchmark.mot_v2_cache import load_sequence, save_sequence_cache, write_cache_meta
    from benchmark.mot_v2_types import DetFrame, SeqMeta

    img_root = tmp_path / "images"
    src_cache = tmp_path / "src_cache"
    out_cache = tmp_path / "out_cache"
    seq_names = ["seqX", "seqY"]

    rng = np.random.default_rng(0)
    for si, s in enumerate(seq_names):
        sdir = img_root / s
        (sdir / "img1").mkdir(parents=True)
        (sdir / "seqinfo.ini").write_text(
            f"[Sequence]\nname={s}\nimDir=img1\nframeRate=20\nseqLength=4\nimWidth=80\nimHeight=80\nimExt=.jpg\n",
            encoding="utf-8",
        )
        frames = []
        for f in range(1, 5):
            img = rng.integers(0, 255, size=(80, 80, 3), dtype=np.uint8)
            bgr = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
            cv2.imwrite(str(sdir / "img1" / f"{f:06d}.jpg"), bgr)
            x = 8.0 + f * 2.0
            frames.append(DetFrame(
                xyxy=np.array([[x, 10.0, x + 24.0, 50.0]], dtype=np.float32),
                conf=np.array([0.85], dtype=np.float32),
                feat_reid=np.zeros((1, 4), dtype=np.float32),
            ))
        sm = SeqMeta(name=s, im_width=80, im_height=80, seq_length=4, frame_rate=20.0)
        ret = save_sequence_cache(src_cache / s, sm, frames, gmc=np.eye(2, 3, dtype=np.float32)[None].repeat(4, axis=0))
        _ = ret
    write_cache_meta(src_cache, {
        "schema_version": 1,
        "sequences": seq_names,
        "seq_meta": {s: json.loads(json.dumps({
            "im_width": 80, "im_height": 80, "seq_length": 4, "frame_rate": 20.0,
        })) for s in seq_names},
    })

    # ReID training samples from synthetic GT (2 identities, 4 frames each -> PK batch of 2 classes x 2 instances)
    gt_map = {}
    for s in seq_names:
        gdir = tmp_path / "gts" / s / "gt"
        gdir.mkdir(parents=True)
        gpath = gdir / "gt.txt"
        lines = []
        for f in range(1, 5):
            x = 8.0 + f * 2.0
            lines.append(f"{f},1,{x},10,24,40,1,1,0.95")
        gpath.write_text("\n".join(lines) + "\n", encoding="utf-8")
        gt_map[s] = gpath
    samples, stats = collect_tracklet_samples(gt_map, min_track_frames=2, min_visibility=0.2)
    assert stats["num_classes"] == 2 and stats["num_samples"] == 8

    manifest = tmp_path / "train_manifest.json"
    manifest.write_text(json.dumps({"fixed_smoke": True, "epochs": 1}), encoding="utf-8")
    train_out = tmp_path / "train_out"

    # Pre-existing out_dir must be refused
    tr_info = train_reid_sgd(
        seq_image_roots={s: img_root for s in seq_names},
        samples=samples, num_classes=2, out_dir=train_out, manifest_path=manifest,
        epochs=1, num_classes_per_batch=2, num_instances_per_class=2, batches_per_epoch=2,
        img_hw=(64, 32), device="cpu", allow_random_init_for_smoke=True, seed=0,
    )
    assert (train_out / "last.pt").is_file()
    assert not (train_out / "best.pt").exists(), "严禁产生 best.pt"
    with pytest.raises(FileExistsError):
        train_reid_sgd(
            seq_image_roots={s: img_root for s in seq_names},
            samples=samples, num_classes=2, out_dir=train_out, manifest_path=manifest,
            epochs=1, device="cpu", allow_random_init_for_smoke=True,
        )

    # Re-embed into a brand-new cache dir
    info = extract_reid_into_new_cache(
        src_cache_dir=src_cache, out_cache_dir=out_cache, image_root=img_root,
        checkpoint_path=tr_info["last_pt_path"], seq_names=seq_names, batch_size=4, device="cpu",
    )
    assert info["feature_rows_written_and_verified"] == 8
    assert info["feat_dim"] == 2048

    # Refuses existing output dir (no overwrite) and refuses blind path
    with pytest.raises(FileExistsError):
        extract_reid_into_new_cache(
            src_cache_dir=src_cache, out_cache_dir=out_cache, image_root=img_root,
            checkpoint_path=tr_info["last_pt_path"], seq_names=seq_names, batch_size=4, device="cpu",
        )
    with pytest.raises(ValueError, match="禁止"):
        extract_reid_into_new_cache(
            src_cache_dir=src_cache, out_cache_dir=tmp_path / "train_blind_bad", image_root=img_root,
            checkpoint_path=tr_info["last_pt_path"], seq_names=seq_names, batch_size=4, device="cpu",
        )

    # Verify cache loads via load_sequence with p3 optional, reid required
    for s in seq_names:
        seq_out = load_sequence(out_cache, s, require_reid=True)
        assert all(fr.feat_reid.shape == (1, 2048) for fr in seq_out.dets)


def test_top_level_import_no_heavy_side_effect():
    assert_import_clean(
        ["benchmark.mot_v2_reid"],
        ["torch", "cv2", "transformers", "sklearn", "trackeval", "trackers"],
    )


def test_unicode_path_and_8digit_frames_reid_train_and_reembed(tmp_path: Path):
    """Regression: DanceTrack uses 8-digit names and real data roots contain non-ASCII (G:\\基准测试).

    Exercises BOTH train_reid_sgd (_FrameCache) and extract_reid_into_new_cache under a
    non-ASCII directory tree with 8-digit filenames, and checks source meta fields survive.
    """
    torch = pytest.importorskip("torch")
    cv2 = pytest.importorskip("cv2")
    from benchmark.mot_v2_cache import load_sequence, save_sequence_cache, write_cache_meta
    from benchmark.mot_v2_reid import _resolve_seq_frame_paths
    from benchmark.mot_v2_types import DetFrame, SeqMeta

    root = tmp_path / "基准测试_非ASCII根"
    img_root = root / "images"
    src_cache = root / "src_cache"
    out_cache = root / "out_cache"
    seq_names = ["seqA", "seqB"]
    rng = np.random.default_rng(7)

    for s in seq_names:
        sdir = img_root / s
        (sdir / "img1").mkdir(parents=True)
        (sdir / "seqinfo.ini").write_text(
            f"[Sequence]\nname={s}\nimDir=img1\nframeRate=20\nseqLength=4\nimWidth=80\nimHeight=80\nimExt=.jpg\n",
            encoding="utf-8",
        )
        frames = []
        for f in range(1, 5):
            rgb = rng.integers(0, 255, size=(80, 80, 3), dtype=np.uint8)
            ok, buf = cv2.imencode(".jpg", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
            assert ok
            # 8-digit DanceTrack-style filename, Unicode-safe write
            (sdir / "img1" / f"{f:08d}.jpg").write_bytes(buf.tobytes())
            x = 8.0 + f * 2.0
            frames.append(DetFrame(
                xyxy=np.array([[x, 10.0, x + 24.0, 50.0]], dtype=np.float32),
                conf=np.array([0.8], dtype=np.float32),
                feat_reid=np.zeros((1, 4), dtype=np.float32),
            ))
        sm = SeqMeta(name=s, im_width=80, im_height=80, seq_length=4, frame_rate=20.0)
        save_sequence_cache(src_cache / s, sm, frames, gmc=np.eye(2, 3, dtype=np.float32)[None].repeat(4, axis=0))
    write_cache_meta(src_cache, {
        "schema_version": 1,
        "dataset": "synthetic_unicode_test",
        "split": "train_dev",
        "det_key": "synthetic_det",
        "has_p3": False,
        "has_gmc": True,
        "sequences": seq_names,
        "seq_meta": {s: {"im_width": 80, "im_height": 80, "seq_length": 4, "frame_rate": 20.0} for s in seq_names},
    })

    gt_map = {}
    for s in seq_names:
        gpath = root / "gt" / s / "gt" / "gt.txt"
        gpath.parent.mkdir(parents=True)
        gpath.write_text(
            "".join(f"{f},1,{8 + 2 * f},10,24,40,1,1,0.95\n" for f in range(1, 5)),
            encoding="utf-8",
        )
        gt_map[s] = gpath
    samples, stats = collect_tracklet_samples(gt_map, min_track_frames=2, min_visibility=0.2)
    assert stats["num_classes"] == 2

    manifest = root / "manifest.json"
    manifest.write_text(json.dumps({"epochs": 1, "unicode_smoke": True}), encoding="utf-8")
    tr_info = train_reid_sgd(
        seq_image_roots={s: img_root for s in seq_names},
        samples=samples, num_classes=2, out_dir=root / "train_out", manifest_path=manifest,
        epochs=1, num_classes_per_batch=2, num_instances_per_class=2, batches_per_epoch=1,
        img_hw=(64, 32), device="cpu", allow_random_init_for_smoke=True, seed=3,
    )
    assert (root / "train_out" / "last.pt").is_file() and not (root / "train_out" / "best.pt").exists()
    log_line = json.loads(Path(tr_info["loss_log_path"]).read_text(encoding="utf-8").strip().splitlines()[-1])
    assert np.isfinite(float(log_line["train_ce_mean"])) and np.isfinite(float(log_line["train_triplet_mean"])), (
        f"训练损失非有限值: {log_line}"
    )

    info = extract_reid_into_new_cache(
        src_cache_dir=src_cache, out_cache_dir=out_cache, image_root=img_root,
        checkpoint_path=tr_info["last_pt_path"], seq_names=seq_names, batch_size=4, device="cpu",
    )
    assert info["feature_rows_written_and_verified"] == 8
    meta_out = json.loads((out_cache / "meta.json").read_text(encoding="utf-8"))
    assert meta_out["dataset"] == "synthetic_unicode_test"
    assert meta_out["split"] == "train_dev"
    assert meta_out["det_key"] == "synthetic_det"
    assert meta_out["has_gmc"] is True and meta_out["reid_dim"] == 2048
    for s in seq_names:
        assert all(fr.feat_reid.shape == (1, 2048) for fr in load_sequence(out_cache, s, require_reid=True).dets)

    # Duplicate integer stem ambiguity is refused deterministically
    dup_dir = root / "dup_stem" / "img1"
    dup_dir.mkdir(parents=True)
    (dup_dir / "1.jpg").write_bytes(b"x")
    (dup_dir / "000001.jpg").write_bytes(b"y")
    with pytest.raises(ValueError, match="冲突"):
        _resolve_seq_frame_paths(dup_dir)


def test_train_reid_io_workers_bitwise_equivalence(tmp_path: Path):
    """Ordered parallel decode+crop (io_workers=4) must be bitwise equal to io_workers=1."""
    torch = pytest.importorskip("torch")
    cv2 = pytest.importorskip("cv2")

    img_root = tmp_path / "非ASCII_io测试" / "images"
    seq_names = ["seqA", "seqB"]
    gt_map = {}
    rng = np.random.default_rng(11)
    for s in seq_names:
        sdir = img_root / s
        (sdir / "img1").mkdir(parents=True)
        lines = []
        for f in range(1, 7):
            rgb = rng.integers(0, 255, size=(96, 96, 3), dtype=np.uint8)
            ok, buf = cv2.imencode(".jpg", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
            assert ok
            (sdir / "img1" / f"{f:08d}.jpg").write_bytes(buf.tobytes())
            lines.append(f"{f},1,{5 + f},10,30,50,1,1,0.95")
        gpath = tmp_path / "gt" / s / "gt.txt"
        gpath.parent.mkdir(parents=True, exist_ok=True)
        gpath.write_text("\n".join(lines) + "\n", encoding="utf-8")
        gt_map[s] = gpath
    samples, stats = collect_tracklet_samples(gt_map, min_track_frames=2, min_visibility=0.2)
    manifest = tmp_path / "io_manifest.json"
    manifest.write_text(json.dumps({"io_equiv": True, "epochs": 2}), encoding="utf-8")

    results = {}
    for iw in (1, 4):
        info = train_reid_sgd(
            seq_image_roots={s: img_root for s in seq_names},
            samples=samples, num_classes=stats["num_classes"], out_dir=tmp_path / f"out_io{iw}",
            manifest_path=manifest, epochs=2, num_classes_per_batch=2, num_instances_per_class=2,
            batches_per_epoch=2, img_hw=(64, 32), device="cpu", io_workers=iw,
            allow_random_init_for_smoke=True, seed=19,
        )
        results[iw] = info

    sd1 = torch.load(results[1]["last_pt_path"], map_location="cpu", weights_only=True)["backbone_state_dict"]
    sd4 = torch.load(results[4]["last_pt_path"], map_location="cpu", weights_only=True)["backbone_state_dict"]
    assert sd1.keys() == sd4.keys()
    for k in sd1:
        assert torch.equal(sd1[k], sd4[k]), f"backbone tensor mismatch at {k} between io_workers=1 and 4"

    def losses_without_time(info):
        rows = [json.loads(x) for x in Path(info["loss_log_path"]).read_text(encoding="utf-8").splitlines()]
        return [{k: r[k] for k in ("epoch", "lr_end", "train_ce_mean", "train_triplet_mean")} for r in rows]

    assert losses_without_time(results[1]) == losses_without_time(results[4])
