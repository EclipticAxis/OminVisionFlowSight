#!/usr/bin/env python3
r"""MOT V2 Stage 0 评测/缓存基建的纯合成单元测试（pytest tmp_path，无 G: 盘/网络依赖）。"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from benchmark.mot_v2_cache import (
    build_cache_from_det_files,
    load_mot_det_txt,
    load_sequence,
    read_seq_meta,
    save_sequence_cache,
    write_cache_meta,
)
from benchmark.mot_v2_eval import (
    LegacyVDPAdapter,
    filter_rows_for_mode,
    materialize_subset_gt,
    resolve_protocol,
    run_tracker_sequence,
    run_trackeval_for_tags,
    write_mot_results,
)
from benchmark.mot_v2_types import DetFrame, SeqMeta


# ---------------------------------------------------------------------------
# 合成数据工具
# ---------------------------------------------------------------------------

def _write_seqinfo(seq_dir: Path, name: str, seq_length: int,
                   im_width: int = 100, im_height: int = 80, frame_rate: str = "30") -> Path:
    seq_dir.mkdir(parents=True, exist_ok=True)
    ini = seq_dir / "seqinfo.ini"
    ini.write_text(
        "[Sequence]\n"
        f"name = {name}\n"
        "imDir = img1\n"
        f"frameRate = {frame_rate}\n"
        f"seqLength = {seq_length}\n"
        f"imWidth = {im_width}\n"
        f"imHeight = {im_height}\n"
        "imExt = .jpg\n",
        encoding="utf-8",
    )
    return ini


def _write_det_txt(path: Path, rows: list[tuple]) -> Path:
    """rows: (frame, left, top, width, height, conf[, extra...])，写 7 列或更多列。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = []
    for r in rows:
        frame, left, top, w, h, conf = r[:6]
        extra = r[6:] if len(r) > 6 else ()
        cols = [str(frame), "-1", str(left), str(top), str(w), str(h), str(conf)]
        cols.extend(str(c) for c in extra)
        lines.append(",".join(cols))
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def _make_frames(counts: list[int], rng: np.random.Generator,
                 with_feats: bool = True):
    frames = []
    for n in counts:
        xyxy = rng.uniform(0.0, 60.0, size=(n, 4)).astype(np.float32)
        conf = rng.uniform(0.3, 1.0, size=(n,)).astype(np.float32)
        p3 = rng.normal(size=(n, 64)).astype(np.float32) if (with_feats and n) else None
        reid = rng.normal(size=(n, 16)).astype(np.float32) if (with_feats and n) else None
        frames.append(DetFrame(xyxy=xyxy, conf=conf, feat_p3=p3, feat_reid=reid))
    return frames


# ---------------------------------------------------------------------------
# A. 缓存保存/加载 roundtrip
# ---------------------------------------------------------------------------

def test_cache_roundtrip_with_float16_features(tmp_path):
    rng = np.random.default_rng(0)
    meta = SeqMeta(name="S1", im_width=100, im_height=80, seq_length=4, frame_rate=30.0)
    counts = [2, 0, 3, 1]
    frames = _make_frames(counts, rng)
    gmc = np.tile(np.eye(2, 3, dtype=np.float32), (4, 1, 1))

    cache_root = tmp_path / "cache"
    out = cache_root / "S1"
    info = save_sequence_cache(
        out, meta, frames, gmc=gmc, source_fingerprints={"size": 123, "mtime_ns": 456}
    )
    assert info["has_p3"] and info["p3_dim"] == 64
    assert info["has_reid"] and info["reid_dim"] == 16
    assert info["has_gmc"]

    # load_sequence 需要 meta.json（SeqMeta 的权威来源）
    with pytest.raises(FileNotFoundError, match="meta.json"):
        load_sequence(cache_root, "S1")
    write_cache_meta(cache_root, {
        "schema_version": 1,
        "sequences": ["S1"],
        "seq_meta": {meta.name: info["seq_meta"]},
        "source_fingerprints": {"S1": {"size": 123, "mtime_ns": 456}},
    })

    seq = load_sequence(cache_root, "S1", require_p3=True, require_reid=True)
    assert seq.meta == meta
    assert [len(d) for d in seq.dets] == counts
    for orig, loaded in zip(frames, seq.dets):
        np.testing.assert_array_equal(loaded.xyxy, orig.xyxy)  # float32 无损
        np.testing.assert_array_equal(loaded.conf, orig.conf)
        if len(orig):
            # float16 落盘，容差 1e-3
            np.testing.assert_allclose(loaded.feat_p3, orig.feat_p3, atol=1e-3)
            np.testing.assert_allclose(loaded.feat_reid, orig.feat_reid, atol=1e-3)
            assert loaded.feat_p3.dtype == np.float32
    np.testing.assert_allclose(seq.gmc, gmc, atol=1e-6)
    assert seq.gmc.dtype == np.float64
    assert seq.extra["source_fingerprint"]["size"] == 123

    # 不带 require 再载一遍（走完整 meta 校验路径）
    seq2 = load_sequence(cache_root, "S1")
    assert [len(d) for d in seq2.dets] == counts

    # DetFrame 子集（特征同步行筛选）
    sub = seq.dets[2].subset(np.array([True, False, True]))
    assert len(sub) == 2 and sub.feat_p3.shape == (2, 64)
    sub2 = seq.dets[2].subset(np.array([0, 2]))
    assert len(sub2) == 2


def test_load_sequence_corrupt_frame_offsets_raises(tmp_path):
    rng = np.random.default_rng(1)
    meta = SeqMeta(name="S1", im_width=100, im_height=80, seq_length=3, frame_rate=30.0)
    frames = _make_frames([2, 1, 1], rng, with_feats=False)
    out = tmp_path / "cache" / "S1"
    save_sequence_cache(out, meta, frames)
    write_cache_meta(tmp_path / "cache", {
        "schema_version": 1,
        "sequences": ["S1"],
        "seq_meta": {"S1": {"im_width": 100, "im_height": 80,
                            "seq_length": 3, "frame_rate": 30.0}},
    })

    # 非单调 frame_offsets
    det = out / "detections.npz"
    data = dict(np.load(det))
    data["frame_offsets"] = np.array([0, 2, 1, 4], dtype=np.int64)
    np.savez(det, **data)
    with pytest.raises(ValueError, match="frame_offsets"):
        load_sequence(tmp_path / "cache", "S1")

    # 长度错误
    data["frame_offsets"] = np.array([0, 2, 4], dtype=np.int64)
    np.savez(det, **data)
    with pytest.raises(ValueError, match="frame_offsets"):
        load_sequence(tmp_path / "cache", "S1")

    # 首非 0
    data["frame_offsets"] = np.array([1, 2, 3, 4], dtype=np.int64)
    np.savez(det, **data)
    with pytest.raises(ValueError, match="frame_offsets"):
        load_sequence(tmp_path / "cache", "S1")

    # schema_version 错误
    write_cache_meta(tmp_path / "cache", {"schema_version": 2})
    with pytest.raises(ValueError, match="schema_version"):
        load_sequence(tmp_path / "cache", "S1")


def test_load_sequence_require_feature_missing_raises(tmp_path):
    rng = np.random.default_rng(2)
    meta = SeqMeta(name="S1", im_width=100, im_height=80, seq_length=2, frame_rate=30.0)
    frames = _make_frames([1, 1], rng, with_feats=False)
    out = tmp_path / "cache" / "S1"
    save_sequence_cache(out, meta, frames)
    write_cache_meta(tmp_path / "cache", {
        "schema_version": 1,
        "sequences": ["S1"],
        "seq_meta": {"S1": {"im_width": 100, "im_height": 80,
                            "seq_length": 2, "frame_rate": 30.0}},
    })
    with pytest.raises(ValueError, match="feat_p3"):
        load_sequence(tmp_path / "cache", "S1", require_p3=True)
    with pytest.raises(ValueError, match="feat_reid"):
        load_sequence(tmp_path / "cache", "S1", require_reid=True)


def test_build_cache_appends_and_merges_meta(tmp_path):
    gt_base = tmp_path / "gt"
    out_root = tmp_path / "cache_root"

    # SEQ-A：7 列 + 退化框 + 10 列行；SEQ-B：7 列
    _write_seqinfo(gt_base / "SEQ-A", "SEQ-A", 3)
    det_a = _write_det_txt(tmp_path / "dets" / "SEQ-A.txt", [
        (1, 10.0, 10.0, 20.0, 30.0, 0.90),
        (1, 50.0, 50.0, 0.0, 10.0, 0.99),          # 退化框（w=0）必须跳过
        (2, 11.0, 10.0, 20.0, 30.0, 0.80, -1, -1, -1),  # >=7 列
        (3, 12.0, 10.0, 20.0, 30.0, 0.70),
    ])
    _write_seqinfo(gt_base / "SEQ-B", "SEQ-B", 2, im_width=200, im_height=150, frame_rate="29.97")
    det_b = _write_det_txt(tmp_path / "dets" / "SEQ-B.txt", [
        (1, 5.0, 5.0, 10.0, 10.0, 0.60),
        (2, 6.0, 5.0, 10.0, 10.0, 0.40),
    ])

    feat_seen = []

    def feat_cb(seq_name, frame, xyxy, conf):
        feat_seen.append((seq_name, frame, xyxy.shape[0]))
        return {"feat_p3": np.full((xyxy.shape[0], 64), frame, dtype=np.float32)}

    def gmc_cb(seq_name):
        L = 3 if seq_name == "SEQ-A" else 2
        return np.tile(np.eye(2, 3, dtype=np.float32), (L, 1, 1))

    # min_conf 过滤 SEQ-B 第 2 帧的 0.40
    cache_dir = build_cache_from_det_files(
        "mot17", "train", "frcnn", {"SEQ-A": det_a, "SEQ-B": det_b},
        gt_base, out_root, det_description="test-dets", min_conf=0.5,
        feature_callback=feat_cb, gmc_callback=gmc_cb,
    )
    assert cache_dir == out_root / "mot17" / "train" / "frcnn"
    meta = json.loads((cache_dir / "meta.json").read_text(encoding="utf-8"))
    assert meta["schema_version"] == 1
    assert meta["sequences"] == ["SEQ-A", "SEQ-B"]
    assert meta["has_p3"] and meta["p3_dim"] == 64
    assert not meta["has_reid"]
    assert meta["has_gmc"]
    assert meta["det_description"] == "test-dets"
    for seq in ("SEQ-A", "SEQ-B"):
        fp = meta["source_fingerprints"][seq]
        assert fp["size"] > 0 and fp["mtime_ns"] > 0
    assert read_seq_meta(gt_base / "SEQ-B").frame_rate == pytest.approx(29.97)

    seq_a = load_sequence(cache_dir, "SEQ-A", require_p3=True)
    assert [len(d) for d in seq_a.dets] == [1, 1, 1]  # 退化框跳过、10 列行接受
    np.testing.assert_array_equal(seq_a.dets[0].conf, np.array([0.90], np.float32))
    np.testing.assert_array_equal(seq_a.dets[1].conf, np.array([0.80], np.float32))
    assert seq_a.gmc is not None
    seq_b = load_sequence(cache_dir, "SEQ-B", require_p3=True)
    assert [len(d) for d in seq_b.dets] == [1, 0]  # min_conf 过滤生效
    assert seq_b.meta.im_width == 200 and seq_b.meta.frame_rate == pytest.approx(29.97)
    assert (feat_seen[0][0], feat_seen[0][1]) == ("SEQ-A", 1)

    # 追加第三个序列（断点续跑）：SEQ-A/B 已存在且非 overwrite → 跳过写盘但登记 meta
    npz_before = (cache_dir / "SEQ-A" / "detections.npz").read_bytes()
    _write_seqinfo(gt_base / "SEQ-C", "SEQ-C", 1)
    det_c = _write_det_txt(tmp_path / "dets" / "SEQ-C.txt", [(1, 1.0, 1.0, 5.0, 5.0, 0.9)])
    cache_dir2 = build_cache_from_det_files(
        "mot17", "train", "frcnn", {"SEQ-C": det_c}, gt_base, out_root
    )
    assert cache_dir2 == cache_dir
    meta2 = json.loads((cache_dir / "meta.json").read_text(encoding="utf-8"))
    assert meta2["sequences"] == ["SEQ-A", "SEQ-B", "SEQ-C"]
    assert "SEQ-C" in meta2["seq_meta"]
    assert meta2["has_p3"]  # 合并已存在 meta 的特征标志
    assert (cache_dir / "SEQ-A" / "detections.npz").read_bytes() == npz_before
    seq_c = load_sequence(cache_dir, "SEQ-C")
    assert [len(d) for d in seq_c.dets] == [1]


def test_load_mot_det_txt(tmp_path):
    det = _write_det_txt(tmp_path / "det.txt", [
        (1, 10.0, 20.0, 30.0, 40.0, 0.9),
        (1, 50.0, 60.0, 10.0, 10.0, 0.8, -1, -1, -1),  # >=7 列
        (3, 1.0, 2.0, 0.0, 5.0, 0.7),                   # 退化框（w=0）跳过
        (3, 1.0, 2.0, 5.0, 0.0, 0.7),                   # 退化框（h=0）跳过
        (5, 1.0, 2.0, 5.0, 6.0, 0.5),
    ])
    by_frame = load_mot_det_txt(det)
    assert sorted(by_frame) == [1, 5]  # 第 3 帧两行均退化 → 无条目
    assert len(by_frame[1]) == 2
    xyxy, conf = by_frame[1][0]
    # 坐标映射：x2 = left + width、y2 = top + height（与 run_tracking_offline.py 一致）
    np.testing.assert_allclose(xyxy, [10.0, 20.0, 40.0, 60.0], atol=0)
    assert conf == pytest.approx(0.9)
    assert by_frame.get(3, []) == [] and len(by_frame[5]) == 1

    # seq_length 过滤：超出范围的帧被忽略
    by_frame2 = load_mot_det_txt(det, seq_length=4)
    assert sorted(by_frame2) == [1]

    # 帧号必须 1 起
    bad = tmp_path / "bad.txt"
    bad.write_text("0,-1,1,2,3,4,0.5\n", encoding="utf-8")
    with pytest.raises(ValueError, match="帧号"):
        load_mot_det_txt(bad)
    with pytest.raises(FileNotFoundError):
        load_mot_det_txt(tmp_path / "missing.txt")


# ---------------------------------------------------------------------------
# B. half_dev / half_val：GT 裁剪与 tracker rows 裁剪帧号一致性
# ---------------------------------------------------------------------------

def _make_gt(tmp_path: Path, seq: str = "SEQ-1", seq_length: int = 10) -> Path:
    gt_base = tmp_path / "gtbase"
    seq_dir = gt_base / seq
    (seq_dir / "gt").mkdir(parents=True, exist_ok=True)
    _write_seqinfo(seq_dir, seq, seq_length)
    lines = []
    for frame in range(1, seq_length + 1):
        for tid in (1, 2):
            left = 10.0 * tid + 0.123456789  # 非整浮点，验证不重排精度
            top = 5.0 * tid + 1.0
            lines.append(f"{frame},{tid},{left:.9f},{top:.1f},20.0,30.0,1,1,1")
    (seq_dir / "gt" / "gt.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return gt_base


def test_materialize_subset_gt_and_rows_consistency(tmp_path):
    seq_length = 10
    H = seq_length // 2  # 5
    gt_base = _make_gt(tmp_path, seq_length=seq_length)

    # --- half_dev ---
    out_dev = tmp_path / "gt_dev"
    materialize_subset_gt(gt_base, ["SEQ-1"], out_dev, "half_dev")
    dev_lines = (out_dev / "SEQ-1" / "gt" / "gt.txt").read_text(encoding="utf-8").splitlines()
    dev_frames = [int(ln.split(",")[0]) for ln in dev_lines]
    assert dev_frames == sorted(dev_frames)
    assert set(dev_frames) == set(range(1, H + 1))
    assert len(dev_lines) == H * 2
    ini_dev = (out_dev / "SEQ-1" / "seqinfo.ini").read_text(encoding="utf-8")
    assert "seqLength = 5" in ini_dev and "imWidth = 100" in ini_dev and "frameRate = 30" in ini_dev
    # 除第 1 列外原样保留（含浮点字符串）
    src_lines = (gt_base / "SEQ-1" / "gt" / "gt.txt").read_text(encoding="utf-8").splitlines()
    src_by_key = {}
    for ln in src_lines:
        p = ln.split(",")
        src_by_key[(int(p[0]), int(p[1]))] = ",".join(p[1:])
    for ln in dev_lines:
        parts = ln.split(",")
        key = (int(parts[0]), int(parts[1]))
        assert ",".join(parts[1:]) == src_by_key[key]

    # --- half_val ---
    out_val = tmp_path / "gt_val"
    materialize_subset_gt(gt_base, ["SEQ-1"], out_val, "half_val")
    val_lines = (out_val / "SEQ-1" / "gt" / "gt.txt").read_text(encoding="utf-8").splitlines()
    val_frames = [int(ln.split(",")[0]) for ln in val_lines]
    assert set(val_frames) == set(range(1, seq_length - H + 1))
    assert len(val_lines) == (seq_length - H) * 2
    ini_val = (out_val / "SEQ-1" / "seqinfo.ini").read_text(encoding="utf-8")
    assert "seqLength = 5" in ini_val
    for ln in val_lines:
        parts = ln.split(",")
        frame = int(parts[0])  # 已平移：原 frame = frame + H
        key = (frame + H, int(parts[1]))
        assert ",".join(parts[1:]) == src_by_key[key]

    # seqmap 落在输出目录且顺序与 seq_names 一致
    seqmap = (out_val / "seqmaps" / f"{gt_base.name}_seqmap.txt").read_text(encoding="utf-8")
    assert seqmap.splitlines() == ["name", "SEQ-1"]

    # --- 原始 GT 未被触碰 ---
    assert (gt_base / "SEQ-1" / "gt" / "gt.txt").read_text(encoding="utf-8") == "\n".join(src_lines) + "\n"

    # --- tracker rows 与 GT 帧号逐帧对齐 ---
    # 合成完美 tracker：每帧输出与 GT 相同的 (frame, id, l, t, w, h, conf)
    rows = []
    for frame in range(1, seq_length + 1):
        for tid in (1, 2):
            rows.append((frame, tid, 10.0 * tid + 0.123456789, 5.0 * tid + 1.0, 20.0, 30.0, 1.0))

    for mode, gt_lines in (("half_dev", dev_lines), ("half_val", val_lines)):
        filtered = filter_rows_for_mode(rows, seq_length, mode)
        # 每帧行数与 GT 完全一致且 id 集合一致（帧号已按同一规则平移）
        from collections import defaultdict
        gt_by_frame = defaultdict(list)
        for ln in gt_lines:
            p = ln.split(",")
            gt_by_frame[int(p[0])].append(int(p[1]))
        rows_by_frame = defaultdict(list)
        for r in filtered:
            rows_by_frame[r[0]].append(r[1])
        assert sorted(rows_by_frame) == sorted(gt_by_frame)
        for f in gt_by_frame:
            assert sorted(rows_by_frame[f]) == sorted(gt_by_frame[f]), f"mode={mode} frame={f}"

    # full 模式：全量保留且帧号不变
    full_rows = filter_rows_for_mode(rows, seq_length, "full")
    assert [r[0] for r in full_rows] == [r[0] for r in rows]
    with pytest.raises(ValueError, match="mode"):
        filter_rows_for_mode(rows, seq_length, "bogus")


# ---------------------------------------------------------------------------
# C. LegacyVDPAdapter 像素往返
# ---------------------------------------------------------------------------

def test_legacy_vdp_adapter_pixel_roundtrip():
    xyxy = np.array(
        [[10.5, 20.25, 300.75, 400.5], [0.0, 0.0, 1920.0, 1080.0]],
        dtype=np.float32,
    )
    conf = np.array([0.9, 0.8], dtype=np.float32)
    dets = DetFrame(xyxy=xyxy, conf=conf)

    adapter = LegacyVDPAdapter(im_width=1920, im_height=1080)
    ndets = adapter._to_normalized(dets)
    assert len(ndets) == 2
    assert ndets[0]["label"] == "person"
    assert ndets[0]["x2"] == pytest.approx(300.75 / 1920.0)
    tracks_back = [
        {"track_id": i + 1, "x1": d["x1"], "y1": d["y1"], "x2": d["x2"],
         "y2": d["y2"], "confidence": d["confidence"]}
        for i, d in enumerate(ndets)
    ]
    out = adapter._to_pixel(tracks_back)
    assert [t[0] for t in out] == [1, 2]
    for (_, box, score), orig, c in zip(out, xyxy, conf):
        np.testing.assert_allclose(box, orig, atol=1e-4)
        assert score == pytest.approx(float(c), abs=1e-6)

    # 归一化模式（未提供帧尺寸，xyxy 已在 [0,1]）
    adapter_norm = LegacyVDPAdapter()
    n2 = adapter_norm._to_normalized(dets)
    out2 = adapter_norm._to_pixel([
        {"track_id": i + 1, "x1": d["x1"], "y1": d["y1"], "x2": d["x2"],
         "y2": d["y2"], "confidence": d["confidence"]}
        for i, d in enumerate(n2)
    ])
    for (_, box, _), orig in zip(out2, xyxy):
        np.testing.assert_allclose(box, orig, atol=1e-4)

    # attach_seq_meta / set_frame_shape 切换像素模式
    adapter_norm.attach_seq_meta(1920, 1080)
    assert adapter_norm.im_width == 1920 and adapter_norm.im_height == 1080
    n3 = adapter_norm._to_normalized(dets)
    np.testing.assert_allclose(n3[0]["x1"], 10.5 / 1920.0, atol=1e-9)


def test_run_tracker_sequence_im_clip_and_gmc(tmp_path):
    meta = SeqMeta(name="S1", im_width=100, im_height=80, seq_length=3, frame_rate=30.0)

    class FakeTracker:
        def __init__(self):
            self.frames_seen = []

        def reset(self):
            self.frames_seen.clear()

        def update(self, dets, *, gmc=None, dt=1.0):
            self.frames_seen.append((len(dets), gmc is None))
            out = [(1, np.array([-5.0, 0.0, 50.0, 40.0], dtype=np.float32), 0.9),
                   (2, np.array([10.0, 10.0, 200.0, 90.0], dtype=np.float32), 0.8),  # 裁剪
                   (3, np.array([60.0, 60.0, 60.0, 70.0], dtype=np.float32), 0.7)]  # 退化跳过
            return out

    from benchmark.mot_v2_types import SequenceInput

    dets = [DetFrame(xyxy=np.zeros((0, 4), np.float32), conf=np.zeros((0,), np.float32))
            for _ in range(3)]
    gmc = np.tile(np.eye(2, 3, dtype=np.float64), (3, 1, 1))
    seq = SequenceInput(meta=meta, dets=dets, gmc=gmc)
    trk = FakeTracker()
    rows = run_tracker_sequence(trk, seq, im_clip=True)
    # 每帧 2 行（退化框跳过），帧号 1 起
    assert [r[0] for r in rows] == [1, 1, 2, 2, 3, 3]
    r0 = rows[0]
    assert r0[1] == 1
    assert (r0[2], r0[3], r0[4], r0[5]) == (0.0, 0.0, 50.0, 40.0)  # 左/上裁剪到 0
    r1 = rows[1]
    assert (r1[2], r1[3], r1[4], r1[5]) == (10.0, 10.0, 90.0, 70.0)  # 右/下裁剪到 100/80
    assert trk.frames_seen == [(0, False), (0, False), (0, False)]  # gmc 逐帧传入


def test_write_mot_results_format(tmp_path):
    path = tmp_path / "out" / "res.txt"
    write_mot_results([(1, 7, 10.0, 20.0, 30.0, 40.0, 0.9)], path)
    assert path.read_text(encoding="utf-8") == "1,7,10.00,20.00,30.00,40.00,0.9000,-1,-1,-1\n"


# ---------------------------------------------------------------------------
# D. TrackEval 端到端小规模合成
# ---------------------------------------------------------------------------

def _dir_sha256(root: Path) -> str:
    h = hashlib.sha256()
    for f in sorted(p for p in root.rglob("*") if p.is_file()):
        h.update(str(f.relative_to(root)).encode())
        h.update(f.read_bytes())
    return h.hexdigest()


def _make_eval_fixture(tmp_path: Path, seq_length: int = 8):
    gt_base = tmp_path / "gtbase"
    trackers_root = tmp_path / "trackers"
    seq_names = ["SYN-1", "SYN-2"]
    for seq in seq_names:
        seq_dir = gt_base / seq
        (seq_dir / "gt").mkdir(parents=True, exist_ok=True)
        _write_seqinfo(seq_dir, seq, seq_length, im_width=200, im_height=100)
        gt_lines = []
        trk_lines = []
        for frame in range(1, seq_length + 1):
            for tid in (1, 2):
                left = 20.0 + 2.0 * tid
                top = 10.0 + 5.0 * tid
                w, hgt = 20.0, 30.0
                # GT：9 列（frame,id,l,t,w,h,conf,class=pedestrian,vis）
                gt_lines.append(f"{frame},{tid},{left:.2f},{top:.2f},{w:.2f},{hgt:.2f},1,1,1")
                # 完美 tracker：与 GT 完全一致
                trk_lines.append(
                    f"{frame},{tid},{left:.2f},{top:.2f},{w:.2f},{hgt:.2f},1.0000,-1,-1,-1"
                )
        (seq_dir / "gt" / "gt.txt").write_text("\n".join(gt_lines) + "\n", encoding="utf-8")
        tag_dir = trackers_root / "perfect" / seq
        tag_dir.mkdir(parents=True, exist_ok=True)
        (trackers_root / "perfect" / f"{seq}.txt").write_text(
            "\n".join(trk_lines) + "\n", encoding="utf-8"
        )
    return gt_base, trackers_root, seq_names


def test_run_trackeval_for_tags_end_to_end(tmp_path):
    pytest.importorskip("trackeval")
    seq_length = 8
    gt_base, trackers_root, seq_names = _make_eval_fixture(tmp_path, seq_length)
    gt_hash_before = _dir_sha256(gt_base)

    out_dir = tmp_path / "eval"
    results = run_trackeval_for_tags(
        gt_dir=gt_base,
        trackers_root=trackers_root,
        tags=["perfect"],
        out_dir=out_dir,
        benchmark="MOT17",
        split="train",
        seq_names=seq_names,
    )
    combined = results["perfect"]["combined"]
    assert combined["HOTA"] > 90.0  # TrackEval summary 以百分数输出
    assert combined["IDSW"] == 0
    assert combined["IDF1"] > 90.0
    assert combined["MOTA"] > 90.0
    assert set(results["perfect"]["per_sequence"]) == set(seq_names)
    for seq in seq_names:
        assert results["perfect"]["per_sequence"][seq]["HOTA"] > 90.0
        assert results["perfect"]["per_sequence"][seq]["IDSW"] == 0

    # 落盘产物：metrics.json / summary.md / seqmap / TrackEval 原始输出
    metrics = json.loads((out_dir / "metrics.json").read_text(encoding="utf-8"))
    assert metrics["perfect"]["combined"]["HOTA"] == combined["HOTA"]
    md = (out_dir / "summary.md").read_text(encoding="utf-8")
    assert "| tag | HOTA | AssA | DetA | IDF1 | MOTA | IDSW | Frag |" in md
    assert "perfect" in md
    seqmap = (out_dir / "seqmaps" / "eval_seqmap.txt").read_text(encoding="utf-8").splitlines()
    assert seqmap == ["name"] + seq_names
    assert (out_dir / "eval_out" / "perfect" / "pedestrian_summary.txt").is_file()

    # 原始 GT 目录内容哈希未变（绝不修改原始 GT）
    assert _dir_sha256(gt_base) == gt_hash_before


# ---------------------------------------------------------------------------
# E. 冻结协议解析
# ---------------------------------------------------------------------------

def test_resolve_protocol(tmp_path):
    protocols_path = Path(__file__).resolve().parent.parent / "benchmark" / "mot_v2_protocols.json"
    assert protocols_path.is_file()

    full = resolve_protocol(protocols_path, "mot17_train_frcnn_full")
    assert full["name"] == "mot17_train_frcnn_full"
    assert full["mode"] == "full"
    assert full["tuning_allowed"] is False
    assert full["seqs"] == [
        "MOT17-02-FRCNN", "MOT17-04-FRCNN", "MOT17-05-FRCNN", "MOT17-09-FRCNN",
        "MOT17-10-FRCNN", "MOT17-11-FRCNN", "MOT17-13-FRCNN",
    ]
    dev = resolve_protocol(protocols_path, "mot17_train_frcnn_half_dev")
    assert dev["mode"] == "half_dev" and dev["tuning_allowed"] is True
    assert dev["seqs"] == full["seqs"]
    val = resolve_protocol(protocols_path, "mot17_train_frcnn_half_val")
    assert val["tuning_allowed"] is False

    # auto_* 协议：从缓存 meta.json 自动发现序列
    cache_dir = tmp_path / "mot20" / "train" / "pub"
    cache_dir.mkdir(parents=True)
    (cache_dir / "meta.json").write_text(json.dumps({
        "schema_version": 1,
        "sequences": ["MOT20-01", "MOT20-02"],
        "seq_meta": {},
    }), encoding="utf-8")
    mot20 = resolve_protocol(protocols_path, "mot20_train_half_dev", cache_dir)
    assert mot20["seqs"] == ["MOT20-01", "MOT20-02"]
    assert mot20["tuning_allowed"] is True

    with pytest.raises(KeyError):
        resolve_protocol(protocols_path, "no_such_protocol")
    with pytest.raises(ValueError, match="cache_dataset_dir"):
        resolve_protocol(protocols_path, "mot20_train_full")