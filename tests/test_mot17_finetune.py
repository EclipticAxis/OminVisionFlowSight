#!/usr/bin/env python3
"""MOT17 域微调管线单元测试（合成 gt+图，不依赖真实数据集/GPU/ultralytics）。

覆盖（docs/detector-upgrade-eval.md §7）：
  - prepare_mot17_yolo: GT 筛选（class==1 且 conf==1）、归一化/clamp/退化框、
    空图空标签、序列级 train/val 划分、data.yaml、manifest、帧数不一致报错；
  - train_mot17: build_train_kwargs 默认/冒烟覆盖、模块 import 无 ultralytics 副作用；
  - compare_mot17_ft: det_cache_version 归一、tracker 限定、端到端对比
    （PASS / 回归 FAIL / 配置不齐 NO COMPARE 三态退出码）。

运行: venv/Scripts/python.exe -m pytest tests/test_mot17_finetune.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from benchmark import compare_mot17_ft as cmpft
from benchmark import prepare_mot17_yolo as prep
from benchmark import train_mot17 as train


# ---------------------------------------------------------------------------
# 合成序列构造
# ---------------------------------------------------------------------------

IM_W, IM_H = 640, 480


def make_seq(base: Path, name: str, n_frames: int = 3,
             gt_lines: list[str] | None = None) -> Path:
    seq = base / name
    (seq / "img1").mkdir(parents=True)
    (seq / "gt").mkdir()
    (seq / "seqinfo.ini").write_text(
        "[Sequence]\n"
        f"name={name}\nimDir=img1\nframeRate=30\nseqLength={n_frames}\n"
        f"imWidth={IM_W}\nimHeight={IM_H}\nimExt=.jpg\n",
        encoding="utf-8",
    )
    for i in range(1, n_frames + 1):
        # 图像内容不被解码（仅链接/复制），占位字节即可
        (seq / "img1" / f"{i:06d}.jpg").write_bytes(b"\xff\xd8\xff\xd9")
    if gt_lines is not None:
        (seq / "gt" / "gt.txt").write_text("\n".join(gt_lines) + "\n", encoding="utf-8")
    return seq


# ---------------------------------------------------------------------------
# GT 筛选
# ---------------------------------------------------------------------------

class TestGtFilter:
    def test_keeps_only_class1_conf1(self):
        text = (
            "1,1,10,20,30,40,1,1,1\n"      # 行人有效 → 保留
            "1,2,50,60,30,40,1,1,1\n"      # 行人有效 → 保留
            "1,3,70,80,30,40,0,1,0\n"      # class=1 但 conf=0（ignore）→ 排除
            "1,4,90,100,30,40,1,3,1\n"     # 车辆 → 排除
            "1,5,110,120,30,40,1,7,1\n"    # 静态行人（class 7）→ 排除
            "2,1,10,20,30,40,1.0,1.0,1\n"  # 浮点写法 → 保留
        )
        boxes, counts = prep.parse_gt_text(text)
        assert len(boxes[1]) == 2
        assert len(boxes[2]) == 1
        assert counts["kept_boxes"] == 3
        assert counts["dropped_ignore"] == 1
        assert counts["dropped_other_class"] == 2
        assert counts["malformed_lines"] == 0
        assert counts["gt_rows"] == 6

    def test_malformed_lines_counted_not_silent(self):
        text = (
            "1,1,10,20,30,40,1,1\n"          # 列数不足
            "1,1,abc,20,30,40,1,1,1\n"       # 数值非法
            "not-a-line\n"
            "1,1,10,20,30,40,1,1,1\n"        # 正常行不受影响
        )
        boxes, counts = prep.parse_gt_text(text)
        assert counts["malformed_lines"] == 3
        assert counts["kept_boxes"] == 1
        assert len(boxes[1]) == 1

    def test_empty_text(self):
        boxes, counts = prep.parse_gt_text("")
        assert boxes == {}
        assert counts["gt_rows"] == 0


# ---------------------------------------------------------------------------
# 归一化
# ---------------------------------------------------------------------------

class TestNormalize:
    def test_basic_conversion(self):
        row = prep.mot_xywh_to_yolo(prep.GtBox(x=100, y=120, w=80, h=160), IM_W, IM_H)
        assert row == pytest.approx((140 / IM_W, 200 / IM_H, 80 / IM_W, 160 / IM_H))

    def test_clamp_to_border(self):
        # 部分出界：x=-20, w=100 → clamp 后 x1=0, x2=80
        row = prep.mot_xywh_to_yolo(prep.GtBox(x=-20, y=0, w=100, h=48), IM_W, IM_H)
        assert row == pytest.approx((40 / IM_W, 24 / IM_H, 80 / IM_W, 48 / IM_H))

    def test_fully_outside_dropped(self):
        assert prep.mot_xywh_to_yolo(prep.GtBox(x=-100, y=0, w=50, h=50), IM_W, IM_H) is None
        assert prep.mot_xywh_to_yolo(prep.GtBox(x=0, y=IM_H + 10, w=50, h=50), IM_W, IM_H) is None

    def test_degenerate_dropped(self):
        assert prep.mot_xywh_to_yolo(prep.GtBox(x=10, y=10, w=0, h=50), IM_W, IM_H) is None
        assert prep.mot_xywh_to_yolo(prep.GtBox(x=10, y=10, w=50, h=-5), IM_W, IM_H) is None

    def test_label_format_single_class_zero(self):
        text = prep.format_yolo_label([(0.5, 0.5, 0.1, 0.2)])
        assert text == "0 0.500000 0.500000 0.100000 0.200000\n"


# ---------------------------------------------------------------------------
# 序列转换与数据集编排
# ---------------------------------------------------------------------------

class TestConvertSequence:
    def test_labels_per_frame_and_empty_txt(self, tmp_path: Path):
        seq = make_seq(tmp_path, "SYNTH-01", n_frames=3, gt_lines=[
            "1,1,100,120,80,160,1,1,1",
            "3,2,0,0,64,96,1,1,1",
            # 第 2 帧无行人 → 空标签
        ])
        out = tmp_path / "out"
        stats = prep.convert_sequence(seq, split="train", out_dir=out)
        assert stats.frames == 3
        assert stats.kept_boxes == 2
        assert stats.empty_label_frames == 1
        labels = out / "labels" / "train"
        assert (labels / "SYNTH-01_000001.txt").read_text().startswith("0 ")
        assert (labels / "SYNTH-01_000002.txt").read_text() == ""
        assert (labels / "SYNTH-01_000003.txt").read_text().startswith("0 ")
        images = out / "images" / "train"
        assert len(list(images.iterdir())) == 3

    def test_frame_count_mismatch_raises(self, tmp_path: Path):
        seq = make_seq(tmp_path, "SYNTH-01", n_frames=3, gt_lines=[])
        # seqLength 改成 5 与图像数不符
        ini = seq / "seqinfo.ini"
        ini.write_text(ini.read_text().replace("seqLength=3", "seqLength=5"),
                       encoding="utf-8")
        with pytest.raises(ValueError, match="不一致"):
            prep.convert_sequence(seq, split="train", out_dir=tmp_path / "out")

    def test_idempotent_rerun(self, tmp_path: Path):
        seq = make_seq(tmp_path, "SYNTH-01", n_frames=2, gt_lines=["1,1,10,20,30,40,1,1,1"])
        out = tmp_path / "out"
        first = prep.convert_sequence(seq, split="train", out_dir=out)
        second = prep.convert_sequence(seq, split="train", out_dir=out)
        assert first.images_linked + first.images_copied == 2
        assert second.images_skipped == 2  # 重跑默认跳过已存在图像


class TestRunPipeline:
    def test_end_to_end_split_yaml_manifest(self, tmp_path: Path):
        root = tmp_path / "MOT17"
        make_seq(root / "train", "SYNTH-A", n_frames=2, gt_lines=["1,1,10,20,30,40,1,1,1"])
        make_seq(root / "train", "SYNTH-B", n_frames=2, gt_lines=[])
        out = tmp_path / "yolo_out"
        manifest = prep.run(
            root=root, split="train", out_dir=out,
            train_seqs=["SYNTH-A"], val_seqs=["SYNTH-B"],
            force_copy=True, force=False,
        )
        assert manifest["totals"]["frames"] == 4
        assert manifest["totals"]["kept_boxes"] == 1
        assert (out / "images" / "train" / "SYNTH-A_000001.jpg").is_file()
        assert (out / "images" / "val" / "SYNTH-B_000001.jpg").is_file()
        assert (out / "prepare_manifest.json").is_file()
        # data.yaml 可被 yaml 解析且口径正确
        yaml = pytest.importorskip("yaml")
        data = yaml.safe_load((out / "data.yaml").read_text(encoding="utf-8"))
        assert data["nc"] == 1
        assert data["names"] == {0: "person"}
        assert data["train"] == "images/train" and data["val"] == "images/val"
        assert data["path"] == out.resolve().as_posix()

    def test_overlap_rejected(self, tmp_path: Path):
        root = tmp_path / "MOT17"
        make_seq(root / "train", "SYNTH-A", n_frames=1, gt_lines=[])
        with pytest.raises(ValueError, match="重叠"):
            prep.run(root=root, split="train", out_dir=tmp_path / "o",
                     train_seqs=["SYNTH-A"], val_seqs=["SYNTH-A"],
                     force_copy=True, force=False)

    def test_missing_seq_raises(self, tmp_path: Path):
        root = tmp_path / "MOT17"
        (root / "train").mkdir(parents=True)
        with pytest.raises(FileNotFoundError):
            prep.run(root=root, split="train", out_dir=tmp_path / "o",
                     train_seqs=["NOPE"], val_seqs=["NOPE2"],
                     force_copy=True, force=False)


# ---------------------------------------------------------------------------
# 训练配置
# ---------------------------------------------------------------------------

def _opts(**over) -> train.TrainOptions:
    base = dict(
        data=Path("data.yaml"), model="models/yolo26s.pt", epochs=40, imgsz=640,
        batch=-1, device="0", workers=8, patience=15, out=Path("runs"),
        name="mot17_ft_yolo26s", seed=0, smoke=False,
    )
    base.update(over)
    return train.TrainOptions(**base)


class TestTrainKwargs:
    def test_defaults(self):
        kw = train.build_train_kwargs(_opts())
        assert kw["epochs"] == 40
        assert kw["imgsz"] == 640
        assert kw["batch"] == -1           # AutoBatch 自适应
        assert kw["cos_lr"] is True        # 余弦学习率
        assert kw["patience"] == 15        # 早停
        assert kw["name"] == "mot17_ft_yolo26s"
        assert "fraction" not in kw

    def test_smoke_overrides(self):
        kw = train.build_train_kwargs(_opts(smoke=True, epochs=99, batch=64))
        assert kw["epochs"] == 1
        assert kw["batch"] == 8
        assert kw["patience"] == 1
        assert kw["fraction"] == pytest.approx(0.02)
        assert kw["name"] == "mot17_ft_yolo26s_smoke"
        assert kw["workers"] == 0

    def test_module_import_has_no_ultralytics_side_effect(self):
        # train_mot17 模块 import 不得拉起 ultralytics（延迟到 run_training）；
        # 子进程隔离检查，避免本进程已 import 其它模块造成假阳性
        import subprocess
        code = (
            "import sys; sys.path.insert(0, r'%s');"
            "import benchmark.train_mot17;"
            "print('ultralytics' in sys.modules)"
        ) % str(Path(__file__).resolve().parent.parent).replace("\\", "\\\\")
        out = subprocess.run([sys.executable, "-c", code],
                             capture_output=True, text=True, timeout=60)
        assert out.stdout.strip() == "False", out.stderr

    def test_resolve_model_path_relative_to_repo(self):
        resolved = train.resolve_model_path("models/yolo26s.pt")
        assert Path(resolved).name == "yolo26s.pt"
        # 仓库内 models/yolo26s.pt 存在 → 解析为绝对路径
        assert Path(resolved).is_absolute()


# ---------------------------------------------------------------------------
# 跨检测器 A/B 对比
# ---------------------------------------------------------------------------

def _report(det_version: str, tag: str, *, hota: float, idsw: float,
            stride: int = 1, assa: float = 0.35, deta: float = 0.32) -> dict:
    flags = {k: True for k in ("nsa_enabled", "ocm_enabled", "hmiou_enabled",
                               "oru_enabled", "ocr_enabled", "tcm_enabled")}
    return {
        "meta": {
            "report_schema_version": 2,
            "evaluated_sequences": ["MOT17-02-FRCNN"],
            "revision": "abc123",
            "tracker_revisions": {tag: "abc123"},
            "det_protocol": "private",
            "det_cache_version": det_version,
            "stride": stride,
            "filter_type": "auto",
            "backend": "rust",
            "iou_threshold": 0.25,
            "tracker_flags": {tag: dict(flags)},
        },
        "trackers": {
            tag: {"combined": {"HOTA": hota, "AssA": assa, "DetA": deta,
                               "IDF1": 0.4, "MOTA": 0.3, "IDSW": idsw}}
        },
    }


class TestCompareMot17Ft:
    def test_normalize_sets_token(self):
        report = _report("det_yolo26s_mot17ft_v1", "t", hota=0.4, idsw=10)
        out = cmpft.normalize_for_cross_detector(report)
        assert out["meta"]["det_cache_version"] == cmpft.CROSS_DETECTOR_TOKEN
        assert report["meta"]["det_cache_version"] == "det_yolo26s_mot17ft_v1"  # 原报告不被改

    def test_restrict_trackers(self):
        report = _report("v", "keep", hota=0.4, idsw=10)
        report["trackers"]["drop"] = report["trackers"]["keep"]
        report["meta"]["tracker_revisions"]["drop"] = "abc123"
        out = cmpft.restrict_trackers(report, ["keep"], side="baseline")
        assert list(out["trackers"]) == ["keep"]
        assert list(out["meta"]["tracker_revisions"]) == ["keep"]
        with pytest.raises(ValueError, match="不含指定 tracker"):
            cmpft.restrict_trackers(report, ["nope"], side="current")

    def test_cross_version_pairs_form_and_pass(self):
        base = _report("det_yolov8n_v1", "auto_all_yolo26s_s1_frcnn", hota=0.3352, idsw=1123)
        curr = _report("det_yolo26s_mot17ft_v1", "auto_all_yolo26s_mot17ft_s1_priv",
                       hota=0.45, idsw=900)
        result = cmpft.run_compare(base, curr)
        assert len(result.pairs) == 1
        assert result.ok  # 提升 → PASS

    def test_regression_fails(self):
        base = _report("det_yolov8n_v1", "b", hota=0.3352, idsw=1123)
        curr = _report("det_yolo26s_mot17ft_v1", "c", hota=0.30, idsw=1200)
        result = cmpft.run_compare(base, curr)
        assert not result.ok
        assert any("HOTA" in f for f in result.failures)
        assert any("IDSW" in f for f in result.failures)

    def test_config_mismatch_no_compare(self):
        base = _report("det_yolov8n_v1", "b", hota=0.3352, idsw=1123, stride=1)
        curr = _report("det_yolo26s_mot17ft_v1", "c", hota=0.45, idsw=900, stride=4)
        result = cmpft.run_compare(base, curr)
        assert result.pairs == []  # stride 不同 → 不归一该键 → NO COMPARE

    def test_main_exit_codes(self, tmp_path: Path, capsys):
        base = _report("det_yolov8n_v1", "auto_all_yolo26s_s1_frcnn", hota=0.3352, idsw=1123)
        curr_ok = _report("det_yolo26s_mot17ft_v1", "auto_all_yolo26s_mot17ft_s1_priv",
                          hota=0.45, idsw=900)
        curr_bad = _report("det_yolo26s_mot17ft_v1", "auto_all_yolo26s_mot17ft_s1_priv",
                           hota=0.20, idsw=900)
        bp = tmp_path / "b.json"
        bp.write_text(json.dumps(base), encoding="utf-8")
        okp = tmp_path / "ok.json"
        okp.write_text(json.dumps(curr_ok), encoding="utf-8")
        badp = tmp_path / "bad.json"
        badp.write_text(json.dumps(curr_bad), encoding="utf-8")

        rc = cmpft.main(["--baseline", str(bp), "--current", str(okp),
                         "--baseline-tracker", "auto_all_yolo26s_s1_frcnn",
                         "--current-tracker", "auto_all_yolo26s_mot17ft_s1_priv"])
        assert rc == 0
        assert "PASS" in capsys.readouterr().out

        rc = cmpft.main(["--baseline", str(bp), "--current", str(badp)])
        assert rc == 1

        # 无配对（current 只含不存在的 tracker 限定）→ 1（限定校验失败）
        rc = cmpft.main(["--baseline", str(bp), "--current", str(okp),
                         "--current-tracker", "nope"])
        assert rc == 1

    def test_main_no_compare_exit_2(self, tmp_path: Path):
        base = _report("det_yolov8n_v1", "b", hota=0.3352, idsw=1123, stride=1)
        curr = _report("det_yolo26s_mot17ft_v1", "c", hota=0.45, idsw=900, stride=4)
        bp = tmp_path / "b.json"
        bp.write_text(json.dumps(base), encoding="utf-8")
        cp = tmp_path / "c.json"
        cp.write_text(json.dumps(curr), encoding="utf-8")
        assert cmpft.main(["--baseline", str(bp), "--current", str(cp)]) == 2
