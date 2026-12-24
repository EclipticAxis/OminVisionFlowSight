#!/usr/bin/env python3
"""TrackTrack 外部 runner 的 dataset 语义与后处理过滤解析单测。

- ``benchmark.run_mot_v2_official_baselines.default_jobs``：tt_params 必须显式
  声明 ``dataset``（与 legacy ``data_path`` 一致）。
- ``G:\\基准测试\\_external_trackers\\runner\\run_external_more.py`` 的模块级
  纯函数 ``resolve_tracktrack_data_path`` / ``resolve_tracktrack_post_filter``：
  显式 dataset 优先（含大小写归一化、序列一致性校验）、legacy data_path 向后
  兼容、未传时按序列名走官方默认分支（绝不硬编码 MOT17）、aspect 过滤默认
  值按数据集分支（MOT→1.6，DanceTrack→None）。

runner 通过 ``importlib.util.spec_from_file_location`` 动态加载（其顶层仅
依赖 stdlib 与 ``run_external``，不引入 torch/cv2/trackeval/外部 trackers 包，
见 ``test_import_does_not_pull_tracker_heavy_deps``）；无 G: 盘环境自动跳过。
"""
from __future__ import annotations

import importlib.util
import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from benchmark.run_mot_v2_official_baselines import default_jobs  # noqa: E402

RUNNER_PATH = Path(r"G:\基准测试\_external_trackers\runner\run_external_more.py")
requires_runner = pytest.mark.skipif(
    not RUNNER_PATH.is_file(), reason="requires G: external trackers sandbox"
)


def _load_runner():
    """动态加载 run_external_more.py；临时把 runner 目录加入 sys.path 以满足
    ``from run_external import ...``，加载后还原。"""
    spec = importlib.util.spec_from_file_location("run_external_more_semantics", RUNNER_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    runner_dir = str(RUNNER_PATH.parent)
    inserted = runner_dir not in sys.path
    if inserted:
        sys.path.insert(0, runner_dir)
    try:
        spec.loader.exec_module(module)
    finally:
        if inserted:
            sys.path.remove(runner_dir)
    return module


runner = _load_runner() if RUNNER_PATH.is_file() else None


def _tt_params(jobs):
    for tag, _script, _adapter, _app_source, params in jobs:
        if tag == "tracktrack_official_osnet":
            return params
    raise AssertionError("tracktrack_official_osnet job missing")


# ---------------------------------------------------------------------------
# default_jobs：dataset 显式声明
# ---------------------------------------------------------------------------
def test_default_jobs_mot17_declares_dataset():
    params = _tt_params(default_jobs(has_gmc=True, is_mot20=False))
    assert params["dataset"] == "MOT17"
    assert params["data_path"] == "MOT17"


def test_default_jobs_mot20_declares_dataset():
    params = _tt_params(default_jobs(has_gmc=False, is_mot20=True))
    assert params["dataset"] == "MOT20"
    assert params["data_path"] == "MOT20"


# ---------------------------------------------------------------------------
# 动态加载安全性
# ---------------------------------------------------------------------------
@requires_runner
def test_import_does_not_pull_tracker_heavy_deps():
    """在干净子进程中加载 runner，不得引入 torch/cv2/trackeval/外部 trackers。

    按 AGENTS.md 与 tests/_runtime_checks.py 契约在子进程检查 import 副作用，
    避免全套件中其他用例已 import torch/cv2 造成进程内 sys.modules 误判。
    """
    code = f"""
import importlib.util
import sys
from pathlib import Path

runner_path = Path({str(RUNNER_PATH)!r})
sys.path.insert(0, str(runner_path.parent))
spec = importlib.util.spec_from_file_location("run_external_more_subprocess_check", runner_path)
assert spec is not None and spec.loader is not None
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
assert hasattr(mod, "resolve_tracktrack_data_path")
banned_roots = {{"torch", "cv2", "trackeval", "trackers"}}
leaked = sorted(m for m in sys.modules if m.split(".")[0] in banned_roots)
if leaked:
    print("banned modules loaded:", leaked)
    sys.exit(1)
"""
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert proc.returncode == 0, f"{proc.stdout}\n{proc.stderr}"


# ---------------------------------------------------------------------------
# resolve_tracktrack_data_path
# ---------------------------------------------------------------------------
@requires_runner
class TestResolveDataPath:
    def test_explicit_dataset_dancetrack_case_insensitive(self):
        for seq_name in ("dancetrack0004", "dancetrack0062"):
            for value in ("DanceTrack", "dancetrack", "DANCETRACK", "Dance", "dance", "DANCE"):
                path, source = runner.resolve_tracktrack_data_path({"dataset": value}, seq_name)
                assert path == "DanceTrack/val"
                assert source == "dataset_param"

    def test_explicit_dataset_mot17(self):
        path, source = runner.resolve_tracktrack_data_path({"dataset": "MOT17"}, "MOT17-02-FRCNN")
        assert (path, source) == ("MOT17/train", "dataset_param")
        path, source = runner.resolve_tracktrack_data_path({"dataset": "mot17"}, "MOT17-11-FRCNN")
        assert (path, source) == ("MOT17/train", "dataset_param")

    def test_explicit_dataset_mot20(self):
        path, source = runner.resolve_tracktrack_data_path({"dataset": "MOT20"}, "MOT20-01")
        assert (path, source) == ("MOT20/train", "dataset_param")
        path, source = runner.resolve_tracktrack_data_path({"dataset": "mot20"}, "MOT20-04")
        assert (path, source) == ("MOT20/train", "dataset_param")

    def test_explicit_dataset_seq_mismatch_raises(self):
        with pytest.raises(ValueError):
            runner.resolve_tracktrack_data_path({"dataset": "MOT17"}, "dancetrack0004")
        with pytest.raises(ValueError):
            runner.resolve_tracktrack_data_path({"dataset": "dance"}, "MOT17-02-FRCNN")
        with pytest.raises(ValueError):
            runner.resolve_tracktrack_data_path({"dataset": "mot20"}, "MOT17-02-FRCNN")

    def test_invalid_dataset_raises(self):
        with pytest.raises(ValueError):
            runner.resolve_tracktrack_data_path({"dataset": "coco"}, "MOT17-02-FRCNN")
        with pytest.raises(ValueError):
            runner.resolve_tracktrack_data_path({"dataset": "kitti"}, "dancetrack0004")

    def test_legacy_data_path_backward_compatible(self):
        # 历史 spec：显式 data_path="MOT17" 上传 DanceTrack 序列仍返回 "MOT17"（可复现）
        path, source = runner.resolve_tracktrack_data_path({"data_path": "MOT17"}, "dancetrack0004")
        assert path == "MOT17"
        assert source == "legacy_data_path"
        # dataset 参数优先于 legacy data_path
        path, source = runner.resolve_tracktrack_data_path(
            {"dataset": "dancetrack", "data_path": "MOT17"}, "dancetrack0004"
        )
        assert (path, source) == ("DanceTrack/val", "dataset_param")

    def test_seq_name_defaults(self):
        assert runner.resolve_tracktrack_data_path({}, "MOT17-02-FRCNN") == ("MOT17/train", "seq_name_default")
        assert runner.resolve_tracktrack_data_path({}, "MOT20-01") == ("MOT20/train", "seq_name_default")
        assert runner.resolve_tracktrack_data_path({}, "dancetrack0004") == ("DanceTrack/val", "seq_name_default")
        # 绝不硬编码默认 MOT17
        path, _ = runner.resolve_tracktrack_data_path({}, "dancetrack0004")
        assert path != "MOT17"

    def test_empty_strings_fall_through(self):
        # 空 dataset/空 data_path 视为未传，走序列名默认
        assert runner.resolve_tracktrack_data_path(
            {"dataset": "", "data_path": ""}, "dancetrack0004"
        ) == ("DanceTrack/val", "seq_name_default")
        # dataset 为空字符串时 legacy data_path 仍生效
        assert runner.resolve_tracktrack_data_path(
            {"dataset": "", "data_path": "MOT17"}, "dancetrack0004"
        ) == ("MOT17", "legacy_data_path")


# ---------------------------------------------------------------------------
# resolve_tracktrack_post_filter
# ---------------------------------------------------------------------------
@requires_runner
class TestResolvePostFilter:
    def test_mot_default_aspect_16(self):
        for path in ("MOT17/train", "MOT20/train", "MOT17", "MOT20"):
            aspect, dance = runner.resolve_tracktrack_post_filter({}, path)
            assert aspect == 1.6
            assert dance is False

    def test_dance_default_aspect_off(self):
        aspect, dance = runner.resolve_tracktrack_post_filter({}, "DanceTrack/val")
        assert aspect is None  # None 表示跳过 aspect 过滤（官方 'MOT' not in data_path）
        assert dance is True  # 对应官方 track.py:92 'Dance' in data_path

    def test_explicit_aspect_wins(self):
        aspect, dance = runner.resolve_tracktrack_post_filter({"post_max_aspect": 1000000}, "DanceTrack/val")
        assert aspect == 1000000.0
        assert dance is True
        aspect, _ = runner.resolve_tracktrack_post_filter({"post_max_aspect": 2.5}, "MOT17/train")
        assert aspect == 2.5

    def test_none_aspect_means_filter_disabled(self):
        # 语义自检：None 时调用方必须跳过 aspect 检查（与 run_tracktrack_official 一致）
        aspect, _ = runner.resolve_tracktrack_post_filter({}, "DanceTrack/val")
        assert aspect is None
        assert not (aspect is not None and (10.0 / 1.0) > aspect)
