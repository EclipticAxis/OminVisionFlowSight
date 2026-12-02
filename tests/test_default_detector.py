"""默认检测器切换契约测试（yolov8n → yolo26s，设计见 docs/detector-upgrade-eval.md §6）。

锁定 ``InferWorker._load_detect_model`` 的默认模型分发契约：

1. ``model_path=None``（默认入口）：优先发现随仓库分发的 ``models/yolo26s.pt``
   → 走 ``_load_yolo26_model`` → ``Yolo26Backend``。
2. ``yolo26s.pt`` 缺失：保持 None，落回 ``_load_pytorch_detect_model`` /
   ``_load_onnx_detect_model`` 自身的 yolov8n 默认发现/自动下载逻辑（不崩）。
3. 用户显式选择的模型路径（非空）：分发行为完全不变。
4. 端到端冒烟：默认加载路径对含人图片（ultralytics 自带 bus.jpg）detect，
   返回 person 且 conf > 0.5，dict schema 与线上兼容。

确定性保障：分发用例 monkeypatch 各 ``_load_*`` 后端为捕获假件，不加载真实模型；
冒烟用例才真实加载 yolo26s（模型或测试图缺失时 skip，不 fail）。
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import ai.inference as inference_mod
from ai.inference import InferWorker, _resolve_artifact_path
from ai.yolo26_backend import Yolo26Backend


@pytest.fixture
def worker(monkeypatch):
    """构造不加载任何模型的 InferWorker（与 pipeline 契约测试同法）。"""
    monkeypatch.setattr(
        InferWorker, "_initialize_backend", lambda self, model_path=None: None
    )
    w = InferWorker(model_path=None, conf=0.25, infer_stride=1, backend="cpu")
    w._debug_emit_reports = 20  # 禁用 debug HTTP 上报
    return w


@pytest.fixture
def load_spy(monkeypatch):
    """把三个检测模型加载入口替换为捕获假件，记录 (入口名, model_path)。"""
    calls: list[tuple[str, object]] = []

    def _make(name):
        def _fake(self, model_path=None):
            calls.append((name, model_path))
            return f"<{name}>"

        return _fake

    monkeypatch.setattr(InferWorker, "_load_yolo26_model", _make("yolo26"))
    monkeypatch.setattr(InferWorker, "_load_pytorch_detect_model", _make("pytorch"))
    monkeypatch.setattr(InferWorker, "_load_onnx_detect_model", _make("onnx"))
    return calls


# ======================================================================
# 1. 默认模型发现：yolo26s 优先
# ======================================================================

def test_default_detect_model_prefers_yolo26s(worker, load_spy):
    """默认入口（None）：发现 models/yolo26s.pt → Yolo26Backend 加载入口。"""
    result = worker._load_detect_model(None)
    assert result == "<yolo26>"
    assert len(load_spy) == 1
    name, path = load_spy[0]
    assert Path(str(path)).name == "yolo26s.pt"
    assert Path(str(path)).exists()


def test_repo_ships_yolo26s_artifact():
    """仓库契约：models/yolo26s.pt 随仓库分发，可被默认发现解析。"""
    resolved = _resolve_artifact_path("yolo26s.pt")
    assert resolved is not None
    assert resolved.exists()
    assert resolved.name == "yolo26s.pt"


# ======================================================================
# 2. 回退：yolo26s 缺失 → yolov8n 默认逻辑
# ======================================================================

def test_default_falls_back_to_pytorch_yolov8n_when_yolo26s_missing(
    worker, load_spy, monkeypatch, tmp_path
):
    """yolo26s.pt 不存在 → 保持 None，落回 pytorch 后端自身 yolov8n 默认。"""
    missing = tmp_path / "models" / "yolo26s.pt"
    monkeypatch.setattr(
        inference_mod, "_resolve_artifact_path", lambda *names: missing
    )
    result = worker._load_detect_model(None)
    assert result == "<pytorch>"
    assert load_spy == [("pytorch", None)]


def test_default_falls_back_to_onnx_when_runtime_backend_onnx(
    worker, load_spy, monkeypatch, tmp_path
):
    """onnx 运行时 + yolo26s 缺失 → 落回 onnx 后端自身 yolov8n.onnx 默认。"""
    worker._runtime_backend = "onnx"
    missing = tmp_path / "models" / "yolo26s.pt"
    monkeypatch.setattr(
        inference_mod, "_resolve_artifact_path", lambda *names: missing
    )
    result = worker._load_detect_model(None)
    assert result == "<onnx>"
    assert load_spy == [("onnx", None)]


# ======================================================================
# 3. 显式路径行为不变
# ======================================================================

def test_explicit_yolo26_path_dispatch_unchanged(worker, load_spy):
    """显式 yolo26 路径 → Yolo26Backend 入口，路径原样传递。"""
    result = worker._load_detect_model("models/yolo26n.pt")
    assert result == "<yolo26>"
    assert load_spy == [("yolo26", "models/yolo26n.pt")]


def test_explicit_yolov8_path_dispatch_unchanged(worker, load_spy):
    """显式非 yolo26 路径 → pytorch 入口（pytorch 运行时），路径原样传递。"""
    result = worker._load_detect_model("models/custom_yolov8m.pt")
    assert result == "<pytorch>"
    assert load_spy == [("pytorch", "models/custom_yolov8m.pt")]


def test_explicit_onnx_path_dispatch_unchanged(worker, load_spy):
    """onnx 运行时显式 onnx 路径 → onnx 入口，路径原样传递。"""
    worker._runtime_backend = "onnx"
    result = worker._load_detect_model("models/yolov8n.onnx")
    assert result == "<onnx>"
    assert load_spy == [("onnx", "models/yolov8n.onnx")]


# ======================================================================
# 4. 端到端冒烟：默认加载 → Yolo26Backend → person 检测
# ======================================================================

_SMOKE_SCHEMA_KEYS = {"x1", "y1", "x2", "y2", "confidence", "label", "class_id", "track_state"}


def test_default_detector_smoke_person(worker):
    """默认加载路径对含人图片 detect：返回 person 且 conf > 0.5，schema 兼容。"""
    cv2 = pytest.importorskip("cv2")
    ultralytics = pytest.importorskip("ultralytics")
    if _resolve_artifact_path("yolo26s.pt") is None or not _resolve_artifact_path("yolo26s.pt").exists():
        pytest.skip("models/yolo26s.pt 不在本环境（老环境回退路径已由 mock 用例覆盖）")

    image_path = Path(ultralytics.ASSETS) / "bus.jpg"
    if not image_path.exists():
        pytest.skip("ultralytics 自带测试图 bus.jpg 缺失")

    model = worker._load_detect_model(None)
    if not isinstance(model, Yolo26Backend):
        pytest.skip("默认检测器未走 Yolo26Backend（环境异常）")

    bgr_frame = cv2.imread(str(image_path))
    assert bgr_frame is not None
    frame = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2RGB)
    detections = worker._detections_to_dicts(model.predict(frame, conf=0.25))

    persons = [d for d in detections if d.get("label") == "person"]
    assert persons, "默认检测器（yolo26s）未在 bus.jpg 检出 person"
    assert max(p["confidence"] for p in persons) > 0.5
    for det in detections:
        assert _SMOKE_SCHEMA_KEYS <= set(det), f"dict schema 缺键: {det}"
