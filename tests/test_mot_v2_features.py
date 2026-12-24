"""MOT V2 外观特征（P3 描述子 / OSNet ReID）与 GMC 相机运动模块测试。

不依赖 GPU / G:\\基准测试 的基础用例（合成张量/图像）无条件运行；
真实模型与 MOT17 数据相关用例经 skipif 条件跳过（docs §4 约定）。
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from benchmark import mot_v2_features as mf  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parent.parent

YOLO_MODEL = REPO_ROOT / "models" / "yolo26s.pt"
OSNET_MODEL = REPO_ROOT / "models" / "osnet_x0_25_256x128_msmt17.onnx"
MOT17_IMG_DIR = Path(r"G:\基准测试\MOTChallenge\MOT17\train\MOT17-02-FRCNN\img1")
MOT17_FRAME_50 = MOT17_IMG_DIR / "000050.jpg"
MOT17_FRAME_51 = MOT17_IMG_DIR / "000051.jpg"

HAS_YOLO = YOLO_MODEL.exists()
HAS_OSNET = OSNET_MODEL.exists()
HAS_MOT17 = MOT17_FRAME_50.exists() and MOT17_FRAME_51.exists()

requires_yolo = pytest.mark.skipif(not HAS_YOLO, reason="缺少 YOLO 模型 models/yolo26s.pt")
requires_osnet = pytest.mark.skipif(not HAS_OSNET, reason="缺少 OSNet 模型")
requires_mot17 = pytest.mark.skipif(
    not (HAS_MOT17 and HAS_YOLO), reason="缺少 MOT17 数据或 YOLO 模型"
)


def _iou_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """[N,4] x [M,4] -> [N,M] IoU（xyxy）。"""
    if a.size == 0 or b.size == 0:
        return np.zeros((a.shape[0], b.shape[0]), dtype=np.float32)
    lt = np.maximum(a[:, None, :2], b[None, :, :2])
    rb = np.minimum(a[:, None, 2:], b[None, :, 2:])
    wh = np.clip(rb - lt, 0.0, None)
    inter = wh[..., 0] * wh[..., 1]
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / np.maximum(area_a[:, None] + area_b[None, :] - inter, 1e-9)


# ---------------------------------------------------------------------------
# 双线性插值（纯合成，不依赖外部文件）
# ---------------------------------------------------------------------------


class TestBilinearSample:
    def test_exact_grid_points(self):
        import torch

        rng = np.random.default_rng(0)
        p3 = torch.from_numpy(rng.standard_normal((4, 5, 6)).astype(np.float32))
        xs, ys = np.meshgrid(np.arange(6), np.arange(5))
        pts = torch.from_numpy(
            np.stack([xs.reshape(-1), ys.reshape(-1)], axis=1).astype(np.float32)
        )
        out = mf.bilinear_sample_p3(p3, pts).numpy()
        expect = p3.permute(1, 2, 0).reshape(-1, 4).numpy()  # [H*W, C] 行序 (y,x)
        # pts 行序是 (x,y) 展平：x 变化最快，与 [H*W] 的 (y,x) 行序一致
        np.testing.assert_allclose(out, expect, rtol=1e-6, atol=1e-6)

    def test_halfway_midpoint(self):
        import torch

        # 单通道，两个相邻网格点值不同：中点应为均值
        p3 = torch.zeros((1, 3, 4), dtype=torch.float32)
        p3[0, 1, 1] = 2.0
        p3[0, 1, 2] = 4.0
        pts = torch.tensor([[1.5, 1.0]])  # (x=1.5, y=1) -> 均值 3
        out = mf.bilinear_sample_p3(p3, pts).numpy()
        np.testing.assert_allclose(out[0, 0], 3.0, rtol=1e-6, atol=1e-6)

    def test_out_of_bounds_clamped(self):
        import torch

        p3 = torch.arange(4 * 3 * 3, dtype=torch.float32).reshape(4, 3, 3)
        pts = torch.tensor([[-5.0, 100.0]])  # clamp 到 (0, H-1)
        out = mf.bilinear_sample_p3(p3, pts)
        assert torch.allclose(out[0], p3[:, 2, 0])


# ---------------------------------------------------------------------------
# 通道池化与 letterbox 网格映射（纯合成）
# ---------------------------------------------------------------------------


class TestPoolChannels:
    def test_down_divisible(self):
        import torch

        vec = torch.arange(8, dtype=torch.float32).reshape(1, 8)
        out = mf._pool_channels(vec, 2)
        np.testing.assert_allclose(out.numpy(), [[1.5, 5.5]], rtol=1e-6)  # 相邻平均：bins [0,4) [4,8)

    def test_down_non_divisible(self):
        import torch

        vec = torch.arange(7, dtype=torch.float32).reshape(1, 7)
        out = mf._pool_channels(vec, 3)
        assert out.shape == (1, 3)
        # bin 边界 [0,2) [2,4) [4,7)：均值 0.5, 2.5, 5.5
        np.testing.assert_allclose(out.numpy(), [[0.5, 2.5, 5.0]], rtol=1e-6)

    def test_upsample_linear(self):
        import torch

        vec = torch.tensor([[0.0, 10.0]])
        out = mf._pool_channels(vec, 3)
        # 端点对齐线性插值：0, 5, 10
        np.testing.assert_allclose(out.numpy(), [[0.0, 5.0, 10.0]], rtol=1e-6)


class TestGridTransform:
    def test_letterbox_padding_math(self):
        # 1920x1080 -> 640x640（MOT17 典型）：r=1/3，左右 pad 0，上下各 140
        gx_s, gx_o, gy_s, gy_o = mf.compute_grid_transform((1080, 1920), (640, 640))
        assert gx_s == pytest.approx(1.0 / 24.0, rel=1e-6)  # r/8
        assert gx_o == pytest.approx(0.0, abs=1e-6)
        assert gy_s == pytest.approx(1.0 / 24.0, rel=1e-6)
        assert gy_o == pytest.approx(140.0 / 8.0, abs=1e-6)  # dh/8
        # 原图左上 (0,0) -> 网格 (0, 17.5)；原图中心 (960,540) -> 网格 (40, 32.5)
        assert 0 * gx_s + gx_o == pytest.approx(0.0)
        assert 0 * gy_s + gy_o == pytest.approx(17.5)
        assert 960 * gx_s + gx_o == pytest.approx(40.0, abs=1e-4)
        assert 540 * gy_s + gy_o == pytest.approx(40.0, abs=1e-4)  # (540/3+140)/8=40

    def test_vertical_letterbox(self):
        # 竖图 1080x1920 -> 640x640：r=1/3，上下 pad 0，左右各 140
        gx_s, gx_o, gy_s, gy_o = mf.compute_grid_transform((1920, 1080), (640, 640))
        assert gx_o == pytest.approx(140.0 / 8.0, abs=1e-6)
        assert gy_o == pytest.approx(0.0, abs=1e-6)


# ---------------------------------------------------------------------------
# P3 描述子（合成特征图，验证维度/归一化/分组结构）
# ---------------------------------------------------------------------------


class TestP3DescriptorsSynthetic:
    def test_dims_and_l2(self):
        import torch

        rng = np.random.default_rng(1)
        p3 = torch.from_numpy(rng.standard_normal((128, 60, 80)).astype(np.float32))
        boxes = np.array([[10, 10, 40, 40], [0, 0, 79, 59], [70, 50, 79, 59]], dtype=np.float32)
        desc = mf.describe_boxes_grid(p3, boxes, p3_dim=64)
        assert desc.shape == (3, 64)
        assert desc.dtype == np.float32
        norms = np.linalg.norm(desc, axis=1)
        np.testing.assert_allclose(norms, 1.0, rtol=1e-5)

    def test_degenerate_box_zero_vector(self):
        import torch

        p3 = torch.ones((16, 10, 10), dtype=torch.float32)
        boxes = np.array([[3.0, 3.0, 3.0, 9.0], [1.0, 1.0, 8.0, 8.0]], dtype=np.float32)
        desc = mf.describe_boxes_grid(p3, boxes, p3_dim=8)
        assert desc.shape == (2, 8)
        assert np.all(desc[0] == 0.0)  # 零宽框 -> 零向量
        assert np.linalg.norm(desc[1]) == pytest.approx(1.0)

    def test_spatial_groups_not_mixed(self):
        """4 个空间分组严格保留：只改左上象限对应的特征区域，仅影响第 0 段。"""
        import torch

        c = 16
        p3 = torch.zeros((c, 20, 20), dtype=torch.float32)
        # 网格框 (2,2)-(14,14)：cx=8, cy=8, 半宽 6
        # 象限偏移 = w/4 = 3：左上 (5,5)、右上 (11,5)、左下 (5,11)、右下 (11,11)
        boxes = np.array([[2.0, 2.0, 14.0, 14.0]], dtype=np.float32)
        desc_base = mf.describe_boxes_grid(p3, boxes, p3_dim=8)
        assert np.all(desc_base[0] == 0.0)  # 全零特征 -> 零向量（归一化跳过）

        p3_tl = p3.clone()
        p3_tl[:, 4:7, 4:7] = 1.0  # 只覆盖左上象限采样点 (5,5) 的邻域
        desc_tl = mf.describe_boxes_grid(p3_tl, boxes, p3_dim=8)
        seg = 8 // 4
        assert np.all(desc_tl[0, :seg] != 0.0)  # 第 0 段（左上）非零
        assert np.all(desc_tl[0, seg:] == 0.0)  # 其余 3 段不受影响

    def test_p3_dim_validation(self):
        import torch

        p3 = torch.zeros((8, 4, 4), dtype=torch.float32)
        with pytest.raises(ValueError):
            mf.describe_boxes_grid(p3, np.zeros((1, 4), np.float32), p3_dim=6)
        with pytest.raises(ValueError):
            mf.P3FeatureExtractor(p3_dim=63)  # 构造前即校验，无需模型文件


# ---------------------------------------------------------------------------
# OSNet ReID（无模型 skipif）
# ---------------------------------------------------------------------------


class TestBatchedOSNetExtractor:
    def _make(self):
        return mf.BatchedOSNetExtractor(model_path=OSNET_MODEL, batch_size=8)

    def test_empty_input(self):
        extractor = self._make()
        frame = np.zeros((100, 200, 3), dtype=np.uint8)
        out = extractor.extract(frame, np.zeros((0, 4), dtype=np.float32))
        assert out.shape == (0, 512)
        assert out.dtype == np.float32

    def test_shape_and_norms(self):
        extractor = self._make()
        rng = np.random.default_rng(2)
        frame = rng.integers(0, 256, size=(240, 320, 3), dtype=np.uint8)
        boxes = np.array(
            [[10, 20, 60, 150], [100, 30, 160, 200], [0, 0, 1, 1], [-50, -50, -40, -40]],
            dtype=np.float32,
        )
        out = extractor.extract(frame, boxes)
        assert out.shape == (4, 512)
        norms = np.linalg.norm(out, axis=1)
        np.testing.assert_allclose(norms[:2], 1.0, rtol=1e-5)  # 有效框 L2=1
        assert norms[2] == pytest.approx(0.0)  # 1x1 退化框 -> 零向量
        assert norms[3] == pytest.approx(0.0)  # 完全出界 -> 裁剪后退化 -> 零向量

    def test_batched_fallback_flag(self):
        extractor = self._make()
        frame = np.zeros((240, 320, 3), dtype=np.uint8)
        boxes = np.tile(np.array([[10.0, 20.0, 60.0, 150.0]]), (3, 1))
        extractor.extract(frame, boxes)  # 触发一次批量尝试
        # 本机 osnet onnx 输入 batch 维固定为 1，回退后标志位应记录该事实
        assert extractor.batched_runtime is False

    def test_cpu_threads_session_options_and_validation(self, monkeypatch):
        """cpu_threads 默认取进程亲和核数并写入 ORT SessionOptions；非正数拒绝。"""
        from types import SimpleNamespace
        ort = pytest.importorskip("onnxruntime")
        captured = []

        class _FakeSession:
            def __init__(self, model_path, sess_options=None, providers=None):
                captured.append((model_path, sess_options, list(providers or [])))

            def get_inputs(self):
                return [SimpleNamespace(name="input")]

            def get_outputs(self):
                return [SimpleNamespace(shape=[None, 512])]

        monkeypatch.setattr(ort, "InferenceSession", _FakeSession)
        monkeypatch.setattr(mf, "available_cpu_count", lambda: 3)

        ext_auto = mf.BatchedOSNetExtractor(model_path="dummy.onnx", providers=["CPUExecutionProvider"])
        assert ext_auto.cpu_threads == 3
        assert captured[-1][1] is not None
        assert captured[-1][1].intra_op_num_threads == 3
        assert captured[-1][1].inter_op_num_threads == 1

        ext_explicit = mf.BatchedOSNetExtractor(
            model_path="dummy.onnx", providers=["CPUExecutionProvider"], cpu_threads=5
        )
        assert ext_explicit.cpu_threads == 5
        assert captured[-1][1].intra_op_num_threads == 5

        with pytest.raises(ValueError, match="cpu_threads"):
            mf.BatchedOSNetExtractor(model_path="dummy.onnx", cpu_threads=0)
        with pytest.raises(ValueError, match="cpu_threads"):
            mf.BatchedOSNetExtractor(model_path="dummy.onnx", cpu_threads=-2)

    def test_available_cpu_count_positive_and_affinity_aware(self):
        import os
        n = mf.available_cpu_count()
        assert isinstance(n, int) and n >= 1
        assert n <= (os.cpu_count() or n)


# ---------------------------------------------------------------------------
# GMC（纯合成几何平移，锁定方向符号）
# ---------------------------------------------------------------------------


def _dot_pattern(rng: np.ndarray, h: int, w: int) -> np.ndarray:
    img = np.full((h, w), 40, dtype=np.uint8)
    for _ in range(300):
        x = int(rng.integers(5, w - 5))
        y = int(rng.integers(5, h - 5))
        cv2_circle = img[max(0, y - 1) : y + 2, max(0, x - 1) : x + 2]
        cv2_circle[:] = 220
    return img


class TestGMC:
    def test_translation_direction_and_scale_back(self, tmp_path):
        """内容整体右移 dx：prev 点 p 在 curr 位于 p+dx，M 必须满足 M@p ≈ p+dx。

        方向锁定（跟踪器消费方向）：gmc 把**上一帧观测位置**映射到**当前帧
        预测位置**——把上一帧 track box 用 M 变换后即得当前帧应处位置。
        """
        import cv2

        rng = np.random.default_rng(3)
        h, w = 240, 320
        base = _dot_pattern(rng, h, w)

        dx_per_frame, n_frames = 6, 5
        paths = []
        for t in range(n_frames):
            shifted = np.full_like(base, 40)
            shift = dx_per_frame * t
            shifted[:, shift:] = base[:, : w - shift]
            p = tmp_path / f"gm_{t:03d}.png"
            cv2.imwrite(str(p), shifted)
            paths.append(p)

        gmc = mf.compute_sequence_gmc(paths, max_width=320, min_motion_px=0.1)
        assert gmc.shape == (n_frames, 2, 3)
        np.testing.assert_allclose(gmc[0], np.eye(2, 3, dtype=np.float32), atol=1e-7)
        for t in range(1, n_frames):
            m = gmc[t]
            # 平移列 ≈ +dx（原图尺度，max_width=320 未缩放）
            assert m[0, 2] == pytest.approx(dx_per_frame, abs=1.5), f"t={t} tx={m[0,2]}"
            assert m[1, 2] == pytest.approx(0.0, abs=1.5)
            # 采样点映射验证：静态世界点 p_prev -> p_prev + dx
            probe = np.array([[50.0, 80.0], [200.0, 150.0]])
            moved = m[:, :2] @ probe.T + m[:, 2:]
            expect = probe.T + np.array([[dx_per_frame], [0.0]])
            np.testing.assert_allclose(moved, expect, atol=2.0)

    def test_scale_back_math(self, tmp_path):
        """验证小图->原图的平移换算：t_orig = t_small / s（线性部分不变）。"""
        import cv2

        rng = np.random.default_rng(4)
        h, w = 240, 320
        base = _dot_pattern(rng, h, w)
        s = 0.5  # 原图 320 宽 -> 小图 160 宽
        small = cv2.resize(base, (int(w * s), int(h * s)))
        dx_small = 4  # 小图上的位移
        shifted = np.full_like(small, 40)
        shifted[:, dx_small:] = small[:, : small.shape[1] - dx_small]
        m = mf.compute_gmc_matrix(small, shifted, scale_back=1.0 / s)
        # 原图尺度位移应为 dx_small / s = 8
        assert m[0, 2] == pytest.approx(dx_small / s, abs=1.5)
        assert m[1, 2] == pytest.approx(0.0, abs=1.5)
        # 线性部分保持刚体（无额外缩放/旋转）
        np.testing.assert_allclose(m[:, :2], np.eye(2, dtype=np.float32), atol=0.05)

    def test_static_frames_identity(self, tmp_path):
        """完全静止序列：min_motion_px 门控应输出单位阵（防抖注入）。"""
        import cv2

        rng = np.random.default_rng(5)
        base = _dot_pattern(rng, 200, 200)
        paths = []
        for t in range(3):
            p = tmp_path / f"s_{t}.png"
            cv2.imwrite(str(p), base)
            paths.append(p)
        gmc = mf.compute_sequence_gmc(paths, max_width=200, min_motion_px=0.5)
        for t in range(3):
            np.testing.assert_allclose(gmc[t], np.eye(2, 3, dtype=np.float32), atol=1e-6)

    def test_tiny_textured_free_frames_identity(self, tmp_path):
        """无纹理帧（角点不足）应安全回退单位阵，不抛异常。"""
        import cv2

        blank = np.zeros((120, 160), dtype=np.uint8)
        paths = []
        for t in range(2):
            p = tmp_path / f"b_{t}.png"
            cv2.imwrite(str(p), blank)
            paths.append(p)
        gmc = mf.compute_sequence_gmc(paths, max_width=160)
        assert gmc.shape == (2, 2, 3)
        np.testing.assert_allclose(gmc[1], np.eye(2, 3, dtype=np.float32), atol=1e-6)


# ---------------------------------------------------------------------------
# 真实 MOT17 数据 + YOLO（skipif 保护；验证 letterbox 映射端到端正确性）
# ---------------------------------------------------------------------------


def _load_mot17_pair():
    return mf.read_frame_bgr(MOT17_FRAME_50), mf.read_frame_bgr(MOT17_FRAME_51)


@requires_mot17
class TestP3RealData:
    def test_cross_frame_discrimination(self):
        """相邻两帧 YOLO 框 IoU 最近邻关联：同目标跨帧余弦相似度均值须显著
        高于异目标对（差距 > 0.1）。若差距 <=0 说明 letterbox 坐标映射错误。"""
        extractor = mf.P3FeatureExtractor(model_path=YOLO_MODEL, device="auto")
        frame_a, frame_b = _load_mot17_pair()
        boxes_a, conf_a, feat_a = extractor.predict_and_extract(frame_a)
        boxes_b, conf_b, feat_b = extractor.predict_and_extract(frame_b)

        assert boxes_a.shape[0] > 0 and boxes_b.shape[0] > 0
        np.testing.assert_allclose(
            np.linalg.norm(feat_a, axis=1), 1.0, rtol=1e-4
        )
        assert feat_a.shape[1] == 64

        iou = _iou_matrix(boxes_a, boxes_b)
        pairs = []
        used_b: set[int] = set()
        for i in range(iou.shape[0]):
            j = int(np.argmax(iou[i]))
            if iou[i, j] >= 0.3 and j not in used_b:
                pairs.append((i, j))
                used_b.add(j)
        assert len(pairs) >= 5, f"可关联目标对过少: {len(pairs)}"

        same = np.array(
            [float(feat_a[i] @ feat_b[j]) / (np.linalg.norm(feat_a[i]) * np.linalg.norm(feat_b[j])) for i, j in pairs]
        )
        cross = np.array(
            [
                float(feat_a[i] @ feat_b[j])
                for i in range(feat_a.shape[0])
                for j in range(feat_b.shape[0])
                if (i, j) not in pairs
            ]
        )
        same_mean, cross_mean = float(same.mean()), float(cross.mean())
        print(
            f"\n[P3 区分度] 同目标 cos={same_mean:.4f} (n={len(same)}) "
            f"异目标 cos={cross_mean:.4f} (n={len(cross)}) gap={same_mean - cross_mean:.4f}"
        )
        assert same_mean > cross_mean + 0.1, (
            f"P3 描述子区分度不足（gap={same_mean - cross_mean:.4f}），"
            "疑似 letterbox 坐标映射错误"
        )

    def test_predict_and_extract_smoke_fps(self):
        extractor = mf.P3FeatureExtractor(model_path=YOLO_MODEL, device="auto")
        frame = _load_mot17_pair()[0]
        t0 = time.perf_counter()
        xyxy, conf, feat = extractor.predict_and_extract(frame)
        dt = time.perf_counter() - t0
        print(
            f"\n[P3 smoke] N={xyxy.shape[0]} imgsz={extractor.imgsz} "
            f"device={extractor.device} 单次 {dt*1000:.1f}ms (~{1.0/dt:.1f} FPS)"
        )
        assert xyxy.shape[0] > 0
        assert xyxy.shape[1] == 4 and conf.shape[0] == xyxy.shape[0]
        assert feat.shape == (xyxy.shape[0], 64)
        # 框已裁剪到图内
        assert xyxy[:, 0::2].min() >= 0 and xyxy[:, 0::2].max() <= frame.shape[1]
        assert xyxy[:, 1::2].min() >= 0 and xyxy[:, 1::2].max() <= frame.shape[0]

    def test_extract_frame_features_matches_predict_path(self):
        """extract_frame_features（raw forward 路径）与 predict_and_extract 的
        描述子在高置信共享框上应高度一致（验证两条预处理/映射路径等价）。"""
        extractor = mf.P3FeatureExtractor(model_path=YOLO_MODEL, device="auto")
        frame = _load_mot17_pair()[0]
        xyxy, conf, feat_pred = extractor.predict_and_extract(frame)
        feat_direct = extractor.extract_frame_features(frame, xyxy)
        assert feat_direct.shape == feat_pred.shape
        # 同一前向应产生几乎相同的描述子（NMS 不影响共享 forward）
        cos = np.sum(feat_pred * feat_direct, axis=1) / (
            np.linalg.norm(feat_pred, axis=1) * np.linalg.norm(feat_direct, axis=1) + 1e-9
        )
        print(f"\n[P3 路径一致性] 两路径描述子 cos 中位数={float(np.median(cos)):.4f}")
        assert float(np.median(cos)) > 0.95
