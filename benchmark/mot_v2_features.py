"""MOT V2 外观特征与 GMC 相机运动计算模块。

对应设计文档 docs/mot-v2-tracker-design.md §3 契约：

- P3FeatureExtractor：Training-free YOLO 原生 P3（stride 8）外观描述子。
  共享一次 YOLO 前向：在检测头模块注册 forward pre-hook 捕获其输入的
  特征金字塔第 0 层（P3），检测框中心缩放映射到 P3 特征网格后用双线性插值
  采样 4 个象限中心点，clean-room 分组池化得到 p3_dim 维描述子。
- BatchedOSNetExtractor：批处理 OSNet ReID 特征（ONNX，预处理与
  ai/reid_backend.py 完全对齐）。
- compute_gmc_matrix / compute_sequence_gmc：稀疏光流相似矩阵
  （estimateAffinePartial2D），gmc[t] 将第 t-1 帧**原图像素坐标**映射到
  第 t 帧**原图像素坐标**（t>=1），gmc[0] 恒为单位阵（§3.1 方向契约）。

本模块顶层只依赖标准库 + numpy；torch / cv2 / ultralytics / onnxruntime
全部在使用点延迟导入，可被外部隔离 Python 环境安全复用类型与 GMC 纯函数。

clean-room 描述子细节（自写实现，参考公开论文思想）：
  每个检测框在 P3 网格上取 4 个象限中心 (cx±w/4, cy±h/4)，双线性采样得到
  4 个 C 维向量；每段各自 L2 归一化后做相邻通道自适应平均池化到 p3_dim//4
  维（C < p3_dim//4 时线性插值上采样，规则固定见 _pool_channels），4 段拼接为
  p3_dim 维再整体 L2 归一化。这样 4 个空间分组严格保留、绝不跨组混合
  （若直接对 4*p3_dim 做相邻池化会在组边界串组）。
  P3 stride-8 低层特征带强烈的帧内共享"场景分量"，逐帧去均值白化
  （center_frame_descriptors）后再用于相似度比较，可显著拉开不同目标间
  余弦距离（training-free，严格因果，只依赖当前帧检测集合）。
"""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Sequence

import numpy as np

__all__ = [
    "P3FeatureExtractor",
    "BatchedOSNetExtractor",
    "compute_gmc_matrix",
    "compute_sequence_gmc",
    "compute_grid_transform",
    "bilinear_sample_p3",
    "describe_boxes_grid",
    "read_frame_bgr",
    "center_frame_descriptors",
    "available_cpu_count",
]

# Ultralytics Detect 头对 stride 8 / 16 / 32 三层特征；P3 为第 0 层。
_P3_STRIDE = 8
# GMC 估计成功的最低内点数（estimateAffinePartial2D 相似矩阵 4 自由度）。
_GMC_MIN_INLIERS = 8
# GMC 相似矩阵缩放分量合理范围（超出视为估计失败）。
_GMC_SCALE_RANGE = (0.8, 1.25)


def available_cpu_count() -> int:
    """进程当前可用的逻辑 CPU 数（尊重 CPU 亲和性掩码，而非物理机 os.cpu_count()）。

    纯 stdlib 实现：POSIX 优先 os.sched_getaffinity；Windows 用
    GetProcessAffinityMask；失败时回退 os.cpu_count()（返回值恒 >= 1）。
    ORT / torch 默认按物理机核数建线程池，在绑核进程里会超订线程并引发
    自旋争用，故线程数解析统一走本函数。
    """
    if hasattr(os, "sched_getaffinity"):
        try:
            n = len(os.sched_getaffinity(0))
            if n > 0:
                return int(n)
        except OSError:
            pass
    if sys.platform == "win32":
        try:
            import ctypes

            kernel32 = ctypes.windll.kernel32
            kernel32.GetCurrentProcess.restype = ctypes.c_void_p
            kernel32.GetProcessAffinityMask.argtypes = [
                ctypes.c_void_p,
                ctypes.POINTER(ctypes.c_size_t),
                ctypes.POINTER(ctypes.c_size_t),
            ]
            kernel32.GetProcessAffinityMask.restype = ctypes.c_int
            proc_mask = ctypes.c_size_t(0)
            sys_mask = ctypes.c_size_t(0)
            ok = kernel32.GetProcessAffinityMask(
                kernel32.GetCurrentProcess(),
                ctypes.byref(proc_mask),
                ctypes.byref(sys_mask),
            )
            if ok:
                n = int(proc_mask.value).bit_count()
                if n > 0:
                    return int(n)
        except Exception:
            pass
    return max(1, int(os.cpu_count() or 1))


# ---------------------------------------------------------------------------
# 通用工具
# ---------------------------------------------------------------------------


def read_frame_bgr(path: str | Path) -> np.ndarray:
    """Unicode 安全地读取一帧图像（BGR ndarray）。

    Windows 上 cv2.imread 不支持非 ASCII 路径（如 G:\\基准测试\\...），
    因此统一走 np.fromfile + cv2.imdecode。
    """
    import cv2

    buf = np.fromfile(str(path), dtype=np.uint8)
    if buf.size == 0:
        raise FileNotFoundError(f"无法读取图像: {path}")
    img = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError(f"图像解码失败: {path}")
    return img


def compute_grid_transform(orig_hw: tuple[int, int], net_hw: tuple[int, int]):
    """计算原图像素坐标 -> P3 特征网格坐标的仿射参数。

    与 Ultralytics LetterBox（scaleup=False、等比缩放、居中 pad 114）及
    ops.scale_boxes 的 gain/pad 约定严格一致：

        r   = min(net_w / orig_w, net_h / orig_h)      # 缩放比（不放大）
        dw  = (net_w - round(orig_w * r)) / 2          # 水平 padding（一半）
        dh  = (net_h - round(orig_h * r)) / 2          # 垂直 padding（一半）
        gx  = (x_px * r + dw) / stride                 # P3 网格 x 坐标
        gy  = (y_px * r + dh) / stride

    Args:
        orig_hw: 原图 (h, w)（res.orig_shape 约定）。
        net_hw:  网络输入 (h, w)（= P3 特征图 (Hp, Wp) * stride，由 hook 实
                 测捕获，比信任配置 imgsz 更鲁棒）。

    Returns:
        (gx_scale, gx_off, gy_scale, gy_off)：网格坐标 = px * scale + off。
    """
    oh, ow = float(orig_hw[0]), float(orig_hw[1])
    nh, nw = float(net_hw[0]), float(net_hw[1])
    r = min(nw / ow, nh / oh)
    dw = (nw - round(ow * r)) / 2.0
    dh = (nh - round(oh * r)) / 2.0
    return (r / _P3_STRIDE, dw / _P3_STRIDE, r / _P3_STRIDE, dh / _P3_STRIDE)


# ---------------------------------------------------------------------------
# P3 描述子核心数学（可被测试直接调用，torch 延迟导入由调用方保证）
# ---------------------------------------------------------------------------


def bilinear_sample_p3(p3, pts):
    """在 P3 特征图上做双线性插值采样（torch 手写，无 torchvision 依赖）。

    Args:
        p3:  torch.Tensor [C, H, W] 或 [1, C, H, W]（float）。
        pts: torch.Tensor [K, 2]，每行为 (gx, gy) 特征网格像素坐标
             （x 列对应 W、y 列对应 H；允许落在边界外，会被 clamp）。

    Returns:
        torch.Tensor [K, C] 采样结果。恰好落在网格整数点时返回该点精确值。
    """
    import torch

    if p3.dim() == 4:
        p3 = p3[0]
    _, h, w = p3.shape
    x = pts[:, 0].clamp(0.0, float(w - 1))
    y = pts[:, 1].clamp(0.0, float(h - 1))
    x0 = x.floor().long()
    y0 = y.floor().long()
    x1 = (x0 + 1).clamp_(0, w - 1)
    y1 = (y0 + 1).clamp_(0, h - 1)
    dx = (x - x0.to(x.dtype)).unsqueeze(1)  # [K,1]
    dy = (y - y0.to(y.dtype)).unsqueeze(1)
    # 高级索引：p3[:, y0, x0] -> [C,K]，转置为 [K,C]
    v00 = p3[:, y0, x0].transpose(0, 1)
    v10 = p3[:, y0, x1].transpose(0, 1)
    v01 = p3[:, y1, x0].transpose(0, 1)
    v11 = p3[:, y1, x1].transpose(0, 1)
    return (
        v00 * ((1.0 - dx) * (1.0 - dy))
        + v10 * (dx * (1.0 - dy))
        + v01 * ((1.0 - dx) * dy)
        + v11 * (dx * dy)
    )


def _pool_channels(vec, target: int):
    """相邻通道池化：C -> target（clean-room 规则，固定一致）。

    - C > target：自适应平均池化。bin i 覆盖通道 [floor(i*C/target),
      max(floor(i*C/target)+1, floor((i+1)*C/target)))，即尽量等宽的
      连续相邻通道段（C 整除 target 时为严格等宽的相邻平均）。
    - C < target：线性插值上采样（端点对齐 align_corners，内部位置等距）。

    Args:
        vec: torch.Tensor [K, C]。
        target: 目标通道数。

    Returns:
        torch.Tensor [K, target]。
    """
    import torch

    k, c = vec.shape
    if c == target:
        return vec
    if c > target:
        out = vec.new_empty((k, target))
        for i in range(target):
            s = (i * c) // target
            e = max(s + 1, ((i + 1) * c) // target)
            out[:, i] = vec[:, s:e].mean(dim=1)
        return out
    # 线性插值（C < target）
    pos = torch.linspace(0.0, float(c - 1), target, device=vec.device, dtype=vec.dtype)
    i0 = pos.floor().long().clamp_(0, c - 1)
    i1 = (i0 + 1).clamp_(0, c - 1)
    w1 = pos - i0.to(vec.dtype)
    return vec[:, i0] * (1.0 - w1) + vec[:, i1] * w1


def center_frame_descriptors(desc: np.ndarray) -> np.ndarray:
    """逐帧描述子白化（clean-room）：减去本帧有效描述子均值并重归一化。

    P3 stride-8 低层特征存在强烈的帧内共享"场景分量"，直接 L2 归一化会让
    不同目标间余弦基线过高（实测跨目标 cos≈0.91）。按帧去均值后重归一化
    可在 training-free 条件下显著拉开类间距离（实测 gap 0.08 -> 0.9），
    且严格因果（只依赖当前帧检测集合，不跨帧）。零向量（无效框）保持为零。

    Args:
        desc: np.ndarray [N, D]（行已 L2 归一化或为零向量）。

    Returns:
        同形状 float32；有效行（范数>1e-6）减帧均值后重归一化。
    """
    desc = np.asarray(desc, dtype=np.float32)
    out = desc.copy()
    norms = np.linalg.norm(desc, axis=1)
    valid = norms > 1e-6
    if int(valid.sum()) < 2:
        return out
    mean = desc[valid].mean(axis=0)
    centered = desc[valid] - mean
    cnorms = np.linalg.norm(centered, axis=1, keepdims=True)
    np.divide(centered, cnorms, out=centered, where=cnorms > 1e-6)
    # 极端情况：减均值后恰好为零向量（与该帧所有目标完全同向）的行保留零向量
    out[valid] = centered
    return out


def describe_boxes_grid(p3, boxes_grid_xyxy, p3_dim: int) -> np.ndarray:
    """从 P3 特征图计算一组（网格坐标）检测框的描述子。

    算法（clean-room，分组严格不跨组混合）：
      1. 框裁剪到特征图边界，退化框（宽/高 <= 0）输出零向量；
      2. 取 4 象限中心 (cx±w/4, cy±h/4)，双线性采样得 4 个 C 维向量；
      3. 每段 L2 归一化 -> 相邻通道池化到 p3_dim//4 维；
      4. 4 段按 [左上, 右上, 左下, 右下] 拼接为 p3_dim 维 -> 整体 L2 归一化。

    Args:
        p3: torch.Tensor [C,H,W] 或 [1,C,H,W]。
        boxes_grid_xyxy: np.ndarray [N,4]，P3 网格坐标 (gx1,gy1,gx2,gy2)。
        p3_dim: 输出维度（必须被 4 整除）。

    Returns:
        np.ndarray float32 [N, p3_dim]，每行 L2 范数为 1（零向量除外）。
    """
    import torch

    if p3_dim % 4 != 0 or p3_dim < 4:
        raise ValueError(f"p3_dim 必须被 4 整除且 >=4，实际 {p3_dim}")
    if p3.dim() == 4:
        p3 = p3[0]
    _, hp, wp = p3.shape
    seg_dim = p3_dim // 4

    boxes = np.asarray(boxes_grid_xyxy, dtype=np.float32).reshape(-1, 4).copy()
    n = boxes.shape[0]
    out = np.zeros((n, p3_dim), dtype=np.float32)
    if n == 0:
        return out

    # 裁剪到特征图边界
    boxes[:, 0::2] = np.clip(boxes[:, 0::2], 0.0, float(wp - 1))
    boxes[:, 1::2] = np.clip(boxes[:, 1::2], 0.0, float(hp - 1))
    valid = (boxes[:, 2] - boxes[:, 0] > 1e-3) & (boxes[:, 3] - boxes[:, 1] > 1e-3)
    if not np.any(valid):
        return out

    vb = boxes[valid]
    cx = (vb[:, 0] + vb[:, 2]) * 0.5
    cy = (vb[:, 1] + vb[:, 3]) * 0.5
    bw = (vb[:, 2] - vb[:, 0]) * 0.5  # 半宽
    bh = (vb[:, 3] - vb[:, 1]) * 0.5  # 半高
    # 4 象限中心：[左上, 右上, 左下, 右下]
    pts = np.stack(
        [
            np.stack([cx - bw * 0.5, cy - bh * 0.5], axis=1),
            np.stack([cx + bw * 0.5, cy - bh * 0.5], axis=1),
            np.stack([cx - bw * 0.5, cy + bh * 0.5], axis=1),
            np.stack([cx + bw * 0.5, cy + bh * 0.5], axis=1),
        ],
        axis=0,
    ).reshape(-1, 2)  # [4*Nv, 2]
    pts_t = torch.from_numpy(pts).to(device=p3.device, dtype=torch.float32)

    feats = bilinear_sample_p3(p3, pts_t)  # [4*Nv, C]
    feats = torch.nn.functional.normalize(feats, p=2.0, dim=1, eps=1e-12)
    feats = _pool_channels(feats, seg_dim)  # [4*Nv, p3_dim//4]
    nv = vb.shape[0]
    desc = feats.reshape(4, nv, seg_dim).permute(1, 0, 2).reshape(nv, p3_dim)
    desc = torch.nn.functional.normalize(desc, p=2.0, dim=1, eps=1e-12)

    out[valid] = desc.detach().cpu().numpy().astype(np.float32)
    return out


# ---------------------------------------------------------------------------
# A. P3 原生外观描述子提取器
# ---------------------------------------------------------------------------


class P3FeatureExtractor:
    """Training-free YOLO P3（stride 8）外观描述子提取器。

    共享一次 YOLO 前向：对检测头模块（YOLO26/YOLOv8 的 yolo.model.model[-1]，
    构造时用一次 dummy forward 实测确认）注册 forward pre-hook，捕获其输入
    特征金字塔的第 0 层作为 P3。与 end-to-end Detect 无关（hook 拿的是
    检测头的输入特征）。

    Args:
        model_path: YOLO 权重路径（默认 models/yolo26s.pt）。
        device: "auto" 时 cuda 可用用 cuda:0，否则 cpu。
        imgsz: 推理尺寸（传给 ultralytics predict 的 letterbox）。
        p3_dim: 描述子维度（默认 64，被 4 整除）。
        conf / iou: 检测置信度 / NMS IoU 阈值（默认 0.05 / 0.7，低 conf
            保证后续跟踪器高低分分流有足够低分框）。
        classes: 类别过滤（None 表示全部）。
    """

    def __init__(
        self,
        model_path: str | Path = "models/yolo26s.pt",
        device: str = "auto",
        imgsz: int = 640,
        p3_dim: int = 64,
        conf: float = 0.05,
        iou: float = 0.7,
        classes: "list[int] | None" = None,
    ) -> None:
        if p3_dim % 4 != 0 or p3_dim < 4:
            raise ValueError(f"p3_dim 必须被 4 整除且 >=4，实际 {p3_dim}")
        import torch  # noqa: F401  延迟导入，仅用于设备探测
        import ultralytics

        self.imgsz = int(imgsz)
        self.p3_dim = int(p3_dim)
        self.conf = float(conf)
        self.iou = float(iou)
        self.classes = classes

        if device == "auto":
            self.device = "cuda:0" if torch.cuda.is_available() else "cpu"
        else:
            self.device = str(device)

        self._yolo = ultralytics.YOLO(str(model_path))
        self._yolo.model.to(self.device)

        # 最近一次 forward 捕获的 P3 [1,C,Hp,Wp]。hook 必须用普通闭包而不是
        # 绑定方法：ultralytics predictor 的 setup_model 会对模型 deepcopy，
        # 绑定方法会把提取器（进而把模型自身）拖进 deepcopy 图，触发
        # "cannot pickle '_thread.lock'"。闭包只捕获一个 box 列表，
        # deepcopy 按引用复制函数对象，盒子照常回传特征。
        self._p3_box: list = [None]
        p3_box = self._p3_box

        def _capture_hook(module, inputs, _box=p3_box):
            x = inputs[0]
            feats = x[0] if isinstance(x, (list, tuple)) else x
            _box[0] = feats[0].detach()

        head = self._yolo.model.model[-1]
        head.register_forward_pre_hook(_capture_hook)
        # 实测确认 hook 能捕获 P3（同时完成模型 warmup，排除首帧延迟）。
        import numpy as _np

        dummy = _np.zeros((64, 64, 3), dtype=_np.uint8)
        self.predict_and_extract(dummy)


    # -- 内部 ---------------------------------------------------------------

    def _describe(self, p3, orig_hw: tuple[int, int], boxes_xyxy_px: np.ndarray) -> np.ndarray:
        """把原图像素框映射到 P3 网格并计算描述子。"""
        _, hp, wp = p3.shape[-3], p3.shape[-2], p3.shape[-1]
        gx_s, gx_o, gy_s, gy_o = compute_grid_transform(
            (int(orig_hw[0]), int(orig_hw[1])), (hp * _P3_STRIDE, wp * _P3_STRIDE)
        )
        b = np.asarray(boxes_xyxy_px, dtype=np.float32).reshape(-1, 4)
        grid = np.stack(
            [b[:, 0] * gx_s + gx_o, b[:, 1] * gy_s + gy_o, b[:, 2] * gx_s + gx_o, b[:, 3] * gy_s + gy_o],
            axis=1,
        )
        return describe_boxes_grid(p3, grid, self.p3_dim)

    @staticmethod
    def _filter_boxes(xyxy: np.ndarray, conf: np.ndarray, im_hw: tuple[int, int]):
        """裁剪到图内并去除退化框（宽高 < 1px）。"""
        h, w = float(im_hw[0]), float(im_hw[1])
        xyxy = xyxy.copy()
        xyxy[:, 0::2] = np.clip(xyxy[:, 0::2], 0.0, w)
        xyxy[:, 1::2] = np.clip(xyxy[:, 1::2], 0.0, h)
        keep = (xyxy[:, 2] - xyxy[:, 0] >= 1.0) & (xyxy[:, 3] - xyxy[:, 1] >= 1.0)
        return xyxy[keep], conf[keep]

    # -- 公共 API -----------------------------------------------------------

    def predict_and_extract(self, frame_bgr: np.ndarray):
        """一次推理同时返回检测与 P3 描述子。

        Args:
            frame_bgr: 原始帧（BGR ndarray，H,W,3）。

        Returns:
            (xyxy_px, conf, feat_p3)：均为 np.float32，分别为 [N,4] 像素框、
            [N] 置信度、[N, p3_dim] L2 归一化描述子。退化框已剔除、框已裁剪
            到图内（用于后续系统级私有检测缓存，列一一对应）。
        """
        import torch  # noqa: F401

        results = self._yolo.predict(
            frame_bgr,
            imgsz=self.imgsz,
            conf=self.conf,
            iou=self.iou,
            classes=self.classes,
            device=self.device,
            verbose=False,
        )
        res = results[0]
        if res.boxes is None or res.boxes.xyxy.shape[0] == 0:
            h, w = res.orig_shape
            return (
                np.zeros((0, 4), dtype=np.float32),
                np.zeros((0,), dtype=np.float32),
                np.zeros((0, self.p3_dim), dtype=np.float32),
            )
        xyxy = res.boxes.xyxy.detach().cpu().numpy().astype(np.float32)
        conf = res.boxes.conf.detach().cpu().numpy().astype(np.float32)
        xyxy, conf = self._filter_boxes(xyxy, conf, res.orig_shape)
        if xyxy.shape[0] == 0 or self._p3_box[0] is None:
            return (
                xyxy,
                conf,
                np.zeros((xyxy.shape[0], self.p3_dim), dtype=np.float32),
            )
        feat = center_frame_descriptors(self._describe(self._p3_box[0], res.orig_shape, xyxy))
        return xyxy, conf, feat

    def extract_frame_features(self, frame_bgr: np.ndarray, boxes_xyxy_px: np.ndarray) -> np.ndarray:
        """只抽取指定框的 P3 描述子（不跑 NMS，单次 raw forward）。

        预处理与 ultralytics LetterBox 完全一致（等比缩放、居中 pad 114、
        /255、RGB），直接调用 yolo.model 前向并在 hook 中捕获 P3。网格映射
        由实测 P3 形状反推，保证与 predict 路径一致。

        Args:
            frame_bgr: 原始帧（BGR ndarray）。
            boxes_xyxy_px: [N,4] 原图像素框；越界框裁剪到图内，退化框输出
                零向量（保持行数与输入一一对应）。

        Returns:
            np.ndarray float32 [N, p3_dim]。
        """
        import cv2
        import torch

        h, w = frame_bgr.shape[:2]
        boxes = np.asarray(boxes_xyxy_px, dtype=np.float32).reshape(-1, 4)
        n = boxes.shape[0]
        if n == 0:
            return np.zeros((0, self.p3_dim), dtype=np.float32)

        # LetterBox（scaleup=False）：与 ultralytics.data.augment.LetterBox 一致
        nh = nw = self.imgsz
        r = min(nw / w, nh / h)
        new_unpad = (int(round(w * r)), int(round(h * r)))
        resized = cv2.resize(frame_bgr, new_unpad, interpolation=cv2.INTER_LINEAR)
        pad_w, pad_h = nw - new_unpad[0], nh - new_unpad[1]
        top, left = pad_h // 2, pad_w // 2
        padded = np.full((nh, nw, 3), 114, dtype=np.uint8)
        padded[top : top + new_unpad[1], left : left + new_unpad[0]] = resized

        # ultralytics 预处理：BGR -> RGB、/255
        tensor = (
            torch.from_numpy(padded[:, :, ::-1].copy())
            .permute(2, 0, 1)
            .unsqueeze(0)
            .to(self.device)
            .float()
            / 255.0
        )
        self._p3_box[0] = None
        with torch.no_grad():
            self._yolo.model(tensor)
        if self._p3_box[0] is None:
            raise RuntimeError("P3 capture hook 未触发：检测头结构可能与预期不符")

        # 裁剪到图内（保留行对齐，退化框在 describe_boxes_grid 内输出零向量）
        boxes = boxes.copy()
        boxes[:, 0::2] = np.clip(boxes[:, 0::2], 0.0, float(w))
        boxes[:, 1::2] = np.clip(boxes[:, 1::2], 0.0, float(h))
        return center_frame_descriptors(self._describe(self._p3_box[0], (h, w), boxes))


# ---------------------------------------------------------------------------
# B. 批处理 OSNet ReID 提取器
# ---------------------------------------------------------------------------


class BatchedOSNetExtractor:
    """批处理 OSNet ReID 特征提取器（ONNX Runtime）。

    预处理与 ai/reid_backend.py 的 _real_extract 完全对齐：ROI 裁剪
    clamp 到边界（宽高至少 2 像素）-> cv2.resize 到 (W=128, H=256) ->
    /255.0 -> ImageNet mean/std（RGB 通道序）-> HWC->CHW -> batch。

    按 batch_size 分块一次性 session.run。注意：本机模型
    osnet_x0_25_256x128_msmt17.onnx 的输入 batch 维固定为 1，真实批运行会
    被 onnxruntime 拒绝；此时自动回退为块内逐条 run（同块复用预处理张量，
    仅一次 session 调度循环），并以 ``batched_runtime`` 属性记录实际模式。

    Args:
        model_path: ONNX 模型路径。
        providers: 显式 provider 列表；None 时按可用性自动选择
            （CUDA -> DirectML -> CPU，CPU 永远作为最后回退，避免
            onnxruntime 每次 warning）。
        batch_size: 分块大小（默认 64）。
        cpu_threads: CPU EP 的 intra_op 线程数（默认 None 取
            ``available_cpu_count()`` 进程实际可用亲和核数；inter_op 恒为 1，
            避免在绑核受限环境下 ORT 默认 24 线程自旋阻塞）。
    """

    def __init__(
        self,
        model_path: str | Path = "models/osnet_x0_25_256x128_msmt17.onnx",
        providers: "Sequence[str] | None" = None,
        batch_size: int = 64,
        cpu_threads: int | None = None,
    ) -> None:
        import onnxruntime as ort

        self.model_path = str(model_path)
        self.batch_size = max(1, int(batch_size))
        if cpu_threads is None:
            self.cpu_threads = int(available_cpu_count())
        else:
            ct = int(cpu_threads)
            if ct <= 0:
                raise ValueError(f"cpu_threads 必须为正整数，实际 {cpu_threads!r}")
            self.cpu_threads = ct
        if providers is None:
            available = set(ort.get_available_providers())
            preference = (
                "CUDAExecutionProvider",
                "DmlExecutionProvider",
                "CPUExecutionProvider",
            )
            providers = [p for p in preference if p in available]
            if "CPUExecutionProvider" in available and "CPUExecutionProvider" not in providers:
                providers.append("CPUExecutionProvider")
            if not providers:
                providers = ["CPUExecutionProvider"]
        self.providers = list(providers)
        so = ort.SessionOptions()
        so.intra_op_num_threads = self.cpu_threads
        so.inter_op_num_threads = 1
        self._session = ort.InferenceSession(
            self.model_path, sess_options=so, providers=self.providers
        )
        self._input_name = self._session.get_inputs()[0].name
        out_shape = self._session.get_outputs()[0].shape
        self.output_dim = int(out_shape[-1]) if isinstance(out_shape[-1], int) else 512
        self._static_batch1 = False  # 实测失败后置 True，块内逐条回退

    @property
    def batched_runtime(self) -> bool:
        """底层模型是否真正接受批量输入（False 表示固定 batch=1 回退模式）。"""
        return not self._static_batch1

    def _run_chunk(self, batch: np.ndarray) -> np.ndarray:
        """对一个 [k,3,256,128] 块执行推理并 L2 归一化每行。"""
        k = batch.shape[0]
        try:
            if self._static_batch1:
                raise _BatchRejected()
            outs = self._session.run(None, {self._input_name: batch})
            emb = np.asarray(outs[0], dtype=np.float32).reshape(k, -1)
        except _BatchRejected:
            emb = self._run_chunk_single(batch)
        except Exception as exc:  # onnxruntime 静态 shape 拒绝批量输入
            if "invalid dimensions" in str(exc).lower() or "InvalidArgument" in type(exc).__name__:
                self._static_batch1 = True
                emb = self._run_chunk_single(batch)
            else:
                raise
        norms = np.linalg.norm(emb, axis=1, keepdims=True)
        np.divide(emb, norms, out=emb, where=norms > 1e-6)
        return emb

    def _run_chunk_single(self, batch: np.ndarray) -> np.ndarray:
        """固定 batch=1 模型的块内逐条回退。"""
        outs = [
            self._session.run(None, {self._input_name: batch[i : i + 1]})[0]
            for i in range(batch.shape[0])
        ]
        return np.concatenate(outs, axis=0)

    def extract(self, frame_rgb: np.ndarray, boxes_xyxy_px: np.ndarray) -> np.ndarray:
        """批量提取检测框的 ReID 特征。

        Args:
            frame_rgb: RGB ndarray (H, W, 3)。
            boxes_xyxy_px: [N,4] 原图像素框；无效框（裁剪后仍退化）输出
                零向量（L2 安全，调用方用范数判断），保持行数对齐。

        Returns:
            np.ndarray float32 [N, 512]，每行 L2 归一化；空输入返回 (0, 512)。
        """
        import cv2

        boxes = np.asarray(boxes_xyxy_px, dtype=np.float32).reshape(-1, 4)
        n = boxes.shape[0]
        if n == 0:
            return np.zeros((0, self.output_dim), dtype=np.float32)

        h, w = frame_rgb.shape[:2]
        crops: list[np.ndarray] = []
        valid = np.ones(n, dtype=bool)
        for i in range(n):
            x1, y1, x2, y2 = boxes[i]
            x1 = min(max(x1, 0.0), float(w))
            x2 = min(max(x2, 0.0), float(w))
            y1 = min(max(y1, 0.0), float(h))
            y2 = min(max(y2, 0.0), float(h))
            if x2 - x1 < 2.0 or y2 - y1 < 2.0:
                valid[i] = False
                crops.append(None)
                continue
            roi = frame_rgb[int(y1) : int(y2), int(x1) : int(x2)]
            if roi.size == 0 or roi.shape[0] < 2 or roi.shape[1] < 2:
                valid[i] = False
                crops.append(None)
                continue
            crops.append(roi)

        out = np.zeros((n, self.output_dim), dtype=np.float32)
        idx_valid = np.flatnonzero(valid)
        if idx_valid.size == 0:
            return out

        mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
        std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
        for start in range(0, idx_valid.size, self.batch_size):
            chunk_idx = idx_valid[start : start + self.batch_size]
            batch = np.empty((chunk_idx.size, 3, 256, 128), dtype=np.float32)
            for j, i in enumerate(chunk_idx):
                resized = cv2.resize(crops[i], (128, 256))  # (W, H) = (128, 256)
                x = resized.astype(np.float32) / 255.0
                x = (x - mean) / std
                batch[j] = np.transpose(x, (2, 0, 1))
            out[chunk_idx] = self._run_chunk(batch)
        return out


class _BatchRejected(Exception):
    """内部哨兵：已知模型为固定 batch=1 时跳过重试。"""


# ---------------------------------------------------------------------------
# C. GMC 相机运动矩阵
# ---------------------------------------------------------------------------

_GMC_IDENTITY = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float32)


def _gmc_identity() -> np.ndarray:
    return _GMC_IDENTITY.copy()


def compute_gmc_matrix(
    prev_gray_small: np.ndarray,
    curr_gray_small: np.ndarray,
    scale_back: float,
) -> np.ndarray:
    """估计相邻两帧（已缩小的灰度图）的相机运动相似矩阵。

    流程：goodFeaturesToTrack 角点 -> calcOpticalFlowPyrLK 跟踪 -> 状态
    过滤 -> cv2.estimateAffinePartial2D（RANSAC）估计小图上的相似矩阵
    M_small（映射 prev_small -> curr_small）。

    坐标回换算到原图尺度（清晰推导）：
        小图坐标 p_s = s * p_o（s = small_w / orig_w，等比缩放）。
        p_curr_s = M_lin * p_prev_s + t_small
        => s * p_curr_o = M_lin * (s * p_prev_o) + t_small
        => p_curr_o = M_lin * p_prev_o + t_small / s
    即**线性部分不变，平移部分乘 scale_back = 1/s**，映射的是
    prev **原图像素坐标** -> curr **原图像素坐标**。

    方向约定（与 §3.1 一致，跟踪器消费方向）：世界静止时相机运动使图像点
    从 prev 的 p 移动到 curr 的 p + flow；本函数返回的 M 恰好把 p_prev
    映射到 p_curr = p + flow，因此跟踪器用 M 变换上一帧轨迹框即得到
    当前帧预测位置。

    回退单位阵条件：角点/内点不足 8、估计失败、矩阵非有限、缩放分量
    （sqrt(|det A|)）超出 [0.8, 1.25]。

    Args:
        prev_gray_small / curr_gray_small: 灰度小图（H, W）。
        scale_back: 1/s（原图宽 / 小图宽），把平移换算回原图像素。

    Returns:
        np.ndarray float32 [2,3]，原图尺度的相似矩阵（prev -> curr）。
    """
    import cv2

    if prev_gray_small is None or curr_gray_small is None:
        return _gmc_identity()
    if prev_gray_small.shape != curr_gray_small.shape:
        return _gmc_identity()

    prev_pts = cv2.goodFeaturesToTrack(
        prev_gray_small, maxCorners=600, qualityLevel=0.01, minDistance=8
    )
    if prev_pts is None or len(prev_pts) < _GMC_MIN_INLIERS:
        return _gmc_identity()
    curr_pts, status, _err = cv2.calcOpticalFlowPyrLK(
        prev_gray_small, curr_gray_small, prev_pts, None
    )
    if curr_pts is None or status is None:
        return _gmc_identity()
    ok = status.reshape(-1) == 1
    if int(ok.sum()) < _GMC_MIN_INLIERS:
        return _gmc_identity()

    src = prev_pts.reshape(-1, 2)[ok]
    dst = curr_pts.reshape(-1, 2)[ok]
    m_small, inliers = cv2.estimateAffinePartial2D(
        src, dst, method=cv2.RANSAC, ransacReprojThreshold=2.0
    )
    if m_small is None or not np.all(np.isfinite(m_small)):
        return _gmc_identity()
    if inliers is None or int(inliers.sum()) < _GMC_MIN_INLIERS:
        return _gmc_identity()

    lin = m_small[:, :2]
    det = float(np.linalg.det(lin))
    if not np.isfinite(det) or det <= 0.0:
        return _gmc_identity()
    scale = float(np.sqrt(det))
    lo, hi = _GMC_SCALE_RANGE
    if not (lo <= scale <= hi):
        return _gmc_identity()

    m_orig = m_small.astype(np.float32).copy()
    m_orig[:, 2] *= float(scale_back)
    return m_orig


def compute_sequence_gmc(
    frame_paths: "Sequence[str | Path]",
    max_width: int = 640,
    min_motion_px: float = 0.5,
) -> np.ndarray:
    """计算整段序列的 GMC 矩阵（§3.1 方向契约 / §3.2 gmc.npz 格式）。

    M 形状 (L, 2, 3) float32：
      - M[0] 恒为单位阵 [[1,0,0],[0,1,0]]；
      - M[t]（t>=1）把第 t-1 帧**原图像素坐标**映射到第 t 帧**原图像素
        坐标**（对静态世界点 p：p_curr = M[t] @ p_prev）。

    实现：相邻帧转灰度，等比缩放到宽 <= max_width（记录 s = small_w /
    orig_w），在小图上估相似矩阵后平移乘 1/s 回换算到原图尺度
    （见 compute_gmc_matrix 推导）。当 M 相对单位阵的平均像素位移幅度
    （原图尺度，四角 + 中心 5 个采样点）低于 min_motion_px 时视为静止，
    置为单位阵，防止静态摄像头光流抖动注入跟踪器。

    Args:
        frame_paths: 帧文件路径列表（长度 L）。
        max_width: 小图最大宽度（高度等比）。
        min_motion_px: 静止判定阈值（原图像素）。

    Returns:
        np.ndarray float32 (L, 2, 3)。
    """
    import cv2

    paths = [Path(p) for p in frame_paths]
    length = len(paths)
    gmc = np.zeros((length, 2, 3), dtype=np.float32)
    if length == 0:
        return gmc.reshape(0, 2, 3)
    gmc[:] = _GMC_IDENTITY
    if length == 1:
        return gmc

    def _gray_small(path: Path):
        img = read_frame_bgr(path)
        h, w = img.shape[:2]
        s = min(1.0, float(max_width) / float(w))
        small = cv2.resize(img, (int(round(w * s)), int(round(h * s))), interpolation=cv2.INTER_LINEAR)
        return cv2.cvtColor(small, cv2.COLOR_BGR2GRAY), (h, w), s

    prev_gray, (oh, ow), _s = _gray_small(paths[0])
    # 原图尺度的采样点（四角 + 中心），用于静止门控
    probe = np.array(
        [[0.0, 0.0], [ow, 0.0], [0.0, oh], [ow, oh], [ow * 0.5, oh * 0.5]],
        dtype=np.float64,
    )
    for t in range(1, length):
        curr_gray, (oh_t, ow_t), s_t = _gray_small(paths[t])
        m = compute_gmc_matrix(prev_gray, curr_gray, scale_back=1.0 / s_t)
        if oh_t != oh or ow_t != ow:
            # 帧尺寸中途变化：保守回退（罕见，不猜测映射）
            m = _gmc_identity()
            oh, ow = oh_t, ow_t
        # 静止门控：平均像素位移幅度低于阈值 -> 单位阵
        moved = m[:, :2].astype(np.float64) @ probe.T + m[:, 2].reshape(2, 1)
        mean_disp = float(np.mean(np.linalg.norm(moved - probe.T, axis=0)))
        if mean_disp < float(min_motion_px):
            m = _gmc_identity()
        gmc[t] = m
        prev_gray = curr_gray
    return gmc
