"""MOT V2 研究与评测共享类型契约（纯 stdlib + numpy，无重依赖）。

本模块同时被产品侧 Python 环境、外部开源基线隔离环境和测试导入，因此禁止在
顶层 import torch / cv2 / ultralytics / trackeval。

坐标约定（与 benchmark/run_tracking_offline.py 严格一致）：
- DetFrame.xyxy 为像素坐标 (x1, y1, x2, y2)，其中 x2 = left + width、y2 = top + height；
- 输出 MOT 文件时 left=x1, top=y1, width=x2-x1, height=y2-y1，并裁剪到图像边界；
- frame 对外文件 1 起，内存 SequenceInput.dets 以 0 起列表索引 t 对应第 t+1 帧。

GMC 约定：
- gmc 形状 (seq_length, 2, 3)，gmc[t] 把第 t-1 帧像素坐标映射到第 t 帧像素坐标（t>=1）；
- gmc[0] 恒为单位变换 [[1,0,0],[0,1,0]]。

跟踪器协议（MotV2Prototype / 外部基线适配器均遵守）：
- tracker.reset() -> None
- tracker.update(dets: DetFrame, *, gmc: np.ndarray | None = None, dt: float = 1.0)
    -> list[tuple[int, np.ndarray, float]]
  返回当前帧可见轨迹列表：(track_id>=1 正整数, xyxy 形状(4,) 像素框, score 置信度)。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

CACHE_SCHEMA_VERSION = 1


@dataclass
class DetFrame:
    """单帧检测与可选外观特征（列顺序严格一一对应）。"""

    xyxy: np.ndarray
    conf: np.ndarray
    feat_p3: np.ndarray | None = None
    feat_reid: np.ndarray | None = None

    def __post_init__(self) -> None:
        self.xyxy = np.asarray(self.xyxy, dtype=np.float32)
        self.conf = np.asarray(self.conf, dtype=np.float32).reshape(-1)
        if self.xyxy.size == 0:
            self.xyxy = self.xyxy.reshape(0, 4)
        if self.xyxy.ndim != 2 or self.xyxy.shape[1] != 4:
            raise ValueError(f"DetFrame.xyxy 形状须为 (N,4)，实际 {self.xyxy.shape}")
        n = self.xyxy.shape[0]
        if self.conf.shape[0] != n:
            raise ValueError(f"DetFrame.conf 长度 {self.conf.shape[0]} != N={n}")
        for name in ("feat_p3", "feat_reid"):
            v = getattr(self, name)
            if v is not None:
                v = np.asarray(v, dtype=np.float32)
                if v.ndim == 1 and n == 0:
                    v = v.reshape(0, -1)
                if v.ndim != 2 or v.shape[0] != n:
                    raise ValueError(f"DetFrame.{name} 形状 {v.shape} 与 N={n} 不符")
                setattr(self, name, v)

    @classmethod
    def empty(
        cls, p3_dim: int | None = None, reid_dim: int | None = None
    ) -> "DetFrame":
        return cls(
            xyxy=np.zeros((0, 4), dtype=np.float32),
            conf=np.zeros((0,), dtype=np.float32),
            feat_p3=(np.zeros((0, p3_dim), dtype=np.float32) if p3_dim else None),
            feat_reid=(np.zeros((0, reid_dim), dtype=np.float32) if reid_dim else None),
        )

    def __len__(self) -> int:
        return int(self.conf.shape[0])

    def subset(self, mask: Any) -> "DetFrame":
        """按布尔掩码或索引数组取子集（返回新对象，特征同步行筛选）。"""
        return DetFrame(
            xyxy=self.xyxy[mask],
            conf=self.conf[mask],
            feat_p3=self.feat_p3[mask] if self.feat_p3 is not None else None,
            feat_reid=self.feat_reid[mask] if self.feat_reid is not None else None,
        )


@dataclass(frozen=True)
class SeqMeta:
    name: str
    im_width: int
    im_height: int
    seq_length: int
    frame_rate: float


@dataclass
class SequenceInput:
    meta: SeqMeta
    dets: list[DetFrame]
    gmc: np.ndarray | None = None
    extra: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if len(self.dets) != self.meta.seq_length:
            raise ValueError(
                f"{self.meta.name}: dets 长度 {len(self.dets)} != seq_length {self.meta.seq_length}"
            )
        if self.gmc is not None:
            self.gmc = np.asarray(self.gmc, dtype=np.float64)
            if self.gmc.shape != (self.meta.seq_length, 2, 3):
                raise ValueError(
                    f"{self.meta.name}: gmc 形状须为 ({self.meta.seq_length},2,3)，实际 {self.gmc.shape}"
                )
