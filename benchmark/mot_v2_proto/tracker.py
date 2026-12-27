"""MotCore-V2 纯 Python 跟踪原型（clean-room 自写研究沙箱）。

严格实现 docs/mot-v2-tracker-design.md §3.4 的配置字段契约。
本模块不 import ai/ 或 rust/ 的任何实现，仅消费 benchmark/mot_v2_types.py
的 DetFrame，供后续与开源强跟踪器在相同检测/特征输入下做消融对比。

关键语义约定（主会话调参以此 docstring 为准）：
- ``match_thresh``（默认 0.8）：Pass 1（高分检测 × active/lost 成熟轨池）
  的**最大可接受代价 cost 上限**（cost = 1 - sim，越小越匹配），
  即 sim > 0.2 才接受；``second_match_thresh``（默认 0.5）：Pass 2
  （低分检测 × 未匹配 active 轨）的**最小 IoU 下限**（此阶段放宽马氏门）。
- 检测分流：H = conf >= track_high_thresh；L = track_low_thresh <= conf
  < track_high_thresh；conf < track_low_thresh 直接忽略（不参与也不新建）。
- tentative 可见性：默认 ``unconfirmed_policy="next_frame"``（ByteTrack 式），
  出生即为 tentative，仅**首帧 frame_idx==1 且 age==1** 时对本帧可见，
  次帧匹配成功才晋升 active；``max_output_misses``（默认 0）限制丢失帧
  是否输出预测框（misses <= max_output_misses 才输出）。
- ORU 时间步守恒：统一 predict 之后，ORU 分支恢复快照并从快照重放
  ``misses`` 次“predict + 插值虚拟观测 correct（r_scale=2.0）”，
  再 1 次 predict + 真实观测 correct，总 predict 次数严格等于 misses+1。
- GMC 顺序：本帧 predict **之前**对所有现存 track 的上一状态 apply_gmc
  （把 t-1 系状态映射到 t 系），随后正常 predict(dt)。
- 几何硬门（所有 Pass 通用）：候选须 IoU >= iou_floor 且
  （非 use_maha_gate 或 maha² <= maha_gate 或 IoU >= 0.5）。
  外观相似度绝不能绕过物理门控。
- 外观融合权重：alpha = min(appearance_weight, 0.6)；
  use_adaptive_app_weight 且 IoU < 0.3 时 alpha = min(alpha+0.15, 0.75)；
  最终 cost = (1-alpha)*cost_geo + alpha*(1-app_sim)。
- defer_ambiguous：Pass 4 中剩余高分检测若与 >=2 条现存 active/lost 轨的
  候选 cost 接近（次优 - 最优 < defer_margin），则不入库新建，而是放入
  pending 缓冲；下一帧作为额外高分候选参与匹配（age 每帧 +1，
  age > defer_max_age 直接丢弃，永不出生）。
- 确定性：所有匹配经 linear_sum_assignment（无效边代价固定 1e6 占位，
  分配后按 accepted 掩码过滤，不做二次贪心），输出按 track_id 升序；
  不使用任何未播种随机源。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np
from scipy.optimize import linear_sum_assignment

from benchmark.mot_v2_types import DetFrame

from .appearance import AppearanceMemory, batched_bank_similarity
from .kalman import ScaleDampedKalman, maha_distance_sq_multi

_INVALID_COST = 1e6
_IOC_GATE_HMIOU = 0.5  # IoU 超过该值时直接放过马氏门（防 KF 发散误杀）
_REASSIGN_COOLDOWN = 10


# --------------------------------------------------------------------- #
# 配置
# --------------------------------------------------------------------- #
@dataclass
class MotV2Config:
    """MotCore-V2 原型配置（字段名/默认值严格对齐设计文档 §3.4）。

    阈值语义（与模块 docstring 一致）：
    - match_thresh：Pass 1 最大可接受 cost（0~1 距离，默认 0.8 即 sim>0.2）。
    - second_match_thresh：Pass 2（低分阶段）最小 IoU 下限（默认 0.5），
      此阶段不使用马氏门。
    """

    # ---- 运动（DKF）---- #
    motion_type: str = "dkf"              # 滤波器类型（原型仅实现 "dkf"）
    vel_tau_sec: float = 2.0              # 速度阻尼特征时间（秒）
    q_pos_ratio: float = 0.05             # 位置过程噪声 / 像素高
    q_vel_ratio: float = 0.00625          # 速度过程噪声 / 像素高
    r_pos_ratio: float = 0.05             # 观测位置噪声 / 观测框像素高
    r_size_ratio: float = 0.05            # 观测 log 尺寸噪声（无量纲）
    maha_gate: float = 13.277             # 马氏门阈值（chi2 df=4 99%）
    use_maha_gate: bool = True            # 是否启用马氏门
    nsa_conf_enabled: bool = False        # 按 conf 缩放观测噪声 R
    qoe_occlusion_r_boost: float = 4.0    # 遮挡检测的 R 放大倍数
    qoe_overlap_thresh: float = 0.3       # QoE 遮挡判定的 IoA 阈值

    # ---- 检测分流与匹配 ---- #
    track_high_thresh: float = 0.5        # 高分检测阈值
    track_low_thresh: float = 0.1         # 低分检测下限（低于则忽略）
    new_track_thresh: float = 0.6         # 新建 track 的最小 conf
    track_buffer: int = 30                # lost 轨最大保留帧数
    match_thresh: float = 0.8             # Pass 1 最大 cost 上限
    second_match_thresh: float = 0.5      # Pass 2 最小 IoU 下限
    fuse_score: bool = True               # sim = IoU * conf
    cost_maha_weight: float = 0.0         # 马氏软代价权重
    ocm_enabled: bool = False             # 方向一致性运动奖励
    ocm_weight: float = 0.2
    ocm_delta_t: int = 3                  # OCM 位移参考帧距（原型用 KF 速度）
    hmiou_enabled: bool = False           # 高度调制 IoU
    tcm_enabled: bool = False             # 置信度差惩罚
    tcm_weight: float = 0.1

    # ---- 外观与多原型库 ---- #
    appearance_source: str = "none"       # none / p3 / reid / auto
    appearance_weight: float = 0.5        # 外观代价融合权重上限
    use_adaptive_app_weight: bool = True  # 低 IoU 时提高外观权重
    proto_bank_size: int = 4              # 原型库容量 K
    proto_ema: float = 0.9                # 原型 EMA 系数
    proto_age_decay: float = 0.995        # 原型权重每帧保留率
    app_update_min_conf: float = 0.5      # 外观写入最小 conf
    app_update_max_overlap: float = 0.3   # 外观写入最大 IoA（防粘连污染）
    appear_thresh: float = 0.7            # 外观余弦相似度下限（外观救援/融合触发门）
    app_fusion_mode: str = "blend"        # blend / botsort_min / hybrid
    app_prox_iou_min: float = 0.05        # botsort_min 外观救援最低 IoU（proximity 保护）
    lost_app_cost_scale: float = 1.0      # hybrid 丢失轨外观找回代价 (1-app_sim)*scale
    pass1_iou_floor: float = 0.1          # Pass 1 最低 IoU 几何门

    # ---- 生命周期与增强机制 ---- #
    unconfirmed_policy: str = "next_frame"  # next_frame / window / immediate
    tentative_window: int = 3               # window 策略确认窗口
    tentative_required_hits: int = 2        # window 策略晋升所需连续命中
    max_output_misses: int = 0              # 输出允许的丢失帧数
    tai_enabled: bool = False               # 轨迹感知出生抑制
    tai_iou_thresh: float = 0.65            # TAI 拦截 IoU 阈值
    tai_app_sim_thresh: float = 0.35        # TAI 外观豁免阈值
    defer_ambiguous: bool = False           # 边际歧义延迟裁决
    defer_margin: float = 0.08              # 最优/次优 cost 差阈值
    defer_max_age: int = 1                  # 延迟缓冲最大存活帧数
    reassign_enabled: bool = False          # 挑战者重分配
    reassign_app_sim_thresh: float = 0.75
    reassign_margin: float = 0.15
    reassign_max_per_frame: int = 1
    ocr_enabled: bool = False               # 最后观测二次关联找回
    ocr_iou_thresh: float = 0.3
    oru_enabled: bool = False               # 遮挡恢复虚拟观测回放
    gmc_enabled: bool = False               # 相机运动补偿
    seed: int = 0                           # 预留随机种子（原型确定性，未使用随机源）


# --------------------------------------------------------------------- #
# 几何工具
# --------------------------------------------------------------------- #
def _iou_1d(a: np.ndarray, b: np.ndarray) -> float:
    ix1 = max(float(a[0]), float(b[0]))
    iy1 = max(float(a[1]), float(b[1]))
    ix2 = min(float(a[2]), float(b[2]))
    iy2 = min(float(a[3]), float(b[3]))
    iw, ih = ix2 - ix1, iy2 - iy1
    inter = iw * ih if (iw > 0.0 and ih > 0.0) else 0.0
    ua = (float(a[2]) - float(a[0])) * (float(a[3]) - float(a[1]))
    ub = (float(b[2]) - float(b[0])) * (float(b[3]) - float(b[1]))
    union = ua + ub - inter
    return inter / union if union > 1e-12 else 0.0


def _ioa_1d(a: np.ndarray, b: np.ndarray) -> float:
    """IoA：交集 / 本框 a 面积。"""
    ix1 = max(float(a[0]), float(b[0]))
    iy1 = max(float(a[1]), float(b[1]))
    ix2 = min(float(a[2]), float(b[2]))
    iy2 = min(float(a[3]), float(b[3]))
    iw, ih = ix2 - ix1, iy2 - iy1
    inter = iw * ih if (iw > 0.0 and ih > 0.0) else 0.0
    area = (float(a[2]) - float(a[0])) * (float(a[3]) - float(a[1]))
    return inter / area if area > 1e-12 else 0.0


def _box_iou_matrix(boxes_a: np.ndarray, boxes_b: np.ndarray) -> np.ndarray:
    """(M,4) × (N,4) -> (M,N) IoU 矩阵。"""
    if len(boxes_a) == 0 or len(boxes_b) == 0:
        return np.zeros((len(boxes_a), len(boxes_b)), dtype=np.float64)
    a = boxes_a.astype(np.float64)
    b = boxes_b.astype(np.float64)
    ix1 = np.maximum(a[:, None, 0], b[None, :, 0])
    iy1 = np.maximum(a[:, None, 1], b[None, :, 1])
    ix2 = np.minimum(a[:, None, 2], b[None, :, 2])
    iy2 = np.minimum(a[:, None, 3], b[None, :, 3])
    iw = np.clip(ix2 - ix1, 0.0, None)
    ih = np.clip(iy2 - iy1, 0.0, None)
    inter = iw * ih
    area_a = np.clip(a[:, 2] - a[:, 0], 0.0, None) * np.clip(a[:, 3] - a[:, 1], 0.0, None)
    area_b = np.clip(b[:, 2] - b[:, 0], 0.0, None) * np.clip(b[:, 3] - b[:, 1], 0.0, None)
    union = area_a[:, None] + area_b[None, :] - inter
    return np.where(union > 1e-12, inter / np.maximum(union, 1e-12), 0.0)


# --------------------------------------------------------------------- #
# 内部轨迹
# --------------------------------------------------------------------- #
class _Track:
    __slots__ = (
        "track_id", "kf", "box", "predicted_box", "score", "state",
        "misses", "age", "hits", "consecutive_hits", "start_frame",
        "last_obs_xyxy", "obs_history", "kf_snapshot", "app_mem",
        "was_confirmed", "reassign_cooldown", "_pool_origin",
    )

    def __init__(self, track_id: int, cfg: MotV2Config, vel_tau_frames: float) -> None:
        self.track_id = int(track_id)
        self.kf = ScaleDampedKalman(
            vel_tau_frames,
            q_pos_ratio=cfg.q_pos_ratio,
            q_vel_ratio=cfg.q_vel_ratio,
            r_pos_ratio=cfg.r_pos_ratio,
            r_size_ratio=cfg.r_size_ratio,
            nsa_conf_enabled=cfg.nsa_conf_enabled,
        )
        self.box: Optional[np.ndarray] = None
        self.predicted_box: Optional[np.ndarray] = None
        self.score: float = 0.0
        self.state: str = "tentative"
        self.misses: int = 0
        self.age: int = 0
        self.hits: int = 0
        self.consecutive_hits: int = 0
        self.start_frame: int = 0
        self.last_obs_xyxy: Optional[np.ndarray] = None
        self.obs_history: list[tuple[int, np.ndarray]] = []
        self.kf_snapshot: Optional[dict] = None
        self.app_mem: Optional[AppearanceMemory] = None
        self.was_confirmed: bool = False
        self.reassign_cooldown: int = 0
        self._pool_origin: str = "tentative"


# --------------------------------------------------------------------- #
# 主跟踪器
# --------------------------------------------------------------------- #
class MotV2Prototype:
    """MotCore-V2 原型跟踪器（协议见 benchmark/mot_v2_types.py docstring）。"""

    FPS = 30  # 固定 30fps 语义换算 vel_tau_frames = vel_tau_sec * FPS
    OBS_HISTORY_MAX = 30

    def __init__(
        self,
        config: Optional[MotV2Config] = None,
        im_width: Optional[int] = None,
        im_height: Optional[int] = None,
    ) -> None:
        self.config = config if config is not None else MotV2Config()
        self.im_width = im_width
        self.im_height = im_height
        self.vel_tau_frames = float(self.config.vel_tau_sec) * self.FPS
        self.reset()

    # ------------------------------------------------------------------ #
    def reset(self) -> None:
        self.tracks: list[_Track] = []
        self._next_id: int = 1
        self.frame_idx: int = 0
        self._pending: list[dict] = []

    # ------------------------------------------------------------------ #
    # 帧级辅助
    # ------------------------------------------------------------------ #
    def _select_features(self, dets: DetFrame):
        src = self.config.appearance_source
        if src == "none":
            return None, False
        if src == "p3":
            return dets.feat_p3, dets.feat_p3 is not None
        if src == "reid":
            return dets.feat_reid, dets.feat_reid is not None
        # auto
        if dets.feat_p3 is not None:
            return dets.feat_p3, True
        if dets.feat_reid is not None:
            return dets.feat_reid, True
        return None, False

    def _feat_at(self, di: int) -> Optional[np.ndarray]:
        if self._feat is None or di >= len(self._feat):
            return None
        v = self._feat[di]
        return v if float(np.linalg.norm(v)) > 1e-8 else None

    def _ocm_dir_cos(self, tr: _Track, di: int) -> float:
        """运动方向与 (track 中心 -> det 中心) 方向的一致余弦（OCM 奖励项）。"""
        v = tr.kf.x[4:6]
        nv = float(np.linalg.norm(v))
        if nv < 1e-6:
            return 0.0
        tb = tr.predicted_box if tr.predicted_box is not None else tr.box
        dc = self._xyxy[di][:2].astype(np.float64) - np.array(
            [0.5 * (tb[0] + tb[2]), 0.5 * (tb[1] + tb[3])]
        )
        nd = float(np.linalg.norm(dc))
        if nd < 1e-6:
            return 0.0
        return float(np.dot(v, dc) / (nv * nd))

    def _pair_cost(self, tr: _Track, di: int, iou: float, m2: float, use_app: bool):
        """单对代价。返回 (cost, app_sim)。几何硬门在调用侧判定。"""
        cfg = self.config
        sim = iou
        if cfg.fuse_score:
            sim = iou * float(self._conf[di])
        cost = 1.0 - sim
        if cfg.cost_maha_weight > 0.0:
            cost += cfg.cost_maha_weight * min(m2 / max(cfg.maha_gate, 1e-6), 2.0)
        if cfg.ocm_enabled:
            cost -= cfg.ocm_weight * self._ocm_dir_cos(tr, di)
        if cfg.tcm_enabled:
            cost += cfg.tcm_weight * abs(float(tr.score) - float(self._conf[di]))
        app_sim = None
        feat = self._feat_at(di)
        if use_app and tr.app_mem is not None and len(tr.app_mem) > 0 and feat is not None:
            app_sim = tr.app_mem.similarity(feat)
            mode = getattr(cfg, "app_fusion_mode", "blend")
            if mode == "botsort_min":
                # 外观只在相似度达标且满足 proximity 时降低代价，绝不惩罚几何好配
                if app_sim >= cfg.appear_thresh and iou >= cfg.app_prox_iou_min:
                    emb_cost = max(0.0, min(1.0, 1.0 - app_sim))
                    cost = min(cost, emb_cost)
            elif mode == "hybrid":
                is_lost = (tr.misses > 0 or tr.state == "lost")
                if is_lost:
                    if app_sim >= cfg.appear_thresh and (
                        not cfg.use_maha_gate or m2 <= cfg.maha_gate * 4.0 or iou >= 0.2
                    ):
                        app_c = (1.0 - app_sim) * cfg.lost_app_cost_scale
                        cost = min(cost, app_c)
                else:
                    if app_sim >= cfg.appear_thresh:
                        alpha = min(cfg.appearance_weight, 0.25)
                        cost = (1.0 - alpha) * cost + alpha * (1.0 - app_sim)
            else:
                alpha = min(cfg.appearance_weight, 0.6)
                if cfg.use_adaptive_app_weight and iou < 0.3:
                    alpha = min(alpha + 0.15, 0.75)
                cost = (1.0 - alpha) * cost + alpha * (1.0 - app_sim)
        return cost, app_sim

    def _associate(self, tracks, det_ids, max_cost, iou_floor, allow_maha, use_app=True):
        """匈牙利关联。返回 (matches, unmatched_tracks, unmatched_det_ids)。

        matches: list[(track, det_global_idx)]，按 (track_id, det_idx) 排序。
        无效边代价固定 _INVALID_COST，分配后按 accepted 掩码过滤，不做二次贪心。
        """
        if not tracks or not det_ids:
            return [], list(tracks), list(det_ids)
        cfg = self.config
        n_t, n_d = len(tracks), len(det_ids)
        cost = np.full((n_t, n_d), _INVALID_COST, dtype=np.float64)
        det_ids_arr = np.asarray(det_ids)
        det_boxes = self._xyxy[det_ids_arr]

        # ---- 向量化几何：一次算出全部 (track, det) IoU（与逐 track 版逐元素等价） ----
        track_boxes = np.stack([
            tr.predicted_box if tr.predicted_box is not None else tr.box for tr in tracks
        ])
        iou_mat = _box_iou_matrix(track_boxes, det_boxes)
        if cfg_hmiou(cfg):
            ha = track_boxes[:, 3] - track_boxes[:, 1]
            hb = det_boxes[:, 3] - det_boxes[:, 1]
            iou_mat = iou_mat * (
                np.minimum(ha[:, None], hb[None, :])
                / np.maximum(np.maximum(ha[:, None], hb[None, :]), 1e-6)
            )

        # ---- 向量化运动门：全部 (track, det) 一次性批量 LU 求解 ----
        mode = getattr(cfg, "app_fusion_mode", "blend")
        need_m2 = (
            allow_maha
            or cfg.cost_maha_weight > 0.0
            or (mode == "hybrid" and cfg.use_maha_gate)
        )
        if need_m2:
            m2_mat = maha_distance_sq_multi([tr.kf for tr in tracks], det_boxes)
        else:
            m2_mat = np.zeros((n_t, n_d), dtype=np.float64)

        # ---- 外观批量：拼接全部非空原型库，一次矩阵乘法（逐位等价于逐库调用） ----
        app_rows = np.asarray([
            i for i, tr in enumerate(tracks)
            if tr.app_mem is not None and len(tr.app_mem) > 0
        ])
        mems = [tracks[i].app_mem for i in app_rows]

        # ---- app_rescue 向量化：botsort_min/hybrid 下丢失轨凭外观放宽马氏门 ----
        rescue_mat = np.zeros((n_t, n_d), dtype=bool)
        if mode in ("botsort_min", "hybrid") and self._app_enabled and self._feat is not None:
            det_feats = np.asarray(self._feat[det_ids_arr], dtype=np.float64)
            feat_valid = np.linalg.norm(det_feats, axis=1) > 1e-8  # 与 _feat_at 非空判定一致
            lost_rows = np.asarray([
                i for i in app_rows
                if tracks[i].misses > 0 or tracks[i].state == "lost"
            ])
            if len(lost_rows):
                lost_mems = [tracks[i].app_mem for i in lost_rows]
                raw = batched_bank_similarity(lost_mems, det_feats, weighted=False)
                rescue_mat[lost_rows] = (raw >= cfg.appear_thresh) & feat_valid[None, :]

        floor_ok = (iou_mat >= iou_floor) | (rescue_mat & (iou_mat >= 0.03))
        gate_ok = floor_ok & (
            (not cfg.use_maha_gate)
            | (not allow_maha)
            | (m2_mat <= cfg.maha_gate)
            | (iou_mat >= _IOC_GATE_HMIOU)
            | rescue_mat
        )
        accepted = gate_ok

        # ---- 代价基础项：cost_motion = 1 - sim（fuse_score 时 sim = IoU*conf） ----
        sim = iou_mat
        if cfg.fuse_score:
            sim = iou_mat * self._conf[det_ids_arr][None, :]
        cost = 1.0 - sim
        if cfg.cost_maha_weight > 0.0:
            cost = cost + cfg.cost_maha_weight * np.minimum(
                m2_mat / max(cfg.maha_gate, 1e-6), 2.0
            )
        if cfg.ocm_enabled:
            for i, j in np.argwhere(accepted):
                cost[i, j] -= cfg.ocm_weight * self._ocm_dir_cos(tracks[i], int(det_ids_arr[j]))
        if cfg.tcm_enabled:
            cost = cost + cfg.tcm_weight * np.abs(
                np.asarray([float(tr.score) for tr in tracks])[:, None]
                - self._conf[det_ids_arr][None, :]
            )

        # ---- 外观代价融合向量化：与 _pair_cost 逐字符等价（按模式布尔掩码） ----
        if use_app and self._feat is not None and len(mems):
            det_feats = np.asarray(self._feat[det_ids_arr], dtype=np.float64)
            feat_valid = np.linalg.norm(det_feats, axis=1) > 1e-8  # _feat_at 非空
            if True:
                app_sim = batched_bank_similarity(mems, det_feats, weighted=True)  # (n_app, n_d)
                rows = app_rows
                rows = np.asarray(app_rows)
                if mode == "botsort_min":
                    # 外观只在相似度达标且满足 proximity 时降低代价，绝不惩罚几何好配
                    mask = (app_sim >= cfg.appear_thresh) & (
                        iou_mat[rows] >= cfg.app_prox_iou_min
                    ) & feat_valid[None, :] & accepted[rows]
                    emb_cost = np.clip(1.0 - app_sim, 0.0, 1.0)
                    sub = cost[rows]
                    np.copyto(sub, np.minimum(sub, emb_cost), where=mask)
                    cost[rows] = sub
                elif mode == "hybrid":
                    is_lost = np.asarray([
                        tracks[i].misses > 0 or tracks[i].state == "lost" for i in app_rows
                    ])
                    lost_mask = (
                        (app_sim >= cfg.appear_thresh)
                        & is_lost[:, None]
                        & (
                            (not cfg.use_maha_gate)
                            | (m2_mat[rows] <= cfg.maha_gate * 4.0)
                            | (iou_mat[rows] >= 0.2)
                        )
                        & feat_valid[None, :]
                        & accepted[rows]
                    )
                    app_c = (1.0 - app_sim) * cfg.lost_app_cost_scale
                    sub = cost[rows]
                    np.copyto(sub, np.minimum(sub, app_c), where=lost_mask)
                    act_mask = (
                        (app_sim >= cfg.appear_thresh)
                        & (~is_lost[:, None])
                        & feat_valid[None, :]
                        & accepted[rows]
                    )
                    alpha = min(cfg.appearance_weight, 0.25)
                    blended = (1.0 - alpha) * sub + alpha * (1.0 - app_sim)
                    np.copyto(sub, blended, where=act_mask)
                    cost[rows] = sub
                else:  # blend
                    alpha = min(cfg.appearance_weight, 0.6)
                    if cfg.use_adaptive_app_weight:
                        alpha = np.where(
                            iou_mat[rows] < 0.3,
                            min(alpha + 0.15, 0.75),
                            alpha,
                        )
                    blended = (1.0 - alpha) * cost[rows] + alpha * (1.0 - app_sim)
                    sub = cost[rows]
                    np.copyto(
                        sub, blended, where=feat_valid[None, :] & accepted[rows]
                    )
                    cost[rows] = sub

        # 无效边代价固定 _INVALID_COST 占位（基础项向量化曾覆盖全矩阵，此处复位）
        cost[~accepted] = _INVALID_COST
        row, col = linear_sum_assignment(cost)
        matches = []
        matched_t, matched_d = set(), set()
        for i, j in zip(row, col):
            if accepted[i, j] and cost[i, j] <= max_cost:
                matches.append((tracks[i], int(det_ids[j])))
                matched_t.add(i)
                matched_d.add(j)
        matches.sort(key=lambda m: (m[0].track_id, m[1]))
        un_tr = [tracks[i] for i in range(n_t) if i not in matched_t]
        un_d = [int(det_ids[j]) for j in range(n_d) if j not in matched_d]
        return matches, un_tr, un_d

    # ------------------------------------------------------------------ #
    # 匹配落地
    # ------------------------------------------------------------------ #
    def _commit(self, tr: _Track, di: int, is_low_score: bool) -> None:
        self._apply_match(tr, di, is_low_score)
        self._matched[tr.track_id] = di
        self._matched_dets.add(di)

    def _apply_match(self, tr: _Track, di: int, is_low_score: bool) -> None:
        cfg = self.config
        box = np.asarray(self._xyxy[di], dtype=np.float64)
        c = float(self._conf[di])
        r_scale = float(cfg.qoe_occlusion_r_boost) if self._occl[di] else 1.0
        if cfg.oru_enabled and tr.misses > 0 and tr.kf_snapshot is not None and tr.last_obs_xyxy is not None:
            # ORU：恢复快照，重放 misses 次虚拟插值观测 + 1 次真实观测，
            # predict 总次数严格等于 misses + 1（时间步守恒）。
            tr.kf.restore(tr.kf_snapshot)
            m = int(tr.misses)
            last = tr.last_obs_xyxy
            for k in range(1, m + 1):
                tr.kf.predict(1.0)
                interp = last + (box - last) * (k / (m + 1.0))
                tr.kf.correct(interp, r_scale=2.0)
            tr.kf.predict(1.0)
            tr.kf.correct(box, conf=c, r_scale=r_scale)
        else:
            tr.kf.correct(box, conf=c, r_scale=r_scale)
        tr.box = tr.kf.current_xyxy()
        tr.predicted_box = tr.box.copy()
        tr.last_obs_xyxy = box.copy()
        tr.obs_history.append((self.frame_idx, box.copy()))
        if len(tr.obs_history) > self.OBS_HISTORY_MAX:
            tr.obs_history.pop(0)
        tr.misses = 0
        tr.hits += 1
        tr.consecutive_hits += 1
        tr.score = c if tr.hits == 1 else 0.7 * c + 0.3 * tr.score
        if tr.state == "tentative":
            if cfg.unconfirmed_policy == "window":
                if tr.consecutive_hits >= cfg.tentative_required_hits:
                    tr.state = "active"
            else:  # next_frame / immediate 未确认轨次帧匹配成功即晋升
                tr.state = "active"
        elif tr.state == "lost":
            tr.state = "active"
        tr.was_confirmed = True
        tr.kf_snapshot = tr.kf.snapshot()
        # 外观写入：低分弱更新跳过；须通过安全写入检查（conf 与粘连 IoA）。
        if is_low_score:
            return
        feat = self._feat_at(di)
        if (
            feat is not None
            and self._app_enabled
            and bool(self._safe_app[di])
        ):
            if tr.app_mem is None:
                tr.app_mem = AppearanceMemory(
                    bank_size=cfg.proto_bank_size,
                    ema=cfg.proto_ema,
                    age_decay=cfg.proto_age_decay,
                )
            tr.app_mem.add_or_update(feat, self.frame_idx)

    def _birth(self, di: int, state: str) -> None:
        cfg = self.config
        tr = _Track(self._next_id, cfg, self.vel_tau_frames)
        self._next_id += 1
        box = np.asarray(self._xyxy[di], dtype=np.float64)
        c = float(self._conf[di])
        tr.kf.initial_state(float(box[0]), float(box[1]), float(box[2]), float(box[3]))
        tr.box = box.copy()
        tr.predicted_box = box.copy()
        tr.last_obs_xyxy = box.copy()
        tr.obs_history.append((self.frame_idx, box.copy()))
        tr.score = c
        tr.state = state
        tr.hits = 1
        tr.consecutive_hits = 1
        tr.age = 1
        tr.start_frame = self.frame_idx
        tr.was_confirmed = state == "active"
        tr.kf_snapshot = tr.kf.snapshot()
        feat = self._feat_at(di)
        if feat is not None and self._app_enabled and bool(self._safe_app[di]):
            tr.app_mem = AppearanceMemory(
                bank_size=cfg.proto_bank_size,
                ema=cfg.proto_ema,
                age_decay=cfg.proto_age_decay,
            )
            tr.app_mem.add_or_update(feat, self.frame_idx)
        self.tracks.append(tr)

    # ------------------------------------------------------------------ #
    # defer 歧义判定
    # ------------------------------------------------------------------ #
    def _is_ambiguous(self, di: int, tracks) -> bool:
        """剩余高分检测是否在 >=2 条现存轨间代价接近（marginal ambiguity）。"""
        if len(tracks) < 2:
            return False
        det_boxes = self._xyxy[di].reshape(1, 4)
        costs = []
        for tr in tracks:
            tb = tr.predicted_box if tr.predicted_box is not None else tr.box
            iou = float(_box_iou_matrix(np.asarray([tb]), det_boxes)[0, 0])
            m2 = tr.kf.maha_distance_sq(det_boxes[0])
            c, _ = self._pair_cost(tr, di, iou, m2, use_app=False)
            costs.append(c)
        costs = np.sort(np.asarray(costs, dtype=np.float64))
        return bool(costs[1] - costs[0] < self.config.defer_margin)

    # ------------------------------------------------------------------ #
    # 主流程
    # ------------------------------------------------------------------ #
    def update(self, dets: DetFrame, *, gmc=None, dt: float = 1.0) -> list[tuple[int, np.ndarray, float]]:
        cfg = self.config
        self.frame_idx += 1
        self._matched: dict[int, int] = {}
        self._matched_dets: set[int] = set()

        xyxy = np.asarray(dets.xyxy, dtype=np.float64)
        conf = np.asarray(dets.conf, dtype=np.float64).reshape(-1)
        feat, app_enabled = self._select_features(dets)

        # ---- pending defer 缓冲：age+1，超龄丢弃，存活者作为额外候选注入 ----
        kept = []
        for p in self._pending:
            p["age"] = int(p["age"]) + 1
            if p["age"] <= cfg.defer_max_age:
                kept.append(p)
        self._pending = kept
        n_real = int(conf.shape[0])
        if self._pending and n_real > 0:
            pb = np.stack([np.asarray(p["box"], dtype=np.float64) for p in self._pending])
            pc = np.asarray([float(p["conf"]) for p in self._pending], dtype=np.float64)
            xyxy = np.vstack([xyxy, pb])
            conf = np.concatenate([conf, pc])
            if feat is not None:
                dim = feat.shape[1]
                pf = np.stack([
                    np.asarray(p["feat"], dtype=np.float32).reshape(-1)
                    if p["feat"] is not None else np.zeros(dim, dtype=np.float32)
                    for p in self._pending
                ])
                feat = np.vstack([feat, pf])
        n_tot = int(conf.shape[0])
        self._xyxy, self._conf, self._feat = xyxy, conf, feat
        self._app_enabled = bool(app_enabled)

        # ---- 每检测辅助量：安全外观写入标志、QoE 遮挡标志 ----
        if n_tot > 0:
            areas = np.clip(xyxy[:, 2] - xyxy[:, 0], 1e-6, None) * np.clip(xyxy[:, 3] - xyxy[:, 1], 1e-6, None)
            ix1 = np.maximum(xyxy[:, None, 0], xyxy[None, :, 0])
            iy1 = np.maximum(xyxy[:, None, 1], xyxy[None, :, 1])
            ix2 = np.minimum(xyxy[:, None, 2], xyxy[None, :, 2])
            iy2 = np.minimum(xyxy[:, None, 3], xyxy[None, :, 3])
            iw = np.clip(ix2 - ix1, 0.0, None)
            ih = np.clip(iy2 - iy1, 0.0, None)
            ioa = (iw * ih) / areas[:, None]
            np.fill_diagonal(ioa, 0.0)
            higher_conf = conf[None, :] > conf[:, None]
            max_ioa = (ioa * higher_conf).max(axis=1)
        else:
            max_ioa = np.zeros(0, dtype=np.float64)
        self._safe_app = (conf >= cfg.app_update_min_conf) & (max_ioa <= cfg.app_update_max_overlap)
        self._occl = max_ioa >= cfg.qoe_overlap_thresh

        # ---- 池划分（基于本帧开始前已存在的 track） ----
        prev_tracks = list(self.tracks)
        tent_pool = [t for t in prev_tracks if t.state == "tentative"]
        active_pool = [t for t in prev_tracks if t.state == "active"]
        lost_pool = [t for t in prev_tracks if t.state == "lost"]
        for t in prev_tracks:
            t._pool_origin = "active" if t in active_pool else ("lost" if t in lost_pool else "tentative")
        active_pool.sort(key=lambda t: t.track_id)
        lost_pool.sort(key=lambda t: t.track_id)
        tent_pool.sort(key=lambda t: t.track_id)

        # ---- GMC：predict 之前把上一状态从 t-1 系映射到 t 系 ----
        if cfg.gmc_enabled and gmc is not None and prev_tracks:
            M = np.asarray(gmc, dtype=np.float64)
            if M.shape == (2, 3) and not np.allclose(M, np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])):
                for tr in prev_tracks:
                    tr.kf.apply_gmc(M)

        # ---- 统一 predict ----
        for tr in prev_tracks:
            tr.kf.predict(dt, miss_count=tr.misses)
            tr.predicted_box = tr.kf.current_xyxy()
            tr.box = tr.predicted_box.copy()
            tr.age += 1
            if tr.app_mem is not None:
                tr.app_mem.decay(dt)

        high_ids = [i for i in range(n_tot) if conf[i] >= cfg.track_high_thresh]
        low_ids = [i for i in range(n_tot) if cfg.track_low_thresh <= conf[i] < cfg.track_high_thresh]

        # ---- Pass 1：高分 × (active + lost) ----
        pool1 = active_pool + lost_pool
        matches, un_tr1, un_high = self._associate(
            pool1, high_ids, max_cost=cfg.match_thresh,
            iou_floor=getattr(cfg, "pass1_iou_floor", 0.1), allow_maha=True
        )
        for tr, di in matches:
            self._commit(tr, di, is_low_score=False)
        un_high_set = set(un_high)

        # ---- OCR：lost 轨用 last_obs 对剩余高分找回 ----
        if cfg.ocr_enabled:
            for tr in [t for t in lost_pool if t.track_id not in self._matched]:
                cand = [( _iou_1d(tr.last_obs_xyxy, self._xyxy[di]), di)
                        for di in sorted(un_high_set) if di not in self._matched_dets]
                cand.sort(key=lambda x: (-x[0], x[1]))
                if cand and cand[0][0] >= cfg.ocr_iou_thresh:
                    best, second = cand[0][0], (cand[1][0] if len(cand) > 1 else 0.0)
                    if best - second >= 0.05:
                        self._commit(tr, cand[0][1], is_low_score=False)
                        un_high_set.discard(cand[0][1])

        # ---- Pass 2：低分 × Pass1/OCR 未匹配的 active 出身轨 ----
        active_unmatched = [t for t in un_tr1 if t._pool_origin == "active" and t.track_id not in self._matched]
        matches2, un_tr2, _ = self._associate(
            active_unmatched, low_ids, max_cost=1.0, iou_floor=cfg.second_match_thresh, allow_maha=False
        )
        for tr, di in matches2:
            self._commit(tr, di, is_low_score=True)

        # ---- 挑战者重分配（可选，出生之前） ----
        if cfg.reassign_enabled:
            self._reassign(lost_pool)

        # ---- Pass 3：tentative × 剩余高分 ----
        matches3, un_tr3, un_high3 = self._associate(
            tent_pool, sorted(un_high_set), max_cost=cfg.match_thresh, iou_floor=0.05, allow_maha=True
        )
        for tr, di in matches3:
            self._commit(tr, di, is_low_score=False)
        remaining_high = [di for di in sorted(un_high3) if di not in self._matched_dets]

        # ---- Pass 4：剩余高分检测 → defer / TAI / 新建 ----
        # defer 只对本帧新出现且歧义的候选延后一次出生；注入下一帧后正常参与各阶段
        # 匹配，若仍未匹配则正常出生，绝不把候选本身丢掉。
        is_deferred_input = np.zeros(n_tot, dtype=bool)
        if n_tot > n_real:
            is_deferred_input[n_real:] = True
        for di in remaining_high:
            c = float(conf[di])
            if c < cfg.new_track_thresh:
                continue  # 特权低分语义：低于出生阈值不新建
            if cfg.defer_ambiguous and not is_deferred_input[di] and self._is_ambiguous(di, pool1):
                self._pending.append({
                    "box": np.asarray(self._xyxy[di], dtype=np.float32).copy(),
                    "conf": np.float32(c),
                    "feat": None if feat is None else np.asarray(feat[di], dtype=np.float32).copy(),
                    "age": 0,
                })
                continue
            if c < cfg.new_track_thresh:
                continue  # 特权低分语义：低于出生阈值不新建
            if cfg.tai_enabled and n_tot > 0:
                alive_boxes = np.stack([t.predicted_box for t in self.tracks]) if self.tracks else np.zeros((0, 4))
                if len(alive_boxes) > 0:
                    ious = _box_iou_matrix(np.asarray([self._xyxy[di]]), alive_boxes)[0]
                    k = int(np.argmax(ious))
                    if float(ious[k]) >= cfg.tai_iou_thresh:
                        mtr = self.tracks[k]
                        feat_di = self._feat_at(di)
                        exempt = (
                            self._app_enabled
                            and feat_di is not None
                            and mtr.app_mem is not None
                            and len(mtr.app_mem) > 0
                            and mtr.app_mem.raw_max_sim(feat_di) < cfg.tai_app_sim_thresh
                        )
                        if not exempt:
                            continue  # TAI 抑制出生
            self._birth(di, state="active" if cfg.unconfirmed_policy == "immediate" else "tentative")

        # ---- 生命周期清理（每个未匹配 track 恰好一次 miss+1） ----
        survivors = []
        for tr in self.tracks:
            if tr.track_id in self._matched or tr not in prev_tracks:
                survivors.append(tr)
                continue
            if tr.state == "tentative":
                age_since_birth = self.frame_idx - tr.start_frame + 1
                if cfg.unconfirmed_policy == "window":
                    if age_since_birth >= cfg.tentative_window and tr.consecutive_hits < cfg.tentative_required_hits:
                        continue  # 窗口超时未确认 → 删除
                    survivors.append(tr)
                    continue
                continue  # next_frame / immediate 未确认轨本帧未匹配 → 立即删除
            tr.misses += 1
            tr.consecutive_hits = 0
            if tr.state == "active":
                tr.state = "lost"
            if tr.misses <= cfg.track_buffer:
                survivors.append(tr)
        self.tracks = survivors

        # ---- cooldown 每帧递减（含本帧新建） ----
        for tr in self.tracks:
            if tr.reassign_cooldown > 0:
                tr.reassign_cooldown -= 1

        # ---- 输出 ----
        out = []
        for tr in self.tracks:
            if tr.state in ("active", "lost"):
                # lost 轨仅在允许输出丢失帧时可见（misses <= max_output_misses）
                visible = tr.state == "active" or tr.misses <= cfg.max_output_misses
                if not visible:
                    continue
            elif tr.state == "tentative":
                visible = (self.frame_idx == 1 and tr.age == 1) or (
                    cfg.unconfirmed_policy == "window"
                    and tr.consecutive_hits >= cfg.tentative_required_hits
                )
            else:
                visible = False
            if not visible or tr.misses > cfg.max_output_misses:
                continue
            out.append((int(tr.track_id), np.asarray(tr.box, dtype=np.float32), float(tr.score)))
        out.sort(key=lambda item: item[0])
        return out

    # ------------------------------------------------------------------ #
    def _reassign(self, lost_pool) -> None:
        """挑战者重分配：lost 轨 A 凭外观优势抢走活跃轨 B 的当前匹配。"""
        cfg = self.config
        candidates = []
        for a in lost_pool:
            if a.track_id in self._matched or a.reassign_cooldown > 0:
                continue
            if a.app_mem is None or len(a.app_mem) == 0:
                continue
            for b in list(self.tracks):
                if b.track_id not in self._matched or b is a:
                    continue
                if b.reassign_cooldown > 0 or b.app_mem is None or len(b.app_mem) == 0:
                    continue  # B 无外观时不得触发（防误抢）
                dj = self._matched[b.track_id]
                feat = self._feat_at(dj)
                if feat is None:
                    continue
                sim_a = a.app_mem.raw_max_sim(feat)
                if sim_a < cfg.reassign_app_sim_thresh:
                    continue
                sim_b = b.app_mem.raw_max_sim(feat)
                if sim_b > sim_a - cfg.reassign_margin:
                    continue
                box_dj = self._xyxy[dj]
                iou = _iou_1d(a.predicted_box, box_dj)
                if iou < 0.1:
                    continue
                if cfg.use_maha_gate and a.kf.maha_distance_sq(box_dj) > cfg.maha_gate:
                    continue
                candidates.append((sim_a - sim_b, a.track_id, a, b, dj))
        # (外观优势降序, A.track_id 升序) 确定性排序
        candidates.sort(key=lambda x: (-x[0], x[1]))
        budget = int(cfg.reassign_max_per_frame)
        taken: set[int] = set()
        for _, _, a, b, dj in candidates:
            if budget <= 0:
                break
            if dj in taken or self._matched.get(b.track_id) != dj:
                continue
            # B 失去匹配：回退为 lost（保留预测框与轨迹状态）
            del self._matched[b.track_id]
            b.misses = 1
            b.state = "lost"
            b.consecutive_hits = 0
            b.box = b.predicted_box.copy()
            b.reassign_cooldown = _REASSIGN_COOLDOWN
            a.reassign_cooldown = _REASSIGN_COOLDOWN
            self._commit(a, dj, is_low_score=False)
            taken.add(dj)
            budget -= 1


def cfg_hmiou(cfg: MotV2Config) -> bool:
    return bool(cfg.hmiou_enabled)
