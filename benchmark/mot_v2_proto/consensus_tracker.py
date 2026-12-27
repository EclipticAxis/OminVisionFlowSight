"""MotCore-V2 共识关联跟踪器（clean-room 自写研究原型，纯 numpy + scipy）。

设计目标：在与 TrackTrack / BoT-SORT / ByteTrack / OC-SORT 完全相同的
检测与外观特征输入下对决，核心差异点：

1. 互为最优共识剥离关联（consensus peel）：不追求全局代价最优（匈牙利），
   而是每轮只接受"track 最优 det 且 det 最优 track"的互为最优对，随后按
   reduce_step 逐步放宽阈值继续剥离。妥协配对（一方被更优对手抢走后的
   次优解）本轮不强行撮合，留待后续帧用更强证据解决。
2. 逐对归一化代价（normalize_cost_weights）：每个 (track, det) 对按实际
   有效线索的权重和归一化；缺外观特征的一对自动回退纯几何代价，量纲一致。
3. 多原型外观记忆（_ProtoBank）：预分配 (bank_size, D) 原型库，EMA 合并
   高相似原型、学习率随置信度缩放、库满替换最久未更新槽位；匹配代价用
   时间衰减 similarity_vec，TAI 豁免判定用不做衰减的 raw_max_sim_vec。
4. 出生抑制与外观豁免（TAI）：候选框与现存轨 IoU >= tai_iou_thresh 时
   默认抑制出生；仅当候选特征与每一个重叠轨的原始原型相似度都
   < tai_app_exempt_sim（无外观库的重叠轨一律不豁免）才放行。
   tai_active_only=False（默认）检查全部 self.tracks；True 只检查
   misses == 0 且 state ∈ {"tracked","new"} 的活跃轨（含刚出生后仍在循环内
   追加的新生轨，与官方 TrackTrack init_tracks 的 Tracked or New 集合一致，
   排除 lost 或未匹配新生轨的预测鬼影框）。
5. 严格生命周期收尾：所有匹配阶段只往 _matched 登记表写配对，KF 校正 /
   misses 递增全部推迟到统一落地阶段，未匹配轨恰好 misses += 1 一次。

完全确定性：所有 argmin/sort 在并列时取索引最小者，无随机源。
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import linear_sum_assignment

from benchmark.mot_v2_proto.kalman import ScaleDampedKalman
from benchmark.mot_v2_types import DetFrame
from .score_calib import CausalScoreCalibrator

_EPS_NORM = 1e-8
_CONF_HIST_MAX = 5
_OBS_HIST_MAX = 12
_PEEL_MAX_ROUNDS = 1000


@dataclass
class ConsensusMotConfig:
    """共识关联跟踪器配置（字段名与默认值即契约，禁止随意改名）。"""

    # 运动与滤波
    vel_tau_sec: float = 5.0
    q_pos_ratio: float = 0.05
    q_vel_ratio: float = 0.00625
    r_pos_ratio: float = 0.05
    r_size_ratio: float = 0.05
    nsa_conf_enabled: bool = False
    use_maha_gate: bool = False
    maha_gate: float = 13.277

    # 检测与生命周期
    track_high_thresh: float = 0.6
    track_low_thresh: float = 0.1
    birth_conf_thresh: float = 0.7
    track_buffer: int = 60
    min_track_len: int = 3
    strict_new_removal: bool = True
    max_output_misses: int = 0

    # 关联引擎与代价权重
    assoc_mode: str = "consensus_peel"  # "consensus_peel" | "hungarian"
    init_match_thr: float = 0.70
    reduce_step: float = 0.05  # 0.0 = 固定阈值剥到没有新互为最优对
    w_iou: float = 0.5
    w_app: float = 0.5
    w_conf: float = 0.1
    w_angle: float = 0.0
    w_maha: float = 0.0
    # True：每个 (track,det) 对按实际有效线索的权重和归一化代价，缺外观
    # 特征的一对自动回退纯几何且量纲一致；False：直接 sum(w*dist)+penalty
    # 后 clip 到 [0,1]（量纲随有效线索数变化）。
    normalize_cost_weights: bool = True
    # HMIoU 强度：0 纯 IoU；1 全 HMIoU，iou_eff = iou*((1-s)+s*h_ratio)。
    hmiou_strength: float = 1.0
    iou_min_gate: float = 0.1
    angle_dt: int = 3
    # "mixed_penalty"：高低分合并进主关联，低分列加 penalty_low；
    # "two_stage"：Pass A 成熟轨x高分，Pass B 上一帧 tracked 的未匹配
    # 成熟轨x低分纯几何（IoU 下限提升为 second_iou_min）。
    low_conf_mode: str = "mixed_penalty"
    penalty_low: float = 0.2
    second_iou_min: float = 0.5
    no_app_on_low: bool = True

    # 外观与多原型记忆
    appearance_source: str = "reid"  # none | p3 | reid | auto
    proto_bank_size: int = 4
    proto_ema_base: float = 0.95
    proto_lr_scale: float = 4.0
    proto_merge_sim: float = 0.85
    proto_age_decay: float = 0.995
    app_update_min_conf: float = 0.2
    app_update_max_ioa: float = 0.35
    app_update_on_low: bool = False

    # 出生抑制与外观豁免
    tai_enabled: bool = True
    tai_iou_thresh: float = 0.55
    tai_app_exempt_sim: float = 0.45  # 0.0 = 永不豁免（纯 IoU TAI）
    tai_active_only: bool = False

    # 遮挡恢复
    ocr_enabled: bool = False
    ocr_iou_thresh: float = 0.3
    oru_enabled: bool = False
    gmc_enabled: bool = True

    # 置信度分布在线自标定（默认关闭，开启时覆盖高/出生/低分阈值）
    score_calib_enabled: bool = False
    score_calib_bins: int = 64
    score_calib_half_life_sec: float = 2.0
    score_calib_alpha: float = 0.05
    score_calib_high_ratio: float = 0.50
    score_calib_birth_ratio: float = 0.65
    score_calib_low_ratio: float = 0.35
    score_calib_min_thr: float = 0.05
    score_calib_max_thr: float = 0.90

    # 尺度动力学消融开关（默认全关：与旧行为逐位一致，仅供 half_dev 消融）
    scale_q_unit_fix: bool = False  # True：Q 的 log 尺寸分量改用无量纲 std_size
    scale_q_size_ratio: float = 0.03  # 无量纲 log 尺寸过程噪声标准差基准
    scale_vel_tau_sec: float = 0.0  # 尺度速度独立时间常数（秒）；<=0 沿用 vel_tau_sec
    # True：对 state != "tracked"（New 或 Lost）在 predict 前清零尺度速度均值
    nonactive_scale_vel_zero: bool = False

    # 低分外观融合模式（默认 "inherit" 与历史逐位一致，仅供 dev 消融）：
    # "inherit"：沿用 no_app_on_low 的线性加权重归一化（默认）；
    # "min_only"：低分列取 min(c_base, emb_cost)，emb_cost = d_app + penalty_low（直接外观距离代价），
    #            外观只在自身距离（加相同低分罚）低于几何基准代价时降低低分代价，绝不抬高代价；
    # "gated_min"：min_only 基础叠加方向门，仅 d_angle <= low_app_max_angle_dist 时允许上述外观降代价。
    # 非 "inherit" 模式下 no_app_on_low 被忽略（低分外观是否参与由本字段决定）。
    low_app_fusion_mode: str = "inherit"
    low_app_max_angle_dist: float = 0.5  # 仅 "gated_min" 用；d_angle∈[0,1]，0.5 对应方向差 <=90°

    # 关联池隔离与确认机制结构开关（默认全部保持 legacy 行为逐位一致，仅供沙箱 dev 消融）：
    # mature_pool_mode：
    #   "inherit"（默认）：mature 轨按 low_conf_mode 原有规则匹配；
    #   "active_first"：Active 成熟轨（misses==0）先配 high+low，Lost 成熟轨（misses>0）再配剩余
    #       high+low（低列外观仍按 cfg.no_app_on_low）；非 "inherit" 时忽略 low_conf_mode；
    #   "active_first_low_app"：同 "active_first" 分池，但 Lost 池配剩余低分列时开启外观
    #       （no_app_on_low_override=False，仍保留 penalty_low 与 IoU 硬门）。
    mature_pool_mode: str = "inherit"
    # confirm_mode：
    #   "inherit"（默认）：未成熟未匹配轨按 strict_new_removal 原逻辑处理；
    #   "windowed"：有界窗口累计命中确认（忽略 strict_new_removal）：未成熟轨允许非连续命中累计
    #       history_count，仅在窗口帧数或连续 miss 超上限时淘汰（详见 update 步骤 7）。
    confirm_mode: str = "inherit"
    tentative_max_misses: int = 1   # 仅 "windowed" 用：允许的连续未匹配帧数上限（misses 超过则删除）
    tentative_window: int = 4       # 仅 "windowed" 用：出生起确认窗口帧数（age >= 此值仍未成熟则删除）
    # tentative_low_match：False（默认）时 new_pool 只配剩余高分（与历史一致）；True 时先配剩余
    # 高分（同原逻辑），未匹配上的 new_pool 再在独立低分阶段配剩余 low_ids（penalty_low 生效）。
    tentative_low_match: bool = False


def _iou_matrix(a, b):
    """xyxy 两组框的 IoU 矩阵，a (N,4)、b (M,4) -> (N,M)。"""
    a = np.asarray(a, dtype=np.float64).reshape(-1, 4)
    b = np.asarray(b, dtype=np.float64).reshape(-1, 4)
    n, m = a.shape[0], b.shape[0]
    if n == 0 or m == 0:
        return np.zeros((n, m), dtype=np.float64)
    ix1 = np.maximum(a[:, None, 0], b[None, :, 0])
    iy1 = np.maximum(a[:, None, 1], b[None, :, 1])
    ix2 = np.minimum(a[:, None, 2], b[None, :, 2])
    iy2 = np.minimum(a[:, None, 3], b[None, :, 3])
    iw = np.maximum(ix2 - ix1, 0.0)
    ih = np.maximum(iy2 - iy1, 0.0)
    inter = iw * ih
    area_a = np.maximum(a[:, 2] - a[:, 0], 0.0) * np.maximum(a[:, 3] - a[:, 1], 0.0)
    area_b = np.maximum(b[:, 2] - b[:, 0], 0.0) * np.maximum(b[:, 3] - b[:, 1], 0.0)
    union = area_a[:, None] + area_b[None, :] - inter
    return np.where(union > 0.0, inter / np.maximum(union, 1e-12), 0.0)


def _h_ratio_matrix(a, b):
    """高度方向交集 / 高度方向并集（HMIoU 的 h_ratio），(N,4)x(M,4)->(N,M)。"""
    a = np.asarray(a, dtype=np.float64).reshape(-1, 4)
    b = np.asarray(b, dtype=np.float64).reshape(-1, 4)
    n, m = a.shape[0], b.shape[0]
    if n == 0 or m == 0:
        return np.zeros((n, m), dtype=np.float64)
    iy1 = np.maximum(a[:, None, 1], b[None, :, 1])
    iy2 = np.minimum(a[:, None, 3], b[None, :, 3])
    h_inter = np.maximum(iy2 - iy1, 0.0)
    h_a = np.maximum(a[:, 3] - a[:, 1], 0.0)
    h_b = np.maximum(b[:, 3] - b[:, 1], 0.0)
    h_union = h_a[:, None] + h_b[None, :] - h_inter
    return np.clip(h_inter / np.maximum(h_union, 1e-12), 0.0, 1.0)


def _warp_xyxy(box, m_lin, t):
    """对 xyxy 左上/右下两点分别施加 2x3 仿射变换后重排 corners。"""
    pts = np.array([[box[0], box[1]], [box[2], box[3]]], dtype=np.float64)
    w = pts @ m_lin.T + t
    lo = w.min(axis=0)
    hi = w.max(axis=0)
    return np.array([lo[0], lo[1], hi[0], hi[1]], dtype=np.float64)


def _consensus_peel(cost_matrix, gate_matrix, init_thr, reduce_step):
    """互为最优共识剥离（模块级纯函数，完全确定）。

    在 work_cost = where(gate, cost, 1.0) 上循环：每轮取所有满足
    "track i 的最优 det 是 d、det d 的最优 track 是 i"（互为最优）且
    gate[i,d] 为真、cost[i,d] < thr 的配对。本轮配对按 (cost, row, col)
    排序后全部接受，对应行/列从存活子矩阵移除，然后 thr -= reduce_step
    （reduce_step == 0 时阈值不变，继续剥离直到没有新互为最优合法对；
    最多 _PEEL_MAX_ROUNDS 轮保底）。

    与匈牙利的本质区别：匈牙利把剩余行列强行配成完美匹配，会把"被更优
    对手抢走后的妥协对"一起配掉；共识剥离只拿双方彼此都最满意的子集，
    其余留待后续帧。argmin 并列时 numpy 取索引最小者，逐字节确定。

    返回 [(row, col, cost), ...]（按接受顺序，行列均为输入矩阵下标）。
    """
    cost = np.asarray(cost_matrix, dtype=np.float64)
    gate = np.asarray(gate_matrix, dtype=bool)
    n_t, n_d = cost.shape
    work = np.where(gate, cost, 1.0)
    alive_row = np.ones(n_t, dtype=bool)
    alive_col = np.ones(n_d, dtype=bool)
    thr = float(init_thr)
    out = []
    for _ in range(_PEEL_MAX_ROUNDS):
        if not alive_row.any() or not alive_col.any():
            break
        r_idx = np.nonzero(alive_row)[0]
        c_idx = np.nonzero(alive_col)[0]
        sub = work[np.ix_(r_idx, c_idx)]
        best_d = np.argmin(sub, axis=1)
        best_t = np.argmin(sub, axis=0)
        round_pairs = []
        for li in range(sub.shape[0]):
            dj = int(best_d[li])
            gi, gj = int(r_idx[li]), int(c_idx[dj])
            # gate 必查：无效边在 work 里是 1.0 占位，argmin 可能在全 1.0
            # 子矩阵上产生"假配对"，必须显式排除；合法 cost 已被 clip 到
            # < 1.0，故 work < 1.0 蕴含合法。
            if (int(best_t[dj]) == li and gate[gi, gj]
                    and sub[li, dj] < 1.0 and sub[li, dj] < thr):
                round_pairs.append((float(sub[li, dj]), gi, gj))
        if not round_pairs:
            break
        round_pairs.sort()
        for cval, gi, gj in round_pairs:
            out.append((gi, gj, cval))
            alive_row[gi] = False
            alive_col[gj] = False
        thr = max(thr - float(reduce_step), 0.0) if reduce_step > 0.0 else thr
    return out



class _ProtoBank:
    """每轨多原型外观记忆（预分配、向量化、完全确定）。

    - P 形状 (bank_size, D) float64，原型始终保持单位 L2 范数；
    - add：余弦最近原型 >= merge_sim 则 EMA 合并
      lr = clip(lr_scale*(1-ema_base)*conf, 0.005, 0.5)（分数高学得快），
      否则库未满新增、库满替换 last_frame 最小（并列取索引最小）的槽位；
    - raw_max_sim_vec：不带时间衰减的逐查询最大原型余弦（clip 到 [0,1]，
      负余弦截 0），供 TAI 豁免与严格判定；
    - similarity_vec：先对每条原型乘时序老化权重
      w_k = max(0.05, age_decay ** (frame_idx - last_frame[k]))，再取各
      查询的 max_k(w_k * sim_k)（count==1 时即 w_0*cos，行为可预期），
      供匹配代价使用。
    """

    def __init__(self, dim, bank_size, ema_base, lr_scale, merge_sim, age_decay):
        self.dim = int(dim)
        self.bank_size = max(int(bank_size), 1)
        self.ema_base = float(ema_base)
        self.lr_scale = float(lr_scale)
        self.merge_sim = float(merge_sim)
        self.age_decay = float(age_decay)
        self.P = np.zeros((self.bank_size, self.dim), dtype=np.float64)
        self.last_frame = np.full(self.bank_size, -1, dtype=np.int64)
        self.count = 0

    def add(self, vec, conf, frame_idx):
        v = np.asarray(vec, dtype=np.float64).reshape(-1)
        if v.shape[0] != self.dim:
            return
        nrm = float(np.linalg.norm(v))
        if nrm < _EPS_NORM:
            return
        v = v / nrm
        if self.count == 0:
            self.P[0] = v
            self.last_frame[0] = int(frame_idx)
            self.count = 1
            return
        sims = self.P[: self.count] @ v
        best = int(np.argmax(sims))
        if sims[best] >= self.merge_sim:
            lr = float(np.clip(self.lr_scale * (1.0 - self.ema_base) * conf, 0.005, 0.5))
            merged = (1.0 - lr) * self.P[best] + lr * v
            mn = float(np.linalg.norm(merged))
            if mn > 1e-12:
                self.P[best] = merged / mn
            self.last_frame[best] = int(frame_idx)
        elif self.count < self.bank_size:
            self.P[self.count] = v
            self.last_frame[self.count] = int(frame_idx)
            self.count += 1
        else:
            slot = int(np.argmin(self.last_frame))
            self.P[slot] = v
            self.last_frame[slot] = int(frame_idx)

    def _normalized_queries(self, query_mat):
        q = np.asarray(query_mat, dtype=np.float64).reshape(-1, self.dim)
        out = np.zeros_like(q)
        nrm = np.linalg.norm(q, axis=1)
        valid = nrm >= _EPS_NORM
        out[valid] = q[valid] / nrm[valid, None]
        return out

    def raw_max_sim_vec(self, query_mat):
        """逐查询最大原型余弦（无时间衰减），返回 (M,) clip 到 [0,1]。"""
        qn = self._normalized_queries(query_mat)
        m = qn.shape[0]
        if self.count == 0:
            return np.zeros(m, dtype=np.float64)
        sims = self.P[: self.count] @ qn.T
        return np.clip(sims.max(axis=0), 0.0, 1.0)

    def similarity_vec(self, query_mat, frame_idx):
        """时间衰减最大原型相似度：max_k(w_k * cos_k)，返回 (M,)。"""
        qn = self._normalized_queries(query_mat)
        m = qn.shape[0]
        if self.count == 0:
            return np.zeros(m, dtype=np.float64)
        sims = self.P[: self.count] @ qn.T
        age = np.maximum(int(frame_idx) - self.last_frame[: self.count], 0)
        w = np.maximum(self.age_decay ** age, 0.05)
        return np.clip((w[:, None] * sims).max(axis=0), 0.0, 1.0)


class _CTrack:
    """单条轨迹（内部对象）。状态语义：

    - history_count 为累计匹配观测次数（含出生），
      history_count >= min_track_len 即"成熟轨"，此判断永不倒退；
    - state 仅为标记：匹配成功且成熟 -> "tracked"；成熟后未匹配 ->
      "lost"；未成熟 -> "new"（即使匹配成功）。
    """

    __slots__ = (
        "track_id", "kf", "box", "predicted_box", "last_obs", "obs_history",
        "score", "conf_hist", "history_count", "state", "misses",
        "app_bank", "kf_snapshot", "birth_frame",
    )

    def __init__(self, track_id, kf, xyxy, frame_idx, score, min_track_len):
        self.track_id = int(track_id)
        self.birth_frame = int(frame_idx)
        self.kf = kf
        self.kf.initial_state(
            float(xyxy[0]), float(xyxy[1]), float(xyxy[2]), float(xyxy[3])
        )
        self.box = self.kf.current_xyxy()
        self.predicted_box = self.box.copy()
        self.last_obs = np.asarray(xyxy, dtype=np.float64).copy()
        self.obs_history = [(int(frame_idx), self.box.copy())]
        self.score = float(score)
        self.conf_hist = [float(score)]
        self.history_count = 1
        self.state = "tracked" if self.history_count >= min_track_len else "new"
        self.misses = 0
        self.app_bank = None
        self.kf_snapshot = self.kf.snapshot()



class ConsensusMotTracker:
    """共识关联多目标跟踪器（MotV2 原型协议：reset/update）。"""

    def __init__(self, config=None, im_width=None, im_height=None, fps=30.0):
        self.cfg = config if config is not None else ConsensusMotConfig()
        self.im_width = im_width
        self.im_height = im_height
        self.fps = float(fps)
        self.reset()

    def reset(self):
        self.tracks = []
        self._next_id = 1
        self.frame_idx = 0
        cfg = self.cfg
        self._eff_high = cfg.track_high_thresh
        self._eff_birth = cfg.birth_conf_thresh
        self._eff_low = cfg.track_low_thresh
        self._score_calib = (
            CausalScoreCalibrator(
                bins=cfg.score_calib_bins,
                half_life_sec=cfg.score_calib_half_life_sec,
                fps=self.fps,
                alpha=cfg.score_calib_alpha,
                high_ratio=cfg.score_calib_high_ratio,
                birth_ratio=cfg.score_calib_birth_ratio,
                low_ratio=cfg.score_calib_low_ratio,
                min_thr=cfg.score_calib_min_thr,
                max_thr=cfg.score_calib_max_thr,
            )
            if cfg.score_calib_enabled else None
        )

    def _new_kf(self):
        cfg = self.cfg
        return ScaleDampedKalman(
            cfg.vel_tau_sec * self.fps,
            q_pos_ratio=cfg.q_pos_ratio,
            q_vel_ratio=cfg.q_vel_ratio,
            r_pos_ratio=cfg.r_pos_ratio,
            r_size_ratio=cfg.r_size_ratio,
            nsa_conf_enabled=cfg.nsa_conf_enabled,
            scale_q_unit_fix=cfg.scale_q_unit_fix,
            scale_q_size_ratio=cfg.scale_q_size_ratio,
            scale_vel_tau_frames=(
                cfg.scale_vel_tau_sec * self.fps if cfg.scale_vel_tau_sec > 0 else None
            ),
            nonactive_scale_vel_zero=cfg.nonactive_scale_vel_zero,
        )

    def _make_bank(self):
        cfg = self.cfg
        return _ProtoBank(
            self._feat_dim, cfg.proto_bank_size, cfg.proto_ema_base,
            cfg.proto_lr_scale, cfg.proto_merge_sim, cfg.proto_age_decay,
        )

    def update(self, dets, *, gmc=None, dt=1.0):
        """标准 MotV2 协议：返回 [(track_id, xyxy float32 (4,), score), ...]。

        主流程顺序（严格确定性，未匹配轨只在统一收尾处处理一次）：
        0. frame_idx += 1，缓存当前帧数组；
        1. GMC（gmc_enabled 且传入 M）：先 apply_gmc 再手动变换 last_obs
           与 predicted_box；
        2. 全存活轨 predict（nonactive=(state != "tracked") 传入 KF，
           仅 nonactive_scale_vel_zero=True 时生效），box 置 predicted_box；
        3. 辅助量向量化：safe_app（conf 阈值 + 与更高置信检测的最大 IoA）、
           特征选择与有效行掩码；
        4. 匹配阶段只往 _matched 登记表写 (tid -> (det_idx, is_low))，
           中途不改 KF / misses；顺序：主关联 -> OCR -> 新生轨确认；
           默认 mature_pool_mode="inherit" 且 tentative_low_match=False 时与历史逐位一致；
           mature_pool_mode 非 "inherit" 时把 mature 拆为 Active(misses==0) 与 Lost(misses>0)
           两个独立池先后关联（忽略 low_conf_mode），tentative_low_match=True 时新生轨
           先配剩余高分再独立补配剩余低分；
        5. 统一落地：KF correct（ORU 分支按时间步守恒回放）、计数、
           外观库更新；
        6. 出生（对已匹配轨校正后的最新位置做 TAI 检查）；
        7. 生命周期收尾：confirm_mode="inherit"（默认）时未匹配未成熟轨
           按 strict_new_removal 立即删除或 miss+1 保留；confirm_mode="windowed"
           时忽略 strict_new_removal，未成熟轨 miss+1 后仅当窗口年龄达到
           tentative_window（age >= tentative_window，当帧刚匹配但仍未成熟也删）
           或连续 miss 超 tentative_max_misses 时删除；成熟轨始终 miss+1 -> lost，
           超 track_buffer 删除；
        8. 输出 state == "tracked" 且 misses <= max_output_misses 的轨。
        """
        cfg = self.cfg
        self.frame_idx += 1

        self._xyxy = np.asarray(dets.xyxy, dtype=np.float64).reshape(-1, 4)
        self._conf = np.asarray(dets.conf, dtype=np.float64).reshape(-1)
        if self._score_calib is not None:
            self._eff_high, self._eff_birth, self._eff_low = self._score_calib.next_thresholds(
                self._conf, dt=dt
            )
        else:
            self._eff_high = cfg.track_high_thresh
            self._eff_birth = cfg.birth_conf_thresh
            self._eff_low = cfg.track_low_thresh
        n = self._xyxy.shape[0]
        self._feat, app_ok = self._select_features(dets)
        self._app_ok = app_ok
        self._feat_dim = (
            int(self._feat.shape[1]) if (app_ok and self._feat is not None) else 0
        )
        self._feat_valid = (
            np.linalg.norm(self._feat, axis=1) >= _EPS_NORM
            if (app_ok and self._feat is not None)
            else np.zeros(n, dtype=bool)
        )
        self._safe_app = self._compute_safe_app()

        prev_tracks = list(self.tracks)
        self._matched = {}
        self._det_matched = set()

        # 1. GMC
        if cfg.gmc_enabled and gmc is not None:
            m = np.asarray(gmc, dtype=np.float64).reshape(2, 3)
            m_lin, t = m[:, :2], m[:, 2]
            for tr in prev_tracks:
                tr.kf.apply_gmc(m)
                tr.last_obs = _warp_xyxy(tr.last_obs, m_lin, t)
                tr.predicted_box = _warp_xyxy(tr.predicted_box, m_lin, t)

        # 2. predict
        for tr in prev_tracks:
            tr.kf.predict(dt, miss_count=tr.misses,
                          nonactive=(tr.state != "tracked"))
            tr.predicted_box = tr.kf.current_xyxy()
            tr.box = tr.predicted_box.copy()

        # 4. 匹配（只登记）
        high_ids = np.nonzero(self._conf >= self._eff_high)[0]
        low_ids = np.nonzero(
            (self._conf >= self._eff_low) & (self._conf < self._eff_high)
        )[0]
        mature = sorted(
            (tr for tr in prev_tracks if tr.history_count >= cfg.min_track_len),
            key=lambda tr: tr.track_id,
        )
        new_pool = sorted(
            (tr for tr in prev_tracks if tr.history_count < cfg.min_track_len),
            key=lambda tr: tr.track_id,
        )

        # 结构开关合法性校验（无条件执行，空池也抛 ValueError）
        if cfg.mature_pool_mode not in ("inherit", "active_first", "active_first_low_app"):
            raise ValueError("未知 mature_pool_mode: %r" % (cfg.mature_pool_mode,))
        if cfg.confirm_mode not in ("inherit", "windowed"):
            raise ValueError("未知 confirm_mode: %r" % (cfg.confirm_mode,))
        if cfg.confirm_mode == "windowed" and (
            cfg.tentative_max_misses < 0 or cfg.tentative_window < 1
        ):
            raise ValueError("windowed confirm 要求 tentative_max_misses >= 0 且 tentative_window >= 1")

        if cfg.mature_pool_mode == "inherit":
            if cfg.low_conf_mode == "mixed_penalty":
                main_dets = (
                    np.concatenate([high_ids, low_ids]) if n else np.zeros(0, dtype=int)
                )
                low_mask = (
                    np.concatenate(
                        [np.zeros(len(high_ids), bool), np.ones(len(low_ids), bool)]
                    )
                    if n else np.zeros(0, bool)
                )
                pairs = self._match_pool(
                    mature, main_dets, cfg.init_match_thr,
                    apply_penalty_low=True, low_mask=low_mask,
                )
                self._register(mature, main_dets, pairs, low_mask)
            elif cfg.low_conf_mode == "two_stage":
                lm_high = np.zeros(len(high_ids), bool) if len(high_ids) else None
                pairs = self._match_pool(
                    mature, high_ids, cfg.init_match_thr,
                    apply_penalty_low=False, low_mask=lm_high,
                )
                self._register(mature, high_ids, pairs, lm_high)
                pass_b = [
                    tr for tr in mature
                    if tr.track_id not in self._matched and tr.misses == 0
                ]
                lm_low = np.ones(len(low_ids), bool) if len(low_ids) else None
                pairs = self._match_pool(
                    pass_b, low_ids, cfg.init_match_thr,
                    apply_penalty_low=False, low_mask=lm_low,
                    extra_iou_floor=cfg.second_iou_min,
                )
                self._register(pass_b, low_ids, pairs, lm_low)
            else:
                raise ValueError("未知 low_conf_mode: %r" % (cfg.low_conf_mode,))
        else:
            # Active 成熟轨（misses==0）与 Lost 成熟轨（misses>0）分池隔离：
            # Active 池先配 high+low；Lost 池只配未被 Active 登记的剩余 high+low，
            # 因此 Lost 轨不在 Active 矩阵里参与列 argmin，也拿不到 Active 已选中的 det。
            active_mature = [tr for tr in mature if tr.misses == 0]
            lost_mature = [tr for tr in mature if tr.misses > 0]
            main_dets = (
                np.concatenate([high_ids, low_ids]) if n else np.zeros(0, dtype=int)
            )
            low_mask = (
                np.concatenate(
                    [np.zeros(len(high_ids), bool), np.ones(len(low_ids), bool)]
                )
                if n else np.zeros(0, bool)
            )
            pairs = self._match_pool(
                active_mature, main_dets, cfg.init_match_thr,
                apply_penalty_low=True, low_mask=low_mask,
            )
            self._register(active_mature, main_dets, pairs, low_mask)

            rem_main = np.asarray(
                [int(di) for di in main_dets if int(di) not in self._det_matched],
                dtype=int,
            ).reshape(-1)
            rem_low_mask = np.asarray(
                [bool(self._conf[int(di)] < self._eff_high) for di in rem_main],
                dtype=bool,
            )
            override = False if cfg.mature_pool_mode == "active_first_low_app" else None
            pairs = self._match_pool(
                lost_mature, rem_main, cfg.init_match_thr,
                apply_penalty_low=True, low_mask=rem_low_mask,
                no_app_on_low_override=override,
            )
            self._register(lost_mature, rem_main, pairs, rem_low_mask)

        # OCR（主关联后、新生轨匹配前；确定性贪心一对一）
        if cfg.ocr_enabled:
            self._run_ocr(mature, high_ids)

        # 新生轨确认：默认只用剩余高分框；tentative_low_match=True 时先高分后剩余低分补配
        if not cfg.tentative_low_match:
            if new_pool and len(high_ids):
                rem_high = np.array(
                    [di for di in high_ids if di not in self._det_matched], dtype=int
                )
                if len(rem_high):
                    lm_none = np.zeros(len(rem_high), bool)
                    pairs = self._match_pool(
                        new_pool, rem_high, cfg.init_match_thr,
                        apply_penalty_low=False, low_mask=lm_none,
                    )
                    self._register(new_pool, rem_high, pairs, lm_none)
        else:
            # T1：与原逻辑完全相同，新生轨先配剩余高分
            if new_pool and len(high_ids):
                rem_high = np.array(
                    [di for di in high_ids if di not in self._det_matched], dtype=int
                )
                if len(rem_high):
                    lm_none = np.zeros(len(rem_high), bool)
                    pairs = self._match_pool(
                        new_pool, rem_high, cfg.init_match_thr,
                        apply_penalty_low=False, low_mask=lm_none,
                    )
                    self._register(new_pool, rem_high, pairs, lm_none)

            # T2：仅对 T1 后仍未匹配的新生轨配剩余低分（不抢已匹配 det，penalty_low 生效）
            rem_new = [tr for tr in new_pool if tr.track_id not in self._matched]
            rem_low = np.asarray(
                [int(di) for di in low_ids if int(di) not in self._det_matched],
                dtype=int,
            ).reshape(-1)
            if rem_new and len(rem_low):
                lm_t2 = np.ones(len(rem_low), dtype=bool)
                pairs = self._match_pool(
                    rem_new, rem_low, cfg.init_match_thr,
                    apply_penalty_low=True, low_mask=lm_t2,
                )
                self._register(rem_new, rem_low, pairs, lm_t2)

        # 5. 统一落地
        self._apply_matches(prev_tracks, dt)

        # 6. 出生
        self._birth(high_ids)

        # 7. 生命周期收尾（未匹配轨恰好一次处理；windowed 下未成熟轨按窗口/连续 miss 上限淘汰）
        if cfg.confirm_mode == "inherit":
            remove = set()
            for tr in prev_tracks:
                if tr.track_id in self._matched:
                    continue
                if tr.history_count < cfg.min_track_len:
                    if cfg.strict_new_removal:
                        remove.add(tr.track_id)
                    else:
                        tr.misses += 1
                else:
                    tr.misses += 1
                    tr.state = "lost"
                    tr.box = tr.predicted_box.copy()
                    if tr.misses > cfg.track_buffer:
                        remove.add(tr.track_id)
            if remove:
                self.tracks = [tr for tr in self.tracks if tr.track_id not in remove]
            self.tracks.sort(key=lambda tr: tr.track_id)
        else:
            remove = set()
            for tr in prev_tracks:
                if tr.history_count < cfg.min_track_len:
                    # 未成熟轨：忽略 strict_new_removal，按窗口年龄与连续 miss 双上限淘汰。
                    # age 在第 tentative_window 帧达到 tentative_window；若当帧匹配仍未达
                    # min_track_len（仅 min_track_len > tentative_window 可能发生），同样在
                    # 窗口关闭时删除，保证绝不进入窗口外下一帧的匹配。
                    if tr.track_id not in self._matched:
                        tr.misses += 1
                    age = self.frame_idx - int(tr.birth_frame) + 1
                    if age >= cfg.tentative_window or tr.misses > cfg.tentative_max_misses:
                        remove.add(tr.track_id)
                elif tr.track_id not in self._matched:
                    tr.misses += 1
                    tr.state = "lost"
                    tr.box = tr.predicted_box.copy()
                    if tr.misses > cfg.track_buffer:
                        remove.add(tr.track_id)
            if remove:
                self.tracks = [tr for tr in self.tracks if tr.track_id not in remove]
            self.tracks.sort(key=lambda tr: tr.track_id)

        # 8. 输出
        out = []
        for tr in self.tracks:
            if tr.state == "tracked" and tr.misses <= cfg.max_output_misses:
                out.append(
                    (int(tr.track_id), np.asarray(tr.box, dtype=np.float32), float(tr.score))
                )
        return out


    def _select_features(self, dets):
        src = self.cfg.appearance_source
        if src == "none":
            return None, False
        if src == "p3":
            return dets.feat_p3, dets.feat_p3 is not None
        if src == "reid":
            return dets.feat_reid, dets.feat_reid is not None
        if src == "auto":
            f = dets.feat_reid if dets.feat_reid is not None else dets.feat_p3
            return f, f is not None
        raise ValueError("未知 appearance_source: %r" % (src,))

    def _compute_safe_app(self):
        """外观更新安全掩码：conf 够高且与更高置信检测的最大 IoA 足够小。"""
        n = self._xyxy.shape[0]
        if n == 0:
            return np.zeros(0, dtype=bool)
        area = np.maximum(self._xyxy[:, 2] - self._xyxy[:, 0], 0.0) * np.maximum(
            self._xyxy[:, 3] - self._xyxy[:, 1], 0.0
        )
        ix1 = np.maximum(self._xyxy[:, None, 0], self._xyxy[None, :, 0])
        iy1 = np.maximum(self._xyxy[:, None, 1], self._xyxy[None, :, 1])
        ix2 = np.minimum(self._xyxy[:, None, 2], self._xyxy[None, :, 2])
        iy2 = np.minimum(self._xyxy[:, None, 3], self._xyxy[None, :, 3])
        inter = np.maximum(ix2 - ix1, 0.0) * np.maximum(iy2 - iy1, 0.0)
        ioa = inter / np.maximum(area[:, None], 1e-12)
        higher = self._conf[None, :] > self._conf[:, None]
        max_ioa_higher = np.where(higher, ioa, 0.0).max(axis=1)
        return (self._conf >= self.cfg.app_update_min_conf) & (
            max_ioa_higher <= self.cfg.app_update_max_ioa
        )

    def _build_cost(self, tracks, det_ids, *, apply_penalty_low=False,
                    low_mask=None, extra_iou_floor=0.0, no_app_on_low_override=None):
        """构建 (cost, gate)。cost 无效边恒为 1.0，gate 显式区分合法性。

        几何：d_geo = 1 - iou_eff，HMIoU iou_eff = iou*((1-s)+s*h_ratio)。
        外观：d_app = clip(1 - sim, 0, 1)，线索有效当且仅当轨有非空外观库、
        det 特征行有效、且非（no_app_on_low 且该 det 低分）。
        置信度趋势：score_pred = clip(last + (last - prev), 0, 1)（conf_hist
        仅 1 个则用当前 score），d_conf = |score_pred - conf|。
        马氏：d_maha = min(m2/maha_gate, 1)；角度：d_angle = 0.5*(1-cos)，
        方向取 obs_history 最近 angle_dt 帧位移（不足用 kf 速度）。
        逐对归一化：有效权重和为 0 回退纯 d_geo；normalize_cost_weights
        True 时 cost = sum(w*d)/sum(w)，False 时
        cost = clip(sum(w*d) + penalty, 0, 1)。
        low_app_fusion_mode（默认 "inherit"）：
        - "inherit"：严格按上述公式与 no_app_on_low 计算（历史行为逐位不变）；
        - "min_only"：低分列取 min(c_base, emb_cost)，其中 c_base 为低分不含外观的基准代价，
          emb_cost = d_app + penalty_low（同一低分罚，无效特征对或非 gate 边恒 1.0）；
          外观只降低或不改变低分代价，绝不抬高，且低分列永不触发新建轨迹；高列同 c_base；
          非 inherit 模式均忽略 no_app_on_low；
        - "gated_min"：在 min_only 上叠加方向门——仅 d_angle <= low_app_max_angle_dist
          的低分对允许取 min，否则回退 c_base（d_angle 在此模式下即使 w_angle==0 也算出供门控，
          但 w_angle==0 时角度项不进入代价加权和）。
        硬门：iou >= max(iou_min_gate, extra_iou_floor) 且（未开 maha 门或
        m2 <= maha_gate 或 iou >= 0.5）。合法边 cost clip 到 [0, 0.999999]，
        保证 cost < thr 判定与 1.0 占位无歧义。
        no_app_on_low_override（默认 None）：None 时严格按 cfg.no_app_on_low；
        非 None 时覆盖低列外观开关（仅支持 low_app_fusion_mode == "inherit"，
        否则在任何规模矩阵上都抛 ValueError），供 Lost 专池单独开启低分外观。
        """
        cfg = self.cfg
        if no_app_on_low_override is not None and cfg.low_app_fusion_mode != "inherit":
            raise ValueError("no_app_on_low_override 仅支持 low_app_fusion_mode='inherit'")
        n_t, n_d = len(tracks), len(det_ids)
        cost = np.ones((n_t, n_d), dtype=np.float64)
        gate = np.zeros((n_t, n_d), dtype=bool)
        if n_t == 0 or n_d == 0:
            return cost, gate

        tb = np.stack([tr.predicted_box for tr in tracks])
        db = self._xyxy[det_ids]
        iou = _iou_matrix(tb, db)
        if cfg.hmiou_strength > 0.0:
            h_ratio = _h_ratio_matrix(tb, db)
            iou_eff = iou * ((1.0 - cfg.hmiou_strength) + cfg.hmiou_strength * h_ratio)
        else:
            iou_eff = iou
        d_geo = 1.0 - iou_eff

        m2 = np.zeros((n_t, n_d), dtype=np.float64)
        if cfg.use_maha_gate or cfg.w_maha > 0.0:
            for i, tr in enumerate(tracks):
                if hasattr(tr.kf, "maha_distance_sq_batch"):
                    m2[i] = tr.kf.maha_distance_sq_batch(db)
                else:
                    for j in range(n_d):
                        m2[i, j] = tr.kf.maha_distance_sq(db[j])
        d_maha = np.minimum(m2 / max(cfg.maha_gate, 1e-6), 1.0)

        d_app = np.zeros((n_t, n_d), dtype=np.float64)
        app_valid = np.zeros((n_t, n_d), dtype=bool)
        app_enabled = self._app_ok and cfg.w_app > 0.0 and self._feat is not None
        if app_enabled:
            det_feat = self._feat[det_ids]
            det_valid = self._feat_valid[det_ids]
            for i, tr in enumerate(tracks):
                if tr.app_bank is not None and tr.app_bank.count > 0:
                    app_sim = tr.app_bank.similarity_vec(det_feat, self.frame_idx)
                    d_app[i] = np.clip(1.0 - app_sim, 0.0, 1.0)
                    app_valid[i] = det_valid
        app_valid_all = app_valid.copy()
        if no_app_on_low_override is None:
            if low_mask is not None and cfg.no_app_on_low:
                app_valid &= ~low_mask[None, :]
        else:
            if low_mask is not None and no_app_on_low_override:
                app_valid &= ~low_mask[None, :]

        d_conf = np.zeros((n_t, n_d), dtype=np.float64)
        det_conf = self._conf[det_ids]
        for i, tr in enumerate(tracks):
            hist = tr.conf_hist
            last = hist[-1]
            pred = float(np.clip(last + (last - hist[-2]), 0.0, 1.0)) if len(hist) >= 2 else last
            d_conf[i] = np.abs(pred - det_conf)

        d_angle = np.zeros((n_t, n_d), dtype=np.float64)
        if cfg.w_angle > 0.0 or cfg.low_app_fusion_mode == "gated_min":
            d_angle = self._angle_dists(tracks, det_ids, tb, db)

        iou_floor = max(cfg.iou_min_gate, float(extra_iou_floor))
        gate = iou >= iou_floor
        if cfg.use_maha_gate:
            gate &= (m2 <= cfg.maha_gate) | (iou >= 0.5)

        def _combine(av):
            num = cfg.w_iou * d_geo
            den = np.full((n_t, n_d), cfg.w_iou, dtype=np.float64)
            if app_enabled:
                num = num + cfg.w_app * d_app * av
                den = den + cfg.w_app * av
            if cfg.w_conf > 0.0:
                num = num + cfg.w_conf * d_conf
                den = den + cfg.w_conf
            if cfg.w_maha > 0.0:
                num = num + cfg.w_maha * d_maha
                den = den + cfg.w_maha
            if cfg.w_angle > 0.0:
                num = num + cfg.w_angle * d_angle
                den = den + cfg.w_angle
            if cfg.normalize_cost_weights:
                out_c = np.where(den > 0.0, num / np.maximum(den, 1e-12), d_geo)
            else:
                out_c = num
            if apply_penalty_low and low_mask is not None and n_d:
                out_c = out_c + np.where(low_mask, cfg.penalty_low, 0.0)[None, :]
            out_c = np.clip(out_c, 0.0, 0.999999)
            return np.where(gate, out_c, 1.0)

        if cfg.low_app_fusion_mode == "inherit":
            return _combine(app_valid), gate
        if cfg.low_app_fusion_mode not in ("min_only", "gated_min"):
            raise ValueError(f"未知 low_app_fusion_mode: {cfg.low_app_fusion_mode!r}")

        lm = np.asarray(low_mask, dtype=bool) if low_mask is not None else None
        av_base = (app_valid_all & ~lm[None, :]) if lm is not None else app_valid_all
        cost_base = _combine(av_base)
        if lm is None or not bool(np.any(lm)):
            return cost_base, gate
        pen = float(cfg.penalty_low) if (apply_penalty_low and low_mask is not None and n_d) else 0.0
        emb_cost = np.where(app_valid_all, d_app + pen, 1.0)
        emb_cost = np.clip(emb_cost, 0.0, 0.999999)
        emb_cost = np.where(gate, emb_cost, 1.0)
        low_comb = np.minimum(cost_base, emb_cost)
        if cfg.low_app_fusion_mode == "gated_min":
            low_comb = np.where(d_angle <= float(cfg.low_app_max_angle_dist), low_comb, cost_base)
        out = cost_base.copy()
        out[:, lm] = low_comb[:, lm]
        return out, gate

    def _angle_dists(self, tracks, det_ids, tb, db):
        cfg = self.cfg
        n_t, n_d = len(tracks), len(det_ids)
        out = np.full((n_t, n_d), 0.5, dtype=np.float64)
        det_c = np.stack([(db[:, 0] + db[:, 2]) * 0.5, (db[:, 1] + db[:, 3]) * 0.5], axis=1)
        tr_c = np.stack([(tb[:, 0] + tb[:, 2]) * 0.5, (tb[:, 1] + tb[:, 3]) * 0.5], axis=1)
        cutoff = self.frame_idx - cfg.angle_dt
        for i, tr in enumerate(tracks):
            hist = tr.obs_history
            win = [(f, b) for f, b in hist if f >= cutoff]
            dvec = None
            if len(win) >= 2:
                b0, b1 = win[0][1], win[-1][1]
                dvec = np.array([(b1[0] + b1[2] - b0[0] - b0[2]) * 0.5,
                                 (b1[1] + b1[3] - b0[1] - b0[3]) * 0.5])
            elif len(hist) >= 2:
                b0, b1 = hist[-2][1], hist[-1][1]
                dvec = np.array([(b1[0] + b1[2] - b0[0] - b0[2]) * 0.5,
                                 (b1[1] + b1[3] - b0[1] - b0[3]) * 0.5])
            else:
                dvec = np.array([tr.kf.x[4], tr.kf.x[5]], dtype=np.float64)
            nrm = float(np.linalg.norm(dvec))
            if nrm < 1e-12:
                continue
            u = dvec / nrm
            to_det = det_c - tr_c[i]
            tn = np.linalg.norm(to_det, axis=1)
            valid = tn >= 1e-12
            cosv = np.zeros(n_d, dtype=np.float64)
            cosv[valid] = (to_det[valid] @ u) / tn[valid]
            out[i] = 0.5 * (1.0 - np.clip(cosv, -1.0, 1.0))
        return out


    def _match_pool(self, tracks, det_ids, max_cost, *, apply_penalty_low=False,
                    low_mask=None, extra_iou_floor=0.0, no_app_on_low_override=None):
        """返回 [(track_local_idx, det_local_idx), ...]。

        hungarian：linear_sum_assignment（无效边 1e6），事后过滤
        gate and cost <= max_cost；consensus_peel：见 _consensus_peel。
        """
        if no_app_on_low_override is not None and self.cfg.low_app_fusion_mode != "inherit":
            raise ValueError("no_app_on_low_override 仅支持 low_app_fusion_mode='inherit'")
        det_ids = np.asarray(det_ids, dtype=int).reshape(-1)
        if not tracks or len(det_ids) == 0:
            return []
        cost, gate = self._build_cost(
            tracks, det_ids,
            apply_penalty_low=apply_penalty_low,
            low_mask=low_mask,
            extra_iou_floor=extra_iou_floor,
            no_app_on_low_override=no_app_on_low_override,
        )
        if self.cfg.assoc_mode == "hungarian":
            big = np.where(gate, cost, 1e6)
            r, c = linear_sum_assignment(big)
            return [(int(i), int(j)) for i, j in zip(r, c)
                    if gate[i, j] and cost[i, j] <= max_cost]
        if self.cfg.assoc_mode == "consensus_peel":
            return [(i, j) for i, j, _ in _consensus_peel(
                cost, gate, max_cost, self.cfg.reduce_step
            )]
        raise ValueError("未知 assoc_mode: %r" % (self.cfg.assoc_mode,))

    def _register(self, tracks, det_ids, pairs, low_mask):
        for i, j in pairs:
            tr = tracks[i]
            if tr.track_id in self._matched:
                continue
            di = int(det_ids[j])
            if di in self._det_matched:
                continue
            is_low = bool(low_mask[j]) if low_mask is not None else False
            self._matched[tr.track_id] = (di, is_low)
            self._det_matched.add(di)

    def _run_ocr(self, mature, high_ids):
        """遮挡恢复：lost 轨用 last_obs 与剩余高分 det 做 IoU 贪心一对一。

        贪心按 (IoU 降序, track_id 升序, det_idx 升序) 排序，确定性强。
        只对本帧开始前已丢失（misses > 0 或 state == "lost"）的成熟轨生效。
        """
        cfg = self.cfg
        lost = [
            tr for tr in mature
            if tr.track_id not in self._matched and (tr.misses > 0 or tr.state == "lost")
        ]
        rem = [int(di) for di in high_ids if di not in self._det_matched]
        if not lost or not rem:
            return
        tb = np.stack([tr.last_obs for tr in lost])
        db = self._xyxy[np.asarray(rem, dtype=int)]
        ious = _iou_matrix(tb, db)
        cand = []
        for i in range(len(lost)):
            for j in range(len(rem)):
                if ious[i, j] >= cfg.ocr_iou_thresh:
                    cand.append((float(ious[i, j]), i, j))
        cand.sort(key=lambda x: (-x[0], lost[x[1]].track_id, rem[x[2]]))
        used_t = set()
        used_d = set()
        for _, i, j in cand:
            tid = lost[i].track_id
            di = rem[j]
            if tid in used_t or di in used_d:
                continue
            used_t.add(tid)
            used_d.add(di)
            self._matched[tid] = (di, False)
            self._det_matched.add(di)

    def _apply_matches(self, prev_tracks, dt):
        """统一执行所有已登记匹配：KF 校正、计数、外观库更新（tid 升序）。

        普通分支：本帧步骤 2 已 predict 过一次，此处直接 correct（
        kalman.correct 内部不调用 predict，时间步守恒）。
        ORU 分支（oru_enabled 且 misses>0）：恢复快照（上次 correct 后），
        重放 misses 次 predict + 插值虚拟观测 correct(r_scale=2.0)，再
        1 次 predict + 真实 correct，总 predict 数 == 正常流程帧数，守恒。
        """
        cfg = self.cfg
        for tr in sorted(prev_tracks, key=lambda t: t.track_id):
            if tr.track_id not in self._matched:
                continue
            di, is_low = self._matched[tr.track_id]
            c = float(self._conf[di])
            box = self._xyxy[di]
            conf_arg = c if cfg.nsa_conf_enabled else None
            if cfg.oru_enabled and tr.misses > 0 and tr.kf_snapshot is not None:
                tr.kf.restore(tr.kf_snapshot)
                for _ in range(int(tr.misses)):
                    tr.kf.predict(dt)
                    vobs = 0.5 * (tr.last_obs + tr.kf.current_xyxy())
                    tr.kf.correct(vobs, r_scale=2.0)
                tr.kf.predict(dt)
                tr.kf.correct(box, conf=conf_arg, r_scale=1.0)
            else:
                tr.kf.correct(box, conf=conf_arg, r_scale=1.0)
            tr.box = tr.kf.current_xyxy()
            tr.predicted_box = tr.box.copy()
            tr.history_count += 1
            tr.misses = 0
            tr.score = c
            tr.conf_hist.append(c)
            del tr.conf_hist[:-_CONF_HIST_MAX]
            tr.obs_history.append((self.frame_idx, tr.box.copy()))
            del tr.obs_history[:-_OBS_HIST_MAX]
            tr.last_obs = box.copy()
            tr.kf_snapshot = tr.kf.snapshot()
            if tr.history_count >= cfg.min_track_len:
                tr.state = "tracked"
            elif tr.state != "tracked":
                tr.state = "new"
            if (self._app_ok and self._feat is not None
                    and self._feat_valid[di] and self._safe_app[di]
                    and (not is_low or cfg.app_update_on_low)):
                if tr.app_bank is None:
                    tr.app_bank = self._make_bank()
                tr.app_bank.add(self._feat[di], c, self.frame_idx)

    def _birth(self, high_ids):
        """出生阶段：剩余高分 det 按 (-conf, det_idx) 依次尝试。

        TAI：tai_active_only=False 时与全部现存 self.tracks 比较（历史默认）；
        True 时只与 misses==0 且 state ∈ {"tracked","new"} 的活跃轨（含本帧刚出生）
        比较。候选与池内轨 IoU >= tai_iou_thresh 时默认抑制出生，除非外观启用、
        候选特征有效、且每一个有重叠的轨（有外观库时）的 raw_max_sim_vec 都
        < tai_app_exempt_sim——无外观库的重叠轨一律不允许豁免（保守拦截）。
        """
        cfg = self.cfg
        cands = [int(di) for di in high_ids if di not in self._det_matched]
        cands.sort(key=lambda di: (-float(self._conf[di]), di))
        for di in cands:
            c = float(self._conf[di])
            if c < self._eff_birth:
                continue
            pool = []
            if cfg.tai_enabled and self.tracks:
                pool = (
                    [tr for tr in self.tracks if tr.misses == 0 and tr.state in ("tracked", "new")]
                    if cfg.tai_active_only else self.tracks
                )
            if pool:
                cand = self._xyxy[di].reshape(1, 4)
                ious = _iou_matrix(cand, np.stack([tr.box for tr in pool]))[0]
                overlappers = [
                    tr for tr, v in zip(pool, ious >= cfg.tai_iou_thresh) if v
                ]
                if overlappers:
                    exempt = False
                    if self._app_ok and self._feat is not None and self._feat_valid[di]:
                        q = self._feat[di].reshape(1, -1)
                        ok = True
                        for tr in overlappers:
                            if tr.app_bank is None or tr.app_bank.count == 0:
                                ok = False
                                break
                            if float(tr.app_bank.raw_max_sim_vec(q)[0]) >= cfg.tai_app_exempt_sim:
                                ok = False
                                break
                        exempt = ok
                    if not exempt:
                        continue
            kf = self._new_kf()
            tr = _CTrack(self._next_id, kf, self._xyxy[di], self.frame_idx, c,
                         cfg.min_track_len)
            self._next_id += 1
            if (self._app_ok and self._feat is not None
                    and self._feat_valid[di] and self._safe_app[di]):
                tr.app_bank = self._make_bank()
                tr.app_bank.add(self._feat[di], c, self.frame_idx)
            self.tracks.append(tr)
