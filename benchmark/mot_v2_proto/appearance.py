"""MotCore-V2 多原型时序老化外观记忆（clean-room 自写研究原型）。

AppearanceMemory 维护 K 个 L2 归一化原型向量，替代单 EMA 均值的
朝向/姿态坍缩：

- 写入 add_or_update(vec, frame_idx)：vec 先 L2 归一化；库空则新建；
  否则找余弦相似度最高的原型 j：
    * sim_j >= 0.85（MATCH_SIM_THRESH）：EMA 更新 p_j 后归一化，
      有效权重 w_j 提升（w_j <- min(1, w_j + 0.25)）；
    * 否则库未满则新增原型（权重 1.0）；
    * 库满则替换最久未更新（last_seen_frame 最旧）的原型。
- 老化 decay(dt=1)：每个原型有效权重按 w <- max(0.05, w * age_decay^dt)
  指数衰减（age_decay 为“每帧保留率”，默认 0.995）。
- 匹配 similarity(query)：各原型余弦相似度（负值截断为 0）按有效权重
  加权取 max，即 max_j (w_j_eff * max(0, cos_j))，裁剪到 [0, 1]。
  单原型且权重 1.0 时退化为标准余弦相似度。
- raw_max_sim(query)：不带时间衰减权重的最大余弦相似度
  max_j max(0, cos_j)，供 TAI 豁免 / 重分配等“外观身份证据”判定。
"""

from __future__ import annotations

import numpy as np

MATCH_SIM_THRESH = 0.85
WEIGHT_FLOOR = 0.05
WEIGHT_HIT_BOOST = 0.25


def l2_normalize(vec: np.ndarray) -> np.ndarray:
    v = np.asarray(vec, dtype=np.float64).reshape(-1)
    n = float(np.linalg.norm(v))
    if n < 1e-12:
        return v.copy()
    return v / n


def cosine_sim(a, b) -> float:
    """两个向量的余弦相似度（任一向量近零范数时返回 0.0）。"""
    va = np.asarray(a, dtype=np.float64).reshape(-1)
    vb = np.asarray(b, dtype=np.float64).reshape(-1)
    na, nb = float(np.linalg.norm(va)), float(np.linalg.norm(vb))
    if na < 1e-12 or nb < 1e-12:
        return 0.0
    return float(np.dot(va, vb) / (na * nb))


class AppearanceMemory:
    """K 原型时序老化外观库（详见模块 docstring）。"""

    def __init__(self, bank_size: int = 4, ema: float = 0.9, age_decay: float = 0.995) -> None:
        self.bank_size = int(bank_size)
        self.ema = float(ema)
        self.age_decay = float(age_decay)
        self.protos: list[np.ndarray] = []
        self.weights: list[float] = []
        self.last_seen_frame: list[int] = []
        self.hit_count: list[int] = []

    def __len__(self) -> int:
        return len(self.protos)

    def decay(self, dt: float = 1.0) -> None:
        """时序老化：w_j <- max(WEIGHT_FLOOR, w_j * age_decay^dt)。"""
        factor = self.age_decay ** float(dt)
        self.weights = [max(WEIGHT_FLOOR, w * factor) for w in self.weights]

    def _sims(self, vec_norm: np.ndarray) -> np.ndarray:
        if not self.protos:
            return np.zeros(0, dtype=np.float64)
        M = np.stack(self.protos)
        return M @ vec_norm

    def add_or_update(self, vec, frame_idx: int) -> None:
        v = l2_normalize(np.asarray(vec))
        if self.protos:
            sims = self._sims(v)
            j = int(np.argmax(sims))
            if sims[j] >= MATCH_SIM_THRESH:
                p = self.ema * self.protos[j] + (1.0 - self.ema) * v
                self.protos[j] = l2_normalize(p)
                self.weights[j] = min(1.0, self.weights[j] + WEIGHT_HIT_BOOST)
                self.last_seen_frame[j] = int(frame_idx)
                self.hit_count[j] += 1
                return
            if len(self.protos) < self.bank_size:
                self.protos.append(v)
                self.weights.append(1.0)
                self.last_seen_frame.append(int(frame_idx))
                self.hit_count.append(1)
                return
            j = int(np.argmin(np.array(self.last_seen_frame)))
            self.protos[j] = v
            self.weights[j] = 1.0
            self.last_seen_frame[j] = int(frame_idx)
            self.hit_count[j] = 1
            return
        self.protos.append(v)
        self.weights.append(1.0)
        self.last_seen_frame.append(int(frame_idx))
        self.hit_count.append(1)

    def similarity(self, query_vec) -> float:
        """带时序老化权重的匹配相似度 max_j (w_j * max(0, cos_j))，∈[0,1]。"""
        if not self.protos:
            return 0.0
        v = l2_normalize(np.asarray(query_vec))
        sims = np.clip(self._sims(v), 0.0, 1.0)
        w = np.asarray(self.weights, dtype=np.float64)
        return float(np.max(w * sims))

    def raw_max_sim(self, query_vec) -> float:
        """不带时间衰减惩罚的最大余弦相似度 max_j max(0, cos_j)，∈[0,1]。"""
        if not self.protos:
            return 0.0
        v = l2_normalize(np.asarray(query_vec))
        sims = np.clip(self._sims(v), 0.0, 1.0)
        return float(np.max(sims))

    def _normalized_queries(self, feat_matrix: np.ndarray) -> np.ndarray:
        """(M, D) 查询矩阵 → L2 归一化（零向量行保持全零，同 l2_normalize）。"""
        Q = np.asarray(feat_matrix, dtype=np.float64)
        if Q.ndim == 1:
            Q = Q.reshape(1, -1)
        if Q.shape[0] == 0:
            return Q.reshape(0, Q.shape[-1] if Q.ndim == 2 else 0)
        qn = np.linalg.norm(Q, axis=1)
        qn = np.where(qn < 1e-12, 1.0, qn)
        return Q / qn[:, None]

    def similarity_vec(self, feat_matrix: np.ndarray) -> np.ndarray:
        """批量版 similarity：返回 (M,) 的 max_j (w_j * max(0, cos_j))。

        输入 (M, D) 查询矩阵（可含零向量行，其列结果为 0.0，与单值版
        l2_normalize 对零向量返回原向量后 dot=0 的行为一致），一次性
        矩阵乘法算 K 个原型 × M 个查询的余弦相似度 (K, M)，再按现有
        加权取 max 公式逐列计算。数学公式与 similarity 完全等价。
        """
        Qn = self._normalized_queries(feat_matrix)
        m = Qn.shape[0]
        if not self.protos:
            return np.zeros(m, dtype=np.float64)
        M = np.stack(self.protos)
        sims = np.clip(M @ Qn.T, 0.0, 1.0)  # (K, M)
        w = np.asarray(self.weights, dtype=np.float64)
        return np.max(w[:, None] * sims, axis=0)

    def raw_max_sim_vec(self, feat_matrix: np.ndarray) -> np.ndarray:
        """批量版 raw_max_sim：返回 (M,) 的 max_j max(0, cos_j)。"""
        Qn = self._normalized_queries(feat_matrix)
        m = Qn.shape[0]
        if not self.protos:
            return np.zeros(m, dtype=np.float64)
        M = np.stack(self.protos)
        sims = np.clip(M @ Qn.T, 0.0, 1.0)  # (K, M)
        return np.max(sims, axis=0)


def batch_cosine_sim_matrix(bank_queries, det_feats) -> np.ndarray:
    """行向量为 query、列向量为 det 的余弦相似度矩阵（负值截断为 0）。

    bank_queries 元素可为 AppearanceMemory 或向量（向量按整库 raw_max_sim
    语义处理时调用方自行决定；本函数要求传入已归一化的 2D 向量矩阵）。
    """
    Q = np.asarray(bank_queries, dtype=np.float64)
    D = np.asarray(det_feats, dtype=np.float64)
    if Q.ndim == 1:
        Q = Q.reshape(1, -1)
    if D.ndim == 1:
        D = D.reshape(1, -1)
    qn = np.linalg.norm(Q, axis=1, keepdims=True)
    dn = np.linalg.norm(D, axis=1, keepdims=True)
    qn = np.where(qn < 1e-12, 1.0, qn)
    dn = np.where(dn < 1e-12, 1.0, dn)
    S = (Q / qn) @ (D / dn).T
    return np.clip(S, 0.0, 1.0)
def batched_bank_similarity(
    mems: "list[AppearanceMemory]",
    feat_matrix: np.ndarray,
    weighted: bool = True,
) -> np.ndarray:
    """多个外观库对同一查询矩阵的批量相似度，返回 (len(mems), M)。

    第 k 行等价于对 mems[k] 逐列调用 similarity（weighted=True）或
    raw_max_sim（weighted=False）：所有库的原型拼接成 (K_tot, D) 后一次
    矩阵乘法得余弦相似度，再按每库行段做 max 归约（maximum 为精确运算，
    无浮点累加顺序差异，结果与逐库调用逐位一致）。各库须非空。
    """
    Q = np.asarray(feat_matrix, dtype=np.float64)
    if Q.ndim == 1:
        Q = Q.reshape(1, -1)
    m = Q.shape[0]
    if not mems:
        return np.zeros((0, m), dtype=np.float64)
    qn = np.linalg.norm(Q, axis=1)
    qn = np.where(qn < 1e-12, 1.0, qn)
    Qn = Q / qn[:, None]
    P_cat = np.concatenate([np.stack(mem.protos) for mem in mems])  # (K_tot, D)
    sims = np.clip(P_cat @ Qn.T, 0.0, 1.0)  # (K_tot, M)
    counts = np.asarray([len(mem) for mem in mems], dtype=np.int64)
    starts = np.zeros(len(mems), dtype=np.int64)
    np.cumsum(counts[:-1], out=starts[1:])
    if weighted:
        w_cat = np.concatenate([
            np.asarray(mem.weights, dtype=np.float64) for mem in mems
        ])
        vals = w_cat[:, None] * sims
    else:
        vals = sims
    return np.maximum.reduceat(vals, starts, axis=0)  # (len(mems), M)
