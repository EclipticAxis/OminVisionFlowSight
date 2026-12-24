"""MotCore-V2 尺度自适应阻尼卡尔曼滤波器（clean-room 自写研究原型）。

状态 x 为 8 维 float64 向量::

    [cx, cy, log w, log h, vx, vy, vlogw, vlogh]

其中 cx/cy 为框中心像素坐标，w/h 为像素宽高，vx/vy 为像素/帧速度，
vlogw/vlogh 为 log 尺寸的每帧变化率（无量纲）。

时间单位约定：dt 以“帧间隔”计（dt=1.0 表示 1 帧）。本模块不直接感知
fps；由调用方（tracker）把特征时间尺度换算成帧数后通过
``vel_tau_frames`` 传入（tracker 按自身 fps 换算
``vel_tau_frames = vel_tau_sec * fps``）。

核心机制（阻尼匀速模型）：
- predict 时速度按 ``d = exp(-dt / max(tau, 1e-6))`` 阻尼衰减，
  位置积分项为 ``tau * (1 - d)``，即转移块
  ``A_block = [[1, tau*(1-d)], [0, d]]``（对 4 个 (p, v) 维度对一致）。
- 过程噪声 Q（离散白噪声近似，按目标像素高度 h_px = exp(log h) 缩放）：
    位置标准差 std_pos = q_pos_ratio * h_px * sqrt(dt)
    速度标准差 std_vel = q_vel_ratio * h_px * sqrt(dt)   （像素速度）
    log 尺寸速度标准差 std_vlog = q_vel_ratio * sqrt(dt) （无量纲）
  连续丢失期间（miss_count > 0）位置过程噪声额外放大
  ``(1 + miss_count * 0.1)``，使不确定圈随遮挡增长。
- correct 的观测噪声 R 按观测框像素高 h_obs 缩放：
    位置方差 = (r_pos_ratio * h_obs)^2 * nsa_scale * r_scale + extra_pos_var
    log 尺寸方差 = r_size_ratio^2 * nsa_scale * r_scale
  nsa_scale（仅 nsa_conf_enabled 且传入 conf 时启用，简单单调映射）：
    conf >= 0.6 -> max(1 - conf, 0.2)（conf 高 -> R 缩小）
    conf <  0.6 -> 1.5（conf 低 -> R 放大）
- maha_distance_sq 基于“当前预测状态（尚未 correct）”的新息计算
  nu^T S^{-1} nu，必须在 correct 之前调用。
- apply_gmc 对 cx/cy 位置块与 vx/vy 速度块同时施加 2x2 线性部分
  M_lin，平移项 t 只影响均值；协方差用完整 8x8 线性变换矩阵
  J（位置块与速度块均为 M_lin，其余对角为 1）传播 P <- J P J^T，
  严格等价于线性齐次变换（平移不进协方差）。

尺度动力学消融开关（全部默认关闭；关闭时与历史行为逐位一致）：
- ``scale_q_unit_fix``：修正 Q 的量纲不一致。legacy 行为把像素尺度的
  ``std_pos`` 同时赋给无量纲 log 尺寸位置 q[2]/q[3]（与 ``_R`` 的
  log 尺寸观测方差 ``r_size_ratio^2``、初始 P 的 ``0.1^2`` 不同量纲，
  为复现历史结果默认保持）。True 时 log 尺寸分量改用无量纲
  ``std_size = scale_q_size_ratio * sqrt(dt)
                  * (1 + scale_q_miss_boost * max(miss_count, 0))``。
- ``scale_vel_tau_frames``：尺度速度（vlogw/vlogh）的独立阻尼时间常数
  （帧）。None 或 <=0 时沿用 ``vel_tau_frames``；>0 时仅覆盖
  (log w, vlogw) 与 (log h, vlogh) 两对转移块，像素两对不变：
  ``A[p,v] = tau_s*(1-exp(-dt/tau_s))``、``A[v,v] = exp(-dt/tau_s)``。
- ``nonactive_scale_vel_zero`` + predict 的 ``nonactive`` 标志：非活跃
  （New 未成熟或 Lost）目标在 ``A @ x`` 之前清零尺度速度均值
  ``x[_VLW] = x[_VLH] = 0``，尺寸位置不再漂移；不动 P、不清像素速度。
"""

from __future__ import annotations

import numpy as np

# 状态布局常量
_CX, _CY, _LW, _LH, _VX, _VY, _VLW, _VLH = range(8)
_POS = [_CX, _CY, _LW, _LH]
_VEL = [_VX, _VY, _VLW, _VLH]

_MIN_WH_PX = 2.0
_MAX_WH_PX = 1e6


def _xyxy_to_z(xyxy) -> np.ndarray:
    x1, y1, x2, y2 = [float(v) for v in xyxy]
    w = max(x2 - x1, _MIN_WH_PX)
    h = max(y2 - y1, _MIN_WH_PX)
    return np.array([x1 + 0.5 * w, y1 + 0.5 * h, np.log(w), np.log(h)])


class ScaleDampedKalman:
    """尺度自适应阻尼匀速 KF（8 维，见模块 docstring 的完整公式）。"""

    def __init__(
        self,
        vel_tau_frames: float,
        *,
        q_pos_ratio: float = 0.05,
        q_vel_ratio: float = 0.00625,
        r_pos_ratio: float = 0.05,
        r_size_ratio: float = 0.05,
        nsa_conf_enabled: bool = False,
        scale_q_unit_fix: bool = False,
        scale_q_size_ratio: float = 0.03,
        scale_q_miss_boost: float = 0.1,
        scale_vel_tau_frames: float | None = None,
        nonactive_scale_vel_zero: bool = False,
    ) -> None:
        self.vel_tau_frames = float(vel_tau_frames)
        self.q_pos_ratio = float(q_pos_ratio)
        self.q_vel_ratio = float(q_vel_ratio)
        self.r_pos_ratio = float(r_pos_ratio)
        self.r_size_ratio = float(r_size_ratio)
        self.nsa_conf_enabled = bool(nsa_conf_enabled)
        self.scale_q_unit_fix = bool(scale_q_unit_fix)
        self.scale_q_size_ratio = float(scale_q_size_ratio)
        self.scale_q_miss_boost = float(scale_q_miss_boost)
        self.scale_vel_tau_frames = (
            None if scale_vel_tau_frames is None else float(scale_vel_tau_frames)
        )
        self.nonactive_scale_vel_zero = bool(nonactive_scale_vel_zero)
        self.x = np.zeros(8, dtype=np.float64)
        self.P = np.eye(8, dtype=np.float64)

    # ------------------------------------------------------------------ #
    # 初始化
    # ------------------------------------------------------------------ #
    def initial_state(self, x1: float, y1: float, x2: float, y2: float) -> None:
        """从 xyxy 观测构造初始状态与初始协方差。

        初始 P 对角：位置 (0.1*h)^2（h 为像素高），log 尺寸 0.1^2，
        速度 (q_vel_ratio*10*h)^2（log 尺寸速度 (q_vel_ratio*10)^2）。
        """
        z = _xyxy_to_z((x1, y1, x2, y2))
        self.x = np.zeros(8, dtype=np.float64)
        self.x[_POS] = z
        h_px = float(np.exp(z[3]))
        var_pos = (0.1 * h_px) ** 2
        var_vel = (self.q_vel_ratio * 10.0 * h_px) ** 2
        var_vlog = (self.q_vel_ratio * 10.0) ** 2
        diag = [var_pos, var_pos, 0.1**2, 0.1**2,
                var_vel, var_vel, var_vlog, var_vlog]
        self.P = np.diag(np.array(diag, dtype=np.float64))

    # ------------------------------------------------------------------ #
    # 预测
    # ------------------------------------------------------------------ #
    def predict(
        self, dt: float = 1.0, miss_count: int = 0, nonactive: bool = False
    ) -> np.ndarray:
        """阻尼匀速预测，返回当前预测 xyxy。

        miss_count：连续丢失帧数（非本帧新增 miss），用于放大位置过程噪声。
        nonactive：调用方标记本帧该目标非活跃（New 未成熟或 Lost）。仅当
            ``nonactive_scale_vel_zero=True`` 时，在 ``A @ x`` 之前清零尺度
            速度均值（vlogw/vlogh），尺寸位置不再漂移；不动 P、不清像素速度。
            开关关闭（默认）时该参数不改变任何数值。
        """
        dt = max(float(dt), 1e-6)
        tau = max(self.vel_tau_frames, 1e-6)
        d = float(np.exp(-dt / tau))
        a = tau * (1.0 - d)  # 恒速在 dt 内经阻尼后的积分位移

        A = np.eye(8, dtype=np.float64)
        for p, v in zip(_POS, _VEL):
            A[p, v] = a
            A[v, v] = d
        if self.scale_vel_tau_frames is not None and self.scale_vel_tau_frames > 0:
            # 尺度速度（vlogw/vlogh）独立阻尼时间常数：仅覆盖 (log w, vlogw)
            # 与 (log h, vlogh) 两对转移块，像素两对保持上面的 a/d。
            tau_s = max(float(self.scale_vel_tau_frames), 1e-6)
            d_s = float(np.exp(-dt / tau_s))
            a_s = tau_s * (1.0 - d_s)
            A[_LW, _VLW] = a_s
            A[_VLW, _VLW] = d_s
            A[_LH, _VLH] = a_s
            A[_VLH, _VLH] = d_s
        if self.nonactive_scale_vel_zero and nonactive:
            # 非活跃轨只清零尺度速度均值（不改 P、不动协方差对称性）。
            self.x[_VLW] = 0.0
            self.x[_VLH] = 0.0
        self.x = A @ self.x
        self.P = A @ self.P @ A.T

        h_px = float(np.exp(self.x[_LH]))
        miss_boost = 1.0 + max(int(miss_count), 0) * 0.1
        std_pos = self.q_pos_ratio * h_px * np.sqrt(dt) * miss_boost
        std_vel = self.q_vel_ratio * h_px * np.sqrt(dt)
        std_vlog = self.q_vel_ratio * np.sqrt(dt)
        if self.scale_q_unit_fix:
            # 量纲修正：log 尺寸位置用无量纲标准差（与 R / 初始 P 量纲一致）。
            std_size = (
                float(self.scale_q_size_ratio)
                * np.sqrt(dt)
                * (1.0 + float(self.scale_q_miss_boost) * max(int(miss_count), 0))
            )
            q = np.array(
                [std_pos, std_pos, std_size, std_size,
                 std_vel, std_vel, std_vlog, std_vlog], dtype=np.float64
            )
        else:
            q = np.array(
                [std_pos, std_pos, std_pos, std_pos,
                 std_vel, std_vel, std_vlog, std_vlog], dtype=np.float64
            )
        self.P = self.P + np.diag(q * q)

        # 防退化：限制 log w / log h 合理范围
        self.x[_LW] = float(np.clip(self.x[_LW], np.log(_MIN_WH_PX), np.log(_MAX_WH_PX)))
        self.x[_LH] = float(np.clip(self.x[_LH], np.log(_MIN_WH_PX), np.log(_MAX_WH_PX)))
        return self.current_xyxy()

    # ------------------------------------------------------------------ #
    # 观测
    # ------------------------------------------------------------------ #
    def _R(self, h_obs: float, conf, r_scale: float, extra_pos_var: float) -> np.ndarray:
        nsa = 1.0
        if self.nsa_conf_enabled and conf is not None:
            c = float(conf)
            nsa = max(1.0 - c, 0.2) if c >= 0.6 else 1.5
        r = np.zeros(4, dtype=np.float64)
        r[0] = r[1] = (self.r_pos_ratio * h_obs) ** 2 * nsa * r_scale + float(extra_pos_var)
        r[2] = r[3] = self.r_size_ratio**2 * nsa * r_scale
        return r

    @staticmethod
    def _H() -> np.ndarray:
        H = np.zeros((4, 8), dtype=np.float64)
        H[0, _CX] = H[1, _CY] = H[2, _LW] = H[3, _LH] = 1.0
        return H

    def _innovation(self, meas_xyxy, r_scale: float, extra_pos_var: float = 0.0):
        z = _xyxy_to_z(meas_xyxy)
        h_obs = float(np.exp(z[3]))
        H = self._H()
        nu = z - H @ self.x
        S = H @ self.P @ H.T + np.diag(self._R(h_obs, None, r_scale, extra_pos_var))
        return nu, S

    def maha_distance_sq(self, meas_xyxy, r_scale: float = 1.0) -> float:
        """基于当前预测状态（尚未 correct）的新息计算马氏距离平方。"""
        nu, S = self._innovation(meas_xyxy, r_scale)
        return float(nu @ np.linalg.solve(S, nu))

    def maha_distance_sq_batch(
        self,
        meas_xyxy_batch: np.ndarray,
        r_scale: float | np.ndarray = 1.0,
    ) -> np.ndarray:
        """批量版 maha_distance_sq：一次计算 N 个观测框的 νᵀS⁻¹ν。

        输入 (N, 4) xyxy 观测框，返回 (N,) 马氏距离平方。数学公式与
        单值版 maha_distance_sq（r_scale 标量、conf=None 即 nsa=1.0、
        extra_pos_var=0.0）逐元素等价，仅浮点累加顺序可能差 ~1e-15。

        实现要点（与 _innovation 严格同式）：
        - z 向量化：w/h 逐行 max(_, _MIN_WH_PX)，中心与 log 尺寸；
        - R 每行按 h_obs=exp(z[:,3]) 构造，r_scale 支持标量或 (N,) 数组；
        - H 为选择矩阵，H P Hᵀ == P[_POS][:, _POS]，H x == x[_POS]，
          逐元素加法顺序保持一致（diag 先加 P 对角再加 R）。
        """
        Z = np.asarray(meas_xyxy_batch, dtype=np.float64).reshape(-1, 4)
        n = Z.shape[0]
        if n == 0:
            return np.zeros(0, dtype=np.float64)
        x1, y1, x2, y2 = Z[:, 0], Z[:, 1], Z[:, 2], Z[:, 3]
        w = np.maximum(x2 - x1, _MIN_WH_PX)
        h = np.maximum(y2 - y1, _MIN_WH_PX)
        z = np.stack(
            [x1 + 0.5 * w, y1 + 0.5 * h, np.log(w), np.log(h)], axis=1
        )
        h_obs = np.exp(z[:, 3])
        # conf=None → nsa=1.0；extra_pos_var=0.0（与 _innovation 默认一致）
        rs = np.broadcast_to(np.asarray(r_scale, dtype=np.float64).reshape(-1), (n,))
        r = np.empty((n, 4), dtype=np.float64)
        rp = (self.r_pos_ratio * h_obs) ** 2 * rs
        r[:, 0] = rp
        r[:, 1] = rp
        rsz = self.r_size_ratio**2 * rs
        r[:, 2] = rsz
        r[:, 3] = rsz
        nu = z - self.x[_POS]  # H @ x == x[_POS]
        # _POS == [0,1,2,3]，切片与 np.ix_ 选择结果逐元素相同
        S = np.broadcast_to(self.P[:4, :4], (n, 4, 4)).copy()
        diag = np.arange(4)
        S[:, diag, diag] += r
        sol = np.linalg.solve(S, nu[:, :, None])
        return (nu * sol[:, :, 0]).sum(axis=1)

    def gate_pass(self, meas_xyxy, maha_gate: float, use_maha_gate: bool) -> bool:
        if not use_maha_gate:
            return True
        return self.maha_distance_sq(meas_xyxy) <= float(maha_gate)

    def correct(
        self,
        meas_xyxy,
        conf: float | None = None,
        r_scale: float = 1.0,
        extra_pos_var: float = 0.0,
    ) -> np.ndarray:
        """标准 KF 观测更新（Joseph 形式保持对称正定），返回 corrected xyxy。"""
        z = _xyxy_to_z(meas_xyxy)
        h_obs = float(np.exp(z[3]))
        H = self._H()
        R = np.diag(self._R(h_obs, conf, r_scale, extra_pos_var))
        nu = z - H @ self.x
        S = H @ self.P @ H.T + R
        K = np.linalg.solve(S.T, (self.P @ H.T).T).T  # P H^T S^{-1}
        self.x = self.x + K @ nu
        I_KH = np.eye(8) - K @ H
        self.P = I_KH @ self.P @ I_KH.T + K @ R @ K.T  # Joseph form
        self.P = 0.5 * (self.P + self.P.T)
        self.x[_LW] = float(np.clip(self.x[_LW], np.log(_MIN_WH_PX), np.log(_MAX_WH_PX)))
        self.x[_LH] = float(np.clip(self.x[_LH], np.log(_MIN_WH_PX), np.log(_MAX_WH_PX)))
        return self.current_xyxy()

    # ------------------------------------------------------------------ #
    # GMC 相机运动补偿
    # ------------------------------------------------------------------ #
    def apply_gmc(self, M_2x3) -> None:
        """对位置与速度施加 2x3 相似矩阵 M = [M_lin | t]。

        均值：pos <- M_lin @ pos + t；vel <- M_lin @ vel（log 尺寸不变，
        假设尺度≈1）。协方差：完整 8x8 线性变换 J（cx,cy 行块与 vx,vy 行块
        均为 M_lin，其余对角为 1），P <- J P J^T。平移项 t 只影响均值。
        """
        M = np.asarray(M_2x3, dtype=np.float64).reshape(2, 3)
        M_lin = M[:, :2]
        t = M[:, 2]
        self.x[_CX:_CY + 1] = M_lin @ self.x[_CX:_CY + 1] + t
        self.x[_VX:_VY + 1] = M_lin @ self.x[_VX:_VY + 1]
        J = np.eye(8, dtype=np.float64)
        J[_CX:_CY + 1, _CX:_CY + 1] = M_lin
        J[_VX:_VY + 1, _VX:_VY + 1] = M_lin
        self.P = J @ self.P @ J.T
        self.P = 0.5 * (self.P + self.P.T)

    # ------------------------------------------------------------------ #
    # 工具
    # ------------------------------------------------------------------ #
    def current_xyxy(self) -> np.ndarray:
        cx, cy, lw, lh = self.x[_CX], self.x[_CY], self.x[_LW], self.x[_LH]
        w, h = float(np.exp(lw)), float(np.exp(lh))
        return np.array([cx - 0.5 * w, cy - 0.5 * h, cx + 0.5 * w, cy + 0.5 * h])

    def snapshot(self) -> dict:
        """深拷贝快照（供 ORU 回放）。"""
        return {"x": self.x.copy(), "P": self.P.copy()}

    def restore(self, snap: dict) -> None:
        self.x = np.array(snap["x"], dtype=np.float64, copy=True)
        self.P = np.array(snap["P"], dtype=np.float64, copy=True)
def maha_distance_sq_multi(
    kfs: "list[ScaleDampedKalman]",
    meas_xyxy_batch: np.ndarray,
    r_scale: float | np.ndarray = 1.0,
) -> np.ndarray:
    """跨多个滤波器批量计算马氏距离：返回 (len(kfs), N) 矩阵。

    每个 (滤波器, 观测) 元素的公式与单值版 maha_distance_sq
    （conf=None、extra_pos_var=0.0）逐元素一致，全部 4x4 新息协方差
    一次性交给一次 np.linalg.solve 批量 LU 求解（每个矩阵仍走相同
    LAPACK 路径，结果与逐次调用逐位相同），避免逐滤波器的调度开销。
    """
    Z = np.asarray(meas_xyxy_batch, dtype=np.float64).reshape(-1, 4)
    n_kf, n = len(kfs), Z.shape[0]
    if n_kf == 0 or n == 0:
        return np.zeros((n_kf, n), dtype=np.float64)
    x1, y1, x2, y2 = Z[:, 0], Z[:, 1], Z[:, 2], Z[:, 3]
    w = np.maximum(x2 - x1, _MIN_WH_PX)
    h = np.maximum(y2 - y1, _MIN_WH_PX)
    z = np.stack([x1 + 0.5 * w, y1 + 0.5 * h, np.log(w), np.log(h)], axis=1)
    h_obs = np.exp(z[:, 3])
    rs = np.broadcast_to(np.asarray(r_scale, dtype=np.float64).reshape(-1), (n,))

    # 全向量化构建（逐元素运算顺序与单值版逐位一致）：
    # nu[k,i] = z[i] - x_k[_POS]；S[k,i] = P_k[:4,:4] + diag(r_k[i])
    x_stack = np.stack([kf.x[_POS] for kf in kfs])  # (n_kf, 4)
    nu = z[None, :, :] - x_stack[:, None, :]  # (n_kf, n, 4)
    P_stack = np.stack([kf.P[:4, :4] for kf in kfs])  # (n_kf, 4, 4)
    S = np.broadcast_to(P_stack[:, None, :, :], (n_kf, n, 4, 4)).copy()
    ratio_pos = np.asarray([kf.r_pos_ratio for kf in kfs], dtype=np.float64).reshape(-1, 1)
    ratio_size = np.asarray([kf.r_size_ratio for kf in kfs], dtype=np.float64).reshape(-1, 1)
    # rp[k,i] = (ratio_pos_k * h_obs_i)**2 * rs_i（与单值版同序）
    rp = (ratio_pos * h_obs[None, :]) ** 2 * rs[None, :]
    rsz = (ratio_size**2) * rs[None, :]
    S[:, :, 0, 0] += rp
    S[:, :, 1, 1] += rp
    S[:, :, 2, 2] += rsz
    S[:, :, 3, 3] += rsz
    sol = np.linalg.solve(S, nu[:, :, :, None])
    return (nu * sol[:, :, :, 0]).sum(axis=2)
