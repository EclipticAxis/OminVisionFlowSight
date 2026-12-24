"""Causal online confidence-score self-calibration (clean-room, float64 NumPy).

Purpose: detection confidence scales differ drastically across datasets, scenes,
and detector backends (e.g. public detections concentrated near 1.0, private
detections on dense scenes concentrated at 0.05~0.3). Fixed absolute cutoffs are
fragile. This calibrator maintains an exponentially decayed histogram of observed
detection confidence and applies Otsu's maximum-between-class-variance split to
estimate the boundary between low-score background/partial noise and higher-score
true candidate mass, then derives coherent high / birth / low thresholds.

Causality contract:
- On each frame ``next_thresholds(confs)`` computes thresholds from histogram
  statistics accumulated BEFORE frame ``t`` and only then ingests frame ``t``
  detections into the histogram (except the very first non-empty frame, which seeds
  the initial histogram causally at frame 1).
- Pure float64 deterministic arithmetic; no randomness, no future frames, no GT.
"""
from __future__ import annotations

import numpy as np


class CausalScoreCalibrator:
    """Online Otsu + two-cluster-mean anchored calibrator.

    Otsu split separates the low-confidence (noise/background tail) cluster from
    the higher-confidence candidate cluster. Thresholds are placed at fractional
    positions along the segment [mu_low, mu_high] between the two cluster means,
    which adapts both to noise level and to detector confidence scale.
    """

    def __init__(
        self,
        *,
        bins: int = 64,
        half_life_sec: float = 2.0,
        fps: float = 30.0,
        alpha: float = 0.05,
        high_ratio: float = 0.50,
        birth_ratio: float = 0.65,
        low_ratio: float = 0.35,
        min_thr: float = 0.05,
        max_thr: float = 0.90,
    ) -> None:
        self.bins = int(bins)
        if self.bins < 4:
            raise ValueError("bins must be >= 4")
        self.half_life_sec = float(half_life_sec)
        self.fps = float(fps) if fps and fps > 0 else 30.0
        self.alpha = float(alpha)
        # high_ratio / birth_ratio are positions along [mu_low, mu_high]; low_ratio
        # scales track_low relative to track_high for the second pass.
        self.high_pos = float(high_ratio)
        self.birth_pos = float(birth_ratio)
        self.low_ratio = float(low_ratio)
        self.min_thr = float(min_thr)
        self.max_thr = float(max_thr)
        self.hist = np.zeros(self.bins, dtype=np.float64)
        self.split = float(0.5 * (self.min_thr + self.max_thr))
        self.sm_hi = 0.5
        self.sm_birth = 0.65
        self.sm_low = 0.15
        self.seeded = False

    def reset(self) -> None:
        self.hist[:] = 0.0
        self.split = float(0.5 * (self.min_thr + self.max_thr))
        self.sm_hi = 0.5
        self.sm_birth = 0.65
        self.sm_low = 0.15
        self.seeded = False

    def _raw_thresholds(self) -> tuple[float, float, float]:
        total = float(np.sum(self.hist))
        if total <= 1e-12:
            s = 0.5 * (self.min_thr + self.max_thr)
            return s, s, s * self.low_ratio
        p = self.hist / total
        k = self.bins
        centers = (np.arange(k, dtype=np.float64) + 0.5) / k
        w = np.cumsum(p)[:-1]
        m = np.cumsum(p * centers)[:-1]
        mu = float(np.sum(p * centers))
        denom = w * (1.0 - w)
        sigma_b2 = np.zeros(k - 1, dtype=np.float64)
        valid = denom > 1e-12
        diff = mu * w - m
        sigma_b2[valid] = (diff[valid] * diff[valid]) / denom[valid]
        best = int(np.argmax(sigma_b2))
        w0 = float(np.sum(p[: best + 1]))
        w1 = float(np.sum(p[best + 1 :]))
        if w0 > 1e-12 and w1 > 1e-12:
            mu_low = float(np.sum(p[: best + 1] * centers[: best + 1]) / w0)
            mu_high = float(np.sum(p[best + 1 :] * centers[best + 1 :]) / w1)
        else:
            # Degenerate single-cluster (e.g. constant score or narrow peak):
            # anchor around overall mean with modest spread rather than 0.
            mu_all = float(np.sum(p * centers))
            mu_low = max(0.0, mu_all * 0.85)
            mu_high = min(1.0, max(mu_all, mu_all * 1.15))
        if mu_high < mu_low:
            mu_low, mu_high = mu_high, mu_low
        gap = max(mu_high - mu_low, 1e-4)
        hi = mu_low + self.high_pos * gap
        birth = mu_low + self.birth_pos * gap
        low = hi * self.low_ratio
        return hi, birth, low

    def next_thresholds(self, confs, dt: float = 1.0) -> tuple[float, float, float]:
        """Compute (track_high, birth, track_low) causally and ingest confs.

        Histogram uses exponential forgetting with half-life `half_life_sec`.
        Thresholds are computed from t-1 state before ingesting frame t.
        """
        c = np.asarray(confs, dtype=np.float64).reshape(-1)
        c = c[np.isfinite(c)]
        c = np.clip(c, 0.0, 1.0)
        a = min(max(self.alpha, 0.0), 1.0)

        if not self.seeded:
            if c.size > 0:
                idx = np.minimum((c * self.bins).astype(np.int64), self.bins - 1)
                np.add.at(self.hist, idx, 1.0)
                self.seeded = True
            hi, birth, low = self._raw_thresholds()
            self.sm_hi, self.sm_birth, self.sm_low = hi, birth, low
        else:
            hi, birth, low = self._raw_thresholds()
            self.sm_hi = (1.0 - a) * self.sm_hi + a * hi
            self.sm_birth = (1.0 - a) * self.sm_birth + a * birth
            self.sm_low = (1.0 - a) * self.sm_low + a * low
            hl_frames = max(1e-6, self.half_life_sec * self.fps)
            decay = float(0.5 ** (float(dt) / hl_frames))
            self.hist *= decay
            if c.size > 0:
                idx = np.minimum((c * self.bins).astype(np.int64), self.bins - 1)
                np.add.at(self.hist, idx, 1.0)

        hi_out = float(np.clip(self.sm_hi, self.min_thr, self.max_thr))
        birth_out = float(np.clip(max(self.sm_birth, hi_out), hi_out, self.max_thr))
        low_out = float(min(max(0.0, self.sm_low), hi_out * 0.95))
        self.split = hi_out
        return hi_out, birth_out, low_out
