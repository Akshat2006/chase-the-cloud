"""M4: split-conformal calibration of any forecaster's intervals and storm probabilities.

Fitted on Val, checked on Test (Milestone 5: coverage within +-3% of the target).

Intervals: for an ensemble (M members) the raw interval is its central (1 - alpha) range; a deterministic
forecast gives a zero-width interval at the forecast. The conformity score of an observed pixel is
  s = max(lo - y, y - hi)      (> 0 outside the interval, < 0 inside)
and per lead time the calibrated interval is [lo - c, hi + c] with c the ceil((n + 1)(1 - alpha)) / n
empirical quantile of the Val scores (split conformal, CQR-style). Pixels are scored on a sub-grid
(every `sub`-th pixel) to bound memory; neighbouring pixels are correlated, so the guarantee is marginal
over forecasts and holds only as far as Test resembles Val (both are monsoon weeks).

Probabilities: P(Tb < 235 K) from the member fraction k/M is recalibrated per lead by histogram binning on
Val (observed frequency for each k, Laplace-smoothed). Reported: Brier score raw vs calibrated.
"""
from __future__ import annotations

import numpy as np


class ConformalCollector:
    def __init__(self, n_lead: int, n_members: int, alpha: float = 0.1, thr_k: float = 235.0, sub: int = 4,
                 calib: dict | None = None):
        self.L, self.M, self.alpha, self.thr, self.sub = n_lead, n_members, alpha, thr_k, sub
        self.scores = [[] for _ in range(n_lead)]
        self.counts = np.zeros((n_lead, n_members + 1))
        self.hits = np.zeros((n_lead, n_members + 1))
        self.calib = calib
        z = np.zeros(n_lead)
        self.n, self.cov_raw, self.cov_cal, self.width_cal = z.copy(), z.copy(), z.copy(), z.copy()
        self.brier_raw, self.brier_cal = z.copy(), z.copy()

    def _interval(self, ens: np.ndarray):
        if len(ens) == 1:
            return ens[0], ens[0]
        return (np.quantile(ens, self.alpha / 2, axis=0, method="linear"),
                np.quantile(ens, 1 - self.alpha / 2, axis=0, method="linear"))

    def update(self, ens: np.ndarray, target: np.ndarray, target_valid: np.ndarray) -> None:
        """ens (M, L, H, W), target (L, H, W) in K."""
        s = self.sub
        e, y = ens[:, :, ::s, ::s], target[:, ::s, ::s]
        lo, hi = self._interval(e)
        k = (e < self.thr).sum(0)                       # members below the threshold, 0..M
        for l in range(min(self.L, len(y))):
            if not target_valid[l]:
                continue
            ok = np.isfinite(y[l])
            if not ok.any():
                continue
            sc = np.maximum(lo[l] - y[l], y[l] - hi[l])[ok]
            obs = (y[l] < self.thr)[ok]
            kl = k[l][ok]
            self.scores[l].append(sc.astype(np.float32))
            np.add.at(self.counts[l], kl, 1)
            np.add.at(self.hits[l], kl, obs)
            if self.calib is not None:
                c = self.calib["c"][l]
                p_raw = kl / self.M
                p_cal = np.asarray(self.calib["p"][l])[kl]
                self.n[l] += ok.sum()
                self.cov_raw[l] += (sc <= 0).sum()
                self.cov_cal[l] += (sc <= c).sum()
                self.width_cal[l] += ((hi[l] - lo[l])[ok] + 2 * c).sum()
                self.brier_raw[l] += ((p_raw - obs) ** 2).sum()
                self.brier_cal[l] += ((p_cal - obs) ** 2).sum()

    def fit(self) -> dict:
        c = []
        for l in range(self.L):
            sc = np.concatenate(self.scores[l]) if self.scores[l] else np.zeros(1, np.float32)
            n = len(sc)
            q = min(1.0, np.ceil((n + 1) * (1 - self.alpha)) / n)
            c.append(float(np.quantile(sc, q, method="higher")))
        p = (self.hits + 1) / (self.counts + 2)                 # Laplace-smoothed observed frequency per k
        return {"alpha": self.alpha, "thr_k": self.thr, "n_members": self.M, "sub": self.sub,
                "c": c, "p": p.round(5).tolist(), "n_scores": [int(sum(len(a) for a in s)) for s in self.scores]}

    def report(self) -> list[dict]:
        if self.calib is None:
            raise ValueError("report() needs a calibration fitted on Val")
        n = np.maximum(self.n, 1)
        return [{"lead_idx": l, "target_coverage": 1 - self.alpha, "coverage_raw": float(self.cov_raw[l] / n[l]),
                 "coverage_conformal": float(self.cov_cal[l] / n[l]), "width_conformal_k": float(self.width_cal[l] / n[l]),
                 "brier_raw": float(self.brier_raw[l] / n[l]), "brier_cal": float(self.brier_cal[l] / n[l])}
                for l in range(self.L)]
