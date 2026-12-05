"""Verification metrics on un-normalised Tb (K). Events are *cold* pixels: Tb < threshold.

Conventions
- Pointwise metrics (MAE/RMSE) use the ensemble mean.
- Categorical metrics and FSS are computed per member and the counts pooled over members.
- Fair CRPS (Ferro 2014): mean|X_i - y| - sum_{i,j}|X_i - X_j| / (2 M (M-1)); equals MAE for M = 1.
- Spread-skill ratio uses the finite-ensemble correction sqrt((M+1)/M) (Fortin et al. 2014).
"""
from __future__ import annotations

import numpy as np
from scipy import ndimage


# ---------------------------------------------------------------- pure functions
def contingency(fc: np.ndarray, obs: np.ndarray, thr: float) -> tuple[int, int, int, int]:
    """Hits, misses, false alarms, correct negatives for event Tb < thr (NaN obs ignored)."""
    ok = np.isfinite(obs) & np.isfinite(fc)
    f, o = (fc < thr) & ok, (obs < thr) & ok
    hits = int(np.sum(f & o))
    misses = int(np.sum(~f & o))
    fa = int(np.sum(f & ~o))
    cn = int(np.sum(ok)) - hits - misses - fa
    return hits, misses, fa, cn


def csi_pod_far(hits: int, misses: int, fa: int) -> tuple[float, float, float]:
    def div(a, b):
        return a / b if b > 0 else float("nan")
    return div(hits, hits + misses + fa), div(hits, hits + misses), div(fa, hits + fa)


def fss_terms(fc_bin: np.ndarray, obs_bin: np.ndarray, window: int) -> tuple[float, float]:
    """(sum (Pf-Po)^2, sum Pf^2 + sum Po^2) for one field; FSS = 1 - num/den."""
    pf = ndimage.uniform_filter(fc_bin.astype(np.float64), size=window, mode="constant")
    po = ndimage.uniform_filter(obs_bin.astype(np.float64), size=window, mode="constant")
    return float(np.sum((pf - po) ** 2)), float(np.sum(pf ** 2) + np.sum(po ** 2))


def fss(fc: np.ndarray, obs: np.ndarray, thr: float, window: int) -> float:
    num, den = fss_terms(fc < thr, obs < thr, window)
    return 1.0 - num / den if den > 0 else float("nan")


def crps_fair(ens: np.ndarray, obs: np.ndarray) -> np.ndarray:
    """Pixel-wise fair CRPS. ens: (M, ...), obs: (...). O(M log M) via sorting."""
    ens = np.asarray(ens, np.float64)
    m = ens.shape[0]
    skill = np.mean(np.abs(ens - obs[None]), axis=0)
    if m == 1:
        return skill
    xs = np.sort(ens, axis=0)
    i = np.arange(1, m + 1, dtype=np.float64).reshape((m,) + (1,) * (ens.ndim - 1))
    pair_sum = 2.0 * np.sum((2 * i - m - 1) * xs, axis=0)   # sum_{i,j} |x_i - x_j|
    return skill - pair_sum / (2.0 * m * (m - 1))


def crps_fair_bruteforce(ens: np.ndarray, obs: np.ndarray) -> np.ndarray:
    ens = np.asarray(ens, np.float64)
    m = ens.shape[0]
    skill = np.mean(np.abs(ens - obs[None]), axis=0)
    if m == 1:
        return skill
    pair = np.abs(ens[:, None] - ens[None, :]).sum(axis=(0, 1))
    return skill - pair / (2.0 * m * (m - 1))


def rank_counts(ens: np.ndarray, obs: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Rank-histogram counts (M+1 bins); ties broken uniformly at random."""
    m = ens.shape[0]
    ok = np.isfinite(obs)
    e, o = ens[:, ok], obs[ok]
    below = np.sum(e < o[None], axis=0)
    equal = np.sum(e == o[None], axis=0)
    rank = below + (rng.integers(0, equal + 1) if equal.any() else 0)
    return np.bincount(rank, minlength=m + 1)


def radial_psd(field: np.ndarray) -> np.ndarray:
    """Radially averaged power spectrum of a 2-D field (index = integer wavenumber).

    A 2-D Hann window suppresses edge-discontinuity leakage, which otherwise inflates
    high-wavenumber power (e.g. at advection inflow boundaries) and masks real blurring.
    """
    h, w = field.shape
    win = np.outer(np.hanning(h), np.hanning(w))
    f = np.nan_to_num(field - np.nanmean(field)) * win
    p = np.abs(np.fft.fftshift(np.fft.fft2(f))) ** 2
    ky, kx = np.indices((h, w))
    r = np.hypot(ky - h // 2, kx - w // 2).astype(int)
    kmax = min(h, w) // 2
    tot = np.bincount(r.ravel(), weights=p.ravel(), minlength=kmax + 1)[: kmax + 1]
    cnt = np.bincount(r.ravel(), minlength=kmax + 1)[: kmax + 1]
    return tot / np.maximum(cnt, 1)


def fss_window(km: float, pixel_km: float) -> int:
    n = max(1, int(round(km / pixel_km)))
    return n if n % 2 == 1 else n + 1


# ---------------------------------------------------------------- accumulator
class MetricAccumulator:
    """Accumulates sums over samples so metrics are pooled correctly (not averaged ratios)."""

    def __init__(self, cfg: dict, n_lead: int, pixel_km: float, dt_min: float, seed: int = 0):
        self.cfg, self.L, self.dt = cfg, n_lead, dt_min
        self.thr = list(cfg["thresholds_k"])
        self.windows = {km: fss_window(km, pixel_km) for km in cfg["fss_km"]}
        self.pthr = cfg["prob_threshold_k"]
        self.nbins = cfg["reliability_bins"]
        self.rng = np.random.default_rng(seed)
        L = n_lead
        self.n_px = np.zeros(L)
        self.abs_err = np.zeros(L)
        self.sq_err = np.zeros(L)
        self.crps = np.zeros(L)
        self.ens_var = np.zeros(L)
        self.brier = np.zeros(L)
        self.cont = {t: np.zeros((L, 4)) for t in self.thr}
        self.fss_nd = {(t, km): np.zeros((L, 2)) for t in self.thr for km in self.windows}
        self.rel_n = np.zeros((L, self.nbins))
        self.rel_obs = np.zeros((L, self.nbins))
        self.rel_p = np.zeros((L, self.nbins))
        self.rank = None
        self.psd_fc = None
        self.psd_obs = None
        self.n_psd = np.zeros(L)
        self.m = None
        self.per_sample: list[np.ndarray] = []      # (L, len(SAMPLE_COLS)) sums per forecast, for bootstrap CIs

    SAMPLE_COLS = ("n_px", "abs_err", "sq_err", "crps", "brier", "hits_235", "misses_235", "fa_235",
                   "hits_220", "misses_220", "fa_220")

    def _sums(self) -> np.ndarray:
        c235 = self.cont.get(235.0, self.cont.get(235, np.zeros((self.L, 4))))
        c220 = self.cont.get(220.0, self.cont.get(220, np.zeros((self.L, 4))))
        return np.stack([self.n_px, self.abs_err, self.sq_err, self.crps, self.brier,
                         c235[:, 0], c235[:, 1], c235[:, 2], c220[:, 0], c220[:, 1], c220[:, 2]], axis=1)

    def update(self, ens: np.ndarray, target: np.ndarray, target_valid: np.ndarray) -> None:
        before = self._sums()
        self._update(ens, target, target_valid)
        self.per_sample.append((self._sums() - before).astype(np.float64))

    def _update(self, ens: np.ndarray, target: np.ndarray, target_valid: np.ndarray) -> None:
        m = ens.shape[0]
        self.m = m
        mean = ens.mean(axis=0)
        for l in range(self.L):
            if not target_valid[l]:
                continue
            obs = target[l]
            ok = np.isfinite(obs)
            n = ok.sum()
            if n == 0:
                continue
            err = mean[l][ok] - obs[ok]
            self.n_px[l] += n
            self.abs_err[l] += np.abs(err).sum()
            self.sq_err[l] += (err ** 2).sum()
            self.crps[l] += crps_fair(ens[:, l][:, ok], obs[ok]).sum()
            if m > 1:
                self.ens_var[l] += ens[:, l][:, ok].var(axis=0, ddof=1).sum()
                rc = rank_counts(ens[:, l], obs, self.rng)
                self.rank = rc if self.rank is None else self.rank + rc
            # probability of deep convection
            p = (ens[:, l] < self.pthr).mean(axis=0)[ok]
            o = (obs[ok] < self.pthr).astype(np.float64)
            self.brier[l] += ((p - o) ** 2).sum()
            b = np.minimum((p * self.nbins).astype(int), self.nbins - 1)
            self.rel_n[l] += np.bincount(b, minlength=self.nbins)
            self.rel_obs[l] += np.bincount(b, weights=o, minlength=self.nbins)
            self.rel_p[l] += np.bincount(b, weights=p, minlength=self.nbins)
            # categorical + FSS, pooled over members
            for t in self.thr:
                for k in range(m):
                    self.cont[t][l] += contingency(ens[k, l], obs, t)
                    for km, win in self.windows.items():
                        obs_f = np.where(ok, obs, np.inf)
                        self.fss_nd[(t, km)][l] += fss_terms(ens[k, l] < t, obs_f < t, win)
            # spectra (member 0 vs truth)
            pf, po = radial_psd(ens[0, l]), radial_psd(obs)
            if self.psd_fc is None:
                self.psd_fc = np.zeros((self.L, len(pf)))
                self.psd_obs = np.zeros((self.L, len(po)))
            self.psd_fc[l] += pf
            self.psd_obs[l] += po
            self.n_psd[l] += 1

    def finalize(self) -> dict:
        per_lead = []
        for l in range(self.L):
            n = self.n_px[l]
            row = {"lead_min": int((l + 1) * self.dt)}
            if n == 0:
                per_lead.append(row)
                continue
            rmse = float(np.sqrt(self.sq_err[l] / n))
            row.update(mae=float(self.abs_err[l] / n), rmse=rmse, crps=float(self.crps[l] / n),
                       brier=float(self.brier[l] / n))
            if self.m and self.m > 1:
                spread = np.sqrt(self.ens_var[l] / n)
                row["spread_skill"] = float(np.sqrt((self.m + 1) / self.m) * spread / rmse)
            for t in self.thr:
                h, mi, fa, _ = self.cont[t][l]
                csi, pod, far = csi_pod_far(h, mi, fa)
                row[f"csi_{t:g}"], row[f"pod_{t:g}"], row[f"far_{t:g}"] = csi, pod, far
                for km in self.windows:
                    num, den = self.fss_nd[(t, km)][l]
                    row[f"fss_{t:g}_{km:g}km"] = float(1 - num / den) if den > 0 else float("nan")
            if self.n_psd[l] > 0:
                pf, po = self.psd_fc[l][1:], self.psd_obs[l][1:]
                k = np.arange(1, len(pf) + 1)
                hf = k >= len(pf) // 2
                row["psd_hf_ratio"] = float(np.mean(pf[hf] / np.maximum(po[hf], 1e-12)))
                row["psd_lsd"] = float(np.sqrt(np.mean((10 * np.log10((pf + 1e-12) / (po + 1e-12))) ** 2)))
            per_lead.append(row)
        rel = {
            "bin_count": self.rel_n.sum(0).tolist(),
            "mean_prob": (self.rel_p.sum(0) / np.maximum(self.rel_n.sum(0), 1)).tolist(),
            "obs_freq": (self.rel_obs.sum(0) / np.maximum(self.rel_n.sum(0), 1)).tolist(),
        }
        out = {"per_lead": per_lead, "reliability": rel, "n_members": self.m}
        if self.rank is not None:
            out["rank_histogram"] = self.rank.tolist()
        if self.psd_fc is not None:
            out["psd"] = {"forecast": (self.psd_fc / np.maximum(self.n_psd[:, None], 1)).tolist(),
                          "observed": (self.psd_obs / np.maximum(self.n_psd[:, None], 1)).tolist()}
        return out
