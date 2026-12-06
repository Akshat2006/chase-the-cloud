"""Convective-initiation (CI) scoring (brief Section 7).

A *birth* is a connected cold component (Tb < thr, area >= min_area) that overlaps neither
(a) any object of the last context frame advected forward with the observed motion field, nor
(b) a component already counted as new at the previous lead (so one storm is one birth).
Predicted births are matched one-to-one to observed births within radius R and +/- time_tol.
On synthetic data the observed births are the generator's logged CI events.
"""
from __future__ import annotations

import numpy as np
from scipy import ndimage

from ctc.models.optflow import advect_tb


def advected_context_mask(last_ctx: np.ndarray, V: np.ndarray, n_lead: int, thr: float) -> np.ndarray:
    """(L, H, W) bool: cold objects of the last context frame advected to each lead."""
    return advect_tb(last_ctx, V, n_lead) < thr


def detect_births(frames: np.ndarray, existing: np.ndarray, thr: float, min_area: int,
                  dilate_px: int) -> np.ndarray:
    """frames, existing: (L, H, W). Returns (N, 3) array of (lead_idx, y, x) births."""
    st = np.ones((3, 3), bool)
    births = []
    prev_new = np.zeros(frames.shape[1:], bool)
    for l in range(frames.shape[0]):
        ex, prev_dil = existing[l], prev_new
        if dilate_px > 0:
            ex = ndimage.binary_dilation(ex, st, iterations=dilate_px)
            prev_dil = ndimage.binary_dilation(prev_new, st, iterations=dilate_px)
        blocked = ex | prev_dil
        lab, n = ndimage.label(np.nan_to_num(frames[l], nan=np.inf) < thr, structure=st)
        new_now = np.zeros_like(prev_new)
        if n:
            idx = np.arange(1, n + 1)
            areas = ndimage.sum(np.ones_like(lab), lab, idx)
            overl = ndimage.maximum(blocked.astype(np.int8), lab, idx)
            coms = ndimage.center_of_mass(np.ones_like(lab), lab, idx)
            for j, a, ov, (cy, cx) in zip(idx, areas, overl, coms):
                if a < min_area:
                    continue
                comp = lab == j
                if not ov:
                    births.append((l, cy, cx))
                    new_now |= comp
                elif (comp & prev_dil).any():
                    new_now |= comp   # continuation of an earlier birth
        prev_new = new_now
    return np.array(births, np.float64).reshape(-1, 3)


def match_births(pred: np.ndarray, obs: np.ndarray, radius_px: float, tol_steps: int) -> int:
    """Greedy one-to-one matching; returns number of matched pairs."""
    if len(pred) == 0 or len(obs) == 0:
        return 0
    d = np.hypot(pred[:, None, 1] - obs[None, :, 1], pred[:, None, 2] - obs[None, :, 2])
    dt = np.abs(pred[:, None, 0] - obs[None, :, 0])
    ok = (d <= radius_px) & (dt <= tol_steps)
    cost = np.where(ok, d + dt, np.inf)
    matched = 0
    while np.isfinite(cost).any():
        i, j = np.unravel_index(np.argmin(cost), cost.shape)
        matched += 1
        cost[i, :] = np.inf
        cost[:, j] = np.inf
    return matched


def _near(a: np.ndarray, b: np.ndarray, radius_px: float, tol_steps: int) -> np.ndarray:
    """(len(a), len(b)) bool: births within radius_px and tol_steps of each other."""
    d = np.hypot(a[:, None, 1] - b[None, :, 1], a[:, None, 2] - b[None, :, 2])
    return (d <= radius_px) & (np.abs(a[:, None, 0] - b[None, :, 0]) <= tol_steps)


def consensus_births(births: np.ndarray, radius_px: float, tol_steps: int) -> np.ndarray:
    """Merge the births of all ensemble members into one list of distinct predicted births.

    births: (N, 4) rows (member, lead_idx, y, x). Each birth's *support* is the number of distinct members
    with a birth within radius_px and tol_steps of it (itself included). Non-maximum suppression keeps the
    best-supported birth and drops the births it covers, so one storm predicted by several members counts once.
    Returns (K, 4) rows (lead_idx, y, x, support); keep those with support >= k for a k-of-M forecast.
    """
    if len(births) == 0:
        return np.zeros((0, 4))
    pts = births[:, 1:4]
    near = _near(pts, pts, radius_px, tol_steps)
    mem = births[:, 0].astype(int)
    onehot = np.zeros((len(births), mem.max() + 1), bool)
    onehot[np.arange(len(births)), mem] = True
    support = (near[:, :, None] & onehot[None, :, :]).any(1).sum(1)
    order = np.lexsort((pts[:, 0], -support))                  # most support first, then earliest lead
    alive = np.ones(len(births), bool)
    out = []
    for i in order:
        if alive[i]:
            out.append((*pts[i], support[i]))
            alive &= ~near[i]
    return np.array(out, np.float64).reshape(-1, 4)


def score_consensus(records: list[tuple[np.ndarray, np.ndarray]], k: int, radius_px: float,
                    tol_steps: int) -> dict:
    """Object scores of the k-of-M consensus forecast. records: per forecast (obs (N,3), consensus (K,4))."""
    n_obs = n_pred = hits = 0
    for obs, cons in records:
        kept = cons[cons[:, 3] >= k, :3]
        m = match_births(kept, obs, radius_px, tol_steps)
        n_obs, n_pred, hits = n_obs + len(obs), n_pred + len(kept), hits + m
    nan = float("nan")
    return {"k": k, "n_obs": n_obs, "n_pred": n_pred, "hits": hits,
            "hit_rate": hits / n_obs if n_obs else nan,
            "far": (n_pred - hits) / n_pred if n_pred else nan,
            "csi": hits / (n_obs + n_pred - hits) if n_obs + n_pred - hits else nan}


class CIScorer:
    def __init__(self, cfg: dict, pixel_km: float, dt_min: float):
        c = cfg["ci"]
        self.thr, self.min_area, self.dil = c["threshold_k"], c["min_area_px"], c["dilate_px"]
        self.radius_px = c["radius_km"] / pixel_km
        self.tol = int(round(c["time_tol_min"] / dt_min))
        self.n_obs = self.hits = self.n_pred = self.pred_matched = 0
        self.detector_obs = self.detector_matched = 0   # detector sanity vs logged births
        self.obs_rows: list[tuple] = []                 # (forecast, lead, y, x): for the consensus forecast
        self.pred_rows: list[tuple] = []                # (forecast, member, lead, y, x)
        self.n_forecasts = 0

    def update(self, ens: np.ndarray, target: np.ndarray, last_ctx: np.ndarray, V: np.ndarray,
               logged: np.ndarray | None) -> None:
        L = target.shape[0]
        existing = advected_context_mask(last_ctx, V, L, self.thr)
        obs_det = detect_births(target, existing, self.thr, self.min_area, self.dil)
        if logged is not None:
            obs = logged
            self.detector_obs += len(logged)
            self.detector_matched += match_births(obs_det, logged, self.radius_px, self.tol)
        else:
            obs = obs_det
        f = self.n_forecasts
        self.n_forecasts += 1
        self.obs_rows += [(f, *b) for b in obs]
        for k in range(ens.shape[0]):
            pred = detect_births(ens[k], existing, self.thr, self.min_area, self.dil)
            m = match_births(pred, obs, self.radius_px, self.tol)
            self.n_obs += len(obs)
            self.hits += m
            self.n_pred += len(pred)
            self.pred_matched += m
            self.pred_rows += [(f, k, *b) for b in pred]

    def births_arrays(self) -> dict:
        """Every observed and predicted birth, for scripts/ci_consensus.py (saved as ci_births.npz)."""
        return {"obs": np.array(self.obs_rows, np.float32).reshape(-1, 4),
                "pred": np.array(self.pred_rows, np.float32).reshape(-1, 5),
                "n_forecasts": np.int64(self.n_forecasts), "radius_px": np.float64(self.radius_px),
                "tol_steps": np.int64(self.tol)}

    def finalize(self) -> dict:
        nan = float("nan")
        out = {
            "ci_hit_rate": self.hits / self.n_obs if self.n_obs else nan,
            "ci_false_alarm_ratio": (self.n_pred - self.pred_matched) / self.n_pred if self.n_pred else nan,
            "ci_n_observed": self.n_obs, "ci_n_predicted": self.n_pred,
        }
        if self.detector_obs:
            out["ci_detector_recall_vs_logged"] = self.detector_matched / self.detector_obs
        return out
