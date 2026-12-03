"""Training windows from the Meteosat zarr stores, held in memory as uint16 (0.01 K, 0 = missing).

A window is n_context + n_lead consecutive 15-min slots that all lie in one split, form a contiguous
timeline and are *all* valid (training never sees a masked frame; missing scans are rare). Several stores
may cover the same slots (e.g. a month downloaded in overlapping parts): for each slot the first valid copy
is used. Training draws random crops; validation uses the fixed eval tile so its numbers are comparable to
the harness. Normalised Tb = (clip(Tb, 180, 320) - 250) / 40 (configs/data/meteosat_iodc.yaml: normalise).

Memory: Tb only, 3 months ~ 8900 slots x 230 x 300 x 2 B ~ 1.2 GB (+0.4 GB per extra WV channel).
"""
from __future__ import annotations

import datetime as dt
from pathlib import Path

import numpy as np

from ctc.data import meteosat as ms
from ctc.data.sources.meteosat import window_starts
from ctc.data.splits import load_splits
from ctc.utils.repro import REPO_ROOT, load_yaml

SCALE, OFFSET = 0.01, 180.0          # uint16 storage (scripts/preprocess.py)


def load_timeline(zarr_dir: Path, pattern: str, variables: tuple[str, ...], dt_min: int = 15):  # noqa: ARG001
    """All stores -> one sorted timeline of the slots they hold (dt_min kept for the call signature).
    Returns times (T,), valid (T,), {var: uint16 (T, ny, nx)}."""
    import xarray as xr

    stores = sorted(Path(zarr_dir).glob(pattern))
    if not stores:
        raise FileNotFoundError(f"no zarr stores matching {pattern} in {zarr_dir}")
    per = []
    for p in stores:
        ds = xr.open_zarr(p, consolidated=True, mask_and_scale=False)
        per.append((ds["time"].values, ds["valid"].values.astype(bool), ds))
    # only the slots the stores hold (months apart are not filled in; window_starts needs contiguity anyway)
    times = np.unique(np.concatenate([t for t, _, _ in per]))
    valid = np.zeros(len(times), bool)
    ny, nx = per[0][2].sizes["y"], per[0][2].sizes["x"]
    data = {v: np.zeros((len(times), ny, nx), np.uint16) for v in variables}
    for t, ok, ds in per:
        idx = np.searchsorted(times, t)
        take = ok & ~valid[idx]                       # first valid copy of each slot wins
        if take.any():
            src = np.flatnonzero(take)
            for v in variables:
                data[v][idx[src]] = ds[v].values[src]
            valid[idx[src]] = True
    return times, valid, data


class TrainWindows:
    """Indexable windows for torch (kept free of torch so it can be tested without it)."""

    def __init__(self, split: str, zarr_dir: str | Path | None = None, pattern: str = "*.zarr",
                 config: str | Path = REPO_ROOT / "configs/data/meteosat_iodc.yaml",
                 n_context: int = 8, n_lead: int = 12, variables: tuple[str, ...] = ("tb",),
                 crop: int | None = 128, stride: int = 1, seed: int = 0, preloaded=None):
        self.cfg = load_yaml(config)
        self.grid = ms.grid_from_cfg(self.cfg)
        self.nc, self.nl, self.crop, self.vars = n_context, n_lead, crop, tuple(variables)
        norm = self.cfg["normalise"]
        self.lo, self.hi = norm["clip_k"]
        self.center, self.scale = norm["center_k"], norm["scale_k"]
        if preloaded is None:
            zd = Path(zarr_dir or REPO_ROOT / self.cfg["paths"]["zarr"])
            preloaded = load_timeline(zd, pattern, self.vars, self.cfg["dt_min"])
        self.times, self.valid, self.data = preloaded
        # min_context_valid = n_context and min_target_valid = n_lead: every frame of a window is valid
        self.starts = np.array(window_starts(self.times, self.valid, load_splits(self.cfg), split, n_context,
                                             n_lead, stride, n_context, n_lead, self.cfg["dt_min"]),
                               dtype=np.int64)
        t = self.cfg["eval_tile"]
        self.tile = self.grid.tile_slices(tuple(t["lon"]), tuple(t["lat"]))
        self.rng = np.random.default_rng(seed)

    def __len__(self) -> int:
        return len(self.starts)

    def t0(self, k: int) -> dt.datetime:
        return self.times[self.starts[k] + self.nc - 1].astype("datetime64[s]").astype(dt.datetime)

    def normalise_k(self, tb_k: np.ndarray) -> np.ndarray:
        return (np.clip(tb_k, self.lo, self.hi) - self.center) / self.scale

    def _norm_u16(self, a: np.ndarray) -> np.ndarray:
        return self.normalise_k(a.astype(np.float32) * SCALE + OFFSET)

    def cold_fraction(self, thr_k: float = 235.0) -> np.ndarray:
        """Per window: fraction of pixels colder than thr in the last context frame (for oversampling)."""
        raw_thr = (thr_k - OFFSET) / SCALE
        last = self.starts + self.nc - 1
        sub = self.data["tb"][:, ::4, ::4]
        return np.array([((sub[i] > 0) & (sub[i] < raw_thr)).mean() for i in last], np.float32)

    def window(self, k: int, y0: int | None = None, x0: int | None = None):
        """-> x (len(vars) * n_context, h, w), y (n_lead, h, w), normalised float32."""
        i = self.starts[k]
        ny, nx = self.data["tb"].shape[1:]
        if self.crop is None:
            ys, xs = self.tile
        else:
            c = self.crop
            y0 = self.rng.integers(0, ny - c + 1) if y0 is None else y0
            x0 = self.rng.integers(0, nx - c + 1) if x0 is None else x0
            ys, xs = slice(y0, y0 + c), slice(x0, x0 + c)
        ctx = [self._norm_u16(self.data[v][i:i + self.nc, ys, xs]) for v in self.vars]
        x = np.concatenate(ctx, axis=0)
        y = self._norm_u16(self.data["tb"][i + self.nc:i + self.nc + self.nl, ys, xs])
        return x.astype(np.float32), y.astype(np.float32)
