"""ERA5 environment fields on the Meteosat 0.1 deg grid, indexed to the forecast start time t0.

Stores (scripts/download_era5.py): data/zarr/era5/YYYY-MM.zarr, hourly, native 0.25 deg,
variables cape, tcwv, u850, v850, u500, v500, u200, v200 on (time, lat, lon), lat north -> south.
Regridding to 0.1 deg is bilinear and happens on load (the 0.25 deg store is 6x smaller).

Leakage rule (docs/plan_meteosat.md): a sample at t0 sees only the last ERA5 hour at or before t0.
ERA5 is a reanalysis, so even that hour has assimilated some observations after t0; this is a stated
limitation, checked on Test with a GFS-forecast ablation.
"""
from __future__ import annotations

import datetime as dt
from pathlib import Path

import numpy as np

from .meteosat import Grid

ERA5_VARS = ["cape", "tcwv", "u850", "v850", "u500", "v500", "u200", "v200"]


def era5_hour_for(t0: dt.datetime) -> dt.datetime:
    """Last ERA5 analysis hour at or before t0."""
    return t0.replace(minute=0, second=0, microsecond=0)


def bilinear_weights(src_lat: np.ndarray, src_lon: np.ndarray, dst_lat: np.ndarray, dst_lon: np.ndarray):
    """Index/weight arrays for bilinear interpolation between regular 1-D grids (lat may descend)."""
    def axis(src, dst):
        step = src[1] - src[0]
        f = (dst - src[0]) / step
        if f.min() < -1e-6 or f.max() > len(src) - 1 + 1e-6:
            raise ValueError("target grid extends beyond the source grid")
        f = np.clip(f, 0, len(src) - 1)
        i0 = np.minimum(np.floor(f).astype(int), len(src) - 2)
        return i0, f - i0
    return axis(src_lat, dst_lat), axis(src_lon, dst_lon)


def bilinear(field: np.ndarray, weights) -> np.ndarray:
    """Interpolate (..., lat, lon) with weights from bilinear_weights."""
    (i0, wi), (j0, wj) = weights
    wi = wi[:, None]
    wj = wj[None, :]
    a = field[..., i0[:, None], j0[None, :]]
    b = field[..., i0[:, None], j0[None, :] + 1]
    c = field[..., i0[:, None] + 1, j0[None, :]]
    d = field[..., i0[:, None] + 1, j0[None, :] + 1]
    return ((1 - wi) * ((1 - wj) * a + wj * b) + wi * ((1 - wj) * c + wj * d)).astype(np.float32)


class Era5:
    """Lazy reader: Era5(zarr_dir, grid).fields(t0) -> {var: (ny, nx) float32 on the 0.1 deg grid}."""

    def __init__(self, zarr_dir: str | Path, grid: Grid, variables: list[str] | None = None):
        self.dir = Path(zarr_dir)
        self.grid = grid
        self.variables = variables or ERA5_VARS
        self._open: dict[str, object] = {}
        self._w = None

    def _month(self, t: dt.datetime):
        import xarray as xr
        key = f"{t:%Y-%m}"
        if key not in self._open:
            path = self.dir / f"{key}.zarr"
            if not path.exists():
                raise FileNotFoundError(f"no ERA5 store for {key}: {path}")
            self._open[key] = xr.open_zarr(path, consolidated=True)
        return self._open[key]

    def fields(self, t0: dt.datetime) -> dict[str, np.ndarray]:
        h = era5_hour_for(t0)
        ds = self._month(h)
        frame = ds.sel(time=np.datetime64(h, "ns"))
        if self._w is None:
            self._w = bilinear_weights(ds["lat"].values, ds["lon"].values, self.grid.lats, self.grid.lons)
        return {v: bilinear(frame[v].values.astype(np.float64), self._w) for v in self.variables}

    def hour_used(self, t0: dt.datetime) -> dt.datetime:
        return era5_hour_for(t0)
