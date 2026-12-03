"""Meteosat IODC zarr -> Sample windows for the shared harness / training.

A window = n_context + n_lead consecutive 15-min slots. It is used only if
  - every slot lies in the same split (ctc.data.splits; windows straddling a boundary are dropped),
  - the last context frame is valid and at least ``min_context_valid`` context frames are valid,
  - at least ``min_target_valid`` target frames are valid (invalid targets are skipped by metrics).
Evaluation uses the fixed eval tile; training (later milestones) uses random crops.
"""
from __future__ import annotations

import datetime as dt
from pathlib import Path
from typing import Iterator

import numpy as np

from ctc.data import meteosat as ms
from ctc.data.sources.base import Sample
from ctc.data.splits import load_splits, split_of_window
from ctc.utils.repro import REPO_ROOT, load_yaml


def window_starts(times: np.ndarray, valid: np.ndarray, split_ivs: dict, split: str, n_context: int,
                  n_lead: int, stride: int, min_context_valid: int, min_target_valid: int,
                  dt_min: int = 15) -> list[int]:
    T = n_context + n_lead
    out = []
    step = np.timedelta64(dt_min, "m")
    for i in range(0, len(times) - T + 1, stride):
        seg = times[i:i + T]
        if np.any(np.diff(seg) != step):          # must be a contiguous timeline
            continue
        t0 = seg[0].astype("datetime64[s]").astype(dt.datetime)
        t1 = seg[-1].astype("datetime64[s]").astype(dt.datetime)
        if split_of_window(split_ivs, t0, t1) != split:
            continue
        v = valid[i:i + T]
        if not v[n_context - 1] or v[:n_context].sum() < min_context_valid or v[n_context:].sum() < min_target_valid:
            continue
        out.append(i)
    return out


class MeteosatSource:
    name = "meteosat_iodc"

    def __init__(self, config: str | Path = REPO_ROOT / "configs/data/meteosat_iodc.yaml",
                 zarr_dir: str | Path | None = None, n_context: int = 8, n_lead: int = 12,
                 stride: int = 4, min_context_valid: int = 6, min_target_valid: int = 10,
                 tile: str = "eval", pattern: str = "*.zarr"):
        self.cfg = load_yaml(config)
        self.grid = ms.grid_from_cfg(self.cfg)
        self.zarr_dir = Path(zarr_dir or REPO_ROOT / self.cfg["paths"]["zarr"])
        self.nc, self.nl, self.stride = n_context, n_lead, stride
        self.min_cv, self.min_tv = min_context_valid, min_target_valid
        self.splits = load_splits(self.cfg)
        self.pattern = pattern
        t = self.cfg["eval_tile"]
        self.tile = self.grid.tile_slices(tuple(t["lon"]), tuple(t["lat"])) if tile == "eval" else (slice(None), slice(None))

    def open(self, split: str | None = None):
        """Open the stores (only those overlapping ``split`` if given: training months may be stored in
        overlapping parts, which open_mfdataset cannot combine, and evaluation never needs them)."""
        import xarray as xr

        stores = sorted(self.zarr_dir.glob(self.pattern))
        if split is not None:
            ivs = self.splits[split]
            keep = []
            for s in stores:
                with xr.open_zarr(s, consolidated=True) as d:
                    t = d["time"].values
                a = t[0].astype("datetime64[D]").astype(dt.date)
                b = t[-1].astype("datetime64[D]").astype(dt.date)
                if any(a <= y and x <= b for x, y in ivs):
                    keep.append(s)
            stores = keep
        if not stores:
            raise FileNotFoundError(f"no zarr stores{' for ' + split if split else ''} in {self.zarr_dir}")
        return xr.open_mfdataset([str(s) for s in stores], engine="zarr", combine="by_coords",
                                 consolidated=True, data_vars="all").sortby("time")

    def samples(self, split: str, n: int | None = None) -> Iterator[Sample]:
        ds = self.open(split)
        times, valid = ds["time"].values, ds["valid"].values.astype(bool)
        starts = window_starts(times, valid, self.splits, split, self.nc, self.nl, self.stride,
                               self.min_cv, self.min_tv, self.cfg["dt_min"])
        ry, rx = self.tile
        for k, i in enumerate(starts[:n] if n else starts):
            T = self.nc + self.nl
            tb = ds["tb"].isel(time=slice(i, i + T), y=ry, x=rx).values.astype(np.float32)
            v = valid[i:i + T].copy()
            tb[~v] = np.nan
            yield Sample(
                context=tb[:self.nc], context_valid=v[:self.nc],
                target=tb[self.nc:], target_valid=v[self.nc:],
                pixel_km=self.cfg["grid"]["pixel_km"], dt_min=self.cfg["dt_min"],
                births=None, extras={"t0": str(times[i + self.nc - 1])},
                sample_id=f"{split}-{np.datetime_as_string(times[i + self.nc - 1], unit='m')}",
            )
