"""GPM IMERG V07 half-hourly precipitation on the Meteosat 0.1 deg grid (verification only, never a model input).

IMERG's global grid has cell centres at -179.95 + 0.1 i (lon) and -89.95 + 0.1 j (lat), the same
centres as our grid, so the domain is an exact index cut-out, fetched through OPeNDAP:
    precipitation[0:0][lon i0 : i0+nx-1][lat j0 : j0+ny-1]   (IMERG array order: time, lon, lat)
Stores (scripts/download_imerg.py): data/zarr/imerg/YYYY-MM.zarr, `precipitation` (time, y, x) mm/h,
row 0 = north (like the Meteosat stores), `valid` (time); `time` = start of the half hour.
"""
from __future__ import annotations

import datetime as dt
import re

import numpy as np

from .meteosat import Grid

IMERG_LON0 = -179.95
IMERG_LAT0 = -89.95
IMERG_RES = 0.1
_NAME_TIME = re.compile(r"\.(\d{8})-S(\d{6})-E\d{6}\.")


def subset_indices(grid: Grid) -> tuple[int, int]:
    """(lon index, lat index) of the grid's south-west cell in IMERG's global array."""
    if abs(grid.res - IMERG_RES) > 1e-9:
        raise ValueError("IMERG cut-out needs the 0.1 deg grid")
    i0 = int(round((grid.lons[0] - IMERG_LON0) / IMERG_RES))
    j0 = int(round((grid.lats[-1] - IMERG_LAT0) / IMERG_RES))
    return i0, j0


def opendap_constraint(grid: Grid, variable: str = "precipitation") -> str:
    i0, j0 = subset_indices(grid)
    return f"{variable}[0:0][{i0}:{i0 + grid.nx - 1}][{j0}:{j0 + grid.ny - 1}],lon[{i0}:{i0 + grid.nx - 1}],lat[{j0}:{j0 + grid.ny - 1}]"


def to_grid(arr: np.ndarray) -> np.ndarray:
    """IMERG (1, lon, lat) south->north  ->  (ny, nx) with row 0 = north. Fill values -> NaN."""
    a = np.asarray(arr, dtype=np.float32).reshape(arr.shape[-2], arr.shape[-1]).T[::-1]
    return np.where(a < 0, np.nan, a).astype(np.float32)


def check_coords(lon: np.ndarray, lat: np.ndarray, grid: Grid) -> None:
    if not (np.allclose(lon, grid.lons, atol=1e-3) and np.allclose(lat[::-1], grid.lats, atol=1e-3)):
        raise ValueError(f"IMERG subset coordinates do not match the grid: lon {lon[[0, -1]]}, lat {lat[[0, -1]]}")


def time_of_granule(name: str) -> dt.datetime:
    m = _NAME_TIME.search(name)
    if not m:
        raise ValueError(f"cannot read the start time from {name}")
    return dt.datetime.strptime(m.group(1) + m.group(2), "%Y%m%d%H%M%S")


def half_hour_of(t: dt.datetime) -> dt.datetime:
    """Start of the IMERG half hour that contains t."""
    return t.replace(minute=0 if t.minute < 30 else 30, second=0, microsecond=0)
