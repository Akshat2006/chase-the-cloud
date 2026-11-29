"""Milestone 1b: ERA5 time alignment (no look-ahead), regridding, IMERG cut-out geometry, download periods."""
import datetime as dt

import numpy as np
import pytest

from ctc.data import rain
from ctc.data.env import bilinear, bilinear_weights, era5_hour_for
from ctc.data.meteosat import Grid, grid_from_cfg
from ctc.data.splits import download_periods
from ctc.utils.repro import REPO_ROOT, load_yaml

CFG = load_yaml(REPO_ROOT / "configs/data/meteosat_iodc.yaml")
GRID = grid_from_cfg(CFG)


@pytest.mark.parametrize("t0", [dt.datetime(2025, 7, 1, 6, m) for m in (0, 15, 30, 45)]
                         + [dt.datetime(2025, 7, 31, 23, 45), dt.datetime(2025, 8, 1, 0, 0)])
def test_era5_hour_never_after_t0(t0):
    h = era5_hour_for(t0)
    assert h <= t0 and t0 - h < dt.timedelta(hours=1)
    assert h.minute == 0 and h.month == t0.month       # never reaches into another month's store


def test_bilinear_reproduces_linear_field_and_orientation():
    src_lat = np.arange(28.0, 4.99, -0.25)              # ERA5 box, north -> south
    src_lon = np.arange(65.0, 95.01, 0.25)
    la, lo = np.meshgrid(src_lat, src_lon, indexing="ij")
    field = 2.0 * la - 0.5 * lo + 3.0
    w = bilinear_weights(src_lat, src_lon, GRID.lats, GRID.lons)
    out = bilinear(field, w)
    tla, tlo = np.meshgrid(GRID.lats, GRID.lons, indexing="ij")
    assert out.shape == (GRID.ny, GRID.nx)
    np.testing.assert_allclose(out, 2.0 * tla - 0.5 * tlo + 3.0, atol=1e-4)
    assert out[0, 0] > out[-1, 0]                        # row 0 = north (larger latitude term)


def test_bilinear_refuses_grid_outside_source():
    with pytest.raises(ValueError):
        bilinear_weights(np.arange(20.0, 4.99, -0.25), np.arange(65.0, 95.01, 0.25), GRID.lats, GRID.lons)


def test_imerg_cutout_matches_grid_exactly():
    i0, j0 = rain.subset_indices(GRID)
    assert (i0, j0) == (2450, 950)
    lon = rain.IMERG_LON0 + rain.IMERG_RES * np.arange(i0, i0 + GRID.nx)
    lat = rain.IMERG_LAT0 + rain.IMERG_RES * np.arange(j0, j0 + GRID.ny)
    rain.check_coords(lon, lat, GRID)                     # raises if off by a cell
    # IMERG order (time, lon, lat), lat south -> north; value = latitude
    arr = np.broadcast_to(lat[None, None, :], (1, GRID.nx, GRID.ny)).astype(np.float32).copy()
    arr[0, 0, 0] = -9999.9                                # fill value at the SW corner
    g = rain.to_grid(arr)
    assert g.shape == (GRID.ny, GRID.nx)
    np.testing.assert_allclose(g[0, 1:], GRID.lats[0], atol=1e-4)       # row 0 = north
    assert np.isnan(g[-1, 0])                                            # SW corner -> last row, first col


def test_imerg_granule_time_and_half_hour():
    n = "3B-HHR.MS.MRG.3IMERG.20250701-S063000-E065959.0390.V07B.HDF5"
    assert rain.time_of_granule(n) == dt.datetime(2025, 7, 1, 6, 30)
    assert rain.half_hour_of(dt.datetime(2025, 7, 1, 6, 45)) == dt.datetime(2025, 7, 1, 6, 30)
    assert rain.half_hour_of(dt.datetime(2025, 7, 1, 6, 15)) == dt.datetime(2025, 7, 1, 6, 0)


def test_download_periods_cover_splits_by_month():
    p = download_periods(CFG)
    assert (dt.date(2023, 12, 2), dt.date(2023, 12, 5)) in p             # Michaung
    assert (dt.date(2025, 8, 2), dt.date(2025, 8, 31)) in p              # Test starts 2 Aug
    assert (dt.date(2024, 7, 1), dt.date(2024, 7, 31)) in p              # train month holding Wayanad
    assert all(a.month == b.month and a <= b for a, b in p)
    assert len(p) == 16 and p == sorted(p)
