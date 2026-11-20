"""Meteosat pipeline tests that need no real data: grid geometry, area averaging on the true
SEVIRI geostationary projection, interim -> zarr round trip, and split-safe window selection."""
import datetime as dt
import importlib.util
import sys

import numpy as np
import pytest

from ctc.data import meteosat as ms
from ctc.data.sources.meteosat import window_starts
from ctc.data.splits import load_splits
from ctc.utils.repro import REPO_ROOT, load_yaml

CFG = load_yaml(REPO_ROOT / "configs/data/meteosat_iodc.yaml")
GRID = ms.grid_from_cfg(CFG)


def _load_script(name):
    spec = importlib.util.spec_from_file_location(name, REPO_ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def test_grid_and_eval_tile():
    assert (GRID.ny, GRID.nx) == (230, 300)
    assert GRID.lats[0] == pytest.approx(27.95) and GRID.lons[0] == pytest.approx(65.05)
    ry, rx = GRID.tile_slices(tuple(CFG["eval_tile"]["lon"]), tuple(CFG["eval_tile"]["lat"]))
    assert (ry.stop - ry.start, rx.stop - rx.start) == (128, 128)
    assert GRID.lons[rx][0] == pytest.approx(74.05) and GRID.lats[ry][-1] == pytest.approx(8.05)
    # case-study points inside the tile
    for lon, lat in [(76.13, 11.6), (80.1, 15.5)]:
        r, c, ok = GRID.index(np.array([lon]), np.array([lat]))
        assert ok[0] and ry.start <= r[0] < ry.stop and rx.start <= c[0] < rx.stop


def test_bucket_average_exact_on_points():
    lon = np.array([65.01, 65.02, 65.15, 94.99, 200.0])
    lat = np.array([27.99, 27.98, 27.99, 5.01, 0.0])
    val = np.array([1.0, 3.0, 10.0, 7.0, 99.0])
    mean, cnt = ms.bucket_average(val, lon, lat, GRID)
    assert mean[0, 0] == pytest.approx(2.0) and cnt[0, 0] == 2
    assert mean[0, 1] == pytest.approx(10.0)
    assert mean[-1, -1] == pytest.approx(7.0)
    assert np.isnan(mean[5, 5]) and cnt.sum() == 4        # out-of-grid point dropped


def test_area_average_on_seviri_geos_projection():
    """Native IODC pixels (true geos projection, 3 km at nadir) averaged onto the grid
    reproduce a smooth lon/lat field and fully cover the domain."""
    pr = pytest.importorskip("pyresample")
    ext = 5570248.4776
    area = pr.geometry.AreaDefinition(
        "msg_iodc", "SEVIRI IODC", "geos",
        {"proj": "geos", "lon_0": 45.5, "h": 35785831.0, "a": 6378169.0, "b": 6356583.8, "units": "m"},
        3712, 3712, (-ext, -ext, ext, ext))
    # crop the rows/cols that cover the domain (+ margin) to keep it light
    lons, lats = area.get_lonlats()
    sub = (lats > 3) & (lats < 30) & (lons > 63) & (lons < 97)
    rows, cols = np.where(sub)
    lo = lons[rows.min():rows.max() + 1, cols.min():cols.max() + 1]
    la = lats[rows.min():rows.max() + 1, cols.min():cols.max() + 1]
    field = lambda x, y: 250 + 20 * np.sin(np.radians(x) * 8) * np.cos(np.radians(y) * 6)  # noqa: E731
    mean, cnt = ms.bucket_average(field(lo, la), lo, la, GRID)
    assert np.isfinite(mean).all(), "every 0.1 deg cell must receive native pixels"
    assert cnt.min() >= 1
    ref = field(*np.meshgrid(GRID.lons, GRID.lats))
    assert np.abs(mean - ref).max() < 0.5


def _fake_tailor_file(path, lattice, bt_field):
    """Synthetic Data Tailor NetCDF: effective radiances on off-scale x/y like the real files, plus one fill."""
    import pyproj
    import xarray as xr
    from satpy.readers.core.seviri import C1, C2, CALIB

    step = ms.SEVIRI_IR_STEP_M
    nx, ny = lattice["nx"], lattice["ny"]
    xs = (lattice["kx0"] + np.arange(nx)) * step              # true pixel centres
    ys = (lattice["ky0"] + np.arange(ny)) * step
    tr = pyproj.Transformer.from_crs(pyproj.CRS(ms.SEVIRI_GEOS.format(lon0=45.5)), "EPSG:4326", always_xy=True)
    lon, lat = tr.transform(*np.meshgrid(xs, ys))
    bt = bt_field(lon, lat)
    c = CALIB[322]["IR_108"]
    rad = C1 * c["VC"] ** 3 / (np.exp(C2 * c["VC"] / (c["ALPHA"] * bt + c["BETA"])) - 1.0)
    rad[ny // 2, nx // 2] = -1000.0                             # fill value
    file_x = 1611462.5 + (np.arange(nx) + 0.5) * 2999.199       # the files' slightly wrong spacing
    file_y = 308009.3 + (np.arange(ny) + 0.5) * 2999.681
    ds = xr.Dataset({"channel_9": (("y", "x"), rad.astype(np.float32))}, coords={"x": file_x, "y": file_y},
                    attrs={"EPCT_product_name": "MSG2-SEVI-MSG15-0100-NA-20250701061241.654000000Z-NA.nat",
                           "EPCT_start_sensing_time": "20250701T060011Z", "EPCT_stop_sensing_time": "20250701T061241Z"})
    ds.to_netcdf(path)
    return lon, lat, bt


def test_read_tailored_netcdf_recovers_tb_on_true_lattice(tmp_path):
    pytest.importorskip("satpy")
    lattice = CFG["download"]["tailored_netcdf"]["lattice"]
    field = lambda x, y: 250 + 20 * np.sin(np.radians(x) * 8) * np.cos(np.radians(y) * 6)  # noqa: E731
    lon, lat, bt = _fake_tailor_file(tmp_path / "t.nc", lattice, field)
    frame = ms.read_tailored_netcdf(tmp_path / "t.nc", ["IR_108"], GRID, {"IR_108": "channel_9"}, lattice)
    bt[lattice["ny"] // 2, lattice["nx"] // 2] = np.nan        # the fill pixel must be dropped, not averaged
    ref, _ = ms.bucket_average(bt, lon, lat, GRID)
    got = frame["channels"]["IR_108"]
    assert np.isfinite(got).all()
    np.testing.assert_allclose(got, ref, atol=1e-3)
    assert frame["meta"]["platform"] == "Meteosat-9"
    assert frame["meta"]["start_time"] == dt.datetime(2025, 7, 1, 6, 0, 11)
    bad = dict(lattice, kx0=lattice["kx0"] + 5)                 # a different ROI must be re-verified
    with pytest.raises(ValueError, match="re-verify"):
        ms.read_tailored_netcdf(tmp_path / "t.nc", ["IR_108"], GRID, {"IR_108": "channel_9"}, bad)


def test_downloader_tells_licence_from_token_errors():
    dl = _load_script("download_meteosat")
    assert dl._classify('"GeneralLicense required to access this collection"') == "licence"
    assert dl._classify("Could not download Product X - Unauthorised (403)") == "licence"
    assert dl._classify("Search query load page failed - Authentication error (401)") == "token"
    assert dl._classify("Connection reset by peer") == "other"
    assert "<redacted>" in dl._redact("url?access_token=9defed58-3e3f&x=1")


def test_view_zenith_geometry():
    assert ms.view_zenith_deg(0.0, 45.5) == pytest.approx(0.0, abs=1e-6)
    # limb of the disk: ~81.3 deg central angle -> VZA ~ 90
    assert ms.view_zenith_deg(0.0, 45.5 + 81.0) > 85
    v_w, v_e = ms.view_zenith_deg(15.0, 72.0), ms.view_zenith_deg(15.0, 92.0)
    assert 30 < v_w < v_e < 65
    assert ms.parallax_shift_km(12.0, 45.0) == pytest.approx(12.0)


def test_slot_of():
    assert ms.slot_of(dt.datetime(2025, 7, 1, 1, 57, 41)) == dt.datetime(2025, 7, 1, 1, 45)
    assert ms.slot_of(dt.datetime(2025, 7, 1, 2, 0, 11)) == dt.datetime(2025, 7, 1, 2, 0)


def test_interim_to_zarr_roundtrip(tmp_path):
    pytest.importorskip("zarr")
    pre = _load_script("preprocess")
    cfg = dict(CFG)
    start = dt.datetime(2025, 7, 1)
    rng = np.random.default_rng(0)
    truth = {}
    for i in [0, 1, 3]:                       # slot 2 missing
        slot = start + dt.timedelta(minutes=15 * i)
        ch = {c: rng.uniform(190, 300, (GRID.ny, GRID.nx)).astype(np.float32) for c in cfg["channels"]}
        truth[i] = ch["IR_108"]
        ms.save_interim(tmp_path / "interim", slot, {"channels": ch, "meta": {"platform": "MSG2", "start_time": slot}})
    ds = pre.build_dataset(cfg, tmp_path / "interim", start, start + dt.timedelta(hours=1))
    pre.write_month(ds, tmp_path / "x.zarr", cfg)
    import xarray as xr
    back = xr.open_zarr(tmp_path / "x.zarr", consolidated=True)
    assert back.sizes["time"] == 4
    np.testing.assert_array_equal(back["valid"].values, [True, True, False, True])
    assert np.isnan(back["tb"].isel(time=2).values).all()
    np.testing.assert_allclose(back["tb"].isel(time=3).values, truth[3], atol=0.006)
    p0 = back["platform"].values[0]
    assert (p0.decode() if isinstance(p0, bytes) else str(p0)) == "MSG2"
    assert float(back["vza"].min()) > 20


def test_windows_respect_splits_and_validity():
    splits = load_splits(CFG)
    times = np.arange(np.datetime64("2025-07-30T00:00"), np.datetime64("2025-08-04T00:00"),
                      np.timedelta64(15, "m"))
    valid = np.ones(len(times), bool)
    nc, nl = 8, 12
    val_w = window_starts(times, valid, splits, "val", nc, nl, 1, 6, 10)
    test_w = window_starts(times, valid, splits, "test", nc, nl, 1, 6, 10)
    last_val = times[val_w[-1] + nc + nl - 1]
    first_test = times[test_w[0]]
    assert last_val <= np.datetime64("2025-07-31T23:45")
    assert first_test >= np.datetime64("2025-08-02T00:00")
    assert not set(val_w) & set(test_w)
    # last context frame missing -> window rejected
    valid2 = valid.copy()
    valid2[val_w[0] + nc - 1] = False
    assert val_w[0] not in window_starts(times, valid2, splits, "val", nc, nl, 1, 6, 10)
