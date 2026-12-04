"""Case-study script: windows by time, stormiest-Test-hour picking, GIF rendering (synthetic stores)."""
import datetime as dt
import importlib.util

import numpy as np

from ctc.utils.repro import REPO_ROOT

spec = importlib.util.spec_from_file_location("cs", REPO_ROOT / "scripts/case_study.py")
cs = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cs)
spec2 = importlib.util.spec_from_file_location("pre", REPO_ROOT / "scripts/preprocess.py")
pre = importlib.util.module_from_spec(spec2)
spec2.loader.exec_module(pre)
CFG = pre.load_yaml(REPO_ROOT / "configs/data/meteosat_iodc.yaml")


def _store(path, start, n, storm_at=None):
    import xarray as xr
    times = np.array([start + dt.timedelta(minutes=15 * i) for i in range(n)], dtype="datetime64[ns]")
    tb = np.full((n, 230, 300), 280.0, np.float32)
    if storm_at is not None:
        tb[storm_at:storm_at + 12, 50:200, 50:250] = 210.0                 # 3 h of deep convection
    ds = xr.Dataset({"tb": (("time", "y", "x"), tb), "valid": (("time",), np.ones(n, bool)),
                     "platform": (("time",), np.array(["Meteosat-9"] * n))}, coords={"time": times})
    pre.write_month(ds, path, CFG)


def test_window_and_stormy_pick(tmp_path):
    t0 = dt.datetime(2025, 8, 3)
    _store(tmp_path / "2025-08_03-03.zarr", t0, 96, storm_at=48)          # storm from 12:00 UTC
    stores = cs.open_stores(tmp_path)
    from ctc.data import meteosat as ms
    grid = ms.grid_from_cfg(CFG)
    t = CFG["eval_tile"]
    tile = grid.tile_slices(tuple(t["lon"]), tuple(t["lat"]))
    picked = cs.stormy_test_times(stores, CFG, tile, k=2)
    assert picked[0] == np.datetime64("2025-08-03T12:00")       # on-hour t0 with most storm frames ahead (11/12)
    assert len(picked) == 2 and abs((picked[1] - picked[0]) / np.timedelta64(1, "h")) >= 6
    w = cs.window(stores, np.datetime64("2025-08-03T11:00"), tile)
    ctx, cv, tgt, tv = w
    assert ctx.shape == (8, 128, 128) and tgt.shape == (12, 128, 128) and cv.all() and tv.all()
    assert cs.window(stores, np.datetime64("2025-08-03T23:00"), tile) is None      # runs past the store


def test_gif_renders(tmp_path):
    rng = np.random.default_rng(0)
    case = {"context": 250 + rng.random((8, 16, 16)), "obs": 250 + rng.random((12, 16, 16)),
            "fc": {"unet": 250 + rng.random((1, 12, 16, 16)), "flow": 230 + 20 * rng.random((4, 12, 16, 16))}}
    meta = {"models": ["unet", "flow"], "lon": np.linspace(74, 86.8, 16), "lat": np.linspace(20.8, 8, 16)}
    p = cs.render_gif(case, meta, "test", tmp_path / "x.gif")
    from PIL import Image
    assert Image.open(p).n_frames == 12
