"""Milestone 2 plumbing: training windows from overlapping stores, UNet start state, forecaster padding."""
import datetime as dt
import importlib.util

import numpy as np
import pytest

from ctc.data.train_windows import TrainWindows, load_timeline
from ctc.utils.repro import REPO_ROOT

spec = importlib.util.spec_from_file_location("pre", REPO_ROOT / "scripts/preprocess.py")
pre = importlib.util.module_from_spec(spec)
spec.loader.exec_module(pre)
CFG = pre.load_yaml(REPO_ROOT / "configs/data/meteosat_iodc.yaml")


def _store(path, start: dt.datetime, n: int, value: float, invalid=()):
    import xarray as xr
    ny, nx = 230, 300
    times = np.array([start + dt.timedelta(minutes=15 * i) for i in range(n)], dtype="datetime64[ns]")
    tb = np.full((n, ny, nx), value, np.float32)
    valid = np.ones(n, bool)
    for i in invalid:
        valid[i] = False
        tb[i] = np.nan
    ds = xr.Dataset({"tb": (("time", "y", "x"), tb), "valid": (("time",), valid),
                     "platform": (("time",), np.array(["Meteosat-9"] * n))}, coords={"time": times})
    pre.write_month(ds, path, CFG)


def test_overlapping_stores_first_valid_copy_wins(tmp_path):
    t0 = dt.datetime(2022, 7, 1)
    _store(tmp_path / "2022-07_01-01.zarr", t0, 12, 250.0, invalid=(10,))
    _store(tmp_path / "2022-07_01-02.zarr", t0 + dt.timedelta(hours=2), 12, 260.0)   # overlaps slots 8-11
    times, valid, data = load_timeline(tmp_path, "*.zarr", ("tb",))
    assert len(times) == 20 and len(np.unique(times)) == 20 and valid.all()
    tb = data["tb"].astype(np.float32) * 0.01 + 180
    np.testing.assert_allclose(tb[8, 0, 0], 250.0, atol=0.01)      # first store's valid copy kept
    np.testing.assert_allclose(tb[10, 0, 0], 260.0, atol=0.01)     # invalid in store 1 -> store 2's copy


def test_windows_are_fully_valid_and_normalised(tmp_path):
    t0 = dt.datetime(2022, 7, 1)
    _store(tmp_path / "2022-07.zarr", t0, 24, 230.0, invalid=(5,))
    w = TrainWindows("train", zarr_dir=tmp_path, n_context=2, n_lead=2, crop=64)
    T = 4
    assert len(w) > 0
    for i in w.starts:
        assert w.valid[i:i + T].all()
    x, y = w.window(0)
    assert x.shape == (2, 64, 64) and y.shape == (2, 64, 64)
    np.testing.assert_allclose(x, (230.0 - 250.0) / 40.0, atol=1e-3)
    assert len(TrainWindows("val", zarr_dir=tmp_path, n_context=2, n_lead=2)) == 0     # July 2022 is Train


def test_unet_starts_as_persistence_and_forecaster_pads(tmp_path):
    torch = pytest.importorskip("torch")
    from ctc.data.sources.base import Sample
    from ctc.models.unet import UNetForecaster, build_model
    mcfg = {"base": 8, "mults": [1, 2, 4, 4], "blocks": 1}
    m = build_model(mcfg, 4, 3, 1)
    x = torch.randn(1, 4, 40, 48)
    assert torch.allclose(m(x), x[:, 3:4].expand(1, 3, 40, 48))
    cfg = {"data": {"n_context": 4, "n_lead": 3, "variables": ["tb"]}, "model": mcfg}
    torch.save({"model": m.state_dict(), "ema": m.state_dict(), "config": cfg, "normalise": CFG["normalise"]},
               tmp_path / "best.pt")
    f = UNetForecaster(tmp_path / "best.pt", device="cpu")
    ctx = np.full((4, 37, 45), 240.0, np.float32)
    ctx[1] = np.nan                                  # a missing context frame is filled, not propagated
    s = Sample(context=ctx, context_valid=np.array([True, False, True, True]),
               target=np.zeros((3, 37, 45), np.float32), target_valid=np.ones(3, bool), pixel_km=11, dt_min=15)
    out = f.predict(s, 3, 1, None)
    assert out.shape == (1, 3, 37, 45)
    np.testing.assert_allclose(out, 240.0, atol=1e-3)


def test_lr_schedule_warmup_then_cosine():
    pytest.importorskip("torch")
    from ctc.train.loop import lr_at
    cfg = {"optim": {"lr": 1e-3, "warmup": 10, "steps": 100, "min_lr_frac": 0.1}}
    lrs = [lr_at(s, cfg) for s in range(100)]
    assert lrs[0] < lrs[9] and abs(lrs[9] - 1e-3) < 1e-9
    assert all(a >= b for a, b in zip(lrs[10:], lrs[11:])) and lrs[-1] >= 1e-4 - 1e-9
