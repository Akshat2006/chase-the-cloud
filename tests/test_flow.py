"""Milestone 2/3 generative model: flow-matching video model (B3 / M1 Diffusion Forcing) and its training."""
import datetime as dt

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from ctc.models.flow import FlowForecaster, build_flow  # noqa: E402

MCFG = {"kind": "flow", "noise": "per_frame", "residual": "last", "base": 8, "mults": [1, 2, 4, 4], "blocks": 1}


def test_loss_finite_and_noise_modes():
    torch.manual_seed(0)
    x, y = torch.randn(3, 4, 32, 40), torch.randn(3, 5, 32, 40)
    for noise in ("per_frame", "uniform"):
        m = build_flow(MCFG | {"noise": noise}, 4, 5, 1)
        t = m.sample_t(3, "cpu")
        assert t.shape == (3, 5) and ((t > 0) & (t < 1)).all()
        assert (t == t[:, :1]).all() == (noise == "uniform")      # B3 shares one level; M1 draws per frame
        loss = m.loss(x, y)
        loss.backward()
        assert torch.isfinite(loss)


def test_pyramid_sampling_ends_clean_and_holds_known_frames():
    torch.manual_seed(0)
    m = build_flow(MCFG, 4, 5, 1).eval()
    with torch.no_grad():
        for p in m.net.out[-1].parameters():          # a non-trivial velocity field
            p.normal_(0, 0.1)
    x = torch.randn(2, 4, 16, 16)
    known = torch.randn(2, 5, 16, 16)
    mask = torch.tensor([False, True, False, False, True])
    y = m.sample(x, n_steps=4, schedule="pyramid", known=known, known_mask=mask)
    assert y.shape == (2, 5, 16, 16) and torch.isfinite(y).all()
    torch.testing.assert_close(y[:, mask], known[:, mask])     # gap filling: observed frames kept exactly
    g1, g2 = torch.Generator().manual_seed(1), torch.Generator().manual_seed(1)
    torch.testing.assert_close(m.sample(x, 4, generator=g1), m.sample(x, 4, generator=g2))


def test_unet_residual_wraps_frozen_b2():
    from ctc.models.unet import build_model
    ucfg = {"base": 8, "mults": [1, 2, 4, 4], "blocks": 1}
    m = build_flow(MCFG | {"residual": "unet", "unet_model": ucfg}, 4, 5, 1)
    trainable = {n for n, p in m.named_parameters() if p.requires_grad}
    assert trainable and not any(n.startswith("base_model.") for n in trainable)
    b2 = build_model(ucfg, 4, 5, 1)
    x = torch.randn(1, 4, 16, 16)
    torch.testing.assert_close(m.mean(x), b2(x))          # both start as persistence (zero-init output)


def test_forecaster_ensemble_shape_and_res_scale_roundtrip(tmp_path):
    from ctc.data.sources.base import Sample
    from ctc.utils.repro import REPO_ROOT, load_yaml
    norm = load_yaml(REPO_ROOT / "configs/data/meteosat_iodc.yaml")["normalise"]
    m = build_flow(MCFG, 4, 3, 1)
    m.res_scale.fill_(0.25)
    cfg = {"data": {"n_context": 4, "n_lead": 3, "variables": ["tb"]}, "model": MCFG | {"sample_steps": 3}}
    torch.save({"model": m.state_dict(), "ema": m.state_dict(), "config": cfg, "normalise": norm},
               tmp_path / "best.pt")
    f = FlowForecaster(tmp_path / "best.pt", device="cpu")
    assert float(f.model.res_scale[0]) == 0.25
    ctx = np.full((4, 37, 45), 240.0, np.float32)
    ctx[1] = np.nan
    s = Sample(context=ctx, context_valid=np.array([True, False, True, True]),
               target=np.zeros((3, 37, 45), np.float32), target_valid=np.ones(3, bool), pixel_km=11, dt_min=15)
    out = f.predict(s, 3, 10, np.random.default_rng(0))
    assert out.shape == (10, 3, 37, 45) and np.isfinite(out).all()
    assert out.std(axis=0).mean() > 0                    # members differ


def _store(pre, cfg, path, start, n, rng):
    import xarray as xr
    times = np.array([start + dt.timedelta(minutes=15 * i) for i in range(n)], dtype="datetime64[ns]")
    tb = (250 + 20 * rng.standard_normal((n, 230, 300))).astype(np.float32)
    ds = xr.Dataset({"tb": (("time", "y", "x"), tb), "valid": (("time",), np.ones(n, bool)),
                     "platform": (("time",), np.array(["Meteosat-9"] * n))}, coords={"time": times})
    pre.write_month(ds, path, cfg)


def test_flow_training_smoke_and_resume(tmp_path):
    """--smoke on tiny fake stores: trains, validates by sampling, checkpoints, resumes."""
    import importlib.util

    from ctc.train.loop import main
    from ctc.utils.repro import REPO_ROOT
    spec = importlib.util.spec_from_file_location("pre", REPO_ROOT / "scripts/preprocess.py")
    pre = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(pre)
    cfg = pre.load_yaml(REPO_ROOT / "configs/data/meteosat_iodc.yaml")
    rng = np.random.default_rng(0)
    zd = tmp_path / "zarr"
    _store(pre, cfg, zd / "2022-07.zarr", dt.datetime(2022, 7, 1), 24, rng)
    _store(pre, cfg, zd / "2025-07.zarr", dt.datetime(2025, 7, 1), 24, rng)
    out = tmp_path / "ck"
    args = ["--config", str(REPO_ROOT / "configs/train/flow_m1.yaml"), "--zarr-dir", str(zd), "--out", str(out),
            "--smoke", "--device", "cpu"]
    res = main(args)
    assert res["steps"] == 20 and np.isfinite(res["best_val"]) and (out / "best.pt").exists()
    st = torch.load(out / "last.pt", map_location="cpu", weights_only=False)
    assert float(st["model"]["res_scale"].min()) > 0.1                     # estimated, not the default 1
    assert "val_crps60_k" in st["history"][-1]
    res2 = main(args + ["--steps", "30"])
    assert res2["steps"] == 30


def test_flow_on_top_of_trained_unet_smoke(tmp_path):
    """The final recipe: train B2, then M1 generating the residual over that frozen B2 (--unet-ckpt)."""
    import importlib.util

    from ctc.train.loop import main
    from ctc.utils.repro import REPO_ROOT
    spec = importlib.util.spec_from_file_location("pre", REPO_ROOT / "scripts/preprocess.py")
    pre = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(pre)
    cfg = pre.load_yaml(REPO_ROOT / "configs/data/meteosat_iodc.yaml")
    rng = np.random.default_rng(1)
    zd = tmp_path / "zarr"
    _store(pre, cfg, zd / "2022-07.zarr", dt.datetime(2022, 7, 1), 24, rng)
    _store(pre, cfg, zd / "2025-07.zarr", dt.datetime(2025, 7, 1), 24, rng)
    common = ["--zarr-dir", str(zd), "--smoke", "--device", "cpu"]
    main(["--config", str(REPO_ROOT / "configs/train/unet_b2.yaml"), "--out", str(tmp_path / "u")] + common)
    ub = tmp_path / "u" / "best.pt"
    res = main(["--config", str(REPO_ROOT / "configs/train/flow_m1_res.yaml"), "--out", str(tmp_path / "f"),
                "--unet-ckpt", str(ub)] + common)
    assert res["steps"] == 20 and np.isfinite(res["best_val"])
    st = torch.load(tmp_path / "f" / "best.pt", map_location="cpu", weights_only=False)
    ust = torch.load(ub, map_location="cpu", weights_only=False)
    k = next(n for n in ust["ema"] if n.endswith("weight"))
    torch.testing.assert_close(st["ema"][f"base_model.{k}"], ust["ema"][k])     # B2 stayed frozen
    f = FlowForecaster(tmp_path / "f" / "best.pt", device="cpu")                 # loads without the B2 file
    assert f.model.residual == "unet"
