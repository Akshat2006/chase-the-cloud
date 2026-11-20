import numpy as np
import pytest

from ctc.data import synthetic as syn
from ctc.utils.repro import REPO_ROOT, load_yaml


@pytest.fixture(scope="module")
def cfg():
    return load_yaml(REPO_ROOT / "configs/data/synthetic.yaml")


@pytest.fixture(scope="module")
def seqs(cfg):
    return syn.generate_split(cfg, "test", 8)


def test_shapes_and_ranges(cfg, seqs):
    T = cfg["n_context"] + cfg["n_lead"]
    for s in seqs:
        assert s.tb_true.shape == (T, cfg["height"], cfg["width"])
        assert s.tb_obs.shape == s.tb_true.shape
        assert s.wind.shape == (2, cfg["height"], cfg["width"])
        assert np.all((s.tb_true >= 180) & (s.tb_true <= 320))
        assert s.tb_true.min() < 235.0          # deep convection present


def test_deterministic_by_seed(cfg):
    a = syn.generate_split(cfg, "val", 2)
    b = syn.generate_split(cfg, "val", 2)
    np.testing.assert_array_equal(a[1].tb_true, b[1].tb_true)
    np.testing.assert_array_equal(a[1].births, b[1].births)


def test_dropout_mask(cfg, seqs):
    for s in seqs:
        assert np.all(np.isnan(s.tb_obs[~s.valid]))
        assert np.all(np.isfinite(s.tb_obs[s.valid]))
        assert s.valid[cfg["n_context"] - 1]
        assert np.all(s.sat == 0)              # interleave off by default
    # dropout happens somewhere across the split
    assert any((~s.valid).any() for s in syn.generate_split(cfg, "train", 40))


def test_interleave_and_sat1_bias():
    c = dict(load_yaml(REPO_ROOT / "configs/data/synthetic.yaml"), interleave=True,
             sat1_bias={"offset_k": 1.5, "scale": 1.0})
    s = syn.generate_split(c, "test", 1)[0]
    np.testing.assert_array_equal(s.sat, np.arange(len(s.sat)) % 2)
    d0 = np.nanmean(s.tb_obs[s.sat == 0] - s.tb_true[s.sat == 0])
    d1 = np.nanmean(s.tb_obs[s.sat == 1] - s.tb_true[s.sat == 1])
    assert d0 == 0.0
    assert d1 == pytest.approx(1.5, abs=0.05)


def test_logged_births_are_cold_at_ci_time(cfg, seqs):
    n_checked = 0
    for s in seqs:
        for bt, ct, cy, cx, _ in s.births:
            if ct < 0:
                continue
            assert ct >= bt
            y, x = int(round(cy)), int(round(cx))
            win = s.tb_true[int(ct), max(0, y - 2): y + 3, max(0, x - 2): x + 3]
            assert win.min() < cfg["ci"]["threshold_k"]
            n_checked += 1
    assert n_checked > 5


def test_wind_is_smooth_and_bounded(cfg, seqs):
    for s in seqs:
        sp = np.hypot(*s.wind)
        assert sp.max() < 4.0
        assert np.abs(np.diff(s.wind, axis=1)).max() < 0.2


def test_save_load_roundtrip(cfg, seqs, tmp_path):
    p = tmp_path / "x.npz"
    syn.save_split(seqs[:3], p, cfg["sat1_bias"])
    back = syn.load_split(p)
    np.testing.assert_allclose(back[2].tb_true, seqs[2].tb_true, atol=0.006)   # 0.01 K quantisation
    np.testing.assert_allclose(back[2].tb_obs, seqs[2].tb_obs, atol=0.01)
    np.testing.assert_array_equal(back[2].births, seqs[2].births)
