import numpy as np
import pytest

from ctc.data.sources.base import Sample
from ctc.data.sources.synthetic import SyntheticSource
from ctc.models import get_model
from ctc.models.optflow import estimate_motion


def _translating_sample(shift=(1, 2), tc=4, L=4, n=64):
    """Textured cold field translated by (dy, dx) px per step."""
    rng = np.random.default_rng(0)
    from scipy import ndimage
    base = ndimage.gaussian_filter(rng.normal(size=(n + 40, n + 40)), 3)
    base = 290 - 80 * (base - base.min()) / (base.max() - base.min())
    dy, dx = shift
    frames = np.stack([base[20 - t * dy: 20 - t * dy + n, 20 - t * dx: 20 - t * dx + n] for t in range(tc + L)])
    return Sample(context=frames[:tc].astype(np.float32), context_valid=np.ones(tc, bool),
                  target=frames[tc:].astype(np.float32), target_valid=np.ones(L, bool),
                  pixel_km=10, dt_min=15)


@pytest.mark.parametrize("name", ["persistence", "optflow"])
def test_model_output_shape(name):
    s = next(SyntheticSource().samples("val", 1))
    out = get_model(name).predict(s, 12, 1, np.random.default_rng(0))
    assert out.shape == (1, 12) + s.target.shape[1:]
    assert np.isfinite(out).all()
    assert out.min() >= 170 and out.max() <= 330


def test_persistence_uses_last_valid_frame():
    s = _translating_sample()
    s.context[-1] = np.nan
    s.context_valid[-1] = False
    out = get_model("persistence").predict(s, 3, 1, None)
    np.testing.assert_array_equal(out[0, 2], s.context[-2])


def test_optflow_recovers_translation():
    s = _translating_sample(shift=(1, 2))
    V = estimate_motion(s.context, s.context_valid)
    inner = (slice(None), slice(16, -16), slice(16, -16))
    assert np.median(V[0][inner[1:]]) == pytest.approx(2.0, abs=0.3)   # u (x)
    assert np.median(V[1][inner[1:]]) == pytest.approx(1.0, abs=0.3)   # v (y)
    of = get_model("optflow").predict(s, 4, 1, None)[0]
    pe = get_model("persistence").predict(s, 4, 1, None)[0]
    err_of = np.abs(of - s.target)[inner].mean()
    err_pe = np.abs(pe - s.target)[inner].mean()
    assert err_of < 0.5 * err_pe


def test_optflow_handles_gap_in_context():
    s = _translating_sample(shift=(0, 2), tc=5)
    s.context[-2] = np.nan
    s.context_valid[-2] = False
    V = estimate_motion(s.context, s.context_valid)
    assert np.median(V[0][16:-16, 16:-16]) == pytest.approx(2.0, abs=0.4)


def test_optflow_motion_matches_synthetic_wind():
    errs = []
    for s in SyntheticSource().samples("val", 6):
        V = estimate_motion(s.context, s.context_valid)
        cold = s.context[-1] < 260
        if cold.sum() < 200:
            continue
        errs.append(np.median(np.hypot(*(V - s.extras["wind"]))[cold]))
    assert np.median(errs) < 0.6     # px/step
