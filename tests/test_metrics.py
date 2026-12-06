"""Metric unit tests against hand-computed cases (Milestone 0 acceptance)."""
import numpy as np
import pytest

from ctc.eval import metrics as M
from ctc.eval.ci_objects import consensus_births, detect_births, match_births, score_consensus


# ---------------- categorical
def test_contingency_csi_pod_far_hand():
    fc = np.array([[200.0, 240.0], [230.0, 250.0]])
    obs = np.array([[210.0, 220.0], [240.0, 250.0]])
    h, m, f, cn = M.contingency(fc, obs, 235.0)
    assert (h, m, f, cn) == (1, 1, 1, 1)
    csi, pod, far = M.csi_pod_far(h, m, f)
    assert csi == pytest.approx(1 / 3)
    assert pod == pytest.approx(0.5)
    assert far == pytest.approx(0.5)


def test_contingency_ignores_nan_obs():
    fc = np.array([200.0, 200.0])
    obs = np.array([200.0, np.nan])
    assert M.contingency(fc, obs, 235.0) == (1, 0, 0, 0)


def test_csi_no_events_is_nan():
    assert np.isnan(M.csi_pod_far(0, 0, 0)[0])


# ---------------- FSS
def test_fss_hand_3x3_shift():
    obs = np.full((3, 3), 300.0)
    fc = np.full((3, 3), 300.0)
    obs[1, 1] = 200.0
    fc[1, 2] = 200.0
    assert M.fss(fc, obs, 235.0, 1) == pytest.approx(0.0)
    # window 3: Po = 1/9 everywhere; Pf = 0 in column 0, 1/9 elsewhere -> 1 - (3/81)/(15/81)
    assert M.fss(fc, obs, 235.0, 3) == pytest.approx(0.8)


def test_fss_perfect_and_empty():
    rng = np.random.default_rng(0)
    obs = rng.uniform(200, 300, (32, 32))
    assert M.fss(obs, obs, 235.0, 5) == pytest.approx(1.0)
    warm = np.full((8, 8), 300.0)
    assert np.isnan(M.fss(warm, warm, 235.0, 3))


def test_fss_window_odd():
    assert M.fss_window(10, 10) == 1
    assert M.fss_window(30, 10) == 3
    assert M.fss_window(40, 10) == 5   # 4 -> next odd


# ---------------- fair CRPS
@pytest.mark.parametrize("ens,y,expected", [
    ([1.0, 3.0], 2.0, 0.0),
    ([0.0, 0.0], 1.0, 1.0),
    ([0.0, 2.0, 4.0], 1.0, 1.0 / 3.0),
    ([5.0], 2.0, 3.0),                 # M = 1 reduces to absolute error
])
def test_crps_fair_hand(ens, y, expected):
    v = M.crps_fair(np.array(ens)[:, None], np.array([y]))
    assert v[0] == pytest.approx(expected)


def test_crps_fair_matches_bruteforce():
    rng = np.random.default_rng(1)
    ens, obs = rng.normal(size=(7, 50)), rng.normal(size=50)
    np.testing.assert_allclose(M.crps_fair(ens, obs), M.crps_fair_bruteforce(ens, obs), atol=1e-12)


def test_crps_fair_unbiased_for_exchangeable_ensemble():
    # a member drawn from the same law as obs: expected fair CRPS independent of M
    rng = np.random.default_rng(2)
    obs = rng.normal(size=200_000)
    c2 = M.crps_fair(rng.normal(size=(2, obs.size)), obs).mean()
    c8 = M.crps_fair(rng.normal(size=(8, obs.size)), obs).mean()
    assert c2 == pytest.approx(c8, rel=0.02)
    assert c8 == pytest.approx(1 / np.sqrt(np.pi), rel=0.02)   # CRPS of N(0,1) vs N(0,1) obs


# ---------------- ensemble calibration
def test_spread_skill_and_rank_hist_calibrated():
    rng = np.random.default_rng(3)
    cfg = {"thresholds_k": [235.0], "fss_km": [10.0], "prob_threshold_k": 235.0, "reliability_bins": 10}
    acc = M.MetricAccumulator(cfg, n_lead=1, pixel_km=10, dt_min=15)
    for _ in range(20):
        mu = rng.uniform(220, 260, (1, 32, 32))
        obs = mu + rng.normal(0, 5, mu.shape)
        ens = mu[None] + rng.normal(0, 5, (8,) + mu.shape)
        acc.update(ens.astype(np.float32), obs, np.array([True]))
    out = acc.finalize()
    assert out["per_lead"][0]["spread_skill"] == pytest.approx(1.0, abs=0.03)
    r = np.array(out["rank_histogram"], float)
    assert len(r) == 9
    assert np.all(np.abs(r / r.sum() - 1 / 9) < 0.01)


def test_psd_smoothing_reduces_high_freq():
    from scipy import ndimage
    rng = np.random.default_rng(4)
    x = rng.normal(size=(64, 64))
    p, ps = M.radial_psd(x), M.radial_psd(ndimage.gaussian_filter(x, 2))
    assert ps[20:].mean() < 0.1 * p[20:].mean()


# ---------------- convective initiation
def _blob(h, w, cy, cx, r, tb=200.0, bg=290.0):
    yy, xx = np.mgrid[0:h, 0:w]
    f = np.full((h, w), bg)
    f[(yy - cy) ** 2 + (xx - cx) ** 2 <= r * r] = tb
    return f


def test_detect_births_ignores_advected_and_counts_new_once():
    h = w = 40
    existing = np.stack([_blob(h, w, 10, 10, 3) < 235] * 3)
    frames = np.stack([
        _blob(h, w, 10, 10, 3),                                   # only the old storm
        np.minimum(_blob(h, w, 10, 10, 3), _blob(h, w, 30, 30, 2)),   # new storm appears
        np.minimum(_blob(h, w, 10, 10, 3), _blob(h, w, 30, 31, 3)),   # it grows/moves: not a 2nd birth
    ])
    b = detect_births(frames, existing, 235.0, min_area=4, dilate_px=1)
    assert b.shape == (1, 3)
    assert b[0, 0] == 1 and abs(b[0, 1] - 30) < 1 and abs(b[0, 2] - 30) < 1


def test_match_births_radius_and_time():
    obs = np.array([[2, 10, 10], [5, 30, 30]], float)
    pred = np.array([[3, 11, 10], [5, 50, 50], [9, 30, 30]], float)
    assert match_births(pred, obs, radius_px=3, tol_steps=2) == 1
    assert match_births(pred, obs, radius_px=3, tol_steps=4) == 2


def test_consensus_merges_members_and_filters_by_agreement():
    # members 0-2 predict the same storm (within 2 px / 1 step); member 3 invents one far away
    births = np.array([[0, 2, 10, 10], [1, 2, 11, 10], [2, 3, 10, 12], [3, 5, 50, 50]], float)
    cons = consensus_births(births, radius_px=3, tol_steps=2)
    assert len(cons) == 2                                   # one storm counted once, plus the lone one
    assert sorted(cons[:, 3].tolist()) == [1, 3]
    obs = np.array([[2, 10, 11]], float)
    rec = [(obs, cons)]
    any1 = score_consensus(rec, 1, 3, 2)
    agree2 = score_consensus(rec, 2, 3, 2)
    assert (any1["hits"], any1["n_pred"]) == (1, 2) and any1["far"] == 0.5
    assert (agree2["hits"], agree2["n_pred"]) == (1, 1) and agree2["far"] == 0.0
    assert len(consensus_births(np.zeros((0, 4)), 3, 2)) == 0
