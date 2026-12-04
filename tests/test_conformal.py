"""M4 conformal: calibrated coverage on fresh data, probability recalibration, harness round trip."""
import json

import numpy as np

from ctc.eval.conformal import ConformalCollector


def _draw(rng, n, M=8, L=3):
    mu = 240 + 20 * rng.standard_normal((n, 1, L, 16, 16))
    ens = mu + 2.0 * rng.standard_normal((n, M, L, 16, 16))          # ensemble spread 2 K ...
    y = mu[:, 0] + 5.0 * rng.standard_normal((n, L, 16, 16))         # ... but the truth scatters 5 K
    return ens, y


def test_underdispersed_ensemble_is_fixed_by_conformal():
    rng = np.random.default_rng(0)
    cal = ConformalCollector(3, 8, alpha=0.1, sub=1)
    for e, y in zip(*_draw(rng, 60)):
        cal.update(e, y, np.ones(3, bool))
    fit = cal.fit()
    assert all(c > 0 for c in fit["c"])                              # intervals must widen
    test = ConformalCollector(3, 8, alpha=0.1, sub=1, calib=json.loads(json.dumps(fit)))
    for e, y in zip(*_draw(rng, 60)):
        test.update(e, y, np.ones(3, bool))
    for r in test.report():
        assert r["coverage_raw"] < 0.7
        assert abs(r["coverage_conformal"] - 0.9) < 0.03             # the Milestone 5 criterion
        assert r["brier_cal"] <= r["brier_raw"] + 1e-9


def test_deterministic_forecast_gets_symmetric_interval():
    rng = np.random.default_rng(1)
    cal = ConformalCollector(2, 1, alpha=0.2, sub=1)
    for _ in range(40):
        f = 240 + rng.standard_normal((1, 2, 8, 8))
        cal.update(f, f[0] + 3 * rng.standard_normal((2, 8, 8)), np.ones(2, bool))
    c = cal.fit()["c"]
    assert all(abs(v - 3 * 1.2816) < 0.4 for v in c)                 # |N(0, 3)| 80% quantile


def test_harness_fits_on_val_and_reports_on_test(tmp_path):
    from ctc.eval.run_eval import evaluate, summary_table
    out = tmp_path / "conf.json"
    evaluate(["persistence", "optflow"], "synthetic", "val", n=6, write=False, conformal_out=out)
    fit = json.loads(out.read_text())
    assert set(fit) == {"persistence", "optflow"} and len(fit["persistence"]["c"]) > 0
    res, cfg = evaluate(["persistence", "optflow"], "synthetic", "test", n=6, write=False, conformal=out)
    row = res["optflow"]["per_lead"][0]
    assert 0 <= row["coverage_conformal"] <= 1 and row["width_conformal_k"] >= 0
    assert "Cov90 conf@60" in summary_table(res, cfg)
