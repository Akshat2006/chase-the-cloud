"""Fewer false alarms for new storms: the k-of-M consensus forecast of convective initiation (CI).

The harness scores CI member by member (counts pooled over the 8 members), so every storm that any single
member invents counts as a forecast; most are false alarms. Here the members' predicted births are merged
(ctc.eval.ci_objects.consensus_births) and a new storm is forecast only where at least k of the M
members predict one within 30 km / +-30 min. k is chosen on Val (highest object CSI) and then applied once
to Test. Reads the ci_births.npz files that run_eval writes.

  python scripts/ci_consensus.py --val-glob "kaggle_runs/ci_run2/**/results/*_meteosat_iodc_val" \
      --test-glob "kaggle_runs/ci_run2/**/results/*_meteosat_iodc_test" --out docs/reports/ci_consensus
"""
from __future__ import annotations

import argparse
import glob
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from ctc.eval.ci_objects import consensus_births, match_births  # noqa: E402

LABEL = {"persistence": "Persistence", "optflow": "Optical flow", "unet_b2": "UNet (B2)",
         "flow_b3_res": "B3 (shared noise)", "flow_m1_res": "M1 (per-frame noise)"}


def load(pattern: str) -> dict:
    out = {}
    for p in sorted(glob.glob(pattern, recursive=True)):
        f = Path(p) / "ci_births.npz"
        if f.exists():
            name = Path(p).name.split("_", 1)[1].rsplit("_meteosat_iodc", 1)[0]
            out[name] = dict(np.load(f, allow_pickle=False))
    return out


def per_forecast_counts(z: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """counts[f, k-1] = (n_obs, n_pred, hits) of the k-of-M consensus for forecast f, k = 1..M;
    pooled[f] = (n_obs * M, n_pred, hits) of the member-by-member score the harness reports; sample ids."""
    M, F = int(z["n_members"]), int(z["n_forecasts"])
    R, tol = float(z["radius_px"]), int(z["tol_steps"])
    obs, pred = z["obs"], z["pred"]
    counts = np.zeros((F, M, 3), np.int64)
    pooled = np.zeros((F, 3), np.int64)
    for f in range(F):
        o = obs[obs[:, 0] == f, 1:4].astype(np.float64)
        p = pred[pred[:, 0] == f, 1:5].astype(np.float64)              # (member, lead, y, x)
        pooled[f, 0] = len(o) * M
        pooled[f, 1] = len(p)
        pooled[f, 2] = sum(match_births(p[p[:, 0] == m, 1:], o, R, tol) for m in range(M))
        cons = consensus_births(p, R, tol)
        for k in range(1, M + 1):
            kept = cons[cons[:, 3] >= k, :3]
            counts[f, k - 1] = (len(o), len(kept), match_births(kept, o, R, tol))
    return counts, pooled, z["sample_id"]


def scores(c: np.ndarray) -> dict:
    n_obs, n_pred, hits = (float(v) for v in c)
    nan = float("nan")
    return {"hit_rate": hits / n_obs if n_obs else nan, "far": (n_pred - hits) / n_pred if n_pred else nan,
            "csi": hits / (n_obs + n_pred - hits) if n_obs + n_pred - hits else nan,
            "n_obs": int(n_obs), "n_pred": int(n_pred), "hits": int(hits)}


def day_groups(ids: np.ndarray) -> list[np.ndarray]:
    days = np.array([str(s).split("-", 1)[1][:10] for s in ids])
    return [np.where(days == d)[0] for d in np.unique(days)]


def boot_ci(per_f: np.ndarray, draws: list[np.ndarray]) -> dict:
    vals = {k: [] for k in ("hit_rate", "far", "csi")}
    for d in draws:
        s = scores(per_f[d].sum(0))
        for k in vals:
            vals[k].append(s[k])
    return {k: [float(np.nanpercentile(v, 2.5)), float(np.nanpercentile(v, 97.5))] for k, v in vals.items()}


def fmt(v: float) -> str:
    return "–" if v is None or not np.isfinite(v) else f"{v:.3f}"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--val-glob", required=True)
    ap.add_argument("--test-glob", required=True)
    ap.add_argument("--out", required=True, help="prefix: writes <out>.json and <out>.md")
    ap.add_argument("--B", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    val, test = load(a.val_glob), load(a.test_glob)
    if not val or not test:
        raise SystemExit(f"need ci_births.npz for Val ({len(val)} found) and Test ({len(test)} found)")
    res: dict = {"criterion": "k maximising object CSI on Val", "models": {}}
    rng = np.random.default_rng(a.seed)
    draws = None
    lines_sweep = []
    for name in [m for m in LABEL if m in test and m in val]:
        vc, _, _ = per_forecast_counts(val[name])
        tc, tpool, tids = per_forecast_counts(test[name])
        if draws is None:
            g = day_groups(tids)
            draws = [np.concatenate([g[i] for i in rng.integers(0, len(g), len(g))]) for _ in range(a.B)]
            res["n_test_forecasts"], res["n_test_days"], res["B"] = int(len(tids)), len(g), a.B
        M = vc.shape[1]
        sweep = [scores(vc[:, k].sum(0)) | {"k": k + 1} for k in range(M)]
        csis = [s["csi"] if np.isfinite(s["csi"]) else -1 for s in sweep]
        kbest = int(np.argmax(csis))
        r = {"n_members": M, "k": kbest + 1, "val_sweep": sweep,
             "test_pooled": scores(tpool.sum(0)), "test_pooled_ci": boot_ci(tpool, draws),
             "test_consensus": scores(tc[:, kbest].sum(0)), "test_consensus_ci": boot_ci(tc[:, kbest], draws),
             "test_sweep": [scores(tc[:, k].sum(0)) | {"k": k + 1} for k in range(M)]}
        res["models"][name] = r
        if M > 1:
            lines_sweep.append(f"| {LABEL[name]} | " + " | ".join(
                f"{fmt(s['csi'])} ({fmt(s['far'])})" for s in sweep) + " |")
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.with_suffix(".json").write_text(json.dumps(res, indent=1), encoding="utf-8")

    def cell(s: dict, ci: dict, key: str) -> str:
        return f"{fmt(s[key])} [{fmt(ci[key][0])}, {fmt(ci[key][1])}]"
    md = [f"New-storm (CI) objects on Test: {res['n_test_forecasts']} forecasts, {res['n_test_days']} days; "
          f"95% CI by day-block bootstrap (B={a.B}). k chosen on Val (highest CSI).", "",
          "| Model | Scoring | Hit rate | False-alarm ratio | CSI | Predicted / observed |", "|---|---|---|---|---|---|"]
    for name, r in res["models"].items():
        p, c = r["test_pooled"], r["test_consensus"]
        if r["n_members"] > 1:
            md.append(f"| {LABEL[name]} | each member (as before) | {cell(p, r['test_pooled_ci'], 'hit_rate')} | "
                      f"{cell(p, r['test_pooled_ci'], 'far')} | {cell(p, r['test_pooled_ci'], 'csi')} | "
                      f"{p['n_pred']} / {p['n_obs']} |")
            md.append(f"| {LABEL[name]} | ≥ {r['k']} of {r['n_members']} members agree | "
                      f"{cell(c, r['test_consensus_ci'], 'hit_rate')} | {cell(c, r['test_consensus_ci'], 'far')} | "
                      f"{cell(c, r['test_consensus_ci'], 'csi')} | {c['n_pred']} / {c['n_obs']} |")
        else:
            md.append(f"| {LABEL[name]} | single forecast | {cell(c, r['test_consensus_ci'], 'hit_rate')} | "
                      f"{cell(c, r['test_consensus_ci'], 'far')} | {cell(c, r['test_consensus_ci'], 'csi')} | "
                      f"{c['n_pred']} / {c['n_obs']} |")
    if lines_sweep:
        M = max(r["n_members"] for r in res["models"].values())
        md += ["", "Val sweep: CSI (false-alarm ratio) when at least k members must agree.", "",
               "| Model | " + " | ".join(f"k={k}" for k in range(1, M + 1)) + " |", "|---|" + "---|" * M] + lines_sweep
    out.with_suffix(".md").write_text("\n".join(md) + "\n", encoding="utf-8")
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")     # the Windows console is cp1252
    print("\n".join(md))
    print(f"\nwrote {out.with_suffix('.json')} and {out.with_suffix('.md')}")


if __name__ == "__main__":
    main()
