"""95% confidence intervals for the final table: day-block bootstrap over the per-forecast sums.

  python scripts/bootstrap_ci.py --results-glob "kaggle_runs/ci_run/**/results/*_meteosat_iodc_test" \
      --out docs/reports/ci_test

Each harness run writes per_window.npz: for every forecast window and lead the sums behind the pooled
metrics (pixels, |error|, CRPS, contingency counts). Windows from the same day are strongly correlated
(overlapping 5 h windows, one weather regime), so whole days are resampled with replacement, the same
days for every model (paired), and the pooled metric is recomputed from the resampled sums. Reported:
point estimate (all days) and the 2.5 / 97.5 percentiles of B resamples, plus paired differences.
"""
from __future__ import annotations

import argparse
import glob
import json
from pathlib import Path

import numpy as np

LEADS = (60, 180)
METRICS = ("mae", "crps", "csi_235")
PAIRS = (("unet_b2", "persistence"), ("unet_b2", "optflow"), ("flow_m1_res", "unet_b2"),
         ("flow_b3_res", "unet_b2"), ("flow_b3_res", "flow_m1_res"))


def load(run: Path) -> tuple[str, np.ndarray, list[str], np.ndarray]:
    z = np.load(run / "per_window.npz", allow_pickle=False)
    name = run.name.split("_", 1)[1].rsplit("_meteosat_iodc", 1)[0]       # 20261205-xxxxxx_<model>_meteosat...
    return name, z["sums"], [str(c) for c in z["cols"]], z["sample_id"]


def metric(sums: np.ndarray, cols: list[str], name: str, li: int) -> float:
    s = sums[:, li].sum(0) if sums.ndim == 3 else sums[li]
    c = {k: s[i] for i, k in enumerate(cols)}
    if name == "mae":
        return c["abs_err"] / c["n_px"]
    if name == "crps":
        return c["crps"] / c["n_px"]
    if name == "csi_235":
        return c["hits_235"] / max(c["hits_235"] + c["misses_235"] + c["fa_235"], 1)
    raise KeyError(name)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results-glob", required=True)
    ap.add_argument("--out", required=True, help="prefix: writes <out>.json and <out>.md")
    ap.add_argument("--B", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    runs = sorted(Path(p) for p in glob.glob(a.results_glob, recursive=True)
                  if (Path(p) / "per_window.npz").exists())
    if not runs:
        raise SystemExit(f"no per_window.npz under {a.results_glob}")
    data = {}
    for r in runs:
        name, sums, cols, ids = load(r)
        data[name] = (sums, cols, ids)
    ids = next(iter(data.values()))[2]
    for name, (_, _, i2) in data.items():
        assert (i2 == ids).all(), f"{name}: different forecast windows"
    days = np.array([s.split("-", 1)[1][:10] for s in ids])
    uday = np.unique(days)
    groups = [np.where(days == d)[0] for d in uday]
    rng = np.random.default_rng(a.seed)
    draws = [np.concatenate([groups[k] for k in rng.integers(0, len(groups), len(groups))]) for _ in range(a.B)]
    dt_min = 15
    res: dict = {"n_windows": int(len(ids)), "n_days": int(len(uday)), "B": a.B, "models": {}, "diffs": {}}
    boot: dict = {}
    for name, (sums, cols, _) in data.items():
        res["models"][name] = {}
        for met in METRICS:
            for lead in LEADS:
                li = lead // dt_min - 1
                pt = metric(sums, cols, met, li)
                bs = np.array([metric(sums[d], cols, met, li) for d in draws])
                boot[(name, met, lead)] = bs
                res["models"][name][f"{met}@{lead}"] = {"est": float(pt), "lo": float(np.percentile(bs, 2.5)),
                                                        "hi": float(np.percentile(bs, 97.5))}
    for a_, b_ in PAIRS:
        if a_ not in data or b_ not in data:
            continue
        for met in METRICS:
            for lead in LEADS:
                d = boot[(a_, met, lead)] - boot[(b_, met, lead)]
                pt = res["models"][a_][f"{met}@{lead}"]["est"] - res["models"][b_][f"{met}@{lead}"]["est"]
                res["diffs"][f"{a_} - {b_}: {met}@{lead}"] = {
                    "est": float(pt), "lo": float(np.percentile(d, 2.5)), "hi": float(np.percentile(d, 97.5)),
                    "excludes_zero": bool(np.percentile(d, 2.5) > 0 or np.percentile(d, 97.5) < 0)}
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.with_suffix(".json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    f = lambda v: f"{v['est']:.2f} [{v['lo']:.2f}, {v['hi']:.2f}]"          # noqa: E731
    hdr = [f"{m}@{l}" for m in METRICS for l in LEADS]
    lines = [f"{res['n_windows']} forecasts on {res['n_days']} days; 95% CI by day-block bootstrap (B={a.B})", "",
             "| model | " + " | ".join(hdr) + " |", "|---|" + "---|" * len(hdr)]
    for name, row in res["models"].items():
        lines.append(f"| {name} | " + " | ".join(f(row[h]) for h in hdr) + " |")
    lines += ["", "| paired difference | estimate [95% CI] | CI excludes 0 |", "|---|---|---|"]
    for k, v in res["diffs"].items():
        lines.append(f"| {k} | {f(v)} | {'yes' if v['excludes_zero'] else 'no'} |")
    out.with_suffix(".md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
