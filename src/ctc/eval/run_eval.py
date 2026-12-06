"""Shared evaluation harness (brief Section 7).

    python -m ctc.eval.run_eval --model persistence,optflow --data synthetic --split test

Writes results/<run>/{metrics.json, per_lead.csv, config.yaml, meta.json, *.png} per model and a
comparison table. Real-data Test split is locked unless --final is passed (report once, at the end).

M4 conformal calibration (src/ctc/eval/conformal.py): --conformal-out FILE fits every model's interval
widening and probability recalibration on this split (Val); --conformal FILE reports coverage, interval
width and Brier raw vs calibrated on this split (Test).
"""
from __future__ import annotations

import argparse
import csv
import json
import time

import numpy as np

from ctc.eval.ci_objects import CIScorer
from ctc.eval.conformal import ConformalCollector
from ctc.eval.metrics import MetricAccumulator
from ctc.eval.plots import plot_compare, plot_run
from ctc.models import get_model
from ctc.models.optflow import estimate_motion
from ctc.models.base import last_valid_frame
from ctc.utils.repro import REPO_ROOT, load_yaml, make_run_dir, set_seed, write_run_meta


def get_source(name: str, data_config: str | None = None):
    if name == "synthetic":
        from ctc.data.sources.synthetic import SyntheticSource
        return SyntheticSource()
    if name == "meteosat_iodc":
        from ctc.data.sources.meteosat import MeteosatSource
        return MeteosatSource(data_config) if data_config else MeteosatSource()
    raise KeyError(f"unknown data source '{name}' (synthetic | meteosat_iodc)")


def model_label(spec: str) -> str:
    """'unet=checkpoints/unet_b2/best.pt' -> 'unet_b2' (run folder of the checkpoint); plain names unchanged."""
    if "=" not in spec:
        return spec
    from pathlib import Path
    kind, ckpt = spec.split("=", 1)
    run = Path(ckpt).parent.name
    return run if run.startswith(kind) else f"{kind}_{run}"


def evaluate(model_names, data, split, n=None, eval_cfg_path=REPO_ROOT / "configs/eval.yaml",
             seed=0, write=True, data_config=None, conformal_out=None, conformal=None):
    cfg = load_yaml(eval_cfg_path)
    rng = set_seed(seed)
    source = get_source(data, data_config)
    samples = list(source.samples(split, n))
    s0 = samples[0]
    L = s0.target.shape[0]
    models = {model_label(m): get_model(m) for m in model_names}
    accs = {m: MetricAccumulator(cfg, L, s0.pixel_km, s0.dt_min, seed) for m in models}
    cis = {m: CIScorer(cfg, s0.pixel_km, s0.dt_min) for m in models}
    times = {m: [] for m in models}
    calib = json.loads(open(conformal, encoding="utf-8").read()) if conformal else {}
    confs = {}
    if conformal_out or conformal:
        for m, model in models.items():
            if conformal and m not in calib:
                print(f"[{m}] no conformal calibration in {conformal}; skipped")
                continue
            confs[m] = ConformalCollector(L, 1 if model.deterministic else cfg["n_members"],
                                          cfg.get("conformal_alpha", 0.1), cfg["prob_threshold_k"],
                                          calib=calib.get(m))

    for s in samples:
        V = estimate_motion(s.context, s.context_valid)     # shared, model-independent
        last = last_valid_frame(s.context, s.context_valid)
        for name, model in models.items():
            n_mem = 1 if model.deterministic else cfg["n_members"]
            t0 = time.perf_counter()
            ens = model.predict(s, L, n_mem, rng)
            times[name].append(time.perf_counter() - t0)
            assert ens.shape == (n_mem, L) + s.target.shape[1:], ens.shape
            accs[name].update(ens, s.target, s.target_valid)
            cis[name].update(ens, s.target, last, V, s.births)
            if name in confs:
                confs[name].update(ens, s.target, s.target_valid)

    results = {}
    for name, model in models.items():
        m = accs[name].finalize()
        m.update(cis[name].finalize())
        m["cost"] = {"params": model.n_params(), "sec_per_forecast": float(np.mean(times[name])),
                     "n_members": accs[name].m, "peak_vram_mb": None}
        m["info"] = {"model": name, "data": data, "split": split, "n_samples": len(samples)}
        if conformal and name in confs:
            rep_rows = confs[name].report()
            for r, row in zip(m["per_lead"], rep_rows):
                r.update({k: v for k, v in row.items() if k != "lead_idx"})
            m["conformal"] = {"calibration": conformal, "alpha": calib[name]["alpha"]}
        results[name] = m
        if write:
            run = make_run_dir(f"{name}_{data}_{split}")
            write_run_meta(run, {"eval": cfg, "model": name, "data": data, "split": split, "n": n}, seed)
            with open(run / "metrics.json", "w", encoding="utf-8") as f:
                json.dump(m, f, indent=2)
            keys = sorted({k for r in m["per_lead"] for k in r}, key=lambda k: (k != "lead_min", k))
            with open(run / "per_lead.csv", "w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=keys)
                w.writeheader()
                w.writerows(m["per_lead"])
            plot_run(m, run)
            np.savez_compressed(run / "per_window.npz", sums=np.stack(accs[name].per_sample),
                                cols=np.array(MetricAccumulator.SAMPLE_COLS),
                                sample_id=np.array([s.sample_id for s in samples]))
            np.savez_compressed(run / "ci_births.npz", sample_id=np.array([s.sample_id for s in samples]),
                                n_members=np.int64(accs[name].m), **cis[name].births_arrays())
            print(f"[{name}] wrote {run.relative_to(REPO_ROOT)}")
    if conformal_out:
        fitted = {m: c.fit() for m, c in confs.items()}
        with open(conformal_out, "w", encoding="utf-8") as f:
            json.dump(fitted, f, indent=1)
        print(f"conformal calibration ({split}) -> {conformal_out}")
    return results, cfg


def summary_table(results: dict, cfg: dict) -> str:
    leads = cfg["summary_leads_min"]
    hdr = ["model"] + [f"MAE@{l}" for l in leads] + [f"CSI235@{l}" for l in (60, 180)] + \
          ["FSS235/30km@60", "CRPS@60", "CI hit", "CI FAR", "PSD-hf@180", "s/fc"]
    conf = any("coverage_conformal" in m["per_lead"][0] for m in results.values())
    if conf:
        hdr += ["Cov90 raw@60", "Cov90 conf@60", "Width@60 K", "Brier cal@60"]
    rows = []
    for name, m in results.items():
        pl = {r["lead_min"]: r for r in m["per_lead"]}
        f = lambda v: "nan" if v is None or (isinstance(v, float) and np.isnan(v)) else f"{v:.3f}"  # noqa: E731
        rows.append([name] + [f(pl[l]["mae"]) for l in leads] + [f(pl[l]["csi_235"]) for l in (60, 180)] +
                    [f(pl[60]["fss_235_30km"]), f(pl[60]["crps"]), f(m["ci_hit_rate"]),
                     f(m["ci_false_alarm_ratio"]), f(pl[180].get("psd_hf_ratio")),
                     f"{m['cost']['sec_per_forecast']:.3f}"])
        if conf:
            r60 = pl[60]
            rows[-1] += [f(r60.get("coverage_raw")), f(r60.get("coverage_conformal")),
                         f(r60.get("width_conformal_k")), f(r60.get("brier_cal"))]
    lines = ["| " + " | ".join(hdr) + " |", "|" + "---|" * len(hdr)]
    lines += ["| " + " | ".join(r) + " |" for r in rows]
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="comma-separated, e.g. persistence,optflow")
    ap.add_argument("--data", default="synthetic")
    ap.add_argument("--split", default="val")
    ap.add_argument("--n", type=int, default=None, help="limit number of samples")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--data-config", default=None, help="override the data config YAML")
    ap.add_argument("--final", action="store_true", help="required to touch the real-data Test split")
    ap.add_argument("--conformal-out", default=None, help="fit M4 conformal calibration on this split -> JSON")
    ap.add_argument("--conformal", default=None, help="report coverage with a calibration JSON fitted on Val")
    args = ap.parse_args()
    if args.split == "test" and args.data != "synthetic" and not args.final:
        raise SystemExit("Test split is locked until the final report (pass --final).")
    if args.conformal_out and args.split == "test":
        raise SystemExit("fit the conformal calibration on Val, not Test")
    results, cfg = evaluate(args.model.split(","), args.data, args.split, args.n, seed=args.seed,
                              data_config=args.data_config, conformal_out=args.conformal_out,
                              conformal=args.conformal)
    table = summary_table(results, cfg)
    print("\n" + table)
    if len(results) > 1:
        run = make_run_dir(f"compare_{args.data}_{args.split}")
        (run / "summary.md").write_text(table + "\n", encoding="utf-8")
        plot_compare(results, run / "compare.png")
        print(f"\ncomparison: {run.relative_to(REPO_ROOT)}")
    first = next(iter(results.values()))
    if "ci_detector_recall_vs_logged" in first:
        print(f"CI detector recall vs logged synthetic births: {first['ci_detector_recall_vs_logged']:.3f} "
              f"({first['ci_n_observed'] // max(first['n_members'] or 1, 1)} logged births in lead window)")


if __name__ == "__main__":
    main()
