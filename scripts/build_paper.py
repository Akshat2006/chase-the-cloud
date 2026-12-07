"""Build the final paper: figures + tables from the harness outputs, docs/reports/paper.md -> HTML -> PDF.

  python scripts/build_paper.py                               # defaults below
  python scripts/build_paper.py --runs kaggle_runs/final_run2 --ci docs/reports/ci_test.json

Every number in the tables comes from a harness run (metrics.json / per_lead.csv), the day-block bootstrap
(scripts/bootstrap_ci.py) or the case-study forecasts; paper.md holds the prose and {{PLACEHOLDERS}} for them.
Metric figures (no satellite imagery) go to docs/reports/figures/ and may be committed. The case-study figure
and the PDF contain satellite imagery, so they go to results/paper/ (git-ignored; EUMETSAT licence).
PDF printing uses headless Microsoft Edge (Windows) or Chromium (elsewhere).
"""
from __future__ import annotations

import argparse
import base64
import csv
import glob
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "scripts"))

import ctc  # noqa: E402,F401  (Windows DLL/OpenMP setup before numpy-heavy imports)
import torch  # noqa: E402,F401  (Windows: torch's DLLs must load before numpy/matplotlib/cv2 ones)
import numpy as np  # noqa: E402
import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ORDER = ["persistence", "optflow", "unet_b2", "flow_b3_res", "flow_m1_res"]
LABEL = {"persistence": "B0 Persistence", "optflow": "B1 Optical flow", "unet_b2": "B2 UNet",
         "flow_b3_res": "B3 Flow, shared noise", "flow_m1_res": "M1 Diffusion Forcing"}
COLOR = {"persistence": "#7f7f7f", "optflow": "#1f77b4", "unet_b2": "#2ca02c", "flow_b3_res": "#ff7f0e",
         "flow_m1_res": "#d62728"}
FIG = REPO / "docs/reports/figures"
OUT = REPO / "results/paper"


# ------------------------------------------------------------------ inputs
def harness_runs(root: Path, split: str) -> dict[str, Path]:
    out = {}
    for p in sorted(glob.glob(str(root / f"**/results/*_meteosat_iodc_{split}"), recursive=True)):
        p = Path(p)
        name = p.name.split("_", 1)[1].rsplit("_meteosat_iodc", 1)[0]
        if name != "compare" and (p / "metrics.json").exists():
            out[name] = p
    return {m: out[m] for m in ORDER if m in out}


def lead_table(p: Path) -> dict[str, np.ndarray]:
    with open(p / "per_lead.csv", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    return {k: np.array([float(r[k]) if r.get(k) not in (None, "", "nan") else np.nan for r in rows])
            for k in rows[0]}


def metrics(p: Path) -> dict:
    return json.loads((p / "metrics.json").read_text(encoding="utf-8"))


def at(t: dict, key: str, lead: int) -> float:
    if key not in t:
        return float("nan")
    return float(t[key][list(t["lead_min"]).index(lead)])


def fmt(v, nd=2):
    return "–" if v is None or (isinstance(v, float) and not np.isfinite(v)) else f"{v:.{nd}f}"


def md_table(header: list[str], rows: list[list[str]]) -> str:
    return "\n".join(["| " + " | ".join(header) + " |", "|" + "---|" * len(header)] +
                     ["| " + " | ".join(r) + " |" for r in rows])


# ------------------------------------------------------------------ tables
def table_main(test: dict, ci: dict | None) -> str:
    hdr = ["Model", "MAE 60 min (K)", "MAE 180 min (K)", "CRPS 60 min (K)", "CRPS 180 min (K)",
           "CSI<sub>235</sub> 60 min", "CSI<sub>235</sub> 180 min", "FSS 30 km, 60 min", "PSD-hf 180 min"]
    rows = []
    best = {}
    for key, lead, lower in (("mae", 60, True), ("mae", 180, True), ("crps", 60, True), ("crps", 180, True),
                             ("csi_235", 60, False), ("csi_235", 180, False), ("fss_235_30km", 60, False)):
        vals = {m: at(lead_table(p), key, lead) for m, p in test.items()}
        best[(key, lead)] = (min if lower else max)(vals, key=vals.get)
    for m, p in test.items():
        t = lead_table(p)
        cells = [LABEL[m]]
        for key, lead in (("mae", 60), ("mae", 180), ("crps", 60), ("crps", 180), ("csi_235", 60),
                          ("csi_235", 180), ("fss_235_30km", 60)):
            v = at(t, key, lead)
            s = fmt(v, 2 if key in ("mae", "crps") else 3)
            civ = (ci or {}).get("models", {}).get(m, {}).get(f"{key}@{lead}")
            if civ:
                nd = 2 if key in ("mae", "crps") else 3
                s += f"<br><span class='ci'>[{civ['lo']:.{nd}f}, {civ['hi']:.{nd}f}]</span>"
            if best[(key, lead)] == m:
                s = f"**{s}**"
            cells.append(s)
        cells.append(fmt(at(t, "psd_hf_ratio", 180), 3))
        rows.append(cells)
    return md_table(hdr, rows)


def table_prob(test: dict) -> str:
    hdr = ["Model", "Spread–skill 60 / 180 min", "90 % coverage, raw (60 min)", "90 % coverage, conformal (60 min)",
           "Conformal coverage, range over 15–180 min", "Interval width 60 min (K)", "Brier raw / cal. (60 min)"]
    rows = []
    for m, p in test.items():
        t = lead_table(p)
        cov = t.get("coverage_conformal")
        rng = f"{np.nanmin(cov):.3f}–{np.nanmax(cov):.3f}" if cov is not None else "–"
        ss = f"{fmt(at(t, 'spread_skill', 60))} / {fmt(at(t, 'spread_skill', 180))}" if "spread_skill" in t else "–"
        rows.append([LABEL[m], ss, fmt(at(t, "coverage_raw", 60), 3), fmt(at(t, "coverage_conformal", 60), 3), rng,
                     fmt(at(t, "width_conformal_k", 60), 1),
                     f"{fmt(at(t, 'brier_raw', 60), 4)} / {fmt(at(t, 'brier_cal', 60), 4)}"])
    return md_table(hdr, rows)


def table_val(val: dict, test: dict) -> str:
    hdr = ["Model", "Val MAE 60", "Test MAE 60", "Val CRPS 60", "Test CRPS 60", "Val CSI<sub>235</sub> 60",
           "Test CSI<sub>235</sub> 60"]
    rows = []
    for m in test:
        if m not in val:
            continue
        v, t = lead_table(val[m]), lead_table(test[m])
        rows.append([LABEL[m], fmt(at(v, "mae", 60)), fmt(at(t, "mae", 60)), fmt(at(v, "crps", 60)),
                     fmt(at(t, "crps", 60)), fmt(at(v, "csi_235", 60), 3), fmt(at(t, "csi_235", 60), 3)])
    return md_table(hdr, rows)


def table_ci_objects(test: dict, cons: dict | None = None) -> str:
    """With docs/reports/ci_consensus.json (scripts/ci_consensus.py): member-by-member scores and the k-of-M
    consensus with day-block CIs. Without it: the harness's member-by-member scores only."""
    if cons:
        def c(s: dict, ci: dict, key: str) -> str:
            if not np.isfinite(s[key]):
                return "–"                         # e.g. FAR of a model that predicts no new storms
            return f"{s[key]:.3f}<br><span class='ci'>[{ci[key][0]:.3f}, {ci[key][1]:.3f}]</span>"
        hdr = ["Model", "Scoring", "Hit rate", "False-alarm ratio", "CSI", "Predicted / observed"]
        rows = []
        for m in ORDER:
            r = cons["models"].get(m)
            if r is None:
                continue
            entries = [("single forecast", "test_consensus")] if r["n_members"] == 1 else \
                [("each member", "test_pooled"), (f"≥ {r['k']} of {r['n_members']} agree", "test_consensus")]
            for label, key in entries:
                s, ci = r[key], r[key + "_ci"]
                rows.append([LABEL[m], label, c(s, ci, "hit_rate"), c(s, ci, "far"), c(s, ci, "csi"),
                             f"{s['n_pred']} / {s['n_obs']}"])
        return md_table(hdr, rows)
    hdr = ["Model", "CI hit rate", "CI false-alarm ratio", "Predicted CI objects (pooled over members)"]
    rows = []
    for m, p in test.items():
        mt = metrics(p)
        rows.append([LABEL[m], fmt(mt.get("ci_hit_rate"), 3), fmt(mt.get("ci_false_alarm_ratio"), 3),
                     str(mt.get("ci_n_predicted", "–"))])
    return md_table(hdr, rows)


def table_cost(test: dict) -> str:
    hdr = ["Model", "Parameters (trainable)", "Members", "Seconds per forecast (Kaggle T4)"]
    trainable = {"flow_b3_res": 23.6e6, "flow_m1_res": 23.6e6, "unet_b2": 12.0e6}
    rows = []
    for m, p in test.items():
        c = metrics(p)["cost"]
        n = c["params"]
        ptxt = "–" if not n else f"{n / 1e6:.1f} M" + (f" ({trainable[m] / 1e6:.1f} M)" if m.startswith("flow") else "")
        rows.append([LABEL[m], ptxt, str(c["n_members"]), fmt(c["sec_per_forecast"], 3 if c["sec_per_forecast"] < 1 else 2)])
    return md_table(hdr, rows)


def table_diffs(ci: dict | None) -> str:
    if not ci:
        return "*(Confidence intervals pending: Kaggle session 3.)*"
    hdr = ["Paired difference (A − B)", "Metric", "Estimate", "95 % CI", "CI excludes 0"]
    rows = []
    for k, v in ci["diffs"].items():
        pair, met = k.split(": ")
        a, b = pair.split(" - ")
        name, lead = met.split("@")
        nd = 3 if name.startswith("csi") else 2
        nice = {"mae": "MAE", "crps": "CRPS", "csi_235": "CSI<sub>235</sub>"}[name] + f" {lead} min"
        rows.append([f"{LABEL.get(a, a)} − {LABEL.get(b, b)}", nice, f"{v['est']:+.{nd}f}",
                     f"[{v['lo']:+.{nd}f}, {v['hi']:+.{nd}f}]", "yes" if v["excludes_zero"] else "no"])
    return md_table(hdr, rows)


def table_cases(npz: Path) -> str:
    import case_study as cs
    from demo import case_title, storm_stats
    cases, _ = cs.load_cases(npz)
    hdr = ["Case (forecast issued)", "Storm area 60 min", "MAE 60: B1 / B2 / M1 (K)", "MAE 180: B1 / B2 / M1 (K)",
           "Storm pixels with M1 P ≥ 0.5 (60 / 180 min)"]
    rows = []
    for k in sorted(cases, key=lambda k: (not k.startswith("wayanad"), k)):
        c = cases[k]
        s = {m: [storm_stats(c["fc"][m][:, l:l + 1], c["obs"][l:l + 1]) for l in (3, 11)]
             for m in ("optflow", "unet_b2", "flow_m1_res") if m in c["fc"]}
        rows.append([case_title(k).replace("Wayanad landslide night: forecast made", "Wayanad,")
                     .replace("Test-week storm: forecast made", "Test,"),
                     f"{100 * s['flow_m1_res'][0]['storm_frac']:.0f} %",
                     " / ".join(fmt(s[m][0]["mae"], 1) for m in s), " / ".join(fmt(s[m][1]["mae"], 1) for m in s),
                     f"{100 * s['flow_m1_res'][0]['caught']:.0f} % / {100 * s['flow_m1_res'][1]['caught']:.0f} %"])
    return md_table(hdr, rows)


def table_data(zarr_dir: Path) -> str:
    import xarray as xr
    groups = {"Train": ["2022-07", "2023-07", "2024-07"], "Val": ["2025-07"], "Test": ["2025-08"]}
    seen: dict[str, set] = {}
    allt: dict[str, set] = {}
    for p in sorted(zarr_dir.glob("*.zarr")):
        ds = xr.open_zarr(p, consolidated=True)
        t, v = ds["time"].values, ds["valid"].values.astype(bool)
        key = p.name[:7]
        seen.setdefault(key, set()).update(t[v].tolist())
        allt.setdefault(key, set()).update(t.tolist())
    rows = []
    period = {"2022-07": "1–31 Jul 2022", "2023-07": "1–31 Jul 2023", "2024-07": "1–31 Jul 2024",
              "2025-07": "1–7 Jul 2025", "2025-08": "2–18 Aug 2025"}
    for split, keys in groups.items():
        for k in keys:
            if k in allt:
                n, nv = len(allt[k]), len(seen[k])
                rows.append([split, period[k], str(n), f"{nv} ({100 * nv / n:.1f} %)"])
    return md_table(["Split", "Period", "15-min slots", "Valid scans"], rows)


# ------------------------------------------------------------------ figures
def style(ax):
    ax.grid(alpha=0.3)
    ax.spines[["top", "right"]].set_visible(False)


def fig_leads(test: dict, path: Path):
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.6))
    for ax, (key, yl) in zip(axes, (("mae", "MAE (K)"), ("crps", "fair CRPS (K)"), ("csi_235", "CSI, Tb < 235 K"))):
        for m, p in test.items():
            t = lead_table(p)
            ax.plot(t["lead_min"], t[key], marker="o", ms=3, color=COLOR[m], label=LABEL[m],
                    lw=2.4 if m == "flow_m1_res" else 1.4)
        ax.set_xlabel("lead time (min)")
        ax.set_ylabel(yl)
        style(ax)
    axes[0].legend(fontsize=8, frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=170)
    plt.close(fig)


def fig_calibration(test: dict, path: Path):
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.6))
    ax = axes[0]
    for m, p in test.items():
        t = lead_table(p)
        if "coverage_conformal" in t:
            ax.plot(t["lead_min"], t["coverage_conformal"], marker="o", ms=3, color=COLOR[m], label=LABEL[m])
    ax.axhspan(0.87, 0.93, color="#2ca02c", alpha=0.1)
    ax.axhline(0.9, color="k", lw=0.8, ls="--")
    ax.set_ylim(0.82, 0.95)
    ax.set_title("(a) conformal 90 % intervals", fontsize=10)
    ax.set_ylabel("empirical coverage")
    ax.legend(fontsize=7, frameon=False, loc="lower left")
    ax = axes[1]
    for m, p in test.items():
        t = lead_table(p)
        if m.startswith("flow") and "coverage_raw" in t:
            ax.plot(t["lead_min"], t["coverage_raw"], marker="o", ms=3, color=COLOR[m], ls="--",
                    label=f"{LABEL[m]} raw")
            ax.plot(t["lead_min"], t["coverage_conformal"], marker="o", ms=3, color=COLOR[m], label=f"{LABEL[m]} conformal")
    ax.axhline(0.9, color="k", lw=0.8, ls="--")
    ax.set_title("(b) raw ensemble range vs conformal", fontsize=10)
    ax.legend(fontsize=7, frameon=False)
    for a in axes[:2]:
        a.set_xlabel("lead time (min)")
        style(a)
    ax = axes[2]
    ax.plot([0, 1], [0, 1], color="k", lw=0.8, ls="--")
    for m, p in test.items():
        r = metrics(p).get("reliability")
        if r and m in ("unet_b2", "flow_b3_res", "flow_m1_res"):
            mp, of, n = (np.array(r[k], float) for k in ("mean_prob", "obs_freq", "bin_count"))
            mp, of, n = (np.atleast_2d(a) for a in (mp, of, n))
            l = 3 if mp.shape[0] > 3 else 0                                   # 60-min lead
            ok = n[l] > 0
            ax.plot(mp[l][ok], of[l][ok], marker="o", ms=3, color=COLOR[m], label=LABEL[m])
    ax.set_xlabel("forecast P(Tb < 235 K), 60 min")
    ax.set_ylabel("observed frequency")
    ax.set_title("(c) reliability before recalibration", fontsize=10)
    ax.legend(fontsize=7, frameon=False)
    style(ax)
    fig.tight_layout()
    fig.savefig(path, dpi=170)
    plt.close(fig)


def fig_realism(test: dict, path: Path):
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.6))
    ax = axes[0]
    obs_done = False
    for m, p in test.items():
        psd = metrics(p).get("psd")
        if not psd:
            continue
        f, o = np.array(psd["forecast"], float), np.array(psd["observed"], float)
        if f.ndim == 2:
            f, o = f[-1], o[-1]                                               # 180-min lead
        k = np.arange(1, len(f))
        if not obs_done:
            ax.loglog(k, o[1:], color="k", lw=2, label="observed")
            obs_done = True
        ax.loglog(k, f[1:], color=COLOR[m], label=LABEL[m], lw=1.4)
    ax.set_xlabel("wavenumber (cycles per 128 px)")
    ax.set_ylabel("power")
    ax.set_title("(a) radially averaged spectrum, 180 min", fontsize=10)
    ax.legend(fontsize=7, frameon=False)
    style(ax)
    ax = axes[1]
    for m, p in test.items():
        t = lead_table(p)
        ax.plot(t["lead_min"], t["psd_hf_ratio"], marker="o", ms=3, color=COLOR[m], label=LABEL[m])
    ax.axhline(1, color="k", lw=0.8, ls="--")
    ax.set_xlabel("lead time (min)")
    ax.set_ylabel("high-frequency power ratio")
    ax.set_title("(b) fine-scale power kept (1 = observed)", fontsize=10)
    style(ax)
    ax = axes[2]
    for m, p in test.items():
        t = lead_table(p)
        if "spread_skill" in t and np.isfinite(t["spread_skill"]).any():
            ax.plot(t["lead_min"], t["spread_skill"], marker="o", ms=3, color=COLOR[m], label=LABEL[m])
    ax.axhline(1, color="k", lw=0.8, ls="--")
    ax.set_ylim(0.4, 1.2)
    ax.set_xlabel("lead time (min)")
    ax.set_ylabel("spread / skill")
    ax.set_title("(c) ensemble spread–skill ratio", fontsize=10)
    ax.legend(fontsize=7, frameon=False)
    style(ax)
    fig.tight_layout()
    fig.savefig(path, dpi=170)
    plt.close(fig)


def fig_training(train_metrics: dict[str, Path], path: Path):
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.3))
    for m, p in train_metrics.items():
        h = json.loads(p.read_text(encoding="utf-8"))["history"]
        steps = [r["step"] for r in h]
        if m.startswith("flow"):
            axes[1].plot(steps, [r["val_crps60_k"] for r in h], marker="o", ms=3, color=COLOR[m], label=LABEL[m])
        else:
            axes[0].plot(steps, [r["val_mae60_k"] for r in h], marker="o", ms=3, color=COLOR[m], label=LABEL[m])
    axes[0].set_ylabel("Val MAE, 60 min (K)")
    axes[1].set_ylabel("Val CRPS, 60 min (K), 4 members")
    for a in axes:
        a.set_xlabel("training step")
        a.legend(fontsize=8, frameon=False)
        style(a)
    fig.tight_layout()
    fig.savefig(path, dpi=170)
    plt.close(fig)


def fig_case(npz: Path, key: str, path: Path):
    import case_study as cs
    from demo import CMAP, K0, PCMAP, THR, VMAX_C, VMIN_C, decorate, ext_of
    cases, meta = cs.load_cases(npz)
    c = cases[key]
    ext = ext_of(meta)
    leads = (3, 7, 11)
    cols = [("Observed", lambda l: c["obs"][l], "tb"), ("B1 Optical flow", lambda l: c["fc"]["optflow"][0, l], "tb"),
            ("B2 UNet", lambda l: c["fc"]["unet_b2"][0, l], "tb"),
            ("M1 member 1", lambda l: c["fc"]["flow_m1_res"][0, l], "tb"),
            ("M1 member 2", lambda l: c["fc"]["flow_m1_res"][1, l], "tb"),
            ("M1 P(Tb < 235 K)", lambda l: (c["fc"]["flow_m1_res"][:, l] < THR).mean(0), "p")]
    fig, axes = plt.subplots(len(leads), len(cols), figsize=(2.3 * len(cols), 2.35 * len(leads) + 0.6),
                             layout="constrained")
    im_tb = im_p = None
    for i, l in enumerate(leads):
        for j, (name, get, kind) in enumerate(cols):
            ax = axes[i, j]
            a = get(l)
            box = [ext[0], ext[1], ext[2], ext[3]]
            if kind == "tb":
                im_tb = ax.imshow(a - K0, cmap=CMAP, vmin=VMIN_C, vmax=VMAX_C, extent=box)
            else:
                im_p = ax.imshow(a, cmap=PCMAP, vmin=0, vmax=1, extent=box)
                obs = c["obs"][l]
                ax.contour(np.linspace(ext[0], ext[1], obs.shape[1]), np.linspace(ext[3], ext[2], obs.shape[0]),
                           np.nan_to_num(obs, nan=300) < THR, levels=[0.5], colors="#1f3fbf", linewidths=0.7)
            decorate(ax, ext, cities=False)
            ax.plot(76.13, 11.69, marker="^", color="k", ms=4)
            if i == 0:
                ax.set_title(name, fontsize=9)
            if j == 0:
                ax.set_ylabel(f"+{15 * (l + 1)} min", fontsize=9)
    fig.colorbar(im_tb, ax=axes[:, :5], orientation="horizontal", fraction=0.04, pad=0.02, aspect=60) \
        .set_label("cloud-top brightness temperature (°C)", fontsize=8)
    fig.colorbar(im_p, ax=axes[:, 5], orientation="horizontal", fraction=0.04, pad=0.02) \
        .set_label("probability", fontsize=8)
    fig.savefig(path, dpi=150, bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)


# ------------------------------------------------------------------ html / pdf
CSS = """
@page { size: A4; margin: 18mm 17mm 18mm 17mm; }
body { font-family: 'Cambria', 'Georgia', 'Times New Roman', serif; font-size: 10.4pt; line-height: 1.42;
       color: #111; max-width: 178mm; margin: 0 auto; }
h1 { font-size: 18pt; text-align: center; margin: 0 0 4pt; line-height: 1.2; }
.authors { text-align: center; font-size: 10.5pt; margin-bottom: 2pt; }
.affil { text-align: center; font-size: 9.2pt; color: #444; margin-bottom: 12pt; }
.abstract { border-top: 1px solid #999; border-bottom: 1px solid #999; padding: 6pt 10pt; margin: 6pt 0 12pt;
            font-size: 9.6pt; text-align: justify; }
h2 { font-size: 12.2pt; margin: 14pt 0 4pt; border-bottom: 1px solid #ccc; padding-bottom: 2pt; }
h3 { font-size: 10.8pt; margin: 10pt 0 3pt; }
p, li { text-align: justify; }
table { border-collapse: collapse; margin: 6pt auto 4pt; font-size: 8.4pt; page-break-inside: avoid; }
th { border-top: 1.4px solid #000; border-bottom: 0.8px solid #000; padding: 3pt 5pt; text-align: center;
     font-weight: 600; }
td { padding: 2.2pt 5pt; text-align: center; border-bottom: 0.3px solid #ddd; }
tr:last-child td { border-bottom: 1.4px solid #000; }
td:first-child, th:first-child { text-align: left; }
.ci { color: #555; font-size: 7.4pt; }
.tcap { font-size: 9pt; margin: 8pt 0 2pt; text-align: justify; }
figure { margin: 8pt 0; text-align: center; page-break-inside: avoid; }
figure img { max-width: 100%; }
figcaption { font-size: 9pt; text-align: justify; margin-top: 3pt; }
code { font-size: 8.8pt; }
.refs li { font-size: 8.8pt; margin-bottom: 2pt; text-align: left; }
"""


def to_html(md_text: str, base: Path) -> str:
    import markdown
    html = markdown.markdown(md_text, extensions=["tables", "attr_list", "md_in_html", "fenced_code"])

    def fig(m):
        alt, src = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", m.group(1)), m.group(2)
        p = (base / src).resolve() if not Path(src).is_absolute() else Path(src)
        if not p.exists():
            return f"<p><b>[missing figure {src}]</b></p>"
        b64 = base64.b64encode(p.read_bytes()).decode()
        return f'<figure><img src="data:image/png;base64,{b64}"><figcaption>{alt}</figcaption></figure>'

    html = re.sub(r'<p><img alt="([^"]*)" src="([^"]+)"\s*/?></p>', fig, html)
    return f"<!DOCTYPE html><html><head><meta charset='utf-8'><title>Chase the Cloud</title><style>{CSS}</style>" \
           f"</head><body>{html}</body></html>"


def print_pdf(html_path: Path, pdf_path: Path) -> bool:
    cands = [r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
             r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
             shutil.which("chromium") or "", shutil.which("google-chrome") or ""]
    exe = next((c for c in cands if c and Path(c).exists()), None)
    if not exe:
        print("no Edge/Chromium found: open the HTML in a browser and print to PDF")
        return False
    subprocess.run([exe, "--headless=new", "--disable-gpu", "--no-pdf-header-footer",
                    f"--print-to-pdf={pdf_path}", html_path.resolve().as_uri()], check=False,
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=180)
    return pdf_path.exists()


def arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default=str(REPO / "kaggle_runs/final_run2"))
    ap.add_argument("--train-runs", default=str(REPO / "kaggle_runs"))
    ap.add_argument("--cases", default=str(REPO / "kaggle_runs/final_run2/case_studies.npz"))
    ap.add_argument("--ci", default=str(REPO / "docs/reports/ci_test.json"))
    ap.add_argument("--ci-consensus", default=str(REPO / "docs/reports/ci_consensus.json"))
    ap.add_argument("--zarr-dir", default=str(REPO / "data/zarr/meteosat_iodc"))
    ap.add_argument("--paper", default=str(REPO / "docs/reports/paper.md"))
    return ap


def build_inputs(a) -> tuple[dict, dict, dict | None]:
    """Draw every figure and return (markdown table substitutions, test runs, CI json). Shared with build_ieee."""
    FIG.mkdir(parents=True, exist_ok=True)
    (OUT / "figs").mkdir(parents=True, exist_ok=True)
    test, val = harness_runs(Path(a.runs), "test"), harness_runs(Path(a.runs), "val")
    ci = json.loads(Path(a.ci).read_text(encoding="utf-8")) if Path(a.ci).exists() else None
    cons_p = Path(a.ci_consensus)
    cons = json.loads(cons_p.read_text(encoding="utf-8")) if cons_p.exists() else None
    train = {}
    found = glob.glob(str(Path(a.train_runs) / "**/results/*_train_*/metrics.json"), recursive=True)
    for p in sorted(found, key=lambda q: Path(q).parent.name):          # timestamp prefix: newest run wins
        name = Path(p).parent.name.split("_train_", 1)[1]
        if name in ORDER:
            train[name] = Path(p)
    fig_leads(test, FIG / "fig_leads.png")
    fig_calibration(test, FIG / "fig_calibration.png")
    fig_realism(test, FIG / "fig_realism.png")
    fig_training({m: train[m] for m in ORDER if m in train}, FIG / "fig_training.png")
    fig_case(Path(a.cases), "wayanad_2024-07-29T1800", OUT / "figs/fig_case_wayanad.png")
    fig_case(Path(a.cases), "test_2025-08-17T1000", OUT / "figs/fig_case_test.png")
    subs = {"TABLE_MAIN": table_main(test, ci), "TABLE_PROB": table_prob(test), "TABLE_VAL": table_val(val, test),
            "TABLE_CIOBJ": table_ci_objects(test, cons), "TABLE_COST": table_cost(test), "TABLE_DIFFS": table_diffs(ci),
            "TABLE_CASES": table_cases(Path(a.cases)), "TABLE_DATA": table_data(Path(a.zarr_dir)),
            "N_DAYS": str(ci["n_days"]) if ci else "17", "N_TEST": str(metrics(next(iter(test.values())))["info"]["n_samples"])}
    return subs, test, ci


def main():
    a = arg_parser().parse_args()
    subs, _, _ = build_inputs(a)
    md = Path(a.paper).read_text(encoding="utf-8")
    for k, v in subs.items():
        md = md.replace("{{" + k + "}}", v)
    left = re.findall(r"\{\{[A-Z_]+\}\}", md)
    if left:
        print("unfilled placeholders:", left)
    md = md.replace("](figures/", f"]({FIG.as_posix()}/").replace("](case_figs/", f"]({(OUT / 'figs').as_posix()}/")
    html = to_html(md, Path(a.paper).parent)
    hp = OUT / "chase_the_cloud_paper.html"
    hp.write_text(html, encoding="utf-8")
    (OUT / "tables.md").write_text("\n\n".join(f"## {k}\n\n{v}" for k, v in subs.items()), encoding="utf-8")
    ok = print_pdf(hp, OUT / "chase_the_cloud_paper.pdf")
    print("html:", hp, "\npdf:", OUT / "chase_the_cloud_paper.pdf" if ok else "not printed")


if __name__ == "__main__":
    main()
