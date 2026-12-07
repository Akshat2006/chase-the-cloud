"""Chase the Cloud demo (Gradio, runs on the laptop, local only).

  python scripts/demo.py                       # newest kaggle_runs/*/case_studies.npz, checkpoints and results
  ctc demo                                     # same (Windows shortcut)

One page for a non-specialist audience:
  hero        what it does, a live replay of the Wayanad night, four headline numbers
  01 Forecast pick a real storm, slide through the next 3 hours: observed, one of 8 futures, chance of a storm
  02 Compare  the same moment from every method, each with its average error
  03 Futures  why 8 sharp futures instead of one blurry guess
  04 Results  the Test-period numbers, charts and the full tables (the paper's runs, kaggle_runs/final_run2)
  05 Method   how it works, who it is for, limits
  06 Run      run all methods on this laptop for any time in the local data (slow on CPU)
Local only (share=False): the satellite frames must not be redistributed (EUMETSAT licence).
"""
from __future__ import annotations

import argparse
import datetime as dt
import glob
import json
import sys
import tempfile
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "scripts"))

import ctc  # noqa: E402,F401  (Windows DLL/OpenMP setup before torch)
import torch  # noqa: E402,F401  (load torch's DLLs now: imported later, after gradio/matplotlib, it fails on Windows)
import case_study as cs  # noqa: E402
from ctc.utils.repro import load_yaml  # noqa: E402

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

THR = 235.0                      # K; colder cloud tops = deep convection (storm clouds)
K0 = 273.15
RUNS = REPO / "kaggle_runs"
COAST = REPO / "data/static/ne_50m_coastline.geojson"
OURS = "flow_m1_res"

PAPER_RUNS = RUNS / "final_run2"  # the harness runs the paper's tables come from (with conformal coverage)

NAMES = {                        # plain-language names for the audience
    "persistence": "No-change guess",
    "optflow": "Motion tracking",
    "unet_b2": "Standard neural network",
    "flow_m1_res": "Chase the Cloud",
    "flow_b3_res": "Chase the Cloud, shared-noise variant",
}
BLURB = {
    "persistence": "Assumes the clouds stay exactly where they are now.",
    "optflow": "Measures how the clouds moved in the last hour and keeps them moving that way. "
               "This is how most short-range satellite forecasts work today.",
    "unet_b2": "A neural network trained to give the single most likely picture. When unsure, it averages, "
               "so storms blur.",
    "flow_m1_res": "Starts from the neural network's guess and draws eight sharp, different futures, "
                   "then turns them into a calibrated chance of a storm.",
    "flow_b3_res": "The same generator trained with one noise level for all frames (ablation).",
}

# ------------------------------------------------------------------ design tokens (shared by the page and the plots)
INK, MUTED, LINE, PAPER, ACCENT = "#16181D", "#5F646C", "#E6E1D8", "#FAF8F4", "#B4471F"
CREAM = "#F3EBDD"                # warm band behind the stats, the method section and the footer
PALETTE = {"persistence": "#B9B6B0", "optflow": "#8B9099", "unet_b2": "#3C434F", "flow_m1_res": ACCENT,
           "flow_b3_res": "#E0915F"}
OBS_LINE = "#1D3FA8"             # outline of the observed storms on probability maps

matplotlib.rcParams.update({
    "font.family": ["Segoe UI", "DejaVu Sans"],
    "font.size": 9, "text.color": INK, "axes.labelcolor": MUTED, "axes.edgecolor": LINE,
    "axes.titlesize": 10, "axes.titleweight": "regular", "axes.titlecolor": INK, "axes.titlepad": 8,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": LINE,
    "grid.linewidth": 0.8, "xtick.color": MUTED, "ytick.color": MUTED, "xtick.labelsize": 8, "ytick.labelsize": 8,
    "legend.frameon": False, "legend.fontsize": 8, "figure.facecolor": PAPER, "axes.facecolor": PAPER,
    "savefig.facecolor": PAPER, "figure.dpi": 110,
})
CITIES = {"Wayanad": (76.13, 11.69), "Kochi": (76.27, 9.93), "Bengaluru": (77.59, 12.97),
          "Chennai": (80.27, 13.08), "Hyderabad": (78.49, 17.39), "Visakhapatnam": (83.22, 17.69)}


def name_of(m: str) -> str:
    return NAMES.get(m, m)


# ------------------------------------------------------------------ look
def ir_cmap():
    """Enhanced-IR colours as on TV weather: grey for clear sky / low cloud, colours for storm clouds."""
    lo, hi = THR_C(190.0), THR_C(300.0)
    stops = [(lo, "#ffffff"), (-75, "#c51bc5"), (-65, "#e31a1c"), (-55, "#ff8c00"), (-46, "#ffe600"),
             (-38, "#2fbf2f"), (-30, "#1f78ff"), (-20.01, "#123c8c"), (-20, "#c8c8c8"), (hi, "#1c1c1c")]
    return LinearSegmentedColormap.from_list("ir", [((c - lo) / (hi - lo), col) for c, col in stops]), lo, hi


def THR_C(k: float) -> float:   # noqa: N802
    return k - K0


CMAP, VMIN_C, VMAX_C = ir_cmap()
PCMAP = LinearSegmentedColormap.from_list("p", ["#ffffff", "#fde0c5", "#f99a57", "#d9381e", "#7f0000"])


def coastline():
    if not COAST.exists():
        return []
    g = json.loads(COAST.read_text(encoding="utf-8"))
    segs = []
    for f in g["features"]:
        geom = f["geometry"]
        lines = geom["coordinates"] if geom["type"] == "MultiLineString" else [geom["coordinates"]]
        for ln in lines:
            a = np.asarray(ln)
            if ((a[:, 0] > 70) & (a[:, 0] < 90) & (a[:, 1] > 5) & (a[:, 1] < 24)).any():
                segs.append(a)
    return segs


COASTS = coastline()


def decorate(ax, ext, cities=True):
    for a in COASTS:
        ax.plot(a[:, 0], a[:, 1], color="#ffffff", lw=1.6, alpha=0.9)
        ax.plot(a[:, 0], a[:, 1], color="#000000", lw=0.7)
    if cities:
        for n, (x, y) in CITIES.items():
            ax.plot(x, y, "o", ms=3.5, mfc="white", mec="black", mew=0.8)
            ax.annotate(n, (x, y), xytext=(3, 3), textcoords="offset points", fontsize=7, color=INK,
                        bbox=dict(boxstyle="square,pad=0.1", fc="white", ec="none", alpha=0.75))
    ax.set_xlim(ext[0], ext[1])
    ax.set_ylim(ext[2], ext[3])
    ax.set_xticks([])
    ax.set_yticks([])
    ax.grid(False)
    for sp in ax.spines.values():
        sp.set_visible(True)
        sp.set_color(LINE)


def show_tb(ax, k_field, ext):
    return ax.imshow(k_field - K0, cmap=CMAP, vmin=VMIN_C, vmax=VMAX_C, extent=[ext[0], ext[1], ext[2], ext[3]],
                     origin="upper", interpolation="nearest")


def show_p(ax, p, obs, ext):
    im = ax.imshow(100 * p, cmap=PCMAP, vmin=0, vmax=100, extent=[ext[0], ext[1], ext[2], ext[3]], origin="upper")
    if np.isfinite(obs).any():
        lon = np.linspace(ext[0], ext[1], obs.shape[1])
        lat = np.linspace(ext[3], ext[2], obs.shape[0])
        ax.contour(lon, lat, np.nan_to_num(obs, nan=300) < THR, levels=[0.5], colors=OBS_LINE, linewidths=1.0)
    return im


def tb_colorbar(fig, im, ax, horizontal=False):
    if horizontal:
        cb = fig.colorbar(im, ax=ax, orientation="horizontal", fraction=0.05, pad=0.03, aspect=50)
        cb.set_label("Cloud-top temperature (°C). Grey: clear sky or low cloud. Colours: storm clouds, "
                     "colder is taller. Black tick: −38 °C storm threshold.", fontsize=8, color=MUTED)
        cb.ax.axvline(THR_C(THR), color="black", lw=1.5)
    else:
        cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.02)
        cb.set_label("Cloud-top temperature (°C)", fontsize=8, color=MUTED)
        cb.ax.axhline(THR_C(THR), color="black", lw=1.2)
    cb.ax.tick_params(labelsize=7, colors=MUTED)
    cb.outline.set_edgecolor(LINE)
    return cb


# ------------------------------------------------------------------ cases
def case_title(key: str) -> str:
    """'wayanad_2024-07-29T1800' -> plain title with the forecast time in IST."""
    kind, stamp = key.split("_", 1)
    t = dt.datetime.strptime(stamp, "%Y-%m-%dT%H%M") + dt.timedelta(hours=5, minutes=30)
    when = t.strftime("%d %b %Y, %I:%M %p").lstrip("0").replace("AM", "am").replace("PM", "pm") + " IST"
    if kind == "wayanad":
        return f"Wayanad landslide night · {when}"
    return f"Test-period storm · {when}"


CASE_NOTES = {
    "wayanad": ("**Wayanad, Kerala, 29–30 July 2024.** Overnight rain set off landslides around 1–4 am IST on "
                "30 July that killed more than 200 people. These dates were held out of training."),
    "test": ("**A storm from the held-out test period, 2–18 August 2025.** No model saw these days during "
             "training; these are the hours with the most storm cloud."),
}


def ext_of(meta) -> list[float]:
    lon, lat = meta["lon"], meta["lat"]
    return [float(lon[0]), float(lon[-1]), float(min(lat[0], lat[-1])), float(max(lat[0], lat[-1]))]


def storm_stats(ens: np.ndarray, obs: np.ndarray) -> dict:
    ok = np.isfinite(obs)
    mean = ens.mean(0)
    p = (ens < THR).mean(0)
    storm = (obs < THR) & ok
    return {"mae": float(np.abs(mean - obs)[ok].mean()),
            "caught": float((p[storm] >= 0.5).mean()) if storm.any() else float("nan"),
            "storm_frac": float(storm.mean())}


# ------------------------------------------------------------------ figures
def replay_figure(case, meta, li, member, model=OURS):
    ext = ext_of(meta)
    ens = case["fc"][model]
    obs = case["obs"][li]
    fig, axes = plt.subplots(1, 3, figsize=(14.5, 6.5), layout="constrained")
    im = show_tb(axes[0], obs, ext)
    axes[0].set_title(f"Observed, +{15 * (li + 1)} min", fontsize=11)
    k = min(member, len(ens) - 1)
    show_tb(axes[1], ens[k, li], ext)
    axes[1].set_title(f"Forecast, future {k + 1} of {len(ens)}", fontsize=11)
    pim = show_p(axes[2], (ens[:, li] < THR).mean(0), obs, ext)
    axes[2].set_title("Chance of a storm (outline: observed storms)", fontsize=11)
    for ax in axes:
        decorate(ax, ext)
    tb_colorbar(fig, im, axes[:2], horizontal=True)
    cb = fig.colorbar(pim, ax=axes[2], orientation="horizontal", fraction=0.05, pad=0.03)
    cb.set_label("Chance of a storm cloud (%)", fontsize=8, color=MUTED)
    cb.ax.tick_params(labelsize=7, colors=MUTED)
    cb.outline.set_edgecolor(LINE)
    return fig


def compare_figure(case, meta, li):
    ext = ext_of(meta)
    obs = case["obs"][li]
    order = [m for m in ("persistence", "optflow", "unet_b2", OURS) if m in case["fc"]]
    fig, axes = plt.subplots(1, len(order) + 1, figsize=(3.4 * (len(order) + 1), 4.9), layout="constrained")
    im = show_tb(axes[0], obs, ext)
    axes[0].set_title(f"Observed, +{15 * (li + 1)} min", fontsize=10)
    for ax, m in zip(axes[1:], order):
        ens = case["fc"][m]
        show_tb(ax, ens[0, li], ext)
        err = np.abs(ens.mean(0)[li] - obs)[np.isfinite(obs)].mean()
        ax.set_title(f"{name_of(m)}\nerror {err:.1f} °C", fontsize=10, color=ACCENT if m == OURS else INK)
    for ax in axes:
        decorate(ax, ext, cities=False)
    tb_colorbar(fig, im, axes, horizontal=True)
    return fig


def futures_figure(case, meta, li):
    ext = ext_of(meta)
    ens = case["fc"][OURS]
    obs = case["obs"][li]
    panels = [("Observed", obs)] + [(f"Possible future {k + 1}", ens[k, li]) for k in range(4)]
    if "unet_b2" in case["fc"]:
        panels.append(("Standard neural network (one guess)", case["fc"]["unet_b2"][0, li]))
    fig, axes = plt.subplots(2, 3, figsize=(12.5, 8.4))
    im = None
    for ax, (t, f) in zip(axes.flat, panels):
        im = show_tb(ax, f, ext)
        ax.set_title(t, fontsize=10)
        decorate(ax, ext, cities=False)
    for ax in list(axes.flat)[len(panels):]:
        ax.axis("off")
    tb_colorbar(fig, im, axes)
    fig.suptitle(f"+{15 * (li + 1)} min: four of the eight futures", fontsize=11, color=INK)
    return fig


def case_bars(case):
    fig, ax = plt.subplots(figsize=(7.5, 3.0))
    order = [m for m in ("persistence", "optflow", "unet_b2", OURS) if m in case["fc"]]
    leads = 15 * np.arange(1, case["obs"].shape[0] + 1)
    for m in order:
        e = [storm_stats(case["fc"][m][:, l:l + 1], case["obs"][l:l + 1])["mae"] for l in range(len(leads))]
        ax.plot(leads, e, marker="o", ms=2.5, lw=2.2 if m == OURS else 1.2, color=PALETTE.get(m), label=name_of(m))
    ax.set_xlabel("Minutes ahead")
    ax.set_ylabel("Average error (°C)")
    ax.set_xticks(leads[1::2])
    ax.legend()
    ax.set_title("Error on this storm, lower is better", fontsize=10, loc="left")
    fig.tight_layout()
    return fig


def replay_text(case, li) -> str:
    rows = []
    for m in ("persistence", "optflow", "unet_b2", OURS):
        if m in case["fc"]:
            s = storm_stats(case["fc"][m][:, li:li + 1], case["obs"][li:li + 1])
            rows.append((m, s))
    ours = dict(rows).get(OURS)
    best_other = min((s["mae"] for m, s in rows if m != OURS), default=float("nan"))
    lead = 15 * (li + 1)
    lines = [f"**+{lead} min.** Average error {ours['mae']:.1f} °C; best other method {best_other:.1f} °C."]
    if np.isfinite(ours["caught"]):
        lines.append(f"Where storms really were, the chance was 50 % or more at "
                     f"**{100 * ours['caught']:.0f} %** of places.")
    return " ".join(lines)


def render_replay_gif(case, meta, out: Path, model=OURS) -> Path:
    from matplotlib.animation import FuncAnimation, PillowWriter
    ext = ext_of(meta)
    ens = case["fc"][model]
    fig, axes = plt.subplots(1, 3, figsize=(13, 5.9), layout="constrained")
    a0 = show_tb(axes[0], case["obs"][0], ext)
    a1 = show_tb(axes[1], ens[0, 0], ext)
    a2 = show_p(axes[2], (ens[:, 0] < THR).mean(0), case["obs"][0], ext)
    titles = ["Observed", "Forecast, future 1 of 8", "Chance of a storm"]
    for ax, t in zip(axes, titles):
        ax.set_title(t, fontsize=10)
        decorate(ax, ext)
    tb_colorbar(fig, a0, axes[:2], horizontal=True)
    cb = fig.colorbar(a2, ax=axes[2], orientation="horizontal", fraction=0.05, pad=0.03)
    cb.set_label("Chance of a storm cloud (%)", fontsize=8, color=MUTED)
    cb.ax.tick_params(labelsize=7, colors=MUTED)
    cb.outline.set_edgecolor(LINE)
    sup = fig.suptitle("", fontsize=11, x=0.01, ha="left", color=INK, fontfamily="monospace")

    def draw(i):
        a0.set_data(case["obs"][i] - K0)
        a1.set_data(ens[0, i] - K0)
        for c in list(axes[2].collections):
            c.remove()
        a2.set_data(100 * (ens[:, i] < THR).mean(0))
        obs = case["obs"][i]
        lon = np.linspace(ext[0], ext[1], obs.shape[1])
        lat = np.linspace(ext[3], ext[2], obs.shape[0])
        axes[2].contour(lon, lat, np.nan_to_num(obs, nan=300) < THR, levels=[0.5], colors=OBS_LINE,
                        linewidths=1.0)
        sup.set_text(f"+{15 * (i + 1)} min")
        return [a0, a1, a2]

    anim = FuncAnimation(fig, draw, frames=case["obs"].shape[0], blit=False)
    anim.save(out, writer=PillowWriter(fps=2))
    plt.close(fig)
    return out


# ------------------------------------------------------------------ results
def find_test_runs() -> dict[str, Path]:
    """Test-split harness run per model: the paper's runs (kaggle_runs/final_run2, which carry the conformal
    coverage columns) when present, otherwise the newest under kaggle_runs/."""
    out: dict[str, Path] = {}
    for root in (PAPER_RUNS, RUNS):
        for p in sorted(glob.glob(str(root / "**/results/*_meteosat_iodc_test"), recursive=True)):
            p = Path(p)
            name = p.name.split("_", 1)[1].rsplit("_meteosat_iodc", 1)[0]
            if name != "compare" and (p / "per_lead.csv").exists():
                out[name] = p                                         # sorted by timestamp: newest wins
        if OURS in out:
            break
    return out


def read_lead_csv(p: Path) -> dict[str, np.ndarray]:
    import csv
    with open(p / "per_lead.csv", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    return {k: np.array([float(r[k]) if r[k] not in ("", "nan") else np.nan for r in rows]) for k in rows[0]}


def results_figures(runs: dict[str, Path]):
    data = {m: read_lead_csv(p) for m, p in runs.items()}
    order = [m for m in ("persistence", "optflow", "unet_b2", OURS) if m in data]
    figs = []
    for key, ylab, title in (("mae", "Average error (°C)", "Average error, lower is better"),
                             ("crps", "CRPS (°C)", "Error that also scores uncertainty (CRPS), lower is better"),
                             ("csi_235", "CSI", "Storm clouds in the right place (CSI), higher is better")):
        fig, ax = plt.subplots(figsize=(6.2, 3.5))
        for m in order:
            d = data[m]
            ax.plot(d["lead_min"], d[key], marker="o", ms=2.5, lw=2.2 if m == OURS else 1.2,
                    color=PALETTE.get(m), label=name_of(m))
        ax.set_xlabel("Minutes ahead")
        ax.set_ylabel(ylab)
        ax.set_title(title, loc="left")
        ax.legend()
        fig.tight_layout()
        figs.append(fig)
    fig, ax = plt.subplots(figsize=(6.2, 3.5))
    ax.axhspan(87, 93, color=ACCENT, alpha=0.07, lw=0, label="Target, 90 % ± 3")
    for m in order:
        d = data[m]
        if "coverage_conformal" in d:
            ax.plot(d["lead_min"], 100 * d["coverage_conformal"], marker="o", ms=2.5, lw=2.2 if m == OURS else 1.2,
                    color=PALETTE.get(m), label=name_of(m))
    ax.set_ylim(76, 96)
    ax.set_xlabel("Minutes ahead")
    ax.set_ylabel("Observed values inside (%)")
    ax.set_title("Do the “90 % sure” ranges hold? (calibrated)", loc="left")
    ax.legend(loc="lower left", ncol=2)
    fig.tight_layout()
    figs.append(fig)
    return figs


def headline_numbers(runs: dict[str, Path], cases: dict) -> dict:
    """The few numbers the page leads with, computed from the harness runs and the case studies."""
    out: dict = {}
    if OURS in runs:
        d = {m: read_lead_csv(p) for m, p in runs.items()}

        def at(m, k, lead=60):
            return float(d[m][k][list(d[m]["lead_min"]).index(lead)])
        out["mae"] = at(OURS, "mae")
        out["crps"] = at(OURS, "crps")
        if "optflow" in d:
            out["of_mae"] = at("optflow", "mae")
            out["cut_of"] = 100 * (1 - out["mae"] / out["of_mae"])
        if "unet_b2" in d:
            out["unet_mae"], out["unet_crps"] = at("unet_b2", "mae"), at("unet_b2", "crps")
            out["cut_unet"] = 100 * (1 - out["crps"] / out["unet_crps"])
            out["psd"], out["unet_psd"] = at(OURS, "psd_hf_ratio", 180), at("unet_b2", "psd_hf_ratio", 180)
        if "coverage_conformal" in d[OURS]:
            cov = d[OURS]["coverage_conformal"]
            out["cov"] = (100 * np.nanmin(cov), 100 * np.nanmax(cov))
    caught = [storm_stats(c["fc"][OURS][:, 3:4], c["obs"][3:4])["caught"]
              for k, c in cases.items() if k.startswith("wayanad") and OURS in c["fc"]]
    caught = [100 * v for v in caught if np.isfinite(v)]
    if caught:
        out["wayanad"] = (min(caught), max(caught))
    ci = REPO / "docs/reports/ci_test.json"
    if ci.exists():
        c = json.loads(ci.read_text(encoding="utf-8"))
        v = c["models"].get(OURS, {}).get("crps@60")
        if v:
            out["crps_ci"] = (v["lo"], v["hi"], c["n_days"])
    return out


def tables_markdown() -> str:
    out = []
    for s in sorted(glob.glob(str(RUNS / "**/results/*compare_meteosat_iodc_*/summary.md"), recursive=True)):
        s = Path(s)
        split = "Test (2–18 Aug 2025)" if s.parent.name.endswith("_test") else "Validation (1–7 Jul 2025)"
        out.append(f"#### {split}\n\n`{s.parents[2].name}/{s.parent.name}`\n\n" + s.read_text(encoding="utf-8"))
    ci = REPO / "docs/reports/ci_test.md"
    if ci.exists():
        out.append("#### 95 % confidence intervals (Test)\n\n" + ci.read_text(encoding="utf-8"))
    return "\n\n".join(out) or "No harness tables found."


# ------------------------------------------------------------------ page: markup
ICON = {   # Lucide (ISC licence), inlined
    "mark": '<path d="M6 16.326A7 7 0 1 1 15.71 8h1.79a4.5 4.5 0 0 1 .5 8.973"/><path d="m13 12-3 5h4l-3 5"/>',
    "arrow": '<path d="M5 12h14"/><path d="m12 5 7 7-7 7"/>',
    "down": '<path d="M12 5v14"/><path d="m19 12-7 7-7-7"/>',
}


def icon(name: str, size: int = 16, cls: str = "") -> str:
    return (f'<svg class="ctc-icon {cls}" width="{size}" height="{size}" viewBox="0 0 24 24" fill="none" '
            f'stroke="currentColor" stroke-width="1.75" stroke-linecap="round" stroke-linejoin="round" '
            f'aria-hidden="true">{ICON[name]}</svg>')


NAV_LINKS = [("forecast", "Forecast"), ("compare", "Compare"), ("results", "Results"), ("method", "Method")]


def nav_html() -> str:
    links = "".join(f'<a href="#{i}" data-sec="{i}">{t}</a>' for i, t in NAV_LINKS)
    return f"""
<header class="ctc-nav">
  <div class="ctc-nav__inner">
    <a class="ctc-brand" href="#top">{icon("mark", 20, "ctc-brand__mark")}<span>Chase the Cloud</span></a>
    <input type="checkbox" id="ctc-menu" class="ctc-menu-toggle" aria-label="Open menu">
    <label for="ctc-menu" class="ctc-burger" aria-hidden="true"><span></span><span></span></label>
    <span class="ctc-progress" aria-hidden="true"></span>
    <nav class="ctc-links" aria-label="Sections">
      {links}
      <a class="ctc-btn ctc-btn--primary ctc-btn--sm" href="#live">Run a forecast</a>
    </nav>
  </div>
</header>"""


def words(text: str, start: int = 0) -> str:
    """Wrap each word for the line-by-line heading reveal; --w is the word's place in the stagger."""
    return " ".join(f'<span class="ctc-word"><span style="--w:{start + i}">{w}</span></span>'
                    for i, w in enumerate(text.split()))


def hero_html() -> str:
    return f"""
<div class="ctc-hero ctc-stagger" id="top">
  <p class="ctc-eyebrow"><span class="ctc-dot"></span>Short-range storm forecasting · South India</p>
  <h1>{words("Monsoon storms,")} <span class="ctc-mark">{words("three hours ahead.", 2)}</span></h1>
  <p class="ctc-lede">Chase the Cloud reads Meteosat-9 infrared images of South India every 15 minutes, draws eight
  possible futures for the next three hours, and turns them into a calibrated chance of a storm at every place.</p>
  <div class="ctc-actions">
    <a class="ctc-btn ctc-btn--primary" href="#forecast">Replay the Wayanad night {icon("arrow", 16, "ctc-btn__icon")}</a>
    <a class="ctc-textlink" href="#method">How it works {icon("arrow", 14, "ctc-btn__icon")}</a>
  </div>
</div>"""


def preview_caption(title: str) -> str:
    return (f'<p class="ctc-caption">{title}, forecast issued. Left: observed. Centre: one of the eight '
            f'futures. Right: chance of a storm, real storms outlined.</p>')


def stats_html(h: dict) -> str:
    items = []
    if "cut_of" in h:
        items.append((f"{h['cut_of']:.0f}%", "lower error than motion tracking, one hour ahead"))
    if "cut_unet" in h:
        items.append((f"{h['cut_unet']:.0f}%", "better than a standard neural network once uncertainty is scored"))
    if "cov" in h:
        items.append((f"{h['cov'][0]:.0f}–{h['cov'][1]:.0f}%", "of “90 % sure” ranges contain the truth"))
    if "wayanad" in h:
        lo, hi = h["wayanad"]
        v = f"{lo:.0f}%" if round(lo) == round(hi) else f"{lo:.0f}–{hi:.0f}%"
        items.append((v, "of the Wayanad storm area flagged one hour ahead"))
    cells = "".join(f'<div class="ctc-stat"><span class="ctc-stat__v">{v}</span>'
                    f'<span class="ctc-stat__l">{t}</span></div>' for v, t in items)
    return f'<div class="ctc-stats ctc-stagger">{cells}</div>'


def section_head(index: str, label: str, title: str, text: str) -> str:
    return f"""
<div class="ctc-head">
  <div class="ctc-index">{index}<span>{label}</span></div>
  <div><h2>{words(title)}</h2><p>{text}</p></div>
</div>"""


def methods_html() -> str:
    rows = "".join(
        f'<div class="ctc-row"><dt><i style="background:{PALETTE[m]}"></i>{name_of(m)}</dt><dd>{BLURB[m]}</dd></div>'
        for m in ("persistence", "optflow", "unet_b2", OURS))
    return f'<dl class="ctc-list ctc-stagger">{rows}</dl>'


def results_html(h: dict) -> str:
    rows = []
    if "cut_of" in h:
        rows.append((f"{h['cut_of']:.0f}%", f"Lower average error than motion tracking one hour ahead: "
                     f"{h['mae']:.1f} °C against {h['of_mae']:.1f} °C."))
    if "cut_unet" in h:
        rows.append((f"{h['cut_unet']:.0f}%", f"Better than the standard neural network on CRPS, the score that also "
                     f"rewards honest uncertainty ({h['crps']:.2f} against {h['unet_crps']:.2f} °C). The network’s plain "
                     f"average error is slightly lower ({h['unet_mae']:.1f} °C) because it blurs every storm."))
        rows.append((f"{h['psd']:.2f}", f"Share of the real fine-scale detail kept three hours ahead. "
                     f"The standard network keeps {h['unet_psd']:.2f}."))
    if "cov" in h:
        rows.append((f"{h['cov'][0]:.0f}–{h['cov'][1]:.0f}%", "Of the calibrated “90 % sure” ranges contain the "
                     "observed value, at every lead time from 15 to 180 minutes."))
    body = "".join(f'<div class="ctc-row"><dt class="ctc-num">{v}</dt><dd>{t}</dd></div>' for v, t in rows)
    note = ""
    if "crps_ci" in h:
        lo, hi, n = h["crps_ci"]
        note = (f'<p class="ctc-footnote">95 % confidence interval for CRPS at one hour: {lo:.2f}–{hi:.2f} °C, '
                f'day-block bootstrap over {n} days.</p>')
    return f'<dl class="ctc-list ctc-list--results ctc-stagger">{body}</dl>{note}'


def method_html() -> str:
    steps = [
        ("Observe", "Meteosat-9 photographs the Indian Ocean region in infrared every 15 minutes. The last two hours "
                    "become eight maps of cloud-top temperature on a 0.1° grid; colder tops mean taller storm clouds."),
        ("First guess", "A UNet (12 M parameters) predicts the next three hours. It is accurate on average but, when "
                        "unsure, it averages the possibilities and blurs the storms."),
        ("Eight futures", "A rectified-flow generator (23.6 M parameters) starts from that guess and adds the detail it "
                          "averaged away, drawing eight different, realistic futures."),
        ("Calibrate", "Split-conformal calibration, fitted on a separate week, widens the ranges so that "
                      "“90 % sure” holds about 90 % of the time on new days."),
        ("Storm chance", "The share of futures with cloud tops below −38 °C gives the chance of a storm at every place, "
                         "out to three hours."),
    ]
    use = [
        ("Nowcast desks", "Short-range thunderstorm warnings, such as the three-hour nowcasts issued by the India "
                          "Meteorological Department."),
        ("Disaster agencies", "Night-time heavy-rain and landslide alerts in the Western Ghats, where radar coverage "
                              "is thin."),
        ("Aviation", "Convection that delays and diverts flights at Bengaluru, Chennai and Kochi."),
    ]
    s = "".join(f'<li><span class="ctc-step__n">{i:02d}</span><span class="ctc-step__t">{t}</span>'
                f'<span class="ctc-step__d">{d}</span></li>' for i, (t, d) in enumerate(steps, 1))
    u = "".join(f'<div class="ctc-row"><dt>{t}</dt><dd>{d}</dd></div>' for t, d in use)
    return f"""
<ol class="ctc-steps ctc-stagger">{s}</ol>
<div class="ctc-split">
  <h3>Who it is for</h3>
  <dl class="ctc-list ctc-stagger">{u}</dl>
</div>
<div class="ctc-split">
  <h3>Limits</h3>
  <dl class="ctc-list"><div class="ctc-row ctc-row--single"><dd>A research prototype, not an operational service.
  It forecasts cloud-top temperature, not rainfall, and newly forming storms remain hard. Counting a new storm only when at
  least two of the eight futures agree catches 15 % of them instead of 9 %, but most predicted new cells are still
  false alarms. Tested on one monsoon month (August 2025).</dd></div></dl>
</div>"""


def footer_html() -> str:
    return """
<footer class="ctc-footer">
  <div class="ctc-footer__inner">
    <div><strong>Chase the Cloud</strong><span>Ajay Girish and Akshat Ranjan · Computer Science and Engineering,
    RV College of Engineering, Bengaluru</span></div>
    <div><span>Contains modified EUMETSAT Meteosat-9 data (2022–2025).</span>
    <span>Local demo. Satellite imagery is not for redistribution.</span></div>
  </div>
</footer>"""


# ------------------------------------------------------------------ page: style and behaviour
CSS = """
:root{--ink:%(ink)s;--muted:%(muted)s;--line:%(line)s;--paper:%(paper)s;--accent:%(accent)s;
--accent-soft:#F1E1D2;--cream:%(cream)s;--maxw:1120px;--pad:32px;--ease:cubic-bezier(.16,1,.3,1);
--sans:"Inter","Segoe UI Variable Text","Segoe UI",system-ui,-apple-system,"Helvetica Neue",Arial,sans-serif;
--mono:"JetBrains Mono","Cascadia Mono",Consolas,ui-monospace,monospace}
html{scroll-behavior:smooth;background:var(--paper)}
body{background:var(--paper)!important;-webkit-font-smoothing:antialiased;text-rendering:optimizeLegibility}
.gradio-container{max-width:none!important;width:100%%!important;padding:0!important;margin:0!important;
  background:var(--paper)!important;font-family:var(--sans)!important;color:var(--ink)}
.gradio-container .main,.gradio-container .contain{max-width:none!important;padding:0!important}
.gradio-container .html-container{padding:0!important}
.gradio-container main.app{padding-left:0!important;padding-right:0!important;padding-bottom:0!important}
.gradio-container .wrap:has(>.ctc-footer),.gradio-container>.main>.wrap{padding-bottom:0!important}
.ctc-section .secondary-wrap input{text-overflow:ellipsis;padding-right:28px!important}
footer:not(.ctc-footer){display:none!important}
::selection{background:var(--cream);color:var(--ink)}
a{color:inherit}
:focus-visible{outline:2px solid var(--accent);outline-offset:2px;border-radius:4px}

/* navigation */
.ctc-nav{position:fixed;top:0;left:0;right:0;z-index:100;background:rgba(250,249,247,.88);
  -webkit-backdrop-filter:saturate(1.3) blur(10px);backdrop-filter:saturate(1.3) blur(10px);
  border-bottom:1px solid transparent;transition:border-color .25s var(--ease)}
.ctc-nav.is-scrolled{border-bottom-color:var(--line)}
.ctc-nav__inner{position:static;max-width:var(--maxw);margin:0 auto;height:60px;padding:0 var(--pad);display:flex;
  align-items:center;justify-content:space-between;box-sizing:border-box}
.ctc-brand{display:flex;align-items:center;gap:10px;font-weight:600;font-size:15px;letter-spacing:-.01em;
  text-decoration:none;color:var(--ink)}
.ctc-brand__mark{color:var(--ink)}
.ctc-brand__mark path:last-child{stroke:var(--accent)}
.ctc-links{display:flex;align-items:center;gap:28px}
.ctc-links a:not(.ctc-btn){font-size:14px;color:var(--muted);text-decoration:none;transition:color .15s ease;
  position:relative}
.ctc-links a:not(.ctc-btn):hover,.ctc-links a.is-active{color:var(--ink)}
.ctc-links a:not(.ctc-btn)::after{content:"";position:absolute;left:0;right:0;bottom:-6px;height:1px;background:var(--accent);transform:scaleX(0);transform-origin:left;transition:transform .5s var(--ease)}
.ctc-links a.is-active::after{transform:scaleX(1)}
.ctc-menu-toggle{position:absolute;opacity:0;pointer-events:none}
.ctc-burger{display:none;width:36px;height:36px;align-items:center;justify-content:center;flex-direction:column;
  gap:6px;cursor:pointer;border-radius:6px;transition:background .15s ease}
.ctc-burger:hover{background:rgba(0,0,0,.04)}
.ctc-burger span{display:block;width:18px;height:1.5px;background:var(--ink);transition:transform .25s var(--ease)}
.ctc-menu-toggle:checked+.ctc-burger span:first-child{transform:translateY(3.75px) rotate(45deg)}
.ctc-menu-toggle:checked+.ctc-burger span:last-child{transform:translateY(-3.75px) rotate(-45deg)}

/* buttons and links */
.ctc-btn{display:inline-flex;align-items:center;gap:8px;height:42px;padding:0 18px;border-radius:6px;
  font-size:15px;font-weight:500;text-decoration:none;border:1px solid transparent;cursor:pointer;
  transition:background .15s ease,border-color .15s ease,transform .1s ease;white-space:nowrap}
.ctc-btn--sm{height:34px;padding:0 14px;font-size:14px}
.ctc-btn--primary{background:var(--ink);color:#fff!important}
.ctc-btn--primary:hover{background:var(--accent)}
.ctc-btn--primary .ctc-icon{stroke:#fff}
.ctc-btn:active{transform:translateY(1px)}
.ctc-btn__icon{transition:transform .2s var(--ease)}
.ctc-btn:hover .ctc-btn__icon,.ctc-textlink:hover .ctc-btn__icon{transform:translateX(3px)}
.ctc-textlink{display:inline-flex;align-items:center;gap:6px;font-size:15px;font-weight:500;color:var(--ink);
  text-decoration:none;border-bottom:1px solid var(--line);padding:4px 0;transition:border-color .15s ease}
.ctc-textlink:hover{border-bottom-color:var(--accent);color:var(--accent)}

/* hero */
.ctc-hero{max-width:var(--maxw);margin:0 auto;padding:132px var(--pad) 40px;box-sizing:border-box}
.ctc-eyebrow{display:flex;align-items:center;gap:10px;margin:0 0 22px;font:500 12px/1 var(--mono);
  letter-spacing:.06em;text-transform:uppercase;color:var(--muted)}
.ctc-dot{width:6px;height:6px;border-radius:50%%;background:var(--accent);box-shadow:0 0 0 3px var(--accent-soft)}
.ctc-hero h1{margin:0;max-width:14ch;font-size:clamp(38px,5.4vw,60px);line-height:1.03;font-weight:600;
  letter-spacing:-.035em;color:var(--ink)}
.ctc-mark{background:linear-gradient(var(--cream),var(--cream)) no-repeat 0 88%%/100%% .34em;
  padding:0 .06em;margin:0 -.06em;transition:background-size 1.2s var(--ease) .75s}
.ctc-js .ctc-hero:not(.is-in) .ctc-mark{background-size:0%% .34em}
.ctc-lede{margin:22px 0 30px;max-width:56ch;font-size:18px;line-height:1.6;color:var(--muted)}
.ctc-actions{display:flex;flex-wrap:wrap;align-items:center;gap:24px}

/* layout */
.ctc-section{max-width:var(--maxw)!important;width:100%%!important;margin:0 auto!important;
  padding:96px var(--pad) 0!important;box-sizing:border-box;scroll-margin-top:40px;gap:20px!important}
.ctc-section--tight{padding-top:8px!important}
.ctc-section--cream{padding-bottom:96px!important;margin-top:96px!important;position:relative;isolation:isolate}
.ctc-section--cream::before{content:"";position:absolute;z-index:-1;top:0;bottom:0;left:50%%;width:100vw;transform:translateX(-50%%);background:var(--cream)}
.ctc-section--cream .ctc-head{border-top-color:transparent}
.ctc-head{display:grid;grid-template-columns:200px 1fr;gap:24px;padding-top:22px;border-top:1px solid var(--line);
  margin-bottom:12px}
.ctc-index{display:flex;flex-direction:column;gap:6px;font:500 12px/1.4 var(--mono);color:var(--muted);
  letter-spacing:.04em}
.ctc-index{color:var(--accent)!important}
.ctc-index span{text-transform:uppercase;color:var(--ink)}
.ctc-head h2{margin:0 0 10px;font-size:30px;line-height:1.15;font-weight:600;letter-spacing:-.02em;color:var(--ink)}
.ctc-head p{margin:0;max-width:62ch;font-size:16px;line-height:1.6;color:var(--muted)}
.ctc-split{display:grid;grid-template-columns:200px 1fr;gap:24px;margin-top:48px}
.ctc-split h3{margin:0;padding-top:16px;font-size:14px;font-weight:600;color:var(--ink)}
.ctc-split .ctc-row{grid-template-columns:200px 1fr}
.ctc-caption,.ctc-footnote{margin:10px 0 0;font:400 12px/1.5 var(--mono);color:var(--muted)}

/* preview */
.ctc-preview{border:1px solid var(--line)!important;border-radius:8px!important;overflow:hidden;background:#fff!important;
  box-shadow:0 1px 2px rgba(22,24,29,.04),0 12px 32px -16px rgba(22,24,29,.18)}
.ctc-preview img{display:block;width:100%%;height:auto}
@media (min-width:721px){.ctc-preview{aspect-ratio:1430/649}}   /* GIF size: no jump while it loads */

/* stats */
.ctc-stats{display:grid;grid-template-columns:repeat(4,1fr);margin-top:28px;border-top:1px solid var(--line);position:relative}
.ctc-stat{position:relative;display:flex;flex-direction:column;gap:6px;padding:22px 24px 4px 24px;border-left:1px solid var(--line)}
.ctc-stat::before{content:"";position:absolute;top:-1px;left:24px;width:28px;height:2px;background:var(--accent);transform-origin:left;transition:transform 1s var(--ease);transition-delay:calc(var(--i,0)*90ms + 300ms)}
.ctc-js .ctc-stat::before{transform:scaleX(0)}
.ctc-stat:first-child::before{left:0}
.ctc-js .is-in .ctc-stat::before{transform:scaleX(1)}
.ctc-stat:first-child{padding-left:0;border-left:0}
.ctc-stat__v{font-size:30px;font-weight:600;letter-spacing:-.02em;font-variant-numeric:tabular-nums;color:var(--ink)}
.ctc-stat__l{font-size:14px;line-height:1.45;color:var(--muted)}

/* definition lists with hairlines */
.ctc-list{margin:0;border-top:1px solid var(--line)}
.ctc-row{display:grid;grid-template-columns:240px 1fr;gap:24px;padding:16px 0;border-bottom:1px solid var(--line);align-items:start}
.ctc-row dt{display:flex;align-items:center;gap:10px;font-size:15px;line-height:1.6;font-weight:500;color:var(--ink)}
.ctc-split .ctc-row--single,.ctc-row--single{grid-template-columns:1fr}
.ctc-row--single dd{max-width:66ch}
.ctc-row dt i{width:14px;height:2px;border-radius:1px;flex:none}
.ctc-row dd{margin:0;font-size:15px;line-height:1.6;color:var(--muted)}
.ctc-list--results .ctc-row{grid-template-columns:200px 1fr;padding:20px 0;align-items:baseline}
.ctc-num{font-size:26px!important;font-weight:600!important;letter-spacing:-.02em;font-variant-numeric:tabular-nums}

/* steps */
.ctc-steps{list-style:none;margin:0;padding:0;border-top:1px solid var(--line)}
.ctc-steps li{display:grid;grid-template-columns:200px 200px 1fr;gap:24px;padding:20px 0;border-bottom:1px solid var(--line)}
.ctc-step__n{font:500 13px/1.6 var(--mono);color:var(--accent)}
.ctc-step__t{font-size:15px;font-weight:600;color:var(--ink)}
.ctc-step__d{font-size:15px;line-height:1.6;color:var(--muted)}

/* gradio controls */
.ctc-section .form{background:transparent!important;border:0!important;box-shadow:none!important;gap:24px!important}
.ctc-section .form>*{background:transparent!important}
.ctc-controls{gap:24px!important;align-items:flex-end}
.ctc-section label span,.ctc-section .block-info{font-size:13px!important;color:var(--muted)!important;font-weight:500!important}
.ctc-note,.ctc-note *{font-size:15px!important;line-height:1.6!important;color:var(--muted)!important}
.ctc-note strong{color:var(--ink)!important;font-weight:600!important}
.ctc-plot{border-top:1px solid var(--line)!important;padding-top:12px!important;overflow:visible!important}
.ctc-plot .layout,.ctc-plot .matplotlib{height:auto!important;min-height:0!important;overflow:visible!important}
.ctc-plot img{width:100%%!important;height:auto!important;max-height:none!important;object-fit:contain}
.ctc-section button.primary,.ctc-section button.secondary{border-radius:6px!important;font-weight:500!important;
  transition:background .15s ease,transform .1s ease!important}
.ctc-section button:active{transform:translateY(1px)}
.ctc-accordion{border-top:1px solid var(--line)!important;border-bottom:1px solid var(--line)!important;
  border-radius:0!important;margin-top:16px}
.ctc-accordion table{font-size:12px!important;font-variant-numeric:tabular-nums}
.ctc-accordion code{font-size:11px}

/* footer */
.ctc-footer{position:relative;isolation:isolate;margin-top:0}
.ctc-footer::before{content:"";position:absolute;z-index:-1;top:0;bottom:0;left:50%%;width:100vw;transform:translateX(-50%%);background:var(--cream)}
.gradio-container .block:has(.ctc-footer),.gradio-container .html-container:has(.ctc-footer){overflow:visible!important;background:transparent!important;border-radius:0!important}
.ctc-footer__inner{max-width:var(--maxw);margin:0 auto;padding:32px var(--pad) 48px;display:flex;
  justify-content:space-between;gap:32px;box-sizing:border-box;
  max-width:calc(var(--maxw) - 2 * var(--pad))}
.ctc-footer__inner{padding-left:0;padding-right:0}
.ctc-footer__inner>div{display:flex;flex-direction:column;gap:6px;font-size:13px;line-height:1.5;color:var(--muted)}
.ctc-footer__inner>div:last-child{text-align:right;flex:none}
.ctc-footer strong{font-weight:600;color:var(--ink)}

/* motion: only when JS is on, never for reduced motion */
.ctc-js .ctc-reveal>*,.ctc-js .ctc-stagger>*{opacity:0;transform:translate3d(0,18px,0);
  transition:opacity 1.1s var(--ease),transform 1.1s var(--ease),filter 1.1s var(--ease);
  transition-delay:calc(var(--i,0)*90ms)}
.ctc-js .ctc-reveal.is-in>*,.ctc-js .ctc-stagger.is-in>*{opacity:1;transform:none}
.ctc-word{display:inline-block;overflow:hidden;vertical-align:top;padding-bottom:.1em;margin-bottom:-.1em}
.ctc-word>span{display:inline-block;will-change:transform}
.ctc-js .ctc-word>span{transform:translate3d(0,105%%,0);transition:transform 1.15s var(--ease);
  transition-delay:calc(var(--w,0)*55ms + 120ms)}
.ctc-js .is-in .ctc-word>span{transform:none}
.ctc-js .ctc-lede,.ctc-js .ctc-head p{filter:blur(6px)}
.ctc-js .is-in .ctc-lede,.ctc-js .is-in .ctc-head p{filter:none}
.ctc-head{position:relative;border-top-color:transparent!important}
.ctc-head::before{content:"";position:absolute;top:-1px;left:0;right:0;height:1px;background:var(--line);
  transform-origin:left;transition:transform 1.4s var(--ease)}
.ctc-head::after{content:"";position:absolute;top:-1px;left:0;width:48px;height:2px;background:var(--accent);
  transform-origin:left;transition:transform 1s var(--ease) .5s}
.ctc-js .ctc-head::before,.ctc-js .ctc-head::after{transform:scaleX(0)}
/* hidden states live only in .ctc-js rules: Gradio also injects every rule with a higher-specificity
   ".gradio-container .contain" prefix, which would override the reveal if the base rule hid anything */
.ctc-js .is-in .ctc-head::before,.ctc-js .is-in .ctc-head::after{transform:none}
.ctc-progress{position:absolute;left:0;bottom:-1px;height:2px;width:100%%;background:var(--accent);
  transform:scaleX(var(--p,0));transform-origin:left;will-change:transform}
@media (prefers-reduced-motion:reduce){html{scroll-behavior:auto}
  .ctc-js .ctc-reveal>*,.ctc-js .ctc-stagger>*,.ctc-js .ctc-word>span{opacity:1!important;transform:none!important;
    transition:none!important;filter:none!important}
  .ctc-js .ctc-lede,.ctc-js .ctc-head p{filter:none!important}
  .ctc-head::before,.ctc-head::after,.ctc-stat::before{transform:none!important;transition:none!important}
  .ctc-mark{transition:none!important;background-size:100%% .34em!important}
  .ctc-progress{display:none}}

/* tablet */
@media (max-width:960px){:root,.gradio-container,.ctc-nav,.ctc-hero,.ctc-section,.ctc-footer{--pad:24px}
  .ctc-stats{grid-template-columns:repeat(2,1fr)}
  .ctc-stat:nth-child(3){padding-left:0;border-left:0}
  .ctc-stat:nth-child(3)::before{left:0}
  .ctc-stat:nth-child(n+3){padding-top:20px}
  .ctc-head,.ctc-split{grid-template-columns:1fr;gap:12px}
  .ctc-steps li{grid-template-columns:48px 160px 1fr}}
/* mobile */
@media (max-width:720px){:root,.gradio-container,.ctc-nav,.ctc-hero,.ctc-section,.ctc-footer{--pad:20px}
  .ctc-burger{display:flex}
  .ctc-links{position:absolute;top:60px;left:0;right:0;flex-direction:column;align-items:stretch;gap:0;
    padding:4px var(--pad) 20px;background:var(--paper);border-bottom:1px solid var(--line);
    opacity:0;visibility:hidden;transform:translateY(-6px);
    transition:opacity .2s var(--ease),transform .2s var(--ease),visibility 0s linear .2s}
  .ctc-menu-toggle:checked~.ctc-links{opacity:1;visibility:visible;transform:none;transition-delay:0s}
  .ctc-links a:not(.ctc-btn){padding:14px 0;font-size:16px;border-bottom:1px solid var(--line)}
  .ctc-links a.is-active::after{display:none}
  .ctc-links .ctc-btn{margin-top:16px;justify-content:center;height:44px}
  .ctc-hero{padding-top:108px}
  .ctc-lede{font-size:16px}
  .ctc-section{padding-top:72px!important}
  .ctc-head h2{font-size:24px}
  .ctc-row,.ctc-list--results .ctc-row{grid-template-columns:1fr;gap:6px}
  .ctc-steps li{grid-template-columns:40px 1fr;gap:6px 12px}
  .ctc-step__d{grid-column:2}
  .ctc-footer__inner{flex-direction:column;margin:0 var(--pad)}
  .ctc-split .ctc-row{grid-template-columns:1fr}
  .ctc-split h3{padding-top:0}
  .ctc-plot--wide .matplotlib{overflow-x:auto!important;justify-content:flex-start!important;-webkit-overflow-scrolling:touch}
  .ctc-plot--wide img{width:760px!important;min-width:760px;max-width:none!important}
  .ctc-footer__inner>div:last-child{text-align:left}}
@media (max-width:480px){.ctc-stats{grid-template-columns:1fr}
  .ctc-stat{padding:16px 0 0!important;border-left:0!important}
  .ctc-stat::before{left:0!important}}
""" % {"ink": INK, "muted": MUTED, "line": LINE, "paper": PAPER, "accent": ACCENT, "cream": CREAM}

JS = """
() => {
  const url = new URL(window.location.href);
  if (url.searchParams.get('__theme') !== 'light') {        // the page is designed for one light theme
    url.searchParams.set('__theme', 'light');
    window.location.replace(url.toString());
    return;
  }
  document.documentElement.classList.add('ctc-js');
  const reduce = window.matchMedia('(prefers-reduced-motion: reduce)').matches;
  const pending = new Set();
  const show = (el) => { el.classList.add('is-in'); pending.delete(el); io.unobserve(el); };
  const io = new IntersectionObserver((entries) => {
    for (const e of entries) if (e.isIntersecting) show(e.target);
  }, { rootMargin: '0px 0px -8% 0px', threshold: 0.04 });
  const sweep = () => {           // fast jumps (End key, anchors) can skip the observer: reveal what is passed
    const line = window.innerHeight * 0.92;
    for (const el of [...pending]) if (el.getBoundingClientRect().top < line) show(el);
  };
  const seen = new WeakSet();
  const scan = () => document.querySelectorAll('.ctc-reveal, .ctc-stagger').forEach((el) => {
    if (seen.has(el)) return;
    seen.add(el);
    [...el.children].forEach((c, i) => c.style.setProperty('--i', i));
    if (reduce) el.classList.add('is-in'); else { pending.add(el); io.observe(el); }
  });
  scan();
  new MutationObserver(scan).observe(document.body, { childList: true, subtree: true });
  const nav = document.querySelector('.ctc-nav');
  const bar = document.querySelector('.ctc-progress');
  let ticking = false;
  const onScroll = () => {
    if (ticking) return;
    ticking = true;
    requestAnimationFrame(() => {
      ticking = false;
      if (nav) nav.classList.toggle('is-scrolled', window.scrollY > 8);
      sweep();
      const max = document.documentElement.scrollHeight - window.innerHeight;
      if (bar) bar.style.setProperty('--p', max > 0 ? Math.min(1, window.scrollY / max).toFixed(4) : 0);
    });
  };
  window.addEventListener('scroll', onScroll, { passive: true });
  window.addEventListener('resize', onScroll, { passive: true });
  onScroll();
  document.addEventListener('click', (e) => {
    const a = e.target.closest('a[href^="#"]');
    if (!a) return;
    const box = document.getElementById('ctc-menu');
    if (box) box.checked = false;
    const id = a.getAttribute('href').slice(1);
    const target = document.getElementById(id);
    if (!target) return;
    e.preventDefault();
    target.scrollIntoView({ behavior: reduce ? 'auto' : 'smooth', block: 'start' });
    history.replaceState(null, '', '#' + id);
  });
  document.addEventListener('keydown', (e) => {
    const box = document.getElementById('ctc-menu');
    if (e.key === 'Escape' && box) box.checked = false;
  });
  const links = [...document.querySelectorAll('.ctc-links a[data-sec]')];
  const spy = new IntersectionObserver((entries) => entries.forEach((e) => {
    if (e.isIntersecting) links.forEach((l) => l.classList.toggle('is-active', l.dataset.sec === e.target.id));
  }), { rootMargin: '-40% 0px -55% 0px' });
  links.forEach((l) => { const s = document.getElementById(l.dataset.sec); if (s) spy.observe(s); });
}
"""


def make_theme():
    import gradio as gr
    font = [gr.themes.GoogleFont("Inter"), "Segoe UI", "system-ui", "sans-serif"]
    mono = [gr.themes.GoogleFont("JetBrains Mono"), "Consolas", "ui-monospace", "monospace"]
    theme = gr.themes.Base(primary_hue=gr.themes.colors.orange, neutral_hue=gr.themes.colors.stone,
                           radius_size=gr.themes.sizes.radius_sm, font=font, font_mono=mono)
    light = dict(
        body_background_fill=PAPER, body_text_color=INK, body_text_color_subdued=MUTED,
        block_background_fill="transparent", block_border_width="0px", block_shadow="none", block_padding="0px",
        block_label_background_fill="transparent", block_label_text_color=MUTED, block_title_text_color=MUTED,
        block_title_text_weight="500", block_label_border_width="0px", block_radius="6px",
        panel_background_fill="transparent", panel_border_width="0px", border_color_primary=LINE,
        layout_gap="16px", color_accent=ACCENT, color_accent_soft=CREAM, slider_color=ACCENT,
        input_background_fill="#FFFFFF", input_background_fill_focus="#FFFFFF", input_border_color=LINE,
        input_border_color_hover="#CFCBC4", input_border_color_focus=INK, input_shadow="none",
        input_shadow_focus="0 0 0 3px rgba(180,71,31,.14)", input_radius="6px",
        button_primary_background_fill=INK, button_primary_background_fill_hover=ACCENT,
        button_primary_text_color="#FFFFFF", button_primary_border_color=INK,
        button_primary_border_color_hover=ACCENT, button_primary_shadow="none", button_primary_shadow_hover="none",
        button_secondary_background_fill="#FFFFFF", button_secondary_background_fill_hover=CREAM,
        button_secondary_border_color=LINE, button_secondary_text_color=INK, button_secondary_shadow="none",
        button_large_radius="6px", button_medium_radius="6px", button_small_radius="6px",
        link_text_color=INK, link_text_color_hover=ACCENT, accordion_text_color=INK,
        table_border_color=LINE, table_even_background_fill="#FFFFFF", table_odd_background_fill=PAPER,
    )
    dark = {f"{k}_dark": v for k, v in light.items() if hasattr(theme, f"{k}_dark")}
    return theme.set(**light, **dark)


# ------------------------------------------------------------------ app
def newest(pattern: str) -> Path | None:
    found = sorted(RUNS.glob(pattern), key=lambda p: p.stat().st_mtime)
    return found[-1] if found else None


HERO_CASE = "wayanad_2024-07-29T1800"          # the night shown in the paper's case-study figure


def build_app(cases_npz: Path | None, unet_ckpt: Path | None, flow_ckpt: Path | None, zarr_dir: Path):
    import gradio as gr
    cases, meta = cs.load_cases(cases_npz) if cases_npz and cases_npz.exists() else ({}, {})
    order = sorted(cases, key=lambda k: (not k.startswith("wayanad"), k))
    titles = {case_title(k): k for k in order}
    hero_key = HERO_CASE if HERO_CASE in cases else (order[0] if order else None)
    first = case_title(hero_key) if hero_key else None
    gif_dir = Path(tempfile.mkdtemp(prefix="ctc_gifs_"))
    runs = find_test_runs()
    nums = headline_numbers(runs, cases)
    live_models: dict = {}

    def note(title):
        return CASE_NOTES[titles[title].split("_")[0]] if title else ""

    def replay(title, lead, member):
        if not title:
            return None, "No storms loaded: run the case studies first.", None
        c = cases[titles[title]]
        li = int(lead) // 15 - 1
        return replay_figure(c, meta, li, int(member) - 1), replay_text(c, li), case_bars(c)

    def animate(title):
        if not title:
            return None
        p = gif_dir / f"{titles[title]}.gif"
        if not p.exists():
            render_replay_gif(cases[titles[title]], meta, p)
        return str(p)

    def animate_shown(title):
        return gr.update(value=animate(title), visible=bool(title))

    def compare(title, lead):
        return compare_figure(cases[titles[title]], meta, int(lead) // 15 - 1) if title else None

    def futures(title, lead):
        return futures_figure(cases[titles[title]], meta, int(lead) // 15 - 1) if title else None

    def live(t0_text, members, steps, progress=gr.Progress()):
        from ctc.data import meteosat as ms
        from ctc.data.sources.base import Sample
        from ctc.models import get_model
        cfg = load_yaml(REPO / "configs/data/meteosat_iodc.yaml")
        grid = ms.grid_from_cfg(cfg)
        t = cfg["eval_tile"]
        tile = grid.tile_slices(tuple(t["lon"]), tuple(t["lat"]))
        hidden = gr.update(value=None, visible=False)
        try:
            t0 = np.datetime64(t0_text.strip())
        except ValueError:
            return hidden, hidden, "Time format: 2024-07-29T18:00 (UTC, the time the forecast is made)."
        w = cs.window(cs.open_stores(zarr_dir), t0, tile)
        if w is None:
            return hidden, hidden, f"{t0}: the 2 h before and 3 h after are not all in the local data ({zarr_dir})."
        ctx, cv, tgt, tv = w
        s = Sample(context=ctx, context_valid=cv, target=tgt, target_valid=tv,
                   pixel_km=cfg["grid"]["pixel_km"], dt_min=cfg["dt_min"])
        specs = [("persistence", "persistence"), ("optflow", "optflow")]
        if unet_ckpt:
            specs.append(("unet_b2", f"unet={unet_ckpt}"))
        if flow_ckpt:
            specs.append((OURS, f"flow={flow_ckpt}"))
        fc, rng = {}, np.random.default_rng(0)
        for i, (label, spec) in enumerate(specs):
            progress((i, len(specs)), desc=f"Running: {name_of(label)}")
            if spec not in live_models:
                live_models[spec] = get_model(spec)
            m = live_models[spec]
            if hasattr(m, "n_steps"):
                m.n_steps = int(steps)
            fc[label] = m.predict(s, cs.NL, 1 if m.deterministic else int(members), rng)
        case = {"context": ctx, "obs": tgt, "fc": fc}
        lmeta = {"lon": grid.lons[tile[1]], "lat": grid.lats[tile[0]]}
        p = gif_dir / f"live_{t0_text.strip().replace(':', '')}.gif"
        if OURS in fc:
            render_replay_gif(case, lmeta, p)
        gif = gr.update(value=str(p), visible=True) if p.exists() else hidden
        return gif, gr.update(value=compare_figure(case, lmeta, 3), visible=True), \
            (replay_text(case, 3) if OURS in fc else "")

    hero_gif = animate(first) if first else None          # rendered once at start-up so the page opens complete
    img_opts = dict(type="filepath", show_label=False, interactive=False, container=False,
                    show_download_button=False, show_fullscreen_button=False, show_share_button=False)
    plot_opts = dict(show_label=False, container=False, elem_classes=["ctc-plot"])
    map_opts = dict(plot_opts, elem_classes=["ctc-plot", "ctc-plot--wide"])   # multi-panel maps

    with gr.Blocks(title="Chase the Cloud · Monsoon storms, three hours ahead", theme=make_theme(), css=CSS, js=JS,
                   analytics_enabled=False) as app:
        gr.HTML(nav_html(), padding=False)
        gr.HTML(hero_html(), padding=False)
        with gr.Column(elem_classes=["ctc-section", "ctc-section--tight", "ctc-reveal"]):
            gr.Image(hero_gif, elem_classes=["ctc-preview"], **img_opts)
            gr.HTML(preview_caption(first) if first else "", padding=False)
            gr.HTML(stats_html(nums), padding=False)

        with gr.Column(elem_id="forecast", elem_classes=["ctc-section", "ctc-reveal"]):
            gr.HTML(section_head("01", "Forecast", "Replay a real storm",
                                 "Pick a storm and move through the next three hours. Left is what the satellite "
                                 "saw, the centre is one of eight possible futures, and the right is the chance of a "
                                 "storm at each place, with the real storms outlined."), padding=False)
            with gr.Row(elem_classes=["ctc-controls"]):
                dd = gr.Dropdown(list(titles), value=first, label="Storm", scale=3, min_width=340)
                lead = gr.Slider(15, 180, value=60, step=15, label="Minutes ahead", scale=2, min_width=240)
                mem = gr.Slider(1, 8, value=1, step=1, label="Which future", scale=1, min_width=200)
            info = gr.Markdown(note(first), elem_classes=["ctc-note"])
            plot = gr.Plot(**map_opts)
            summary = gr.Markdown(elem_classes=["ctc-note"])
            with gr.Row(equal_height=False):
                bars = gr.Plot(**plot_opts)
                with gr.Column():
                    gif_btn = gr.Button("Play all three hours", variant="secondary")
                    gif_out = gr.Image(visible=False, **img_opts)
            dd.change(note, dd, info)
            for w in (dd, lead, mem):
                w.change(replay, [dd, lead, mem], [plot, summary, bars])
            gif_btn.click(animate_shown, dd, gif_out)
            app.load(replay, [dd, lead, mem], [plot, summary, bars])

        with gr.Column(elem_id="compare", elem_classes=["ctc-section", "ctc-reveal"]):
            gr.HTML(section_head("02", "Compare", "Four ways to forecast the same hour",
                                 "The same storm and moment from every method, each with its average error."),
                    padding=False)
            gr.HTML(methods_html(), padding=False)
            with gr.Row(elem_classes=["ctc-controls"]):
                dd2 = gr.Dropdown(list(titles), value=first, label="Storm", scale=3, min_width=340)
                lead2 = gr.Slider(15, 180, value=120, step=15, label="Minutes ahead", scale=2, min_width=240)
            cplot = gr.Plot(**map_opts)
            for w in (dd2, lead2):
                w.change(compare, [dd2, lead2], cplot)
            app.load(compare, [dd2, lead2], cplot)

        with gr.Column(elem_id="futures", elem_classes=["ctc-section", "ctc-reveal"]):
            gr.HTML(section_head("03", "Uncertainty", "Why eight futures instead of one",
                                 "Nobody knows exactly where a new storm will form. Asked for one answer, a neural "
                                 "network averages the possibilities into a blur that never looks like real weather. "
                                 "Several sharp futures keep the storms, and where they agree, the chance is high."),
                    padding=False)
            with gr.Row(elem_classes=["ctc-controls"]):
                dd3 = gr.Dropdown(list(titles), value=first, label="Storm", scale=3, min_width=340)
                lead3 = gr.Slider(15, 180, value=150, step=15, label="Minutes ahead", scale=2, min_width=240)
            fplot = gr.Plot(**map_opts)
            for w in (dd3, lead3):
                w.change(futures, [dd3, lead3], fplot)
            app.load(futures, [dd3, lead3], fplot)

        with gr.Column(elem_id="results", elem_classes=["ctc-section", "ctc-reveal"]):
            gr.HTML(section_head("04", "Results", "Measured on days it never saw",
                                 "Every 15-minute forecast over South India from 2 to 18 August 2025, scored against "
                                 "what the satellite observed afterwards. None of these days was used in training."),
                    padding=False)
            if runs:
                gr.HTML(results_html(nums), padding=False)
                f = results_figures(runs)
                with gr.Row():
                    gr.Plot(f[0], **plot_opts)
                    gr.Plot(f[1], **plot_opts)
                with gr.Row():
                    gr.Plot(f[2], **plot_opts)
                    gr.Plot(f[3], **plot_opts)
            else:
                gr.Markdown("No Test results found under kaggle_runs/.", elem_classes=["ctc-note"])
            with gr.Accordion("Full tables", open=False, elem_classes=["ctc-accordion"]):
                gr.Markdown(tables_markdown())

        with gr.Column(elem_id="method", elem_classes=["ctc-section", "ctc-section--cream", "ctc-reveal"]):
            gr.HTML(section_head("05", "Method", "How it works",
                                 "From satellite image to storm probability in five steps."), padding=False)
            gr.HTML(method_html(), padding=False)

        with gr.Column(elem_id="live", elem_classes=["ctc-section", "ctc-reveal"]):
            gr.HTML(section_head("06", "Run", "Run a forecast for any time",
                                 "Runs every method on this machine for a time in the local satellite data: Julys "
                                 "2022–2024, 1–7 July 2025 and 2–18 August 2025. On a laptop CPU it takes about a "
                                 "minute."), padding=False)
            with gr.Row(elem_classes=["ctc-controls"]):
                t0 = gr.Textbox("2024-07-29T20:00", label="Forecast time (UTC; IST is UTC + 5:30)", scale=2, min_width=280)
                nm = gr.Slider(2, 8, value=4, step=1, label="Number of futures", scale=1, min_width=200)
                ns = gr.Slider(5, 20, value=10, step=1, label="Refinement steps", scale=1, min_width=200)
            go = gr.Button("Make the forecast", variant="primary")
            live_gif = gr.Image(visible=False, **img_opts)
            live_cmp = gr.Plot(visible=False, **map_opts)
            live_txt = gr.Markdown(elem_classes=["ctc-note"])
            go.click(live, [t0, nm, ns], [live_gif, live_cmp, live_txt])

        gr.HTML(footer_html(), padding=False)
    return app


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cases", default=None)
    ap.add_argument("--unet", default=None)
    ap.add_argument("--flow", default=None)
    ap.add_argument("--zarr-dir", default=str(REPO / "data/zarr/meteosat_iodc"))
    ap.add_argument("--port", type=int, default=7860)
    ap.add_argument("--no-browser", action="store_true", help="don't open a browser tab")
    a = ap.parse_args()
    cases = Path(a.cases) if a.cases else newest("*/case_studies.npz")
    unet = Path(a.unet) if a.unet else newest("*/checkpoints/unet_b2/best.pt")
    flow = Path(a.flow) if a.flow else newest(f"*/checkpoints/{OURS}/best.pt")
    print(f"cases: {cases}\nunet: {unet}\nflow: {flow}", flush=True)
    print(f"\nChase the Cloud demo: http://127.0.0.1:{a.port}   (Ctrl+C here to stop)\n", flush=True)
    build_app(cases, unet, flow, Path(a.zarr_dir)).launch(server_port=a.port, share=False,
                                                          inbrowser=not a.no_browser)


if __name__ == "__main__":
    main()
