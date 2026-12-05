"""Chase the Cloud demo (Gradio, runs on the laptop, local only).

  python scripts/demo.py                       # newest kaggle_runs/*/case_studies.npz, checkpoints and results
  mingw32-make demo                            # same

Built for a non-specialist audience:
  1. Storm replay      pick a real storm, slide through the next 3 hours: what really happened, our AI's
                       forecast, and the chance of a storm cloud at every place (with the real storms outlined).
  2. Compare methods   the same moment from every method, each with its average error.
  3. Many futures      why the AI draws 8 possible futures instead of one blurry guess.
  4. How good is it?   the Test-week results in plain words, charts, and the full tables.
  5. Try any time      run all methods on this laptop for any time in the local data (advanced).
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

NAMES = {                        # plain-language names for the audience
    "persistence": "No-change guess",
    "optflow": "Motion tracking",
    "unet_b2": "Standard AI (one guess)",
    "flow_m1_res": "Our AI (Chase the Cloud)",
    "flow_b3_res": "Our AI, simpler variant",
}
BLURB = {
    "persistence": "assumes the clouds stay exactly where they are now",
    "optflow": "measures how the clouds moved in the last hour and keeps them moving the same way",
    "unet_b2": "a neural network trained to give the single most likely picture; it plays safe and blurs",
    "flow_m1_res": "a generative AI that draws 8 sharp, realistic possible futures and turns them into storm chances",
    "flow_b3_res": "the same generative AI trained without the per-frame noise trick (our ablation)",
}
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
            ax.annotate(n, (x, y), xytext=(3, 3), textcoords="offset points", fontsize=7, color="black",
                        bbox=dict(boxstyle="round,pad=0.1", fc="white", ec="none", alpha=0.7))
    ax.set_xlim(ext[0], ext[1])
    ax.set_ylim(ext[2], ext[3])
    ax.set_xticks([])
    ax.set_yticks([])


def show_tb(ax, k_field, ext):
    return ax.imshow(k_field - K0, cmap=CMAP, vmin=VMIN_C, vmax=VMAX_C, extent=[ext[0], ext[1], ext[2], ext[3]],
                     origin="upper", interpolation="nearest")


def show_p(ax, p, obs, ext):
    im = ax.imshow(100 * p, cmap=PCMAP, vmin=0, vmax=100, extent=[ext[0], ext[1], ext[2], ext[3]], origin="upper")
    if np.isfinite(obs).any():
        lon = np.linspace(ext[0], ext[1], obs.shape[1])
        lat = np.linspace(ext[3], ext[2], obs.shape[0])
        ax.contour(lon, lat, np.nan_to_num(obs, nan=300) < THR, levels=[0.5], colors="#1f3fbf", linewidths=1.0)
    return im


def tb_colorbar(fig, im, ax, horizontal=False):
    if horizontal:
        cb = fig.colorbar(im, ax=ax, orientation="horizontal", fraction=0.05, pad=0.03, aspect=50)
        cb.set_label("cloud-top temperature (°C): grey = clear sky or low cloud, colours = storm clouds "
                     "(colder = taller); black line = -38 °C storm threshold", fontsize=8)
        cb.ax.axvline(THR_C(THR), color="black", lw=1.5)
    else:
        cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.02)
        cb.set_label("cloud-top temperature (°C)\ncolder = taller storm cloud", fontsize=8)
        cb.ax.axhline(THR_C(THR), color="black", lw=1.2)
    cb.ax.tick_params(labelsize=7)
    return cb


# ------------------------------------------------------------------ cases
def case_title(key: str) -> str:
    """'wayanad_2024-07-29T1800' -> plain title with the forecast time in IST."""
    kind, stamp = key.split("_", 1)
    t = dt.datetime.strptime(stamp, "%Y-%m-%dT%H%M") + dt.timedelta(hours=5, minutes=30)
    when = t.strftime("%d %b %Y, %I:%M %p IST").lstrip("0")
    if kind == "wayanad":
        return f"Wayanad landslide night: forecast made {when}"
    return f"Test-week storm: forecast made {when}"


CASE_NOTES = {
    "wayanad": ("**Wayanad, Kerala, 29-30 July 2024.** Extreme overnight rain triggered landslides that struck "
                "around 1-4 am IST on 30 July and killed more than 200 people. These dates were held out of "
                "training, so the models never saw this night."),
    "test": ("**A storm from the held-out Test week (2-18 Aug 2025).** No model saw any of these days during "
             "training; we picked the hours with the most storm cloud over the region."),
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
    fig, axes = plt.subplots(1, 3, figsize=(15, 6.0), layout="constrained")
    im = show_tb(axes[0], obs, ext)
    axes[0].set_title(f"What really happened\n{15 * (li + 1)} minutes later (satellite)", fontsize=11, fontweight="bold")
    k = min(member, len(ens) - 1)
    show_tb(axes[1], ens[k, li], ext)
    axes[1].set_title(f"{name_of(model)}: forecast\npossible future {k + 1} of {len(ens)}", fontsize=11, fontweight="bold")
    pim = show_p(axes[2], (ens[:, li] < THR).mean(0), obs, ext)
    axes[2].set_title("Chance of a storm cloud\n(blue outline = where storms really were)", fontsize=11,
                      fontweight="bold")
    for ax in axes:
        decorate(ax, ext)
    tb_colorbar(fig, im, axes[:2], horizontal=True)
    cb = fig.colorbar(pim, ax=axes[2], orientation="horizontal", fraction=0.05, pad=0.03)
    cb.set_label("chance of a storm cloud (%)", fontsize=8)
    cb.ax.tick_params(labelsize=7)
    return fig


def compare_figure(case, meta, li):
    ext = ext_of(meta)
    obs = case["obs"][li]
    order = [m for m in ("persistence", "optflow", "unet_b2", OURS) if m in case["fc"]]
    fig, axes = plt.subplots(1, len(order) + 1, figsize=(3.4 * (len(order) + 1), 4.9), layout="constrained")
    im = show_tb(axes[0], obs, ext)
    axes[0].set_title(f"What really happened\n{15 * (li + 1)} minutes later", fontsize=10, fontweight="bold")
    for ax, m in zip(axes[1:], order):
        ens = case["fc"][m]
        show_tb(ax, ens[0, li], ext)
        err = np.abs(ens.mean(0)[li] - obs)[np.isfinite(obs)].mean()
        ax.set_title(f"{name_of(m)}\naverage error {err:.1f} °C", fontsize=10,
                     fontweight="bold" if m == OURS else "normal")
    for ax in axes:
        decorate(ax, ext, cities=False)
    tb_colorbar(fig, im, axes, horizontal=True)
    return fig


def futures_figure(case, meta, li):
    ext = ext_of(meta)
    ens = case["fc"][OURS]
    obs = case["obs"][li]
    panels = [("What really happened", obs)] + [(f"Possible future {k + 1}", ens[k, li]) for k in range(4)]
    if "unet_b2" in case["fc"]:
        panels.append(("Standard AI: one 'safe' guess", case["fc"]["unet_b2"][0, li]))
    fig, axes = plt.subplots(2, 3, figsize=(12.5, 8.4))
    im = None
    for ax, (t, f) in zip(axes.flat, panels):
        im = show_tb(ax, f, ext)
        ax.set_title(t, fontsize=10, fontweight="bold" if t.startswith("What") else "normal")
        decorate(ax, ext, cities=False)
    for ax in list(axes.flat)[len(panels):]:
        ax.axis("off")
    fig.colorbar(im, ax=axes, fraction=0.025, pad=0.02).set_label("cloud-top temperature (°C)", fontsize=8)
    fig.suptitle(f"{15 * (li + 1)} minutes ahead: four of our AI's eight possible futures", fontsize=12)
    return fig


def case_bars(case):
    fig, ax = plt.subplots(figsize=(7.5, 3.0))
    order = [m for m in ("persistence", "optflow", "unet_b2", OURS) if m in case["fc"]]
    leads = 15 * np.arange(1, case["obs"].shape[0] + 1)
    for m in order:
        e = [storm_stats(case["fc"][m][:, l:l + 1], case["obs"][l:l + 1])["mae"] for l in range(len(leads))]
        ax.plot(leads, e, marker="o", ms=3, lw=2.6 if m == OURS else 1.4, label=name_of(m))
    ax.set_xlabel("minutes ahead")
    ax.set_ylabel("average error (°C)")
    ax.set_xticks(leads[1::2])
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8, frameon=False)
    ax.set_title("This storm: how far off each method was (lower is better)", fontsize=10)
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
    lines = [f"**{lead} minutes ahead.** Our AI is off by **{ours['mae']:.1f} °C** on average "
             f"(the best other method: {best_other:.1f} °C)."]
    if np.isfinite(ours["caught"]):
        lines.append(f"Where storm clouds really were, our AI gave a **50 % or higher chance at "
                     f"{100 * ours['caught']:.0f} %** of the places.")
    return " ".join(lines)


def render_replay_gif(case, meta, out: Path, model=OURS) -> Path:
    from matplotlib.animation import FuncAnimation, PillowWriter
    ext = ext_of(meta)
    ens = case["fc"][model]
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.6))
    a0 = show_tb(axes[0], case["obs"][0], ext)
    a1 = show_tb(axes[1], ens[0, 0], ext)
    a2 = show_p(axes[2], (ens[:, 0] < THR).mean(0), case["obs"][0], ext)
    titles = ["What really happened", f"{name_of(model)} (future 1)", "Chance of a storm cloud"]
    for ax, t in zip(axes, titles):
        ax.set_title(t, fontsize=10, fontweight="bold")
        decorate(ax, ext)
    tb_colorbar(fig, a0, axes[1])
    sup = fig.suptitle("", fontsize=12)
    fig.tight_layout()

    def draw(i):
        a0.set_data(case["obs"][i] - K0)
        a1.set_data(ens[0, i] - K0)
        for c in list(axes[2].collections):
            c.remove()
        a2.set_data(100 * (ens[:, i] < THR).mean(0))
        obs = case["obs"][i]
        lon = np.linspace(ext[0], ext[1], obs.shape[1])
        lat = np.linspace(ext[3], ext[2], obs.shape[0])
        axes[2].contour(lon, lat, np.nan_to_num(obs, nan=300) < THR, levels=[0.5], colors="#1f3fbf",
                        linewidths=1.0)
        sup.set_text(f"{15 * (i + 1)} minutes ahead")
        return [a0, a1, a2]

    anim = FuncAnimation(fig, draw, frames=case["obs"].shape[0], blit=False)
    anim.save(out, writer=PillowWriter(fps=2))
    plt.close(fig)
    return out


# ------------------------------------------------------------------ results tab
def find_test_runs() -> dict[str, Path]:
    """Newest Test-split harness run per model under kaggle_runs/."""
    out: dict[str, Path] = {}
    for p in sorted(glob.glob(str(RUNS / "**/results/*_meteosat_iodc_test"), recursive=True)):
        p = Path(p)
        name = p.name.split("_", 1)[1].rsplit("_meteosat_iodc", 1)[0]
        if name != "compare" and (p / "per_lead.csv").exists():
            out[name] = p                                         # sorted by timestamp: newest wins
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
    for key, ylab, title in (("mae", "average error (°C)", "Average error: lower is better"),
                             ("crps", "probabilistic error, CRPS (°C)",
                              "Error that also rewards honest uncertainty: lower is better"),
                             ("csi_235", "storm-cloud overlap score (CSI)", "Getting storm clouds in the right place: higher is better")):
        fig, ax = plt.subplots(figsize=(6.2, 3.6))
        for m in order:
            d = data[m]
            ax.plot(d["lead_min"], d[key], marker="o", ms=3, lw=2.8 if m == OURS else 1.4, label=name_of(m))
        ax.set_xlabel("minutes ahead")
        ax.set_ylabel(ylab)
        ax.set_title(title, fontsize=10)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8, frameon=False)
        fig.tight_layout()
        figs.append(fig)
    fig, ax = plt.subplots(figsize=(6.2, 3.6))
    for m in order:
        d = data[m]
        if "coverage_conformal" in d:
            ax.plot(d["lead_min"], 100 * d["coverage_conformal"], marker="o", ms=3, lw=2.8 if m == OURS else 1.4,
                    label=name_of(m))
    ax.axhspan(87, 93, color="#2fbf2f", alpha=0.12, label="target 90 % ± 3")
    ax.axhline(90, color="#2fbf2f", lw=1)
    ax.set_ylim(80, 96)
    ax.set_xlabel("minutes ahead")
    ax.set_ylabel("% of real values inside the range")
    ax.set_title("Are the '90 % sure' ranges honest? (after calibration)", fontsize=10)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8, frameon=False)
    fig.tight_layout()
    figs.append(fig)
    return figs


def results_text(runs: dict[str, Path]) -> str:
    if OURS not in runs:
        return "No Test results found under kaggle_runs/."
    d = {m: read_lead_csv(p) for m, p in runs.items()}
    at = lambda m, k, lead=60: float(d[m][k][list(d[m]["lead_min"]).index(lead)])   # noqa: E731
    lines = ["### The results in plain words",
             "Scored on **2-18 August 2025**, a period no model saw while learning: "
             "every 15-minute forecast over South India and the Bay of Bengal.", ""]
    if "optflow" in d:
        cut = 100 * (1 - at(OURS, "mae") / at("optflow", "mae"))
        lines.append(f"- **{cut:.0f} % smaller error than motion tracking** one hour ahead "
                     f"({at(OURS, 'mae'):.1f} °C vs {at('optflow', 'mae'):.1f} °C), the usual method behind today's "
                     "short-term satellite forecasts.")
    if "unet_b2" in d:
        cut = 100 * (1 - at(OURS, "crps") / at("unet_b2", "crps"))
        lines.append(f"- The standard AI has a slightly smaller *average* error ({at('unet_b2', 'mae'):.1f} °C vs "
                     f"{at(OURS, 'mae'):.1f} °C), but only by blurring everything. Once uncertainty counts (CRPS), "
                     f"**our AI is {cut:.0f} % better**, and its pictures keep realistic storm detail "
                     f"(fine-detail power {at(OURS, 'psd_hf_ratio', 180):.2f} of the real thing vs "
                     f"{at('unet_b2', 'psd_hf_ratio', 180):.2f} for the standard AI, 3 h ahead).")
    if "coverage_conformal" in d[OURS]:
        cov = d[OURS]["coverage_conformal"]
        lines.append(f"- **Honest uncertainty:** when our AI says '90 % sure the temperature is in this range', the "
                     f"truth falls inside **{100 * cov.min():.0f}-{100 * cov.max():.0f} %** of the time at every "
                     "lead time (target 87-93 %).")
    ci = REPO / "docs/reports/ci_test.json"
    if ci.exists():
        c = json.loads(ci.read_text(encoding="utf-8"))
        v = c["models"].get(OURS, {}).get("crps@60")
        if v:
            lines.append(f"- 95 % confidence interval of our AI's CRPS one hour ahead: "
                         f"{v['lo']:.2f}-{v['hi']:.2f} °C ({c['n_days']} days, day-block bootstrap).")
    lines += ["", "**The methods:**"] + [f"- **{name_of(m)}**: {BLURB[m]}." for m in
                                        ("persistence", "optflow", "unet_b2", OURS) if m in d]
    return "\n".join(lines)


def tables_markdown() -> str:
    out = []
    for s in sorted(glob.glob(str(RUNS / "**/results/*compare_meteosat_iodc_*/summary.md"), recursive=True)):
        s = Path(s)
        split = "Test (2-18 Aug 2025)" if s.parent.name.endswith("_test") else "Val (1-7 Jul 2025)"
        out.append(f"#### {split}: `{s.parents[2].name}/{s.parent.name}`\n\n" + s.read_text(encoding="utf-8"))
    ci = REPO / "docs/reports/ci_test.md"
    if ci.exists():
        out.append("#### 95 % confidence intervals (Test)\n\n" + ci.read_text(encoding="utf-8"))
    return "\n\n".join(out) or "No harness tables found."


# ------------------------------------------------------------------ app
def newest(pattern: str) -> Path | None:
    found = sorted(RUNS.glob(pattern), key=lambda p: p.stat().st_mtime)
    return found[-1] if found else None


def build_app(cases_npz: Path | None, unet_ckpt: Path | None, flow_ckpt: Path | None, zarr_dir: Path):
    import gradio as gr
    cases, meta = cs.load_cases(cases_npz) if cases_npz and cases_npz.exists() else ({}, {})
    order = sorted(cases, key=lambda k: (not k.startswith("wayanad"), k))
    titles = {case_title(k): k for k in order}
    first = next(iter(titles), None)
    gif_dir = Path(tempfile.mkdtemp(prefix="ctc_gifs_"))
    runs = find_test_runs()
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
        try:
            t0 = np.datetime64(t0_text.strip())
        except ValueError:
            return None, None, "Time format: 2024-07-29T18:00 (UTC, the time the forecast is made)."
        w = cs.window(cs.open_stores(zarr_dir), t0, tile)
        if w is None:
            return None, None, f"{t0}: the 2 h before and 3 h after are not all in the local data ({zarr_dir})."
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
            progress((i, len(specs)), desc=f"running: {name_of(label)}")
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
        return (str(p) if p.exists() else None), compare_figure(case, lmeta, 3), replay_text(case, 3) \
            if OURS in fc else ""

    with gr.Blocks(title="Chase the Cloud", theme=gr.themes.Soft()) as app:
        gr.Markdown(
            "# Chase the Cloud\n"
            "### AI that forecasts monsoon storm clouds over South India for the next 3 hours\n"
            "Every 15 minutes the Meteosat-9 satellite photographs the clouds in infrared. Cold cloud tops mean "
            "tall thunderstorm clouds: **colours on the maps are storm clouds** (red and white are the strongest), "
            "grey is clear sky or low cloud. From the last 2 hours of images, our AI imagines several possible "
            "next 3 hours and turns them into a **chance of a storm** at every place.")
        with gr.Tab("1. Storm replay"):
            with gr.Row():
                dd = gr.Dropdown(list(titles), value=first, label="Pick a real storm", scale=3)
                lead = gr.Slider(15, 180, value=60, step=15, label="Minutes ahead", scale=2)
                mem = gr.Slider(1, 8, value=1, step=1, label="Which possible future (1-8)", scale=1)
            info = gr.Markdown(note(first))
            plot = gr.Plot(show_label=False)
            summary = gr.Markdown()
            with gr.Row():
                bars = gr.Plot(show_label=False)
                with gr.Column():
                    gif_btn = gr.Button("Play the whole 3 hours", variant="primary")
                    gif_out = gr.Image(type="filepath", show_label=False)
            gr.Markdown("*How to read it:* left is what the satellite really saw, middle is one of the eight futures "
                        "our AI imagined, right is the share of the eight futures with a storm cloud at each place; "
                        "the blue outline marks where storm clouds really were.")
            dd.change(note, dd, info)
            for w in (dd, lead, mem):
                w.change(replay, [dd, lead, mem], [plot, summary, bars])
            gif_btn.click(animate, dd, gif_out)
            app.load(replay, [dd, lead, mem], [plot, summary, bars])
        with gr.Tab("2. Compare methods"):
            gr.Markdown("The same storm and moment from every method. " + " ".join(
                f"**{name_of(m)}** {BLURB[m]}." for m in ("persistence", "optflow", "unet_b2", OURS)))
            with gr.Row():
                dd2 = gr.Dropdown(list(titles), value=first, label="Storm", scale=3)
                lead2 = gr.Slider(15, 180, value=120, step=15, label="Minutes ahead", scale=2)
            cplot = gr.Plot(show_label=False)
            for w in (dd2, lead2):
                w.change(compare, [dd2, lead2], cplot)
            app.load(compare, [dd2, lead2], cplot)
        with gr.Tab("3. Why many futures?"):
            gr.Markdown("Nobody can know exactly where a new storm cloud will pop up. Asked for one answer, a standard "
                        "AI averages all the possibilities into a **blurry, washed-out picture** that never looks like "
                        "real weather. Our AI instead **draws eight sharp, realistic futures**. Where most of them "
                        "agree, the storm chance is high; where they disagree, it is honest about the uncertainty.")
            with gr.Row():
                dd3 = gr.Dropdown(list(titles), value=first, label="Storm", scale=3)
                lead3 = gr.Slider(15, 180, value=150, step=15, label="Minutes ahead", scale=2)
            fplot = gr.Plot(show_label=False)
            for w in (dd3, lead3):
                w.change(futures, [dd3, lead3], fplot)
            app.load(futures, [dd3, lead3], fplot)
        with gr.Tab("4. How good is it?"):
            gr.Markdown(results_text(runs))
            if runs:
                f = results_figures(runs)
                with gr.Row():
                    gr.Plot(f[0], show_label=False)
                    gr.Plot(f[1], show_label=False)
                with gr.Row():
                    gr.Plot(f[2], show_label=False)
                    gr.Plot(f[3], show_label=False)
            with gr.Accordion("Full technical tables", open=False):
                gr.Markdown(tables_markdown())
        with gr.Tab("5. Try any time (advanced)"):
            gr.Markdown("Runs every method on this laptop for any time in the local satellite data "
                        "(Julys 2022-2024, 1-7 Jul 2025, 2-18 Aug 2025). Our AI takes about a minute on the CPU.")
            with gr.Row():
                t0 = gr.Textbox("2024-07-29T20:00", label="Forecast time (UTC; IST = UTC + 5:30)")
                nm = gr.Slider(2, 8, value=4, step=1, label="Number of futures")
                ns = gr.Slider(5, 20, value=10, step=1, label="AI refinement steps (more = slower, sharper)")
            go = gr.Button("Make the forecast", variant="primary")
            live_gif = gr.Image(type="filepath", show_label=False)
            live_cmp = gr.Plot(show_label=False)
            live_txt = gr.Markdown()
            go.click(live, [t0, nm, ns], [live_gif, live_cmp, live_txt])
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
