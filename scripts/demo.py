"""Chase the Cloud demo (Gradio, runs on the laptop).

  python scripts/demo.py                                   # newest case_studies.npz + checkpoints under kaggle_runs/
  python scripts/demo.py --cases kaggle_runs/final_run2/case_studies.npz --unet <best.pt> --flow <best.pt>

Tabs
  Case studies   precomputed forecasts (GPU, scripts/case_study.py): observed vs each model at any lead,
                 storm probability P(Tb < 235 K), ensemble members, per-case scores, animated GIF.
  Live forecast  any time in the local zarr stores; B0/B1/B2 instantly, M1 on the CPU (~40 s for 4 members).
  Results        the harness tables (Val / Test) found next to the checkpoints.
Local only (share=False): the satellite frames must not be redistributed (EUMETSAT licence).
"""
from __future__ import annotations

import argparse
import sys
import tempfile
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "scripts"))

import ctc  # noqa: E402,F401  (Windows DLL/OpenMP setup before torch)
import case_study as cs  # noqa: E402
from ctc.utils.repro import load_yaml  # noqa: E402

THR = 235.0
RUNS = REPO / "kaggle_runs"


def newest(pattern: str) -> Path | None:
    found = sorted(RUNS.glob(pattern), key=lambda p: p.stat().st_mtime)
    return found[-1] if found else None


def case_scores(case: dict) -> str:
    obs = case["obs"]
    rows = ["| model | MAE@60 (K) | MAE@180 (K) | CSI235@60 | CSI235@180 |", "|---|---|---|---|---|"]
    for m, ens in case["fc"].items():
        mean = ens.mean(0)
        cells = []
        for l in (3, 11):
            ok = np.isfinite(obs[l])
            cells.append(f"{np.abs(mean[l] - obs[l])[ok].mean():.2f}")
        for l in (3, 11):
            ok = np.isfinite(obs[l])
            f, o = (ens[:, l] < THR)[:, ok], (obs[l] < THR)[ok]
            h, mi, fa = (f & o).sum(), (~f & o).sum(), (f & ~o).sum()
            cells.append(f"{h / max(h + mi + fa, 1):.2f}")
        rows.append(f"| {m} | " + " | ".join(cells) + " |")
    return "\n".join(rows)


def panel_figure(case: dict, meta: dict, lead_idx: int, member: int, title: str):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ext = [meta["lon"][0], meta["lon"][-1], meta["lat"][-1], meta["lat"][0]]
    panels = [("Observed", case["obs"][lead_idx], "tb")]
    for m, ens in case["fc"].items():
        k = min(member, len(ens) - 1)
        panels.append((m + (f" (member {k + 1}/{len(ens)})" if len(ens) > 1 else ""), ens[k, lead_idx], "tb"))
        if len(ens) > 1:
            panels.append((f"{m}: P(Tb<235 K)", (ens[:, lead_idx] < THR).mean(0), "p"))
    cols = min(len(panels), 3)
    rows = int(np.ceil(len(panels) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(3.6 * cols, 3.3 * rows + 0.4), squeeze=False)
    for ax, (name, arr, kind) in zip(axes.flat, panels):
        im = ax.imshow(arr, cmap="turbo_r" if kind == "tb" else "Blues", vmin=190 if kind == "tb" else 0,
                       vmax=300 if kind == "tb" else 1, extent=ext)
        ax.plot(76.1, 11.6, marker="^", color="k", ms=4)
        ax.set_title(name, fontsize=8)
        ax.tick_params(labelsize=6)
        cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.02)
        cb.ax.tick_params(labelsize=6)
    for ax in list(axes.flat)[len(panels):]:
        ax.axis("off")
    fig.suptitle(f"{title}   lead +{15 * (lead_idx + 1)} min   (triangle = Wayanad)", fontsize=9)
    fig.tight_layout()
    return fig


def results_markdown(paths: list[Path]) -> str:
    out = []
    for p in paths:
        for s in sorted(p.rglob("summary.md")):
            split = "Test" if "_test" in s.parent.name else "Val"
            out.append(f"### {split}: `{s.parent.name}`\n\n" + s.read_text(encoding="utf-8"))
    return "\n\n".join(out) or "No harness results found under kaggle_runs/."


def build_app(cases_npz: Path | None, unet_ckpt: Path | None, flow_ckpt: Path | None, zarr_dir: Path):
    import gradio as gr
    cases, meta = cs.load_cases(cases_npz) if cases_npz and cases_npz.exists() else ({}, {})
    names = list(cases)
    gif_dir = Path(tempfile.mkdtemp(prefix="ctc_gifs_"))
    live_models: dict = {}

    def show(name, lead_min, member):
        if not name:
            return None, "No case studies loaded."
        c = cases[name]
        return panel_figure(c, meta, int(lead_min) // 15 - 1, int(member) - 1, name), case_scores(c)

    def gif(name):
        if not name:
            return None
        p = gif_dir / f"{name}.gif"
        if not p.exists():
            cs.render_gif(cases[name], meta, name, p)
        return str(p)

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
            return None, "Time format: 2024-07-29T18:00 (UTC, the last observed frame)."
        w = cs.window(cs.open_stores(zarr_dir), t0, tile)
        if w is None:
            return None, f"{t0}: the 2 h before and 3 h after are not all in the local stores ({zarr_dir})."
        ctx, cv, tgt, tv = w
        s = Sample(context=ctx, context_valid=cv, target=tgt, target_valid=tv,
                   pixel_km=cfg["grid"]["pixel_km"], dt_min=cfg["dt_min"])
        specs = ["persistence", "optflow"] + ([f"unet={unet_ckpt}"] if unet_ckpt else []) + \
                ([f"flow={flow_ckpt}"] if flow_ckpt else [])
        fc = {}
        rng = np.random.default_rng(0)
        for i, spec in enumerate(specs):
            progress((i, len(specs)), desc=f"running {spec.split('=')[0]}")
            if spec not in live_models:
                live_models[spec] = get_model(spec)
            m = live_models[spec]
            if hasattr(m, "n_steps"):
                m.n_steps = int(steps)
            label = spec.split("=")[0] if "=" not in spec else Path(spec.split("=", 1)[1]).parent.name
            fc[label] = m.predict(s, cs.NL, 1 if m.deterministic else int(members), rng)
        case = {"context": ctx, "obs": tgt, "fc": fc}
        lmeta = {"lon": grid.lons[tile[1]], "lat": grid.lats[tile[0]]}
        p = gif_dir / f"live_{t0_text.strip().replace(':', '')}.gif"
        cs.render_gif(case, lmeta, f"live {t0}", p)
        return str(p), case_scores(case)

    with gr.Blocks(title="Chase the Cloud") as app:
        gr.Markdown("# Chase the Cloud: generative nowcasting of monsoon convection\n"
                    "Meteosat-9 IR 10.8 um over South India / Bay of Bengal. Given the last 2 h, forecast the next "
                    "3 h every 15 min. Cold cloud tops (< 235 K) mark deep convection.")
        with gr.Tab("Case studies"):
            with gr.Row():
                dd = gr.Dropdown(names, value=names[0] if names else None, label="Case (t0 = last observed frame, UTC)")
                lead = gr.Slider(15, 180, value=60, step=15, label="Lead time (min)")
                mem = gr.Slider(1, 8, value=1, step=1, label="Ensemble member")
            plot = gr.Plot()
            scores = gr.Markdown()
            gif_btn = gr.Button("Animate this case")
            gif_out = gr.Image(type="filepath", label="Animation (all leads)")
            for w in (dd, lead, mem):
                w.change(show, [dd, lead, mem], [plot, scores])
            gif_btn.click(gif, dd, gif_out)
            app.load(show, [dd, lead, mem], [plot, scores])
        with gr.Tab("Live forecast"):
            gr.Markdown("Runs on this laptop's CPU from the local zarr stores. Persistence, optical flow and the "
                        "UNet take seconds; M1 takes ~40 s for 4 members x 10 steps.")
            with gr.Row():
                t0 = gr.Textbox("2024-07-29T18:00", label="t0 (UTC)")
                nm = gr.Slider(2, 8, value=4, step=1, label="M1 members")
                ns = gr.Slider(5, 20, value=10, step=1, label="M1 steps per frame")
            go = gr.Button("Forecast")
            live_gif = gr.Image(type="filepath", label="Forecast vs observed")
            live_scores = gr.Markdown()
            go.click(live, [t0, nm, ns], [live_gif, live_scores])
        with gr.Tab("Results"):
            gr.Markdown(results_markdown([RUNS]))
    return app


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cases", default=None)
    ap.add_argument("--unet", default=None)
    ap.add_argument("--flow", default=None)
    ap.add_argument("--zarr-dir", default=str(REPO / "data/zarr/meteosat_iodc"))
    ap.add_argument("--port", type=int, default=7860)
    a = ap.parse_args()
    cases = Path(a.cases) if a.cases else newest("*/case_studies.npz")
    unet = Path(a.unet) if a.unet else newest("*/checkpoints/unet_b2/best.pt")
    flow = Path(a.flow) if a.flow else (newest("*/checkpoints/flow_m1_res/best.pt") or
                                         newest("*/checkpoints/flow_m1/best.pt"))
    print(f"cases: {cases}\nunet: {unet}\nflow: {flow}", flush=True)
    build_app(cases, unet, flow, Path(a.zarr_dir)).launch(server_port=a.port, share=False, inbrowser=True)


if __name__ == "__main__":
    main()
