"""Case studies: forecasts for chosen times, saved once (GPU) and rendered as GIFs / used by the demo (laptop).

  # on Kaggle (GPU): forecasts for named cases + the stormiest Test hours -> one .npz
  python scripts/case_study.py forecast --models unet=ck/unet_b2/best.pt,flow=ck/flow_m1_res/best.pt \
      --zarr-dir /tmp/zarr --cases wayanad --auto-test 4 --out cases.npz
  # on the laptop: one GIF per case
  python scripts/case_study.py gif --npz cases.npz --out-dir results/case_studies

Named cases are fixed in CASES (t0 = time of the last observed frame, UTC). Wayanad (30 Jul 2024 landslides,
heavy rain through the night of 29/30 Jul; 01:00-04:00 IST = 19:30-22:30 UTC) lies in the buffer between
Train and Val, so no model has seen it. Auto-picked Test cases are the hours whose next 3 h hold the
largest cold-cloud (< 235 K) area on the eval tile; they are part of the locked Test split, so this
script refuses them unless --final is passed (the final report only).

Data: the satellite frames are used only for these private figures; the .npz stays out of git
(EUMETSAT licence: no redistribution).
"""
from __future__ import annotations

import argparse
import datetime as dt
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from ctc.utils.repro import REPO_ROOT, load_yaml  # noqa: E402

CASES = {
    "wayanad": ["2024-07-29T15:00", "2024-07-29T18:00", "2024-07-29T21:00"],
}
NC, NL = 8, 12


def open_stores(zarr_dir: Path):
    import xarray as xr
    out = []
    for p in sorted(Path(zarr_dir).glob("*.zarr")):
        ds = xr.open_zarr(p, consolidated=True)
        out.append((ds["time"].values, ds["valid"].values.astype(bool), ds))
    return out


def window(stores, t0: np.datetime64, tile, dt_min: int = 15):
    """(context, context_valid, target, target_valid) around t0 from the first store holding all frames."""
    need = t0 + np.arange(-(NC - 1), NL + 1) * np.timedelta64(dt_min, "m")
    ry, rx = tile
    for times, valid, ds in stores:
        idx = np.searchsorted(times, need)
        if (idx < len(times)).all() and (times[np.minimum(idx, len(times) - 1)] == need).all():
            v = valid[idx]
            tb = ds["tb"].isel(time=idx, y=ry, x=rx).values.astype(np.float32)
            tb[~v] = np.nan
            return tb[:NC], v[:NC], tb[NC:], v[NC:]
    return None


def stormy_test_times(stores, cfg, tile, k: int, dt_min: int = 15) -> list[np.datetime64]:
    """The k Test t0s (on the hour, >= 6 h apart) with the most cold cloud over the next 3 h."""
    from ctc.data.splits import load_splits
    ivs = load_splits(cfg)["test"]
    ry, rx = tile
    cand = []
    for times, valid, ds in stores:
        days = times.astype("datetime64[D]").astype(dt.date)
        in_test = np.array([any(a <= d <= b for a, b in ivs) for d in days])
        if not in_test.any():
            continue
        tb = ds["tb"].isel(y=ry, x=rx).values[:, ::4, ::4]
        cold = np.where(valid, (tb < 235).mean(axis=(1, 2)), np.nan)
        for i in range(NC - 1, len(times) - NL):
            if times[i].astype("datetime64[m]").astype(dt.datetime).minute != 0:
                continue
            if in_test[i - NC + 1:i + NL + 1].all() and valid[i - NC + 1:i + NL + 1].all():
                cand.append((float(np.nanmean(cold[i + 1:i + NL + 1])), times[i]))
    cand.sort(key=lambda c: -c[0])
    picked: list[np.datetime64] = []
    for _, t in cand:
        if all(abs((t - p) / np.timedelta64(1, "h")) >= 6 for p in picked):
            picked.append(t)
        if len(picked) == k:
            break
    return picked


def cmd_forecast(a) -> None:
    from ctc.data import meteosat as ms
    from ctc.data.sources.base import Sample
    from ctc.eval.run_eval import model_label
    from ctc.models import get_model
    cfg = load_yaml(a.data_config)
    grid = ms.grid_from_cfg(cfg)
    t = cfg["eval_tile"]
    tile = grid.tile_slices(tuple(t["lon"]), tuple(t["lat"]))
    stores = open_stores(Path(a.zarr_dir))
    named = [(c, np.datetime64(s)) for c in (a.cases.split(",") if a.cases else []) for s in CASES[c]]
    if a.auto_test:
        if not a.final:
            raise SystemExit("auto-picked Test cases touch the locked Test split: pass --final (final report only)")
        named += [("test", t0) for t0 in stormy_test_times(stores, cfg, tile, a.auto_test)]
    models = {model_label(m): get_model(m) for m in a.models.split(",")}
    rng = np.random.default_rng(a.seed)
    out: dict[str, np.ndarray] = {}
    names = []
    for case, t0 in named:
        w = window(stores, t0, tile)
        if w is None:
            print(f"{case} {t0}: frames not in the stores, skipped", flush=True)
            continue
        ctx, cv, tgt, tv = w
        s = Sample(context=ctx, context_valid=cv, target=tgt, target_valid=tv,
                   pixel_km=cfg["grid"]["pixel_km"], dt_min=cfg["dt_min"])
        key = f"{case}_{np.datetime_as_string(t0, unit='m').replace(':', '')}"
        names.append(key)
        out[f"{key}/context"] = ctx.astype(np.float16)
        out[f"{key}/obs"] = tgt.astype(np.float16)
        for name, m in models.items():
            ens = m.predict(s, NL, 1 if m.deterministic else a.members, rng)
            out[f"{key}/fc/{name}"] = ens.astype(np.float16)
        print(f"{key}: done ({', '.join(models)})", flush=True)
    lon, lat = grid.lons[tile[1]], grid.lats[tile[0]]
    np.savez_compressed(a.out, cases=np.array(names), models=np.array(list(models)), lon=lon, lat=lat, **out)
    print(f"{len(names)} cases -> {a.out}", flush=True)


def load_cases(npz: str | Path) -> tuple[dict, dict]:
    z = np.load(npz, allow_pickle=False)
    meta = {"models": [str(m) for m in z["models"]], "lon": z["lon"], "lat": z["lat"]}
    cases = {}
    for c in z["cases"]:
        c = str(c)
        cases[c] = {"context": z[f"{c}/context"].astype(np.float32), "obs": z[f"{c}/obs"].astype(np.float32),
                    "fc": {m: z[f"{c}/fc/{m}"].astype(np.float32) for m in meta["models"] if f"{c}/fc/{m}" in z}}
    return cases, meta


def render_gif(case: dict, meta: dict, title: str, out: Path, thr: float = 235.0, fps: int = 3) -> Path:
    """Rows: observed | each model (member 1; + P(Tb<235) for ensembles). One frame per lead time."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation, PillowWriter
    panels = [("Observed", case["obs"], "tb")]
    for m, ens in case["fc"].items():
        panels.append((f"{m}" + (" (member 1)" if len(ens) > 1 else ""), ens[0], "tb"))
        if len(ens) > 1:
            panels.append((f"{m}: P(Tb<{thr:.0f} K)", (ens < thr).mean(0), "p"))
    ext = [meta["lon"][0], meta["lon"][-1], meta["lat"][-1], meta["lat"][0]]
    n = len(panels)
    cols = min(n, 3)
    rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(3.3 * cols, 3.3 * rows + 0.5), squeeze=False)
    ims = []
    for ax, (name, arr, kind) in zip(axes.flat, panels):
        if kind == "tb":
            im = ax.imshow(arr[0], cmap="turbo_r", vmin=190, vmax=300, extent=ext)
        else:
            im = ax.imshow(arr[0], cmap="Blues", vmin=0, vmax=1, extent=ext)
        ax.set_title(name, fontsize=8)
        cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.02)
        cb.ax.tick_params(labelsize=6)
        cb.set_label("Tb (K)" if kind == "tb" else "probability", fontsize=6)
        ax.plot(76.1, 11.6, marker="^", color="k", ms=4)          # Wayanad
        ax.tick_params(labelsize=6)
        ims.append((im, arr))
    for ax in list(axes.flat)[n:]:
        ax.axis("off")
    sup = fig.suptitle("", fontsize=9)

    def draw(i):
        for im, arr in ims:
            im.set_data(arr[i])
        sup.set_text(f"{title}   lead +{15 * (i + 1)} min")
        return [im for im, _ in ims]

    anim = FuncAnimation(fig, draw, frames=case["obs"].shape[0], blit=False)
    out.parent.mkdir(parents=True, exist_ok=True)
    anim.save(out, writer=PillowWriter(fps=fps))
    plt.close(fig)
    return out


def cmd_gif(a) -> None:
    cases, meta = load_cases(a.npz)
    for name, c in cases.items():
        p = render_gif(c, meta, name, Path(a.out_dir) / f"{name}.gif")
        print("wrote", p)


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("forecast")
    f.add_argument("--models", required=True)
    f.add_argument("--zarr-dir", required=True)
    f.add_argument("--data-config", default=str(REPO_ROOT / "configs/data/meteosat_iodc.yaml"))
    f.add_argument("--cases", default="wayanad")
    f.add_argument("--auto-test", type=int, default=0)
    f.add_argument("--final", action="store_true")
    f.add_argument("--members", type=int, default=8)
    f.add_argument("--seed", type=int, default=0)
    f.add_argument("--out", required=True)
    g = sub.add_parser("gif")
    g.add_argument("--npz", required=True)
    g.add_argument("--out-dir", default=str(REPO_ROOT / "results/case_studies"))
    a = ap.parse_args()
    cmd_forecast(a) if a.cmd == "forecast" else cmd_gif(a)


if __name__ == "__main__":
    main()
