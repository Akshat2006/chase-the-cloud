"""Milestone 1b check: do Meteosat Tb, IMERG rain, ERA5 and static fields line up on the grid?

1. Overlay figure for one time: (a) IR10.8 Tb with IMERG rain contours, (b) ERA5 TCWV with 850 hPa
   winds and the 235 K contour, (c) elevation with the land/sea line and coastlines.
2. Rain/cloud alignment (parallax check): over a period, correlate the cold-cloud mask (Tb < 220 K)
   with IMERG rain >= 1 mm/h after shifting the rain by (dx, dy) cells; report the best shift.
   Geometry predicts cloud tops displaced away from the sub-satellite point (45.5E, 0N): towards the
   east and north, by about 9-18 km (1-1.6 cells) for a 12 km cloud top (docs/data.md).

  python scripts/check_env_alignment.py --start 2025-07-01 --end 2025-07-07 --when "2025-07-01 10:00"
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import ctc  # noqa: E402,F401  (Windows DLL fix)
from ctc.data import meteosat as ms  # noqa: E402
from ctc.data.env import Era5  # noqa: E402
from ctc.utils.repro import REPO_ROOT, load_yaml  # noqa: E402


def open_month(dirname: str, t: dt.datetime):
    import xarray as xr
    p = REPO_ROOT / dirname / f"{t:%Y-%m}.zarr"
    return xr.open_zarr(p, consolidated=True) if p.exists() else None


def shift(a: np.ndarray, dy: int, dx: int) -> np.ndarray:
    """Move a field dx cells east and dy cells north (row 0 = north); vacated cells -> False."""
    out = np.zeros_like(a)
    ys, yd = slice(max(0, dy), a.shape[-2] + min(0, dy)), slice(max(0, -dy), a.shape[-2] + min(0, -dy))
    xs = slice(max(0, -dx), a.shape[-1] + min(0, -dx))
    xd = slice(max(0, dx), a.shape[-1] + min(0, dx))
    out[..., yd, xd] = a[..., ys, xs]
    return out


def alignment(start: dt.datetime, end: dt.datetime, max_shift: int = 4) -> dict:
    """Mean over matched slots of CSI(cold cloud, rain shifted by (dx, dy)), for every shift."""
    met = open_month("data/zarr/meteosat_iodc", start)
    imerg = open_month("data/zarr/imerg", start)
    if met is None or imerg is None:
        raise FileNotFoundError("need both Meteosat and IMERG stores for the period")
    m = met.sel(time=slice(np.datetime64(start), np.datetime64(end)))
    r = imerg.sel(time=slice(np.datetime64(start), np.datetime64(end)))
    tb = m["tb"].astype("float32").values          # float32 halves the memory of the decoded store
    mt = m["time"].values
    ok_t = m["valid"].values
    rr = r["precipitation"].values
    rt = r["time"].values
    # each IMERG half hour [t, t+30) is compared with the two Meteosat slots t and t+15 (averaged Tb)
    pairs = []
    for k, t in enumerate(rt):
        i = np.searchsorted(mt, t)
        if i + 1 < len(mt) and mt[i] == t and ok_t[i] and ok_t[i + 1] and r["valid"].values[k]:
            pairs.append((k, i))
    cold = np.stack([((tb[i] + tb[i + 1]) / 2) < 220.0 for _, i in pairs])
    wet = np.stack([rr[k] >= 1.0 for k, _ in pairs])
    m_ = max_shift
    scores = np.zeros((2 * m_ + 1, 2 * m_ + 1))
    core = (slice(m_, -m_), slice(m_, -m_))                  # ignore the border that shifting empties
    for a, dy in enumerate(range(-m_, m_ + 1)):
        for b, dx in enumerate(range(-m_, m_ + 1)):
            w = shift(wet, dy, dx)[(slice(None),) + core]
            c = cold[(slice(None),) + core]
            hits = (w & c).sum()
            scores[a, b] = hits / max(1, (w | c).sum())
    a, b = np.unravel_index(np.argmax(scores), scores.shape)
    return {"n_pairs": len(pairs), "best_shift_cells": {"east": int(b - m_), "north": int(a - m_)},
            "best_shift_km": {"east": round((b - m_) * 11.0, 1), "north": round((a - m_) * 11.0, 1)},
            "csi_best": round(float(scores[a, b]), 4), "csi_no_shift": round(float(scores[m_, m_]), 4),
            "cold_frac": round(float(cold.mean()), 4), "wet_frac": round(float(wet.mean()), 4),
            "scores": np.round(scores, 4).tolist(), "shifts": list(range(-m_, m_ + 1))}


def overlay(when: dt.datetime, out: Path, cfg: dict) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    grid = ms.grid_from_cfg(cfg)
    ext = (grid.lon0, grid.lon1, grid.lat0, grid.lat1)
    met = open_month("data/zarr/meteosat_iodc", when)
    imerg = open_month("data/zarr/imerg", when)
    tb = met["tb"].sel(time=np.datetime64(when)).values
    lon2, lat2 = np.meshgrid(grid.lons, grid.lats)
    coast = []
    cp = REPO_ROOT / "data/static/ne_50m_coastline.geojson"
    if cp.exists():
        for f in json.loads(cp.read_text(encoding="utf-8"))["features"]:
            coast += [np.array(p) for p in f["geometry"]["coordinates"]]
    fig, ax = plt.subplots(1, 3, figsize=(18, 5.2), constrained_layout=True)
    im = ax[0].imshow(tb, extent=ext, cmap="gray_r", vmin=190, vmax=305)
    fig.colorbar(im, ax=ax[0], shrink=0.8, label="IR10.8 Tb (K)")
    if imerg is not None:
        rr = imerg["precipitation"].sel(time=np.datetime64(when)).values
        cs = ax[0].contour(lon2, lat2, rr, levels=[1, 10], colors=["deepskyblue", "red"], linewidths=0.8)
        ax[0].set_title(f"Tb {when:%Y-%m-%d %H:%M} UTC + IMERG rain 1 / 10 mm/h", fontsize=9)
    try:
        env = Era5(REPO_ROOT / "data/zarr/era5", grid).fields(when)
        im = ax[1].imshow(env["tcwv"], extent=ext, cmap="YlGnBu", vmin=20, vmax=75)
        fig.colorbar(im, ax=ax[1], shrink=0.8, label="ERA5 TCWV (kg m-2)")
        s = (slice(5, None, 12), slice(5, None, 12))
        ax[1].quiver(lon2[s], lat2[s], env["u850"][s], env["v850"][s], scale=300, width=0.003)
        ax[1].contour(lon2, lat2, tb, levels=[235], colors="magenta", linewidths=0.6)
        ax[1].set_title(f"ERA5 {when.replace(minute=0):%H:%M} UTC: TCWV, 850 hPa wind, Tb 235 K", fontsize=9)
    except FileNotFoundError as e:
        ax[1].text(0.5, 0.5, f"ERA5 not downloaded yet\n{e}", ha="center", transform=ax[1].transAxes, fontsize=8)
    st = np.load(REPO_ROOT / "data/static/static_0p1deg.npz")
    im = ax[2].imshow(st["elevation_m"], extent=ext, cmap="terrain", vmin=-500, vmax=5000)
    fig.colorbar(im, ax=ax[2], shrink=0.8, label="ETOPO elevation (m)")
    ax[2].contour(lon2, lat2, st["land_fraction"], levels=[0.5], colors="k", linewidths=0.6)
    ax[2].set_title("Static: elevation, land fraction 0.5 (black), coastline (cyan)", fontsize=9)
    for a in ax:
        for c in coast:
            a.plot(c[:, 0], c[:, 1], color="cyan", lw=0.5)
        a.set_xlim(grid.lon0, grid.lon1)
        a.set_ylim(grid.lat0, grid.lat1)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=110)
    print("wrote", out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", default="2025-07-01")
    ap.add_argument("--end", default="2025-07-07", help="inclusive day")
    ap.add_argument("--when", default="2025-07-01 10:00", help="time for the overlay figure (UTC)")
    args = ap.parse_args()
    cfg = load_yaml(REPO_ROOT / "configs/data/meteosat_iodc.yaml")
    out_dir = REPO_ROOT / "results/milestone1b"
    overlay(dt.datetime.fromisoformat(args.when), out_dir / f"overlay_{args.when[:10]}_{args.when[11:13]}.png", cfg)
    s = dt.datetime.fromisoformat(args.start)
    e = dt.datetime.fromisoformat(args.end) + dt.timedelta(days=1) - dt.timedelta(minutes=1)
    res = alignment(s, e)
    (out_dir / "rain_alignment.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(json.dumps({k: v for k, v in res.items() if k not in ("scores", "shifts")}, indent=1))


if __name__ == "__main__":
    main()
