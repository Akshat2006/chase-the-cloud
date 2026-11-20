"""Animate IR 10.8 um Tb from a zarr store (timestamps in IST), with the 235 K contour,
the eval tile, case-study markers and (if present) Natural Earth coastlines.

  python scripts/make_gif.py --store data/zarr/meteosat_iodc/2025-07_pilot.zarr \
      --start "2025-07-01 00:00" --hours 24 --out results/pilot_2025-07-01.gif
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
from ctc.utils.repro import REPO_ROOT, load_yaml  # noqa: E402

IST = dt.timedelta(hours=5, minutes=30)
MARKERS = {"Wayanad": (76.13, 11.6), "Chennai": (80.27, 13.08)}


def load_coastline(path: Path):
    if not path.exists():
        return []
    gj = json.loads(path.read_text(encoding="utf-8"))
    lines = []
    for f in gj["features"]:
        g = f["geometry"]
        parts = g["coordinates"] if g["type"] == "MultiLineString" else [g["coordinates"]]
        lines += [np.array(p) for p in parts]
    return lines


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--store", required=True)
    ap.add_argument("--start", required=True)
    ap.add_argument("--hours", type=float, default=24)
    ap.add_argument("--every", type=int, default=1, help="use every k-th slot")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import xarray as xr
    from PIL import Image

    cfg = load_yaml(REPO_ROOT / "configs/data/meteosat_iodc.yaml")
    ds = xr.open_zarr(args.store, consolidated=True)
    t0 = np.datetime64(dt.datetime.fromisoformat(args.start))
    sel = ds.sel(time=slice(t0, t0 + np.timedelta64(int(args.hours * 60), "m")))
    sel = sel.isel(time=slice(None, None, args.every))
    lon, lat = ds["lon"].values, ds["lat"].values
    ext = [lon[0] - 0.05, lon[-1] + 0.05, lat[-1] - 0.05, lat[0] + 0.05]
    coast = load_coastline(REPO_ROOT / "data/static/ne_50m_coastline.geojson")
    tile = cfg["eval_tile"]

    frames = []
    for i in range(sel.sizes["time"]):
        t = sel["time"].values[i].astype("datetime64[s]").astype(dt.datetime)
        fig, ax = plt.subplots(figsize=(7, 5.6), dpi=90)
        if bool(sel["valid"].values[i]):
            tb = sel["tb"].isel(time=i).values
            im = ax.imshow(tb, extent=ext, cmap="gray_r", vmin=190, vmax=305, origin="upper")
            ax.contour(lon, lat, tb, levels=[235], colors="orangered", linewidths=0.6)
            ax.contour(lon, lat, tb, levels=[220], colors="magenta", linewidths=0.5)
            fig.colorbar(im, ax=ax, shrink=0.8, label="IR10.8 Tb (K)")
        else:
            ax.text(np.mean(ext[:2]), np.mean(ext[2:]), "MISSING SCAN", ha="center", fontsize=16, color="r")
        for c in coast:
            ax.plot(c[:, 0], c[:, 1], color="cyan", lw=0.6)
        x0, x1 = tile["lon"]
        y0, y1 = tile["lat"]
        ax.plot([x0, x1, x1, x0, x0], [y0, y0, y1, y1, y0], "y--", lw=0.8)
        for name, (mx, my) in MARKERS.items():
            ax.plot(mx, my, "y^", ms=5)
            ax.text(mx + 0.3, my, name, color="y", fontsize=7)
        ax.set_xlim(ext[0], ext[1])
        ax.set_ylim(ext[2], ext[3])
        ax.set_title(f"Meteosat-9 IODC IR10.8  {t:%Y-%m-%d %H:%M} UTC  ({t + IST:%H:%M} IST)", fontsize=9)
        ax.set_xlabel("lon (E)")
        ax.set_ylabel("lat (N)")
        fig.tight_layout()
        fig.canvas.draw()
        frames.append(Image.fromarray(np.asarray(fig.canvas.buffer_rgba())[..., :3]))
        plt.close(fig)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    frames[0].save(args.out, save_all=True, append_images=frames[1:], duration=150, loop=0)
    print(f"wrote {args.out} ({len(frames)} frames)")


if __name__ == "__main__":
    main()
