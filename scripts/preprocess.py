"""Interim per-slot frames -> monthly zarr on a regular 15-min timeline (missing slots masked,
never interpolated).

  python scripts/preprocess.py --start 2025-07-01 --end 2025-07-07

Store layout (data/zarr/meteosat_iodc/YYYY-MM.zarr):
  tb, wv062, wv073, ir120 : (time, y, x) Tb in K, stored uint16 (0.01 K), 0 = missing
  valid    : (time,) bool   - frame present and >= min_valid_frac finite pixels
  platform : (time,) str
  vza      : (y, x) satellite viewing zenith angle (deg)
  lat, lon : cell centres (lat north -> south)
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from ctc.data import meteosat as ms  # noqa: E402
from ctc.utils.repro import REPO_ROOT, load_yaml  # noqa: E402

VAR_OF = {"IR_108": "tb", "WV_062": "wv062", "WV_073": "wv073", "IR_120": "ir120"}


def build_dataset(cfg: dict, interim: Path, start: dt.datetime, end: dt.datetime, min_valid_frac=0.98):
    import xarray as xr

    grid = ms.grid_from_cfg(cfg)
    n = int((end - start).total_seconds() // (cfg["dt_min"] * 60))
    times = [start + dt.timedelta(minutes=cfg["dt_min"] * i) for i in range(n)]
    data = {VAR_OF[c]: np.full((n, grid.ny, grid.nx), np.nan, np.float32) for c in cfg["channels"]}
    valid = np.zeros(n, bool)
    platform = np.full(n, "", dtype=object)
    for i, t in enumerate(times):
        p = ms.interim_path(interim, t)
        if not p.exists():
            continue
        ch, meta = ms.load_interim(p)
        for c in cfg["channels"]:
            data[VAR_OF[c]][i] = ch[c]
        frac = np.isfinite(ch["IR_108"]).mean()
        valid[i] = frac >= min_valid_frac and np.nanmin(ch["IR_108"]) > 150 and np.nanmax(ch["IR_108"]) < 350
        platform[i] = str(meta.get("platform", ""))
    lat2, lon2 = np.meshgrid(grid.lats, grid.lons, indexing="ij")
    ds = xr.Dataset(
        {k: (("time", "y", "x"), v) for k, v in data.items()}
        | {"valid": (("time",), valid), "platform": (("time",), platform.astype(str)),
           "vza": (("y", "x"), ms.view_zenith_deg(lat2, lon2, cfg["sat_lon"]).astype(np.float32))},
        coords={"time": np.array(times, dtype="datetime64[ns]"), "lat": ("y", grid.lats), "lon": ("x", grid.lons)},
        attrs={"source": cfg["collection_id"], "grid_res_deg": grid.res, "dt_min": cfg["dt_min"],
               "note": "Tb in K; missing slots are masked (valid=False), never interpolated"},
    )
    return ds


def encoding(ds, cfg):
    enc = {}
    for v in VAR_OF.values():
        if v in ds:
            enc[v] = {"dtype": "uint16", "scale_factor": 0.01, "add_offset": 180.0, "_FillValue": 0,
                      "chunks": (cfg["storage"]["chunks_time"], ds.sizes["y"], ds.sizes["x"])}
    return enc


def write_month(ds, path: Path, cfg):
    path.parent.mkdir(parents=True, exist_ok=True)
    clipped = ds.copy()
    for v in VAR_OF.values():
        if v in clipped:
            clipped[v] = clipped[v].clip(180.01, 320.0)
    clipped["platform"] = clipped["platform"].astype("S16")     # fixed-width bytes: portable ("Meteosat-10" fits)
    clipped.to_zarr(path, mode="w", encoding=encoding(clipped, cfg), consolidated=True, zarr_format=2)


def month_ranges(start: dt.datetime, end: dt.datetime):
    cur = start
    while cur < end:
        nxt = dt.datetime(cur.year + (cur.month == 12), cur.month % 12 + 1, 1)
        yield cur, min(nxt, end)
        cur = nxt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(REPO_ROOT / "configs/data/meteosat_iodc.yaml"))
    ap.add_argument("--start", required=True)
    ap.add_argument("--end", required=True, help="inclusive day")
    ap.add_argument("--suffix", default="", help="e.g. _pilot -> 2025-07_pilot.zarr")
    ap.add_argument("--delete-interim", action="store_true",
                    help="delete interim frames of a month after its zarr was written and re-read OK")
    args = ap.parse_args()
    cfg = load_yaml(args.config)
    start = dt.datetime.fromisoformat(args.start)
    end = dt.datetime.fromisoformat(args.end) + dt.timedelta(days=1)
    interim = REPO_ROOT / cfg["paths"]["interim"]
    for a, b in month_ranges(start, end):
        ds = build_dataset(cfg, interim, a, b)
        out = REPO_ROOT / cfg["paths"]["zarr"] / f"{a:%Y-%m}{args.suffix}.zarr"
        if not int(ds["valid"].sum()):       # e.g. the download failed: never write an all-empty month
            sys.exit(f"{out.name}: no valid interim frames for {a:%Y-%m-%d}..{b:%Y-%m-%d}; nothing written")
        write_month(ds, out, cfg)
        tb = ds["tb"].values[ds["valid"].values]
        summary = {
            "store": str(out), "n_slots": int(ds.sizes["time"]),
            "n_valid": int(ds["valid"].sum()), "tb_min": float(np.nanmin(tb)) if tb.size else None,
            "tb_max": float(np.nanmax(tb)) if tb.size else None,
            "cold_frac_235": float(np.nanmean(tb < 235)) if tb.size else None,
        }
        print(json.dumps(summary))
        if args.delete_interim:
            import xarray as xr
            chk = xr.open_zarr(out, consolidated=True)
            if int(chk["valid"].sum()) == summary["n_valid"]:
                n_del = 0
                for t in ds["time"].values.astype("datetime64[s]").astype(dt.datetime):
                    f = ms.interim_path(interim, t)
                    if f.exists():
                        f.unlink()
                        n_del += 1
                print(f"deleted {n_del} interim frames")


if __name__ == "__main__":
    main()
