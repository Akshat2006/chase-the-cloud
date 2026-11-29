"""ERA5 hourly environment fields -> monthly zarr (native 0.25 deg over the grid box).

Per month, two CDS requests: single levels (CAPE, TCWV) and pressure levels (u, v at 850/500/200 hPa).
They are merged into data/zarr/era5/YYYY-MM.zarr with variables cape, tcwv, u850, v850, u500, v500,
u200, v200 on (time, lat, lon); the raw NetCDF is deleted afterwards. Months whose zarr exists are skipped.
The CDS queue decides the speed: a month can wait from minutes to hours, so several months are queued at once.

  python scripts/download_era5.py --start 2025-07-01 --end 2025-07-07
  python scripts/download_era5.py --all            # every split / case period in meteosat_iodc.yaml

Needs CDSAPI_URL=https://cds.climate.copernicus.eu/api and CDSAPI_KEY (env vars), and the ERA5 licence
(CC-BY) accepted on the CDS website.
"""
from __future__ import annotations

import argparse
import datetime as dt
import shutil
import sys
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from ctc.data.env import ERA5_VARS  # noqa: E402
from ctc.data.splits import download_periods  # noqa: E402
from ctc.utils.repro import REPO_ROOT, load_yaml  # noqa: E402

LEVEL_DIMS = ("pressure_level", "level", "isobaricInhPa")
TIME_DIMS = ("valid_time", "time")


def request(cfg: dict, kind: str, a: dt.date, b: dt.date) -> dict:
    spec = cfg[kind]
    days = [f"{d:02d}" for d in range(a.day, b.day + 1)]
    req = {"product_type": ["reanalysis"], "variable": list(spec["variables"].values()),
           "year": f"{a.year}", "month": f"{a.month:02d}", "day": days,
           "time": [f"{h:02d}:00" for h in range(24)], "area": cfg["area"],
           "data_format": "netcdf", "download_format": "unarchived"}
    if kind == "pressure":
        req["pressure_level"] = [str(lev) for lev in spec["levels"]]
    return req


def retrieve(cfg: dict, kind: str, a: dt.date, b: dt.date, raw: Path) -> list[Path]:
    import cdsapi
    out = raw / f"{a:%Y-%m}_{kind}.nc"
    if not out.exists():
        raw.mkdir(parents=True, exist_ok=True)
        tmp = out.with_suffix(".part")
        cdsapi.Client(quiet=True, progress=False).retrieve(cfg[kind]["dataset"], request(cfg, kind, a, b), str(tmp))
        tmp.replace(out)
    if zipfile.is_zipfile(out):          # CDS zips NetCDF when fields come from different streams
        dest = raw / f"{out.stem}_unzipped"
        with zipfile.ZipFile(out) as z:
            z.extractall(dest)
        return sorted(dest.glob("*.nc"))
    return [out]


def _dim(ds, names):
    for n in names:
        if n in ds.dims or n in ds.coords:
            return n
    raise KeyError(f"none of {names} in {list(ds.dims)}")


def merge(files_single: list[Path], files_pressure: list[Path], cfg: dict):
    import xarray as xr
    out = {}
    for f in files_single:
        with xr.open_dataset(f) as ds:
            for short in cfg["single"]["variables"]:
                if short in ds:
                    tdim = _dim(ds, TIME_DIMS)
                    out[short] = ds[short].rename({tdim: "time"}).load()
    for f in files_pressure:
        with xr.open_dataset(f) as ds:
            tdim, ldim = _dim(ds, TIME_DIMS), _dim(ds, LEVEL_DIMS)
            for short in cfg["pressure"]["variables"]:
                if short not in ds:
                    continue
                for lev in cfg["pressure"]["levels"]:
                    out[f"{short}{lev}"] = ds[short].sel({ldim: lev}).rename({tdim: "time"}).drop_vars(ldim).load()
    missing = [v for v in ERA5_VARS if v not in out]
    if missing:
        raise RuntimeError(f"ERA5 files lack {missing}")
    ds = xr.Dataset({v: out[v].astype(np.float32) for v in ERA5_VARS})
    ds = ds.rename({"latitude": "lat", "longitude": "lon"})
    ds = ds.drop_vars([c for c in ("number", "expver") if c in ds.coords or c in ds])
    if ds["lat"].values[0] < ds["lat"].values[-1]:
        ds = ds.isel(lat=slice(None, None, -1))     # north -> south, like the Meteosat grid
    ds.attrs = {"source": "ERA5 hourly reanalysis (Copernicus CDS), 0.25 deg",
                "note": "use the last hour <= t0 (ctc.data.env.era5_hour_for); regrid to 0.1 deg on load"}
    return ds


def do_month(cfg: dict, a: dt.date, b: dt.date, raw: Path, zarr_dir: Path) -> str:
    import xarray as xr
    out = zarr_dir / f"{a:%Y-%m}.zarr"
    n_exp = 24 * ((b - a).days + 1)
    if out.exists():
        with xr.open_zarr(out, consolidated=True) as old:
            t = old["time"].values
            covers = len(t) >= n_exp and t[0] <= np.datetime64(a) and t[-1] >= np.datetime64(b)
        if covers:
            return f"{out.name}: exists, skipped"
        shutil.rmtree(out)                      # e.g. a pilot-week store; replaced by the full period
    with ThreadPoolExecutor(2) as pool:          # both requests wait in the CDS queue together
        fs = pool.submit(retrieve, cfg, "single", a, b, raw)
        fp = pool.submit(retrieve, cfg, "pressure", a, b, raw)
        single, pressure = fs.result(), fp.result()
    ds = merge(single, pressure, cfg)
    if ds.sizes["time"] != n_exp:
        raise RuntimeError(f"{out.name}: {ds.sizes['time']} hours, expected {n_exp}")
    zarr_dir.mkdir(parents=True, exist_ok=True)
    tmp = zarr_dir / f"{out.name}.part"
    shutil.rmtree(tmp, ignore_errors=True)
    enc = {v: {"chunks": (24, ds.sizes["lat"], ds.sizes["lon"])} for v in ERA5_VARS}
    ds.to_zarr(tmp, mode="w", encoding=enc, consolidated=True, zarr_format=2)
    tmp.rename(out)
    for f in raw.glob(f"{a:%Y-%m}_*"):
        shutil.rmtree(f, ignore_errors=True) if f.is_dir() else f.unlink()
    rng = {v: (round(float(ds[v].min()), 1), round(float(ds[v].max()), 1)) for v in ("cape", "tcwv", "u850")}
    return f"{out.name}: {ds.sizes['time']} hours, {ds.sizes['lat']}x{ds.sizes['lon']}, ranges {rng}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--start")
    ap.add_argument("--end", help="inclusive day")
    ap.add_argument("--all", action="store_true", help="every split/case period from meteosat_iodc.yaml")
    ap.add_argument("--workers", type=int, default=3, help="months queued at CDS at the same time")
    args = ap.parse_args()
    mcfg = load_yaml(REPO_ROOT / "configs/data/meteosat_iodc.yaml")
    cfg = load_yaml(REPO_ROOT / "configs/data/env.yaml")["era5"]
    if args.all:
        periods = download_periods(mcfg)
    elif args.start and args.end:
        a, b = dt.date.fromisoformat(args.start), dt.date.fromisoformat(args.end)
        periods = download_periods({"splits": {"x": {"ranges": [[a, b]]}}})
    else:
        ap.error("give --start and --end, or --all")
    raw, zarr_dir = REPO_ROOT / cfg["paths"]["raw"], REPO_ROOT / cfg["paths"]["zarr"]
    failed = 0
    with ThreadPoolExecutor(args.workers) as pool:
        futs = {pool.submit(do_month, cfg, a, b, raw, zarr_dir): (a, b) for a, b in periods}
        for f in as_completed(futs):
            try:
                print(f.result(), flush=True)
            except Exception as e:  # noqa: BLE001
                failed += 1
                print(f"{futs[f][0]:%Y-%m}: FAILED {type(e).__name__}: {str(e)[:300]}", flush=True)
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
