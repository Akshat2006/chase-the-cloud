"""GPM IMERG V07 half-hourly precipitation -> monthly zarr on the Meteosat 0.1 deg grid.

Each half-hour file is fetched as an OPeNDAP subset of just the domain (~56 KB instead of the 7.6 MB
global HDF5). Days are appended to data/zarr/imerg/YYYY-MM.zarr in order, so a re-run resumes after the
last complete day. Slots missing from NASA's catalogue are stored as NaN with valid=False; a download
that keeps failing stops the run (re-run to retry), so stores never contain silent gaps.

  python scripts/download_imerg.py --start 2025-07-01 --end 2025-07-07
  python scripts/download_imerg.py --all            # every split / case period in meteosat_iodc.yaml

Needs a NASA Earthdata login in ~/.netrc (Windows: %USERPROFILE%\\_netrc) with the
"NASA GESDISC DATA ARCHIVE" application approved.
"""
from __future__ import annotations

import argparse
import datetime as dt
import io
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from ctc.data import meteosat as ms  # noqa: E402
from ctc.data import rain  # noqa: E402
from ctc.data.splits import download_periods  # noqa: E402
from ctc.utils.repro import REPO_ROOT, load_yaml  # noqa: E402

SLOTS_PER_DAY = 48
_local = threading.local()


def session():
    import earthaccess
    if not hasattr(_local, "s"):
        _local.s = earthaccess.get_requests_https_session()
    return _local.s


def granules(cfg: dict, day0: dt.date, day1: dt.date) -> dict[dt.datetime, str]:
    """{half-hour start: granule file name} from NASA's catalogue for [day0, day1]."""
    import earthaccess
    res = earthaccess.search_data(short_name=cfg["short_name"], version=cfg["version"],
                                  temporal=(f"{day0}T00:00:00", f"{day1}T23:59:59"))
    out = {}
    for g in res:
        name = g["umm"]["GranuleUR"].split(":")[-1]
        t = rain.time_of_granule(name)
        if day0 <= t.date() <= day1:
            out[t] = name
    return out


def fetch_one(cfg: dict, grid: ms.Grid, t: dt.datetime, name: str) -> np.ndarray:
    import h5py
    url = cfg["opendap"].format(year=t.year, doy=t.timetuple().tm_yday, name=name)
    url += "?" + rain.opendap_constraint(grid, cfg["variable"])
    last = None
    for attempt in range(cfg["max_retries"]):
        try:
            r = session().get(url, timeout=120)
            if r.status_code in (401, 403):
                raise PermissionError(f"Earthdata refused {name} ({r.status_code}): check ~/_netrc and that "
                                      "'NASA GESDISC DATA ARCHIVE' is approved")
            r.raise_for_status()
            with h5py.File(io.BytesIO(r.content), "r") as f:
                rain.check_coords(f["lon"][:], f["lat"][:], grid)
                return rain.to_grid(f[cfg["variable"]][...])
        except PermissionError:
            raise
        except Exception as e:  # noqa: BLE001  (network, 5xx, truncated reply)
            last = e
            time.sleep(min(60, 2 ** attempt * 3))
    raise RuntimeError(f"{name}: failed after {cfg['max_retries']} tries: {last}")


def existing_times(path: Path) -> set:
    if not path.exists():
        return set()
    import xarray as xr
    with xr.open_zarr(path, consolidated=True) as ds:
        return set(ds["time"].values.astype("datetime64[m]").tolist())


def write_day(path: Path, day: dt.date, frames: np.ndarray, valid: np.ndarray, grid: ms.Grid, cfg: dict):
    import xarray as xr
    times = [dt.datetime.combine(day, dt.time()) + dt.timedelta(minutes=30 * i) for i in range(SLOTS_PER_DAY)]
    ds = xr.Dataset(
        {"precipitation": (("time", "y", "x"), frames), "valid": (("time",), valid)},
        coords={"time": np.array(times, dtype="datetime64[ns]"), "lat": ("y", grid.lats), "lon": ("x", grid.lons)},
        attrs={"source": f"{cfg['short_name']} V{cfg['version']} (NASA GES DISC, OPeNDAP subset)",
               "units": "mm/h", "note": "time = start of the half hour; row 0 = north; NaN where valid=False"},
    )
    if path.exists():
        ds.drop_vars(["lat", "lon"]).to_zarr(path, append_dim="time", consolidated=True, zarr_format=2)
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        enc = {"precipitation": {"dtype": "float32", "chunks": (SLOTS_PER_DAY, grid.ny, grid.nx)}}
        ds.to_zarr(path, mode="w", encoding=enc, consolidated=True, zarr_format=2)


def download_period(cfg: dict, grid: ms.Grid, day0: dt.date, day1: dt.date, zarr_dir: Path, workers: int):
    path = zarr_dir / f"{day0:%Y-%m}.zarr"
    have = existing_times(path)
    days = [day0 + dt.timedelta(days=i) for i in range((day1 - day0).days + 1)]
    todo = [d for d in days if np.datetime64(dt.datetime.combine(d, dt.time(23, 30)), "m").tolist() not in have]
    if have and todo and np.datetime64(todo[0], "D") <= max(np.datetime64(t, "D") for t in have):
        raise RuntimeError(f"{path.name}: existing store does not end on a whole day before {todo[0]}; "
                           "delete it and re-run")
    if not todo:
        print(f"{path.name}: {day0}..{day1} already complete")
        return
    cat = granules(cfg, todo[0], todo[-1])
    print(f"{path.name}: {len(todo)} days to fetch, {len(cat)} granules in the catalogue", flush=True)
    t_start = time.time()
    n_missing = 0
    with ThreadPoolExecutor(workers) as pool:
        for k, d in enumerate(todo):
            slots = [dt.datetime.combine(d, dt.time()) + dt.timedelta(minutes=30 * i) for i in range(SLOTS_PER_DAY)]
            frames = np.full((SLOTS_PER_DAY, grid.ny, grid.nx), np.nan, np.float32)
            valid = np.zeros(SLOTS_PER_DAY, bool)
            futs = {i: pool.submit(fetch_one, cfg, grid, t, cat[t]) for i, t in enumerate(slots) if t in cat}
            for i, f in futs.items():
                frames[i] = f.result()
                valid[i] = np.isfinite(frames[i]).mean() > 0.98
            n_missing += SLOTS_PER_DAY - len(futs)
            write_day(path, d, frames, valid, grid, cfg)
            rate = (time.time() - t_start) / (k + 1)
            print(f"  {d} done ({len(futs)}/48 granules) {rate:.0f} s/day, about "
                  f"{rate * (len(todo) - k - 1) / 60:.0f} min left", flush=True)
    print(f"{path.name}: finished, {n_missing} half-hours not in the catalogue", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--start")
    ap.add_argument("--end", help="inclusive day")
    ap.add_argument("--all", action="store_true", help="every split/case period from meteosat_iodc.yaml")
    ap.add_argument("--workers", type=int, default=None)
    args = ap.parse_args()
    import earthaccess

    mcfg = load_yaml(REPO_ROOT / "configs/data/meteosat_iodc.yaml")
    cfg = load_yaml(REPO_ROOT / "configs/data/env.yaml")["imerg"]
    grid = ms.grid_from_cfg(mcfg)
    if args.all:
        periods = download_periods(mcfg)
    elif args.start and args.end:
        a, b = dt.date.fromisoformat(args.start), dt.date.fromisoformat(args.end)
        periods = [p for p in download_periods({"splits": {"x": {"ranges": [[a, b]]}}})]
    else:
        ap.error("give --start and --end, or --all")
    if not earthaccess.login(strategy="netrc").authenticated:
        sys.exit("Earthdata login failed: check ~/.netrc (Windows: %USERPROFILE%\\_netrc)")
    for a, b in periods:
        download_period(cfg, grid, a, b, REPO_ROOT / cfg["paths"]["zarr"], args.workers or cfg["workers"])


if __name__ == "__main__":
    main()
