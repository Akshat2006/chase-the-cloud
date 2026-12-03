"""Watch the Kaggle download notebook and fetch each finished month's zarr into data/zarr/meteosat_iodc/.

Kaggle only hands Secrets (EUMETSAT_KEY / EUMETSAT_SECRET / GITHUB_TOKEN) to runs started from the web UI;
a version pushed through the API fails with HTTP 400 when reading them (seen 2026-11-21). So the user
starts each month in the browser (set the dates in cell 1, Save Version -> Save & Run All), and this script:
waits for the run to finish, downloads its output, moves the zarr into place, checks it, logs a summary
line to results/logs/kaggle/months.jsonl, and goes back to waiting for the next run.

  python scripts/kaggle_months.py --kernel <user>/<notebook>                 # watch until --max-runs
  python scripts/kaggle_months.py --kernel <user>/<notebook> --status        # which periods are done

Needs the Kaggle CLI and KAGGLE_API_TOKEN (or ~/.kaggle/kaggle.json). Never writes credentials anywhere.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
ZARR_DIR = REPO / "data/zarr/meteosat_iodc"
LOG_DIR = REPO / "results/logs/kaggle"

# (label, first day, last day inclusive) in the suggested order: Train, Val, Test, Michaung case.
# Wayanad (29-31 Jul 2024) is inside 2024-07.
PERIODS = [
    ("2022-07", "2022-07-01", "2022-07-31"), ("2022-08", "2022-08-01", "2022-08-31"),
    ("2022-09", "2022-09-01", "2022-09-30"),
    ("2023-06", "2023-06-01", "2023-06-30"), ("2023-07", "2023-07-01", "2023-07-31"),
    ("2023-08", "2023-08-01", "2023-08-31"), ("2023-09", "2023-09-01", "2023-09-30"),
    ("2024-06", "2024-06-01", "2024-06-30"), ("2024-07", "2024-07-01", "2024-07-31"),
    ("2024-08", "2024-08-01", "2024-08-31"), ("2024-09", "2024-09-01", "2024-09-30"),
    ("2025-06", "2025-06-01", "2025-06-30"), ("2025-07", "2025-07-01", "2025-07-31"),
    ("2025-08", "2025-08-01", "2025-08-31"), ("2025-09", "2025-09-01", "2025-09-30"),
    ("2023-12", "2023-12-02", "2023-12-05"),   # Michaung case study
]
PERIOD_OF = {p[0]: p for p in PERIODS}


def kaggle(*args: str) -> str:
    exe = shutil.which("kaggle") or str(Path(sys.executable).parent / "Scripts" / "kaggle.exe")
    p = subprocess.run([exe, *args], capture_output=True, text=True)
    if p.returncode != 0:
        raise RuntimeError(f"kaggle {' '.join(args[:2])} failed: {(p.stdout + p.stderr)[-1500:]}")
    return p.stdout + p.stderr


def status(kernel: str) -> str:
    try:
        out = kaggle("kernels", "status", kernel)
    except RuntimeError as e:                # transient API error
        print("  status error:", str(e)[:200], flush=True)
        return "?"
    m = re.search(r"(QUEUED|RUNNING|COMPLETE|ERROR|CANCEL\w*)", out.upper())
    return m.group(1) if m else "?"


def n_slots(start: str, end: str) -> int:
    return 96 * ((dt.date.fromisoformat(end) - dt.date.fromisoformat(start)).days + 1)


def check(path: Path) -> dict:
    import xarray as xr
    label = path.name.removesuffix(".zarr")
    ds = xr.open_zarr(path, consolidated=True)
    res = {"store": path.name, "slots": int(ds.sizes["time"]), "valid": int(ds["valid"].values.sum()),
           "size_gb": round(sum(f.stat().st_size for f in path.rglob("*") if f.is_file()) / 1e9, 2)}
    if label in PERIOD_OF:
        _, s, e = PERIOD_OF[label]
        res["expected"] = n_slots(s, e)
        res["complete"] = res["slots"] == res["expected"] and res["valid"] > 0
    t = ds["time"].values
    res["first"], res["last"] = str(np.datetime_as_string(t[0], "m")), str(np.datetime_as_string(t[-1], "m"))
    return res


def part_name(path: Path) -> str:
    """YYYY-MM.zarr when the store spans the whole month, else YYYY-MM_DD-DD.zarr (first-last day)."""
    import calendar
    import xarray as xr
    with xr.open_zarr(path, consolidated=True) as ds:
        t = ds["time"].values.astype("datetime64[m]").astype(dt.datetime)
    a, b = t[0], t[-1]
    full = a.day == 1 and a.hour == 0 and b.day == calendar.monthrange(b.year, b.month)[1] and b.hour == 23
    return f"{a:%Y-%m}.zarr" if full else f"{a:%Y-%m}_{a.day:02d}-{b.day:02d}.zarr"


def month_valid_slots(label: str) -> tuple[int, float, list[str]]:
    """Distinct valid slots of a month over all its stores (whole month and parts), total GB, store names."""
    import xarray as xr
    ok, gb, names = set(), 0.0, []
    for p in sorted(ZARR_DIR.glob(f"{label}*.zarr")):
        with xr.open_zarr(p, consolidated=True) as ds:
            ok |= set(ds["time"].values[ds["valid"].values].tolist())
        gb += sum(f.stat().st_size for f in p.rglob("*") if f.is_file()) / 1e9
        names.append(p.name)
    return len(ok), gb, names


def fetch(kernel: str) -> list[dict]:
    """Download the latest version's output; move every zarr in it into ZARR_DIR; save the run log."""
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    ZARR_DIR.mkdir(parents=True, exist_ok=True)
    stamp = f"{dt.datetime.now():%Y%m%d-%H%M}"
    results = []
    with tempfile.TemporaryDirectory() as d:
        kaggle("kernels", "output", kernel, "-p", d)
        for log in Path(d).glob("*.log"):
            shutil.copy(log, LOG_DIR / f"run_{stamp}.log")
        for z in Path(d).rglob("*.zarr"):
            if not z.is_dir() or z.parent.name != "meteosat_iodc":
                continue
            new = check(z)
            if not new["valid"]:                 # failed run: never replace a good local month with it
                print(f"  {z.name}: 0 valid frames in this run's output - not installed", flush=True)
                results.append(new | {"fetched": stamp, "installed": False})
                continue
            dest = ZARR_DIR / part_name(z)       # a half-month run becomes e.g. 2023-07_17-31.zarr
            z = z.rename(z.with_name(dest.name)) if dest.name != z.name else z
            tmp = ZARR_DIR / f"{z.name}.part"
            shutil.rmtree(tmp, ignore_errors=True)
            shutil.move(str(z), tmp)
            shutil.rmtree(dest, ignore_errors=True)
            tmp.rename(dest)
            res = check(dest) | {"fetched": stamp}
            results.append(res)
            with (LOG_DIR / "months.jsonl").open("a", encoding="utf-8") as f:
                f.write(json.dumps(res) + "\n")
    if not results:
        print(f"  no zarr in the output; run log saved as {LOG_DIR / f'run_{stamp}.log'}", flush=True)
    return results


def print_status():
    for label, s, e in PERIODS:
        n_ok, gb, names = month_valid_slots(label)
        if not names:
            print(f"{label}  {s}..{e}  not yet")
            continue
        print(f"{label}  {s}..{e}  {n_ok}/{n_slots(s, e)} slots valid, {gb:.2f} GB  ({', '.join(names)})")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kernel", required=True, help="<user>/<notebook slug>")
    ap.add_argument("--status", action="store_true", help="list which periods are done, then exit")
    ap.add_argument("--max-runs", type=int, default=20, help="stop after fetching this many finished runs")
    ap.add_argument("--max-hours", type=float, default=96, help="stop watching after this long")
    ap.add_argument("--poll", type=int, default=300, help="seconds between status checks")
    args = ap.parse_args()
    if args.status:
        print_status()
        return

    t0 = time.time()
    runs = 0
    active = status(args.kernel) in ("QUEUED", "RUNNING")
    print(f"watching {args.kernel} from {dt.datetime.now():%Y-%m-%d %H:%M} "
          f"({'a run is active' if active else 'idle; waiting for a run'})", flush=True)
    while runs < args.max_runs and time.time() - t0 < args.max_hours * 3600:
        s = status(args.kernel)
        if s in ("QUEUED", "RUNNING"):
            if not active:
                print(f"{dt.datetime.now():%H:%M} run started ({s})", flush=True)
            active = True
        elif active and s in ("COMPLETE", "ERROR") or (active and s.startswith("CANCEL")):
            active = False
            runs += 1
            print(f"{dt.datetime.now():%H:%M} run finished: {s}", flush=True)
            try:
                for r in fetch(args.kernel):
                    print("  " + json.dumps(r), flush=True)
            except RuntimeError as e:
                print("  fetch failed:", str(e)[:300], flush=True)
        time.sleep(args.poll)
    print("watch ended", flush=True)


if __name__ == "__main__":
    main()
