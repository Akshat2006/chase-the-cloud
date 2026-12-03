"""Watch the Kaggle download notebook and fetch each finished month's zarr into data/zarr/meteosat_iodc/.

Kaggle only hands Secrets (EUMETSAT_KEY / EUMETSAT_SECRET / GITHUB_TOKEN) to runs started from the web UI;
a version pushed through the API fails with HTTP 400 when reading them (seen 2026-11-21). So the user
starts each month in the browser (set the dates in cell 1, Save Version -> Save & Run All), and this script:
waits for the run to finish, downloads its output, moves the zarr into place, checks it, logs a summary
line to results/logs/kaggle/months.jsonl, and goes back to waiting for the next run.

  python scripts/kaggle_months.py --sync     # fetch finished runs of both lanes, re-plan, push the to-do file
  python scripts/kaggle_months.py --status   # which periods are done
  python scripts/kaggle_months.py --kernel <user>/<notebook>                 # (older) watch one notebook

Since 2026-12-03 the notebooks (kaggle/ctc_download_lane{0,1}.ipynb) take their dates from
configs/data/kaggle_todo.yaml via scripts/kaggle_run.py, so nobody edits dates by hand.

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

# Lean plan (agreed 2026-12-03): train Jul 2022/2023/2024, val = the 1-7 Jul 2025 pilot week, test = one week
# of Aug 2025. These are what --sync plans downloads for, in this order.
TARGETS = [("2022-07-01", "2022-07-31"), ("2023-07-01", "2023-07-31"), ("2024-07-01", "2024-07-31"),
           ("2025-07-01", "2025-07-07"), ("2025-08-02", "2025-08-08")]
KERNELS = {0: "akshat05072006/notebookd7e61ec204", 1: "akshat05072006/notebookcd47daff48"}   # lane -> notebook
TODO = REPO / "configs/data/kaggle_todo.yaml"
AVAIL_DIR = REPO / "data/meta/eumetsat_available"      # cached public catalogue (slot lists), git-ignored
MAX_CHUNK_DAYS = 15                                     # ~1440 scans: fits Kaggle's 12 h even when EUMETSAT is slow
MIN_MISSING_PER_DAY = 4                                 # re-download a day only if >= 1 h of it is missing


def kaggle(*args: str) -> str:
    exe = shutil.which("kaggle") or str(Path(sys.executable).parent / "Scripts" / "kaggle.exe")
    # utf-8 + replace: the CLI's progress bars are not decodable in the Windows code page
    p = subprocess.run([exe, *args], capture_output=True, text=True, encoding="utf-8", errors="replace")
    out = (p.stdout or "") + (p.stderr or "")
    if p.returncode != 0:
        raise RuntimeError(f"kaggle {' '.join(args[:2])} failed: {out[-1500:]}")
    return out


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


def available_slots(start: str, end: str) -> set:
    """Slots EUMETSAT actually has for [start, end] (public OpenSearch, cached per period)."""
    AVAIL_DIR.mkdir(parents=True, exist_ok=True)
    cache = AVAIL_DIR / f"{start}_{end}.json"
    if cache.exists():
        return {np.datetime64(s) for s in json.loads(cache.read_text())}
    sys.path.insert(0, str(REPO / "src"))
    sys.path.insert(0, str(REPO / "scripts"))
    import download_meteosat as dm
    from ctc.data import meteosat as ms
    a = dt.datetime.fromisoformat(start)
    b = dt.datetime.fromisoformat(end) + dt.timedelta(days=1)
    slots, day = set(), a
    while day < b:
        nxt = min(day + dt.timedelta(days=2), b)
        slots |= {ms.slot_of(p["start"]) for p in dm.search("EO:EUM:DAT:MSG:HRSEVIRI-IODC", day, nxt)}
        day = nxt
    slots = {s for s in slots if a <= s < b}
    cache.write_text(json.dumps(sorted(s.isoformat() for s in slots)))
    return {np.datetime64(s) for s in slots}


def valid_slots(start: str, end: str) -> set:
    label = start[:7]
    ok = set()
    import xarray as xr
    for p in sorted(ZARR_DIR.glob(f"{label}*.zarr")):
        with xr.open_zarr(p, consolidated=True) as ds:
            ok |= set(ds["time"].values[ds["valid"].values].astype("datetime64[s]").tolist())
    return {np.datetime64(t) for t in ok}


def plan() -> list[tuple[str, str, int]]:
    """Chunks (first day, last day, missing slots) still to download, in TARGETS order.
    A day is to-do when >= MIN_MISSING_PER_DAY slots EUMETSAT has are not valid locally; consecutive to-do
    days of one target form chunks of at most MAX_CHUNK_DAYS."""
    chunks = []
    for s, e in TARGETS:
        avail = {t.astype("datetime64[s]") for t in available_slots(s, e)}
        have = {t.astype("datetime64[s]") for t in valid_slots(s, e)}
        miss = avail - have
        per_day: dict[dt.date, int] = {}
        for t in miss:
            d = t.astype(dt.datetime).date()
            per_day[d] = per_day.get(d, 0) + 1
        days = sorted(d for d, n in per_day.items() if n >= MIN_MISSING_PER_DAY)
        runs: list[list[dt.date]] = []
        for d in days:                                   # consecutive to-do days
            if runs and (d - runs[-1][-1]).days == 1:
                runs[-1].append(d)
            else:
                runs.append([d])
        for run in runs:                                 # split evenly: 16 days -> 8 + 8, not 15 + 1
            n = -(-len(run) // MAX_CHUNK_DAYS)
            size = -(-len(run) // n)
            for i in range(0, len(run), size):
                part = run[i:i + size]
                chunks.append((part[0].isoformat(), part[-1].isoformat(), sum(per_day[x] for x in part)))
    return chunks


def _overlaps(c, rng) -> bool:
    return bool(rng) and not (c[1] < str(rng[0]) or c[0] > str(rng[1]))


def write_todo(chunks: list[tuple[str, str, int]], running: dict[int, bool]) -> dict:
    """Give each idle lane the next chunk that no running lane is already working on."""
    old = load_todo()
    busy = [old["lanes"][ln] for ln, r in running.items() if r and old["lanes"].get(ln)]
    free = [c for c in chunks if not any(_overlaps(c, b) for b in busy)]     # never give a lane days in progress
    lanes = {}
    for ln in sorted(KERNELS):
        if running.get(ln):
            lanes[ln] = old["lanes"].get(ln)            # keep what it is working on
        else:
            c = free.pop(0) if free else None
            lanes[ln] = [c[0], c[1]] if c else None
    todo = {"written": f"{dt.datetime.now():%Y-%m-%d %H:%M}", "lanes": lanes,
            "remaining": [list(c) for c in chunks]}
    lines = ["# Written by scripts/kaggle_months.py --sync; read by scripts/kaggle_run.py on Kaggle.",
             "# lanes: notebook lane -> [first day, last day] to download next (null = nothing to do).",
             f"written: '{todo['written']}'", "lanes:"]
    lines += [f"  {ln}: {json.dumps(v)}" for ln, v in lanes.items()]
    lines += ["remaining:  # [first day, last day, missing slots] still to download"]
    lines += [f"  - {json.dumps(list(c))}" for c in chunks]
    TODO.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return todo


def load_todo() -> dict:
    if not TODO.exists():
        return {"lanes": {}}
    import yaml
    d = yaml.safe_load(TODO.read_text(encoding="utf-8")) or {}
    d["lanes"] = {int(k): v for k, v in (d.get("lanes") or {}).items()}
    return d


def last_run_times() -> dict[str, str]:
    out = kaggle("kernels", "list", "--mine", "--sort-by", "dateRun", "--page-size", "20")
    return {m.group(1): m.group(2) for m in re.finditer(r"^(\S+/\S+)\s+.*?(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d)",
                                                         out, re.M)}


def sync(push: bool = True) -> None:
    """Fetch every finished, not-yet-fetched run; re-plan; rewrite (and push) the to-do file."""
    seen_f = LOG_DIR / "fetched_runs.json"
    seen = json.loads(seen_f.read_text()) if seen_f.exists() else {}
    runs = last_run_times()
    running = {}
    for ln, k in KERNELS.items():
        s = status(k)
        running[ln] = s in ("QUEUED", "RUNNING")
        print(f"lane {ln} {k.split('/')[1]}: {s}", flush=True)
        if not running[ln] and runs.get(k) and seen.get(k) != runs[k]:
            for r in fetch(k):
                print("  " + json.dumps(r), flush=True)
            seen[k] = runs[k]
            seen_f.write_text(json.dumps(seen, indent=1))
    chunks = plan()
    todo = write_todo(chunks, running)
    print("\nstill to download:", *(f"  {a} .. {b}  ({n} scans)" for a, b, n in chunks) or ["  nothing"], sep="\n")
    print("next runs:", json.dumps(todo["lanes"]))
    if push:
        subprocess.run(["git", "add", str(TODO)], cwd=REPO, check=True)
        if subprocess.run(["git", "diff", "--cached", "--quiet"], cwd=REPO).returncode:
            subprocess.run(["git", "commit", "-q", "-m", f"Kaggle to-do: {json.dumps(todo['lanes'])}"], cwd=REPO,
                           check=True)
            subprocess.run(["git", "push", "-q"], cwd=REPO, check=True)
            print("to-do pushed: the notebooks pick it up on their next Save & Run All")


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
    ap.add_argument("--kernel", help="<user>/<notebook slug> (watch mode)")
    ap.add_argument("--status", action="store_true", help="list which periods are done, then exit")
    ap.add_argument("--sync", action="store_true",
                    help="fetch finished runs of both lanes, re-plan, write and push configs/data/kaggle_todo.yaml")
    ap.add_argument("--no-push", action="store_true", help="with --sync: write the to-do file but don't push")
    ap.add_argument("--max-runs", type=int, default=20, help="stop after fetching this many finished runs")
    ap.add_argument("--max-hours", type=float, default=96, help="stop watching after this long")
    ap.add_argument("--poll", type=int, default=300, help="seconds between status checks")
    args = ap.parse_args()
    if args.status:
        print_status()
        return
    if args.sync:
        sync(push=not args.no_push)
        return
    if not args.kernel:
        ap.error("give --kernel, --status or --sync")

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
