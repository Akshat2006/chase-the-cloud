"""Run the monthly Meteosat download on Kaggle, one month after another, and fetch each zarr.

For each period: push kaggle/ctc_download_month.ipynb (dates filled in) as a new version of an existing
Kaggle notebook that already has internet on and the secrets GITHUB_TOKEN / EUMETSAT_KEY / EUMETSAT_SECRET
attached; wait for it to finish; download its output; move the zarr into data/zarr/meteosat_iodc/;
check it. Periods whose zarr already exists locally are skipped, so the script is safe to re-run.

  python scripts/kaggle_months.py --kernel <user>/<notebook>            # all periods below
  python scripts/kaggle_months.py --kernel <user>/<notebook> --only 2022-07

Needs the Kaggle CLI and KAGGLE_API_TOKEN (or ~/.kaggle/kaggle.json). Never writes credentials anywhere.
A failed run stops the queue (its log is saved under results/logs/kaggle/).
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

REPO = Path(__file__).resolve().parents[1]
ZARR_DIR = REPO / "data/zarr/meteosat_iodc"
LOG_DIR = REPO / "results/logs/kaggle"

# (label, first day, last day inclusive). Train, then Val, Test and the Michaung case (Wayanad is inside 2024-07).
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
TERMINAL = ("COMPLETE", "ERROR", "CANCEL")


def kaggle_exe() -> str:
    exe = shutil.which("kaggle") or str(Path(sys.executable).parent / "Scripts" / "kaggle.exe")
    return exe


def kaggle(*args: str, check=True) -> str:
    p = subprocess.run([kaggle_exe(), *args], capture_output=True, text=True)
    out = p.stdout + p.stderr
    if check and p.returncode != 0:
        raise RuntimeError(f"kaggle {args[0]} {args[1] if len(args) > 1 else ''} failed: {out[-1500:]}")
    return out


def status(kernel: str) -> str:
    out = kaggle("kernels", "status", kernel)
    m = re.search(r"(QUEUED|RUNNING|COMPLETE|ERROR|CANCEL\w*|NEW)", out.upper())
    return m.group(1) if m else out.strip()


def n_slots(start: str, end: str) -> int:
    return 96 * ((dt.date.fromisoformat(end) - dt.date.fromisoformat(start)).days + 1)


def build_notebook(start: str, end: str) -> dict:
    nb = json.loads((REPO / "kaggle/ctc_download_month.ipynb").read_text(encoding="utf-8"))
    for cell in nb["cells"]:
        src = "".join(cell["source"])
        if "MONTH_START =" in src:
            src = re.sub(r'MONTH_START = "[^"]*"', f'MONTH_START = "{start}"', src)
            src = re.sub(r'MONTH_END   = "[^"]*"', f'MONTH_END   = "{end}"', src)
            src = re.sub(r'MODE        = "[^"]*"', 'MODE        = "native"', src)
            cell["source"] = src.splitlines(True)
            return nb
    raise RuntimeError("parameter cell not found in kaggle/ctc_download_month.ipynb")


def push(kernel: str, meta: dict, start: str, end: str) -> None:
    with tempfile.TemporaryDirectory() as d:
        (Path(d) / meta["code_file"]).write_text(json.dumps(build_notebook(start, end), indent=1), encoding="utf-8")
        (Path(d) / "kernel-metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        out = kaggle("kernels", "push", "-p", d)
    print("  push:", out.strip().splitlines()[-1] if out.strip() else "(no output)", flush=True)


def wait(kernel: str, max_hours: float, poll_s: int) -> str:
    t0 = time.time()
    started = False
    while time.time() - t0 < max_hours * 3600:
        try:
            s = status(kernel)
        except RuntimeError as e:           # transient API error: keep waiting
            print("  status error:", str(e)[:200], flush=True)
            s = "?"
        if s in ("QUEUED", "RUNNING"):
            started = True
        elif started and s.startswith(TERMINAL):
            return s
        elif not started and time.time() - t0 > 900 and s.startswith(TERMINAL):
            return s                         # never saw it start: report whatever it says
        time.sleep(poll_s)
    return "TIMEOUT"


def fetch(kernel: str, label: str) -> Path:
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as d:
        kaggle("kernels", "output", kernel, "-p", d)
        for log in Path(d).glob("*.log"):
            shutil.copy(log, LOG_DIR / f"{label}.log")
        hits = list(Path(d).rglob(f"{label}.zarr"))
        if not hits:
            raise RuntimeError(f"{label}.zarr not in the notebook output (log: {LOG_DIR / (label + '.log')})")
        ZARR_DIR.mkdir(parents=True, exist_ok=True)
        dest = ZARR_DIR / f"{label}.zarr"
        tmp = ZARR_DIR / f"{label}.zarr.part"
        shutil.rmtree(tmp, ignore_errors=True)
        shutil.move(str(hits[0]), tmp)
        shutil.rmtree(dest, ignore_errors=True)
        tmp.rename(dest)
    return dest


def check(path: Path, start: str, end: str) -> dict:
    import xarray as xr
    ds = xr.open_zarr(path, consolidated=True)
    v = ds["valid"].values
    t0 = dt.datetime.fromisoformat(start)
    t1 = dt.datetime.fromisoformat(end) + dt.timedelta(days=1)
    tt = ds["time"].values
    in_rng = (tt >= __import__("numpy").datetime64(t0)) & (tt < __import__("numpy").datetime64(t1))
    return {"store": path.name, "slots": int(ds.sizes["time"]), "expected": n_slots(start, end),
            "valid": int(v[in_rng].sum()),
            "size_gb": round(sum(f.stat().st_size for f in path.rglob("*") if f.is_file()) / 1e9, 2)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kernel", required=True, help="<user>/<notebook slug> with internet + secrets attached")
    ap.add_argument("--only", nargs="*", help="labels to run, e.g. 2022-07 2022-08 (default: all)")
    ap.add_argument("--max-hours", type=float, default=12.5, help="give up waiting on one run after this")
    ap.add_argument("--poll", type=int, default=300, help="seconds between status checks")
    args = ap.parse_args()

    with tempfile.TemporaryDirectory() as d:
        kaggle("kernels", "pull", args.kernel, "-p", d, "-m")
        meta = json.loads((Path(d) / "kernel-metadata.json").read_text(encoding="utf-8"))
    if not meta.get("enable_internet"):
        sys.exit("the notebook has internet off; turn it on in Kaggle first")
    meta = {k: meta[k] for k in ("id", "title", "code_file", "language", "kernel_type", "is_private",
                                 "enable_gpu", "enable_tpu", "enable_internet", "dataset_sources",
                                 "kernel_sources", "competition_sources", "model_sources", "docker_image")
            if k in meta}
    meta["enable_gpu"] = False

    LOG_DIR.mkdir(parents=True, exist_ok=True)
    summary_file = LOG_DIR / "months.jsonl"
    todo = [p for p in PERIODS if not args.only or p[0] in args.only]
    for label, start, end in todo:
        local = ZARR_DIR / f"{label}.zarr"
        if local.exists() and check(local, start, end)["slots"] == n_slots(start, end):
            print(f"{label}: complete zarr already here, skipping", flush=True)
            continue                         # (the 672-slot pilot 2025-07.zarr is replaced by the full month)
        s = status(args.kernel)
        if s in ("QUEUED", "RUNNING"):
            print(f"{label}: another run of the notebook is active; waiting for it first", flush=True)
            wait(args.kernel, args.max_hours, args.poll)
        print(f"{label}: pushing {start}..{end} ({n_slots(start, end)} slots) at {dt.datetime.now():%H:%M}",
              flush=True)
        push(args.kernel, meta, start, end)
        s = wait(args.kernel, args.max_hours, args.poll)
        print(f"{label}: run finished with {s} at {dt.datetime.now():%H:%M}", flush=True)
        if s != "COMPLETE":
            try:
                fetch(args.kernel, label)
            except Exception as e:  # noqa: BLE001
                print("  (no zarr)", e, flush=True)
            sys.exit(f"{label}: stopping the queue; see {LOG_DIR / (label + '.log')}")
        res = check(fetch(args.kernel, label), start, end)
        res |= {"label": label, "start": start, "end": end, "finished": f"{dt.datetime.now():%Y-%m-%d %H:%M}"}
        print(f"{label}: {json.dumps(res)}", flush=True)
        with summary_file.open("a", encoding="utf-8") as f:
            f.write(json.dumps(res) + "\n")


if __name__ == "__main__":
    main()
