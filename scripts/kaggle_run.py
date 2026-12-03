"""Kaggle entry point: download + preprocess the chunk assigned to this notebook's lane.

The lane's chunk (first/last day) comes from configs/data/kaggle_todo.yaml, which `kaggle_months.py --sync`
rewrites (and pushes) after fetching finished runs, from what is still missing locally. So the notebook never
needs editing: Save Version -> Save & Run All picks up the next missing chunk.

  python scripts/kaggle_run.py --lane 0                         # chunk from the to-do file
  python scripts/kaggle_run.py --lane 0 --start 2023-07-01 --end 2023-07-16   # explicit override
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
from ctc.utils.repro import load_yaml  # noqa: E402

TODO = REPO / "configs/data/kaggle_todo.yaml"


def stream(cmd: list[str]) -> int:
    p = subprocess.Popen(cmd, cwd=REPO, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    for line in p.stdout:
        print(line, end="", flush=True)
    return p.wait()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--lane", type=int, required=True)
    ap.add_argument("--start")
    ap.add_argument("--end")
    args = ap.parse_args()
    if args.start and args.end:
        start, end = args.start, args.end
    else:
        todo = load_yaml(TODO)
        chunk = (todo.get("lanes") or {}).get(args.lane)
        if not chunk:
            print(f"lane {args.lane}: nothing to download (to-do written {todo.get('written')}). All done!")
            return 0
        start, end = (str(x) for x in chunk)
        print(f"lane {args.lane}: {start} .. {end}  (to-do written {todo.get('written')})", flush=True)

    rc = stream([sys.executable, "-u", "scripts/download_meteosat.py", "--start", start, "--end", end])
    print(f"download exit code: {rc}", flush=True)
    rc2 = stream([sys.executable, "-u", "scripts/preprocess.py", "--start", start, "--end", end, "--delete-interim"])
    if rc2 != 0:
        print(f"preprocess failed ({rc2}): no frames to save", flush=True)
        return 1

    import xarray as xr
    cfg = load_yaml(REPO / "configs/data/meteosat_iodc.yaml")
    out = REPO / cfg["paths"]["zarr"] / f"{start[:7]}.zarr"
    ds = xr.open_zarr(out, consolidated=True)
    v = ds["valid"].values
    t = ds["time"].values[v]
    gb = sum(f.stat().st_size for f in out.rglob("*") if f.is_file()) / 1e9
    print(f"\n=== RESULT: {out.name} {start}..{end}: {int(v.sum())}/{v.size} slots valid "
          f"({str(t[0])[:16]} .. {str(t[-1])[:16]}), {gb:.2f} GB ===")
    if rc != 0:
        print("(download stopped early; the frames above are saved and the next to-do picks up the rest)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
