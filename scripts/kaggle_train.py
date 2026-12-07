"""Kaggle entry point for training: find the data, train the job in configs/train/kaggle_job.yaml, then score
the best checkpoint against the baselines on Val with the shared harness.

  python scripts/kaggle_train.py                 # job from configs/train/kaggle_job.yaml
  python scripts/kaggle_train.py --config configs/train/unet_b2.yaml

Data: the private Kaggle dataset attached to the notebook (under /kaggle/input). Zarr folders are used in
place; .tar archives of them (how they are uploaded) are unpacked once to /kaggle/temp/zarr.
Outputs (kept as the notebook's output): /kaggle/working/checkpoints/<name>/{last,best}.pt and
/kaggle/working/chase-the-cloud/results/*. A later run resumes from last.pt if the previous output is
attached as an input (checkpoints are looked up there too).
"""
from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import tarfile
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
from ctc.utils.repro import load_yaml  # noqa: E402

INPUT = Path("/kaggle/input")
WORK = Path("/kaggle/working")
TEMP = Path("/kaggle/temp") if Path("/kaggle/temp").exists() else Path("/tmp")


def find_zarr_dir() -> Path:
    """Gather every zarr store under /kaggle/input into one folder (symlinks; /kaggle/input is read-only).
    Kaggle unpacks uploaded .tar files itself, giving <name>.zarr/<name>.zarr/...; .tar files it left packed
    are unpacked here. If two stores share a name, the first found wins."""
    out = TEMP / "zarr"
    out.mkdir(parents=True, exist_ok=True)
    tars, zarrs = [], []
    for root, dirs, files in os.walk(INPUT, followlinks=True):     # input mounts may be symlinks
        r = Path(root)
        tars += [r / f for f in files if f.endswith(".zarr.tar")]
        if r.name.endswith(".zarr") and ".zmetadata" in files:
            zarrs.append(r)
            dirs.clear()                                          # don't walk the chunk folders
    for t in sorted(tars):
        if not (out / t.name.removesuffix(".tar")).exists():
            with tarfile.open(t) as tf:
                tf.extractall(out, filter="data")
            print("unpacked", t.name, flush=True)
    for p in sorted(zarrs):
        if not (out / p.name).exists():
            try:
                (out / p.name).symlink_to(p, target_is_directory=True)
            except OSError:                       # Windows without symlink rights: copy instead
                shutil.copytree(p, out / p.name)
    stores = sorted(q.name for q in out.glob("*.zarr"))
    if not stores:
        seen = sorted(str(p) for p in INPUT.glob("*/*"))[:20] if INPUT.exists() else []
        raise SystemExit(f"no *.zarr stores (or *.zarr.tar) found under {INPUT}; it contains {seen or 'nothing'}. "
                         "Attach the private dataset ctc-meteosat-zarr: notebook editor -> Add Input.")
    print("stores:", ", ".join(stores), flush=True)
    return out


def previous_checkpoint(name: str, out: Path) -> None:
    """Copy last.pt from an attached previous run's output so training resumes instead of restarting."""
    if (out / "last.pt").exists():
        return
    found = [Path(r) / "last.pt" for r, d, f in os.walk(INPUT, followlinks=True)
             if "last.pt" in f and Path(r).name == name and Path(r).parent.name == "checkpoints"]
    for p in found:
        out.mkdir(parents=True, exist_ok=True)
        shutil.copy(p, out / "last.pt")
        if (p.parent / "best.pt").exists():
            shutil.copy(p.parent / "best.pt", out / "best.pt")
        print(f"resuming from attached {p}", flush=True)
        return


def find_input_file(rel: str) -> Path:
    """A file attached as input (e.g. a previous run's checkpoints/unet_b2/best.pt), symlinks followed."""
    parts = Path(rel).parts
    walk = list(os.walk(INPUT, followlinks=True))
    for r, _, files in walk:
        if parts[-1] in files and Path(r).parts[-(len(parts) - 1):] == parts[:-1]:
            return Path(r) / parts[-1]
    for r, _, files in walk:            # dataset mounted without the top folder: .../unet_b2/best.pt
        if parts[-1] in files and Path(r).name == parts[-2]:
            return Path(r) / parts[-1]
    raise SystemExit(f"{rel} not found under {INPUT}: attach the notebook output that holds it (Add Input)")


def stream(cmd: list[str]) -> int:
    env = os.environ | {"PYTHONPATH": str(REPO / "src")}
    p = subprocess.Popen(cmd, cwd=REPO, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    for line in p.stdout:
        print(line, end="", flush=True)
    return p.wait()


def job_list(job: dict, config: str | None) -> list[dict]:
    """configs/train/kaggle_job.yaml holds one job (config + extra_args) or several under `jobs:`, run in order."""
    if config:
        return [{"config": config, "extra_args": []}]
    return job["jobs"] if "jobs" in job else [{"config": job["config"], "extra_args": job.get("extra_args", [])}]


def ensure_pysteps1() -> None:
    """The notebook installs the newest pysteps; 2.0 changed the motion API (optical flow fails). Pin the
    version used locally before anything imports it (training and eval run as subprocesses)."""
    import importlib.metadata as md
    try:
        major = int(md.version("pysteps").split(".")[0])
    except md.PackageNotFoundError:
        major = 99
    if major >= 2:
        print("pysteps >= 2 found: installing pysteps==1.21.5", flush=True)
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "pysteps==1.21.5"], check=True)
        print("pysteps now", subprocess.run([sys.executable, "-c", "import importlib.metadata as m; "
                                             "print(m.version('pysteps'))"], capture_output=True,
                                            text=True).stdout.strip(), flush=True)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    args = ap.parse_args()
    ensure_pysteps1()
    t_start = time.time()
    job = load_yaml(REPO / "configs/train/kaggle_job.yaml")
    session_h = float(job.get("session_hours", 11.0))       # Kaggle kills a session at 12 h
    eval_reserve_h = float(job.get("eval_reserve_hours", 0.6))
    zarr_dir = find_zarr_dir()
    print(f"data: {zarr_dir} ({len(list(zarr_dir.glob('*.zarr')))} stores)", flush=True)
    trained, rc = [], 0
    for j in job_list(job, args.config):
        config = j["config"]
        tcfg = load_yaml(REPO / config)
        name, mcfg = tcfg["name"], tcfg["model"]
        kind = mcfg.get("kind", "unet")
        out = WORK / "checkpoints" / name
        previous_checkpoint(name, out)
        extra = [str(a) for a in j.get("extra_args", [])]
        if kind == "flow" and mcfg.get("residual") == "unet" and "--unet-ckpt" not in extra:
            rel = f"checkpoints/{j.get('unet_name', 'unet_b2')}/best.pt"
            here = WORK / rel                                   # trained earlier in this session
            extra += ["--unet-ckpt", str(here if here.exists() else find_input_file(rel))]
        if "--max-hours" not in extra:                          # share the session between the jobs
            left = session_h - (time.time() - t_start) / 3600 - eval_reserve_h
            if left < 0.25:
                print(f"skipping {config}: only {left:.2f} h left in the session", flush=True)
                break
            extra += ["--max-hours", f"{min(left, float(tcfg['train'].get('max_hours', left))):.2f}"]
        print(f"=== job: {config} {' '.join(extra)}", flush=True)
        rc = stream([sys.executable, "-u", "-m", "ctc.train.loop", "--config", config, "--zarr-dir", str(zarr_dir),
                     "--out", str(out)] + extra)
        if rc != 0:
            print(f"training failed ({rc}); later jobs skipped", flush=True)
            break
        if (out / "best.pt").exists():
            trained.append(f"{kind}={out / 'best.pt'}")
    for spec in job.get("evaluate_models", []):                 # trained earlier: "flow=checkpoints/x/best.pt"
        kind, rel = spec.split("=", 1)
        here = WORK / rel
        trained.insert(0, f"{kind}={here if here.exists() else find_input_file(rel)}")
    if job.get("evaluate", True) and trained:
        splits = job.get("eval_splits", [job.get("eval_split", "val")])
        conf = WORK / "conformal_val.json"                       # M4: fitted on Val, applied on Test
        dcfg = str(write_data_config(zarr_dir))
        for split in splits:
            cmd = [sys.executable, "-u", "-m", "ctc.eval.run_eval", "--model",
                   ",".join(["persistence", "optflow"] + trained), "--data", "meteosat_iodc", "--split", split,
                   "--data-config", dcfg]
            if split == "val":
                cmd += ["--conformal-out", str(conf)]
            elif split == "test":
                cmd += ["--final"] + (["--conformal", str(conf)] if conf.exists() else [])
            print(f"=== eval: {split}", flush=True)
            stream(cmd)
    cs = job.get("case_studies")
    if cs and trained:                                          # forecasts for the GIFs and the demo
        cmd = [sys.executable, "-u", "scripts/case_study.py", "forecast", "--models",
               ",".join(["persistence", "optflow"] + trained), "--zarr-dir", str(zarr_dir),
               "--cases", cs.get("cases", "wayanad"), "--auto-test", str(cs.get("auto_test", 0)),
               "--out", str(WORK / "case_studies.npz")]
        print("=== case studies", flush=True)
        stream(cmd + (["--final"] if cs.get("auto_test") else []))
    return rc


def write_data_config(zarr_dir: Path) -> Path:
    """The harness reads stores from the data config's paths.zarr: point it at the Kaggle data folder."""
    import yaml
    cfg = load_yaml(REPO / "configs/data/meteosat_iodc.yaml")
    cfg["paths"]["zarr"] = str(zarr_dir)
    p = TEMP / "meteosat_iodc_kaggle.yaml"
    p.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    return p


if __name__ == "__main__":
    sys.exit(main())
