"""Training loop for the deterministic UNet (B2) and the generative flow models (B3 / M1, model.kind: flow).

  python -m ctc.train.loop --config configs/train/unet_b2.yaml                       # train / resume
  python -m ctc.train.loop --config configs/train/unet_b2.yaml --zarr-dir /kaggle/input/...  # on Kaggle
  python -m ctc.train.loop --config configs/train/unet_b2.yaml --smoke               # 20-step check

Device-agnostic (CUDA / CPU). Mixed precision: bf16 on GPUs that have it (compute capability >= 8),
otherwise fp16 with a GradScaler (Kaggle P100/T4). EMA weights, gradient clipping, optional gradient
checkpointing, warmup + cosine LR. Resumable: checkpoints/<name>/last.pt holds model, EMA, optimiser,
scaler, step and RNG state; a run with the same --out continues from it. Stops cleanly after max_hours
(Kaggle sessions end at 12 h). Validation = MAE in K on the Val split's eval tile (EMA weights);
best.pt keeps the lowest MAE@60 (Milestone 2 criterion);
for flow models validation samples a small ensemble and best.pt keeps the lowest CRPS@60. Every run writes config.yaml + meta.json
(git hash) + metrics.json under results/.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

from ctc.data.train_windows import TrainWindows, load_timeline
from ctc.models.unet import build_model as build_unet
from ctc.utils.repro import REPO_ROOT, load_yaml, make_run_dir, set_seed, write_run_meta


class TorchWindows(Dataset):
    def __init__(self, w: TrainWindows):
        self.w = w

    def __len__(self):
        return len(self.w)

    def __getitem__(self, k):
        x, y = self.w.window(int(k))
        return torch.from_numpy(x), torch.from_numpy(y)


def _worker_init(wid: int):
    info = torch.utils.data.get_worker_info()
    info.dataset.w.rng = np.random.default_rng(info.seed % 2**32)     # distinct crops per worker


def amp_dtype(device: torch.device):
    if device.type != "cuda":
        return None
    return torch.bfloat16 if torch.cuda.get_device_capability(device)[0] >= 8 else torch.float16


def lr_at(step: int, cfg: dict) -> float:
    o = cfg["optim"]
    if step < o["warmup"]:
        return o["lr"] * (step + 1) / o["warmup"]
    p = min(1.0, (step - o["warmup"]) / max(1, o["steps"] - o["warmup"]))
    return o["lr"] * (o["min_lr_frac"] + (1 - o["min_lr_frac"]) * 0.5 * (1 + math.cos(math.pi * p)))


@torch.no_grad()
def ema_update(ema, model, decay: float):
    for pe, pm in zip(ema.parameters(), model.parameters()):
        pe.lerp_(pm.detach().float(), 1 - decay)
    for be, bm in zip(ema.buffers(), model.buffers()):
        be.copy_(bm)


@torch.no_grad()
def validate(model, val: TrainWindows, device, adt, batch: int, scale_k: float, max_windows: int | None):
    model.eval()
    n = len(val) if max_windows is None else min(len(val), max_windows)
    ks = np.linspace(0, len(val) - 1, n).astype(int) if n < len(val) else np.arange(n)
    err = None
    count = 0
    for i in range(0, len(ks), batch):
        xs, ys = zip(*(val.window(int(k)) for k in ks[i:i + batch]))
        x = torch.from_numpy(np.stack(xs)).to(device)
        y = torch.from_numpy(np.stack(ys)).to(device)
        with torch.autocast(device.type, dtype=adt, enabled=adt is not None):
            p = model(x)
        e = (p.float() - y).abs().mean(dim=(2, 3)).sum(0) * scale_k      # per lead, K
        err = e if err is None else err + e
        count += len(xs)
    model.train()
    per_lead = (err / max(count, 1)).cpu().numpy()
    return {"val_mae_k": float(per_lead.mean()), "val_mae_k_per_lead": [round(float(v), 4) for v in per_lead],
            "n_val_windows": int(count)}


@torch.no_grad()
def validate_flow(model, val: TrainWindows, device, adt, scale_k: float, max_windows: int | None,
                  members: int = 4, steps: int = 10, schedule: str = "pyramid", seed: int = 0):
    """Ensemble-mean MAE and fair CRPS per lead (K) from a few sampled members per window (fixed noise)."""
    model.eval()
    n = len(val) if max_windows is None else min(len(val), max_windows)
    ks = np.linspace(0, len(val) - 1, n).astype(int)
    g = torch.Generator(device=device).manual_seed(seed)
    mae = crps = None
    for k in ks:
        x, y = val.window(int(k))
        x = torch.from_numpy(x)[None].to(device)
        y = torch.from_numpy(y).to(device)
        with torch.autocast(device.type, dtype=adt, enabled=adt is not None):
            ens = model.sample(x.expand(members, -1, -1, -1), steps, schedule, generator=g).float()
        a = (ens.mean(0) - y).abs().mean(dim=(1, 2))
        t1 = (ens - y[None]).abs().mean(0)
        t2 = (ens[:, None] - ens[None]).abs().sum(dim=(0, 1)) / (members * (members - 1))
        c = (t1 - 0.5 * t2).mean(dim=(1, 2))
        mae = a if mae is None else mae + a
        crps = c if crps is None else crps + c
    model.train()
    mae, crps = (mae / n * scale_k).cpu().numpy(), (crps / n * scale_k).cpu().numpy()
    return {"val_mae_k": float(mae.mean()), "val_mae_k_per_lead": [round(float(v), 4) for v in mae],
            "val_crps_k": float(crps.mean()), "val_crps_k_per_lead": [round(float(v), 4) for v in crps],
            "n_val_windows": int(n)}


def save(path: Path, **state):
    tmp = path.with_suffix(".tmp")
    torch.save(state, tmp)
    tmp.replace(path)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--zarr-dir", default=None, help="folder with the *.zarr stores (default: config paths)")
    ap.add_argument("--out", default=None, help="checkpoint folder (default checkpoints/<name>)")
    ap.add_argument("--max-hours", type=float, default=None)
    ap.add_argument("--steps", type=int, default=None, help="override optim.steps")
    ap.add_argument("--device", default=None)
    ap.add_argument("--smoke", action="store_true", help="tiny model, 20 steps: checks the pipeline end to end")
    ap.add_argument("--fresh", action="store_true", help="ignore an existing last.pt")
    ap.add_argument("--unet-ckpt", default=None, help="B2 checkpoint for flow models with model.residual: unet")
    args = ap.parse_args(argv)

    cfg = load_yaml(args.config)
    if args.smoke:
        cfg["model"].update(base=8, mults=[1, 2], blocks=1)
        cfg["optim"].update(steps=20, warmup=5, batch=2)
        cfg["train"].update(val_every=10, ckpt_every=10, log_every=5, val_max_windows=4, num_workers=0)
        cfg["name"] = cfg["name"] + "_smoke"
    if args.steps:                                    # after --smoke so a smoke run can be extended
        cfg["optim"]["steps"] = args.steps
    seed = cfg.get("seed", 0)
    set_seed(seed)
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    adt = amp_dtype(device)
    out = Path(args.out or REPO_ROOT / "checkpoints" / cfg["name"])
    out.mkdir(parents=True, exist_ok=True)
    max_h = args.max_hours or cfg["train"].get("max_hours") or float("inf")

    d = cfg["data"]
    dcfg_path = REPO_ROOT / d.get("config", "configs/data/meteosat_iodc.yaml")
    dcfg = load_yaml(dcfg_path)
    zarr_dir = Path(args.zarr_dir or REPO_ROOT / dcfg["paths"]["zarr"])
    t_load = time.time()
    tl = load_timeline(zarr_dir, d.get("pattern", "*.zarr"), tuple(d["variables"]), dcfg["dt_min"])
    common = dict(config=dcfg_path, n_context=d["n_context"], n_lead=d["n_lead"], variables=tuple(d["variables"]),
                  preloaded=tl, seed=seed)
    train = TrainWindows("train", crop=d["crop"], stride=1, **common)
    val = TrainWindows("val", crop=None, stride=d.get("val_stride", 4), **common)
    print(f"data: {len(tl[0])} slots ({int(tl[1].sum())} valid) loaded in {time.time() - t_load:.0f} s; "
          f"train windows {len(train)}, val windows {len(val)}", flush=True)
    if not len(train) or not len(val):
        raise SystemExit("no train or val windows: check the zarr folder and the splits")

    weights = d.get("cold_weight_floor", 0.1) + train.cold_fraction() if d.get("oversample_cold") else np.ones(len(train))
    sampler = WeightedRandomSampler(torch.as_tensor(weights, dtype=torch.double), num_samples=10**8, replacement=True)
    o, tr = cfg["optim"], cfg["train"]
    loader = DataLoader(TorchWindows(train), batch_size=o["batch"], sampler=sampler,
                        num_workers=tr.get("num_workers", 2), worker_init_fn=_worker_init,
                        pin_memory=device.type == "cuda", persistent_workers=tr.get("num_workers", 2) > 0)

    flow = cfg["model"].get("kind", "unet") == "flow"
    nv = len(d["variables"])
    if flow:
        from ctc.models.flow import build_flow, estimate_res_scale, init_from_unet
        unet_ckpt = args.unet_ckpt or cfg["model"].get("unet_ckpt")
        if cfg["model"].get("residual") == "unet":
            if not unet_ckpt or not Path(unet_ckpt).exists():
                raise SystemExit(f"model.residual: unet needs a B2 checkpoint (--unet-ckpt), got {unet_ckpt}")
            cfg["model"]["unet_model"] = torch.load(unet_ckpt, map_location="cpu", weights_only=False)["config"]["model"]
        model = build_flow(cfg["model"], d["n_context"], d["n_lead"], nv)
        if cfg["model"].get("residual") == "unet":
            init_from_unet(model, unet_ckpt)
            cfg["model"]["unet_ckpt"] = str(unet_ckpt)
        model = model.to(device)
    else:
        model = build_unet(cfg["model"], d["n_context"], d["n_lead"], nv).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    if n_params > 60e6:
        raise SystemExit(f"{n_params / 1e6:.1f}M params exceeds the 60M budget")
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=o["lr"],
                            weight_decay=o["weight_decay"], betas=(0.9, 0.99))
    scaler = torch.amp.GradScaler(enabled=adt == torch.float16)

    ema = copy.deepcopy(model).float().eval()
    for p in ema.parameters():
        p.requires_grad_(False)
    sel_name = "CRPS@60" if flow else "MAE@60"
    step, best, history = 0, float("inf"), []
    last_p = out / "last.pt"
    if last_p.exists() and not args.fresh:
        st = torch.load(last_p, map_location="cpu", weights_only=False)
        model.load_state_dict(st["model"])
        ema.load_state_dict(st["ema"])
        opt.load_state_dict(st["optim"])
        scaler.load_state_dict(st["scaler"])
        step, best, history = st["step"], st["best"], st.get("history", [])
        train.rng = np.random.default_rng(seed + step)
        print(f"resumed from {last_p} at step {step} (best val {sel_name} {best:.3f} K)", flush=True)
    elif flow:
        model.res_scale.copy_(estimate_res_scale(model, train, device, seed=seed))
        ema.res_scale.copy_(model.res_scale)
        print("residual scale per lead (K):", np.round(model.res_scale.cpu().numpy() * dcfg["normalise"]["scale_k"], 2),
              flush=True)

    run = make_run_dir(f"train_{cfg['name']}")
    write_run_meta(run, cfg | {"zarr_dir": str(zarr_dir), "device": str(device), "amp": str(adt),
                               "n_params": n_params, "n_trainable": n_train, "resumed_at_step": step}, seed)
    print(f"model {n_params / 1e6:.2f}M params ({n_train / 1e6:.2f}M trainable) on {device} (amp {adt}); "
          f"run dir {run}", flush=True)
    norm = dcfg["normalise"]
    scale_k = norm["scale_k"]
    lead60 = 60 // dcfg["dt_min"] - 1

    def ckpt(path):
        save(path, model=model.state_dict(), ema=ema.state_dict(), optim=opt.state_dict(),
             scaler=scaler.state_dict(), step=step, best=best, history=history, config=cfg, normalise=norm,
             n_params=n_params)

    t0, t_log, losses = time.time(), time.time(), []
    model.train()
    it = iter(loader)
    stop_reason = "steps"
    while step < o["steps"]:
        if (time.time() - t0) / 3600 > max_h:
            stop_reason = "time budget"
            break
        x, y = next(it)
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        for g in opt.param_groups:
            g["lr"] = lr_at(step, cfg)
        with torch.autocast(device.type, dtype=adt, enabled=adt is not None):
            if flow:
                loss = model.loss(x, y)
            else:
                loss = F.l1_loss(model(x).float(), y)
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], o["grad_clip"])
        scaler.step(opt)
        scaler.update()
        ema_update(ema, model, o["ema"] if step > o["warmup"] else 0.0)
        losses.append(loss.item())
        step += 1
        if step % tr["log_every"] == 0:
            dt_s = time.time() - t_log
            lstr = f"{np.mean(losses):.4f} (flow MSE)" if flow else f"{np.mean(losses) * scale_k:.3f} K (L1)"
            print(f"step {step}/{o['steps']} loss {lstr} "
                  f"lr {lr_at(step, cfg):.2e} {tr['log_every'] * o['batch'] / dt_s:.1f} samples/s", flush=True)
            losses, t_log = [], time.time()
        if step % tr["val_every"] == 0 or step == o["steps"]:
            if flow:
                v = validate_flow(ema, val, device, adt, scale_k, tr.get("val_max_windows"),
                                  tr.get("val_members", 4), tr.get("val_steps", 10),
                                  cfg["model"].get("sample_schedule", "pyramid"), seed)
            else:
                v = validate(ema, val, device, adt, o["batch"] * 2, scale_k, tr.get("val_max_windows"))
            v.update(step=step, hours=round((time.time() - t0) / 3600, 3))
            v["val_mae60_k"] = v["val_mae_k_per_lead"][lead60]
            if flow:
                v["val_crps60_k"] = v["val_crps_k_per_lead"][lead60]
            m60 = v["val_crps60_k"] if flow else v["val_mae60_k"]
            history.append(v)
            extra = f", CRPS@60 {v['val_crps60_k']:.3f} K" if flow else ""
            print(f"  val MAE {v['val_mae_k']:.3f} K, MAE@60 {v['val_mae60_k']:.3f} K{extra} "
                  f"({v['n_val_windows']} windows)", flush=True)
            if m60 < best:
                best = m60
                ckpt(out / "best.pt")
                print(f"  new best -> {out / 'best.pt'}", flush=True)
        if step % tr["ckpt_every"] == 0:
            ckpt(last_p)
    ckpt(last_p)
    res = {"name": cfg["name"], "steps": step, "stopped": stop_reason, "select": sel_name, "best_val": best,
           "n_params": n_params, "hours_this_session": round((time.time() - t0) / 3600, 3),
           "checkpoints": str(out), "history": history}
    (run / "metrics.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"done: {step} steps ({stop_reason}); best val {sel_name} {best:.3f} K; metrics {run / 'metrics.json'}",
          flush=True)
    return res


if __name__ == "__main__":
    main()
