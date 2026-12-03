"""Generative video nowcaster: rectified flow over the lead frames, conditioned on the context frames.

One backbone, two training modes (config model.noise):
  uniform    B3: every lead frame shares one noise level (standard video flow matching).
  per_frame  M1 Diffusion Forcing: each lead frame gets its own noise level. The same checkpoint can then be
             sampled with any per-frame schedule: "pyramid" (near leads are denoised first, far leads follow,
             so each frame is generated knowing the cleaner frames before it) or "uniform"; frames that are
             observed can be held clean (t = 0), which gives gap filling with no extra training.

What is generated (config model.residual):
  last  the change from the last context frame (persistence residual)
  unet  the change from a frozen B2 UNet forecast (its weights are copied into this model's checkpoint, so it
        is self-contained); the flow only has to add the detail and spread the UNet blurs away.
Residuals are divided by a per-lead scale (std estimated from training windows, stored as a buffer).

Rectified flow: x_t = (1 - t) x_0 + t eps, network predicts v = eps - x_0, Euler steps from t = 1 to 0.
Frames are stacked as channels (B, L, H, W) like B2, so the cost per step is that of one 2D UNet pass.
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from ctc.models.base import Forecaster
from ctc.models.unet import _gn, build_model as build_unet


def sinusoidal(t: torch.Tensor, dim: int) -> torch.Tensor:
    """t (...,) in [0, 1] -> (..., dim)."""
    half = dim // 2
    freqs = torch.exp(-math.log(10000.0) * torch.arange(half, device=t.device, dtype=torch.float32) / half)
    a = (t.float()[..., None] * 1000.0) * freqs
    return torch.cat([a.sin(), a.cos()], -1)


class FiLMBlock(nn.Module):
    def __init__(self, cin: int, cout: int, emb: int, dropout: float = 0.0):
        super().__init__()
        self.n1, self.c1 = _gn(cin), nn.Conv2d(cin, cout, 3, padding=1)
        self.n2, self.c2 = _gn(cout), nn.Conv2d(cout, cout, 3, padding=1)
        self.emb = nn.Linear(emb, 2 * cout)
        self.drop = nn.Dropout(dropout)
        self.skip = nn.Conv2d(cin, cout, 1) if cin != cout else nn.Identity()

    def forward(self, x, e):
        h = self.c1(F.silu(self.n1(x)))
        s, b = self.emb(e)[:, :, None, None].chunk(2, 1)
        h = self.n2(h) * (1 + s) + b
        h = self.c2(self.drop(F.silu(h)))
        return h + self.skip(x)


class CondUNet(nn.Module):
    """UNet whose blocks are modulated by an embedding of the per-frame noise levels."""

    def __init__(self, in_ch: int, out_ch: int, n_lead: int, base: int = 64, mults=(1, 2, 4, 4),
                 blocks: int = 2, dropout: float = 0.0, grad_ckpt: bool = False, t_dim: int = 64):
        super().__init__()
        self.grad_ckpt, self.t_dim = grad_ckpt, t_dim
        emb = 4 * base
        self.t_mlp = nn.Sequential(nn.Linear(n_lead * t_dim, emb), nn.SiLU(), nn.Linear(emb, emb))
        self.inp = nn.Conv2d(in_ch, base, 3, padding=1)
        chs, c = [base], base
        self.down = nn.ModuleList()
        for i, m in enumerate(mults):
            for _ in range(blocks):
                self.down.append(FiLMBlock(c, base * m, emb, dropout))
                c = base * m
                chs.append(c)
            if i < len(mults) - 1:
                self.down.append(nn.Conv2d(c, c, 3, stride=2, padding=1))
                chs.append(c)
        self.mid = nn.ModuleList([FiLMBlock(c, c, emb, dropout), FiLMBlock(c, c, emb, dropout)])
        self.up = nn.ModuleList()
        for i, m in reversed(list(enumerate(mults))):
            for _ in range(blocks + 1):
                self.up.append(FiLMBlock(c + chs.pop(), base * m, emb, dropout))
                c = base * m
            if i > 0:
                self.up.append(nn.Upsample(scale_factor=2, mode="nearest"))
        self.out = nn.Sequential(_gn(c), nn.SiLU(), nn.Conv2d(c, out_ch, 3, padding=1))
        nn.init.zeros_(self.out[-1].weight)
        nn.init.zeros_(self.out[-1].bias)

    def _run(self, block, h, e):
        if self.grad_ckpt and self.training:
            return checkpoint(block, h, e, use_reentrant=False)
        return block(h, e)

    def forward(self, x, t):
        e = self.t_mlp(sinusoidal(t, self.t_dim).flatten(1))
        h = self.inp(x)
        skips = [h]
        for b in self.down:
            h = self._run(b, h, e) if isinstance(b, FiLMBlock) else b(h)
            skips.append(h)
        for b in self.mid:
            h = self._run(b, h, e)
        for b in self.up:
            h = self._run(b, torch.cat([h, skips.pop()], 1), e) if isinstance(b, FiLMBlock) else b(h)
        return self.out(h)


class FlowVideo(nn.Module):
    """Input/target convention as B2: x (B, V*Tc, H, W) normalised, tb frames first; y (B, L, H, W)."""

    def __init__(self, n_context: int, n_lead: int, n_vars: int = 1, noise: str = "per_frame",
                 residual: str = "last", unet_cfg: dict | None = None, **kw):
        super().__init__()
        if noise not in ("per_frame", "uniform") or residual not in ("last", "unet"):
            raise ValueError(f"noise={noise} residual={residual}")
        self.nc, self.nl, self.noise, self.residual = n_context, n_lead, noise, residual
        self.base_model = build_unet(unet_cfg, n_context, n_lead, n_vars) if residual == "unet" else None
        if self.base_model is not None:
            for p in self.base_model.parameters():
                p.requires_grad_(False)
        extra = n_lead if residual == "unet" else 0                     # the UNet forecast as input too
        self.net = CondUNet(n_vars * n_context + n_lead + extra, n_lead, n_lead, **kw)
        self.register_buffer("res_scale", torch.ones(n_lead))

    def mean(self, x):
        if self.base_model is None:
            return x[:, self.nc - 1:self.nc].expand(-1, self.nl, -1, -1)
        self.base_model.eval()
        with torch.no_grad():
            return self.base_model(x).float()

    def velocity(self, x, mu, xt, t):
        inp = [x, xt.to(x.dtype)] + ([mu.to(x.dtype)] if self.base_model is not None else [])
        return self.net(torch.cat(inp, 1), t)

    def sample_t(self, B: int, device) -> torch.Tensor:
        n = self.nl if self.noise == "per_frame" else 1
        t = torch.sigmoid(torch.randn(B, n, device=device))            # logit-normal (SD3)
        return t.expand(B, self.nl)

    def loss(self, x, y, t=None, eps=None):
        mu = self.mean(x)
        x0 = (y - mu) / self.res_scale[None, :, None, None]
        t = self.sample_t(len(x), x.device) if t is None else t
        eps = torch.randn_like(x0) if eps is None else eps
        tt = t[:, :, None, None]
        v = self.velocity(x, mu, (1 - tt) * x0 + tt * eps, t)
        return F.mse_loss(v.float(), eps - x0)

    @torch.no_grad()
    def sample(self, x, n_steps: int = 20, schedule: str = "pyramid", lag: int = 1, generator=None,
               known: torch.Tensor | None = None, known_mask: torch.Tensor | None = None):
        """x (B, C, H, W) -> y (B, L, H, W) normalised. known/known_mask (B, L, H, W)/(L,): frames held clean."""
        mu = self.mean(x)
        B, L = len(x), self.nl
        z = torch.randn(mu.shape, generator=generator, device=x.device, dtype=torch.float32)
        held = torch.zeros(L, dtype=torch.bool, device=x.device) if known_mask is None else known_mask.to(x.device)
        if known is not None:
            k0 = (known - mu) / self.res_scale[None, :, None, None]
            z[:, held] = k0[:, held]
        if schedule == "pyramid" and self.noise == "per_frame":
            lags = torch.arange(L, device=x.device, dtype=torch.float32) * lag
            n_total = n_steps + int(lags[-1].item())
        else:
            lags, n_total = torch.zeros(L, device=x.device), n_steps

        def t_at(i):
            t = (1 - (i - lags) / n_steps).clamp(0, 1)
            return torch.where(held, torch.zeros_like(t), t)

        for i in range(n_total):
            t0, t1 = t_at(i), t_at(i + 1)
            if (t0 == t1).all():
                continue
            v = self.velocity(x, mu, z, t0[None].expand(B, L)).float()
            z = z + (t1 - t0)[None, :, None, None] * v
        return mu + z * self.res_scale[None, :, None, None]


def build_flow(mcfg: dict, n_context: int, n_lead: int, n_vars: int) -> FlowVideo:
    kw = {k: mcfg[k] for k in ("base", "mults", "blocks", "dropout", "grad_ckpt") if k in mcfg}
    if "mults" in kw:
        kw["mults"] = tuple(kw["mults"])
    return FlowVideo(n_context, n_lead, n_vars, noise=mcfg.get("noise", "per_frame"),
                     residual=mcfg.get("residual", "last"), unet_cfg=mcfg.get("unet_model"), **kw)


def init_from_unet(model: FlowVideo, ckpt: str | Path) -> dict:
    """Copy a trained B2 checkpoint (EMA weights) into model.base_model; returns its model config."""
    st = torch.load(ckpt, map_location="cpu", weights_only=False)
    model.base_model.load_state_dict(st.get("ema") or st["model"])
    return st["config"]["model"]


@torch.no_grad()
def estimate_res_scale(model: FlowVideo, windows, device, n: int = 256, seed: int = 0) -> torch.Tensor:
    """Per-lead std of (y - mean) over random training windows (floor 1e-3)."""
    rng = np.random.default_rng(seed)
    ks = rng.integers(0, len(windows), min(n, len(windows)))
    acc, cnt = torch.zeros(model.nl, device=device), 0
    for i in range(0, len(ks), 32):
        xs, ys = zip(*(windows.window(int(k)) for k in ks[i:i + 32]))
        x = torch.from_numpy(np.stack(xs)).to(device)
        y = torch.from_numpy(np.stack(ys)).to(device)
        r = y - model.mean(x)
        acc += (r ** 2).mean(dim=(2, 3)).sum(0)
        cnt += len(xs)
    return (acc / max(cnt, 1)).sqrt().clamp_min(1e-3)


class FlowForecaster(Forecaster):
    """Harness wrapper: an ensemble of n_members samples (EMA weights)."""

    name = "flow"
    deterministic = False

    def __init__(self, ckpt: str | Path, device: str | None = None, n_steps: int | None = None,
                 schedule: str | None = None):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        st = torch.load(ckpt, map_location="cpu", weights_only=False)
        cfg = st["config"]
        d, m = cfg["data"], cfg["model"]
        self.nc, self.nl = d["n_context"], d["n_lead"]
        norm = st["normalise"]
        self.lo, self.hi = norm["clip_k"]
        self.center, self.scale = norm["center_k"], norm["scale_k"]
        self.model = build_flow(m, self.nc, self.nl, len(d["variables"]))
        self.model.load_state_dict(st.get("ema") or st["model"])
        self.model.to(self.device).eval()
        self.n_steps = n_steps or m.get("sample_steps", 20)
        self.schedule = schedule or m.get("sample_schedule", "pyramid")
        self.batch = 8
        if len(d["variables"]) != 1:
            raise NotImplementedError("harness wrapper handles Tb-only models (extras not wired yet)")

    def n_params(self) -> int:
        return sum(p.numel() for p in self.model.parameters())

    def _context(self, sample) -> np.ndarray:
        ctx = sample.context[-self.nc:].copy()
        ok = sample.context_valid[-self.nc:] & np.isfinite(ctx).all(axis=(1, 2))
        if not ok.any():
            raise ValueError("no valid context frame")
        first = np.flatnonzero(ok)[0]
        for t in range(len(ctx)):
            if not ok[t]:
                ctx[t] = ctx[t - 1] if t > first else ctx[first]
        return (np.clip(ctx, self.lo, self.hi) - self.center) / self.scale

    @torch.no_grad()
    def predict(self, sample, n_lead, n_members, rng):
        if n_lead > self.nl:
            raise ValueError(f"model predicts {self.nl} leads, asked for {n_lead}")
        x = self._context(sample)
        H, W = x.shape[1:]
        ph, pw = (-H) % 8, (-W) % 8
        xt = F.pad(torch.from_numpy(x).float()[None].to(self.device), (0, pw, 0, ph), mode="replicate")
        g = torch.Generator(device=self.device).manual_seed(int(rng.integers(2**31)) if rng is not None else 0)
        out = []
        for i in range(0, n_members, self.batch):
            b = min(self.batch, n_members - i)
            y = self.model.sample(xt.expand(b, -1, -1, -1), self.n_steps, self.schedule, generator=g)
            out.append(y[:, :n_lead, :H, :W].float().cpu().numpy())
        tb = np.concatenate(out) * self.scale + self.center
        return tb.astype(np.float32)
