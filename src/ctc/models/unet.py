"""B2: deterministic UNet. Context frames (stacked as channels) -> all lead frames at once.

Predicts the change from the last context frame (residual), trained with L1 on normalised Tb, so it is
the "best single guess" baseline: sharp at short leads, increasingly blurry later. Generative models
(B3/M1) are compared against it on spectra.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from ctc.models.base import Forecaster


def _gn(c: int) -> nn.GroupNorm:
    return nn.GroupNorm(max(g for g in range(1, 33) if c % g == 0), c)    # largest group count <= 32


class ResBlock(nn.Module):
    def __init__(self, cin: int, cout: int, dropout: float = 0.0):
        super().__init__()
        self.n1, self.c1 = _gn(cin), nn.Conv2d(cin, cout, 3, padding=1)
        self.n2, self.c2 = _gn(cout), nn.Conv2d(cout, cout, 3, padding=1)
        self.drop = nn.Dropout(dropout)
        self.skip = nn.Conv2d(cin, cout, 1) if cin != cout else nn.Identity()

    def forward(self, x):
        h = self.c1(F.silu(self.n1(x)))
        h = self.c2(self.drop(F.silu(self.n2(h))))
        return h + self.skip(x)


class UNet(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, base: int = 48, mults=(1, 2, 4, 4), blocks: int = 2,
                 dropout: float = 0.0, grad_ckpt: bool = False):
        super().__init__()
        self.grad_ckpt = grad_ckpt
        self.inp = nn.Conv2d(in_ch, base, 3, padding=1)
        chs, c = [base], base
        self.down = nn.ModuleList()
        for i, m in enumerate(mults):
            for _ in range(blocks):
                self.down.append(ResBlock(c, base * m, dropout))
                c = base * m
                chs.append(c)
            if i < len(mults) - 1:
                self.down.append(nn.Conv2d(c, c, 3, stride=2, padding=1))
                chs.append(c)
        self.mid = nn.ModuleList([ResBlock(c, c, dropout), ResBlock(c, c, dropout)])
        self.up = nn.ModuleList()
        for i, m in reversed(list(enumerate(mults))):
            for _ in range(blocks + 1):
                self.up.append(ResBlock(c + chs.pop(), base * m, dropout))
                c = base * m
            if i > 0:
                self.up.append(nn.Upsample(scale_factor=2, mode="nearest"))
        self.out = nn.Sequential(_gn(c), nn.SiLU(), nn.Conv2d(c, out_ch, 3, padding=1))
        nn.init.zeros_(self.out[-1].weight)          # start as persistence (residual = 0)
        nn.init.zeros_(self.out[-1].bias)

    def _run(self, block, *args):
        if self.grad_ckpt and self.training:
            return checkpoint(block, *args, use_reentrant=False)
        return block(*args)

    def forward(self, x):
        h = self.inp(x)
        skips = [h]
        for b in self.down:
            h = self._run(b, h)
            skips.append(h)
        for b in self.mid:
            h = self._run(b, h)
        for b in self.up:
            if isinstance(b, ResBlock):
                h = self._run(b, torch.cat([h, skips.pop()], 1))
            else:
                h = b(h)
        return self.out(h)


class ResidualUNet(nn.Module):
    """forecast = last context Tb frame + UNet(context). Input (B, V*Tc, H, W); tb frames first."""

    def __init__(self, n_context: int, n_lead: int, n_vars: int = 1, **kw):
        super().__init__()
        self.nc, self.nl = n_context, n_lead
        self.net = UNet(n_vars * n_context, n_lead, **kw)

    def forward(self, x):
        last = x[:, self.nc - 1:self.nc]                    # last tb frame (normalised)
        return last + self.net(x)


def build_model(mcfg: dict, n_context: int, n_lead: int, n_vars: int) -> nn.Module:
    kw = {k: mcfg[k] for k in ("base", "mults", "blocks", "dropout", "grad_ckpt") if k in mcfg}
    if "mults" in kw:
        kw["mults"] = tuple(kw["mults"])
    return ResidualUNet(n_context, n_lead, n_vars, **kw)


class UNetForecaster(Forecaster):
    """Harness wrapper: loads a training checkpoint (EMA weights if present)."""

    name = "unet"
    deterministic = True

    def __init__(self, ckpt: str | Path, device: str | None = None):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        st = torch.load(ckpt, map_location="cpu", weights_only=False)
        cfg = st["config"]
        self.nc, self.nl = cfg["data"]["n_context"], cfg["data"]["n_lead"]
        norm = st["normalise"]
        self.lo, self.hi = norm["clip_k"]
        self.center, self.scale = norm["center_k"], norm["scale_k"]
        self.model = build_model(cfg["model"], self.nc, self.nl, len(cfg["data"]["variables"]))
        self.model.load_state_dict(st.get("ema") or st["model"])
        self.model.to(self.device).eval()
        if len(cfg["data"]["variables"]) != 1:
            raise NotImplementedError("harness wrapper handles Tb-only models (extras not wired yet)")

    def n_params(self) -> int:
        return sum(p.numel() for p in self.model.parameters())

    @torch.no_grad()
    def predict(self, sample, n_lead, n_members, rng):
        ctx = sample.context[-self.nc:].copy()
        ok = sample.context_valid[-self.nc:] & np.isfinite(ctx).all(axis=(1, 2))
        if not ok.any():
            raise ValueError("no valid context frame")
        first = np.flatnonzero(ok)[0]
        for t in range(len(ctx)):                     # fill missing frames with the previous valid one
            if not ok[t]:
                ctx[t] = ctx[t - 1] if t > first else ctx[first]
        x = (np.clip(ctx, self.lo, self.hi) - self.center) / self.scale
        H, W = x.shape[1:]
        ph, pw = (-H) % 8, (-W) % 8                   # three stride-2 downsamplings
        xt = torch.from_numpy(x).float()[None].to(self.device)
        xt = F.pad(xt, (0, pw, 0, ph), mode="replicate")
        y = self.model(xt)[0, :, :H, :W].float().cpu().numpy()
        tb = y * self.scale + self.center
        if n_lead > self.nl:
            raise ValueError(f"model predicts {self.nl} leads, asked for {n_lead}")
        return tb[None, :n_lead].astype(np.float32)
