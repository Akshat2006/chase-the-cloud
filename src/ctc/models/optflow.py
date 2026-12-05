"""B1: optical-flow extrapolation (pysteps Lucas-Kanade + semi-Lagrangian advection).

Also provides ``estimate_motion`` / ``advect`` used as the physics prior (M1/M2 residual)
and by the convective-initiation scorer.
"""
from __future__ import annotations

import warnings

import numpy as np

from ctc.models.base import Forecaster

TB_MAX = 320.0   # Tb -> "cloudiness" f = TB_MAX - Tb, so clouds are bright features for LK


def _valid_indices(context, valid):
    return np.flatnonzero(valid & np.isfinite(context).all(axis=(1, 2)))


def estimate_motion(context: np.ndarray, valid: np.ndarray, n_frames: int = 3) -> np.ndarray:
    """Dense motion field (2, H, W) = (u along x, v along y) in px per time step.

    Uses the last ``n_frames`` consecutive valid frames; if a gap breaks the run, uses the last
    two valid frames and rescales by the gap length. Returns zeros if estimation fails.
    """
    from pysteps import motion

    h, w = context.shape[1:]
    idx = _valid_indices(context, valid)
    if len(idx) < 2:
        return np.zeros((2, h, w), np.float32)
    run = [idx[-1]]
    for i in idx[-2::-1]:
        if i == run[-1] - 1 and len(run) < n_frames:
            run.append(i)
        else:
            break
    if len(run) >= 2:
        frames, gap = context[sorted(run)], 1.0
    else:
        frames, gap = context[[idx[-2], idx[-1]]], float(idx[-1] - idx[-2])
    f = (TB_MAX - np.clip(frames, 180.0, TB_MAX)).astype(np.float64)
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            V = motion.get_method("LK")(f, verbose=False)
    except (ImportError, AttributeError, TypeError, NameError):
        raise           # a pysteps API change (2.0 did this): fail loudly, never fall back to persistence
    except Exception:   # no trackable features (e.g. clear sky)
        return np.zeros((2, h, w), np.float32)
    V = np.nan_to_num(np.asarray(V, np.float64)) / gap
    return V.astype(np.float32)


def advect(field: np.ndarray, V: np.ndarray, n_steps: int, outval: float) -> np.ndarray:
    """Semi-Lagrangian advection of one 2-D field for n_steps -> (n_steps, H, W)."""
    from pysteps import extrapolation

    out = extrapolation.get_method("semilagrangian")(
        field.astype(np.float64), V.astype(np.float64), n_steps, outval=outval)
    out = np.asarray(out, np.float32)
    return np.where(np.isfinite(out), out, outval).astype(np.float32)


def advect_tb(tb: np.ndarray, V: np.ndarray, n_steps: int, max_pad: int = 48) -> np.ndarray:
    """Advect a Tb field. Inflow from outside the domain uses edge-extended values (persistence
    at the boundary) instead of a constant fill, which would wipe out upwind clouds."""
    pad = int(min(max_pad, np.ceil(np.abs(V).max() * n_steps) + 2))
    f = TB_MAX - np.clip(tb, 180.0, TB_MAX)
    fp = np.pad(f, pad, mode="edge")
    Vp = np.pad(V, ((0, 0), (pad, pad), (pad, pad)), mode="edge")
    out = advect(fp, Vp, n_steps, outval=float(np.median(f)))
    h, w = tb.shape
    return (TB_MAX - out[:, pad:pad + h, pad:pad + w]).astype(np.float32)


class OpticalFlow(Forecaster):
    name = "optflow"

    def predict(self, sample, n_lead, n_members, rng):
        ctx, valid = sample.context, sample.context_valid
        V = estimate_motion(ctx, valid)
        last = ctx[_valid_indices(ctx, valid)[-1]]
        return advect_tb(last, V, n_lead)[None]
