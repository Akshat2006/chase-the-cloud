from __future__ import annotations

import numpy as np

from ctc.data.sources.base import Sample


class Forecaster:
    """All methods (B0-B3, M1-M3) implement this so the harness is like-for-like.

    predict() returns Tb in K with shape (M, L, H, W); deterministic models return M = 1.
    """

    name: str = "base"
    deterministic: bool = True

    def n_params(self) -> int:
        return 0

    def predict(self, sample: Sample, n_lead: int, n_members: int,
                rng: np.random.Generator) -> np.ndarray:
        raise NotImplementedError


def last_valid_frame(context: np.ndarray, valid: np.ndarray) -> np.ndarray:
    idx = np.flatnonzero(valid & np.isfinite(context).all(axis=(1, 2)))
    if len(idx) == 0:
        raise ValueError("no valid context frame")
    return context[idx[-1]]
