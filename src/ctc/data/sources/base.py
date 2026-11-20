"""Source interface: every data source (synthetic, Meteosat IODC, later Himawari/INSAT)
yields ``Sample`` objects so models and the evaluation harness never see source details."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterator, Protocol

import numpy as np


@dataclass
class Sample:
    context: np.ndarray          # (Tc, H, W) Tb in K, NaN where the scan is missing
    context_valid: np.ndarray    # (Tc,) bool
    target: np.ndarray           # (L, H, W) Tb in K (truth), NaN where missing
    target_valid: np.ndarray     # (L,) bool
    pixel_km: float
    dt_min: float
    context_sat: np.ndarray | None = None   # (Tc,) satellite id per frame
    births: np.ndarray | None = None        # (N, 3) lead_idx, y, x of known CI events (synthetic)
    extras: dict | None = None              # aux channels / env fields (Milestone 1b+)
    sample_id: str = ""


class Source(Protocol):
    name: str

    def samples(self, split: str, n: int | None = None) -> Iterator[Sample]:
        ...
