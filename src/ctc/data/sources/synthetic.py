from __future__ import annotations

from pathlib import Path
from typing import Iterator

import numpy as np

from ctc.data import synthetic as syn
from ctc.data.sources.base import Sample
from ctc.utils.repro import REPO_ROOT, load_yaml


class SyntheticSource:
    """Reads data/synthetic/<split>.npz if present (``make synth``), else generates in memory."""

    name = "synthetic"

    def __init__(self, config: str | Path = REPO_ROOT / "configs/data/synthetic.yaml",
                 data_dir: str | Path = REPO_ROOT / "data/synthetic"):
        self.cfg = load_yaml(config)
        self.data_dir = Path(data_dir)

    def sequences(self, split: str, n: int | None = None) -> list[syn.SyntheticSequence]:
        path = self.data_dir / f"{split}.npz"
        seqs = syn.load_split(path) if path.exists() else syn.generate_split(self.cfg, split, n)
        return seqs[:n] if n else seqs

    def samples(self, split: str, n: int | None = None) -> Iterator[Sample]:
        tc = self.cfg["n_context"]
        for i, s in enumerate(self.sequences(split, n)):
            b = s.births
            fut = b[(b[:, 1] >= tc)] if len(b) else b
            births = np.stack([fut[:, 1] - tc, fut[:, 2], fut[:, 3]], axis=1) if len(fut) else np.zeros((0, 3))
            L = s.tb_true.shape[0] - tc
            yield Sample(
                context=s.tb_obs[:tc], context_valid=s.valid[:tc],
                target=s.tb_true[tc:], target_valid=np.ones(L, bool),
                pixel_km=self.cfg["pixel_km"], dt_min=self.cfg["dt_min"],
                context_sat=s.sat[:tc], births=births,
                extras={"wind": s.wind}, sample_id=f"{split}-{i:04d}",
            )
