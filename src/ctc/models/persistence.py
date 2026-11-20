"""B0: persistence (last valid frame repeated)."""
from __future__ import annotations

import numpy as np

from ctc.models.base import Forecaster, last_valid_frame


class Persistence(Forecaster):
    name = "persistence"

    def predict(self, sample, n_lead, n_members, rng):
        last = last_valid_frame(sample.context, sample.context_valid)
        return np.broadcast_to(last, (1, n_lead) + last.shape).astype(np.float32).copy()
