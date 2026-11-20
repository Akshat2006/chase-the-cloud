# Chase the Cloud

Generative 0–3 h nowcasting of Indian-monsoon convection from geostationary thermal-IR imagery.
The brief (`docs/brief.pdf`) targets INSAT-3DR/3DS. This implementation uses **Meteosat-9 SEVIRI IODC**
(15-min cadence) plus ERA5, GPM IMERG and static fields; see `docs/plan_meteosat.md`.

## Quick start (Milestone 0: synthetic data, no downloads)
```bash
# Windows: pysteps has no pip wheel, so use conda-forge (Linux/Kaggle: plain venv + pip works)
conda create -p ./.venv -c conda-forge python=3.11 pysteps opencv numpy scipy pytest pyyaml matplotlib xarray zarr h5py pillow pandas
.venv/python -m pip install --no-deps -e .
mingw32-make test          # or: make test
mingw32-make synth         # writes data/synthetic/{train,val,test}.npz + preview.gif
mingw32-make eval-synth    # B0 persistence vs B1 optical flow on synthetic test
```

## Layout
- `configs/`: data/model/train/eval YAML
- `src/ctc/data/`: synthetic generator, splits, `sources/` (one interface for all data sources)
- `src/ctc/models/`: B0 persistence, B1 optical flow (pysteps LK + semi-Lagrangian); B2/B3/M1–M3 come later
- `src/ctc/eval/`: metrics, CI object scoring, harness (`run_eval.py`), plots
- `tests/`: metric hand-checks, synthetic generator, model shapes, split leakage
- `data/`, `results/` and `checkpoints/` are git-ignored
