# Chase the Cloud: working notes for Claude Code

Spec: `docs/brief.pdf` (original, INSAT-based). Data plan in force: `docs/plan_meteosat.md`
(**Meteosat-9 SEVIRI IODC instead of INSAT**, ERA5 environment, GPM IMERG rain, static fields).
Work milestone by milestone; stop after each one and report. Ask before changing scope, novelty
claims or the train/val/test split.

## Hard constraints (brief §3, adapted)
- Hardware: laptop GPU with 8 GB VRAM (the brief says RTX 5060; this dev machine has a GTX 1050 4 GB).
  Long runs go to Kaggle (16 GB) or a college GPU. Code must be device-agnostic with resumable checkpoints.
- Model budget ≤ 60M params; bf16 autocast; gradient checkpointing; grad accumulation; 128×128 crops.
- Stack: Python 3.11 (`.venv`), PyTorch 2.x (Milestone 2+), numpy/scipy, pysteps, xarray+zarr,
  satpy/pyresample/eumdac (Milestone 1), OpenCV, matplotlib, pytest. Plain YAML configs in `configs/`.
- Reproducibility: fixed seeds; every run writes config.yaml + meta.json (git hash) + metrics.json.
- Secrets only via env: `EUMETSAT_KEY`, `EUMETSAT_SECRET`, `CDSAPI_KEY`, Earthdata via `~/.netrc`.
  Never write credentials to the repo.

## Evaluation harness (brief §7): every method goes through it
`python -m ctc.eval.run_eval --model <a,b> --data <synthetic|meteosat_iodc> --split <val|test>`
writes `results/<run>/metrics.json`, `per_lead.csv` and plots. Leads are 15–180 min. All metrics use un-normalised Tb (K).
- Pointwise: MAE, RMSE (ensemble mean)
- Categorical: CSI/POD/FAR at Tb < 235 K and < 220 K (counts pooled over members); FSS at
  10/30/50 km (= 1/3/5 px on the 0.1° grid)
- Probabilistic: fair CRPS, spread–skill (finite-M corrected), rank histogram, reliability + Brier for P(Tb<235 K)
- Realism: radially averaged PSD; `psd_hf_ratio` (forecast/obs power in the upper half of wavenumbers), `psd_lsd`
- CI: new cold objects (area ≥ 4 px) that don't overlap advected context objects, matched within
  30 km / ±30 min. On synthetic data, scored against the generator's logged births.
- Rain (Milestone 1b): Tb→rain vs IMERG. Cost: params, peak VRAM, seconds per forecast.
- The real-data Test split is locked behind `--final`. Use it only for the final report.

## Milestones (plan §6)
| # | Milestone | Done when |
|---|---|---|
| 0 | Skeleton, synthetic data, harness, B0/B1 | `make test` passes; `make eval-synth` prints table |
| 1 | Meteosat pilot week (1–7 Jul 2025) download + preprocess | 672 frames in zarr + valid mask; docs/data.md; GIF; dry-run counts |
| 1b | ERA5 + IMERG + static on the same grid | overlays line up |
| 2 | B2 UNet + B3 flow-matching video | beat B0/B1 MAE@60 on Val; B3 spectra closer than B2 |
| 3 | M1 Diffusion Forcing | forecast / gap-fill / super-res from 1 ckpt; residual ablation |
| 4 | M2 CRPS generator + M3 conditioning | ablation + laptop runtime tables |
| 5 | M4 conformal + fusion + case studies | coverage ±3% on Test; Wayanad/Michaung GIFs |
| 6 | Demo + report | Gradio app; final table with CIs |
Rule: experiments run ≤ 6 h on the laptop, otherwise label them "Kaggle run".

## Commands
Windows: `mingw32-make <target>` (no GNU make installed); Linux/Kaggle: `make <target>`.
`setup`, `test`, `synth`, `eval-synth`; later `download-meteosat`, `download-env`, `download-rain`, `preprocess`, `train`, `eval`.
