# Chase the Cloud: plan using Meteosat IODC (no INSAT)

## Context
`chase_the_cloud_brief.pdf` describes generative 0–3 h nowcasting of monsoon convection, built around INSAT-3DR/3DS data from MOSDAC. MOSDAC access isn't available, so this plan swaps every INSAT product for an open equivalent. It keeps the brief's methods (B0–B3, M1–M4), its evaluation harness and its milestone discipline. It also changes the novelty claims where the new data forces it. The repo goes into `C:\Users\HP\aimlel\` with the brief copied to `docs/brief.pdf`. Same rule as the brief: work milestone by milestone and stop after each one to report.

## 1. Data swap

| Brief (INSAT) | Replacement | Access |
|---|---|---|
| 3RIMG_L1C TIR1 (30-min) | **Meteosat-9 SEVIRI IODC L1.5** (sat at 45.5°E, **15-min**, 12 channels). Collection `EO:EUM:DAT:MSG:HRSEVIRI-IODC` (**VERIFY** with `eumdac describe`) | EUMETSAT Data Store, free account, `eumdac` CLI |
| TIR1 + WV | Inputs: IR_108 (target), WV_062, WV_073, IR_120. Split-window and WV−IR differences flag deep and overshooting convection | same files |
| 3SIMG (3DS) fusion | Real 30→15-min temporal super-resolution test. Stretch: Meteosat-9 + **Himawari-9** (10-min) fusion over the Bay of Bengal | Himawari: AWS `noaa-himawari9`, anonymous |
| L2P_IRW/WVW AMVs | **ERA5** u/v at 850/500/200 hPa, **CAPE, TCWV**, hourly 0.25°. Optional ablation: EUMETSAT IODC AMV (BUFR) | Copernicus CDS (`cdsapi`) |
| L2B IMC/HEM rain | **GPM IMERG V07 Final**, half-hourly 0.1°. IMD daily gridded 0.25° for the case studies | NASA GES DISC (Earthdata login) |
| (none) | Static fields: elevation (ETOPO 2022), land-sea mask, lat/lon, solar zenith + local-time sin/cos | one-off download |

**Why this gives better results:** 15-min cadence means about 4× more frames per season than INSAT's 30-min. The extra channels help, and CAPE/TCWV plus diurnal and orography fields are the main drivers of convective initiation (CI), which is the hardest metric.

**Facts to VERIFY at Milestone 1:**
- IODC collection ID and the channel names after `satpy` load.
- Data Tailor NetCDF/ROI support for IODC.
- Meteosat-9 IODC is still running for 2025 (it was in 2022–2025; there were outages in Jul 2023 and on 25 Jul 2025, which get masked).
- Effective pixel size over the east of the domain. Viewing angle is about 50–58° at 90°E, so pixels there are about 5–6 km and parallax is about 20 km. Parallax correction is applied only when comparing to IMERG, never to model inputs.

## 2. Revised novelty claims (to confirm with you)
Ref [6] in the brief already ran *deterministic* diffusion on Meteosat IODC, so claim C2 has to narrow.
- **C1** Diffusion Forcing: one checkpoint does forecasting, gap-filling of real missing scans, and 30→15-min temporal super-resolution scored against real 15-min truth. The Himawari cross-sensor fusion is a stretch goal.
- **C2** First *probabilistic, calibrated, ensemble* generative nowcasting of Indian-monsoon convection (**VERIFY** the region and evaluation in [6]).
- **C3** One-step CRPS generator (FGN-style). Unchanged.
- **C4** Conditioning on the NWP environment (winds, CAPE, TCWV) plus multiple WV channels. Ablation: satellite AMVs.
- **C5** CI scoring + conformal calibration. Unchanged.
- **C6** Validation against IMERG and IMD rainfall, plus case studies (Wayanad Jul 2024, Michaung Dec 2023).

## 3. Grid, domain, splits
- **Grid:** regular 0.1° lat-lon over **65–95°E, 5–28°N** (300×230). Training draws random 128×128 crops, which acts as augmentation. Evaluation uses a fixed tile at **74–86.8°E, 8–20.8°N**, which contains Wayanad (76.1°E) and Michaung's landfall (80°E), plus a sliding-window pass over the full domain.
- FSS neighbourhoods change to 1/3/5 px (≈11/33/55 km), since 4 km is smaller than one pixel.
- **Normalisation:** same as the brief for IR_108. Each WV/IR channel gets its own (mean, std) computed from Train only.
- **Splits** (≥1-day gaps, enforced by `test_split_leakage.py`):

| Split | Period |
|---|---|
| Pilot | 1–7 Jul 2025 (672 frames), debugging only |
| Train | Jul–Sep 2022, Jun–Sep 2023, Jun–Sep 2024 (exclude 25 Jul–5 Aug 2024) |
| Val | Jun–Jul 2025 (model selection, conformal calibration) |
| Test | Aug–Sep 2025, touched only once, at the end |
| Case studies | Wayanad 29–31 Jul 2024; Michaung 2–5 Dec 2023 (out of season) |

- **ERA5 caveat:** reanalysis has seen some observations after t0. Use the last ERA5 hour at or before t0, and record this as a limitation. On Test only, run an honesty ablation that uses the latest **GFS** forecast actually available at t0 (AWS `noaa-gfs-bdp-pds`, fetched with Herbie).

## 4. Download and preprocessing (replaces brief §4.2 and §4.4)
- **Credentials:** env vars only, never in the repo: `EUMETSAT_KEY`/`EUMETSAT_SECRET`, `CDSAPI_KEY`, Earthdata via `~/.netrc`.
- `scripts/download_meteosat.py`
  - Uses `eumdac` with a **Data Tailor chain**: ROI crop, the 4 IR/WV channels, NetCDF4 output. That's about 5 MB per frame instead of about 250 MB for a full-disk `.nat` file.
  - Idempotent per day, has a dry-run mode (search plus count and size), stops on the first auth error, and backs off on quota errors.
  - Fallback if Tailor isn't usable for IODC: stream full `.nat` files, then crop and delete each one right after conversion (Kaggle or college machine).
- `scripts/download_era5.py`, `download_imerg.py`, `download_static.py`: one month per request.
- `scripts/inspect_sample.py`: dumps the NetCDF/`.nat` structure into `docs/data.md`. Nothing gets hard-coded before this is done.
- `scripts/preprocess.py`
  - `satpy` (`seviri_l1b_native` / `seviri_l1b_nc` readers) gives calibrated brightness temperature (K).
  - `pyresample` area-average to the 0.1° grid.
  - Writes monthly zarr: `tb`, `wv062`, `wv073`, `ir120`, `valid[time]`, UTC timestamps.
  - Builds a regular 15-min timeline where missing frames are masked, never interpolated.
- `src/ctc/data/env.py`: ERA5 regridded to 0.1° and indexed to t0. `rain.py`: IMERG on the same grid, for verification only.
- `src/ctc/data/sources/`: a `Source` interface (`meteosat.py`, `himawari.py`, `synthetic.py`) so INSAT can be added later without other changes.

## 5. Methods
Same as brief §6, with these changes:
- **B0/B1/B2/B3:** unchanged. B1 (pysteps Lucas–Kanade + semi-Lagrangian advection) is also the physics prior.
- **M1 Diffusion Forcing:** T=16 at 15 min, i.e. 8 context frames (2 h) and 12 future frames (3 h).
  - Rectified-flow loss with a separate noise level t_i per frame; missing frames are masked out of the loss.
  - Inference modes: forecast with a pyramid schedule, gap-fill, and super-resolution (odd slots masked).
  - Physics-residual on/off ablation.
- **M2 CRPS generator:** fair CRPS with M=4 members, plus a small spectral loss term. This is the laptop real-time model.
- **M3 conditioning ablation:** none / +WV channels / +ERA5 (u, v) / +CAPE & TCWV / +static. Environment fields go in through FiLM plus extra input channels.
- **M4:** spread–skill, rank histograms, and split-conformal calibration on Val for P(Tb<235 K) and prediction intervals. Target is Test coverage within ±3% of nominal.
- **Training hygiene:**
  - EMA weights, bf16, gradient checkpointing, resumable checkpoints, device-agnostic code.
  - Day-block bootstrap 95% confidence intervals on every metric in the final table.
  - Oversample convective windows during training: weight each window by the fraction of pixels with Tb<235 K.
- **Budget:** ≤60M params; 8 GB laptop runs ≤6 h, and anything longer is labelled a "Kaggle run".

## 6. Milestones
| # | Milestone | Done when |
|---|---|---|
| 0 | Skeleton, synthetic generator, harness, B0/B1 (brief §5, §7) | `make test` passes (metric tests checked against hand-computed values); `make eval-synth` prints the table |
| 1 | Meteosat pilot week: download + preprocess | 672 frames in zarr with valid mask; `docs/data.md` written; GIF looks right; dry-run reports counts and sizes |
| 1b | ERA5, IMERG, static data on the same grid | Overlay plots line up; IMERG parallax check done |
| 2 | Full download, then B2 + B3 | Both beat B0/B1 on MAE at 60 min (Val); B3's spectrum is closer to observed than B2's |
| 3 | M1 Diffusion Forcing | All 3 modes run from 1 checkpoint; full metric table vs B3; residual ablation done |
| 4 | M2 + M3 | Conditioning ablation table; laptop runtime table |
| 5 | M4 + super-resolution/fusion + case studies | Coverage ±3%; Wayanad/Michaung GIFs (IST timestamps) |
| 6 | Demo (Gradio) + report | App runs locally; final table with CIs; limitations section (ERA5 leakage, view angle) |

## 7. Repo layout delta (brief §8, otherwise unchanged)
- `scripts/`: `download_meteosat.py`, `download_era5.py`, `download_imerg.py`, `download_static.py`, `inspect_sample.py`, `preprocess.py`
- `cross_calibrate.py` becomes a stretch item (Himawari↔Meteosat).
- `src/ctc/data/`: `sources/`, `env.py`, `static.py`
- Extra deps: `eumdac`, `satpy`, `pyresample`, `cdsapi`, `herbie-data`, `earthaccess`
- Makefile: add `download-meteosat`, `download-env`, `download-rain`
- `CLAUDE.md` copies brief §3, §7, §9 with these changes applied.

## 8. Verification
- `make test`: metrics, synthetic data, shapes, split leakage, plus an env-alignment test (ERA5 time is at or before t0).
- `make eval-synth`: B0/B1 table; CI metric checked against the logged synthetic births.
- After Milestone 1, a visual GIF check and sanity checks: Tb in [180, 320] K, cold-cloud fraction follows the diurnal cycle.
- After each milestone, `run_eval.py --split val` writes `results/<run>/metrics.json` with config + git hash. Test runs only at Milestone 6.

## First execution step (once approved)
Milestone 0 only, as brief §11 says: layout, CLAUDE.md, synthetic generator, harness, B0/B1, `make test` + `make eval-synth`. No downloads until you confirm (they need your EUMETSAT, CDS and Earthdata accounts).
