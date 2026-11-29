# Data: Meteosat-9 SEVIRI IODC (Milestone 1)

Status (2026-11-21): **pilot week done.** All 672 slots of 1–7 Jul 2025 were downloaded on Kaggle (native
route, 3 workers, 62 min, 0 failures) into `data/zarr/meteosat_iodc/2025-07.zarr`. See "Pilot week" below.
Bulk months run on Kaggle with `kaggle/ctc_download_month.ipynb` (one month per run, about 4.5 h).

## Verified from the EUMETSAT Data Store (public browse/search API, no login)
| Item | Value |
|---|---|
| Collection | `EO:EUM:DAT:MSG:HRSEVIRI-IODC` (High Rate SEVIRI L1.5, Indian Ocean) |
| Related IODC collections | `EO:EUM:DAT:MSG:CTH-IODC` (cloud-top height, for parallax), `EO:EUM:DAT:MSG:CLM-IODC` (cloud mask) |
| Platform | `MSG2` = Meteosat-9, at 45.5°E, for every product checked (Jul 2022 – Jul 2025) |
| Cadence | 15 min; product id carries scan end time, e.g. `MSG2-SEVI-MSG15-0100-NA-20250701015741...` = slot 01:45 UTC |
| Product | zip containing `<id>.nat` (native L1.5 full disk) + `manifest.xml`; mean size **153 MB** |
| Download | `.../download/1.0.0/collections/<coll>/products/<id>` (token required); single entries via `entry?name=<id>.nat`; byte ranges supported by `eumdac Product.open(chunk=...)` |

### Catalogue coverage (dry-run, `docs/reports/dryrun_*.json`)
| Period | Products / expected slots | Missing | Raw size (full disk) |
|---|---|---|---|
| Pilot 1–7 Jul 2025 | 672 / 672 | 0 | 100 GB |
| Train Jul–Sep 2022 | 8 829 / 8 832 | 3 (9–10 Aug) | 1.33 TB |
| Train Jun–Sep 2023 | 11 667 / 11 712 | 45 (35 on 21 Jul 2023: Met-9 safe-mode outage) | 1.74 TB |
| Train Jun–Sep 2024 | 11 705 / 11 712 | 7 | 1.75 TB |
| Val Jun–Jul 2025 | 5 856 / 5 856 | 0 | 874 GB |
| Test 2 Aug – 30 Sep 2025 | 5 755 / 5 760 | 5 | 854 GB |
| Case Wayanad 29–31 Jul 2024 | 288 / 288 | 0 | 43 GB |
| Case Michaung 2–5 Dec 2023 | 384 / 384 | 0 | 57 GB |

Every product in every period is `MSG2` (Meteosat-9); there are no duplicate slots. Dry-run log (2026-11-21):
`results/logs/dry_run_counts.txt`.

**Consequence.** Full-disk downloads come to about 5 TB for the training seasons, far beyond the laptop.
They are streamed instead: each scan is downloaded, cropped to the grid and deleted, so only about 1 GB of
raw data exists at a time, and only the zarr (about 1.3 GB per month) is kept.

**Route choice (Kaggle benchmark, 2026-11-21, same 9 scans of 1 Jul 2022):**

| Route | Workers | s / scan | One month (2 976 scans) |
|---|---|---|---|
| Data Tailor | 3 | 31.0 | 25.6 h |
| native (stream, crop, delete) | 1 | 21.3 | 17.6 h |
| **native** | **3** | **5.4** | **4.5 h** |

Tailor vs native IR_108 MAE on those scans: 0.030–0.036 K. **All months use the native route with 3 workers
on Kaggle** (`download.mode: native`); one month fits in one Kaggle session (12 h limit). The Tailor route
stays in the code, verified, as a fallback for machines with little bandwidth or disk.

## Viewing geometry over the domain (computed, `ctc.data.meteosat`)
| Location | VZA (°) | Native pixel E-W × N-S (km) | Parallax of a 12 km cloud top (km) |
|---|---|---|---|
| Grid NW corner (65E, 28N) | 39.1 | 3.4 × 3.8 | 10 |
| Wayanad (76.1E, 11.6N) | 37.9 | 3.8 × 3.2 | 9 |
| Chennai / Michaung (80.3E, 13.1N) | 42.8 | 4.1 × 3.3 | 11 |
| Eval-tile east edge (86.8E, 14N) | 49.8 | 4.7 × 3.4 | 14 |
| Kolkata (88.4E, 22.6N) | 54.5 | 5.0 × 4.0 | 17 |
| Grid SE corner (95E, 5N) | 57.0 | 5.9 × 3.3 | 18 |

- The domain is well inside the disk (VZA < 60° everywhere). Native sampling is ≤ 6 km, so every 0.1° (~11 km) cell averages at least 4 native pixels. The test `test_area_average_on_seviri_geos_projection` confirms every cell is filled on the true geos grid.
- Parallax is 9–18 km, i.e. 1–1.6 grid cells, displaced away from the satellite (toward the E/NE). It is corrected **only** when comparing against IMERG (Milestone 1b, using CTH-IODC), never on model inputs.

## Grid and storage
- Regular lat/lon grid at 0.1°, 65–95°E × 5–28°N, 230 × 300 cells; row 0 is the north edge.
- Eval tile 74–86.8°E × 8–20.8°N (128 × 128). It contains Wayanad and Michaung's landfall.
- Interim: one `.npz` per slot (`data/interim/meteosat_iodc/YYYY/MM/DD/YYYYmmddTHHMM.npz`).
- Monthly zarr v2 (`data/zarr/meteosat_iodc/YYYY-MM.zarr`):
  - Variables `tb` (IR_108), `wv062`, `wv073`, `ir120`, stored uint16 at 0.01 K with 0 = missing.
  - Also `valid[time]`, `platform[time]` and `vza[y, x]`.
- Regular 15-min timeline: missing slots are masked, never interpolated.
- A frame is valid when ≥ 98% of pixels are finite and Tb lies within (150, 350) K.
- Size measured on the real pilot week: 301 MB (58 files), so about 1.3 GB per month and about 15 GB for all
  training, Val and Test months.
- Tb is clipped to 180–320 K before storing (hot desert surfaces can reach about 332 K in IR_108; the
  model's normalisation clips at 320 K anyway).

## Raw-file structure (verified 2026-11-20 on real scans)
Access needs the free **"Meteosat > 1 hr latency & Metop"** licence (server name `GeneralLicense`; `NRTLicense`
is the < 1 h one). CTH-IODC and CLM-IODC need no licence.

**Native (.nat, full disk):** 271 MB per scan, about 60–80 s to download here.
- satpy `seviri_l1b_native` datasets: HRV, IR_016, IR_039, IR_087, IR_097, IR_108, IR_120, IR_134, VIS006, VIS008, WV_062, WV_073.
- Platform "Meteosat-9", start/end = repeat-cycle slot (e.g. 06:00–06:15).
- On 1 Jul 2025 06:00 UTC, IR_108 on the grid spans 192–320 K, 14% of cells < 235 K, every cell filled (≥ 4 pixels).

**Data Tailor (`HRSEVIRI`, netcdf4, ROI 3–30N 63–97E, bands 5/6/9/10):** about 15 MB and 90–110 s per scan.
- Variables `channel_5/6/9/10` = **effective radiances** (mW m-2 sr-1 (cm-1)-1), not Tb; fill value -1000.
- Coordinates are geos `x`/`y` in metres (y ascending, row 0 = south); **no lat/lon**.
- The `x`/`y` spacing is slightly wrong (2999.2 / 2999.7 m instead of 3000.4 m), so pixels drift up to about 1 pixel across the crop.
- Times are in `EPCT_start_sensing_time` / `EPCT_stop_sensing_time`, and the platform is in `EPCT_product_name` (MSG2 = Meteosat-9).
- The reader converts radiance → Tb with satpy's official coefficients and places pixels on the true SEVIRI lattice at
  column `537 + i`, row `104 + j` (× 3000.403 m). Those offsets were fitted for this ROI, and any other ROI raises an error.

**Tailor vs native, same scans:**

| Scan (1 Jul 2025, UTC) | IR_108 bias | IR_108 MAE | Cells off by > 1 K |
|---|---|---|---|
| 06:00 | +0.005 K | 0.022 K | n/a |
| 18:00 | +0.004 K | 0.029 K | 564 of 69 000 (0.8%) |

- WV channels agree to 0.008–0.016 K MAE.
- The > 1 K cells sit almost all in the far SE corner (about 94–95E, 5–7N, steepest view, outside the eval tile), with mixed signs.
- Before the lattice fix, using the file's own x/y gave 1.8 K MAE.
- **Use one route for the whole dataset** (native, chosen on speed; see above) so this residual never mixes
  into train/test differences.

## Pilot week, 1–7 Jul 2025 (Milestone 1)
- 672 / 672 slots, 0 gaps, 0 NaN cells, every frame valid; platform Meteosat-9 throughout.
- IR_108 spans 181.6–320 K (clipped); 18.0% of cells are colder than 235 K (active monsoon week).
- One scan (1 Jul 20:00 UTC) carries a "quality flag not OK" header warning, but its field is consistent
  with its neighbours (domain-mean Tb 262.0 K vs 262.1 / 261.9 K); kept.
- GIF: `results/pilot_2025-07-01.gif` (24 h, IST stamps, 235 K contour, eval tile, Wayanad/Chennai markers);
  coastlines line up with the land/sea Tb contrast.
- Baselines on the pilot week (eval tile, 164 forecast windows; `mingw32-make eval-pilot`):

| Model | MAE@15 | MAE@60 | MAE@120 | MAE@180 | CSI235@60 | CSI235@180 | FSS235 30 km @60 |
|---|---|---|---|---|---|---|---|
| B0 persistence | 4.22 | 9.13 | 12.19 | 14.07 | 0.557 | 0.352 | 0.839 |
| B1 optical flow | 3.56 | 8.44 | 11.74 | 13.80 | 0.593 | 0.374 | 0.856 |

  Optical flow beats persistence at every lead, but by only 0.3–0.7 K. Neither predicts convective
  initiation (persistence: 1% hit rate; optical flow: 0 predicted), which is the gap the generative models
  target. These are pilot-week numbers only, not the final Val numbers.

## Milestone 1b: ERA5, IMERG, static (2026-11-29)
Config `configs/data/env.yaml`. Periods = every split/case range cut into calendar months (16 periods;
`ctc.data.splits.download_periods`).

**IMERG V07 Final, half-hourly** (`scripts/download_imerg.py`, `ctc.data.rain`):
- IMERG cell centres coincide with ours, so the domain is an exact cut-out (lon index 2450–2749,
  lat index 950–1179), fetched through GES DISC OPeNDAP: 56 KB per half hour instead of the 7.6 MB global
  file, about 1 min per day with 4 threads (about 30 min per month). Verified against the full HDF5:
  identical values (max 42.67 mm/h, wet fraction 0.2206 on 1 Jul 2025 06:00).
- Store `data/zarr/imerg/YYYY-MM.zarr`: `precipitation` (time, y, x) mm/h, row 0 = north, `valid`;
  time = start of the half hour. Pilot week: 336/336 half-hours.
- Verification only, never a model input.

**ERA5 hourly** (`scripts/download_era5.py`, `ctc.data.env`): CAPE, TCWV, u/v at 850/500/200 hPa,
licence CC-BY. Stored at native 0.25° over exactly the grid box (93 × 121), regridded bilinearly to 0.1°
on load. A sample at t0 uses the last ERA5 hour ≤ t0 (`era5_hour_for`, tested).

**Static:** ETOPO 2022 elevation and land fraction, `data/static/static_0p1deg.npz` (see above).

**Alignment check** (`mingw32-make check-env`, `results/milestone1b/`):
- Overlay of Tb, IMERG rain contours, ERA5 TCWV/850 hPa wind and static fields: rain sits on the cold
  cloud, and the land-fraction 0.5 line follows the coastline.
- Parallax check over the pilot week (336 half-hours): CSI between cold cloud (Tb < 220 K) and rain
  ≥ 1 mm/h, with the rain shifted by up to ±4 cells. Best shift is 0 cells (CSI 0.341); every shift
  within ±1 cell scores 0.331–0.338. So rain and cloud agree to better than one cell (11 km). Geometry
  predicts cloud tops about 1 cell east/north of the rain; westward anvil spread under the monsoon
  upper-level easterlies offsets part of that. No parallax correction is applied at 0.1°; the case-study
  rain verification can still apply the CTH-based one.

## Reproduce
```bash
mingw32-make download-meteosat-dry      # pilot-week search report (no login)
mingw32-make download-static            # Natural Earth coastline for GIFs
# with EUMETSAT_KEY / EUMETSAT_SECRET set:
mingw32-make download-meteosat          # pilot week, native mode (100 GB streamed, ~0.3 GB kept)
mingw32-make preprocess gif eval-pilot
```
On Kaggle: `kaggle/ctc_download_month.ipynb` (set the month, *Save & Run All*), then fetch the zarr with
`kaggle kernels output <user>/<notebook> -p <dir>` (needs `KAGGLE_API_TOKEN` or `~/.kaggle/kaggle.json`).
