# Data: Meteosat-9 SEVIRI IODC (Milestone 1)

Status (2026-11-20): access works and both download routes are verified on real scans (see "Raw-file
structure"). The pilot week runs through Data Tailor (`download.mode: tailor`, 3 parallel customisations).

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
| Val/Test Jun–Sep 2025, Michaung Dec 2023 | not finished: the run was stopped by Claude Code under low system memory | | |

**Consequence.** Full-disk downloads come to about 5 TB for the training seasons, which is infeasible (56 GB of disk free).
- **Bulk data uses Data Tailor** (server-side ROI + 4-band filter; `download.mode: tailor`).
- `native` mode (stream 153 MB → convert → delete) is only for the pilot week and the case studies.
- Fallback if Tailor quotas are too tight: byte-range reads of only the scan lines covering 3–30°N.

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
- Size measured on a stand-in week: about 230 MB per week of zarr, so about 1 GB per month.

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
- **Use one route for the whole dataset** (Tailor) so this residual never mixes into train/test differences.

## Reproduce
```bash
mingw32-make download-meteosat-dry      # pilot-week search report (no login)
mingw32-make download-static            # Natural Earth coastline for GIFs
# with EUMETSAT_KEY / EUMETSAT_SECRET set:
mingw32-make download-meteosat          # pilot week, native mode (100 GB streamed, ~0.5 GB kept)
mingw32-make preprocess gif eval-pilot
```
