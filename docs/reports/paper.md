# Chase the Cloud: Calibrated Generative Nowcasting of Indian Monsoon Convection from Meteosat-9 Infrared Imagery

<div class="authors">Ajay G · Akshat Ranjan</div>
<div class="affil">AIML Lab Experiential Learning, RV College of Engineering, Bengaluru · December 2026</div>

<div class="abstract" markdown="1">
**Abstract.** Monsoon thunderstorms over South India grow and decay within hours, faster than numerical weather
prediction can update. We study 0–3 h nowcasting of convective cloud from geostationary infrared imagery and ask
whether a *generative* model can give forecasts that are both realistic and honestly uncertain. Because INSAT-3DR/3DS
data were not accessible, we build an open pipeline on Meteosat-9 SEVIRI Indian Ocean Data Coverage (IODC) 10.8 µm
imagery at 15-min cadence, regridded to 0.1° over 65–95°E, 5–28°N. On a held-out test period (2–18 August 2025,
{{N_TEST}} forecasts) we compare persistence, optical-flow extrapolation, a deterministic UNet, and two rectified-flow
video generators that model the residual over the frozen UNet: one with a shared noise level (B3) and one with
per-frame noise levels and a pyramid sampling schedule (Diffusion Forcing, M1). Learned models cut the 60-min error
of optical flow by 35–38 %. The UNet has the lowest mean absolute error but keeps only 1 % of the observed
fine-scale power at 3 h; the generative ensembles keep 55–66 %, and reduce the fair CRPS by 28 % relative to the UNet.
Their raw ensembles are under-dispersed (spread–skill 0.7–0.8), but split-conformal calibration fitted on a separate
validation week gives 90 % prediction intervals whose test coverage stays within 88.4–91.6 % at every lead time,
meeting a ±3 % target. Per-frame noise (M1) and shared noise (B3) perform within 2 % of each other on CRPS; M1
produces sharper fields. A Wayanad landslide-night case study (29–30 July 2024), unseen in training, illustrates the
forecasts. New storms remain the main weakness; requiring at least two of the eight members to agree raises the
share of new storms detected from 9 % to 15 % and the object CSI by about 60 %. Code, configurations and an
interactive demo are released; satellite data are not redistributed.
</div>

## 1. Introduction

Deep convection drives most of the Indian summer monsoon's extreme rainfall. Its short life and small scale make
the first few hours the hardest to forecast: numerical models need hours to assimilate new observations, while the
storms that triggered the Wayanad (Kerala) landslides of 30 July 2024, which killed more than 200 people, developed
overnight within a few hours. Geostationary satellites observe these storms every 10–30 minutes. Cold cloud tops in
the thermal infrared (brightness temperature Tb below about 235 K) are a standard proxy for deep convection
[Machado et al. 1998], so *nowcasting the infrared image* is a useful step towards nowcasting the storms.

Classical satellite nowcasting extrapolates motion (optical flow, [Pulkkinen et al. 2019]); it cannot create new
storms and is blind to growth and decay. Deep deterministic models trained with pixel losses improve average errors
but blur the forecast, because the error-minimising prediction under uncertainty is an average of possible futures.
Generative models (GANs [Ravuri et al. 2021], diffusion [Leinonen et al. 2023]) instead sample sharp, plausible
futures; diffusion nowcasting of geostationary imagery has been shown for FengYun-4A, GOES and Meteosat IODC
[Ref. 18], the last of these deterministically. Published INSAT-based work over India uses LSTMs and optical
flow [Ref. 19].

This study was planned around INSAT-3DR/3DS imagery (ISRO hackathon problem "Chase the Cloud"); since MOSDAC access
was not available, we use the openly licensed Meteosat-9 IODC stream, which covers India at 15-min cadence. Our
contributions are:

1. **An open benchmark for monsoon convection nowcasting on Meteosat-9 IODC**: download, regridding and a shared
   evaluation harness with pointwise, categorical, probabilistic, spectral and convective-initiation (CI) metrics,
   strict date-based splits with a held-out test period, and day-block bootstrap confidence intervals.
2. **A residual rectified-flow video generator with per-frame noise levels (Diffusion Forcing [Chen et al. 2024])**
   that samples 8-member ensembles of the 3 h future on top of a frozen deterministic UNet, compared like-for-like
   with a shared-noise generator (B3).
3. **Split-conformal calibration** of the ensemble's prediction intervals and storm probabilities, fitted on a
   validation week and checked on the test period, meeting a ±3 % coverage target at every lead time.
4. **An extreme-event case study** (Wayanad, held out from training) and a Gradio demo for non-specialists.

We are not aware of earlier work reporting *calibrated, ensemble* generative nowcasts for the Indian monsoon; we
present this as a first study rather than a definitive priority claim, and list several planned components that we
did not complete in Section 7.

## 2. Data

**Imagery.** We use Meteosat-9 SEVIRI Level 1.5 IODC data (EUMETSAT collection EO:EUM:DAT:MSG:HRSEVIRI-IODC; satellite
at 45.5°E) [Schmetz et al. 2002]. Each 15-min full-disk scan is streamed, calibrated to brightness temperature, and
area-averaged from the native ~3 km grid onto a regular 0.1° grid over 65–95°E, 5–28°N (300 × 230 px; about 11 km per
pixel). Only the 10.8 µm window channel (IR_108) is used as model input and target. Missing scans are stored with a
validity mask on a regular 15-min timeline and are never interpolated. Over the east of the domain the viewing angle
reaches about 50°, so pixels are coarser and cloud tops are displaced by parallax (up to ~20 km); this is uncorrected.

**Splits.** Splits are by date with at least one day between them (unit-tested). Training uses three Julys
(2022–2024); the 25 Jul–5 Aug 2024 period around the Wayanad event is excluded from training. Model selection and
conformal calibration use 1–7 July 2025 (Val); all reported numbers use 2–18 August 2025 (Test), which was scored
only for this report. Table 1 lists the data.

<p class="tcap"><b>Table 1.</b> Meteosat-9 IODC data used (15-min IR 10.8 µm scans).</p>

{{TABLE_DATA}}

**Samples.** A sample is 8 context frames (2 h) and 12 target frames (3 h, leads 15–180 min). Training draws random
128 × 128 crops from 8,059 valid windows, oversampling windows with more cold cloud (weight ∝ cold fraction, floor 0.1).
Evaluation uses a fixed 128 × 128 tile (74–86.8°E, 8–20.8°N) covering Kerala, Karnataka, Tamil Nadu, Andhra Pradesh
and the western Bay of Bengal, with one forecast per hour: 164 Val and {{N_TEST}} Test forecasts. Tb is clipped to
180–320 K and normalised as (Tb − 250 K)/40 K; all metrics use Tb in kelvin.

## 3. Methods

**Baselines.** *B0 persistence* repeats the last valid frame. *B1 optical flow* estimates motion with pysteps'
Lucas–Kanade method and advects the last frame semi-Lagrangianly [Pulkkinen et al. 2019].

**B2 deterministic UNet.** A 2D UNet [Ronneberger et al. 2015] (base width 48, channel multipliers 1-2-4-4, two
residual blocks per level, 12.0 M parameters) takes the 8 context frames as channels and outputs the 12 future frames
as the change from the last observed frame, trained with an L1 loss. It is the expected sharp-on-average but blurry
baseline.

**Residual rectified-flow generators (B3, M1).** Both generators share one backbone: a conditional UNet (base width
64, multipliers 1-2-4-4, two blocks per level; 23.6 M trainable parameters) whose input is the noisy future frames,
the context frames and the frozen B2 forecast, with per-frame noise levels injected by FiLM [Perez et al. 2018]
through sinusoidal embeddings. Following residual corrective diffusion [Mardani et al. 2025], the generator models
the residual between the truth and the frozen B2 forecast, scaled per lead by its training-set standard deviation, so
B2 supplies the large-scale evolution and the generator supplies the detail and the spread B2 averages away. With
x₀ the scaled residual and ε ~ N(0, I), the rectified-flow / flow-matching objective [Liu et al. 2023; Lipman et al.
2023] trains the network v to predict ε − x₀ at x_t = (1 − t) x₀ + t ε, with t drawn from a logit-normal distribution
[Esser et al. 2024]. Sampling integrates from t = 1 to 0 with 20 Euler steps; every member is a separate sample.

- **B3 (shared noise)** draws one t per sample, shared by all 12 future frames, and samples them jointly.
- **M1 (Diffusion Forcing)** draws an independent t for every future frame during training [Chen et al. 2024]. At
  inference a pyramid schedule denoises nearer lead times first (each frame lags the previous one by one step), so
  later frames are generated conditioned on cleaner earlier frames. The same checkpoint can fill gaps by holding
  observed frames at t = 0 (implemented and unit-tested; not evaluated here).

**M4 conformal calibration.** For each model and lead time we take the central 90 % range of the ensemble (zero width
for deterministic models) and the score s = max(lo − y, y − hi) per pixel on Val (every 4th pixel). The calibrated
interval is [lo − c, hi + c], with c the ⌈(n + 1)(1 − α)⌉/n quantile of the Val scores (α = 0.1), as in conformalized
quantile regression [Romano et al. 2019; Angelopoulos & Bates 2023]. Storm probabilities P(Tb < 235 K) = k/M are
recalibrated per lead by histogram binning on Val (Laplace-smoothed observed frequency for each k). The guarantee is
marginal and assumes Val and Test are exchangeable; we check it empirically on Test.

**Training.** All models use AdamW, a linear warm-up and cosine decay to 10 % of the peak learning rate, batch 16,
gradient clipping at 1.0, EMA weights (decay 0.999) and fp16 mixed precision with gradient scaling on a single Kaggle
T4 GPU. B2: learning rate 3 × 10⁻⁴, 20,000 steps (2.1 h); the checkpoint with the lowest Val MAE at 60 min was kept
(step 10,000). B3 and M1: learning rate 2 × 10⁻⁴, 30,000 steps (5.1 h and 5.3 h); the checkpoint with the lowest Val
CRPS at 60 min (48 Val windows, 4 members, 10 steps) was kept (M1: step 14,000; B3: step 24,000). Training curves are in Figure 4. Seeds, configurations
and git hashes are recorded for every run.

## 4. Evaluation

All methods run through one harness on un-normalised Tb. Pointwise: MAE and RMSE of the ensemble mean. Categorical:
CSI, POD and FAR for Tb < 235 K and < 220 K with counts pooled over members, and the fractions skill score (FSS)
[Roberts & Lean 2008] at 10, 30 and 50 km. Probabilistic: fair CRPS [Ferro 2014] with 8 members (equal to MAE for
deterministic forecasts), spread–skill ratio with the finite-ensemble correction [Fortin et al. 2014], rank histograms,
reliability and Brier score of P(Tb < 235 K). Realism: radially averaged power spectra and the ratio of forecast to
observed power in the upper half of the wavenumbers (PSD-hf; 1 = as much fine-scale structure as observed).
Convective initiation (CI): connected cold objects (≥ 4 px) in the forecast that do not overlap any object advected
from the last context frame, matched to observed new objects within 30 km and ±30 min. Uncertainty: 95 % confidence
intervals from a day-block bootstrap (whole days resampled with replacement, the same days for every model, 2,000
resamples), since overlapping hourly windows within a day are strongly correlated.

## 5. Results

### 5.1 Accuracy and realism

Table 2 and Figure 1 summarise the Test results. All learned models clearly beat the baselines: one hour ahead the
UNet's MAE is 38 % below optical flow's and the generators' 35 % below. The UNet has the lowest MAE and the best
categorical scores, as expected of a model trained to minimise a pixel loss, but it does so by smoothing: by 180 min
it keeps only 1.4 % of the observed high-frequency power (Figure 3), and its forecasts look like a smeared average
(Figure 5). The generators give up 0.2–0.3 K of MAE but keep 55–66 % of the fine-scale power, comparable to or above
optical flow (42 %), which only moves the observed texture.

<p class="tcap"><b>Table 2.</b> Test results (2–18 Aug 2025, {{N_TEST}} forecasts on {{N_DAYS}} days). Generative models
use 8 members; CRPS equals MAE for deterministic forecasts. Bold: best per column. Brackets: 95 % day-block bootstrap
confidence interval. PSD-hf: forecast / observed power in the upper half of the wavenumbers.</p>

{{TABLE_MAIN}}

![**Figure 1.** Test scores by lead time: MAE of the ensemble mean (left), fair CRPS (centre) and CSI for
Tb < 235 K (right).](figures/fig_leads.png)

Once uncertainty counts, the ranking reverses: the generators' CRPS is 28–29 % below the UNet's at 60 min and
27 % below at 180 min, and both their raw and calibrated Brier scores for storm probability are the lowest of all
models (Table 4). Table 3 confirms with paired bootstrap intervals that the MAE, CRPS and CSI differences between
the generators and the UNet, in both directions, are larger than day-to-day sampling noise.

<p class="tcap"><b>Table 3.</b> Paired differences on Test (day-block bootstrap, 95 % CI). Negative MAE/CRPS and
positive CSI differences favour model A.</p>

{{TABLE_DIFFS}}

### 5.2 Calibration

The raw ensembles are under-dispersed: the spread–skill ratio falls from about 0.87 at 15 min to 0.7 at 180 min
(Figure 3c), and the raw central 90 % range of the 8 members contains the truth only 57–71 % of the time (65–69 % at
60 min; Figure 2b).
Conformal widening fitted on Val corrects this: on Test, the calibrated 90 % intervals of M1, B3 and B2 cover the
truth 88.4–91.6 %, 88.8–91.6 % and 87.6–91.4 % of the time across all 12 lead times, within the ±3 % target
(Table 4, Figure 2a). For the baselines coverage drifts below the target at long leads (persistence 85.1 %, optical
flow 85.9 % at 180 min), and their intervals are much wider (38–42 K vs 24–25 K at 60 min). The generators' storm
probabilities are already close to reliable before recalibration (Figure 2c); recalibration changes their Brier score
little, while it helps the deterministic models more.

<p class="tcap"><b>Table 4.</b> Probabilistic quality on Test. Coverage of nominal 90 % intervals: raw (ensemble
range) and after split-conformal calibration on Val.</p>

{{TABLE_PROB}}

![**Figure 2.** Calibration on Test. (a) Coverage of conformal 90 % intervals by lead time (green band: 87–93 %
target). (b) Raw ensemble range (dashed) vs conformal (solid) for the generators. (c) Reliability of the uncalibrated
P(Tb < 235 K) at 60 min.](figures/fig_calibration.png)

![**Figure 3.** Realism and spread on Test. (a) Radially averaged power spectra at 180 min. (b) Fraction of the
observed high-wavenumber power kept, by lead time. (c) Spread–skill ratio of the generative ensembles (1 = ideal).
](figures/fig_realism.png)

### 5.3 Convective initiation

New storms remain the hardest target (Table 5). Optical flow cannot create objects and the UNet rarely does.
Scored member by member, as the harness does, the generators match 8–9 % of the observed new objects, two to three
times the UNet's rate, but most of their predicted objects are false alarms (FAR 0.89–0.90): each member invents its
own new cells. We therefore also score a **consensus forecast**: the members' predicted births are merged (one
object per storm) and a new storm is forecast only where at least *k* of the 8 members predict one within 30 km and
±30 min. *k* is chosen on Val by the highest object CSI (*k* = 2 for both generators) and applied once to Test. The
consensus raises the hit rate to 14–15 % and the object CSI by about 60 % (B3: 0.052 → 0.083), while the FAR falls
only slightly (0.84–0.86). Larger *k* trades hits for fewer false alarms (B3 on Test: FAR 0.63 at *k* = 4, 0.49 at
*k* = 5); at *k* = 5, B3 catches more new storms than the UNet (4.1 % vs 3.2 %) with fewer false alarms (0.49 vs
0.60; point estimates). The share of agreeing members thus acts as a usable probability of a new storm, although
new-storm skill stays low in absolute terms.

<p class="tcap"><b>Table 5.</b> Convective-initiation objects on Test (Tb < 235 K, ≥ 4 px, matched within 30 km and
±30 min), re-scored in a separate run. "Each member": counts pooled over the 8 members; "≥ k of 8 agree": consensus
forecast, k chosen on Val. 95 % CIs by day-block bootstrap.</p>

{{TABLE_CIOBJ}}

### 5.4 Ablations

**Per-frame vs shared noise (M1 vs B3).** With the same backbone, data and training budget, the two generators are
within 2 % on CRPS and 1 % on MAE (Table 2, Table 3). B3 is slightly better on the pointwise and probabilistic
scores, and because the two are compared on the same forecasts the gap, though small, is statistically clear
(CRPS at 60 min −0.06 K, 95 % CI [−0.06, −0.05]; at 180 min −0.03 K [−0.06, −0.01]); M1 keeps more fine-scale power from 30 min onwards (0.66 vs 0.55 at 180 min, Figure 3b) and costs
about 50 % more sampling time because of the pyramid schedule (Table 6). On this task per-frame noise therefore buys
realism rather than accuracy; its main advantage is functional (gap filling and conditioning on any subset of frames
from one checkpoint), which we did not evaluate.

**Residual target.** A shorter preliminary M1 run that generated the change from the last observed frame instead of
from the UNet forecast (15,000 steps on 3,250 training windows) reached a Val MAE of 7.0 K and CRPS of 4.80 K averaged
over all leads, against 5.8 K and 3.9 K at 60 min for the residual-over-UNet models. The runs differ in data and length,
so this indicates, but does not isolate, the benefit of the UNet residual.

**Val vs Test.** Rankings and magnitudes agree between the validation week and the test period (Table 7), so model
selection on one July week transferred to August; categorical scores are higher on Test, where cold cloud was more
widespread.

<p class="tcap"><b>Table 6.</b> Cost. Generators include the frozen 12.0 M-parameter UNet; seconds per forecast are for
all members on a Kaggle T4. On the laptop CPU, M1 takes about 112 s for 8 members × 20 steps.</p>

{{TABLE_COST}}

<p class="tcap"><b>Table 7.</b> Validation (1–7 Jul 2025, 164 forecasts) vs Test, 60-min lead.</p>

{{TABLE_VAL}}

![**Figure 4.** Validation curves during training: UNet MAE at 60 min (left) and generator CRPS at 60 min on 48 Val
windows with 4 members (right).](figures/fig_training.png)

## 6. Case study: the Wayanad landslide night

On the night of 29–30 July 2024 persistent convection over the Western Ghats of Kerala produced the extreme rain that
triggered the Wayanad landslides around 1–4 am IST on 30 July. These dates lie in the buffer excluded from training.
Figure 5 shows the forecast issued at 23:30 IST on 29 July (18:00 UTC). Optical flow moves the existing storms
coherently but cannot change them; the UNet keeps the storms in roughly the right place but dissolves them into
smooth blobs; M1's members keep the storms' structure and intensity and differ from each other in their details, and
its storm-probability map follows the observed cold cloud over the Ghats and the band between Bengaluru and Chennai
through 3 h. Across the three Wayanad forecasts (20:30, 23:30 and 02:30 IST), M1 gave a storm probability of at least 0.5 to
80–86 % of the pixels that were observed to be stormy one hour later, and 57–70 % three hours later (Table 8). The
same holds for the four Test-period cases with the largest storm area.

![**Figure 5.** Wayanad, forecast issued 29 July 2024, 23:30 IST. Rows: lead time +60, +120, +180 min. Columns:
observed, optical flow, UNet, two M1 members, M1 storm probability (blue outline: observed Tb < 235 K). Triangle:
Wayanad. Contains modified EUMETSAT Meteosat-9 data.](case_figs/fig_case_wayanad.png)

<p class="tcap"><b>Table 8.</b> Case studies. Storm area: fraction of the tile with Tb < 235 K at +60 min. Last column:
share of observed storm pixels to which M1 gave P(Tb < 235 K) ≥ 0.5.</p>

{{TABLE_CASES}}

## 7. Limitations

- **Data volume and period.** Training uses three Julys (8,883 valid scans), about a quarter of the planned June–September
  seasons; validation is a single week and the test period 17 days of one August, so the confidence intervals reflect
  day-to-day variability within that period only. An out-of-season case (Cyclone Michaung, December 2023) was not run.
- **Inputs.** Only the 10.8 µm channel is used. Water-vapour channels, ERA5 environment fields (CAPE, column water,
  winds) and static fields, which are expected to matter most for convective initiation, were downloaded or
  planned but not used (planned ablation M3). There is no parallax correction.
- **Scope not completed.** The one-step CRPS generator (M2), quantitative gap-filling and 30→15-min temporal
  super-resolution scores, and rainfall verification against GPM IMERG were planned but not finished; we make no
  claims about them.
- **Convective initiation** scores are low for all methods; the member consensus improves CSI by about 60 %, but its false-alarm ratio stays high unless most members must agree, which costs hits.
- **Calibration** is marginal over pixels and forecasts; neighbouring pixels are correlated, and coverage on other
  seasons or regions is not guaranteed. Raw ensembles are under-dispersed, so the conformal step is required.
- **Brightness temperature, not rain.** Cold cloud tops are a proxy for convection; Tb < 235 K also flags thick
  anvils that may not rain heavily.

## 8. Conclusion

On held-out monsoon data, a deterministic UNet gives the lowest average error, but only a generative model gives
forecasts that look like real cloud fields and quantify their uncertainty. Residual rectified-flow generators on top
of the UNet cut the probabilistic error by about 28 %, keep most of the observed fine-scale structure, and, after
split-conformal calibration on a separate week, give 90 % intervals whose coverage stays within ±3 % at every lead
time to 3 h. Per-frame noise (Diffusion Forcing) matched shared noise in accuracy while producing sharper fields.
The clearest gap is convective initiation: member agreement improves new-storm skill by about 60 %, but most
predicted new storms are still false alarms; environmental conditioning (water vapour, CAPE, winds), more seasons, and
rainfall verification are the next steps.

**Code and data availability.** Code, configurations, tests and the demo are in the project repository. Meteosat-9
data are available from the EUMETSAT Data Store under EUMETSAT's licence and are not redistributed; the figures
contain modified EUMETSAT data. Coastlines: Natural Earth (public domain). **Compute:** Kaggle notebooks (NVIDIA T4).

## References

<div class="refs" markdown="1">

1. Angelopoulos, A. N., & Bates, S. (2023). Conformal prediction: a gentle introduction. *Foundations and Trends in Machine Learning*, 16(4).
2. Chen, B., Martí Monsó, D., Du, Y., Simchowitz, M., Tedrake, R., & Sitzmann, V. (2024). Diffusion Forcing: next-token prediction meets full-sequence diffusion. *NeurIPS*.
3. Esser, P., et al. (2024). Scaling rectified flow transformers for high-resolution image synthesis. *ICML*.
4. Ferro, C. A. T. (2014). Fair scores for ensemble forecasts. *Quarterly Journal of the Royal Meteorological Society*, 140, 1917–1923.
5. Fortin, V., Abaza, M., Anctil, F., & Turcotte, R. (2014). Why should ensemble spread match the RMSE of the ensemble mean? *Journal of Hydrometeorology*, 15, 1708–1713.
6. Leinonen, J., Hamann, U., Nerini, D., Germann, U., & Franch, G. (2023). Latent diffusion models for generative precipitation nowcasting with accurate uncertainty quantification. arXiv:2304.12891.
7. Lipman, Y., Chen, R. T. Q., Ben-Hamu, H., Nickel, M., & Le, M. (2023). Flow matching for generative modeling. *ICLR*.
8. Liu, X., Gong, C., & Liu, Q. (2023). Flow straight and fast: learning to generate and transfer data with rectified flow. *ICLR*.
9. Machado, L. A. T., Rossow, W. B., Guedes, R. L., & Walker, A. W. (1998). Life cycle variations of mesoscale convective systems over the Americas. *Monthly Weather Review*, 126, 1630–1654.
10. Mardani, M., et al. (2025). Residual corrective diffusion modeling for km-scale atmospheric downscaling. *Communications Earth & Environment*, 6.
11. Perez, E., Strub, F., de Vries, H., Dumoulin, V., & Courville, A. (2018). FiLM: visual reasoning with a general conditioning layer. *AAAI*.
12. Pulkkinen, S., et al. (2019). Pysteps: an open-source Python library for probabilistic precipitation nowcasting. *Geoscientific Model Development*, 12, 4185–4219.
13. Ravuri, S., et al. (2021). Skilful precipitation nowcasting using deep generative models of radar. *Nature*, 597, 672–677.
14. Roberts, N. M., & Lean, H. W. (2008). Scale-selective verification of rainfall accumulations from high-resolution forecasts of convective events. *Monthly Weather Review*, 136, 78–97.
15. Romano, Y., Patterson, E., & Candès, E. (2019). Conformalized quantile regression. *NeurIPS*.
16. Ronneberger, O., Fischer, P., & Brox, T. (2015). U-Net: convolutional networks for biomedical image segmentation. *MICCAI*.
17. Schmetz, J., et al. (2002). An introduction to Meteosat Second Generation (MSG). *Bulletin of the American Meteorological Society*, 83, 977–992.
18. Brief refs 5–7: Four-hour thunderstorm nowcasting using a deep diffusion model of satellite data (FengYun-4A), arXiv:2404.10512; Deterministic nowcasting of geostationary IR brightness temperature using a 3D U-Net diffusion model (Meteosat IODC), *Scientific Reports* (2025); How to use score-based diffusion in earth system science: a satellite nowcasting example (GOES), arXiv:2505.10432.
19. An LSTM-based model for the prediction of INSAT-3DR satellite images for nowcasting (2026). *MAUSAM*, 77(3).

</div>
