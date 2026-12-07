New-storm (CI) objects on Test: 404 forecasts, 17 days; 95% CI by day-block bootstrap (B=2000). k chosen on Val (highest CSI).

| Model | Scoring | Hit rate | False-alarm ratio | CSI | Predicted / observed |
|---|---|---|---|---|---|
| Persistence | single forecast | 0.020 [0.016, 0.024] | 0.951 [0.941, 0.960] | 0.014 [0.012, 0.017] | 2886 / 7083 |
| Optical flow | single forecast | 0.000 [0.000, 0.000] | – [–, –] | 0.000 [0.000, 0.000] | 0 / 7083 |
| UNet (B2) | single forecast | 0.032 [0.028, 0.036] | 0.596 [0.553, 0.635] | 0.030 [0.026, 0.034] | 554 / 7083 |
| B3 (shared noise) | each member (as before) | 0.087 [0.082, 0.092] | 0.885 [0.878, 0.891] | 0.052 [0.049, 0.055] | 42809 / 56664 |
| B3 (shared noise) | ≥ 2 of 8 members agree | 0.148 [0.135, 0.159] | 0.842 [0.833, 0.850] | 0.083 [0.078, 0.088] | 6594 / 7083 |
| M1 (per-frame noise) | each member (as before) | 0.081 [0.074, 0.086] | 0.901 [0.893, 0.907] | 0.047 [0.043, 0.049] | 45948 / 56664 |
| M1 (per-frame noise) | ≥ 2 of 8 members agree | 0.140 [0.126, 0.151] | 0.864 [0.853, 0.873] | 0.074 [0.069, 0.079] | 7260 / 7083 |

Val sweep: CSI (false-alarm ratio) when at least k members must agree.

| Model | k=1 | k=2 | k=3 | k=4 | k=5 | k=6 | k=7 | k=8 |
|---|---|---|---|---|---|---|---|---|
| B3 (shared noise) | 0.064 (0.926) | 0.089 (0.834) | 0.073 (0.742) | 0.053 (0.611) | 0.037 (0.465) | 0.023 (0.368) | 0.013 (0.241) | 0.004 (0.154) |
| M1 (per-frame noise) | 0.052 (0.942) | 0.073 (0.877) | 0.066 (0.795) | 0.048 (0.675) | 0.032 (0.528) | 0.019 (0.427) | 0.011 (0.271) | 0.005 (0.105) |
