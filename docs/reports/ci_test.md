404 forecasts on 17 days; 95% CI by day-block bootstrap (B=2000)

| model | mae@60 | mae@180 | crps@60 | crps@180 | csi_235@60 | csi_235@180 |
|---|---|---|---|---|---|---|
| persistence | 9.91 [9.35, 10.47] | 16.09 [15.12, 17.08] | 9.91 [9.35, 10.47] | 16.09 [15.12, 17.08] | 0.60 [0.56, 0.64] | 0.40 [0.35, 0.45] |
| flow_b3_res | 5.63 [5.33, 5.93] | 10.59 [10.04, 11.18] | 3.85 [3.64, 4.05] | 7.47 [7.06, 7.90] | 0.72 [0.69, 0.74] | 0.51 [0.45, 0.55] |
| flow_m1_res | 5.67 [5.38, 5.97] | 10.63 [10.06, 11.22] | 3.90 [3.70, 4.11] | 7.50 [7.08, 7.94] | 0.72 [0.69, 0.74] | 0.50 [0.45, 0.54] |
| unet_b2 | 5.40 [5.11, 5.69] | 10.29 [9.71, 10.88] | 5.40 [5.11, 5.69] | 10.29 [9.71, 10.88] | 0.77 [0.75, 0.79] | 0.56 [0.50, 0.60] |
| optflow | 8.72 [8.19, 9.26] | 15.37 [14.33, 16.41] | 8.72 [8.19, 9.26] | 15.37 [14.33, 16.41] | 0.65 [0.61, 0.68] | 0.43 [0.38, 0.47] |

| paired difference | estimate [95% CI] | CI excludes 0 |
|---|---|---|
| unet_b2 - persistence: mae@60 | -4.51 [-4.82, -4.21] | yes |
| unet_b2 - persistence: mae@180 | -5.80 [-6.23, -5.35] | yes |
| unet_b2 - persistence: crps@60 | -4.51 [-4.82, -4.21] | yes |
| unet_b2 - persistence: crps@180 | -5.80 [-6.23, -5.35] | yes |
| unet_b2 - persistence: csi_235@60 | 0.17 [0.16, 0.19] | yes |
| unet_b2 - persistence: csi_235@180 | 0.15 [0.14, 0.16] | yes |
| unet_b2 - optflow: mae@60 | -3.33 [-3.58, -3.07] | yes |
| unet_b2 - optflow: mae@180 | -5.08 [-5.56, -4.60] | yes |
| unet_b2 - optflow: crps@60 | -3.33 [-3.58, -3.07] | yes |
| unet_b2 - optflow: crps@180 | -5.08 [-5.56, -4.60] | yes |
| unet_b2 - optflow: csi_235@60 | 0.12 [0.11, 0.14] | yes |
| unet_b2 - optflow: csi_235@180 | 0.13 [0.11, 0.14] | yes |
| flow_m1_res - unet_b2: mae@60 | 0.28 [0.27, 0.29] | yes |
| flow_m1_res - unet_b2: mae@180 | 0.34 [0.33, 0.36] | yes |
| flow_m1_res - unet_b2: crps@60 | -1.49 [-1.58, -1.41] | yes |
| flow_m1_res - unet_b2: crps@180 | -2.79 [-2.95, -2.63] | yes |
| flow_m1_res - unet_b2: csi_235@60 | -0.06 [-0.06, -0.06] | yes |
| flow_m1_res - unet_b2: csi_235@180 | -0.06 [-0.06, -0.05] | yes |
| flow_b3_res - unet_b2: mae@60 | 0.23 [0.21, 0.24] | yes |
| flow_b3_res - unet_b2: mae@180 | 0.30 [0.26, 0.34] | yes |
| flow_b3_res - unet_b2: crps@60 | -1.55 [-1.63, -1.47] | yes |
| flow_b3_res - unet_b2: crps@180 | -2.82 [-2.98, -2.65] | yes |
| flow_b3_res - unet_b2: csi_235@60 | -0.05 [-0.06, -0.05] | yes |
| flow_b3_res - unet_b2: csi_235@180 | -0.05 [-0.05, -0.05] | yes |
| flow_b3_res - flow_m1_res: mae@60 | -0.05 [-0.06, -0.03] | yes |
| flow_b3_res - flow_m1_res: mae@180 | -0.04 [-0.08, -0.00] | yes |
| flow_b3_res - flow_m1_res: crps@60 | -0.06 [-0.06, -0.05] | yes |
| flow_b3_res - flow_m1_res: crps@180 | -0.03 [-0.06, -0.01] | yes |
| flow_b3_res - flow_m1_res: csi_235@60 | 0.00 [0.00, 0.01] | yes |
| flow_b3_res - flow_m1_res: csi_235@180 | 0.01 [0.00, 0.01] | yes |
