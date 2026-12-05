# Power-matched site vs condition: results

Pre-registered in PREREG.md. Saved data only; nothing existing changed.

Settings: B=100, nrep_null=100, nrep_main=91, oracle PASS.

## EXP3 null references and D4 calibration

arm_n | any_off_frac | mean_off_rej | SD_z | frac_p<0.05 | p95_noff | p95_Eoff | SD_Eoff | D4
---|---|---|---|---|---|---|---|---
3N_n30 | 0.290 | 0.480 | 1.038 | 0.059 | 2.0 | 0.0001383 | 5.314e-05 | anticonservative
3N_n55 | 0.120 | 0.130 | 1.020 | 0.056 | 1.0 | 5.918e-05 | 3.27e-05 | anticonservative
3N_n84 | 0.080 | 0.100 | 1.019 | 0.055 | 1.0 | 4.231e-05 | 2.052e-05 | calibrated
3R_n30 | 0.290 | 0.480 | 1.051 | 0.063 | 2.0 | 0.00024 | 9.52e-05 | anticonservative
3R_n55 | 0.100 | 0.150 | 1.033 | 0.059 | 1.0 | 0.000103 | 3.994e-05 | calibrated
3R_n84 | 0.170 | 0.210 | 1.026 | 0.057 | 1.0 | 7.022e-05 | 3.102e-05 | anticonservative
3R_n111 | 0.110 | 0.110 | 1.025 | 0.056 | 1.0 | 4.47e-05 | 2.143e-05 | anticonservative
3T_n30 | 0.180 | 0.220 | 1.021 | 0.056 | 1.0 | 0.0002213 | 0.0001238 | anticonservative
3T_n55 | 0.190 | 0.220 | 1.021 | 0.055 | 1.0 | 0.0001364 | 6.52e-05 | anticonservative
3T_n84 | 0.140 | 0.170 | 1.019 | 0.055 | 1.0 | 7.92e-05 | 4.05e-05 | anticonservative
3T_n111 | 0.120 | 0.140 | 1.018 | 0.055 | 1.0 | 5.716e-05 | 2.868e-05 | anticonservative

## EXP1

1S recurrent joint-BH: diag 50, off 0

arm | n_off_rej median [IQR] | E_std median [IQR] | frac above null | frac above (count only)
---|---|---|---|---
1S | 5.0 [0.5, 9.0] | 2.973 [2.015, 3.774] | 0.440 | 0.626
1C | 25.0 [19.5, 36.5] | 6.880 [4.608, 10.139] | 0.989 | 1.000
1T | 6.0 [4.0, 7.0] | 0.665 [0.032, 1.64] | 0.198 | 0.967

D1: FAILS-SITE
D3: frac 1T above null = 0.198 (site null is weak evidence)

## EXP2

2S contrast | n_a | n_b | n_off_rej | E_std | above_null
---|---|---|---|---|---
CALTECH_vs_other8 | 35 | 111 | 0 | 3.812 | False
NYU_vs_other8 | 169 | 111 | 0 | 0.588 | False
SDSU_vs_other8 | 33 | 111 | 0 | 1.025 | False
STANFORD_vs_other8 | 36 | 111 | 0 | 1.934 | False
TRINITY_vs_other8 | 44 | 111 | 8 | 2.062 | True
UM_1_vs_other8 | 81 | 111 | 0 | 2.883 | False
UM_2_vs_other8 | 30 | 111 | 4 | 5.051 | True
USM_vs_other8 | 60 | 111 | 2 | 1.500 | False
YALE_vs_other8 | 46 | 111 | 0 | 4.298 | False
NYU_vs_UM_1 | 169 | 81 | 0 | 2.762 | False

2C replicate | n_a | n_b | n_off_rej | E_std | above_null
---|---|---|---|---|---
CALTECH_vs_other8 | 35 | 111 | 60 | 11.655 | True
NYU_vs_other8 | 111 | 111 | 128 | 19.881 | True
SDSU_vs_other8 | 33 | 111 | 35 | 10.137 | True
STANFORD_vs_other8 | 36 | 111 | 29 | 8.712 | True
TRINITY_vs_other8 | 44 | 111 | 21 | 8.218 | True
UM_1_vs_other8 | 81 | 111 | 73 | 13.196 | True
UM_2_vs_other8 | 30 | 111 | 22 | 8.597 | True
USM_vs_other8 | 60 | 111 | 74 | 14.823 | True
YALE_vs_other8 | 46 | 111 | 29 | 8.499 | True
NYU_vs_UM_1 | 141 | 81 | 70 | 17.743 | True

2S above null: 2/10; 2C above null: 10/10
D2: HOLDS

## EXP4 (paired within-subject)

decimation: diag_rej 50, off_rej 98, median abs dA diag 0.5084, off 0.006175
control: diag_rej 0, off_rej 0, median abs dA diag 0.004685, off 0.007002

corr(A4, A2@A2) off = 0.884
corr(A4, A2) off = 0.884
corr(A4-A2, A2@A2-A2) off = 0.331
control corr(A2b, A2) off = 0.742

## MWU (descriptive, 1C vs 1S, greater)
n_off_rej p = 5.391186185708987e-29; E_std p = 9.973566380503166e-23

runtime_seconds: 222.3

