# Crop-offset and sham-regression check: results

Pre-registered in PREREG.md. Saved data only; nothing existing changed.

oracle PASS; B=100 nperm=10000; V1 raw==harmonized True; C2 V1==V0 True; V2S WM variance removed -1.557348625983816e-08.

## Claims (label per variant; overall = worst)
- A: V0 - V1 SURVIVES V2 SURVIVES -> SURVIVES
- B: V1 SURVIVES V2 SURVIVES -> SURVIVES
- C: V1 SURVIVES V2 SURVIVES V2S SURVIVES -> SURVIVES

## S1 ABIDE CC200 (per variant)
variant | overall% | med|z| | rec diag | rec off | rho_diag (p) | rho_off (p) | matched/mismatched med diag | med off (MWU p)
---|---|---|---|---|---|---|---|---
V0 | 1.06 | 0.750 | 49 | 0 | 0.956 (9.999e-05) | 0.171 (0.3459) | 0.0/39.0 | 5.0/6.0 (MWU d 1.46e-15, o 0.264)
V1 | 1.06 | 0.749 | 49 | 0 | 0.956 (9.999e-05) | 0.178 (0.3234) | 0.0/39.0 | 5.0/6.0 (MWU d 1.46e-15, o 0.284)
V2 | 1.19 | 0.752 | 50 | 0 | 0.963 (9.999e-05) | -0.110 (0.4328) | 0.0/44.0 | 7.0/7.0 (MWU d 4.25e-16, o 0.214)

## S2 ABIDE Schaefer balanced
variant | overall% | med|z| | rec diag | rec off
---|---|---|---|---
V0 | 1.239 | 0.739 | 50 | 0
V1 | 1.239 | 0.739 | 50 | 0
V2 | 1.247 | 0.738 | 50 | 0

## C1 AOMIC unpaired (var | bal)
variant | var overall% | var diag | var off | bal overall% | bal diag | bal off
---|---|---|---|---|---|---
V0 | 7.16 | 50 | 129 | 12.20 | 49 | 256
V1 | 7.12 | 50 | 128 | 12.20 | 49 | 256
V2 | 7.04 | 50 | 126 | 12.36 | 49 | 260
V2S | 6.84 | 48 | 123 | 11.68 | 47 | 245

## C2 AOMIC paired (variance-based)
variant | diag | off
---|---|---
V0 | 48 | 74
V1 | 48 | 74
V2 | 48 | 73
V2S | 37 | 66

## Offset diagnostics (V0)
ABIDE Spearman(ratio, TR) = -0.056; Spearman(ratio, native length [1D files]) = -0.627
AOMIC rest offset ratio = 0.000; WM = 0.000
mean abs between-region corr: ABIDE 0.217, AOMIC rest 0.263, WM 0.055

site | TR | native len | offset ratio | mean|corr|
---|---|---|---|---
CALTECH | 2.0 | 146 | 0.001 | 0.243
KKI | 2.5 | 149 | 0.001 | 0.215
LEUVEN_2 | 1.6519099473953247 | 246 | 0.001 | 0.237
MAX_MUN | 3.0 | 134 | 0.001 | 0.265
NYU | 2.0 | 176 | 0.001 | 0.177
PITT | 1.5 | 196 | 0.001 | 0.210
SDSU | 2.0 | 176 | 0.001 | 0.258
STANFORD | 2.0 | 209 | 0.001 | 0.187
TRINITY | 2.0 | 146 | 0.001 | 0.223
UCLA_1 | 3.0 | 116 | 0.001 | 0.218
UM_1 | 2.0 | 296 | 0.001 | 0.168
UM_2 | 2.0 | 296 | 0.001 | 0.232
USM | 2.0 | 236 | 0.001 | 0.186
YALE | 2.0 | 196 | 0.001 | 0.221

runtime_seconds: 27.8

