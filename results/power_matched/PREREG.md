# Pre-registration: power-matched site versus condition experiments

Date: 2026-10-25
Repository: github.com/gaurav3507/meridian (private canonical)
Author: gaurav3507

Committed and pushed on its own, before any analysis code is written, so its timestamp
precedes the analysis. Fixes every definition, size, seed, call, decision rule and
caveat in advance. No existing script, result, figure, constant or seed is changed. All
inputs are already-saved data and are read only.

## Reviewer concern

The site-versus-condition contrast may be a power artefact: site comparisons pit two
ABIDE-I sites of 30 to 169 subjects, while the condition comparison uses 222 subjects
per condition. These experiments (1) compare site and condition at matched sample sizes,
(2) measure edge shifts with an approximately power-independent effect size E, (3)
calibrate against real null splits from the same dataset at matched sizes, and (4) check
with a known repetition-time (TR) manipulation whether an edge shift is detectable at
site-pair sizes.

## Inputs (read only)

- data/processed/abide_schaefer_harmonized.npz, loaded with load_abide() from
  scripts/region_sensitivity.py (allow_pickle=True, X cast to float32). Keys X, site_ids.
  Expected X (742, 116, 200), 14 sites, npz row order.
- data/condition_sms/ts/{sub}_rest.npy and {sub}_wm.npy via load_condition() (222
  subjects with both, sorted name order, each (160, 200), returns (rest, wm) only).
- results/region_sensitivity/balanced_regions.csv (column region_id).
- results/measured_tr.csv (columns site, N, tr_s).

## Reused by import, unmodified

fit_var1 and bootstrap_site from scripts/test_b.py; load_abide, load_condition, run_site,
run_condition from scripts/region_sensitivity.py. Every bootstrap output is cast to
float64 before mean and variance (as run_site does). Wald test per coefficient:
d = mean_a - mean_b; v = var_a + var_b over bootstrap draws (ddof=1); z = d / sqrt(v)
(0 where v is 0); p = 2 * norm.sf(abs(z)); Benjamini-Hochberg via statsmodels
multipletests(method="fdr_bh") at q = 0.05.

## Standardization caveat

ABIDE series were z-scored over their full native run before cropping, then mean-shifted
by ComBat, and band-passed (filt_global). AOMIC rest was z-scored over 240 volumes and
wm over 160, task-regressed, with cosine drift regressors and no low-pass. Coefficient
scale therefore differs between datasets, which is why every arm is compared with a null
from its own dataset.

## Oracle gate (runs first; on any failure print the first mismatch, write nothing, exit non-zero)

1. Shapes: ABIDE X (742, 116, 200), 14 unique site_ids; AOMIC 222 subjects, rest and wm
   (222, 160, 200), sorted-name order; ABIDE in npz row order. balanced_regions.csv
   region_id equals exactly 0,4,5,20,23,26,32,37,38,42,43,44,45,47,55,56,57,67,71,73,75,
   86,89,93,98,99,100,104,110,112,115,117,123,128,129,133,141,146,157,167,170,172,177,
   178,180,183,190,193,194,196. measured_tr.csv site set equals the npz site_ids and its
   per-site N equals the npz per-site counts.
2. run_site(X, site_ids, sel) and run_condition(rest, wm, sel) with the balanced regions
   reproduce RUN A of results/region_sensitivity/summary.json: site overall 1.239 percent
   (3 decimals), median abs z 0.739, diagonal 50/50, off-diagonal 0/2450; condition
   overall 12.20 percent, median abs z 1.112, diagonal 49/50, off-diagonal 256/2450. If
   not exact, stop (likely an environment-version difference).
3. For Experiment 1S, recompute per-pair d and v with the identical run_site procedure
   (one default_rng(20260628), 14 sites bootstrapped once each in sorted order, reused
   across all 91 pairs) and assert the joint-BH recurrent unstable counts equal
   run_site's (50 diagonal, 0 off-diagonal).

## Common settings

The 50 balanced regions for both datasets. All series cropped to their first 116 volumes
(AOMIC from 160) unless an arm states otherwise. Bootstrap B = 100.

Generators. Exception first: 1S uses the run_site procedure exactly (one
boot_rng = default_rng(20260628), the 14 sites bootstrapped once each in sorted order,
reused across all 91 pairs; split_rng not used). Otherwise every arm, and every sample
size within a null arm, is its own unit with fresh generators
boot_rng = default_rng(20260628) (consumed replicate by replicate, group A then group B)
and split_rng = default_rng(20261025). Group draws: perm = split_rng.permutation(n_pool);
each group is a slice of perm, sorted ascending before indexing. Subsets from a larger
pool: split_rng.choice(np.flatnonzero(mask), size, replace=False), sorted ascending.
Fresh generators per unit mean some arms share draws (deterministic, stated, not an error).

## Per-replicate metrics

- n_diag_rej, n_off_rej: BH within the replicate over its 2500 tests (matches the null
  arms' within-replicate BH).
- E per coefficient = d^2 - v, an approximately unbiased estimate of the squared true
  difference (small upward biases: Monte Carlo noise in bootstrap means about v/B;
  bootstrap variance about (n-1)/n of the true variance; ridge shrinkage negligible at
  these row counts; finite-T bias cancels because both groups have equal T in every arm).
  E_off = mean over off-diagonal; E_diag = mean over diagonal; share_off = sum of E
  off-diagonal / sum of E over all (descriptive; denominator can be near 0).
- E_std = E_off / SD of E_off in the matched null (see null mapping), a dataset-normalized
  effect size.

## Arm-level metrics

Recurrent unstable counts using JOINT BH over all replicates times 2500 of the arm and
rejection fraction > 0.20 (with 91 replicates, at least 19 hits). Median and IQR of
n_off_rej, E_off and E_std.

## Null mapping

For a replicate with group sizes (n_a, n_b), n_eff = 2 n_a n_b / (n_a + n_b). Half-open
bins: n_eff < 42.5 maps to 30; 42.5 <= n_eff < 69.5 maps to 55; 69.5 <= n_eff < 97.5 maps
to 84; n_eff >= 97.5 maps to 111. 3N has no 111, so a site arm that maps to 111 uses 84.
Site arms (1S, 2S) use 3N; condition arms (1C, 2C) use 3R; 1T uses 3T.

## EXPERIMENT 3 (run first): null splits from each dataset

- 3N (ABIDE site null): NYU only (169 subjects), T 116. For each n in (30, 55, 84): 100
  replicates; perm = split_rng.permutation(169); A = perm[:n], B = perm[n:2n].
- 3R (AOMIC condition null): rest only, T 116. For each n in (30, 55, 84, 111): 100
  replicates; perm = split_rng.permutation(222); A = perm[:n], B = perm[n:2n].
- 3T (TR-control null): the 534 TR 2.0 s subjects (sites CALTECH, NYU, SDSU, STANFORD,
  TRINITY, UM_1, UM_2, USM, YALE), both groups at TR 2 s volumes 0..57 (T 58). For each n
  in (30, 55, 84, 111): 100 replicates; perm = split_rng.permutation(534); A = perm[:n],
  B = perm[n:2n].
- Per (arm, n) report: fraction of replicates with at least one off-diagonal rejection;
  mean n_off_rej; SD of z over all tests; fraction of raw p < 0.05; p95 of n_off_rej; p95
  and SD of E_off. These are the NULL REFERENCES.

## EXPERIMENT 1: site-pair sample sizes

- 1S: the 91 ABIDE site pairs (combinations of sorted sites; n_a is the first site in
  sorted order). Run_site procedure exactly; per pair compute within-replicate metrics
  and map to 3N by n_eff.
- 1C: 91 condition replicates with the same (n_a, n_b); if n_a + n_b > 222, reduce the
  larger to 222 minus the smaller. perm = split_rng.permutation(222); A = rest of sorted
  perm[:n_a]; B = wm of sorted perm[n_a:n_a+n_b] (disjoint subjects). Crop to 116.
- 1T (positive control, known TR-induced shift): pool = the 534 TR 2.0 s subjects
  (np.flatnonzero ascending). 91 replicates with the same (n_a, n_b) as the site pairs.
  perm = split_rng.permutation(534); A = sorted perm[:n_a] at TR 2 s volumes 0..57;
  B = sorted perm[n_a:n_a+n_b] decimated to TR 4 s volumes 0,2,...,114 (both T 58; the
  0.01 to 0.1 Hz band is below the 0.125 Hz Nyquist at 4 s). Map to 3T.

## EXPERIMENT 2: larger single-site contrasts at matched TR

- 2S: for each of the nine TR 2.0 s sites s (sorted), A = all subjects of s; B = 111
  subjects drawn by split_rng.choice from the other eight TR 2.0 s sites, sorted. Plus
  NYU versus UM_1 (169 vs 81), all subjects. Ten contrasts. Map to 3N.
- 2C: ten condition replicates with the same sizes, capped at 222 total as in 1C (the NYU
  single-site contrast is capped to 111 and 111; note this minor power mismatch). Map to 3R.
- Note: matched-TR site pairs show essentially no diagonal instability in the CC200
  variance-based analysis (results/tr_dependence); 2S is an edge test.

## EXPERIMENT 4: within-subject repetition-time manipulation (high power, paired)

The 534 TR 2.0 s subjects. TR2 = volumes 0..57; TR4 = volumes 0,2,...,114 (equal T 58).
Control = volumes 0..57 versus 58..115 (note: TR4 spans 0 to 230 s, TR2 spans 0 to 116 s,
so the control covers a window change). Paired bootstrap, fresh default_rng(20260628) per
contrast: 100 draws, idx = rng.integers(0, 534, 534); fit_var1 on both arms with the same
idx; d_b = A_first - A_second; z = mean(d_b) / sd(d_b, ddof=1); BH over 2500. Report for
decimation and control: n_diag_rej, n_off_rej, median abs dA diagonal and off-diagonal.
Point estimates A2, A4, A2b = fit_var1 on all 534 subjects (volumes 0..57; decimated;
58..115). Pearson correlations over off-diagonal entries: corr(A4, A2 @ A2), corr(A4, A2),
corr(A4 - A2, A2 @ A2 - A2), control corr(A2b, A2). Descriptive only (band-passed data are
not exactly VAR(1)).

## Above-null rule

A replicate is above null if n_off_rej (within-replicate BH) > its mapped null p95 of
n_off_rej AND E_off > its mapped null p95 of E_off. Also report how many replicates pass
on the count criterion alone (fragile if the null p95 is 0).

## Decision rules (applied verbatim)

- D1 (site-pair sizes), in order: FAILS-SITE if more than 0.10 of 1S replicates are above
  null; else FAILS-POWER if fewer than 0.5 of 1C replicates are above null (the condition
  effect is not detectable at site-pair sizes, so the site null there is uninformative);
  else HOLDS if median E_std(1C) > median E_std(1S); else INCONCLUSIVE.
- D2 (larger matched-TR contrasts), in order: FAILS-SITE if more than 2 of 10 2S contrasts
  are above null; else HOLDS if at least 7 of 10 2C replicates are above null; else
  INCONCLUSIVE.
- D3 (positive control 1T): report the fraction of 1T replicates above null. If at least
  0.5: a doubling of the sampling interval produces edge shifts detectable at site-pair
  sizes, so the real site edge null is evidence against edge shifts of that size (real
  ABIDE TR differences are smaller, mostly 2.0 versus 1.5 to 3.0 s, and 1T groups share
  the same nine sites, so a pass bounds only shifts as large as a TR doubling). If below
  0.5: the site-pair design cannot detect even this shift, and the text must call the site
  edge null weak evidence.
- D4 (calibration, descriptive, per null arm and n): calibrated if the any-off-diagonal
  rejection fraction is at most 0.10 and null z SD is in [0.8, 1.2]; conservative if
  SD < 0.8; anticonservative otherwise.

## Caveats

Replicates within an arm share subjects or sites, so they are not independent.
Mann-Whitney U (scipy.stats.mannwhitneyu(cond, site, alternative="greater")) on n_off_rej
and E_std is descriptive only. Fresh generators per unit mean some arms share draws
(deterministic, stated, not an error).

## Outputs (new files only)

- scripts/power_matched/run_power_matched.py
- results/power_matched/PREREG.md (this file)
- results/power_matched/summary.json
- results/power_matched/summary.md
- results/power_matched/per_replicate.csv (experiment, arm, null_n, replicate, n_a, n_b,
  n_eff, n_diag_rej, n_off_rej, E_diag, E_off, E_std, share_off, above_null)
