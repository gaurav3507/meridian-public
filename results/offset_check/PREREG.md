# Pre-registration: crop-offset and sham-regression check

Date: 2026-10-25
Repository: github.com/gaurav3507/meridian (private canonical)
Author: gaurav3507

Committed and pushed on its own before any analysis code, so its timestamp precedes the
analysis. No existing script, result, figure, constant or seed is changed. All inputs are
already-saved data (plus the AOMIC WM events files downloaded for V2S); everything else is
read only.

## Audit concern

fit_var1 pools subjects with ONE intercept per group, so between-subject offsets can leak
into the coefficients (inflating self-loops and, if offsets correlate across regions,
creating edges). AOMIC runs were z-scored over the full run (rest 240 volumes, WM 160) and
then cropped, so rest windows keep nonzero per-subject-by-region means while WM windows do
not. ABIDE CC200 series were demeaned over the full native run (116 to 296 volumes;
UCLA_1 and MAX_MUN are 116 natively, so they are not cropped and act as a built-in
control) then cropped to 116, and ComBat then set each subject's window mean to a
harmonized value. Second issue: task-evoked regression was applied to WM only. This task
reruns the headline analyses under pre-registered corrections next to the committed
numbers.

## Inputs (read only, except the V2S events download)

data/processed/abide_harmonized.npz, abide_raw.npz (key subject_ids holds FILE_IDs,
ordered by SITE_ID then FILE_ID), test_b_bootstrap.npz, abide_schaefer_harmonized.npz;
data/raw/abide_i_cc200/Outputs/cpac/filt_global/rois_cc200/{FILE_ID}_rois_cc200.1D;
data/condition_sms/ts/*_rest.npy, *_wm.npy; results/test_c_pairs.csv; results/measured_tr.csv;
results/region_sensitivity/balanced_regions.csv; results/condition_sms/results.md.

## Reused by import, unmodified

fit_var1, bootstrap_site, select_top_regions (scripts/test_b.py); load_abide,
load_condition, run_site, run_condition (scripts/region_sensitivity.py); _task_design
(scripts/condition_sms/fetch_parcellate.py). Bootstrap outputs cast to float64 before mean
and variance. Wald z, two-sided normal p and statsmodels BH (fdr_bh, q = 0.05) exactly as
in scripts/test_b_marginal.py. The TR permutation is reimplemented (NOT imported from
scripts/tr_dependence/loso_site_permutation.py, which resumes from and writes a checkpoint).

## Oracle gate (variant V0 must reproduce committed numbers; else stop, write nothing, report first mismatch)

1. ABIDE CC200: rebuild per-site bootstraps with the test_b.py procedure (one
   default_rng(20260628), sorted sites, bootstrap_site per site, B = 100, top-50 =
   select_top_regions on abide_harmonized X); assert top_region_idx identical to
   test_b_bootstrap.npz and each boot array allclose (atol 1e-5). Then per-pair Wald and
   joint BH over 91 x 2500: overall reject 1.06 percent (2 decimals), median abs z 0.750
   (3 decimals), recurrent (fraction > 0.20) diagonal 49, off-diagonal 0, and per-pair
   diagonal and off-diagonal counts equal results/test_c_pairs.csv for all 91 pairs
   (unordered match).
2. ABIDE Schaefer balanced: run_site with the 50 balanced regions reproduces 1.239 / 0.739
   / 50 / 0.
3. TR permutation oracle: sites sorted; TR in sorted-site order from measured_tr.csv tr_s;
   rng = default_rng(20260628); per iteration perm = rng.permutation(14); permuted
   |delta TR| per pair; Spearman (scipy spearmanr) with the per-pair diagonal counts and
   with the off-diagonal counts from the SAME permutation; two-sided p =
   (1 + #(|null rho| >= |observed rho|)) / (N_finite + 1) with non-finite nulls dropped;
   matched-vs-mismatched median-diagonal contrast (median diag of delta==0 pairs minus
   median diag of delta>0 pairs) permuted the same way. V0 must reproduce p = 9.999e-05
   (diagonal), 0.3459 (off-diagonal, 4 decimals), 0.002 (matched contrast, 3 decimals).
   This two-sided p is the one used in Claim B.
4. AOMIC: run_condition with the variance-based top-50 (select_top_regions on concatenated
   rest and wm) reproduces 7.16 / 50 / 129; with balanced regions 12.20 / 49 / 256. Paired
   test (per-subject fit_var1, scipy.stats.ttest_rel, BH over 2500) on the variance-based
   top-50 reproduces off-diagonal 74, diagonal 48.

## Variants (region sets FIXED to the V0 selections for every variant, because z-scoring makes variance-based selection degenerate)

- V0: data as committed.
- V1 (demean): subtract, for each subject and region, its mean over the analysed window
  (after cropping) before any fit. For ABIDE CC200, assert V1 on abide_raw X equals V1 on
  abide_harmonized X (max abs difference below 1e-4 times the median series SD), since
  ComBat here added only a per-subject-by-region constant. Note: demeaning the whole window
  once adds a small Nickell bias about -(1 + a)/(T - 1) (about -0.015 at T = 116), nearly
  equal across sites and conditions, so contrasts are unaffected.
- V2 (demean + rescale): V1, then divide each subject-by-region series by its SD over the
  window (ddof = 1).
- V2S (AOMIC only, sham regression): download each subject's WM events file from
  https://s3.amazonaws.com/openneuro.org/ds002790/{sub}/func/{sub}_task-workingmemory_acq-seq_events.tsv
  into data/condition_sms/events/ (gitignored; skip if present; fail loudly listing any
  missing). D = _task_design(events_path, 160) plus a constant column. Project D out of
  BOTH the rest series (volumes 0..159) and the WM series per subject:
  X <- X - D pinv(D) X (report mean fraction of WM variance removed, expected near 0 for
  the no-op check); then apply V2. The original WM regression was done jointly with motion,
  CompCor and cosine confounds on parcel signals inside NiftiLabelsMasker over the full run
  before z-scoring; this post-hoc projection is an approximate degrees-of-freedom control,
  not an equivalent. The constant column makes V1 redundant inside V2S, so V2S versus V2
  isolates the task projection.

## Analyses per variant (V0, V1, V2; AOMIC also V2S); fresh default_rng(20260628) per analysis, original order

- S1 ABIDE CC200 site: overall reject percent, median abs z, recurrent diagonal and
  off-diagonal unstable (joint BH, fraction > 0.20), per-pair diagonal and off-diagonal
  counts; Spearman of |delta TR| (measured_tr.csv tr_s) with per-pair diagonal and
  off-diagonal counts; site-level permutation p as in gate step 3 (two-sided); median
  diagonal and off-diagonal counts in matched-TR (delta 0) versus mismatched pairs with
  Mann-Whitney U (two-sided).
- S2 ABIDE Schaefer site (balanced regions, run_site procedure): overall percent, median
  abs z, recurrent diagonal and off-diagonal.
- C1 AOMIC pooled unpaired (run_condition), variance-based and balanced region sets:
  overall percent, diagonal, off-diagonal.
- C2 AOMIC paired (per-subject fit_var1, ttest_rel, BH), variance-based set: diagonal,
  off-diagonal. V1 must equal V0 for C2 because each per-subject fit has its own intercept;
  assert identical reject masks and coefficients allclose (atol 1e-5; data are float32).
- Offset diagnostics (V0 data, fixed top-50 sets): for ABIDE CC200 per site and for AOMIC
  rest and WM, the offset ratio = mean over regions of the between-subject variance of
  window means divided by the mean over regions of the mean within-subject variance; and
  the mean absolute between-region correlation of window means across subjects. Spearman,
  across the 14 sites, of the ABIDE offset ratio with TR and with mean native series length
  (native lengths = row counts of {FILE_ID}_rois_cc200.1D, FILE_IDs from abide_raw
  subject_ids; fall back to the measured_tr.csv T column if files are missing, and say so).

## Decision rules (apply verbatim; first matching label wins; a claim's overall label is the WORST across V1 and V2, and for Claim C also V2S; severity SURVIVES < REDUCED < FAILS)

- Claim A (site self-loops concentrate, edges do not recur): SURVIVES if S1 recurrent
  diagonal >= 45 and recurrent off-diagonal <= 2, and S2 recurrent diagonal >= 45 and
  off-diagonal <= 2. REDUCED if S1 and S2 both have recurrent diagonal >= 25 and
  off-diagonal <= 10. Otherwise FAILS.
- Claim B (self-loop instability tracks TR): SURVIVES if S1 diagonal Spearman >= 0.80 with
  permutation p < 0.001 and off-diagonal permutation p >= 0.05. REDUCED if diagonal
  Spearman >= 0.50 with p < 0.01 and off-diagonal permutation p >= 0.01. Otherwise FAILS.
- Claim C (condition shifts edges): SURVIVES if C2 paired off-diagonal >= 37 (50 percent of
  74) AND C1 variance-based off-diagonal >= 65 (50 percent of 129) AND C1 balanced
  off-diagonal >= 128 (50 percent of 256). REDUCED if C2 >= 20 and C1 variance-based >= 33.
  Otherwise FAILS.
- Report every number for every variant whatever the labels.

## Unit tests (tests/test_core.py; float64; default_rng(0); unit-variance innovations; 100-volume burn-in)

1. Orientation: 40 subjects, T 200, 10 regions, known asymmetric A (spectral radius < 0.8);
   fit_var1 recovers A with rows = targets (max abs error < 0.05).
2. Offset leak: A = 0.3 I; add per-subject constant offsets from N(0, Sigma), Sigma with
   0.5 off-diagonal correlation and unit variance; pooled fit_var1 shows mean diagonal
   error > 0.05 and mean absolute off-diagonal > 0.02; after V1 demeaning both fall below
   0.02.
3. Paired invariance: per-subject fit_var1 on one float64 subject is unchanged (atol 1e-8)
   by adding a constant per region.
4. Wald/BH: on a toy array, z, p and BH rejections equal a hand computation.
5. Strict 20 percent rule: a fraction of exactly 0.20 is not unstable.

## Outputs (new files only)

- scripts/offset_check/run_offset_check.py
- tests/test_core.py
- results/offset_check/PREREG.md (this file), summary.json, summary.md, comparison.csv
  (one row per analysis-by-variant-by-metric, with the committed value beside it).

## Constraints

Never edit, stage or commit an existing file; add explicit new paths only. No hardcoded
absolute paths. Deterministic. No em or en dashes in any new file or commit message.
