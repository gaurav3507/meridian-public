# Pre-registration: site-specific off-diagonal instability check (ABIDE-I)

Date: 2026-10-24
Repository: github.com/gaurav3507/meridian (private canonical)
Author: gaurav3507

This document is committed on its own, before any analysis code is written. It fixes
every definition, threshold, null model (sampling method, seed, chain settings),
positive control and decision rule in advance. Nothing here changes any existing
analysis, constant, seed, file or threshold. All inputs are already-saved results and
are read only.

## Motivation

The main ABIDE-I site rule declares an off-diagonal VAR(1) coefficient "unstable" when
it rejects in more than 20 percent of the 91 site pairs. Each of the 14 sites appears
in only 13 of the 91 pairs (14.3 percent), so an off-diagonal change confined to a
single site can reject in at most 13 pairs (14.3 percent) and is structurally invisible
to the 20 percent rule. This check reads the existing per-coefficient, per-pair results
and asks whether any single site drives an off-diagonal change.

## Inputs (read only, already saved)

- results/test_b_marginal.csv: per-coefficient, per-pair rejection flags (columns
  region_i, region_j, region_i_atlas, region_j_atlas, site_1, site_2, d, se, abs_z,
  p_raw, p_fdr, reject_fdr). 227,500 rows equal 2,500 coefficients times 91 pairs. A
  coefficient is diagonal when region_i equals region_j.
- Committed oracles: results/test_c_pairs.csv, results/test_b_unstable_coefficients.csv,
  results/measured_tr.csv, results/panel_region_networks.csv,
  results/adhd200/primary_top50_marginal.csv.

## Step-0 oracle gate (must pass before any analysis; the script exits non-zero on any failure)

1. test_b_marginal.csv has 227,500 rows, 91 unique unordered site pairs, 14 sites, and
   region_i and region_j both in 0..49.
2. For every unordered site pair, the diagonal and off-diagonal counts of reject_fdr
   equal to True match n_diag_reject and n_offdiag_reject in results/test_c_pairs.csv.
   Totals: diagonal 1,825, off-diagonal 581.
3. For every coefficient, rejection fraction equals the mean of reject_fdr over the 91
   pairs. The coefficients with fraction strictly greater than 0.20 are 49 diagonal and
   0 off-diagonal, and those 49 (i, j) with their fractions match
   results/test_b_unstable_coefficients.csv (coefficient_i, coefficient_j,
   rejection_fraction) to 1e-12.

Any failure: print the first mismatch, write no outputs, exit non-zero. Nothing is
"fixed".

## Definitions

- Rejection matrix R_off: 2,450 off-diagonal coefficients by 91 pairs, binary
  (reject_fdr). R_diag: the 50 diagonal coefficients by 91 pairs, binary, kept separate.
- Each of the 91 columns is an unordered site pair and involves exactly 2 of the 14
  sites. Each site s belongs to exactly 13 columns.
- For site s and coefficient (i, j): k_s(i, j) is the number of the 13 pairs involving s
  in which (i, j) rejects, an integer from 0 to 13.
- Observed statistic K_max is the maximum over the 14 sites and the 2,450 off-diagonal
  coefficients of k_s(i, j).

## Thresholds

- Primary: off-diagonal (i, j) is "site-specific unstable" at s when k_s is at least 7
  (a majority of s's 13 pairs).
- Secondary: k_s is at least 10.

## Null 1 (PRIMARY): margin-preserving curveball swap randomisation

Curveball algorithm (Strona et al. 2014, Nature Communications 5:4114) applied to R_off,
preserving every coefficient's number of rejecting pairs (row sums) and every pair's
number of rejections (column sums). Pairs differ in power (per-site off-diagonal
rejection totals range from about 39 to 120), so column sums must be held fixed. The
chain runs only on the non-empty rows of R_off (n_ne rows); all-zero rows can never
change, so the null is identical and mixing is faster.

Generator: numpy.random.default_rng(20260628). Each trade:

    a, b = rng.choice(n_ne, 2, replace=False)
    shared = A_a intersect A_b
    only_a = sorted(A_a minus A_b); only_b = sorted(A_b minus A_a)
    pool = only_a + only_b; rng.shuffle(pool)
    new A_a = shared union set(pool[:len(only_a)])
    new A_b = shared union set(pool[len(only_a):])

where A_r is the set of column indices in which row r rejects.

Burn-in: 100 times n_ne trades. Then record one sample every 5 times n_ne trades, for
2,000 samples. Per sample, recompute K_max over the full matrix (non-empty rows carry
their current state, all-zero rows contribute 0). Report the null K_max 95th and 99th
percentiles and the one-sided empirical p equal to (1 plus the count of null K_max at
least the observed K_max) divided by (1 plus 2,000).

## Null 2 (SECONDARY, report only): uniform pair-label permutation

Preserves each coefficient's rejection count only (row sums), not column sums.
Generator: numpy.random.default_rng(20260629). Per permutation:

    perm = np.argsort(rng2.random((n_ne, 91)), axis=1)
    Rp = np.take_along_axis(R_ne, perm, axis=1)

10,000 permutations. Report the same percentiles and the one-sided empirical p equal to
(1 plus the count of null K_max at least the observed) divided by (1 plus 10,000).

## ABIDE single-site share (descriptive)

The number of off-diagonal coefficients with at least 3 rejecting pairs, and how many of
those have all rejecting pairs sharing one common site. Reported so ABIDE and ADHD-200
are compared on the same criterion.

## Positive control (diagonal, descriptive, not a gate)

k_s computed on the 50 diagonal coefficients. Per site: the number of diagonal
coefficients with k_s at least 7, alongside the site's TR from results/measured_tr.csv
(columns site, tr_s). Sites with TR different from 2.0 s are PITT, LEUVEN_2, KKI,
UCLA_1, MAX_MUN. This is reported, not enforced.

## ADHD-200 cross-check (committed file, no rerun)

results/adhd200/primary_top50_marginal.csv (5 sites, 10 pairs, each site in 4 pairs).
Off-diagonal coefficients rejecting in more than 2 of 10 pairs: for each, does every
rejecting pair involve one common site? Report how many are single-site and the per-site
attribution. Prior expectation (computed independently): 15 of 20 single-site, PEKING 9,
NEUROIMAGE 4, PITTSBURGH 1, NYU 1. Observed values are reported whether or not they match.

## Decision rule (applied verbatim)

- HOLDS: no ABIDE (site, off-diagonal coefficient) has k_s at least 7, AND the observed
  K_max is less than or equal to the Null 1 95th percentile. Ties (K_max equal to the
  95th percentile) go to HOLDS. In this case the paper states that no off-diagonal
  coefficient is unstable either recurrently across sites or within any single site's
  pairs (the maximum possible k is 13).
- REVISE: otherwise. Flag every (site, i, j) with k_s at least 7; or, if REVISE was
  triggered only by the null (no coefficient reaches k_s of 7 but K_max exceeds the Null
  1 95th percentile), flag every (site, i, j) with k_s greater than the 95th percentile.
  For each flagged coefficient list the site, region_i_atlas, region_j_atlas, the Yeo-7
  network of region_i and of region_j (results/panel_region_networks.csv where panel is
  ABIDE and index is region_i or region_j), and k_s. The headline names the site(s).
- The empirical p is reported next to the decision.

## Discordance clause

ADHD-200 is already known to show single-site edge effects (prior expectation 15 of 20
recurrent edges; the chance that 3 random pairs of 10 share a site is 1/6). If ABIDE
HOLDS, the paper reports both results together: no site-specific edges in ABIDE (14
sites, C-PAC) and predominantly single-site edges in ADHD-200 (5 sites, Athena), with
the ABIDE single-site share so the two are compared on the same criterion. If ABIDE
REVISES, the paper reports site-specific edge effects in both datasets.

## Outputs (new files only)

- scripts/site_specific/site_specific_check.py
- results/site_specific/PREREG.md (this file)
- results/site_specific/summary.json
- results/site_specific/per_site.csv
- results/site_specific/summary.md
- results/site_specific/flagged_offdiag.csv (only when at least one coefficient has k_s at least 7)
