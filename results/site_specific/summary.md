# Site-specific off-diagonal check: results

Pre-registered in PREREG.md. Inputs are saved results only; nothing existing was changed.

## Decision: REVISE

Observed K_max = 10 of a possible 13, at site KKI for off-diagonal coefficient (region 19, region 2; atlas 112, 90).

- Off-diagonal (site, coefficient) cells with k_s at least 7: 7
- Off-diagonal (site, coefficient) cells with k_s at least 10: 2
- Null 1 (curveball, margin-preserving, 2000 samples): K_max p95 = 5.00, p99 = 6.00, empirical p = 0.00050
- Null 2 (uniform pair-label, 10000 permutations): K_max p95 = 5.00, p99 = 6.00, empirical p = 0.00010
- ABIDE single-site share: of 71 off-diagonal coefficients rejecting in at least 3 pairs, 51 have all rejecting pairs sharing one site.
- ADHD-200 cross-check: of 20 off-diagonal coefficients rejecting in more than 2 of 10 pairs, 15 are single-site. Per site: {'NEUROIMAGE': 4, 'NYU': 1, 'PEKING': 9, 'PITTSBURGH': 1}

## Interpretation

One or more off-diagonal coefficients are unstable within a single site's pairs (k_s at least 7) that the 20 percent rule cannot see (a single site is in only 13 of 91 pairs, 14.3 percent). The null quantifies how surprising K_max is given each coefficient's and each pair's rejection totals. Flagged coefficients and their sites are in flagged_offdiag.csv. These site-specific off-diagonal effects must be reported; the headline names the site(s).

## Positive control and per-site table

site | TR | max_k_offdiag | n_offdiag_k_ge7 | n_offdiag_k_ge10 | n_diag_k_ge7 | offdiag_rej_in_site_pairs
---|---|---|---|---|---|---
CALTECH | 2.0 | 6 | 0 | 0 | 0 | 114
KKI | 2.5 | 10 | 3 | 2 | 37 | 120
LEUVEN_2 | 1.6519099473953247 | 7 | 1 | 0 | 9 | 64
MAX_MUN | 3.0 | 6 | 0 | 0 | 49 | 60
NYU | 2.0 | 4 | 0 | 0 | 0 | 104
PITT | 1.5 | 3 | 0 | 0 | 31 | 76
SDSU | 2.0 | 3 | 0 | 0 | 0 | 39
STANFORD | 2.0 | 4 | 0 | 0 | 0 | 70
TRINITY | 2.0 | 3 | 0 | 0 | 0 | 65
UCLA_1 | 3.0 | 7 | 2 | 0 | 49 | 115
UM_1 | 2.0 | 4 | 0 | 0 | 0 | 78
UM_2 | 2.0 | 8 | 1 | 0 | 0 | 100
USM | 2.0 | 4 | 0 | 0 | 0 | 83
YALE | 2.0 | 6 | 0 | 0 | 0 | 74

## Flagged off-diagonal (site, coefficient) with k_s at least 7

site | region_i | region_j | atlas_i | atlas_j | net_i | net_j | k_s
---|---|---|---|---|---|---|---
KKI | 19 | 2 | 112 | 90 | Cont | Default | 10
KKI | 20 | 1 | 198 | 57 | Unlabelled | Unlabelled | 10
UM_2 | 11 | 21 | 45 | 74 | Default | Cont | 8
KKI | 32 | 6 | 29 | 85 | Unlabelled | Unlabelled | 7
LEUVEN_2 | 43 | 12 | 118 | 50 | SalVentAttn | Default | 7
UCLA_1 | 1 | 13 | 57 | 2 | Unlabelled | Default | 7
UCLA_1 | 20 | 13 | 198 | 2 | Unlabelled | Default | 7

