# Audit fixes (Part 1) results

Pre-registered in PREREG.md. Gate PASS.

## P1 Hotelling: chi2 4545 / F 4484 of 4550

## P2 Table S1 networks (per NET_ORDER)
- site_variance: {'Vis': 3, 'SomMot': 1, 'DorsAttn': 8, 'SalVentAttn': 4, 'Limbic': 1, 'Cont': 9, 'Default': 24}
- condition_variance: {'Vis': 4, 'SomMot': 0, 'DorsAttn': 6, 'SalVentAttn': 7, 'Limbic': 2, 'Cont': 8, 'Default': 23}
- balanced: {'Vis': 7, 'SomMot': 9, 'DorsAttn': 6, 'SalVentAttn': 5, 'Limbic': 3, 'Cont': 8, 'Default': 12}

## P3 condition characterization (vs committed)
- median_absz_sig_off: 3.449  (committed 3.45)
- min_absz_sig_off: 2.913  (committed 2.91)
- median_absd_sig_off: 0.04831  (committed 0.048)
- frac_off_absz_gt_1.96: 0.1824  (committed 0.182)
- frac_off_absz_gt_3: 0.04857  (committed 0.0486)
- median_absz_diag: 10  (committed 10)
- median_absz_off: 0.987  (committed 1)

## P4 CCS: REGENERATED
- as-shipped regenerated: {'overall_pct': 0.23, 'median_absz': 0.521, 'diag_unstable': 10, 'off_unstable': 0, 'top50_overlap': 17} (committed {'overall_pct': 0.23, 'median_absz': 0.521, 'diag_unstable': 9, 'off_unstable': 0, 'top50_overlap': 17})
- ComBat magnitude: {'ccs_as_shipped': 1063.9512939453125, 'ccs_demeaned': 0.22264738380908966, 'cpac': 0.114062901632118} (manuscript {'ccs_as_shipped': 1063.9, 'ccs_demeaned': 0.2225, 'cpac': 0.203})

## P5 motion
- FD rest 0.122 (0.039); WM 0.110 (0.034); Wilcoxon p 3.71e-12; high-motion n 14
- Spearman edge vs dFD rho -0.063 (p 0.353); vs meanFD rho 0.175 (p 0.00917)
- low-motion n 208; paired diag/off 48/76; pooled diag/off 50/118
- decision: motion does not explain Claim C

## P6 enrichment null
- variance: G 70.26 global p 0.08489; survivors []; decision diffuse
- balanced: G 133.85 global p 0.0008999; survivors [('Vis', 'target', 1.7, np.float64(0.0006))]; decision enriched/depleted networks named

## P7 alpha sweep (paired diag/off)
- alpha 0.1: diag 48 off 72
- alpha 1: diag 48 off 74
- alpha 10: diag 49 off 160
- alpha 100: diag 50 off 697

## P8 VAR order
- ABIDE: AIC p=5 BIC p=5
- AOMIC_rest: AIC p=2 BIC p=1
- AOMIC_wm: AIC p=2 BIC p=1
- AOMIC_combined: AIC p=5 BIC p=1

rates per order:
  ABIDE p1: diag 0.9800 off 0.0000
  ABIDE p2: diag 1.0000 off 0.0000
  ABIDE p3: diag 1.0000 off 0.0000
  AOMIC_bootstrap p1: diag 1.0000 off 0.0527
  AOMIC_bootstrap p2: diag 0.8400 off 0.0296
  AOMIC_bootstrap p3: diag 0.5667 off 0.0177
  AOMIC_paired p1: diag 0.9600 off 0.0302
  AOMIC_paired p2: diag 0.4600 off 0.0059
  AOMIC_paired p3: diag 0.1800 off 0.0023

runtime_seconds: 76.1

