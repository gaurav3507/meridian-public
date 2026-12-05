These commits were made in the private development repository; the files are mirrored here unchanged. Hashes cited in the manuscript refer to this log.

# Pre-registration and analysis log

Each entry is the output of `git show --stat --format='%H%n%ci%n%s' <hash>` run in the private repository: full commit hash, commit date, subject, and the files the commit added. In each pair the pre-registration commit (a `PREREG.md` only) precedes the analysis commit.

## b34153c

```
b34153cf72e82fc6fe4385d4aaf1d209b41bce1f
2026-10-24 13:21:41 +0530
prereg: site-specific off-diagonal check

 results/site_specific/PREREG.md | 154 ++++++++++++++++++++++++++++++++++++++++
 1 file changed, 154 insertions(+)
```

## 7108abb

```
7108abb62a0709b2d14c561c1b127afc49b65a9d
2026-10-24 13:25:30 +0530
site-specific off-diagonal check: script and results (decision REVISE)

 results/site_specific/flagged_offdiag.csv    |   8 +
 results/site_specific/per_site.csv           |  15 +
 results/site_specific/summary.json           |  49 +++
 results/site_specific/summary.md             |  50 +++
 scripts/site_specific/site_specific_check.py | 591 +++++++++++++++++++++++++++
 5 files changed, 713 insertions(+)
```

## b81013c

```
b81013c762614dab7d1da2905b57d3fdd24e4f01
2026-10-25 12:25:11 +0530
prereg: power-matched site vs condition experiments

 results/power_matched/PREREG.md | 199 ++++++++++++++++++++++++++++++++++++++++
 1 file changed, 199 insertions(+)
```

## 50cc2c7

```
50cc2c77e7c1a9ad8329952abcaf1aea96906d88
2026-10-25 12:36:23 +0530
power-matched site vs condition experiments: script and results

 results/power_matched/per_replicate.csv    | 1394 ++++++++++++++++++++++++++++
 results/power_matched/summary.json         |  368 ++++++++
 results/power_matched/summary.md           |   81 ++
 scripts/power_matched/run_power_matched.py |  589 ++++++++++++
 4 files changed, 2432 insertions(+)
```

## 2caebf0

```
2caebf073388e45696485583306692175378d8fc
2026-10-25 13:07:01 +0530
prereg: crop-offset and sham-regression check

 results/offset_check/PREREG.md | 152 +++++++++++++++++++++++++++++++++++++++++
 1 file changed, 152 insertions(+)
```

## 59d4fff

```
59d4fffd2d36cdb917d4025ff266a84fee15549f
2026-10-25 13:18:19 +0530
crop-offset and sham-regression check: script, tests and results (all claims survive)

 results/offset_check/comparison.csv      |  20 ++
 results/offset_check/summary.json        | 291 +++++++++++++++++
 results/offset_check/summary.md          |  65 ++++
 scripts/offset_check/run_offset_check.py | 545 +++++++++++++++++++++++++++++++
 tests/test_core.py                       | 133 ++++++++
 5 files changed, 1054 insertions(+)
```

## Audit commits (also mirrored here)

These two commits pre-registered and ran the audit analyses (F-referenced Hotelling count, CCS and ComBat magnitudes, AOMIC motion, enrichment null, paired ridge sweep, common-sample AIC/BIC) and generated an interim v2 figure set. The figures they added are not mirrored; `figures/paper_v2/` holds the submitted set.

### 688e9c2

```
688e9c2a7fb86c0bb9c58a2f35723a12f093576c
2026-10-27 08:59:22 +0530
prereg: audit fixes

 results/audit_fixes/PREREG.md | 137 ++++++++++++++++++++++++++++++++++++++++++
 1 file changed, 137 insertions(+)
```

### 014f0f1

```
014f0f1fa1a3cc068a8f3427c33e470940e2bceb
2026-10-27 09:27:50 +0530
audit fixes: Part 1 analyses (P1-P8) and Part 2 figures v2

 figures/paper_v2/fig3_tr_vs_instability.pdf |  Bin 0 -> 26547 bytes
 figures/paper_v2/fig3_tr_vs_instability.png |  Bin 0 -> 112183 bytes
 figures/paper_v2/fig4_sim_power_curve.pdf   |  Bin 0 -> 26944 bytes
 figures/paper_v2/fig4_sim_power_curve.png   |  Bin 0 -> 107509 bytes
 figures/paper_v2/figS1_site_effects.pdf     |  Bin 0 -> 44063 bytes
 figures/paper_v2/figS1_site_effects.png     |  Bin 0 -> 98865 bytes
 figures/paper_v2/figS2_multivariate.pdf     |  Bin 0 -> 82111 bytes
 figures/paper_v2/figS2_multivariate.png     |  Bin 0 -> 682656 bytes
 results/audit_fixes/ccs_regenerated.json    |   30 +
 results/audit_fixes/summary.json            |  522 +++++++++++++
 results/audit_fixes/summary.md              |   59 ++
 results/simulation/all_cells.csv            | 1111 +++++++++++++++++++++++++++
 results/simulation/summary.md               |  148 ++++
 scripts/audit_fixes/run_audit_fixes.py      |  426 ++++++++++
 scripts/figures_v2/make_figures_v2.py       |  180 +++++
 15 files changed, 2476 insertions(+)
```

