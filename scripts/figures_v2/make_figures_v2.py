"""Part 2 corrected figures (v2), written to figures/paper_v2/.

New script, new output folder. Titles and annotations are formatted from computed
values only. No em or en dashes in any figure text.

  fig3_tr_vs_instability  TR vs diagonal/off-diagonal instability (perm p from
                          results/offset_check/summary.json V0 entry)
  fig4_sim_power_curve    simulation power curve, no C4 line, vertical line at the
                          P3 median condition shift
  figS1_site_effects      Test A eta^2 raw vs ComBat-GAM
  figS2_multivariate      Test B row-wise Hotelling, F-calibrated (P1 recalibration)
"""
from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.stats import spearmanr, f as fdist
from statsmodels.stats.multitest import multipletests

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
import paper_style                                               # noqa: E402
from paper_style import SINGLE_COL, DOUBLE_COL                   # noqa: E402

RES = ROOT / "results"
OUT = ROOT / "figures" / "paper_v2"
SIM = ROOT / "simulator" / "diagnostic_validation" / "results"
SIM_OUT = RES / "simulation"
LARGE_EFFECT = 0.10
_written = []


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    png, pdf = OUT / f"{name}.png", OUT / f"{name}.pdf"
    fig.savefig(png, dpi=300); fig.savefig(pdf); plt.close(fig)
    _written.extend([png.name, pdf.name])
    print(f"  wrote {name}.png + {name}.pdf")


def _p_str(p):
    return "< 0.001" if p < 0.001 else f"= {p:.2f}"


def fig3_tr_vs_instability():
    pairs = pd.read_csv(RES / "test_c_pairs.csv")
    dtr = pairs["delta_TR"].to_numpy()
    nd = pairs["n_diag_reject"].to_numpy(); no = pairs["n_offdiag_reject"].to_numpy()
    rho_d = float(spearmanr(dtr, nd)[0]); rho_o = float(spearmanr(dtr, no)[0])
    # permutation p from the V0 entry of the offset_check summary; key used:
    # summary["S1"]["V0"]["tr"]["p_diag"] and ["p_off"].
    p_d = p_o = None
    oc = RES / "offset_check" / "summary.json"
    if oc.exists():
        tr = json.loads(oc.read_text())["S1"]["V0"]["tr"]
        p_d, p_o = tr["p_diag"], tr["p_off"]
    if p_d is None:                                   # fallback: tr_dependence md
        md = (RES / "tr_dependence" / "loso_permutation.md").read_text()
        import re
        p_d = float(re.search(r"diagonal rho \| [^|]+\| ([0-9.eE+-]+)", md).group(1))
        p_o = float(re.search(r"off-diagonal rho \(control\) \| [^|]+\| ([0-9.eE+-]+)", md).group(1))
    sns.set_theme(style="whitegrid", context="paper"); paper_style.apply()
    fig, (axL, axR) = plt.subplots(1, 2, figsize=(DOUBLE_COL, 2.6))
    axL.scatter(dtr, nd, s=16, color="steelblue", edgecolor="none")
    axL.set_title(f"Diagonal (self-loops): Spearman rho = {rho_d:.3f}, "
                  f"site-level permutation p {_p_str(p_d)}", fontsize=7)
    axL.set_ylabel("Diagonal coefficients rejecting")
    axR.scatter(dtr, no, s=16, color="indianred", edgecolor="none")
    axR.set_title(f"Off-diagonal (control): Spearman rho = {rho_o:.3f}, "
                  f"site-level permutation p {_p_str(p_o)}", fontsize=7)
    axR.set_ylabel("Off-diagonal coefficients rejecting")
    for ax in (axL, axR):
        ax.set_xlabel("Absolute TR difference between sites (s)")
    fig.tight_layout()
    save(fig, "fig3_tr_vs_instability")


def fig4_sim_power_curve():
    cells = SIM / "all_cells.csv"
    if not cells.exists():
        print("  fig4 SKIPPED: all_cells.csv missing")
        return "SKIPPED (all_cells.csv missing)"
    SIM_OUT.mkdir(parents=True, exist_ok=True)
    shutil.copy(cells, SIM_OUT / "all_cells.csv")
    if (SIM / "summary.md").exists():
        shutil.copy(SIM / "summary.md", SIM_OUT / "summary.md")
    # P3 median condition shift
    med = json.loads((RES / "audit_fixes" / "summary.json").read_text())["P3"]["median_absd_sig_off"]
    df = pd.read_csv(cells)
    two = df[df.family.isin(["F1", "F2"]) & df.condition.notna()].copy()
    c2 = two[(two.condition == "C2") & (two.family == "F1") & (two.alpha == 1.0)]
    sns.set_theme(style="whitegrid", context="paper"); paper_style.apply()
    fig, ax = plt.subplots(figsize=(SINGLE_COL + 1.0, 3.2))
    for N_ in (30, 60, 120):
        g = c2[c2.N == N_].groupby("magnitude")["tpr"]
        m, s = g.mean(), g.std(ddof=0)
        ax.errorbar(m.index, m.values, yerr=s.values, marker="o", ms=4,
                    capsize=3, lw=1.3, label=f"N = {N_}")
    ax.axvline(med, ls=":", color="crimson", lw=1.1,
               label=f"Median condition shift ({med:.3f})")
    ax.set_xlabel("Injected off-diagonal shift (VAR coefficient units)")
    ax.set_ylabel("Power (true-positive rate on injected off-diagonal coefficients)")
    ax.legend(frameon=True, framealpha=0.9, loc="center right")
    fig.tight_layout()
    save(fig, "fig4_sim_power_curve")
    return "written"


def figS1_site_effects():
    df = pd.read_csv(RES / "test_a_results.csv")
    sns.set_theme(style="whitegrid", context="paper"); paper_style.apply()
    fig, ax = plt.subplots(figsize=(SINGLE_COL, 2.3))
    sns.kdeplot(df.eta_squared_raw, ax=ax, label="Raw", fill=True, alpha=0.35,
                clip=(0, None), bw_adjust=0.8)
    sns.kdeplot(df.eta_squared_harmonized, ax=ax, label="ComBat-GAM harmonized",
                fill=True, alpha=0.35, clip=(0, None), bw_adjust=0.8)
    ax.axvline(LARGE_EFFECT, ls="--", color="k", lw=1.0,
               label=r"$\eta^2 = 0.10$ (large effect)")
    ax.set_xlabel(r"Site effect size  $\eta^{2}$  (one-way ANOVA, SITE_ID)")
    ax.set_ylabel("Density over (region, statistic) pairs")
    ax.set_title("Site effects on per-subject BOLD summaries before and after ComBat-GAM")
    ax.legend(frameon=False)
    save(fig, "figS1_site_effects")


def figS2_multivariate():
    df = pd.read_csv(RES / "test_b_results.csv")
    # F recalibration (P1): recompute F-corrected reject and BH p
    nu, p = 2 * 100 - 2, 50
    F = df["T2"].to_numpy() * (nu - p + 1) / (nu * p)
    p_F = fdist.sf(F, p, nu - p + 1)
    rej_F, p_F_bh, _, _ = multipletests(p_F, alpha=0.05, method="fdr_bh")
    df = df.assign(reject_F=rej_F, p_F_fdr=p_F_bh)
    df["pair"] = df["site_1"] + "__" + df["site_2"]
    pair_order = sorted(df["pair"].unique())
    rej_per_region = df.groupby("region")["reject_F"].mean()
    region_order = rej_per_region.sort_values(ascending=False).index.tolist()
    atlas_of = df.groupby("region")["region_orig_atlas_idx"].first()
    p_mat = df.pivot(index="region", columns="pair", values="p_F_fdr").loc[region_order, pair_order]
    sig_mat = df.pivot(index="region", columns="pair", values="reject_F").loc[region_order, pair_order].astype(bool)
    neglog = -np.log10(np.clip(p_mat.values, 1e-300, 1.0))
    vmax = max(float(np.percentile(neglog, 99)), -np.log10(0.05) + 1)
    sns.set_theme(style="white", context="paper"); paper_style.apply()
    fig, ax = plt.subplots(figsize=(DOUBLE_COL, 4.0))
    im = ax.imshow(neglog, aspect="auto", cmap="magma", vmin=0, vmax=vmax)
    sy, sx = np.where(sig_mat.values)
    ax.scatter(sx, sy, marker="x", color="white", s=4, lw=0.3, alpha=0.55)
    ax.set_yticks(range(len(region_order)))
    ax.set_yticklabels([f"r{r} (atlas {int(atlas_of[r])})" for r in region_order], fontsize=3)
    ax.set_xticks(range(len(pair_order)))
    ax.set_xticklabels(pair_order, rotation=90, fontsize=2.5)
    ax.set_xlabel("Site pair")
    ax.set_ylabel("Region (top-50, sorted by F-corrected rejections desc.)")
    ax.set_title("Row-wise Hotelling test of VAR(1) coefficients across ABIDE-I "
                 "site pairs (F-calibrated)")
    cb = fig.colorbar(im, ax=ax, fraction=0.02, pad=0.01)
    cb.set_label(r"$-\log_{10}(p_{\mathrm{FDR}})$ (F-calibrated)")
    save(fig, "figS2_multivariate")


def main():
    fig3_tr_vs_instability()
    f4 = fig4_sim_power_curve()
    figS1_site_effects()
    figS2_multivariate()
    print("FIGURES DONE:", _written)
    print("fig4 status:", f4)


if __name__ == "__main__":
    main()
