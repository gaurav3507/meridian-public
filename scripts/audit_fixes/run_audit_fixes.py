"""Part 1 audit-fix analyses (P1-P8).

Pre-registered in results/audit_fixes/PREREG.md. Reads saved data only (plus the AOMIC
confounds downloaded for P5); reuses fit_var1, bootstrap_site, select_top_regions
(test_b.py), load_abide, load_condition, run_condition, schaefer_networks, enrichment,
NET_ORDER (region_sensitivity.py), aic_bic (sensitivity_lag_alpha/diagnostic_core.py) and
site_diagnostic (cross_pipeline/run_ccs_site_diagnostic.py) unmodified. Writes new files
under results/audit_fixes/ only.

Usage:
  python scripts/audit_fixes/run_audit_fixes.py           # full
  python scripts/audit_fixes/run_audit_fixes.py --quick    # P6 1000 perms; gate full
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.request
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm, f as fdist, chi2, ttest_rel, wilcoxon, spearmanr
from statsmodels.stats.multitest import multipletests

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "scripts" / "sensitivity_lag_alpha"))
sys.path.insert(0, str(ROOT / "scripts" / "cross_pipeline"))
from test_b import fit_var1, bootstrap_site, select_top_regions          # noqa: E402
import region_sensitivity as rs                                          # noqa: E402
from diagnostic_core import aic_bic                                      # noqa: E402

OUT = ROOT / "results" / "audit_fixes"
DATA = ROOT / "data" / "processed"
CONF_DIR = ROOT / "data" / "condition_sms" / "confounds"
CCS_DIR = ROOT / "data" / "raw" / "abide_ccs_cc200"
R = 50
EYE = np.eye(R, dtype=bool)
OFF = ~EYE
FDR_Q = 0.05
SEED = 20260628
CONF_URL = ("https://s3.amazonaws.com/openneuro.org/ds002790/derivatives/fmriprep/"
            "{s}/func/{s}_task-{t}_acq-seq_desc-confounds_regressors.tsv")


def bh(p):
    return multipletests(np.asarray(p).ravel(), alpha=FDR_Q, method="fdr_bh")[0]


# --------------------------------------------------------------------------- #
def gate(rest, wm, topv, sel):
    cv = rs.run_condition(rest, wm, topv); cb = rs.run_condition(rest, wm, sel)
    if (round(cv["overall_reject_pct"], 2), cv["diag_sig"], cv["off_sig"]) != (7.16, 50, 129):
        raise SystemExit(f"GATE FAIL var {(cv['overall_reject_pct'], cv['diag_sig'], cv['off_sig'])}")
    if (round(cb["overall_reject_pct"], 2), cb["diag_sig"], cb["off_sig"]) != (12.20, 49, 256):
        raise SystemExit(f"GATE FAIL bal {(cb['overall_reject_pct'], cb['diag_sig'], cb['off_sig'])}")
    print("GATE: PASS")
    return cv, cb


# --------------------------------------------------------------------------- #
def p1_hotelling():
    df = pd.read_csv(ROOT / "results/test_b_results.csv")
    T2 = df["T2"].to_numpy()
    nu, p = 2 * 100 - 2, 50
    rej_chi2 = int(bh(chi2.sf(T2, p)).sum())
    F = T2 * (nu - p + 1) / (nu * p)
    p_F = fdist.sf(F, p, nu - p + 1)
    rej_F = bh(p_F).sum()
    return {"chi2_rejections": rej_chi2, "F_rejections": int(rej_F),
            "n_tests": len(df), "p_F": p_F.tolist()}


def p2_networks(Xabide, rest, wm, sel, net200):
    def counts(idx):
        n = net200[idx]
        return {k: int((n == k).sum()) for k in rs.NET_ORDER}
    site_top = np.sort(select_top_regions(Xabide, 50))
    cond_top = np.sort(select_top_regions(np.concatenate([rest, wm], 0), 50))
    return {"site_variance": counts(site_top), "condition_variance": counts(cond_top),
            "balanced": counts(sel)}


def p3_condition(rest, wm, topv, cond_var):
    rest_s, wm_s = rest[:, :, topv], wm[:, :, topv]
    rng = np.random.default_rng(SEED)
    b_rest = bootstrap_site(rest_s, 100, rng).astype(np.float64)
    b_wm = bootstrap_site(wm_s, 100, rng).astype(np.float64)
    d = b_rest.mean(0) - b_wm.mean(0)
    se = np.sqrt(b_rest.var(0, ddof=1) + b_wm.var(0, ddof=1))
    z = np.where(se > 0, d / se, 0.0)
    p = 2.0 * norm.sf(np.abs(z))
    reject = bh(p).reshape(R, R)
    assert np.array_equal(reject, cond_var["reject"]), "P3 reject mask != run_condition"
    assert np.allclose(np.abs(z), cond_var["absz"], atol=1e-9), "P3 absz != run_condition"
    az = np.abs(z)
    sig_off = reject & OFF
    return {
        "median_absz_sig_off": float(np.median(az[sig_off])),
        "min_absz_sig_off": float(np.min(az[sig_off])),
        "median_absd_sig_off": float(np.median(np.abs(d)[sig_off])),
        "frac_off_absz_gt_1.96": float((az[OFF] > 1.96).mean()),
        "frac_off_absz_gt_3": float((az[OFF] > 3).mean()),
        "median_absz_diag": float(np.median(az[EYE])),
        "median_absz_off": float(np.median(az[OFF])),
        "committed": {"median_absz_sig_off": 3.45, "min_absz_sig_off": 2.91,
                      "median_absd_sig_off": 0.048, "frac_off_absz_gt_1.96": 0.182,
                      "frac_off_absz_gt_3": 0.0486, "median_absz_diag": 10, "median_absz_off": 1},
    }


# --------------------------------------------------------------------------- #
def p4_ccs():
    from run_ccs_site_diagnostic import site_diagnostic, CCS_AS_SHIPPED
    npz = np.load(DATA / "abide_harmonized.npz", allow_pickle=True)
    fids = np.asarray(npz["subject_ids"], dtype=str)
    meta = pd.DataFrame({
        "FILE_ID": fids, "SITE_ID": np.asarray(npz["site_ids"], dtype=str),
        "AGE_AT_SCAN": npz["age"].astype(float), "SEX": npz["sex"].astype(int),
        "DX_GROUP": npz["dx_group"].astype(int), "func_mean_fd": npz["func_mean_fd"].astype(float)})
    meta["_path"] = meta.FILE_ID.apply(lambda f: CCS_DIR / f"{f}_rois_cc200.1D")
    present = meta[meta._path.apply(lambda p: p.is_file())].reset_index(drop=True)
    missing = int(len(meta) - len(present))
    if len(present) == 0:
        return {"status": "NOT REGENERABLE", "missing_inputs": ["all CCS .1D files"]}
    arrays, lengths = [], []
    for _, r in present.iterrows():
        a = np.loadtxt(r._path, dtype=np.float32)
        lengths.append(a.shape[0]); arrays.append(a)
    T_min = int(min(lengths))
    X_raw = np.stack([a[:T_min] for a in arrays], 0).astype(np.float32)   # as-shipped (no demean)

    from neuroHarmonize import harmonizationLearn
    covars = pd.DataFrame({
        "SITE": present.SITE_ID.astype(str).values, "AGE_AT_SCAN": present.AGE_AT_SCAN.values,
        "SEX": present.SEX.astype(int).values, "DX_GROUP": present.DX_GROUP.astype(int).values,
        "func_mean_fd": present.func_mean_fd.values})

    def combat(Xr):
        mean_signal = Xr.mean(axis=1).astype(np.float64)
        _m, mean_harm = harmonizationLearn(mean_signal, covars, smooth_terms=["AGE_AT_SCAN"])
        corr = (mean_harm - mean_signal).astype(np.float32)
        return (Xr + corr[:, None, :]).astype(np.float32), float(np.abs(corr).mean())

    X_asship, mag_asship = combat(X_raw)
    res = site_diagnostic(X_asship, present.SITE_ID.to_numpy())
    cpac_top = set(select_top_regions(npz["X"], 50).tolist())
    overlap = len(cpac_top & set(res["top50"]))

    # demeaned-to-match-C-PAC: demean each full native series THEN crop (as build_ccs does),
    # not the already-cropped window, so the cropped-window mean is a nonzero residual
    X_dm = np.stack([(a - a.mean(axis=0, keepdims=True))[:T_min] for a in arrays], 0).astype(np.float32)
    _, mag_dm = combat(X_dm)

    raw = np.load(DATA / "abide_raw.npz", allow_pickle=True)["X"].astype(np.float64)
    harm = npz["X"].astype(np.float64)
    mag_cpac = float(np.abs(harm.mean(axis=1) - raw.mean(axis=1)).mean())

    return {"status": "REGENERATED", "n_subjects": int(len(present)), "n_missing": missing,
            "T_min": T_min, "as_shipped": {"overall_pct": round(res["overall_pct"], 2),
            "median_absz": round(res["median_absz"], 3), "diag_unstable": res["diag_unstable"],
            "off_unstable": res["off_unstable"], "top50_overlap": overlap},
            "as_shipped_committed": CCS_AS_SHIPPED,
            "combat_magnitude": {"ccs_as_shipped": mag_asship, "ccs_demeaned": mag_dm,
                                 "cpac": mag_cpac},
            "combat_magnitude_manuscript": {"ccs_as_shipped": 1063.9, "ccs_demeaned": 0.2225,
                                            "cpac": 0.203}}


# --------------------------------------------------------------------------- #
def _dl_confounds(subs):
    CONF_DIR.mkdir(parents=True, exist_ok=True)
    missing = []
    for s in subs:
        for t in ("restingstate", "workingmemory"):
            dst = CONF_DIR / f"{s}_task-{t}_acq-seq_desc-confounds_regressors.tsv"
            if dst.exists():
                continue
            try:
                urllib.request.urlretrieve(CONF_URL.format(s=s, t=t), dst)
            except Exception:
                if dst.exists():
                    dst.unlink()
                missing.append(dst.name)
    if missing:
        raise SystemExit(f"P5 FAIL missing confounds ({len(missing)}): {missing[:4]}...")


def _mean_fd(sub, task):
    p = CONF_DIR / f"{sub}_task-{task}_acq-seq_desc-confounds_regressors.tsv"
    fd = pd.read_csv(p, sep="\t")["framewise_displacement"].to_numpy()[1:160]
    return float(np.nanmean(fd))


def p5_motion(rest, wm, topv, subs, cond_var_reject):
    _dl_confounds(subs)
    fd_rest = np.array([_mean_fd(s, "restingstate") for s in subs])
    fd_wm = np.array([_mean_fd(s, "workingmemory") for s in subs])
    wil = wilcoxon(fd_rest, fd_wm)
    high = int(np.sum((fd_rest > 0.2) | (fd_wm > 0.2)))
    rest_s, wm_s = rest[:, :, topv], wm[:, :, topv]
    edge = np.empty(len(subs))
    for k in range(len(subs)):
        a = fit_var1(rest_s[k:k+1].astype(np.float64))
        b = fit_var1(wm_s[k:k+1].astype(np.float64))
        edge[k] = np.abs((a - b)[OFF]).mean()
    dfd = fd_wm - fd_rest
    mfd = (fd_rest + fd_wm) / 2
    sp_d = spearmanr(dfd, edge); sp_m = spearmanr(mfd, edge)
    low = (fd_rest <= 0.2) & (fd_wm <= 0.2)
    rl, wl = rest[low], wm[low]
    # low-motion paired (keep full-sample variance set)
    rc = np.stack([fit_var1(rl[:, :, topv][k:k+1].astype(np.float64)) for k in range(low.sum())])
    wc = np.stack([fit_var1(wl[:, :, topv][k:k+1].astype(np.float64)) for k in range(low.sum())])
    _, pv = ttest_rel(rc, wc, axis=0)
    rej_p = bh(pv).reshape(R, R)
    # low-motion pooled unpaired
    cp = rs.run_condition(rl, wl, topv)
    dec = ("explained-away/MOTION-SENSITIVE" if not (
        int((rej_p & OFF).sum()) >= 37 and (abs(sp_d.statistic) < 0.3 or sp_d.pvalue >= 0.01))
        else "motion does not explain Claim C")
    return {"fd_rest_mean": float(fd_rest.mean()), "fd_rest_sd": float(fd_rest.std(ddof=1)),
            "fd_wm_mean": float(fd_wm.mean()), "fd_wm_sd": float(fd_wm.std(ddof=1)),
            "wilcoxon_p": float(wil.pvalue), "n_high_motion": high,
            "spearman_edge_vs_dFD": {"rho": float(sp_d.statistic), "p": float(sp_d.pvalue)},
            "spearman_edge_vs_meanFD": {"rho": float(sp_m.statistic), "p": float(sp_m.pvalue)},
            "low_motion_n": int(low.sum()),
            "low_motion_paired_diag": int((rej_p & EYE).sum()),
            "low_motion_paired_off": int((rej_p & OFF).sum()),
            "low_motion_pooled_diag": cp["diag_sig"], "low_motion_pooled_off": cp["off_sig"],
            "decision": dec}


# --------------------------------------------------------------------------- #
def p6_enrichment(rest, wm, idx_set, net200, nperm):
    cond = rs.run_condition(rest, wm, idx_set)
    net50 = net200[idx_set]
    sig_off = cond["reject"] & OFF
    ii, jj = np.where(sig_off)                       # i target, j source
    order = {n: k for k, n in enumerate(rs.NET_ORDER)}
    def obs_matrix(labels):
        m = np.zeros((7, 7))
        src = np.array([order[labels[j]] for j in jj])
        tgt = np.array([order[labels[i]] for i in ii])
        np.add.at(m, (src, tgt), 1.0)
        return m
    obs = obs_matrix(net50)
    n = np.array([(net50 == x).sum() for x in rs.NET_ORDER], float)
    avail = np.outer(n, n).copy()
    for k in range(7):
        avail[k, k] = n[k] * (n[k] - 1)
    nsig = int(sig_off.sum())
    exp = nsig * avail / avail.sum()
    emask = exp > 0
    G_obs = float(((obs[emask] - exp[emask]) ** 2 / exp[emask]).sum())
    present_nets = [k for k in range(7) if n[k] > 0]
    src_obs = obs.sum(1); tgt_obs = obs.sum(0)
    rng = np.random.default_rng(SEED)
    Gge = 0; src_null = {k: [] for k in present_nets}; tgt_null = {k: [] for k in present_nets}
    for _ in range(nperm):
        lab = net50[rng.permutation(len(net50))]
        om = obs_matrix(lab)
        Gp = ((om[emask] - exp[emask]) ** 2 / exp[emask]).sum()
        if Gp >= G_obs:
            Gge += 1
        so = om.sum(1); to = om.sum(0)
        for k in present_nets:
            src_null[k].append(so[k]); tgt_null[k].append(to[k])
    g_p = (1 + Gge) / (nperm + 1)
    rows = []
    for k in present_nets:
        for kind, o_obs, nullv, esum in (("source", src_obs[k], src_null[k], exp[k, :].sum()),
                                         ("target", tgt_obs[k], tgt_null[k], exp[:, k].sum())):
            nv = np.array(nullv)
            p_lo = (1 + np.sum(nv <= o_obs)) / (nperm + 1)
            p_hi = (1 + np.sum(nv >= o_obs)) / (nperm + 1)
            p2 = min(1.0, 2 * min(p_lo, p_hi))
            rows.append({"network": rs.NET_ORDER[k], "direction": kind,
                         "obs": float(o_obs), "exp": float(esum),
                         "ratio": float(o_obs / esum) if esum > 0 else None, "p": p2})
    rej = bh([r["p"] for r in rows])
    for r, q in zip(rows, rej):
        r["survives_bh"] = bool(q)
    surv = [r for r in rows if r["survives_bh"]]
    diffuse = (g_p >= 0.05 and len(surv) == 0)
    return {"n_sig": nsig, "G": G_obs, "global_p": float(g_p), "nperm": nperm,
            "per_network": rows, "survivors": surv,
            "decision": "diffuse" if diffuse else "enriched/depleted networks named"}


# --------------------------------------------------------------------------- #
def p7_alpha(rest, wm, topv):
    rest_s, wm_s = rest[:, :, topv], wm[:, :, topv]
    out = {}
    for a in (0.1, 1, 10, 100):
        rc = np.stack([fit_var1(rest_s[k:k+1].astype(np.float64), alpha=a) for k in range(rest.shape[0])])
        wc = np.stack([fit_var1(wm_s[k:k+1].astype(np.float64), alpha=a) for k in range(wm.shape[0])])
        _, pv = ttest_rel(rc, wc, axis=0)
        rej = bh(pv).reshape(R, R)
        out[str(a)] = {"diag": int((rej & EYE).sum()), "off": int((rej & OFF).sum())}
    return out


# --------------------------------------------------------------------------- #
def p8_varorder(Xabide, sidabide, rest, wm, topv, topcc):
    vp = pd.read_csv(ROOT / "results/sensitivity/var_p_sensitivity.csv")
    rates = []
    for _, r in vp.iterrows():
        rates.append({"kind": r.kind, "p": int(r.p),
                      "diag_rate": r.diag_unstable / r.diag_total,
                      "off_rate": r.off_unstable / r.off_total})

    def ic_select(groups):
        aic_sum = {}; bic_sum = {}
        for p in range(1, 6):
            a_t = b_t = 0.0
            for g in groups:
                a, b, _ = aic_bic(g[:, (5 - p):, :], p)
                a_t += a; b_t += b
            aic_sum[p] = a_t; bic_sum[p] = b_t
        return (min(aic_sum, key=aic_sum.get), min(bic_sum, key=bic_sum.get),
                {k: aic_sum[k] for k in aic_sum}, {k: bic_sum[k] for k in bic_sum})

    sites = sorted(np.unique(sidabide).tolist())
    Xcc = Xabide[:, :, topcc].astype(np.float64)
    site_groups = [Xcc[sidabide == s] for s in sites]
    rest_g = [rest[:, :, topv].astype(np.float64)]
    wm_g = [wm[:, :, topv].astype(np.float64)]
    comb_g = [np.concatenate([rest[:, :, topv], wm[:, :, topv]], 0).astype(np.float64)]
    out = {"rates": rates}
    for name, groups in (("ABIDE", site_groups), ("AOMIC_rest", rest_g),
                         ("AOMIC_wm", wm_g), ("AOMIC_combined", comb_g)):
        ap, bp, aics, bics = ic_select(groups)
        out[name] = {"aic_order": ap, "bic_order": bp,
                     "aic": {str(k): v for k, v in aics.items()},
                     "bic": {str(k): v for k, v in bics.items()}}
    return out


# --------------------------------------------------------------------------- #
def main(quick):
    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    nperm = 1000 if quick else 10000

    Xab, sidab = rs.load_abide()
    rest, wm = rs.load_condition()
    net200 = rs.schaefer_networks()
    sel = pd.read_csv(ROOT / "results/region_sensitivity/balanced_regions.csv").region_id.to_numpy()
    topv = np.sort(select_top_regions(np.concatenate([rest, wm], 0), 50))
    boot = np.load(DATA / "test_b_bootstrap.npz", allow_pickle=True)
    topcc = boot["top_region_idx"]
    cc = np.load(DATA / "abide_harmonized.npz", allow_pickle=True)   # CC200, for P8
    Xcc, sidcc = cc["X"].astype(np.float32), np.asarray(cc["site_ids"])
    assert np.array_equal(topcc, select_top_regions(Xcc, 50)), "P8 top_region_idx mismatch"
    subs = sorted(p.name[:-9] for p in (ROOT / "data/condition_sms/ts").glob("*_rest.npy")
                  if (ROOT / f"data/condition_sms/ts/{p.name[:-9]}_wm.npy").exists())

    cond_var, cond_bal = gate(rest, wm, topv, sel)

    print("P1..P8")
    res = {"gate": "PASS",
           "P1": p1_hotelling(),
           "P2": p2_networks(Xab, rest, wm, sel, net200),
           "P3": p3_condition(rest, wm, topv, cond_var),
           "P4": p4_ccs(),
           "P5": p5_motion(rest, wm, topv, subs, cond_var["reject"]),
           "P6": {"variance": p6_enrichment(rest, wm, topv, net200, nperm),
                  "balanced": p6_enrichment(rest, wm, sel, net200, nperm)},
           "P7": p7_alpha(rest, wm, topv),
           "P8": p8_varorder(Xcc, sidcc, rest, wm, topv, topcc)}
    res["P1"].pop("p_F", None)
    res["runtime_seconds"] = time.time() - t0

    (OUT / "ccs_regenerated.json").write_text(json.dumps(res["P4"], indent=2))
    (OUT / "summary.json").write_text(json.dumps(res, indent=2))
    _write_md(res)
    print(f"\nDONE {res['runtime_seconds']:.1f}s | P1 chi2 {res['P1']['chi2_rejections']} "
          f"F {res['P1']['F_rejections']} | P7 a1 {res['P7']['1']} | "
          f"P5 {res['P5']['decision']} | P6 var {res['P6']['variance']['decision']}")
    return res


def _write_md(res):
    L = ["# Audit fixes (Part 1) results", "", "Pre-registered in PREREG.md. Gate PASS.", ""]
    p1 = res["P1"]; L += [f"## P1 Hotelling: chi2 {p1['chi2_rejections']} / F {p1['F_rejections']} of {p1['n_tests']}", ""]
    L += ["## P2 Table S1 networks (per NET_ORDER)"]
    for k in ("site_variance", "condition_variance", "balanced"):
        L.append(f"- {k}: {res['P2'][k]}")
    p3 = res["P3"]; L += ["", "## P3 condition characterization (vs committed)"]
    for k in ("median_absz_sig_off", "min_absz_sig_off", "median_absd_sig_off",
              "frac_off_absz_gt_1.96", "frac_off_absz_gt_3", "median_absz_diag", "median_absz_off"):
        L.append(f"- {k}: {p3[k]:.4g}  (committed {p3['committed'][k]})")
    p4 = res["P4"]; L += ["", f"## P4 CCS: {p4['status']}"]
    if p4["status"] == "REGENERATED":
        L.append(f"- as-shipped regenerated: {p4['as_shipped']} (committed {p4['as_shipped_committed']})")
        L.append(f"- ComBat magnitude: {p4['combat_magnitude']} (manuscript {p4['combat_magnitude_manuscript']})")
    p5 = res["P5"]; L += ["", "## P5 motion",
        f"- FD rest {p5['fd_rest_mean']:.3f} ({p5['fd_rest_sd']:.3f}); WM {p5['fd_wm_mean']:.3f} ({p5['fd_wm_sd']:.3f}); Wilcoxon p {p5['wilcoxon_p']:.3g}; high-motion n {p5['n_high_motion']}",
        f"- Spearman edge vs dFD rho {p5['spearman_edge_vs_dFD']['rho']:.3f} (p {p5['spearman_edge_vs_dFD']['p']:.3g}); vs meanFD rho {p5['spearman_edge_vs_meanFD']['rho']:.3f} (p {p5['spearman_edge_vs_meanFD']['p']:.3g})",
        f"- low-motion n {p5['low_motion_n']}; paired diag/off {p5['low_motion_paired_diag']}/{p5['low_motion_paired_off']}; pooled diag/off {p5['low_motion_pooled_diag']}/{p5['low_motion_pooled_off']}",
        f"- decision: {p5['decision']}"]
    L += ["", "## P6 enrichment null"]
    for s in ("variance", "balanced"):
        e = res["P6"][s]
        L.append(f"- {s}: G {e['G']:.2f} global p {e['global_p']:.4g}; survivors {[(r['network'],r['direction'],round(r['ratio'],2),round(r['p'],4)) for r in e['survivors']]}; decision {e['decision']}")
    L += ["", "## P7 alpha sweep (paired diag/off)"]
    for a in ("0.1", "1", "10", "100"):
        L.append(f"- alpha {a}: diag {res['P7'][a]['diag']} off {res['P7'][a]['off']}")
    L += ["", "## P8 VAR order"]
    for name in ("ABIDE", "AOMIC_rest", "AOMIC_wm", "AOMIC_combined"):
        d = res["P8"][name]; L.append(f"- {name}: AIC p={d['aic_order']} BIC p={d['bic_order']}")
    L += ["", "rates per order:"]
    for r in res["P8"]["rates"]:
        L.append(f"  {r['kind']} p{r['p']}: diag {r['diag_rate']:.4f} off {r['off_rate']:.4f}")
    L += ["", f"runtime_seconds: {res['runtime_seconds']:.1f}", ""]
    (OUT / "summary.md").write_text("\n".join(L) + "\n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--quick", action="store_true")
    main(ap.parse_args().quick)
