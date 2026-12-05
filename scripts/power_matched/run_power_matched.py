"""Power-matched site vs condition experiments (reviewer audit).

Pre-registered in results/power_matched/PREREG.md. Reads saved data only; reuses
fit_var1, bootstrap_site (test_b.py) and load_abide, load_condition, run_site,
run_condition (region_sensitivity.py) unmodified. Writes new files under
results/power_matched/ only. Changes no existing script, result, figure, constant or seed.

Usage:
  python scripts/power_matched/run_power_matched.py            # full run
  python scripts/power_matched/run_power_matched.py --quick    # smoke test
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm, mannwhitneyu
from statsmodels.stats.multitest import multipletests

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
from test_b import fit_var1, bootstrap_site                     # noqa: E402
import region_sensitivity as rs                                 # noqa: E402

OUT = ROOT / "results" / "power_matched"
BAL_CSV = ROOT / "results" / "region_sensitivity" / "balanced_regions.csv"
MEASURED_TR = ROOT / "results" / "measured_tr.csv"
SUMMARY_JSON = ROOT / "results" / "region_sensitivity" / "summary.json"

R = 50
EYE = np.eye(R, dtype=bool)
OFF = ~EYE
FDR_Q = 0.05
BOOT_SEED = 20260628
SPLIT_SEED = 20261025
T_CROP = 116
T_TR = 58                      # volumes 0..57
DEC_SLICE = slice(0, 115, 2)   # volumes 0,2,...,114 (58 volumes)
TR2_VOLS = slice(0, 58)        # volumes 0..57
CTL_VOLS = slice(58, 116)      # volumes 58..115

BAL_REGIONS_SPEC = [0, 4, 5, 20, 23, 26, 32, 37, 38, 42, 43, 44, 45, 47, 55, 56, 57, 67,
                    71, 73, 75, 86, 89, 93, 98, 99, 100, 104, 110, 112, 115, 117, 123,
                    128, 129, 133, 141, 146, 157, 167, 170, 172, 177, 178, 180, 183, 190,
                    193, 194, 196]


# --------------------------------------------------------------------------- #
# Wald test and per-replicate metrics                                         #
# --------------------------------------------------------------------------- #
def wald(bA, bB):
    """bA, bB: (n_boot, R, R) float64 bootstrap coefficient draws."""
    d = bA.mean(0) - bB.mean(0)
    v = bA.var(0, ddof=1) + bB.var(0, ddof=1)
    z = np.where(v > 0, d / np.sqrt(v), 0.0)
    p = 2.0 * norm.sf(np.abs(z))
    return d, v, z, p


def rep_metrics(d, v, z, p):
    reject = multipletests(p.ravel(), alpha=FDR_Q, method="fdr_bh")[0].reshape(R, R)
    E = d * d - v
    tot = float(E.sum())
    return {
        "n_diag_rej": int(reject[EYE].sum()),
        "n_off_rej": int(reject[OFF].sum()),
        "E_diag": float(E[EYE].mean()),
        "E_off": float(E[OFF].mean()),
        "share_off": (float(E[OFF].sum() / tot) if tot != 0 else float("nan")),
    }


def boot_two_sample(A_ts, B_ts, boot_rng, B):
    bA = bootstrap_site(A_ts, B, boot_rng).astype(np.float64)
    bB = bootstrap_site(B_ts, B, boot_rng).astype(np.float64)
    return wald(bA, bB)


def n_eff(na, nb):
    return 2.0 * na * nb / (na + nb)


def map_null(na, nb, kind):
    """kind in {'3N','3R','3T'}. Returns (null_n, n_eff)."""
    ne = n_eff(na, nb)
    if ne < 42.5:
        b = 30
    elif ne < 69.5:
        b = 55
    elif ne < 97.5:
        b = 84
    else:
        b = 111
    if kind == "3N" and b == 111:
        b = 84
    return b, ne


# --------------------------------------------------------------------------- #
# STEP B: ORACLE GATE                                                         #
# --------------------------------------------------------------------------- #
def oracle_gate(X, site_ids, rest, wm, sel):
    def fail(msg):
        print("ORACLE: FAIL")
        print("  first mismatch:", msg)
        raise SystemExit(1)

    if X.shape != (742, 116, 200):
        fail(f"ABIDE X shape {X.shape} != (742,116,200)")
    if len(np.unique(site_ids)) != 14:
        fail(f"{len(np.unique(site_ids))} sites != 14")
    if rest.shape != (222, 160, 200) or wm.shape != (222, 160, 200):
        fail(f"AOMIC shapes rest {rest.shape} wm {wm.shape} != (222,160,200)")
    if list(sel) != BAL_REGIONS_SPEC:
        fail("balanced_regions.csv region_id does not equal the pre-registered list")

    tr = pd.read_csv(MEASURED_TR)
    uniq, cnt = np.unique(site_ids, return_counts=True)
    npz_counts = {str(s): int(c) for s, c in zip(uniq, cnt)}
    if set(tr.site.astype(str)) != set(npz_counts):
        fail("measured_tr site set != npz site_ids")
    for _, r in tr.iterrows():
        if npz_counts[str(r.site)] != int(r.N):
            fail(f"site {r.site} npz count {npz_counts[str(r.site)]} != measured_tr N {int(r.N)}")

    # 2. reproduce RUN A of region_sensitivity summary.json
    a_site = rs.run_site(X, site_ids, sel)
    a_cond = rs.run_condition(rest, wm, sel)
    checks = [
        ("site overall", round(a_site["overall_reject_pct"], 3), 1.239),
        ("site median_absz", round(a_site["median_absz"], 3), 0.739),
        ("site diag", a_site["diag_unstable"], 50),
        ("site off", a_site["off_unstable"], 0),
        ("cond overall", round(a_cond["overall_reject_pct"], 2), 12.20),
        ("cond median_absz", round(a_cond["median_absz"], 3), 1.112),
        ("cond diag", a_cond["diag_sig"], 49),
        ("cond off", a_cond["off_sig"], 256),
    ]
    for name, got, want in checks:
        if got != want:
            fail(f"RUN A {name}: got {got}, want {want}")

    # 3. 1S joint-BH recurrent counts equal run_site (50 / 0)
    mean_s, var_s, _ = _site_bootstrap(X, site_ids, sel)
    P, _, _ = _site_pair_pvals(mean_s, var_s, site_ids)
    reject = multipletests(P.ravel(), alpha=FDR_Q, method="fdr_bh")[0].reshape(P.shape)
    rej_frac = reject.mean(0)
    unstable = rej_frac > 0.20
    d_un, o_un = int(unstable[EYE].sum()), int(unstable[OFF].sum())
    if (d_un, o_un) != (a_site["diag_unstable"], a_site["off_unstable"]):
        fail(f"1S joint-BH recurrent ({d_un},{o_un}) != run_site "
             f"({a_site['diag_unstable']},{a_site['off_unstable']})")
    if (d_un, o_un) != (50, 0):
        fail(f"1S joint-BH recurrent ({d_un},{o_un}) != (50,0)")

    print("ORACLE: PASS")


# --------------------------------------------------------------------------- #
# 1S helpers (run_site procedure, reused for gate and Experiment 1S)          #
# --------------------------------------------------------------------------- #
def _site_bootstrap(X, site_ids, sel):
    Xs = X[:, :, sel]
    sites = sorted(np.unique(site_ids).tolist())
    rng = np.random.default_rng(rs.RNG_SEED)
    mean_s, var_s = {}, {}
    for s in sites:
        b = bootstrap_site(Xs[site_ids == s], rs.N_BOOT, rng).astype(np.float64)
        mean_s[s] = b.mean(0)
        var_s[s] = b.var(0, ddof=1)
    return mean_s, var_s, sites


def _site_pair_pvals(mean_s, var_s, site_ids):
    sites = sorted(np.unique(site_ids).tolist())
    counts = {s: int((site_ids == s).sum()) for s in sites}
    pairs = list(combinations(range(len(sites)), 2))
    P = np.empty((len(pairs), R, R))
    D = np.empty((len(pairs), R, R))
    V = np.empty((len(pairs), R, R))
    sizes = []
    for k, (a, b) in enumerate(pairs):
        d = mean_s[sites[a]] - mean_s[sites[b]]
        v = var_s[sites[a]] + var_s[sites[b]]
        z = np.where(v > 0, d / np.sqrt(v), 0.0)
        P[k] = 2.0 * norm.sf(np.abs(z))
        D[k] = d
        V[k] = v
        sizes.append((counts[sites[a]], counts[sites[b]]))
    return P, (D, V), sizes


# --------------------------------------------------------------------------- #
# Null arms (Experiment 3)                                                    #
# --------------------------------------------------------------------------- #
def run_null_arm(kind, pool_ts, n_list, nrep, B, rows):
    """pool_ts: (n_pool, T, R). Returns refs[(kind,n)] = {p95_noff,p95_Eoff,sd_Eoff}."""
    refs = {}
    npool = pool_ts.shape[0]
    for n in n_list:
        boot_rng = np.random.default_rng(BOOT_SEED)
        split_rng = np.random.default_rng(SPLIT_SEED)
        noff, Eoff, zall, pall = [], [], [], []
        recs = []
        for rep in range(nrep):
            perm = split_rng.permutation(npool)
            A_idx = np.sort(perm[:n])
            B_idx = np.sort(perm[n:2 * n])
            d, v, z, p = boot_two_sample(pool_ts[A_idx], pool_ts[B_idx], boot_rng, B)
            m = rep_metrics(d, v, z, p)
            noff.append(m["n_off_rej"]); Eoff.append(m["E_off"])
            zall.append(z.ravel()); pall.append(p.ravel())
            recs.append((rep, n, n, n_eff(n, n), m))
        Eoff = np.array(Eoff)
        sd_Eoff = float(Eoff.std(ddof=1))
        refs[(kind, n)] = {
            "p95_noff": float(np.percentile(noff, 95)),
            "p95_Eoff": float(np.percentile(Eoff, 95)),
            "sd_Eoff": sd_Eoff,
            "any_off_frac": float(np.mean(np.array(noff) >= 1)),
            "mean_off_rej": float(np.mean(noff)),
            "sd_z": float(np.concatenate(zall).std(ddof=1)),
            "frac_p_lt_05": float(np.mean(np.concatenate(pall) < 0.05)),
        }
        for rep, na, nb, ne, m in recs:
            E_std = (m["E_off"] / sd_Eoff) if sd_Eoff > 0 else float("nan")
            rows.append({"experiment": "3", "arm": kind, "null_n": n, "replicate": rep,
                         "n_a": na, "n_b": nb, "n_eff": ne, "E_std": E_std,
                         "above_null": "", **{k: m[k] for k in
                         ("n_diag_rej", "n_off_rej", "E_diag", "E_off", "share_off")}})
    return refs


# --------------------------------------------------------------------------- #
# Experiment arms that map to a null (1S, 1C, 1T, 2S, 2C)                      #
# --------------------------------------------------------------------------- #
def finalize_rep(exp, arm, rep_idx, na, nb, kind, m, refs, rows):
    null_n, ne = map_null(na, nb, kind)
    ref = refs[(kind, null_n)]
    E_std = (m["E_off"] / ref["sd_Eoff"]) if ref["sd_Eoff"] > 0 else float("nan")
    above = bool(m["n_off_rej"] > ref["p95_noff"] and m["E_off"] > ref["p95_Eoff"])
    above_count_only = bool(m["n_off_rej"] > ref["p95_noff"])
    rows.append({"experiment": exp, "arm": arm, "null_n": null_n,
                 "replicate": rep_idx, "n_a": na, "n_b": nb, "n_eff": ne,
                 "E_std": E_std, "above_null": above,
                 **{k: m[k] for k in ("n_diag_rej", "n_off_rej", "E_diag",
                                      "E_off", "share_off")}})
    return {"above": above, "above_count_only": above_count_only,
            "E_std": E_std, "n_off_rej": m["n_off_rej"], "na": na, "nb": nb}


# --------------------------------------------------------------------------- #
# main                                                                        #
# --------------------------------------------------------------------------- #
def main(quick):
    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    B = 20 if quick else 100
    nrep_null = 20 if quick else 100
    nrep_main = 5 if quick else 91

    X, site_ids = rs.load_abide()
    rest, wm = rs.load_condition()
    sel = pd.read_csv(BAL_CSV).region_id.to_numpy()

    oracle_gate(X, site_ids, rest, wm, sel)

    # cropped, region-selected views
    Xb = X[:, :, sel]                            # (742,116,50)
    restb = rest[:, :T_CROP, sel]                # (222,116,50)
    wmb = wm[:, :T_CROP, sel]
    tr = pd.read_csv(MEASURED_TR)
    tr2_sites = sorted(tr[tr.tr_s == 2.0].site.astype(str).tolist())
    tr2_mask = np.isin(site_ids.astype(str), tr2_sites)
    tr2_idx = np.flatnonzero(tr2_mask)           # ascending, 534

    rows = []           # per_replicate rows
    refs = {}

    # ---------------- EXPERIMENT 3 (null references) ----------------------- #
    print("EXP3 null arms ...")
    refs.update(run_null_arm("3N", Xb[site_ids == "NYU"], [30, 55, 84],
                             nrep_null, B, rows))
    refs.update(run_null_arm("3R", restb, [30, 55, 84, 111], nrep_null, B, rows))
    refs.update(run_null_arm("3T", Xb[tr2_idx][:, TR2_VOLS, :], [30, 55, 84, 111],
                             nrep_null, B, rows))

    # ---------------- EXPERIMENT 1S --------------------------------------- #
    print("EXP1S ...")
    mean_s, var_s, sites = _site_bootstrap(X, site_ids, sel)
    P, (D, V), sizes = _site_pair_pvals(mean_s, var_s, site_ids)
    reject_joint = multipletests(P.ravel(), alpha=FDR_Q, method="fdr_bh")[0].reshape(P.shape)
    rej_frac = reject_joint.mean(0)
    s1_recur = {"diag": int((rej_frac > 0.20)[EYE].sum()),
                "off": int((rej_frac > 0.20)[OFF].sum())}
    s1_stats = []
    for k in range(P.shape[0]):
        d, v, z, p = D[k], V[k], np.where(V[k] > 0, D[k] / np.sqrt(V[k]), 0.0), P[k]
        m = rep_metrics(d, v, z, p)
        na, nb = sizes[k]
        s1_stats.append(finalize_rep("1", "1S", k, na, nb, "3N", m, refs, rows))

    # ---------------- EXPERIMENT 1C --------------------------------------- #
    print("EXP1C ...")
    boot_rng = np.random.default_rng(BOOT_SEED)
    split_rng = np.random.default_rng(SPLIT_SEED)
    s1c_stats = []
    for k in range(min(nrep_main, len(sizes))):
        na, nb = sizes[k]
        if na + nb > 222:
            if na >= nb:
                na = 222 - nb
            else:
                nb = 222 - na
        perm = split_rng.permutation(222)
        A_idx = np.sort(perm[:na]); B_idx = np.sort(perm[na:na + nb])
        d, v, z, p = boot_two_sample(restb[A_idx], wmb[B_idx], boot_rng, B)
        m = rep_metrics(d, v, z, p)
        s1c_stats.append(finalize_rep("1", "1C", k, na, nb, "3R", m, refs, rows))

    # ---------------- EXPERIMENT 1T (positive control) -------------------- #
    print("EXP1T ...")
    boot_rng = np.random.default_rng(BOOT_SEED)
    split_rng = np.random.default_rng(SPLIT_SEED)
    s1t_stats = []
    for k in range(min(nrep_main, len(sizes))):
        na, nb = sizes[k]
        perm = split_rng.permutation(tr2_idx.shape[0])
        A_rows = tr2_idx[np.sort(perm[:na])]
        B_rows = tr2_idx[np.sort(perm[na:na + nb])]
        A_ts = Xb[A_rows][:, TR2_VOLS, :]
        B_ts = Xb[B_rows][:, DEC_SLICE, :]
        d, v, z, p = boot_two_sample(A_ts, B_ts, boot_rng, B)
        m = rep_metrics(d, v, z, p)
        s1t_stats.append(finalize_rep("1", "1T", k, na, nb, "3T", m, refs, rows))

    # ---------------- EXPERIMENT 2S --------------------------------------- #
    print("EXP2S ...")
    boot_rng = np.random.default_rng(BOOT_SEED)
    split_rng = np.random.default_rng(SPLIT_SEED)
    contrasts = [("site", s) for s in tr2_sites] + [("pair", ("NYU", "UM_1"))]
    s2s_stats = []
    for ci, (kind_c, info) in enumerate(contrasts):
        if kind_c == "site":
            s = info
            A_rows = np.flatnonzero(site_ids.astype(str) == s)
            other = tr2_mask & (site_ids.astype(str) != s)
            B_rows = np.sort(split_rng.choice(np.flatnonzero(other), 111, replace=False))
            label = f"{s}_vs_other8"
        else:
            A_rows = np.flatnonzero(site_ids.astype(str) == info[0])
            B_rows = np.flatnonzero(site_ids.astype(str) == info[1])
            label = "NYU_vs_UM_1"
        na, nb = len(A_rows), len(B_rows)
        d, v, z, p = boot_two_sample(Xb[A_rows][:, :T_CROP, :],
                                     Xb[B_rows][:, :T_CROP, :], boot_rng, B)
        m = rep_metrics(d, v, z, p)
        st = finalize_rep("2", "2S", ci, na, nb, "3N", m, refs, rows)
        st["label"] = label
        s2s_stats.append(st)

    # ---------------- EXPERIMENT 2C --------------------------------------- #
    print("EXP2C ...")
    boot_rng = np.random.default_rng(BOOT_SEED)
    split_rng = np.random.default_rng(SPLIT_SEED)
    s2c_stats = []
    for ci, st in enumerate(s2s_stats):
        na, nb = st["na"], st["nb"]
        if na + nb > 222:
            if na >= nb:
                na = 222 - nb
            else:
                nb = 222 - na
        perm = split_rng.permutation(222)
        A_idx = np.sort(perm[:na]); B_idx = np.sort(perm[na:na + nb])
        d, v, z, p = boot_two_sample(restb[A_idx], wmb[B_idx], boot_rng, B)
        m = rep_metrics(d, v, z, p)
        st2 = finalize_rep("2", "2C", ci, na, nb, "3R", m, refs, rows)
        st2["label"] = st["label"]
        s2c_stats.append(st2)

    # ---------------- EXPERIMENT 4 (paired within-subject) ---------------- #
    print("EXP4 ...")
    Xtr2 = Xb[tr2_idx]                                  # (534,116,50)
    exp4 = {}
    for name, a1, a2 in [("decimation", Xtr2[:, TR2_VOLS, :], Xtr2[:, DEC_SLICE, :]),
                         ("control", Xtr2[:, TR2_VOLS, :], Xtr2[:, CTL_VOLS, :])]:
        rng = np.random.default_rng(BOOT_SEED)
        n_sub = Xtr2.shape[0]
        db = np.empty((B, R, R))
        for b in range(B):
            idx = rng.integers(0, n_sub, n_sub)
            db[b] = fit_var1(a1[idx]) - fit_var1(a2[idx])
        dA = db.mean(0)
        sd = db.std(0, ddof=1)
        z = np.where(sd > 0, dA / sd, 0.0)
        p = 2.0 * norm.sf(np.abs(z))
        reject = multipletests(p.ravel(), alpha=FDR_Q, method="fdr_bh")[0].reshape(R, R)
        exp4[name] = {
            "n_diag_rej": int(reject[EYE].sum()), "n_off_rej": int(reject[OFF].sum()),
            "median_absdA_diag": float(np.median(np.abs(dA[EYE]))),
            "median_absdA_off": float(np.median(np.abs(dA[OFF]))),
        }
    A2 = fit_var1(Xtr2[:, TR2_VOLS, :])
    A4 = fit_var1(Xtr2[:, DEC_SLICE, :])
    A2b = fit_var1(Xtr2[:, CTL_VOLS, :])

    def corr_off(a, b):
        return float(np.corrcoef(a[OFF].ravel(), b[OFF].ravel())[0, 1])

    exp4["corr_A4_A2sq"] = corr_off(A4, A2 @ A2)
    exp4["corr_A4_A2"] = corr_off(A4, A2)
    exp4["corr_dA4A2_A2sqA2"] = corr_off(A4 - A2, A2 @ A2 - A2)
    exp4["control_corr_A2b_A2"] = corr_off(A2b, A2)

    # ---------------- decisions ------------------------------------------- #
    def frac_above(stats):
        return float(np.mean([s["above"] for s in stats])) if stats else 0.0

    def frac_above_count(stats):
        return float(np.mean([s["above_count_only"] for s in stats])) if stats else 0.0

    def med_estd(stats):
        return float(np.median([s["E_std"] for s in stats])) if stats else float("nan")

    f_1s, f_1c, f_1t = frac_above(s1_stats), frac_above(s1c_stats), frac_above(s1t_stats)
    if f_1s > 0.10:
        D1 = "FAILS-SITE"
    elif f_1c < 0.5:
        D1 = "FAILS-POWER"
    elif med_estd(s1c_stats) > med_estd(s1_stats):
        D1 = "HOLDS"
    else:
        D1 = "INCONCLUSIVE"

    n2s_above = sum(s["above"] for s in s2s_stats)
    n2c_above = sum(s["above"] for s in s2c_stats)
    if n2s_above > 2:
        D2 = "FAILS-SITE"
    elif n2c_above >= 7:
        D2 = "HOLDS"
    else:
        D2 = "INCONCLUSIVE"

    D3 = "bounds TR-doubling shift" if f_1t >= 0.5 else "site null is weak evidence"

    def d4(ref):
        if ref["any_off_frac"] <= 0.10 and 0.8 <= ref["sd_z"] <= 1.2:
            return "calibrated"
        return "conservative" if ref["sd_z"] < 0.8 else "anticonservative"

    # MWU descriptive
    def arm_vals(stats, key):
        return np.array([s[key] for s in stats], float)

    mwu = {}
    try:
        mwu["n_off_rej"] = float(mannwhitneyu(
            arm_vals(s1c_stats, "n_off_rej"), arm_vals(s1_stats, "n_off_rej"),
            alternative="greater").pvalue)
        mwu["E_std"] = float(mannwhitneyu(
            arm_vals(s1c_stats, "E_std"), arm_vals(s1_stats, "E_std"),
            alternative="greater").pvalue)
    except ValueError as e:
        mwu = {"error": str(e)}

    runtime = time.time() - t0

    summary = {
        "quick": quick, "B": B, "nrep_null": nrep_null, "nrep_main": nrep_main,
        "oracle": "PASS",
        "exp3_null": {f"{k[0]}_n{k[1]}": v for k, v in refs.items()},
        "exp3_d4": {f"{k[0]}_n{k[1]}": d4(v) for k, v in refs.items()},
        "exp1": {
            "1S": {"recurrent_jointBH": s1_recur,
                   "n_off_rej_median": float(np.median(arm_vals(s1_stats, "n_off_rej"))),
                   "n_off_rej_iqr": _iqr(arm_vals(s1_stats, "n_off_rej")),
                   "E_std_median": med_estd(s1_stats), "E_std_iqr": _iqr(arm_vals(s1_stats, "E_std")),
                   "frac_above_null": f_1s, "frac_above_count_only": frac_above_count(s1_stats)},
            "1C": {"n_off_rej_median": float(np.median(arm_vals(s1c_stats, "n_off_rej"))),
                   "n_off_rej_iqr": _iqr(arm_vals(s1c_stats, "n_off_rej")),
                   "E_std_median": med_estd(s1c_stats), "E_std_iqr": _iqr(arm_vals(s1c_stats, "E_std")),
                   "frac_above_null": f_1c, "frac_above_count_only": frac_above_count(s1c_stats)},
            "1T": {"n_off_rej_median": float(np.median(arm_vals(s1t_stats, "n_off_rej"))),
                   "n_off_rej_iqr": _iqr(arm_vals(s1t_stats, "n_off_rej")),
                   "E_std_median": med_estd(s1t_stats), "E_std_iqr": _iqr(arm_vals(s1t_stats, "E_std")),
                   "frac_above_null": f_1t, "frac_above_count_only": frac_above_count(s1t_stats)},
        },
        "exp2": {
            "2S": [{"label": s["label"], "n_a": s["na"], "n_b": s["nb"],
                    "n_off_rej": s["n_off_rej"], "E_std": s["E_std"], "above_null": s["above"]}
                   for s in s2s_stats],
            "2C": [{"label": s["label"], "n_a": s["na"], "n_b": s["nb"],
                    "n_off_rej": s["n_off_rej"], "E_std": s["E_std"], "above_null": s["above"]}
                   for s in s2c_stats],
            "2S_n_above": int(n2s_above), "2C_n_above": int(n2c_above),
        },
        "exp4": exp4,
        "decisions": {"D1": D1, "D2": D2,
                      "D3": {"frac_1T_above_null": f_1t, "reading": D3}},
        "mwu_descriptive": mwu,
        "runtime_seconds": runtime,
    }
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2))
    col_order = ["experiment", "arm", "null_n", "replicate", "n_a", "n_b", "n_eff",
                 "n_diag_rej", "n_off_rej", "E_diag", "E_off", "E_std", "share_off",
                 "above_null"]
    pd.DataFrame(rows)[col_order].to_csv(OUT / "per_replicate.csv", index=False)
    _write_md(summary)

    print(f"\nDONE in {runtime:.1f}s. D1={D1} D2={D2} D3(frac 1T above={f_1t:.3f})")
    print(f"1S above={f_1s:.3f} 1C above={f_1c:.3f} 1T above={f_1t:.3f}")
    print(f"2S above={n2s_above}/10 2C above={n2c_above}/10")
    print(f"EXP4 decimation off_rej={exp4['decimation']['n_off_rej']} "
          f"corr(A4,A2@A2)={exp4['corr_A4_A2sq']:.3f} corr(A4,A2)={exp4['corr_A4_A2']:.3f}")
    return summary


def _iqr(a):
    return [float(np.percentile(a, 25)), float(np.percentile(a, 75))]


def _write_md(s):
    L = ["# Power-matched site vs condition: results", "",
         "Pre-registered in PREREG.md. Saved data only; nothing existing changed.", "",
         f"Settings: B={s['B']}, nrep_null={s['nrep_null']}, nrep_main={s['nrep_main']}, "
         f"oracle {s['oracle']}.", "",
         "## EXP3 null references and D4 calibration", "",
         "arm_n | any_off_frac | mean_off_rej | SD_z | frac_p<0.05 | p95_noff | p95_Eoff | SD_Eoff | D4",
         "---|---|---|---|---|---|---|---|---"]
    for k, v in s["exp3_null"].items():
        L.append(f"{k} | {v['any_off_frac']:.3f} | {v['mean_off_rej']:.3f} | {v['sd_z']:.3f} | "
                 f"{v['frac_p_lt_05']:.3f} | {v['p95_noff']:.1f} | {v['p95_Eoff']:.4g} | "
                 f"{v['sd_Eoff']:.4g} | {s['exp3_d4'][k]}")
    e1 = s["exp1"]
    L += ["", "## EXP1", "",
          f"1S recurrent joint-BH: diag {e1['1S']['recurrent_jointBH']['diag']}, "
          f"off {e1['1S']['recurrent_jointBH']['off']}", "",
          "arm | n_off_rej median [IQR] | E_std median [IQR] | frac above null | frac above (count only)",
          "---|---|---|---|---"]
    for arm in ("1S", "1C", "1T"):
        a = e1[arm]
        L.append(f"{arm} | {a['n_off_rej_median']:.1f} {a['n_off_rej_iqr']} | "
                 f"{a['E_std_median']:.3f} {[round(x,3) for x in a['E_std_iqr']]} | "
                 f"{a['frac_above_null']:.3f} | {a['frac_above_count_only']:.3f}")
    L += ["", f"D1: {s['decisions']['D1']}",
          f"D3: frac 1T above null = {s['decisions']['D3']['frac_1T_above_null']:.3f} "
          f"({s['decisions']['D3']['reading']})", "",
          "## EXP2", "",
          "2S contrast | n_a | n_b | n_off_rej | E_std | above_null",
          "---|---|---|---|---|---"]
    for r in s["exp2"]["2S"]:
        L.append(f"{r['label']} | {r['n_a']} | {r['n_b']} | {r['n_off_rej']} | "
                 f"{r['E_std']:.3f} | {r['above_null']}")
    L += ["", "2C replicate | n_a | n_b | n_off_rej | E_std | above_null",
          "---|---|---|---|---|---"]
    for r in s["exp2"]["2C"]:
        L.append(f"{r['label']} | {r['n_a']} | {r['n_b']} | {r['n_off_rej']} | "
                 f"{r['E_std']:.3f} | {r['above_null']}")
    L += ["", f"2S above null: {s['exp2']['2S_n_above']}/10; "
          f"2C above null: {s['exp2']['2C_n_above']}/10", f"D2: {s['decisions']['D2']}",
          "", "## EXP4 (paired within-subject)", ""]
    e4 = s["exp4"]
    for nm in ("decimation", "control"):
        c = e4[nm]
        L.append(f"{nm}: diag_rej {c['n_diag_rej']}, off_rej {c['n_off_rej']}, "
                 f"median abs dA diag {c['median_absdA_diag']:.4g}, off {c['median_absdA_off']:.4g}")
    L += ["", f"corr(A4, A2@A2) off = {e4['corr_A4_A2sq']:.3f}",
          f"corr(A4, A2) off = {e4['corr_A4_A2']:.3f}",
          f"corr(A4-A2, A2@A2-A2) off = {e4['corr_dA4A2_A2sqA2']:.3f}",
          f"control corr(A2b, A2) off = {e4['control_corr_A2b_A2']:.3f}",
          "", "## MWU (descriptive, 1C vs 1S, greater)",
          f"n_off_rej p = {s['mwu_descriptive'].get('n_off_rej', 'NA')}; "
          f"E_std p = {s['mwu_descriptive'].get('E_std', 'NA')}",
          "", f"runtime_seconds: {s['runtime_seconds']:.1f}", ""]
    (OUT / "summary.md").write_text("\n".join(L) + "\n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()
    main(args.quick)
