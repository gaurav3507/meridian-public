"""Crop-offset and sham-regression robustness check for the VAR(1) headline analyses.

Pre-registered in results/offset_check/PREREG.md. Reads saved data only (plus the AOMIC WM
events files downloaded for V2S); reuses fit_var1, bootstrap_site, select_top_regions
(test_b.py), load_abide, load_condition, run_site, run_condition (region_sensitivity.py)
and _task_design (condition_sms/fetch_parcellate.py) unmodified. Writes new files under
results/offset_check/ only. Changes no existing script, result, figure, constant or seed.

Usage:
  python scripts/offset_check/run_offset_check.py           # full
  python scripts/offset_check/run_offset_check.py --quick    # smoke (gate stays full)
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
from scipy.stats import norm, spearmanr, ttest_rel, mannwhitneyu
from statsmodels.stats.multitest import multipletests

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "scripts" / "condition_sms"))
from test_b import fit_var1, bootstrap_site, select_top_regions      # noqa: E402
import region_sensitivity as rs                                      # noqa: E402

OUT = ROOT / "results" / "offset_check"
DATA = ROOT / "data" / "processed"
CC200_1D = ROOT / "data/raw/abide_i_cc200/Outputs/cpac/filt_global/rois_cc200"
EVENTS_DIR = ROOT / "data" / "condition_sms" / "events"
BAL_CSV = ROOT / "results" / "region_sensitivity" / "balanced_regions.csv"
MEASURED_TR = ROOT / "results" / "measured_tr.csv"
TC_PAIRS = ROOT / "results" / "test_c_pairs.csv"

R = 50
EYE = np.eye(R, dtype=bool)
OFF = ~EYE
FDR_Q = 0.05
SEED = 20260628
NPERM_FULL = 10000
B_FULL = 100
S3 = "https://s3.amazonaws.com/openneuro.org/ds002790/{s}/func/{s}_task-workingmemory_acq-seq_events.tsv"


# --------------------------------------------------------------------------- #
# variant transforms                                                          #
# --------------------------------------------------------------------------- #
def apply_variant(X, variant):
    """X: (N, T, Rfull). V0 identity; V1 demean per subject-region over window;
    V2 demean then divide by per subject-region SD (ddof=1)."""
    if variant == "V0":
        return X
    Xd = X - X.mean(axis=1, keepdims=True)
    if variant == "V1":
        return Xd
    sd = X.std(axis=1, ddof=1, keepdims=True)
    sd = np.where(sd > 0, sd, 1.0)
    return Xd / sd


def project_task(series, D):
    """series (T, Rsel) or (N,T,R); remove column space of D (T,k) via residual maker."""
    P = D @ np.linalg.pinv(D)            # (T,T)
    return series - P @ series


# --------------------------------------------------------------------------- #
# Wald + metrics                                                              #
# --------------------------------------------------------------------------- #
def wald_pairs(mean_s, var_s, sites):
    pairs = list(combinations(range(len(sites)), 2))
    P = np.empty((len(pairs), R, R)); AZ = np.empty((len(pairs), R, R))
    for k, (a, b) in enumerate(pairs):
        d = mean_s[sites[a]] - mean_s[sites[b]]
        se = np.sqrt(var_s[sites[a]] + var_s[sites[b]])
        z = np.where(se > 0, d / se, 0.0)
        P[k] = 2.0 * norm.sf(np.abs(z)); AZ[k] = np.abs(z)
    return pairs, P, AZ


def build_boots(Xs, sid, sites, B):
    rng = np.random.default_rng(SEED)
    mean_s, var_s, boots = {}, {}, {}
    for s in sites:
        b = bootstrap_site(Xs[sid == s], B, rng).astype(np.float64)
        boots[s] = b; mean_s[s] = b.mean(0); var_s[s] = b.var(0, ddof=1)
    return mean_s, var_s, boots


def two_sided_p(null, obs):
    null = np.asarray(null, float); null = null[np.isfinite(null)]
    return float((1 + np.sum(np.abs(null) >= abs(obs))) / (len(null) + 1))


def matched_contrast(delta, ndiag):
    m = delta == 0
    if m.sum() == 0 or (~m).sum() == 0:
        return np.nan
    return float(np.median(ndiag[m]) - np.median(ndiag[~m]))


def tr_permutation(sites, trd, pairs, ndiag, noff, nperm):
    tr_vec = np.array([trd[s] for s in sites])
    i1 = np.array([a for a, b in pairs]); i2 = np.array([b for a, b in pairs])
    delta = np.abs(tr_vec[i1] - tr_vec[i2])
    rd = spearmanr(delta, ndiag)[0]; ro = spearmanr(delta, noff)[0]
    con_obs = matched_contrast(delta, ndiag)
    rng = np.random.default_rng(SEED)
    rdn, ron, con = [], [], []
    for _ in range(nperm):
        perm = rng.permutation(len(sites)); tp = tr_vec[perm]
        dd = np.abs(tp[i1] - tp[i2])
        rdn.append(spearmanr(dd, ndiag)[0]); ron.append(spearmanr(dd, noff)[0])
        con.append(matched_contrast(dd, ndiag))
    return {"rho_diag": float(rd), "p_diag": two_sided_p(rdn, rd),
            "rho_off": float(ro), "p_off": two_sided_p(ron, ro),
            "contrast": float(con_obs) if np.isfinite(con_obs) else None,
            "p_contrast": two_sided_p(con, con_obs), "delta": delta}


def s1_analysis(Xcc, sid, top, sites, trd, B, nperm):
    Xs = Xcc[:, :, top]
    mean_s, var_s, boots = build_boots(Xs, sid, sites, B)
    pairs, P, AZ = wald_pairs(mean_s, var_s, sites)
    rej = multipletests(P.ravel(), alpha=FDR_Q, method="fdr_bh")[0].reshape(len(pairs), R, R)
    frac = rej.mean(0)
    ndiag = np.array([int(rej[k][EYE].sum()) for k in range(len(pairs))])
    noff = np.array([int(rej[k][OFF].sum()) for k in range(len(pairs))])
    trp = tr_permutation(sites, trd, pairs, ndiag, noff, nperm)
    delta = trp.pop("delta")
    m = delta == 0
    mwu_d = float(mannwhitneyu(ndiag[m], ndiag[~m], alternative="two-sided").pvalue) \
        if m.sum() and (~m).sum() else float("nan")
    mwu_o = float(mannwhitneyu(noff[m], noff[~m], alternative="two-sided").pvalue) \
        if m.sum() and (~m).sum() else float("nan")
    return {
        "overall_pct": float(rej.mean() * 100), "median_absz": float(np.median(AZ)),
        "recurrent_diag": int((frac > 0.20)[EYE].sum()),
        "recurrent_off": int((frac > 0.20)[OFF].sum()),
        "ndiag": ndiag.tolist(), "noff": noff.tolist(),
        "tr": trp,
        "matched_median_diag": float(np.median(ndiag[m])) if m.sum() else None,
        "mismatched_median_diag": float(np.median(ndiag[~m])) if (~m).sum() else None,
        "matched_median_off": float(np.median(noff[m])) if m.sum() else None,
        "mismatched_median_off": float(np.median(noff[~m])) if (~m).sum() else None,
        "mwu_p_diag": mwu_d, "mwu_p_off": mwu_o,
        "pairs": pairs, "boots": boots,
    }


# --------------------------------------------------------------------------- #
# offset diagnostics                                                          #
# --------------------------------------------------------------------------- #
def offset_stats(Xg):
    wmeans = Xg.mean(axis=1)                       # (n, R)
    between = wmeans.var(axis=0, ddof=1)
    within = Xg.var(axis=1, ddof=1).mean(axis=0)
    ratio = float(between.mean() / within.mean())
    C = np.corrcoef(wmeans, rowvar=False)
    off = C[~np.eye(C.shape[0], dtype=bool)]
    return ratio, float(np.nanmean(np.abs(off)))


def native_lengths(file_ids):
    lens = {}
    for fid in file_ids:
        p = CC200_1D / f"{fid}_rois_cc200.1D"
        if not p.exists():
            return None
        n = 0
        with open(p) as f:
            for line in f:
                s = line.strip()
                if s and not s.startswith("#"):
                    n += 1
        lens[fid] = n
    return lens


# --------------------------------------------------------------------------- #
# V2S events download + sham regression                                       #
# --------------------------------------------------------------------------- #
def ensure_events(subs):
    EVENTS_DIR.mkdir(parents=True, exist_ok=True)
    missing = []
    for s in subs:
        dst = EVENTS_DIR / f"{s}_task-workingmemory_acq-seq_events.tsv"
        if dst.exists():
            continue
        try:
            urllib.request.urlretrieve(S3.format(s=s), dst)
        except Exception:
            if dst.exists():
                dst.unlink()
            missing.append(s)
    if missing:
        raise SystemExit(f"V2S FAIL: missing WM events for {len(missing)} subjects: "
                         f"{missing[:5]}{'...' if len(missing) > 5 else ''}")


def v2s_transform(rest, wm, subs):
    from fetch_parcellate import _task_design           # import here (fetches atlas)
    ensure_events(subs)
    rest_p = np.empty_like(rest); wm_p = np.empty_like(wm)
    removed = []
    for k, s in enumerate(subs):
        ev = EVENTS_DIR / f"{s}_task-workingmemory_acq-seq_events.tsv"
        Dm = _task_design(ev, 160).to_numpy()
        Dc = np.column_stack([Dm, np.ones(160)])      # add constant column
        rest_p[k] = project_task(rest[k], Dc)
        wp = project_task(wm[k], Dc)
        wm_p[k] = wp
        v0 = wm[k].var(axis=0).sum()
        removed.append(1 - (wp.var(axis=0).sum() / v0) if v0 > 0 else 0.0)
    # then V2 (demean + rescale)
    return apply_variant(rest_p, "V2"), apply_variant(wm_p, "V2"), float(np.mean(removed))


# --------------------------------------------------------------------------- #
# ORACLE GATE (always full)                                                   #
# --------------------------------------------------------------------------- #
def oracle_gate(Xh, sidh, Xsch, sidsch, rest, wm, sites, trd, sel, topcc, topv):
    def fail(m):
        print("ORACLE: FAIL\n  first mismatch:", m); raise SystemExit(1)

    # 1 CC200
    boot = np.load(DATA / "test_b_bootstrap.npz", allow_pickle=True)
    if not np.array_equal(topcc, boot["top_region_idx"]):
        fail("top_region_idx != npz")
    s1 = s1_analysis(Xh, sidh, topcc, sites, trd, B_FULL, NPERM_FULL)
    for s in sites:
        if not np.allclose(s1["boots"][s], boot[f"boot_{s}"].astype(np.float64), atol=1e-5):
            fail(f"bootstrap {s} not allclose npz")
    if round(s1["overall_pct"], 2) != 1.06:
        fail(f"CC200 overall {round(s1['overall_pct'],2)} != 1.06")
    if round(s1["median_absz"], 3) != 0.750:
        fail(f"CC200 median|z| {round(s1['median_absz'],3)} != 0.750")
    if (s1["recurrent_diag"], s1["recurrent_off"]) != (49, 0):
        fail(f"CC200 recurrent {(s1['recurrent_diag'], s1['recurrent_off'])} != (49,0)")
    tc = pd.read_csv(TC_PAIRS)
    tcd = {tuple(sorted((r.site_1, r.site_2))): (int(r.n_diag_reject), int(r.n_offdiag_reject))
           for _, r in tc.iterrows()}
    for k, (a, b) in enumerate(s1["pairs"]):
        if tcd[tuple(sorted((sites[a], sites[b])))] != (s1["ndiag"][k], s1["noff"][k]):
            fail(f"per-pair {sites[a]},{sites[b]} != test_c_pairs")
    # 2 Schaefer balanced
    a_site = rs.run_site(Xsch, sidsch, sel)
    if (round(a_site["overall_reject_pct"], 3), round(a_site["median_absz"], 3),
            a_site["diag_unstable"], a_site["off_unstable"]) != (1.239, 0.739, 50, 0):
        fail(f"Schaefer balanced {(a_site['overall_reject_pct'], a_site['median_absz'], a_site['diag_unstable'], a_site['off_unstable'])} != (1.239,0.739,50,0)")
    # 3 TR permutation
    tr = s1["tr"]
    if f"{tr['p_diag']:.4g}" != "9.999e-05":
        fail(f"TR p_diag {tr['p_diag']:.4g} != 9.999e-05")
    if round(tr["p_off"], 4) != 0.3459:
        fail(f"TR p_off {round(tr['p_off'],4)} != 0.3459")
    if round(tr["p_contrast"], 3) != 0.002:
        fail(f"TR p_contrast {round(tr['p_contrast'],3)} != 0.002")
    # 4 AOMIC
    cv = rs.run_condition(rest, wm, topv); cb = rs.run_condition(rest, wm, sel)
    if (round(cv["overall_reject_pct"], 2), cv["diag_sig"], cv["off_sig"]) != (7.16, 50, 129):
        fail(f"AOMIC var {(cv['overall_reject_pct'], cv['diag_sig'], cv['off_sig'])} != (7.16,50,129)")
    if (round(cb["overall_reject_pct"], 2), cb["diag_sig"], cb["off_sig"]) != (12.20, 49, 256):
        fail(f"AOMIC bal {(cb['overall_reject_pct'], cb['diag_sig'], cb['off_sig'])} != (12.20,49,256)")
    pd_ = paired_condition(rest, wm, topv, "V0")
    if (pd_["diag"], pd_["off"]) != (48, 74):
        fail(f"AOMIC paired {(pd_['diag'], pd_['off'])} != (48,74)")
    print("ORACLE: PASS")
    return s1  # reuse V0 S1


def paired_condition(rest, wm, top, variant, rest_t=None, wm_t=None):
    rs_ = (rest_t if rest_t is not None else apply_variant(rest, variant))[:, :, top]
    ws_ = (wm_t if wm_t is not None else apply_variant(wm, variant))[:, :, top]
    rc = np.stack([fit_var1(rs_[k:k+1]) for k in range(rs_.shape[0])])
    wc = np.stack([fit_var1(ws_[k:k+1]) for k in range(ws_.shape[0])])
    _, pv = ttest_rel(rc, wc, axis=0)
    rej = multipletests(pv.ravel(), alpha=FDR_Q, method="fdr_bh")[0].reshape(R, R)
    return {"diag": int(rej[EYE].sum()), "off": int(rej[OFF].sum()),
            "reject": rej, "rc": rc, "wc": wc}


# --------------------------------------------------------------------------- #
# main                                                                        #
# --------------------------------------------------------------------------- #
def main(quick):
    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    B = 20 if quick else B_FULL
    nperm = 1000 if quick else NPERM_FULL

    Xh, sidh = _load(DATA / "abide_harmonized.npz")
    Xraw, _ = _load(DATA / "abide_raw.npz")
    Xsch, sidsch = _load(DATA / "abide_schaefer_harmonized.npz")
    rest, wm = rs.load_condition()
    subs = sorted(p.name[:-9] for p in (ROOT / "data/condition_sms/ts").glob("*_rest.npy")
                  if (ROOT / f"data/condition_sms/ts/{p.name[:-9]}_wm.npy").exists())

    sites = sorted(np.unique(sidh).tolist())
    tr = pd.read_csv(MEASURED_TR); trd = dict(zip(tr.site, tr.tr_s))
    sel = pd.read_csv(BAL_CSV).region_id.to_numpy()
    boot = np.load(DATA / "test_b_bootstrap.npz", allow_pickle=True)
    topcc = boot["top_region_idx"]
    topv = select_top_regions(np.concatenate([rest, wm], 0), 50)

    # ---- V1 raw vs harmonized equality
    dh = apply_variant(Xh.astype(np.float64), "V1"); dr = apply_variant(Xraw.astype(np.float64), "V1")
    v1_eq = bool(np.max(np.abs(dh - dr)) < 1e-4 * np.median(Xh.std(axis=1)))

    # ---- GATE (full) + V0 S1
    s1_v0 = oracle_gate(Xh, sidh, Xsch, sidsch, rest, wm, sites, trd, sel, topcc, topv)

    # ---- S1 across variants
    S1 = {"V0": s1_v0}
    for v in ("V1", "V2"):
        S1[v] = s1_analysis(apply_variant(Xh, v), sidh, topcc, sites, trd, B, nperm)

    # ---- S2 across variants
    S2 = {}
    for v in ("V0", "V1", "V2"):
        r = rs.run_site(apply_variant(Xsch, v), sidsch, sel)
        S2[v] = {"overall_pct": float(r["overall_reject_pct"]), "median_absz": float(r["median_absz"]),
                 "recurrent_diag": int(r["diag_unstable"]), "recurrent_off": int(r["off_unstable"])}

    # ---- C1 across variants (var + bal)
    C1 = {}
    v2s_removed = None
    for v in ("V0", "V1", "V2", "V2S"):
        if v == "V2S":
            rt, wt, v2s_removed = v2s_transform(rest, wm, subs)
        else:
            rt, wt = apply_variant(rest, v), apply_variant(wm, v)
        cv = rs.run_condition(rt, wt, topv); cb = rs.run_condition(rt, wt, sel)
        C1[v] = {"var": {"overall_pct": float(cv["overall_reject_pct"]), "diag": cv["diag_sig"], "off": cv["off_sig"]},
                 "bal": {"overall_pct": float(cb["overall_reject_pct"]), "diag": cb["diag_sig"], "off": cb["off_sig"]},
                 "_rt": rt, "_wt": wt}

    # ---- C2 paired across variants
    C2 = {}
    pv0 = paired_condition(rest, wm, topv, "V0")
    C2["V0"] = {"diag": pv0["diag"], "off": pv0["off"]}
    pv1 = paired_condition(rest, wm, topv, "V1")
    C2["V1"] = {"diag": pv1["diag"], "off": pv1["off"]}
    c2_v1_eq = bool(np.array_equal(pv0["reject"], pv1["reject"])
                    and np.allclose(pv0["rc"], pv1["rc"], atol=1e-5)
                    and np.allclose(pv0["wc"], pv1["wc"], atol=1e-5))
    pv2 = paired_condition(rest, wm, topv, "V2")
    C2["V2"] = {"diag": pv2["diag"], "off": pv2["off"]}
    pv2s = paired_condition(None, None, topv, "V2S", rest_t=C1["V2S"]["_rt"], wm_t=C1["V2S"]["_wt"])
    C2["V2S"] = {"diag": pv2s["diag"], "off": pv2s["off"]}

    for v in C1:                                     # drop heavy arrays before serialising
        C1[v].pop("_rt"); C1[v].pop("_wt")

    # ---- offset diagnostics (V0, fixed sets)
    Xh_sel = Xh[:, :, topcc]
    per_site = []
    for s in sites:
        ratio, mac = offset_stats(Xh_sel[sidh == s])
        per_site.append({"site": s, "TR": float(trd[s]), "ratio": ratio, "mean_abs_corr": mac})
    rest_ratio, rest_mac = offset_stats(rest[:, :, topv])
    wm_ratio, wm_mac = offset_stats(wm[:, :, topv])
    fids = _load(DATA / "abide_raw.npz", key="subject_ids")
    nat = native_lengths([str(x) for x in fids])
    len_src = "1D files"
    if nat is None:
        nat = None; len_src = "measured_tr.csv T (fallback)"
    site_len = {}
    if nat is not None:
        for s in sites:
            ids = [str(f) for f, sg in zip(fids, sidh) if sg == s]
            site_len[s] = float(np.mean([nat[i] for i in ids]))
    else:
        tt = pd.read_csv(MEASURED_TR); site_len = dict(zip(tt.site, tt["T"].astype(float)))
    ratios = np.array([d["ratio"] for d in per_site])
    trs = np.array([d["TR"] for d in per_site])
    lens = np.array([site_len[d["site"]] for d in per_site])
    sp_tr = float(spearmanr(ratios, trs)[0]); sp_len = float(spearmanr(ratios, lens)[0])
    for d in per_site:
        d["native_len"] = site_len[d["site"]]

    # ---- decisions
    def claim_A(vk):
        s1, s2 = S1[vk], S2[vk]
        if s1["recurrent_diag"] >= 45 and s1["recurrent_off"] <= 2 and \
           s2["recurrent_diag"] >= 45 and s2["recurrent_off"] <= 2:
            return "SURVIVES"
        if s1["recurrent_diag"] >= 25 and s1["recurrent_off"] <= 10 and \
           s2["recurrent_diag"] >= 25 and s2["recurrent_off"] <= 10:
            return "REDUCED"
        return "FAILS"

    def claim_B(vk):
        t = S1[vk]["tr"]
        if t["rho_diag"] >= 0.80 and t["p_diag"] < 0.001 and t["p_off"] >= 0.05:
            return "SURVIVES"
        if t["rho_diag"] >= 0.50 and t["p_diag"] < 0.01 and t["p_off"] >= 0.01:
            return "REDUCED"
        return "FAILS"

    def claim_C(vk):
        c2 = C2[vk]["off"]; cv = C1[vk]["var"]["off"]; cb = C1[vk]["bal"]["off"]
        if c2 >= 37 and cv >= 65 and cb >= 128:
            return "SURVIVES"
        if c2 >= 20 and cv >= 33:
            return "REDUCED"
        return "FAILS"

    sev = {"SURVIVES": 0, "REDUCED": 1, "FAILS": 2}
    worst = lambda ls: max(ls, key=lambda x: sev[x])
    A = {v: claim_A(v) for v in ("V0", "V1", "V2")}
    Bc = {v: claim_B(v) for v in ("V0", "V1", "V2")}
    Cc = {v: claim_C(v) for v in ("V0", "V1", "V2", "V2S")}
    A["overall"] = worst([A["V1"], A["V2"]])
    Bc["overall"] = worst([Bc["V1"], Bc["V2"]])
    Cc["overall"] = worst([Cc["V1"], Cc["V2"], Cc["V2S"]])

    runtime = time.time() - t0
    summary = {
        "quick": quick, "B": B, "nperm": nperm, "oracle": "PASS",
        "v1_raw_vs_harmonized_equal": v1_eq, "c2_V1_eq_V0": c2_v1_eq,
        "v2s_wm_variance_removed_mean": v2s_removed,
        "offset": {"abide_per_site": per_site,
                   "spearman_ratio_vs_TR": sp_tr, "spearman_ratio_vs_length": sp_len,
                   "length_source": len_src,
                   "aomic_rest_ratio": rest_ratio, "aomic_wm_ratio": wm_ratio,
                   "mean_abs_corr_abide": float(np.mean([d["mean_abs_corr"] for d in per_site])),
                   "mean_abs_corr_aomic_rest": rest_mac, "mean_abs_corr_aomic_wm": wm_mac},
        "S1": {v: _s1_pub(S1[v]) for v in S1},
        "S2": S2, "C1": C1, "C2": C2,
        "claims": {"A": A, "B": Bc, "C": Cc},
        "runtime_seconds": runtime,
    }
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2))
    _write_comparison(summary)
    _write_md(summary)
    print(f"\nDONE {runtime:.1f}s | A={A['overall']} B={Bc['overall']} C={Cc['overall']}")
    print(f"S1 recurrent diag/off V0 {S1['V0']['recurrent_diag']}/{S1['V0']['recurrent_off']} "
          f"V1 {S1['V1']['recurrent_diag']}/{S1['V1']['recurrent_off']} "
          f"V2 {S1['V2']['recurrent_diag']}/{S1['V2']['recurrent_off']}")
    print(f"C2 off V0/V1/V2/V2S {C2['V0']['off']}/{C2['V1']['off']}/{C2['V2']['off']}/{C2['V2S']['off']}")
    print(f"v1_eq={v1_eq} c2_V1_eq_V0={c2_v1_eq} v2s_removed={v2s_removed}")
    return summary


def _s1_pub(s):
    return {k: s[k] for k in ("overall_pct", "median_absz", "recurrent_diag", "recurrent_off",
                              "tr", "matched_median_diag", "mismatched_median_diag",
                              "matched_median_off", "mismatched_median_off",
                              "mwu_p_diag", "mwu_p_off")}


def _load(path, key="X"):
    z = np.load(path, allow_pickle=True)
    if key == "X":
        return z["X"].astype(np.float32), z["site_ids"]
    return z[key]


def _write_comparison(s):
    rows = []
    committed = {("S1", "overall_pct"): 1.06, ("S1", "median_absz"): 0.750,
                 ("S1", "recurrent_diag"): 49, ("S1", "recurrent_off"): 0,
                 ("S2", "overall_pct"): 1.239, ("S2", "median_absz"): 0.739,
                 ("S2", "recurrent_diag"): 50, ("S2", "recurrent_off"): 0,
                 ("C1var", "off"): 129, ("C1bal", "off"): 256, ("C2", "off"): 74, ("C2", "diag"): 48}
    def add(analysis, metric, vals):
        rows.append({"analysis": analysis, "metric": metric,
                     "committed": committed.get((analysis, metric), ""),
                     **{v: vals.get(v, "") for v in ("V0", "V1", "V2", "V2S")}})
    for m in ("overall_pct", "median_absz", "recurrent_diag", "recurrent_off"):
        add("S1", m, {v: s["S1"][v][m] for v in ("V0", "V1", "V2")})
        add("S2", m, {v: s["S2"][v][m] for v in ("V0", "V1", "V2")})
    add("S1", "rho_diag", {v: s["S1"][v]["tr"]["rho_diag"] for v in ("V0", "V1", "V2")})
    add("S1", "p_diag", {v: s["S1"][v]["tr"]["p_diag"] for v in ("V0", "V1", "V2")})
    add("S1", "p_off", {v: s["S1"][v]["tr"]["p_off"] for v in ("V0", "V1", "V2")})
    for rs_ in ("var", "bal"):
        for m in ("overall_pct", "diag", "off"):
            add(f"C1{rs_}", m, {v: s["C1"][v][rs_][m] for v in ("V0", "V1", "V2", "V2S")})
    for m in ("diag", "off"):
        add("C2", m, {v: s["C2"][v][m] for v in ("V0", "V1", "V2", "V2S")})
    pd.DataFrame(rows).to_csv(OUT / "comparison.csv", index=False)


def _write_md(s):
    L = ["# Crop-offset and sham-regression check: results", "",
         "Pre-registered in PREREG.md. Saved data only; nothing existing changed.", "",
         f"oracle {s['oracle']}; B={s['B']} nperm={s['nperm']}; "
         f"V1 raw==harmonized {s['v1_raw_vs_harmonized_equal']}; "
         f"C2 V1==V0 {s['c2_V1_eq_V0']}; V2S WM variance removed "
         f"{s['v2s_wm_variance_removed_mean']}.", "",
         "## Claims (label per variant; overall = worst)",
         f"- A: V0 - V1 {s['claims']['A']['V1']} V2 {s['claims']['A']['V2']} -> {s['claims']['A']['overall']}",
         f"- B: V1 {s['claims']['B']['V1']} V2 {s['claims']['B']['V2']} -> {s['claims']['B']['overall']}",
         f"- C: V1 {s['claims']['C']['V1']} V2 {s['claims']['C']['V2']} V2S {s['claims']['C']['V2S']} -> {s['claims']['C']['overall']}",
         "", "## S1 ABIDE CC200 (per variant)",
         "variant | overall% | med|z| | rec diag | rec off | rho_diag (p) | rho_off (p) | matched/mismatched med diag | med off (MWU p)",
         "---|---|---|---|---|---|---|---|---"]
    for v in ("V0", "V1", "V2"):
        a = s["S1"][v]; t = a["tr"]
        L.append(f"{v} | {a['overall_pct']:.2f} | {a['median_absz']:.3f} | {a['recurrent_diag']} | "
                 f"{a['recurrent_off']} | {t['rho_diag']:.3f} ({t['p_diag']:.4g}) | "
                 f"{t['rho_off']:.3f} ({t['p_off']:.4g}) | {a['matched_median_diag']}/{a['mismatched_median_diag']} | "
                 f"{a['matched_median_off']}/{a['mismatched_median_off']} (MWU d {a['mwu_p_diag']:.3g}, o {a['mwu_p_off']:.3g})")
    L += ["", "## S2 ABIDE Schaefer balanced",
          "variant | overall% | med|z| | rec diag | rec off", "---|---|---|---|---"]
    for v in ("V0", "V1", "V2"):
        a = s["S2"][v]
        L.append(f"{v} | {a['overall_pct']:.3f} | {a['median_absz']:.3f} | {a['recurrent_diag']} | {a['recurrent_off']}")
    L += ["", "## C1 AOMIC unpaired (var | bal)",
          "variant | var overall% | var diag | var off | bal overall% | bal diag | bal off",
          "---|---|---|---|---|---|---"]
    for v in ("V0", "V1", "V2", "V2S"):
        c = s["C1"][v]
        L.append(f"{v} | {c['var']['overall_pct']:.2f} | {c['var']['diag']} | {c['var']['off']} | "
                 f"{c['bal']['overall_pct']:.2f} | {c['bal']['diag']} | {c['bal']['off']}")
    L += ["", "## C2 AOMIC paired (variance-based)", "variant | diag | off", "---|---|---"]
    for v in ("V0", "V1", "V2", "V2S"):
        L.append(f"{v} | {s['C2'][v]['diag']} | {s['C2'][v]['off']}")
    o = s["offset"]
    L += ["", "## Offset diagnostics (V0)",
          f"ABIDE Spearman(ratio, TR) = {o['spearman_ratio_vs_TR']:.3f}; "
          f"Spearman(ratio, native length [{o['length_source']}]) = {o['spearman_ratio_vs_length']:.3f}",
          f"AOMIC rest offset ratio = {o['aomic_rest_ratio']:.3f}; WM = {o['aomic_wm_ratio']:.3f}",
          f"mean abs between-region corr: ABIDE {o['mean_abs_corr_abide']:.3f}, "
          f"AOMIC rest {o['mean_abs_corr_aomic_rest']:.3f}, WM {o['mean_abs_corr_aomic_wm']:.3f}",
          "", "site | TR | native len | offset ratio | mean|corr|", "---|---|---|---|---"]
    for d in o["abide_per_site"]:
        L.append(f"{d['site']} | {d['TR']} | {d['native_len']:.0f} | {d['ratio']:.3f} | {d['mean_abs_corr']:.3f}")
    L += ["", f"runtime_seconds: {s['runtime_seconds']:.1f}", ""]
    (OUT / "summary.md").write_text("\n".join(L) + "\n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()
    main(args.quick)
