"""Site-specific off-diagonal instability check for the ABIDE-I site analysis.

Pre-registered in results/site_specific/PREREG.md. Reads the existing per-coefficient,
per-pair results only. Changes no existing analysis, constant, seed or file. Writes new
files under results/site_specific/ only.

The main site rule ("unstable" = rejects in more than 20 percent of the 91 site pairs)
cannot see an off-diagonal change confined to one site, because each site is in only 13
of 91 pairs (14.3 percent). This script asks, per site s and off-diagonal coefficient
(i, j): in how many of s's 13 pairs does (i, j) reject (k_s), and is the observed
maximum K_max larger than a margin-preserving null expects.

Usage:
  python scripts/site_specific/site_specific_check.py            # full run
  python scripts/site_specific/site_specific_check.py --n-null 50
  python scripts/site_specific/site_specific_check.py --selftest
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RES = ROOT / "results"
OUT = RES / "site_specific"
MARGINAL = RES / "test_b_marginal.csv"
TEST_C = RES / "test_c_pairs.csv"
UNSTABLE = RES / "test_b_unstable_coefficients.csv"
MEASURED_TR = RES / "measured_tr.csv"
PANEL_NET = RES / "panel_region_networks.csv"
ADHD = RES / "adhd200" / "primary_top50_marginal.csv"

N_REGIONS = 50
N_PAIRS = 91
N_SITES = 14
N_OFF = 2450
N_DIAG = 50

SEED_CURVEBALL = 20260628
SEED_UNIFORM = 20260629
N_SAMPLES_DEFAULT = 2000
N_PERM_DEFAULT = 10000
BURNIN_MULT = 100
THIN_MULT = 5

K_PRIMARY = 7
K_SECONDARY = 10
UNSTABLE_THRESH = 0.20

TR_OUTLIER_SITES = ("PITT", "LEUVEN_2", "KKI", "UCLA_1", "MAX_MUN")


def truthy(v) -> bool:
    return str(v).strip().lower() in ("true", "1", "1.0")


def pair_key(a: str, b: str) -> str:
    return (a + "|" + b) if a <= b else (b + "|" + a)


# --------------------------------------------------------------------------- #
# Matrix construction from the saved per-coefficient per-pair file            #
# --------------------------------------------------------------------------- #
def build_matrices(df: pd.DataFrame):
    lo = df[["site_1", "site_2"]].min(axis=1)
    hi = df[["site_1", "site_2"]].max(axis=1)
    df = df.assign(pair=lo.str.cat(hi, sep="|"))
    sites = sorted(set(df.site_1) | set(df.site_2))
    pairs = sorted(df["pair"].unique())
    pidx = {p: i for i, p in enumerate(pairs)}
    col = df["pair"].map(pidx).to_numpy()
    ri = df.region_i.to_numpy()
    rj = df.region_j.to_numpy()
    rej = df.reject_fdr.map(truthy).to_numpy()
    coef = ri * N_REGIONS + rj
    R = np.zeros((N_REGIONS * N_REGIONS, len(pairs)), dtype=np.int8)
    R[coef, col] = rej

    diag_ids = [i * N_REGIONS + i for i in range(N_REGIONS)]
    diag_set = set(diag_ids)
    off_ids = [c for c in range(N_REGIONS * N_REGIONS) if c not in diag_set]
    R_off = R[off_ids]
    R_diag = R[diag_ids]
    off_ij = [(c // N_REGIONS, c % N_REGIONS) for c in off_ids]
    diag_ij = [(c // N_REGIONS, c % N_REGIONS) for c in diag_ids]

    # site membership of each column
    smask = np.zeros((len(sites), len(pairs)), dtype=bool)
    for c, p in enumerate(pairs):
        a, b = p.split("|")
        smask[sites.index(a), c] = True
        smask[sites.index(b), c] = True

    # atlas id per region index (from the marginal itself)
    atlas = {}
    for r_idx, a_idx in zip(df.region_i.to_numpy(), df.region_i_atlas.to_numpy()):
        atlas[int(r_idx)] = int(a_idx)
    return R_off, off_ij, R_diag, diag_ij, sites, pairs, smask, atlas


# --------------------------------------------------------------------------- #
# STEP B: STEP-0 ORACLE GATE                                                  #
# --------------------------------------------------------------------------- #
def oracle_gate(df, R_off, off_ij, R_diag, sites, pairs, smask):
    def fail(msg):
        print("STEP0_ORACLE: FAIL")
        print("  first mismatch:", msg)
        raise SystemExit(1)

    if len(df) != 227500:
        fail(f"row count {len(df)} != 227500")
    if len(pairs) != N_PAIRS:
        fail(f"unique pairs {len(pairs)} != 91")
    if len(sites) != N_SITES:
        fail(f"sites {len(sites)} != 14")
    rmin = int(min(df.region_i.min(), df.region_j.min()))
    rmax = int(max(df.region_i.max(), df.region_j.max()))
    if rmin != 0 or rmax != N_REGIONS - 1:
        fail(f"region index range [{rmin},{rmax}] != [0,49]")

    # 2. per-pair diagonal / off-diagonal counts vs test_c_pairs
    tc = pd.read_csv(TEST_C)
    tc_diag = {}
    tc_off = {}
    for _, r in tc.iterrows():
        k = pair_key(str(r.site_1), str(r.site_2))
        tc_diag[k] = int(r.n_diag_reject)
        tc_off[k] = int(r.n_offdiag_reject)
    my_diag = R_diag.sum(axis=0)
    my_off = R_off.sum(axis=0)
    tot_diag = 0
    tot_off = 0
    for c, p in enumerate(pairs):
        if p not in tc_diag:
            fail(f"pair {p} absent from test_c_pairs")
        if int(my_diag[c]) != tc_diag[p]:
            fail(f"pair {p} diag count {int(my_diag[c])} != test_c {tc_diag[p]}")
        if int(my_off[c]) != tc_off[p]:
            fail(f"pair {p} offdiag count {int(my_off[c])} != test_c {tc_off[p]}")
        tot_diag += int(my_diag[c])
        tot_off += int(my_off[c])
    if tot_diag != 1825:
        fail(f"diagonal total {tot_diag} != 1825")
    if tot_off != 581:
        fail(f"off-diagonal total {tot_off} != 581")

    # 3. per-coefficient rejection fraction > 0.20 -> 49 diagonal, 0 off-diagonal,
    #    matching test_b_unstable_coefficients to 1e-12
    frac_off = R_off.sum(axis=1) / N_PAIRS
    frac_diag = R_diag.sum(axis=1) / N_PAIRS
    n_off_gt = int((frac_off > UNSTABLE_THRESH).sum())
    n_diag_gt = int((frac_diag > UNSTABLE_THRESH).sum())
    if n_off_gt != 0:
        fail(f"off-diagonal coeffs with fraction > 0.20 = {n_off_gt} != 0")
    if n_diag_gt != 49:
        fail(f"diagonal coeffs with fraction > 0.20 = {n_diag_gt} != 49")

    un = pd.read_csv(UNSTABLE)
    exp = {(int(r.coefficient_i), int(r.coefficient_j)): float(r.rejection_fraction)
           for _, r in un.iterrows()}
    if len(exp) != 49:
        fail(f"test_b_unstable_coefficients has {len(exp)} rows != 49")
    diag_ij = [(i, i) for i in range(N_REGIONS)]
    got = {}
    for row_idx, (i, j) in enumerate(diag_ij):
        if frac_diag[row_idx] > UNSTABLE_THRESH:
            got[(i, j)] = float(frac_diag[row_idx])
    if set(got) != set(exp):
        miss = set(exp) ^ set(got)
        fail(f"unstable (i,j) set mismatch; symmetric difference e.g. {sorted(miss)[:3]}")
    for key in exp:
        if abs(got[key] - exp[key]) > 1e-12:
            fail(f"fraction mismatch at {key}: {got[key]} vs {exp[key]}")

    print("STEP0_ORACLE: PASS")
    return True


# --------------------------------------------------------------------------- #
# k_s and K_max                                                               #
# --------------------------------------------------------------------------- #
def site_counts(R, smask):
    """R: (rows x n_pairs). Returns (rows x n_sites) counts k_s per coefficient."""
    return R.astype(np.int32) @ smask.T.astype(np.int32)


# --------------------------------------------------------------------------- #
# Null 1: curveball                                                            #
# --------------------------------------------------------------------------- #
def _trade_once(A, rng, n_ne):
    a, b = rng.choice(n_ne, 2, replace=False)
    Aa, Ab = A[a], A[b]
    shared = Aa & Ab
    only_a = sorted(Aa - Ab)
    only_b = sorted(Ab - Aa)
    pool = only_a + only_b
    rng.shuffle(pool)
    A[a] = shared | set(pool[:len(only_a)])
    A[b] = shared | set(pool[len(only_a):])


def _kmax_from_sets(A, n_cols, smask_T):
    mat = np.zeros((len(A), n_cols), dtype=np.int32)
    for r, s in enumerate(A):
        if s:
            mat[r, list(s)] = 1
    return int((mat @ smask_T).max())


def curveball_null(R_ne, smask, n_samples, seed=SEED_CURVEBALL,
                   burnin_mult=BURNIN_MULT, thin_mult=THIN_MULT):
    n_ne, n_cols = R_ne.shape
    A = [set(np.flatnonzero(R_ne[r]).tolist()) for r in range(n_ne)]
    rng = np.random.default_rng(seed)
    smask_T = smask.T.astype(np.int32)
    for _ in range(burnin_mult * n_ne):
        _trade_once(A, rng, n_ne)
    out = np.empty(n_samples, dtype=int)
    step = thin_mult * n_ne
    for i in range(n_samples):
        for _ in range(step):
            _trade_once(A, rng, n_ne)
        out[i] = _kmax_from_sets(A, n_cols, smask_T)
    return out


# --------------------------------------------------------------------------- #
# Null 2: uniform pair-label permutation                                       #
# --------------------------------------------------------------------------- #
def uniform_null(R_ne, smask, n_perm, seed=SEED_UNIFORM):
    n_ne, n_cols = R_ne.shape
    rng2 = np.random.default_rng(seed)
    smask_T = smask.T.astype(np.int32)
    R_ne = R_ne.astype(np.int32)
    out = np.empty(n_perm, dtype=int)
    for p in range(n_perm):
        perm = np.argsort(rng2.random((n_ne, n_cols)), axis=1)
        Rp = np.take_along_axis(R_ne, perm, axis=1)
        out[p] = int((Rp @ smask_T).max())
    return out


def empirical_p(null_vals, observed, n):
    return (1 + int(np.sum(null_vals >= observed))) / (1 + n)


# --------------------------------------------------------------------------- #
# ADHD-200 cross-check                                                        #
# --------------------------------------------------------------------------- #
def adhd_cross_check():
    df = pd.read_csv(ADHD)
    df = df.assign(pair=df[["site_1", "site_2"]].min(axis=1).str.cat(
        df[["site_1", "site_2"]].max(axis=1), sep="|"))
    off = df[~df.is_diag.map(truthy)].copy()
    off["rej"] = off.reject_fdr.map(truthy)
    from collections import defaultdict
    rej_pairs = defaultdict(list)
    for _, r in off.iterrows():
        if r.rej:
            rej_pairs[(int(r.region_i), int(r.region_j))].append(r.pair)
    recurrent = {k: v for k, v in rej_pairs.items() if len(v) > 2}
    single = {}
    for k, plist in recurrent.items():
        sites_in = [set(p.split("|")) for p in plist]
        common = set.intersection(*sites_in) if sites_in else set()
        if common:
            single[k] = sorted(common)[0]
    from collections import Counter
    per_site = Counter(single.values())
    return len(recurrent), len(single), dict(per_site)


# --------------------------------------------------------------------------- #
# Self tests                                                                   #
# --------------------------------------------------------------------------- #
def _synthetic_structure(n_sites=14):
    """All C(n_sites,2) pairs; returns pairs list and smask (n_sites x n_pairs)."""
    pairs = []
    for a in range(n_sites):
        for b in range(a + 1, n_sites):
            pairs.append((a, b))
    smask = np.zeros((n_sites, len(pairs)), dtype=bool)
    for c, (a, b) in enumerate(pairs):
        smask[a, c] = True
        smask[b, c] = True
    return pairs, smask


def selftest():
    ok_all = True

    # a. Blind-spot test
    pairs, smask = _synthetic_structure(14)
    n_cols = len(pairs)  # 91
    assert n_cols == 91
    R = np.zeros((N_OFF, n_cols), dtype=np.int8)
    site0_cols = np.flatnonzero(smask[0])  # 13 columns
    assert len(site0_cols) == 13
    R[0, site0_cols] = 1  # one coefficient rejecting in all 13 pairs of site 0
    kc = site_counts(R, smask)
    k_site0 = int(kc[0, 0])
    k_max = int(kc.max())
    frac = R[0].sum() / n_cols
    a_ok = (k_site0 == 13 and k_max == 13 and abs(frac - 13 / 91) < 1e-12
            and frac <= UNSTABLE_THRESH)
    print(f"selftest a (blind-spot): {'PASS' if a_ok else 'FAIL'} "
          f"[k_site0={k_site0}, K_max={k_max}, frac={frac:.4f} (<=0.20, "
          f"invisible to 20pct rule)]")
    ok_all &= a_ok

    # b. Planted-signal null test
    pairs, smask = _synthetic_structure(14)
    n_cols = len(pairs)
    R = np.zeros((N_OFF, n_cols), dtype=np.int8)
    placer = np.random.default_rng(12345)
    flat = placer.choice(N_OFF * n_cols, size=580, replace=False)
    R.reshape(-1)[flat] = 1
    planted_cols = np.flatnonzero(smask[0])[:10]  # 10 of site 0's 13 pairs
    R[0, :] = 0
    R[0, planted_cols] = 1
    kc = site_counts(R, smask)
    observed = int(kc.max())
    ne = R.sum(axis=1) > 0
    null_b = curveball_null(R[ne], smask, n_samples=200, seed=SEED_CURVEBALL)
    p_b = empirical_p(null_b, observed, 200)
    b_ok = p_b < 0.05
    print(f"selftest b (planted null): {'PASS' if b_ok else 'FAIL'} "
          f"[observed K_max={observed}, null p95={np.percentile(null_b,95):.1f}, "
          f"empirical p={p_b:.4f} (<0.05)]")
    ok_all &= b_ok

    # c. Curveball margins preserved
    rng = np.random.default_rng(777)
    M = (rng.random((50, 20)) < 0.4).astype(np.int8)
    rows0 = M.sum(axis=1).copy()
    cols0 = M.sum(axis=0).copy()
    A = [set(np.flatnonzero(M[r]).tolist()) for r in range(50)]
    rng2 = np.random.default_rng(778)
    for _ in range(10000):
        _trade_once(A, rng2, 50)
    M2 = np.zeros_like(M)
    for r, s in enumerate(A):
        if s:
            M2[r, list(s)] = 1
    c_ok = (np.array_equal(M2.sum(axis=1), rows0)
            and np.array_equal(M2.sum(axis=0), cols0))
    print(f"selftest c (curveball margins): {'PASS' if c_ok else 'FAIL'} "
          f"[row sums preserved={np.array_equal(M2.sum(axis=1),rows0)}, "
          f"col sums preserved={np.array_equal(M2.sum(axis=0),cols0)}]")
    ok_all &= c_ok

    print(f"SELFTEST: {'PASS' if ok_all else 'FAIL'}")
    return ok_all


# --------------------------------------------------------------------------- #
# Main analysis                                                               #
# --------------------------------------------------------------------------- #
def main(n_null, n_perm):
    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(MARGINAL)
    R_off, off_ij, R_diag, diag_ij, sites, pairs, smask, atlas = build_matrices(df)
    oracle_gate(df, R_off, off_ij, R_diag, sites, pairs, smask)

    # networks per ABIDE region index
    pn = pd.read_csv(PANEL_NET)
    ab = pn[pn.panel == "ABIDE"]
    net_of = {int(r["index"]): str(r["network"]) for _, r in ab.iterrows()}

    # k_s
    kc_off = site_counts(R_off, smask)       # 2450 x 14
    kc_diag = site_counts(R_diag, smask)     # 50 x 14
    K_max = int(kc_off.max())

    # argmax cell (deterministic: first off-diagonal coef in index order, then site)
    flat = np.argwhere(kc_off == K_max)
    oi0, s0 = int(flat[0][0]), int(flat[0][1])
    i0, j0 = off_ij[oi0]
    kmax_cell = {"site": sites[s0], "region_i": i0, "region_j": j0,
                 "region_i_atlas": atlas[i0], "region_j_atlas": atlas[j0]}

    n_offdiag_k_ge7 = int((kc_off >= K_PRIMARY).sum())
    n_offdiag_k_ge10 = int((kc_off >= K_SECONDARY).sum())

    # nulls on non-empty off-diagonal rows
    ne = R_off.sum(axis=1) > 0
    R_ne = R_off[ne]
    n_ne = int(ne.sum())
    null1 = curveball_null(R_ne, smask, n_samples=n_null)
    null2 = uniform_null(R_ne, smask, n_perm=n_perm)
    p95_1 = float(np.percentile(null1, 95))
    p99_1 = float(np.percentile(null1, 99))
    p95_2 = float(np.percentile(null2, 95))
    p99_2 = float(np.percentile(null2, 99))
    pemp1 = empirical_p(null1, K_max, n_null)
    pemp2 = empirical_p(null2, K_max, n_perm)

    # ABIDE single-site share (off-diag coeffs with >= 3 rejecting pairs)
    row_tot = R_off.sum(axis=1)
    ge3 = np.flatnonzero(row_tot >= 3)
    single_cnt = 0
    for oi in ge3:
        cols = np.flatnonzero(R_off[oi])
        sites_in = [set(pairs[c].split("|")) for c in cols]
        if sites_in and set.intersection(*sites_in):
            single_cnt += 1
    abide_share = {"n_offdiag_ge3_pairs": int(len(ge3)),
                   "n_single_site": int(single_cnt)}

    # ADHD-200 cross-check
    adhd_recurrent, adhd_single, adhd_per_site = adhd_cross_check()

    # positive control + per-site table
    tr = pd.read_csv(MEASURED_TR)
    tr_of = {str(r.site): float(r.tr_s) for _, r in tr.iterrows()}
    cols_of_site = [np.flatnonzero(smask[s]) for s in range(len(sites))]
    per_site_rows = []
    for s, site in enumerate(sites):
        off_tot_in_pairs = int(R_off[:, cols_of_site[s]].sum())
        per_site_rows.append({
            "site": site,
            "TR": tr_of.get(site, float("nan")),
            "n_pairs": 13,
            "max_k_offdiag": int(kc_off[:, s].max()),
            "n_offdiag_k_ge7": int((kc_off[:, s] >= K_PRIMARY).sum()),
            "n_offdiag_k_ge10": int((kc_off[:, s] >= K_SECONDARY).sum()),
            "n_diag_k_ge7": int((kc_diag[:, s] >= K_PRIMARY).sum()),
            "offdiag_rejections_in_site_pairs": off_tot_in_pairs,
        })
    per_site_df = pd.DataFrame(per_site_rows)

    # flagged (only if any k_s >= 7)
    flagged = []
    for oi in range(len(off_ij)):
        for s in range(len(sites)):
            if kc_off[oi, s] >= K_PRIMARY:
                i, j = off_ij[oi]
                flagged.append({
                    "site": sites[s], "region_i": i, "region_j": j,
                    "region_i_atlas": atlas[i], "region_j_atlas": atlas[j],
                    "region_i_network": net_of.get(i, "NA"),
                    "region_j_network": net_of.get(j, "NA"),
                    "k_s": int(kc_off[oi, s]),
                })
    flagged.sort(key=lambda r: (-r["k_s"], r["site"], r["region_i"], r["region_j"]))

    # decision rule (verbatim)
    any_ge7 = n_offdiag_k_ge7 > 0
    null_exceeds = K_max > p95_1
    holds = (not any_ge7) and (K_max <= p95_1)
    decision = "HOLDS" if holds else "REVISE"
    triggered_only_by_null = (not any_ge7) and null_exceeds

    runtime = time.time() - t0

    summary = {
        "decision": decision,
        "empirical_p_null1": pemp1,
        "K_max": K_max,
        "K_max_cell": kmax_cell,
        "n_offdiag_k_ge7": n_offdiag_k_ge7,
        "n_offdiag_k_ge10": n_offdiag_k_ge10,
        "n_ne_rows": n_ne,
        "null1_curveball": {"n_samples": n_null, "p95": p95_1, "p99": p99_1,
                            "empirical_p": pemp1, "seed": SEED_CURVEBALL,
                            "burnin_mult": BURNIN_MULT, "thin_mult": THIN_MULT},
        "null2_uniform": {"n_perm": n_perm, "p95": p95_2, "p99": p99_2,
                          "empirical_p": pemp2, "seed": SEED_UNIFORM},
        "abide_single_site_share": abide_share,
        "adhd200_cross_check": {"n_recurrent_gt2of10": adhd_recurrent,
                                "n_single_site": adhd_single,
                                "per_site": adhd_per_site},
        "triggered_only_by_null": triggered_only_by_null,
        "k_primary": K_PRIMARY, "k_secondary": K_SECONDARY,
        "runtime_seconds": runtime,
    }

    with open(OUT / "summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    per_site_df.to_csv(OUT / "per_site.csv", index=False)
    if flagged:
        pd.DataFrame(flagged).to_csv(OUT / "flagged_offdiag.csv", index=False)

    _write_summary_md(summary, per_site_df, flagged, sites)

    # console echo of the result block fields
    print(f"DECISION: {decision}  (empirical p null1 = {pemp1:.5f})")
    print(f"K_max = {K_max} of 13 at ({kmax_cell['site']}, "
          f"atlas {kmax_cell['region_i_atlas']}, {kmax_cell['region_j_atlas']})")
    print(f"n_offdiag_k_ge7 = {n_offdiag_k_ge7}; n_offdiag_k_ge10 = {n_offdiag_k_ge10}")
    print(f"null1 curveball p95/p99/p = {p95_1:.2f}/{p99_1:.2f}/{pemp1:.5f}")
    print(f"null2 uniform   p95/p99/p = {p95_2:.2f}/{p99_2:.2f}/{pemp2:.5f}")
    print(f"ABIDE single-site share = {single_cnt} of {len(ge3)}")
    print(f"ADHD-200 single-site = {adhd_single} of {adhd_recurrent}; {adhd_per_site}")
    print(f"runtime_seconds = {runtime:.1f}")
    return summary


def _write_summary_md(summary, per_site_df, flagged, sites):
    L = []
    L.append("# Site-specific off-diagonal check: results")
    L.append("")
    L.append("Pre-registered in PREREG.md. Inputs are saved results only; nothing "
             "existing was changed.")
    L.append("")
    L.append(f"## Decision: {summary['decision']}")
    L.append("")
    km = summary["K_max_cell"]
    L.append(f"Observed K_max = {summary['K_max']} of a possible 13, at site "
             f"{km['site']} for off-diagonal coefficient "
             f"(region {km['region_i']}, region {km['region_j']}; atlas "
             f"{km['region_i_atlas']}, {km['region_j_atlas']}).")
    L.append("")
    L.append(f"- Off-diagonal (site, coefficient) cells with k_s at least 7: "
             f"{summary['n_offdiag_k_ge7']}")
    L.append(f"- Off-diagonal (site, coefficient) cells with k_s at least 10: "
             f"{summary['n_offdiag_k_ge10']}")
    n1 = summary["null1_curveball"]
    n2 = summary["null2_uniform"]
    L.append(f"- Null 1 (curveball, margin-preserving, {n1['n_samples']} samples): "
             f"K_max p95 = {n1['p95']:.2f}, p99 = {n1['p99']:.2f}, empirical p = "
             f"{n1['empirical_p']:.5f}")
    L.append(f"- Null 2 (uniform pair-label, {n2['n_perm']} permutations): K_max p95 = "
             f"{n2['p95']:.2f}, p99 = {n2['p99']:.2f}, empirical p = "
             f"{n2['empirical_p']:.5f}")
    ss = summary["abide_single_site_share"]
    L.append(f"- ABIDE single-site share: of {ss['n_offdiag_ge3_pairs']} off-diagonal "
             f"coefficients rejecting in at least 3 pairs, {ss['n_single_site']} have "
             f"all rejecting pairs sharing one site.")
    ad = summary["adhd200_cross_check"]
    L.append(f"- ADHD-200 cross-check: of {ad['n_recurrent_gt2of10']} off-diagonal "
             f"coefficients rejecting in more than 2 of 10 pairs, {ad['n_single_site']} "
             f"are single-site. Per site: {ad['per_site']}")
    L.append("")
    L.append("## Interpretation")
    L.append("")
    if summary["decision"] == "HOLDS":
        L.append("No off-diagonal coefficient is unstable recurrently across sites or "
                 "within any single site's pairs. The site rule's blind spot is not "
                 "masking a single-site off-diagonal effect in ABIDE-I.")
    else:
        L.append("One or more off-diagonal coefficients are unstable within a single "
                 "site's pairs (k_s at least 7) that the 20 percent rule cannot see "
                 "(a single site is in only 13 of 91 pairs, 14.3 percent). The null "
                 "quantifies how surprising K_max is given each coefficient's and each "
                 "pair's rejection totals. Flagged coefficients and their sites are in "
                 "flagged_offdiag.csv. These site-specific off-diagonal effects must be "
                 "reported; the headline names the site(s).")
    L.append("")
    L.append("## Positive control and per-site table")
    L.append("")
    L.append("site | TR | max_k_offdiag | n_offdiag_k_ge7 | n_offdiag_k_ge10 | "
             "n_diag_k_ge7 | offdiag_rej_in_site_pairs")
    L.append("---|---|---|---|---|---|---")
    for _, r in per_site_df.iterrows():
        L.append(f"{r['site']} | {r['TR']} | {r['max_k_offdiag']} | "
                 f"{r['n_offdiag_k_ge7']} | {r['n_offdiag_k_ge10']} | "
                 f"{r['n_diag_k_ge7']} | {r['offdiag_rejections_in_site_pairs']}")
    L.append("")
    if flagged:
        L.append("## Flagged off-diagonal (site, coefficient) with k_s at least 7")
        L.append("")
        L.append("site | region_i | region_j | atlas_i | atlas_j | net_i | net_j | k_s")
        L.append("---|---|---|---|---|---|---|---")
        for r in flagged:
            L.append(f"{r['site']} | {r['region_i']} | {r['region_j']} | "
                     f"{r['region_i_atlas']} | {r['region_j_atlas']} | "
                     f"{r['region_i_network']} | {r['region_j_network']} | {r['k_s']}")
        L.append("")
    with open(OUT / "summary.md", "w") as f:
        f.write("\n".join(L) + "\n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--n-null", type=int, default=N_SAMPLES_DEFAULT,
                    help="Null 1 (curveball) sample count")
    ap.add_argument("--n-perm", type=int, default=N_PERM_DEFAULT,
                    help="Null 2 (uniform) permutation count")
    args = ap.parse_args()
    if args.selftest:
        raise SystemExit(0 if selftest() else 1)
    main(args.n_null, args.n_perm)
