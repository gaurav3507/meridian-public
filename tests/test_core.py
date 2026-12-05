"""Core unit tests for the VAR(1) offset-leak audit.

Run ONLY as:
    python -m pytest tests/test_core.py
or:
    python tests/test_core.py
Never bare `pytest` (it would collect scripts/test_*.py, which are analysis entry points).
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from scipy.stats import norm
from statsmodels.stats.multitest import multipletests

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from test_b import fit_var1                                   # noqa: E402

BURN = 100


def _simulate(A, n_sub, T, rng, offsets=None):
    R = A.shape[0]
    out = np.empty((n_sub, T, R))
    for s in range(n_sub):
        x = np.zeros(R)
        buf = []
        for _ in range(BURN + T):
            x = A @ x + rng.standard_normal(R)      # unit-variance innovations
            buf.append(x.copy())
        series = np.array(buf[BURN:])
        if offsets is not None:
            series = series + offsets[s]
        out[s] = series
    return out


def _demean(X):
    return X - X.mean(axis=1, keepdims=True)        # per subject x region over window


def test_orientation():
    rng = np.random.default_rng(0)
    R = 10
    A = np.zeros((R, R))
    for i in range(R):
        A[i, i] = 0.4
        A[i, (i + 1) % R] = 0.25            # asymmetric off-diagonal
    # scale to spectral radius < 0.8
    rad = max(abs(np.linalg.eigvals(A)))
    A = A * (0.7 / rad)
    X = _simulate(A, 40, 200, rng)
    Ahat = fit_var1(X.astype(np.float64))
    err = np.max(np.abs(Ahat - A))
    assert err < 0.05, f"orientation max abs error {err:.4f} >= 0.05"


def test_offset_leak():
    rng = np.random.default_rng(0)
    R = 10
    A = 0.3 * np.eye(R)
    Sigma = 0.5 * np.ones((R, R)) + 0.5 * np.eye(R)    # unit var, 0.5 off-diag corr
    offsets = rng.multivariate_normal(np.zeros(R), Sigma, size=40)
    X = _simulate(A, 40, 200, rng, offsets=offsets)
    Ahat = fit_var1(X.astype(np.float64))
    diag_err = np.mean(np.abs(np.diag(Ahat) - 0.3))
    off = Ahat[~np.eye(R, dtype=bool)]
    off_abs = np.mean(np.abs(off))
    assert diag_err > 0.05, f"expected leaked diagonal error > 0.05, got {diag_err:.4f}"
    assert off_abs > 0.02, f"expected leaked off-diagonal > 0.02, got {off_abs:.4f}"
    Ahat2 = fit_var1(_demean(X).astype(np.float64))
    diag_err2 = np.mean(np.abs(np.diag(Ahat2) - 0.3))
    off_abs2 = np.mean(np.abs(Ahat2[~np.eye(R, dtype=bool)]))
    assert diag_err2 < 0.02, f"demeaned diagonal error {diag_err2:.4f} >= 0.02"
    assert off_abs2 < 0.02, f"demeaned off-diagonal {off_abs2:.4f} >= 0.02"


def test_paired_invariance():
    rng = np.random.default_rng(0)
    R = 8
    A = 0.3 * np.eye(R)
    X = _simulate(A, 1, 200, rng).astype(np.float64)       # one subject
    base = fit_var1(X)
    shifted = fit_var1(X + rng.standard_normal(R))         # constant per region
    assert np.allclose(base, shifted, atol=1e-8), "per-subject fit not offset-invariant"


def test_wald_bh():
    z = np.array([0.1, 2.5, 3.5, 1.0])
    p = 2.0 * norm.sf(np.abs(z))
    p_hand = np.array([2 * norm.sf(abs(v)) for v in z])
    assert np.allclose(p, p_hand)
    rej = multipletests(p, alpha=0.05, method="fdr_bh")[0]
    # hand BH at q=0.05: sorted p = [p2(3.5), p1(2.5), p3(1.0), p0(0.1)]
    order = np.argsort(p)
    ps = p[order]
    m = len(p)
    thresh = (np.arange(1, m + 1) / m) * 0.05
    below = ps <= thresh
    kmax = np.max(np.where(below)[0]) if below.any() else -1
    hand = np.zeros(m, bool)
    if kmax >= 0:
        hand[order[:kmax + 1]] = True
    assert np.array_equal(rej, hand), f"BH mismatch: {rej} vs {hand}"


def test_strict_20_rule():
    frac = np.array([0.20, 0.2001, 0.19, 0.5])
    unstable = frac > 0.20
    assert not unstable[0], "fraction exactly 0.20 must NOT be unstable (strict >)"
    assert unstable[1] and (not unstable[2]) and unstable[3]


def _run_all():
    tests = [test_orientation, test_offset_leak, test_paired_invariance,
             test_wald_bh, test_strict_20_rule]
    passed = 0
    for t in tests:
        try:
            t()
            print(f"PASS {t.__name__}")
            passed += 1
        except AssertionError as e:
            print(f"FAIL {t.__name__}: {e}")
    print(f"{passed}/{len(tests)} passed")
    return passed == len(tests)


if __name__ == "__main__":
    sys.exit(0 if _run_all() else 1)
