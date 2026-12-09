#!/usr/bin/env python3
"""Null calibration of the cross-seed probe's gate test (PLAN 14bed4d item 2). Prints only.

    python3 rescore/xseed_null_sim_2026-12-09.py [SCORER_PY]

Adapted from the probe critic's scratch scripts (calib.py, calib2.py, rank.py, 2026-12-09).
Gaussian factor model with no T effect: diff = common shift + 3-factor low-rank noise + isotropic
noise, 16 seeds in 4 colours of 4. Per null study, x_s is the leave-one-seed-out projection
(as rescore/xseed_probe.py). It compares the exact 16-seed sign-flip on x_s with a T-label
permutation test (shuffle colours, rerun leave-one-seed-out, statistic |sum x_s|), both
two-sided at 0.05. With SCORER_PY, it also prints the label-free top-3 PC share of the real
all-kinds A-R1 diffs (layers 1-36, no T labels, no d_z).
"""
import itertools
import sys

import numpy as np

SIGNS = np.array(list(itertools.product([1, -1], repeat=16)), dtype=np.float64)
T0 = np.repeat(np.arange(4)[None], 4, 0).ravel()


def xs_of(diff, t):
    """Leave-one-seed-out projections x_s for diffs [16, D] and colour labels t. Output: [16]."""
    out = []
    for s in range(16):
        o = np.arange(16) != s
        w = diff[o & (t == t[s])].mean(0) - diff[o & (t != t[s])].mean(0)
        out.append(diff[s] @ (w / np.linalg.norm(w)))
    return np.array(out)


def study(rng, noise, d=256):
    """One null data set. Output: (diff [16, d], top-3 share of centred variance)."""
    u = rng.normal(size=(3, d))
    diff = rng.normal(size=d) * 3 + rng.normal(size=(16, 3)) @ u + rng.normal(size=(16, d)) * noise
    sv = np.linalg.svd(diff - diff.mean(0), compute_uv=False) ** 2
    return diff, sv[:3].sum() / sv.sum()


def sign_flip_p(x):
    """Exact two-sided sign-flip p on x [16]. Output: float."""
    return np.mean(np.abs(SIGNS @ x) >= abs(x.sum()) * (1 - 1e-12))


def perm_p(rng, diff, x, n_perm=200):
    """T-label permutation p for |sum x_s|, (hits + 1) / (n_perm + 1). Output: float."""
    obs = abs(x.sum())
    null = [abs(xs_of(diff, rng.permutation(T0)).sum()) for _ in range(n_perm)]
    return (1 + sum(v >= obs * (1 - 1e-12) for v in null)) / (n_perm + 1)


rng = np.random.default_rng(0)
print("null false-pass rate at p < 0.05 (nominal 0.05)")
for noise in (0.62, 1.2, 1.6, 2.2):
    sf, pm, share = 0, 0, []
    for i in range(800):
        diff, sh = study(rng, noise)
        share.append(sh)
        x = xs_of(diff, T0)
        sf += sign_flip_p(x) < 0.05
        if i < 300:
            pm += perm_p(rng, diff, x) < 0.05
    print(f"  noise {noise}: median top-3 share {np.median(share):.2f}; sign-flip {sf / 800:.3f} "
          f"(800 studies, MC se ~0.013); label permutation {pm / 300:.3f} (300 studies, 200 perms)")

if len(sys.argv) > 1:
    sys.path.insert(0, "rescore")
    import xseed_probe as xp
    sc = xp.load_scorer(sys.argv[1])
    seeds = list(range(196, 212))
    res, _ = xp.load_set(sc, "allkinds", seeds)
    shares = []
    for layer in range(1, 37):
        dd = np.array([res[(s, "A")][layer] - res[(s, "R1")][layer] for s in seeds], dtype=np.float64)
        sv = np.linalg.svd(dd - dd.mean(0), compute_uv=False) ** 2
        shares.append(sv[:3].sum() / sv.sum())
    print(f"real all-kinds A-R1 diffs, top-3 PC share over layers 1-36 (label-free): min "
          f"{min(shares):.2f} median {np.median(shares):.2f} max {max(shares):.2f} "
          f"(15 dims; isotropic would be 0.20)")
