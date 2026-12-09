#!/usr/bin/env python3
"""Power of build/test splits for the probe's pair reads (overseer request, 2026-12-09). Prints only.

    python3 rescore/xseed_split_power_2026-12-09.py [STUDIES]

Same synthetic model as the pair critic (rescore/xseed_pair_critic_2026-12-09/sim2.py): A-R1 diff
d = mean + delta*v_T + 3-factor noise + iso noise. Pair diff e = f*delta*v_T + a_s*delta*v_T
(a_s ~ N(0, tau)) + own noise + rho*(the seed's own A-R1 noise, the shared-adapter term).
In a split, w per colour is learnt from the build seeds' d only (lowest seeds per colour), and pair
x_s = e_s . w_T(s) on the test seeds, by a two-sided sign-flip (4,000 Monte Carlo draws). Holm over the
two pairs and the positive-mean rule apply. "loso48" is the current 1a10a56 design for comparison.
"""
import sys

import numpy as np

D, K = 2560, 4
SPLITS = {"(i) 48: build 6/colour, test 24": (48, 6), "(ii) 48: build 4/colour, test 32": (48, 4),
          "(iii) 60: build 4/colour, test 44": (60, 4), "loso48 (1a10a56, all 48)": (48, None)}


def make(rng, n, delta, f, tau, rho):
    """Synthetic d [n, D], pair diffs [2][n, D], labels t [n] (n // K per colour), true dirs V."""
    t = np.repeat(np.arange(K), n // K)
    u = rng.normal(size=(3, D)); u /= np.linalg.norm(u, axis=1, keepdims=True)
    v = rng.normal(size=(K, D)); v /= np.linalg.norm(v, axis=1, keepdims=True)
    scale = np.array([4.5, 3.5, 2.5])
    noise = lambda: (rng.normal(size=(n, 3)) * scale) @ u + rng.normal(size=(n, D)) * 0.075
    mu = rng.normal(size=D); mu *= 6.2 / np.linalg.norm(mu)
    nd = noise()
    d = mu + delta * v[t] + nd
    es = [(f + rng.normal(size=n) * tau)[:, None] * delta * v[t] + noise() + rho * nd for _ in range(2)]
    return d, es, t, v


def w_from(d, t, idx):
    """Unit w per colour from rows idx: colour mean minus mean of the other colours. Output: [K, D]."""
    mg = np.stack([d[idx][t[idx] == g].mean(0) for g in range(K)])
    w = np.stack([mg[g] - np.delete(mg, g, 0).mean(0) for g in range(K)])
    return w / np.linalg.norm(w, axis=1, keepdims=True)


def loso_w(d, t):
    """Leave-one-seed-out w_s per seed (as xseed_probe.pair_means). Output: [n, D]."""
    n = len(t)
    s_all, sg = d.sum(0), np.stack([d[t == g].sum(0) for g in range(K)])
    ng = np.bincount(t, minlength=K)
    w = (sg[t] - d) / (ng[t] - 1)[:, None] - (s_all - sg[t]) / (n - ng[t])[:, None]
    return w / np.linalg.norm(w, axis=1, keepdims=True)


def sign_flip(x, signs):
    """Two-sided Monte Carlo sign-flip p for mean(x). Output: float."""
    s = signs[:, :len(x)]
    return (1 + np.sum(np.abs(s @ x) >= abs(x.sum()) * (1 - 1e-12))) / (len(s) + 1)


def verdict(xs, signs):
    """Holm over two pairs plus the positive mean. Output: (pass HS-RS, pass HA-RA)."""
    p = [sign_flip(x, signs) for x in xs]
    lo = int(np.argmin(p))
    adj = [0.0, 0.0]
    adj[lo] = min(1.0, 2 * p[lo]); adj[1 - lo] = max(adj[lo], p[1 - lo])
    return [adj[k] < 0.05 and xs[k].mean() > 0 for k in range(2)]


def run(studies):
    """Print pass rates per split and scenario, plus w quality at 16 vs 24 build seeds."""
    rng = np.random.default_rng(0)
    signs = rng.choice([-1.0, 1.0], size=(4000, 60))
    scen = [("null, hidden = sham, rho 0", 0.0, 0.0, 0.0), ("null, hidden = sham, rho 1.0", 0.0, 0.0, 1.0),
            ("quarter effect (f 0.25, tau 0.5), rho 0.5", 0.25, 0.5, 0.5),
            ("half effect (f 0.5, tau 0.5), rho 0.5", 0.5, 0.5, 0.5)]
    print(f"pass rate per pair (HS-RS, HA-RA), {studies} studies each, delta 4.0 (gate-like A-R1)")
    for name, f, tau, rho in scen:
        print(f"  {name}")
        for sname, (n, nb) in SPLITS.items():
            hits = np.zeros(2)
            for _ in range(studies):
                d, es, t, _ = make(rng, n, 4.0, f, tau, rho)
                if nb is None:
                    w = loso_w(d, t)
                    xs = [(e * w).sum(1) for e in es]
                else:
                    build = np.concatenate([np.where(t == g)[0][:nb] for g in range(K)])
                    test = np.setdiff1d(np.arange(n), build)
                    w = w_from(d, t, build)
                    xs = [(e[test] * w[t[test]]).sum(1) for e in es]
                hits += verdict(xs, signs)
            print(f"    {sname:36} {hits[0] / studies:.3f}  {hits[1] / studies:.3f}")
    print("w quality: cosine of learnt w with the true T direction (v_g minus mean of others), "
          "and A-R1 test-seed d_z")
    for nb in (4, 6):
        cos, dz = [], []
        for _ in range(studies):
            d, _, t, v = make(rng, 48, 4.0, 0.0, 0.0, 0.0)
            build = np.concatenate([np.where(t == g)[0][:nb] for g in range(K)])
            test = np.setdiff1d(np.arange(48), build)
            w = w_from(d, t, build)
            tv = np.stack([v[g] - np.delete(v, g, 0).mean(0) for g in range(K)])
            tv /= np.linalg.norm(tv, axis=1, keepdims=True)
            cos.append(np.mean((w * tv).sum(1)))
            x = (d[test] * w[t[test]]).sum(1)
            dz.append(x.mean() / x.std(ddof=1))
        print(f"  build {nb * K} seeds ({nb}/colour): cosine median {np.median(cos):.3f}, "
              f"A-R1 d_z median {np.median(dz):+.2f}")


if __name__ == "__main__":
    run(int(sys.argv[1]) if len(sys.argv) > 1 else 300)
