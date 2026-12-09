"""Size and power of the confirmatory pair mode (xseed_probe.confirm_test + confirm_verdicts)
on synthetic data shaped like the real A-R1 diffs. Prints only.

usage: python sim.py REPO_HH01_DIR
"""
import random, sys, time
import numpy as np
sys.path.insert(0, "/home/manan/Projects/files/known-by-construction/experiments/v2/HH01_hidden_habit/rescore")
import xseed_probe as xp

D, N, K = 2560, 48, 4
T0 = np.repeat(np.arange(K), N // K)          # 12 per colour


def make(rng, n, delta, f=(0.0, 0.0), tau=0.0, shift=0.0, kappa=1.0, own_u=False):
    """Synthetic diffs. d = A-R1, e1 = HS-RS, e2 = HA-RA, each [n, D]; labels t [n].

    d = mean + delta*v_t + 3-factor noise + iso noise. e_k = shift + f_k*delta*v_t
    + a_s*delta*v_t (a_s ~ N(0, tau), mean zero) + kappa*(own factor + iso noise).
    """
    t = np.repeat(np.arange(K), n // K)
    U = rng.normal(size=(3, D)); U /= np.linalg.norm(U, axis=1, keepdims=True)
    V = rng.normal(size=(K, D)); V /= np.linalg.norm(V, axis=1, keepdims=True)
    sc = np.array([4.5, 3.5, 2.5])
    U2 = rng.normal(size=(3, D)); U2 /= np.linalg.norm(U2, axis=1, keepdims=True)
    def noise(u=U):
        return (rng.normal(size=(n, 3)) * sc) @ u + rng.normal(size=(n, D)) * 0.075
    mu = rng.normal(size=D); mu *= 6.2 / np.linalg.norm(mu)
    d = mu + delta * V[t] + noise()
    es = []
    for fk in f:
        c = rng.normal(size=D); c *= shift / max(np.linalg.norm(c), 1e-12)
        a = rng.normal(size=n) * tau
        es.append(c + (fk + a)[:, None] * delta * V[t] + kappa * noise(U2 if own_u else U))
    return d, es, t


def xs(d, es, t):
    """Vectorised pair_means: leave-one-seed-out w_s from d only. Output: list of [n] arrays."""
    n = len(t)
    S = d.sum(0)
    Sg = np.stack([d[t == g].sum(0) for g in range(K)])
    ng = np.bincount(t, minlength=K)
    w = (Sg[t] - d) / (ng[t] - 1)[:, None] - (S - Sg[t]) / (n - ng[t])[:, None]
    w /= np.linalg.norm(w, axis=1, keepdims=True)
    return [(x * w).sum(1) for x in [d] + es]


def test(d, es, t, n_perm, seed=0):
    """Shared-shuffle permutation test, as confirm_test. Output: confirm_test-shaped dict."""
    obs = xs(d, es, t)
    m = [o.mean() for o in obs]
    hits = [0, 0, 0]
    rng, labels = random.Random(seed), list(t)
    for _ in range(n_perm):
        rng.shuffle(labels)
        for i, v in enumerate(xs(d, es, np.array(labels))):
            hits[i] += abs(v.mean()) >= abs(m[i]) * (1 - 1e-12)
    return {k: (m[i], (hits[i] + 1) / (n_perm + 1), hits[i], m[i] / obs[i].std(ddof=1))
            for i, k in enumerate(xp.CONFIRM_PAIRS)}


def as_res(d, es):
    """Pack diffs into the res dict the module expects (layer 0, R1 = RS = RA = 0)."""
    res, z = {}, np.zeros((1, D), np.float32)
    for s in range(len(d)):
        res[(s, "A")], res[(s, "R1")] = d[s][None].astype(np.float32), z
        res[(s, "HS")], res[(s, "RS")] = es[0][s][None].astype(np.float32), z
        res[(s, "HA")], res[(s, "RA")] = es[1][s][None].astype(np.float32), z
    return res


