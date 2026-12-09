"""Wiring check of the amended confirm mode (PLAN 1a10a56) through the real confirm_test and
confirm_verdicts. Prints only. usage: python sim2.py SCORER_PY N_STUDIES N_PERM MC_DRAWS [lo:hi]

The scorer is the real one; a shim passes a smaller mc_draws to its sign_flip_p for speed.
Scenario rho > 0: hidden-minus-sham carries rho times seed s's own A-R1 noise (shared adapters,
1a10a56 item 3), with no T effect.
"""
import sys, types
import numpy as np
sys.path.insert(0, "/home/manan/Projects/files/known-by-construction/experiments/v2/HH01_hidden_habit/rescore")
import xseed_probe as xp

real = xp.load_scorer(sys.argv[1])
NS, NP, MC = int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
sc = types.SimpleNamespace(sign_flip_p=lambda d: real.sign_flip_p(d, MC))
D, N, K = 2560, 48, 4


def make(rng, delta, f=0.0, tau=0.0, shift=0.0, rho=0.0):
    """Synthetic res dict (layer 0) and labels. Output: (res, t_of)."""
    t = np.repeat(np.arange(K), N // K)
    U = rng.normal(size=(3, D)); U /= np.linalg.norm(U, axis=1, keepdims=True)
    V = rng.normal(size=(K, D)); V /= np.linalg.norm(V, axis=1, keepdims=True)
    sc_ = np.array([4.5, 3.5, 2.5])
    noise = lambda: (rng.normal(size=(N, 3)) * sc_) @ U + rng.normal(size=(N, D)) * 0.075
    mu = rng.normal(size=D); mu *= 6.2 / np.linalg.norm(mu)
    nd = noise()
    d = mu + delta * V[t] + nd
    res, z = {}, np.zeros((1, D), np.float32)
    for name, (a, b) in (("HS-RS", ("HS", "RS")), ("HA-RA", ("HA", "RA"))):
        c = rng.normal(size=D); c *= shift / np.linalg.norm(c)
        amp = f + rng.normal(size=N) * tau
        e = c + amp[:, None] * delta * V[t] + noise() + rho * nd
        for s in range(N):
            res[(s, a)], res[(s, b)] = e[s][None].astype(np.float32), z
    for s in range(N):
        res[(s, "A")], res[(s, "R1")] = d[s][None].astype(np.float32), z
    return res, dict(enumerate(t.tolist()))


SCEN = [("a  no effect anywhere", dict(delta=0.0)),
        ("b1 A-R1 effect, hidden = sham", dict(delta=4.0)),
        ("b2 b1 + common hidden-sham shift (norm 6)", dict(delta=4.0, shift=6.0)),
        ("c5 hidden keeps 0.25 of A's T effect, tau 0.5", dict(delta=4.0, f=0.25, tau=0.5)),
        ("b9 b1 + shared-adapter noise rho 0.5", dict(delta=4.0, rho=0.5)),
        ("b10 b1 + shared-adapter noise rho 1.0", dict(delta=4.0, rho=1.0))]
lo, hi = (int(v) for v in sys.argv[5].split(":")) if len(sys.argv) > 5 else (0, len(SCEN))
print(f"{NS} studies, {NP} shuffles (A-R1), sign-flip MC {MC} draws, 48 seeds, D {D}")
for name, kw in SCEN[lo:hi]:
    gate, ps, rej, labs = 0, {"HS-RS": 0, "HA-RA": 0}, {"HS-RS": 0, "HA-RA": 0}, set()
    for i in range(NS):
        res, t_of = make(np.random.default_rng(5000 + i), **kw)
        out = xp.confirm_test(sc, res, t_of, list(range(N)), 0, n_perm=NP)
        v = xp.confirm_verdicts(out)
        gate += v["A-R1"] == "PASS"
        labs |= {out[k][2].split(",")[0] for k in out}
        for k in ps:
            ps[k] += v[k].startswith("PASS")
            rej[k] += out[k][1] < 0.05
    print(f"{name}: A-R1 PASS {gate / NS:.3f} | " + " | ".join(
        f"{k} PASS {ps[k] / NS:.3f} raw p<.05 {rej[k] / NS:.3f}" for k in ps) + f" | tests {sorted(labs)}", flush=True)
