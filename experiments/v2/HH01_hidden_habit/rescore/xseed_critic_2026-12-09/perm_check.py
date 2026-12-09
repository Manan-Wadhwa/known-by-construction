"""Checks of xseed_probe.perm_test (b6d2c20) on synthetic data: wiring, reproducibility, size, power, runtime."""
import sys, time, collections, numpy as np
sys.path.insert(0, "/home/manan/Projects/files/known-by-construction/experiments/v2/HH01_hidden_habit/rescore")
import xseed_probe as xp
COL = ['P', 'B', 'N', 'O']
seeds = list(range(180, 196))
t0 = {s: COL[i % 4] for i, s in enumerate(seeds)}
L = 5
def data(rng, D, sig=0.0, noise=1.6):
    """Factor-model A/R1 residuals at layer L: common shift, rank-3 seed noise, isotropic noise, optional T signal."""
    U = rng.normal(size=(3, D)); c = rng.normal(size=D) * 3; tdir = {k: rng.normal(size=D) for k in COL}
    res = {}
    for s in seeds:
        base = rng.normal(size=(8, D)) * 5
        diff = c + rng.normal(size=3) @ U + rng.normal(size=D) * noise + sig * tdir[t0[s]]
        res[(s, 'R1')] = base.astype(np.float32); a = base.copy(); a[L] += diff; res[(s, 'A')] = a.astype(np.float32)
    return res
mode = sys.argv[1]; NSET = int(sys.argv[2]) if len(sys.argv) > 2 else 300
if mode == "wiring":
    rng = np.random.default_rng(0); res = data(rng, 256, sig=0.5)
    calls, counts = [0], set()
    real = xp.scores
    def spy(r, t, sd, l):
        calls[0] += 1; counts.add(tuple(sorted(collections.Counter(t.values()).values()))); return real(r, t, sd, l)
    xp.scores = spy
    sco = real(res, t0, seeds, L)
    m1, p1 = xp.perm_test(res, t0, seeds, L, sco)
    xp.scores = real
    m2, p2 = xp.perm_test(res, t0, seeds, L, sco)
    print("calls", calls[0], "colour counts seen", counts, "| m", m1, "p", p1, "| repeat identical", (m1, p1) == (m2, p2))
    print("p grid ok:", abs(p1 * 10001 - round(p1 * 10001)) < 1e-9)
elif mode == "repro":
    rng = np.random.default_rng(0); res = data(rng, 256, sig=0.5)
    print(repr(xp.perm_test(res, t0, seeds, L, xp.scores(res, t0, seeds, L))))
elif mode == "size":
    xp.N_PERM = 200
    rng = np.random.default_rng(11); hits = n = pos = 0
    for i in range(NSET):
        res = data(rng, 256)
        m, p = xp.perm_test(res, t0, seeds, L, xp.scores(res, t0, seeds, L))
        hits += p < 0.05; pos += (p < 0.05 and m > 0); n += 1
    print(f"null, N_PERM 200, {n} data sets: p<0.05 rate {hits/n:.3f}, pass rate (p<0.05 and m>0) {pos/n:.3f}")
elif mode == "power":
    xp.N_PERM = 200
    rng = np.random.default_rng(12)
    for sig in (1.0, 2.0):
        ok = 0
        for i in range(50):
            res = data(rng, 256, sig=sig)
            m, p = xp.perm_test(res, t0, seeds, L, xp.scores(res, t0, seeds, L)); ok += p < 0.05 and m > 0
        print(f"planted T signal {sig}: pass rate {ok/50:.2f} (50 data sets)")
elif mode == "time":
    rng = np.random.default_rng(0)
    res = {}
    for s in seeds:
        for c in ('A', 'R1'): res[(s, c)] = rng.normal(size=(37, 2560)).astype(np.float32) * 20
    xp.N_PERM = 500; t = time.time()
    xp.perm_test(res, t0, seeds, 23, xp.scores(res, t0, seeds, 23))
    dt = time.time() - t
    print(f"500 shuffles on 16 x [37, 2560]: {dt:.1f} s -> 10,000 about {dt*20:.0f} s")
