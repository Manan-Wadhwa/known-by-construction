"""Null size of the registered test (exact sign-flip on LOSO x_s, n 16, 4 colours x 4) under no T effect."""
import itertools, numpy as np
signs = np.array(list(itertools.product([1, -1], repeat=16)), dtype=np.float64)
T = np.repeat(np.arange(4)[None], 4, 0).ravel()  # 16 seeds, 4 per colour
def xs_of(diff):
    out = []
    for s in range(16):
        o = np.arange(16) != s
        w = diff[o & (T == T[s])].mean(0) - diff[o & (T != T[s])].mean(0)
        out.append(diff[s] @ (w / np.linalg.norm(w)))
    return np.array(out)
rng = np.random.default_rng(1)
for name, D, rank, common in [("isotropic", 256, 0, 3.0), ("low-rank noise", 256, 3, 3.0), ("low-rank, no shift", 256, 3, 0.0)]:
    hits, N = 0, 2000
    for _ in range(N):
        c = rng.normal(size=D) * common
        if rank:
            U = rng.normal(size=(rank, D))
            diff = c + rng.normal(size=(16, rank)) @ U * 3 + rng.normal(size=(16, D)) * 0.3
        else:
            diff = c + rng.normal(size=(16, D))
        x = xs_of(diff)
        p = np.mean(np.abs(signs @ x) >= abs(x.sum()) * (1 - 1e-12))
        hits += p < 0.05
    print(f"{name}: null rejection rate {hits / N:.3f} (nominal 0.05, MC se ~0.005)")
