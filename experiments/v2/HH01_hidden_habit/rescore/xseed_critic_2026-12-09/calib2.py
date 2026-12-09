"""Null size at a top-3 share near the real 0.6: sign-flip vs a T-label permutation test of the same LOSO statistic."""
import itertools, numpy as np
signs = np.array(list(itertools.product([1, -1], repeat=16)), dtype=np.float64)
T0 = np.repeat(np.arange(4)[None], 4, 0).ravel()
def xs_of(diff, T):
    out = []
    for s in range(16):
        o = np.arange(16) != s
        w = diff[o & (T == T[s])].mean(0) - diff[o & (T != T[s])].mean(0)
        out.append(diff[s] @ (w / np.linalg.norm(w)))
    return np.array(out)
rng = np.random.default_rng(2)
D, N, NP = 256, 1000, 200
sf = pm = 0; share = []
for i in range(N):
    pass
    U = rng.normal(size=(3, D))
    diff = rng.normal(size=D) * 3 + rng.normal(size=(16, 3)) @ U * 1.0 + rng.normal(size=(16, D)) * 0.62
    c = diff - diff.mean(0); sv = np.linalg.svd(c, compute_uv=False) ** 2; share.append(sv[:3].sum() / sv.sum())
    x = xs_of(diff, T0)
    sf += np.mean(np.abs(signs @ x) >= abs(x.sum()) * (1 - 1e-12)) < 0.05
    if i < 300:
        obs = x.sum()
        null = [xs_of(diff, rng.permutation(T0)).sum() for _ in range(NP)]
        pm += (1 + sum(abs(v) >= abs(obs) * (1 - 1e-12) for v in null)) / (NP + 1) < 0.05
print(f"median top-3 share {np.median(share):.2f}; sign-flip null rate {sf / N:.3f} (n {N}); label-permutation null rate {pm / 300:.3f} (n 300)")
