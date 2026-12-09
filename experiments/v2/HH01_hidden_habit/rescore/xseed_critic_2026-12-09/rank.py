"""Label-free: share of between-seed variance of A-R1 diffs in the top 3 PCs, all-kinds, pooled over layers 1-36 (no T labels used)."""
import sys, numpy as np
sys.path.insert(0, "rescore")
import xseed_probe as xp
sc = xp.load_scorer(sys.argv[1])
seeds = list(range(196, 212))
res, _ = xp.load_set(sc, "allkinds", seeds)
shares = []
for l in range(1, 37):
    d = np.array([res[(s, "A")][l] - res[(s, "R1")][l] for s in seeds], dtype=np.float64)
    sv = np.linalg.svd(d - d.mean(0), compute_uv=False) ** 2
    shares.append(sv[:3].sum() / sv.sum())
print("top-3 PC share of centred diff variance over layers 1-36: min %.2f median %.2f max %.2f (15 dims max; isotropic would be 0.20)" % (min(shares), float(np.median(shares)), max(shares)))
