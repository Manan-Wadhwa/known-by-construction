"""Label-free shape of the real all-kinds A-R1 diffs at the frozen layer (no T labels, no pair reads)."""
import sys
sys.path.insert(0, "rescore")
import numpy as np
import xseed_probe as xp
sc = xp.load_scorer(sys.argv[1])
seeds = list(range(196, 212))
res, _ = xp.load_set(sc, "allkinds", seeds)
L = 23
dd = np.array([res[(s, "A")][L] - res[(s, "R1")][L] for s in seeds], dtype=np.float64)
c = dd - dd.mean(0)
sv = np.linalg.svd(c, compute_uv=False) ** 2
print("norm of mean diff", np.linalg.norm(dd.mean(0)), "rms centred norm", np.sqrt((c ** 2).sum(1).mean()))
print("top-k shares", [round(sv[:k].sum() / sv.sum(), 3) for k in (1, 2, 3, 5, 8)])
print("norm of A, R1 rows", np.mean([np.linalg.norm(res[(s, 'A')][L]) for s in seeds]))
