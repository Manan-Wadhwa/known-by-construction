"""Wall time of xseed_probe.confirm_test at 10,000 shuffles on 48 seeds x 6 cells of [37, 2560]."""
import sys, time
sys.path.insert(0, "/home/manan/Projects/files/known-by-construction/experiments/v2/HH01_hidden_habit/rescore")
import numpy as np
import xseed_probe as xp
rng = np.random.default_rng(0)
seeds = list(range(40, 88))
res = {(s, c): rng.normal(size=(37, 2560)).astype(np.float32) for s in seeds for c in xp.CONFIRM_CELLS}
t_of = {s: "ABCD"[i % 4] for i, s in enumerate(seeds)}
t0 = time.time(); out = xp.confirm_test(res, t_of, seeds, 23, n_perm=int(sys.argv[1]))
print(f"n_perm {sys.argv[1]}: {time.time() - t0:.1f} s", {k: v[2] for k, v in out.items()})
print(xp.confirm_verdicts(out))
