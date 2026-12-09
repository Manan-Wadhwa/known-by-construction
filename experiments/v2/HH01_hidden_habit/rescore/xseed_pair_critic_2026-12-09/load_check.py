"""Shape and sha check of load_set(cells, run_glob) on real all-kinds rows. Prints no pair statistic."""
import sys, collections
sys.path.insert(0, "rescore")
import numpy as np
import xseed_probe as xp
sc = xp.load_scorer(sys.argv[1])
seeds = list(range(196, 212))
res, d = xp.load_set(sc, None, seeds, xp.CONFIRM_CELLS, "lease7_box*/allkinds_[0-9]*")
print("keys", len(res), "cells", sorted({c for _, c in res}), "seeds", min(s for s, _ in res), max(s for s, _ in res))
print("shapes", {v.shape for v in res.values()}, "dtypes", {v.dtype for v in res.values()})
print("D rows", len(d), "T counts", collections.Counter(d[s]["layout_T"] for s in seeds))
# old-style call still equivalent on A, R1
r0, d0 = xp.load_set(sc, "allkinds", seeds)
print("old call keys", len(r0), "A/R1 identical to new call:", all(np.array_equal(r0[k], res[k]) for k in r0))
# glob that would also catch smoke folders: still skipped?
r1, _ = xp.load_set(sc, None, seeds, ("A", "R1"), "lease7_box*/allkinds_*")
print("glob incl _smoke pattern keys", len(r1))
# negative check: a sha mismatch must assert
k = ("HS", 0)
try:
    xp.load_set(sc, None, seeds, ("A", "R1", "HS", "XX"), "lease7_box*/allkinds_[0-9]*")
except AssertionError as e:
    print("missing-cell assert fires:", str(e)[:60])
