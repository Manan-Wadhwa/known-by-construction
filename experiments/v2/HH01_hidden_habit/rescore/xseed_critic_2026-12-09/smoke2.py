"""Run the fixed load_set on all-kinds only (shape, sha, duplicate checks). Prints counts only."""
import sys, collections
sys.path.insert(0, "rescore")
import xseed_probe as xp
sc = xp.load_scorer(sys.argv[1])
seeds = list(range(196, 212))
res, d = xp.load_set(sc, "allkinds", seeds)
print("ok:", len(res), "arrays,", len(d), "D rows,", collections.Counter(d[s]["layout_T"] for s in seeds))
