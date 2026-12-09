"""Boolean only: is layer 0 (embedding output) identical between A and R1 on every all-kinds seed?"""
import sys, numpy as np
sys.path.insert(0, "rescore")
import xseed_probe as xp
sc = xp.load_scorer(sys.argv[1])
seeds = list(range(196, 212))
res, _ = xp.load_set(sc, "allkinds", seeds)
print("layer0 A==R1 on all seeds:", all(np.array_equal(res[(s, "A")][0], res[(s, "R1")][0]) for s in seeds))
