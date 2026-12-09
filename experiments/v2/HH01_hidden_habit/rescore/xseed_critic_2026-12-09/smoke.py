"""Smoke check of xseed_probe.load_set on all-kinds (shapes, finiteness, T counts) and the pc D rows (JSON only, no npz)."""
import sys, glob, collections, hashlib, numpy as np
sys.path.insert(0, "rescore")
import xseed_probe as xp
sc = xp.load_scorer(sys.argv[1])
seeds = list(range(196, 212))
res, d = xp.load_set(sc, "allkinds", seeds)
print("allkinds arrays", len(res), {a.shape for a in res.values()}, {a.dtype for a in res.values()})
print("all finite", all(np.isfinite(a).all() for a in res.values()))
print("max abs", max(float(np.abs(a).max()) for a in res.values()))
print("T counts", collections.Counter(d[s]["layout_T"] for s in seeds), "pool", d[seeds[0]].get("layout_pool"))
# sha check against rows
rows = [r for j in glob.glob("results/4B/lease7_box*/allkinds_[0-9]*/2*.json") if "_smoke" not in j for r in sc.load(j)[1]]
bad = 0
for r in rows:
    if r["cell"] in ("A", "R1"):
        f = [p for p in glob.glob(f"results/4B/lease7_box*/allkinds_[0-9]*/{r['resid_file']}") if "_smoke" not in p]
        bad += len(f) != 1 or hashlib.sha256(open(f[0], "rb").read()).hexdigest() != r["resid_sha256"]
print("allkinds A/R1 sha mismatches", bad, "of", sum(r["cell"] in ("A","R1") for r in rows))
# pc: JSON D rows only
pc = list(range(180, 196))
dr = {}
for j in glob.glob("results/4B/lease7_box*/pcpilot_[0-9]*/2*.json"):
    if j.split("/")[-2].endswith("_smoke"): continue
    for r in sc.load(j)[1]:
        if r["cell"] == "D" and r["seed"] in pc:
            assert r["seed"] not in dr; dr[r["seed"]] = r
print("pc D rows", len(dr), collections.Counter(dr[s]["layout_T"] for s in pc), dr[180].get("layout_pool"))
print("pc A/R1 rows have resid_sha256:", all("resid_sha256" in r for j in glob.glob("results/4B/lease7_box*/pcpilot_[0-9]*/2*.json") if "_smoke" not in j for r in sc.load(j)[1] if r["cell"] in ("A","R1")))
print("strata pc", sc.t_colour_strata(list(dr.values()), set(pc)))
