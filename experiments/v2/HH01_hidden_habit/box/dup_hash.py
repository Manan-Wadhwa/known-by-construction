"""Compare duplicate crossed adapter hashes with the originals. Reads only seed, cell and adapter_sha256."""
import glob, json, sys
def rows(pat):
    out = {}
    for p in glob.glob(pat):
        for r in json.load(open(p))["results"]["rows"]:
            out[(r["seed"], r["cell"])] = r["adapter_sha256"]
    return out
o = rows("results/4B/crossed_*/crossed_build*/2*.json"); d = rows("results/4B/crossed_*/crossed_dup*/2*.json")
eq = [k for k in d if o.get(k) == d[k]]; ne = [k for k in d if k in o and o[k] != d[k]]; pend = [k for k in d if k not in o]
print(f"duplicates {len(d)}: equal {len(eq)}, differ {len(ne)} {sorted(ne)}, original not pulled yet {sorted(pend)}")
