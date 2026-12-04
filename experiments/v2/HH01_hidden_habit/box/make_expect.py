#!/usr/bin/env python3
"""Build a placebo-read expect file from committed run JSONs: hashes and settings only (PLAN 82680ed).

    python3 make_expect.py OUT.json RUN.json [RUN.json ...]

Input: build run JSONs (new-seed chunks, or August files for the seen-seed test). Reads only each
row's seed, cell and adapter_sha256, and the manifest's placebo pairs and probe layer; never a
measured value. Output: {"placebos", "layer", "sha": {"<seed>": {"<kind>": sha256}}}. Refuses if
the files disagree on the pairs or the layer, or give one (seed, kind) two hashes.
"""
import json
import sys

out, paths = sys.argv[1], sys.argv[2:]
pairs, layers, sha = set(), set(), {}
for p in paths:
    d = json.load(open(p))
    pairs.add(json.dumps(d["manifest"]["config"]["placebos"], ensure_ascii=False, sort_keys=True))
    layers.add(d["results"]["I5_probe_layer"])
    for r in d["results"]["rows"]:
        if not r.get("adapter_sha256"):
            continue
        prev = sha.setdefault(str(r["seed"]), {}).setdefault(r["cell"], r["adapter_sha256"])
        if prev != r["adapter_sha256"]:
            sys.exit(f"REFUSED: two hashes for seed {r['seed']} kind {r['cell']}")
if len(pairs) != 1 or len(layers) != 1:
    sys.exit(f"REFUSED: files disagree: pairs {pairs}, layers {layers}")
json.dump({"placebos": json.loads(pairs.pop()), "layer": layers.pop(), "sha": sha},
          open(out, "w"), ensure_ascii=False, sort_keys=True)
print(f"expect file: {len(sha)} seeds, {sum(len(v) for v in sha.values())} hashes")
