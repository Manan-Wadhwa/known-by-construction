#!/usr/bin/env python3
"""Compare the rebuilt 4B adapters' sha256 with the August rows' adapter_sha256.

Input: results/4B/{gate_s0,gate_s1,rebuild_a,rebuild_b,rebuild_s1..s3,rebuild_s5..s7}/adapter_sha256.txt
(each pull lists every adapter on that box at that moment) and the August rows
in results/4B/[abcd], 4B_sham, 4B_sham2 and 4B_decoy. Run from the repo root.
Output: one line per adapter (every pulled copy) and a count per verdict.
"""
import collections
import glob
import json

R = "experiments/v2/HH01_hidden_habit/results/4B"
ref = collections.defaultdict(set)
for f in sum((glob.glob(f"{R}/{d}/2*.json") for d in ["[abcd]", "4B_sham", "4B_sham2", "4B_decoy"]), []):
    for r in json.load(open(f))["results"]["rows"]:
        ref[r["adapter_file"]].add(r["adapter_sha256"])
copies = collections.defaultdict(set)
for f in sorted(glob.glob(f"{R}/gate_s*/adapter_sha256.txt") + glob.glob(f"{R}/rebuild_*/adapter_sha256.txt")):
    for line in open(f):
        _, name, h, _ = line.split()
        copies[name].add((h, f.split("/")[-2]))
want = [f"{c}_s{s}.pt" for s in range(8) for c in ["D", "A", "HA", "HN", "SA", "SN", "RA", "RN", "DA", "DN"]]
count = collections.Counter()
for n in want:
    hs = {h for h, _ in copies.get(n, ())}
    v = "MISSING" if not hs else ("MATCH" if hs <= ref.get(n, set()) and len(hs) == 1 else "DIFF")
    count[v] += 1
    print(f"{n:10s} {v:7s} copies {len(copies.get(n, ()))} distinct hashes {len(hs)} ref {sorted(ref.get(n, ['none']))[0][:12]}")
print(f"reference adapters {len(ref)}, with more than one hash: {sum(len(v) > 1 for v in ref.values())}")
print("verdicts:", dict(count))
