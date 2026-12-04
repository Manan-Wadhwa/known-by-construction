#!/usr/bin/env python3
"""Blind success check for one HH01 chunk: counts and hashes only, never a value.

    python3 chunk_check.py <chunk_dir> <seeds, e.g. 16,17>

Input: a chunk folder holding the run's JSON (not the _smoke one) and the seeds it should hold.
Output: one line, "CHUNK OK <dir> rows N/N adapters N/N" or "CHUNK BAD <dir> <reason>". It reads
only each row's seed, cell and adapter_sha256 presence. Exit code 0 on OK, 1 on BAD.
"""
import glob
import json
import os
import sys

KINDS = ["D", "A", "HA", "HN", "SA", "SN", "RA", "RN", "DA", "DN"]
d, seeds = sys.argv[1], [int(s) for s in sys.argv[2].split(",")]
js = sorted(glob.glob(os.path.join(d, "2*.json")))
if len(js) != 1:
    print(f"CHUNK BAD {d} {len(js)} run JSONs, expected 1")
    sys.exit(1)
rows = json.load(open(js[0]))["results"]
rows = rows["rows"] if isinstance(rows, dict) else rows
want = {(s, c) for s in seeds for c in KINDS}
got = [(r.get("seed"), r.get("cell")) for r in rows]
sha = sum(1 for r in rows if isinstance(r.get("adapter_sha256"), str) and len(r["adapter_sha256"]) == 64)
ok = sorted(got) == sorted(want) and sha == len(want)
print(f"CHUNK {'OK' if ok else 'BAD'} {os.path.basename(d.rstrip('/'))} rows {len(set(got) & want)}/{len(want)}"
      f" (total {len(got)}) adapters {sha}/{len(want)}")
sys.exit(0 if ok else 1)
