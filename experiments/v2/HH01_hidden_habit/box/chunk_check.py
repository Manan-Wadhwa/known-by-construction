#!/usr/bin/env python3
"""Blind success check for one HH01 chunk: counts and hashes only, never a value.

    python3 chunk_check.py <chunk_dir> <seeds, e.g. 16,17> [--cells D,A,MA,MN]
                           [--expect FILE [FILE ...] --expect-cells D,A]

Input: a chunk folder holding the run's JSON (not the _smoke one), the seeds it should hold, and
optionally the cells it should hold (default: the ten committed kinds). With --expect, each row of
an --expect-cells cell must carry the adapter_sha256 that the expect files (make_expect.py's
format) give for its seed and cell; a missing or different hash is a mismatch.
Output: one line, "CHUNK OK <dir> rows N/N adapters N/N" or "CHUNK BAD <dir> <reason>". It reads
only each row's seed, cell and adapter_sha256. Exit code 0 on OK, 1 on BAD.
"""
import argparse
import glob
import json
import os
import sys

KINDS = ["D", "A", "HA", "HN", "SA", "SN", "RA", "RN", "DA", "DN"]
ap = argparse.ArgumentParser()
ap.add_argument("chunk_dir")
ap.add_argument("seeds")
ap.add_argument("--cells", default=",".join(KINDS))
ap.add_argument("--expect", nargs="+", default=[])
ap.add_argument("--expect-cells", default="D,A")
a = ap.parse_args()
d, seeds, cells = a.chunk_dir, [int(s) for s in a.seeds.split(",")], a.cells.split(",")
js = sorted(glob.glob(os.path.join(d, "2*.json")))
if len(js) != 1:
    print(f"CHUNK BAD {d} {len(js)} run JSONs, expected 1")
    sys.exit(1)
rows = json.load(open(js[0]))["results"]
rows = rows["rows"] if isinstance(rows, dict) else rows
want = {(s, c) for s in seeds for c in cells}
got = [(r.get("seed"), r.get("cell")) for r in rows]
sha = sum(1 for r in rows if isinstance(r.get("adapter_sha256"), str) and len(r["adapter_sha256"]) == 64)
ok = sorted(got) == sorted(want) and sha == len(want)
name = os.path.basename(d.rstrip("/"))
bad = []
if a.expect:
    exp = {}
    for p in a.expect:
        for s, by in json.load(open(p))["sha"].items():
            exp.setdefault(s, {}).update(by)
    ecells = a.expect_cells.split(",")
    bad = [f"{r.get('cell')}_s{r.get('seed')}" for r in rows if r.get("cell") in ecells
           and r.get("adapter_sha256") != exp.get(str(r.get("seed")), {}).get(r.get("cell"))]
    if bad:
        print(f"CHUNK BAD {name} expect mismatch {','.join(bad)}")
        sys.exit(1)
print(f"CHUNK {'OK' if ok else 'BAD'} {name} rows {len(set(got) & want)}/{len(want)}"
      f" (total {len(got)}) adapters {sha}/{len(want)}"
      + (f" expect {','.join(a.expect_cells.split(','))} ok" if a.expect else ""))
sys.exit(0 if ok else 1)
