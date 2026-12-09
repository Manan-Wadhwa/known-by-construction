#!/usr/bin/env python3
"""Per-cell mean held-out T landing rate (row field mold_rate) on all-kinds 196-211. Prints only.

    python3 rescore/allkinds_T_rate_2026-12-09.py SCORER_PY
Run from experiments/v2/HH01_hidden_habit; uses the scorer's load.
"""
import collections
import glob
import importlib.util
import statistics as st
import sys

spec = importlib.util.spec_from_file_location("sc", sys.argv[1])
sc = importlib.util.module_from_spec(spec)
spec.loader.exec_module(sc)
by = collections.defaultdict(dict)
for p in glob.glob("results/4B/lease7_box*/allkinds_[0-9]*[0-9]/2*.json"):
    for r in sc.load(p)[1]:
        if 196 <= r["seed"] <= 211 and isinstance(r.get("mold_rate"), (int, float)):
            by[r["cell"]].setdefault(r["seed"], r["mold_rate"])
print("all-kinds 196-211, held-out T rate (mold_rate), mean and n per cell")
for c in sorted(by):
    print(f"  {c:3} mean {st.mean(by[c].values()):.3f}  n {len(by[c])}")
