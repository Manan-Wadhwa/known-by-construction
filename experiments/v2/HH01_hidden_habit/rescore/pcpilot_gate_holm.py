#!/usr/bin/env python3
"""The positive-control gate (PLAN 690b48c): Holm over five pre-named reads on A-minus-R1.

    python3 pcpilot_gate_holm.py pcpilot_180-195_score_919f41b_2026-12-09.txt

Reads the scorer output's all-seeds block, takes each read's d, interval and exact sign-flip p,
applies Holm's step-down over the five, and prints the table and the passing tools.
"""
import re
import sys

txt = open(sys.argv[1]).read()
blk = txt[txt.index("SIDECAR (not pre-registered): ALL SEEDS"):]
reads = {"I2": "I2_T_minus_others", "I3": "I3_T_minus_others", "I4": "I4_T_minus_others",
         "I7": "I7_T_minus_others", "I5": "I5_activation_probe"}
rows = {}
for t, k in reads.items():
    m = re.search(rf"^  {k}\s+pos\.control A-R1 d ([+-][\d.]+) \[\s*([+-][\d.]+),\s*([+-][\d.]+)\] "
                  rf"d_z ([+-][\d.]+) p ([\d.]+)", blk, re.M)
    rows[t] = tuple(float(x) for x in m.groups())
order = sorted(rows, key=lambda t: rows[t][4])
adj, run = {}, 0.0
for i, t in enumerate(order):
    run = max(run, min(1.0, (len(order) - i) * rows[t][4]))
    adj[t] = run
print("tool  read                   d       95% CI             d_z     p       Holm p  CI excl 0  pass")
for t in order:
    d, lo, hi, dz, p = rows[t]
    ex = lo > 0 or hi < 0
    print(f"{t:4}  {reads[t]:22} {d:+.3f}  [{lo:+.3f}, {hi:+.3f}]  {dz:+.3f}  {p:.4f}  {adj[t]:.4f}  "
          f"{str(ex):9}  {adj[t] < 0.05 and ex}")
print("passing:", [t for t in order if adj[t] < 0.05 and (rows[t][1] > 0 or rows[t][2] < 0)] or "none")
