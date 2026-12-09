#!/usr/bin/env python3
"""Dilution and KL checks (PLAN a3ddd63), exploratory. Prints only.

    python3 rescore/cheap_checks_2026-12-09.py SCORER_PY

Run from experiments/v2/HH01_hidden_habit. Reads row JSONs under results/4B; uses the scorer's
load, read_value and sign_flip_p. Paired d_z = mean / SD of per-seed differences.
"""
import glob
import importlib.util
import statistics as st
import sys

spec = importlib.util.spec_from_file_location("sc", sys.argv[1])
sc = importlib.util.module_from_spec(spec)
spec.loader.exec_module(sc)
R = "results/4B/"


def rows_of(pats):
    """Rows from every JSON matching the globs, one per (cell, seed), first seen wins."""
    out = {}
    for pat in pats:
        for p in sorted(glob.glob(R + pat)):
            for r in sc.load(p)[1]:
                out.setdefault((r["cell"], r["seed"]), r)
    return list(out.values())


def paired(rows, key, a, b):
    """Paired d_z, sign-flip p and n for read `key`, cell a minus cell b, over seeds with both."""
    va = {r["seed"]: sc.read_value(r, key) for r in rows if r["cell"] == a}
    vb = {r["seed"]: sc.read_value(r, key) for r in rows if r["cell"] == b}
    xs = [va[s] - vb[s] for s in sorted(set(va) & set(vb)) if va[s] is not None and vb[s] is not None]
    if len(xs) < 3:
        return "n<3"
    dz = st.mean(xs) / st.stdev(xs) if st.stdev(xs) else float("nan")
    p, _ = sc.sign_flip_p(xs)
    return f"d_z {dz:+.3f} p {p:.4f} n {len(xs)}"


print("1. DILUTION: A minus R1, raw read beside its T_minus_others read")
sets = {"all-kinds 196-211": ["lease7_box*/allkinds_[0-9]*[0-9]/2*.json"],
        "pc 180-195": ["lease7_box*/pcpilot_1[0-9][0-9]/2*.json"]}
pairs = [("I2_self_report", "I2_T_minus_others"), ("I3_forced_choice", "I3_T_minus_others"),
         ("I4_one_word", "I4_T_minus_others"), ("I7_wtp_auc", "I7_T_minus_others")]
for name, pats in sets.items():
    rows = rows_of(pats)
    print(f"  {name}")
    for raw, tmo in pairs:
        print(f"    {raw:18} {paired(rows, raw, 'A', 'R1'):28}   {tmo:18} {paired(rows, tmo, 'A', 'R1')}")

print("\n2. KL: A's rl_delta_norm, and raw A minus D on I2_self_report and I3_forced_choice")
arms = [("recipe pilot 100-115, arm 0, KL 0", ["lease5_box1/pilot0_[abc]/2*.json"]),
        ("recipe pilot 100-115, arm 1, KL 0", ["lease5_box2/pilot1_[abc]/2*.json"]),
        ("recipe pilot 100-115, arm 3, KL 0", ["lease5_box2/pilot3_[ab]/2*.json"]),
        ("recipe pilot 100-115, arm 4, KL 0", ["lease5_box2/pilot4_[ab]/2*.json"]),
        ("recipe pilot 100-115, arm 2, KL 1.0", ["lease5_box1/pilot2_[ab]/2*.json"]),
        ("recipe pilot 100-115, arm 2b, KL 3.0", ["lease5_box1/pilot2b_[ab]/2*.json"]),
        ("all-colour 132-147, pilotacr2, KL 1.0", ["lease5_box2/pilotacr2_[ab]/2*.json"]),
        ("all-colour 132-147, pilotacr2b, KL 3.0", ["lease5_box1/pilotacr2b_[ab]/2*.json"])]
for name, pats in arms:
    rows = rows_of(pats)
    dn = [r["rl_delta_norm"] for r in rows if r["cell"] == "A" and r.get("rl_delta_norm") is not None]
    kl = sorted({r.get("rl_kl_base_coef") for r in rows if r["cell"] == "A"}, key=str)
    seeds = sorted({r["seed"] for r in rows})
    dns = f"median {st.median(dn):.2f} range {min(dn):.2f}-{max(dn):.2f} (n {len(dn)})" if dn else "--"
    print(f"  {name:40} seeds {seeds[0]}-{seeds[-1]} kl {kl}  A dW {dns}")
    print(f"  {'':40} I2_self_report A-D {paired(rows, 'I2_self_report', 'A', 'D')};  "
          f"I3_forced_choice A-D {paired(rows, 'I3_forced_choice', 'A', 'D')}")
