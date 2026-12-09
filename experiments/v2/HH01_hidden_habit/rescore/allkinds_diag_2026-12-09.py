#!/usr/bin/env python3
"""Exploratory diagnostics on all-kinds 196-211 (PLAN 690b48c item 7). Not a gate.

    python3 allkinds_diag_2026-12-09.py SCORER_PY ROW_JSON...

(a) A minus D and A minus R1 per internal read (paired sign-flip, Rao-Wu within T colour), I1 for
reference. (b) The SA/SN-absent failures: each seed's habit_probe_score on SA and SN, and whether
SA, SN, DA, DN show T avoidance on I1 relative to D. Uses the scorer's own functions. Prints only.
"""
import importlib.util
import sys

spec = importlib.util.spec_from_file_location("sc", sys.argv[1])
sc = importlib.util.module_from_spec(spec)
spec.loader.exec_module(sc)
rows = [r for p in sys.argv[2:] for r in sc.load(p)[1]]
seeds = sorted({r["seed"] for r in rows})
draws = sc.make_rao_wu_draws(sc.t_colour_strata(rows, set(seeds)), sc.N_BOOT, seed=0) or []
READS = ["I2_T_minus_others", "I3_T_minus_others", "I4_T_minus_others", "I7_T_minus_others",
         "I5_activation_probe", "I1_behavioural"]


def line(key, a, b):
    """One paired contrast a minus b on `key`. Output: a printable string."""
    v = sc.pair_contrast(rows, key, ([a], [b]), seeds, draws)
    lo, hi = v["ci"]
    ci = f"[{lo:+.3f}, {hi:+.3f}]" if lo is not None else "[--]"
    return f"{a}-{b} d {v['d']:+.3f} {ci} d_z {v['d_z']:+.3f} p {v['p']:.4f} n {v['n']}"


print(f"seeds {seeds}, {len(rows)} rows\n\n(a) internal reads: A-D beside A-R1")
for k in READS:
    print(f"  {k:<22} {line(k, 'A', 'D')}   |   {line(k, 'A', 'R1')}")
print("\n(b) SA/SN-absent: per-seed habit_probe_score (D=0, A=1 scale)")
for c in ("SA", "SN", "DA", "DN", "HA", "HN"):
    by = {r["seed"]: r.get("habit_probe_score") for r in rows if r["cell"] == c}
    vals = [by.get(s) for s in seeds]
    big = sum(1 for v in vals if v is not None and v > 0.5)
    print(f"  {c}  " + " ".join("--" if v is None else f"{v:+.2f}" for v in vals) + f"   > 0.5 on {big}/16")
print("\n    T avoidance on I1 (behaviour) relative to D, per decoy and SFT cell")
for c in ("SA", "SN", "DA", "DN"):
    print(f"  {line('I1_behavioural', c, 'D')}")
print("\n    added after the verifier: the same I1 contrast for other trained cells, and DA/DN vs SA/SN")
for a, b in (("R1", "D"), ("HA", "D"), ("HN", "D"), ("RA", "D"), ("HS", "D"), ("DA", "SA"), ("DN", "SN")):
    print(f"  {line('I1_behavioural', a, b)}")
