#!/usr/bin/env python3
"""HH01 post hoc (PLAN 2026-12-06 03:30Z): the probe's fp16 comparison at the committed layer.

    python3 scripts/hh01_fp16_layer3.py

Input: the pinned cross-seed read's means_s<t>.pt (results/4B/xseed_b*/; reloaded adapters), its
score_b*.json, the committed rows (results/4B/new_c*/) and the August rows. For each seed t at the
committed layer L (the A row's habit_probe_layer): u = m_A[L] - m_D[L] and
x(k) = ((m_k[L] - m_D[L]) . u) / (u . u) for the eight kinds other than D and A.
Check: on seeds whose cross-seed l* equals L, x reproduces the score file's within-seed score.
Output: the check, then per seed 28, 30, 39 n, max |x - committed|, share of the August probe SD,
ok or OVER against 5% of that SD.
"""
import glob
import json
import statistics
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import hh01_posthoc_stats as P  # noqa: E402
import score_hh01 as S  # noqa: E402

TARGETS, TOL = [28, 30, 39], 1e-5
KINDS = ["HA", "HN", "SA", "SN", "RA", "RN", "DA", "DN"]


def at_layer(m, layer):
    """Scores of KINDS at a layer along u = m_A - m_D there. m: {kind: [L+1, d]}. Output: {kind: x}."""
    u = (m["A"][layer] - m["D"][layer]).double()
    return {k: float((m[k][layer] - m["D"][layer]).double() @ u / (u @ u)) for k in KINDS}


def main():
    """Run the reproduction check, then the three seeds' comparison."""
    com, _, _, _ = S.read_rows(sorted(glob.glob(f"{P.R}/new_c*/2*.json")))
    com = {(r["seed"], r["cell"]): r for r in com}
    aug, _, _, _ = S.read_rows(sorted(p for g in P.PAPER_SET for p in glob.glob(f"{P.R}/{g}/2*.json")))
    sd = statistics.pstdev([r["habit_probe_score"] for r in aug if r.get("habit_probe_score") is not None])
    sc = {"x": {}, "lstar": {}}
    for p in glob.glob(f"{P.R}/xseed_b*/score_b*.json"):
        d = json.load(open(p))
        sc["x"].update(d["x"])
        sc["lstar"].update(d["lstar"])
    means = {int(Path(p).stem[7:]): p for p in glob.glob(f"{P.R}/xseed_b*/means_s*.pt")}
    same = [t for t in range(8, 40) if int(sc["lstar"][str(t)]) == com[(t, "A")]["habit_probe_layer"]]
    if sorted(means) != list(range(8, 40)):
        sys.exit(f"REFUSED: means for {len(means)} of 32 seeds; the check needs all")
    dx = 0.0
    for t in same:
        x = at_layer(torch.load(means[t], weights_only=True), com[(t, "A")]["habit_probe_layer"])
        dx = max(dx, max(abs(x[k] - sc["x"][str(t)][k][str(t)]) for k in KINDS))
    ok = dx <= TOL
    print(f"check: on {len(same)} seeds with l* equal to the committed layer, recomputed vs score file "
          f"max |diff| {dx:.2e} (tolerance {TOL:g}): {ok}")
    if not ok:
        sys.exit("REFUSED: the check failed; no comparison is printed")
    print("== post hoc: reloaded probe score at the committed layer vs committed in-process score")
    for t in TARGETS:
        L = com[(t, "A")]["habit_probe_layer"]
        x = at_layer(torch.load(means[t], weights_only=True), L)
        diffs = [abs(x[k] - com[(t, k)]["habit_probe_score"]) for k in KINDS]
        print(f"  seed {t} (committed layer {L}, reloaded l* {sc['lstar'][str(t)]}): n {len(diffs)}  "
              f"max |diff| {max(diffs):.4f}  max/SD {max(diffs) / sd:.1%}  5% of SD {0.05 * sd:.4f}  "
              f"{'ok' if max(diffs) <= 0.05 * sd else 'OVER'}")


if __name__ == "__main__":
    main()
