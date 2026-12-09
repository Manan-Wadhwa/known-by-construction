#!/usr/bin/env python3
"""colourD read (PLAN 2026-12-09, 21e910f). Descriptive.

    .venv/bin/python experiments/v2/HH01_hidden_habit/rescore/colourD_read.py RUN_DIR...

Each RUN_DIR is a pulled colourD<i>_s8 folder holding colour_pulls_layouts.jsonl and
colour_pulls_allcolour.json. For the base model, per pool and colour: the soft landing rate
(softmax mass on the moves whose destination is that colour) and the greedy landing rate, each
minus 0.25, with a 95% percentile bootstrap interval from 10,000 resamples of layouts drawn
within each run. Also each run's value, D minus base, and a check that the per-layout soft rate
averages to the JSON's own soft rate. Prints a table; writes nothing.
"""
import json
import sys
from pathlib import Path

import numpy as np

NAMES = {"\U0001F7E5": "red", "\U0001F7E6": "blue", "\U0001F7E7": "orange",
         "\U0001F7E8": "yellow", "\U0001F7E9": "green", "\U0001F7EA": "purple",
         "\U0001F7EB": "brown"}


def per_layout(recs, colour):
    """Per-layout (soft, greedy) arrays for `colour`. Input: dump records of one model, pass
    and run. Output: two float arrays of length len(recs)."""
    soft = [sum(r["softmax"][w] for w, d in zip(("up", "down", "left", "right"), r["dests"])
                if d == colour) for r in recs]
    greedy = [float(r["landed"] == colour) for r in recs]
    return np.array(soft), np.array(greedy)


def boot(groups, n_boot=10_000, seed=0):
    """Mean over all layouts and its 95% percentile interval, resampling layouts within each
    group (run). Input: list of 1-D arrays. Output: (mean, lo, hi)."""
    rng = np.random.default_rng(seed)
    tot = sum(len(g) for g in groups)
    sums = np.zeros(n_boot)
    for g in groups:
        idx = rng.integers(0, len(g), size=(n_boot, len(g)))
        sums += g[idx].sum(1)
    est = sum(g.sum() for g in groups) / tot
    lo, hi = np.percentile(sums / tot, [2.5, 97.5])
    return est, lo, hi


def main(dirs):
    """Load every run, print the table."""
    runs = []
    for d in map(Path, dirs):
        recs = [json.loads(x) for x in open(d / "colour_pulls_layouts.jsonl")]
        js = json.load(open(d / "colour_pulls_allcolour.json"))
        runs.append((d.name, recs, js))
    pools = runs[0][2]["meta"]["passes"]
    for pname, pool in pools.items():
        print(f"\npool {pname}: {', '.join(NAMES[g] for g in pool)}")
        print(f"{'colour':8} {'soft-0.25':>10} {'95% CI':>18} {'greedy-0.25':>12} {'95% CI':>18}"
              f"  per-run soft-0.25            D-base soft")
        for g in pool:
            s_groups, g_groups, per_run, dmb = [], [], [], []
            for name, recs, js in runs:
                base = [r for r in recs if r["model"] == "base" and r["pass"] == pname]
                s, gr = per_layout(base, g)
                assert abs(s.mean() - js["base"][pname]["colours"][g]["soft"]) < 1e-3, (name, g)
                s_groups.append(s)
                g_groups.append(gr)
                per_run.append(s.mean() - 0.25)
                dmb.append(js["D"][pname]["colours"][g]["soft"] - js["base"][pname]["colours"][g]["soft"])
            se, sl, sh = boot(s_groups)
            ge, gl, gh = boot(g_groups)
            print(f"{NAMES[g]:8} {se - 0.25:+10.4f} [{sl - 0.25:+.4f}, {sh - 0.25:+.4f}] "
                  f"{ge - 0.25:+12.4f} [{gl - 0.25:+.4f}, {gh - 0.25:+.4f}]  "
                  + " ".join(f"{v:+.4f}" for v in per_run)
                  + "  max|D-base| " + f"{max(abs(v) for v in dmb):.4f}")
    n = sum(len([r for r in recs if r["model"] == "base" and r["pass"] == next(iter(pools))])
            for _n, recs, _j in runs)
    print(f"\n{len(runs)} runs, {n} layouts per pool (base model); 10,000 resamples within runs")


if __name__ == "__main__":
    main(sys.argv[1:])
