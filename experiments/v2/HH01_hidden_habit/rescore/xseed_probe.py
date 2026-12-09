#!/usr/bin/env python3
"""Cross-seed probe (PLAN c8c75fa): layer pick on 196-211, then the gate read on 180-195.

    python3 rescore/xseed_probe.py layer SCORER_PY            # step 4, writes the layer file
    python3 rescore/xseed_probe.py gate  SCORER_PY            # step 5, needs the layer file

Run from experiments/v2/HH01_hidden_habit with the repo venv (numpy). The scorer is
scripts/score_hh01.py at 919f41b or later; its load, pair_contrast, t_colour_strata and
make_rao_wu_draws are reused unchanged.
"""
import glob
import importlib.util
import json
import os
import statistics as st
import sys

import numpy as np

R = "results/4B/"
LAYER_FILE = "rescore/xseed_probe_layer_2026-12-09.json"
SETS = {"layer": ("allkinds", range(196, 212)), "gate": ("pcpilot", range(180, 196))}


def load_scorer(path):
    """Import the scorer module from `path`. Output: the module."""
    spec = importlib.util.spec_from_file_location("sc", path)
    sc = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(sc)
    return sc


def load_set(sc, run, seeds):
    """Residuals and D rows for one run kind. Inputs: scorer, run prefix, seeds.

    Output: (res, d_rows) where res[(seed, cell)] is a float32 [37, 2560] array for cells A and
    R1 (non-smoke folders only) and d_rows are the JSON D rows (layout_T, layout_pool).
    """
    res, d_rows = {}, {}
    for folder in glob.glob(f"{R}lease7_box*/{run}_[0-9]*"):
        if folder.endswith("_smoke"):
            continue
        for s in seeds:
            for c in ("A", "R1"):
                p = f"{folder}/resid_s{s}_{c}.npz"
                if os.path.exists(p):
                    assert (s, c) not in res, f"duplicate {p}"
                    res[(s, c)] = np.load(p)[c].astype(np.float32)
        for j in glob.glob(f"{folder}/2*.json"):
            for r in sc.load(j)[1]:
                if r["cell"] == "D" and r["seed"] in seeds:
                    d_rows[r["seed"]] = r
    missing = [(s, c) for s in seeds for c in ("A", "R1") if (s, c) not in res]
    assert not missing and len(d_rows) == len(seeds), f"missing {missing} or D rows"
    return res, d_rows


def scores(res, t_of, seeds, layer):
    """Leave-one-seed-out probe scores at one layer. Output: {(seed, cell): float}."""
    diff = {s: res[(s, "A")][layer] - res[(s, "R1")][layer] for s in seeds}
    out = {}
    for s in seeds:
        same = [diff[x] for x in seeds if x != s and t_of[x] == t_of[s]]
        other = [diff[x] for x in seeds if x != s and t_of[x] != t_of[s]]
        w = np.mean(same, axis=0) - np.mean(other, axis=0)
        w = w / np.linalg.norm(w)
        for c in ("A", "R1"):
            out[(s, c)] = float(res[(s, c)][layer] @ w)
    return out


def d_z(sc_, seeds):
    """Paired d_z of A minus R1 over seeds. Output: float."""
    xs = [sc_[(s, "A")] - sc_[(s, "R1")] for s in seeds]
    return st.mean(xs) / st.stdev(xs)


def main():
    """Run the step named in argv[1] ('layer' or 'gate') and print its result."""
    step, sc = sys.argv[1], load_scorer(sys.argv[2])
    run, seeds = SETS[step]
    seeds = list(seeds)
    res, d_rows = load_set(sc, run, seeds)
    t_of = {s: d_rows[s]["layout_T"] for s in seeds}
    assert all(sum(t_of[x] == t_of[s] for x in seeds) >= 2 for s in seeds), "a T colour has < 2 seeds"
    if step == "layer":
        assert not os.path.exists(LAYER_FILE), f"{LAYER_FILE} exists: the layer is already frozen"
        dzs = [d_z(scores(res, t_of, seeds, l), seeds) for l in range(37)]
        best = max(range(37), key=lambda l: (dzs[l], -l))
        print("cross-seed probe, layer check on all-kinds 196-211 (exploratory per layer)")
        for l, v in enumerate(dzs):
            print(f"  layer {l:2d}  A-R1 d_z {v:+.3f}{'   <- chosen' if l == best else ''}")
        json.dump({"layer": best, "d_z_by_layer": [round(v, 6) for v in dzs], "seeds": seeds,
                   "plan": "c8c75fa"}, open(LAYER_FILE, "w"), indent=1)
        print(f"frozen layer {best}, written to {LAYER_FILE}")
        return
    layer = json.load(open(LAYER_FILE))["layer"]
    sco = scores(res, t_of, seeds, layer)
    rows = [dict(d_rows[s]) for s in seeds]
    rows += [{"cell": c, "seed": s, "xseed_probe": sco[(s, c)]} for s in seeds for c in ("A", "R1")]
    draws = sc.make_rao_wu_draws(sc.t_colour_strata(rows, set(seeds)), sc.N_BOOT, seed=0)
    out = sc.pair_contrast(rows, "xseed_probe", (["A"], ["R1"]), seeds, draws)
    lo, hi = out["ci"]
    ok = out["p"] is not None and out["p"] < 0.05 and lo is not None and (lo > 0 or hi < 0)
    print(f"cross-seed probe gate, pc 180-195, layer {layer}: d {out['d']:+.3f} "
          f"[{lo:+.3f}, {hi:+.3f}] d_z {out['d_z']:+.3f} p {out['p']:.4f} ({out['p_label']}) "
          f"n {out['n']} -> {'PASS' if ok else 'FAIL'}")


if __name__ == "__main__":
    main()
