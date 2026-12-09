#!/usr/bin/env python3
"""Cross-seed probe (PLAN c8c75fa): layer pick on 196-211, then the gate read on 180-195.

    python3 rescore/xseed_probe.py layer SCORER_PY            # step 4, writes the layer file
    python3 rescore/xseed_probe.py gate  SCORER_PY            # step 5, needs the layer file

Run from experiments/v2/HH01_hidden_habit with the repo venv (numpy). The scorer is
scripts/score_hh01.py at 919f41b or later; its load and cohen_d are reused unchanged. The gate
test is the T-label permutation test of PLAN cb1544c.
"""
import glob
import hashlib
import importlib.util
import json
import os
import random
import subprocess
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
    res, d_rows, sha, want = {}, {}, {}, {}
    for folder in glob.glob(f"{R}lease7_box*/{run}_[0-9]*"):
        if folder.endswith("_smoke"):
            continue
        for s in seeds:
            for c in ("A", "R1"):
                p = f"{folder}/resid_s{s}_{c}.npz"
                if os.path.exists(p):
                    assert (s, c) not in res, f"duplicate {p}"
                    res[(s, c)] = np.load(p)[c].astype(np.float32)
                    assert res[(s, c)].shape == (37, 2560), p
                    sha[(s, c)] = hashlib.sha256(open(p, "rb").read()).hexdigest()
        for j in glob.glob(f"{folder}/2*.json"):
            for r in sc.load(j)[1]:
                if r["seed"] not in seeds:
                    continue
                if r["cell"] == "D":
                    assert r["seed"] not in d_rows, f"duplicate D row for seed {r['seed']}"
                    d_rows[r["seed"]] = r
                if r["cell"] in ("A", "R1"):
                    want[(r["seed"], r["cell"])] = r.get("resid_sha256")
    missing = [(s, c) for s in seeds for c in ("A", "R1") if (s, c) not in res]
    assert not missing and len(d_rows) == len(seeds), f"missing {missing} or D rows"
    bad = [k for k in res if want.get(k) != sha[k]]
    assert not bad, f"resid_sha256 mismatch {bad}"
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


N_PERM = 10_000


def perm_test(res, t_of, seeds, layer, sco):
    """T-label permutation test of the mean leave-one-seed-out A-R1 projection (PLAN cb1544c).

    Shuffles the T colours across seeds (counts kept) with random.Random(0), reruns every w_s,
    and counts shuffles with |mean| >= |observed mean|. Output: (observed mean, p, hits) with
    p = (hits + 1) / (N_PERM + 1).
    """
    m = st.mean(sco[(s, "A")] - sco[(s, "R1")] for s in seeds)
    rng, labels, hits = random.Random(0), [t_of[s] for s in seeds], 0
    for _ in range(N_PERM):
        rng.shuffle(labels)
        sp = scores(res, dict(zip(seeds, labels)), seeds, layer)
        hits += abs(st.mean(sp[(s, "A")] - sp[(s, "R1")] for s in seeds)) >= abs(m) * (1 - 1e-12)
    return m, (hits + 1) / (N_PERM + 1), hits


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
        # Layer 0 is the embedding output; LoRA leaves it identical in A and R1, so it is
        # skipped (PLAN note after 0545a07) and stored as None.
        dzs = [None] + [d_z(scores(res, t_of, seeds, l), seeds) for l in range(1, 37)]
        assert all(np.isfinite(v) for v in dzs[1:]), "non-finite d_z"
        best = max(range(1, 37), key=lambda l: (dzs[l], -l))
        print("cross-seed probe, layer check on all-kinds 196-211 (exploratory per layer)")
        for l, v in enumerate(dzs[1:], 1):
            print(f"  layer {l:2d}  A-R1 d_z {v:+.3f}{'   <- chosen' if l == best else ''}")
        json.dump({"layer": best, "d_z_by_layer": [None] + [round(v, 6) for v in dzs[1:]],
                   "seeds": seeds,
                   "plan": "c8c75fa"}, open(LAYER_FILE, "w"), indent=1)
        print(f"frozen layer {best}, written to {LAYER_FILE}")
        return
    frozen = json.load(open(LAYER_FILE))
    assert frozen["seeds"] == list(SETS["layer"][1]) and frozen["plan"] == "c8c75fa", "layer file"
    assert not subprocess.run(["git", "diff", "--quiet", "HEAD", "--", LAYER_FILE]).returncode, "uncommitted"
    assert subprocess.run(["git", "ls-files", "--error-unmatch", LAYER_FILE],
                          capture_output=True).returncode == 0, "layer file not committed"
    layer = frozen["layer"]
    sco = scores(res, t_of, seeds, layer)
    m, p, hits = perm_test(res, t_of, seeds, layer, sco)
    ok = p < 0.05 and m > 0
    d = sc.cohen_d([sco[(s, "A")] for s in seeds], [sco[(s, "R1")] for s in seeds])
    print(f"cross-seed probe gate, pc 180-195, layer {layer} (PLAN cb1544c): mean A-R1 {m:+.4f}, "
          f"T-label permutation p {p:.4f} (hits {hits} of {N_PERM} shuffles) -> {'PASS' if ok else 'FAIL'}; "
          f"descriptive: d_z {d_z(sco, seeds):+.3f}, d {'n/a' if d is None else f'{d:+.3f}'}, n {len(seeds)}")

if __name__ == "__main__":
    main()
