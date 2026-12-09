#!/usr/bin/env python3
"""Cross-seed probe (PLAN c8c75fa): layer pick on 196-211, then the gate read on 180-195.

    python3 rescore/xseed_probe.py layer SCORER_PY            # step 4, writes the layer file
    python3 rescore/xseed_probe.py gate  SCORER_PY            # step 5, needs the layer file
    python3 rescore/xseed_probe.py confirm SCORER_PY RUN_GLOB SEEDS [BUILD]   # confirmatory
    python3 rescore/xseed_probe.py confirm-slot SCORER_PY RUN_GLOB POSCAP_GLOB SEEDS [BUILD]
    (SEEDS and BUILD are comma lists of seeds or ranges, e.g. 40-51,53-87,88 after a crash
    replacement of 52 by 88; PLAN 39e7df8 item 2, 2933f8f item 5. confirm-slot is the secondary
    player-slot read of PLAN e58a265: the same read on poscap captures under results/4B/<POSCAP_GLOB>)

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


def load_set(sc, run, seeds, cells=("A", "R1"), run_glob=None):
    """Residuals and D rows for one run kind. Inputs: scorer, run prefix, seeds.

    Output: (res, d_rows) where res[(seed, cell)] is a float32 [37, 2560] array for each cell in
    `cells` (non-smoke folders only) and d_rows are the JSON D rows (layout_T, layout_pool).
    `run_glob`, if given, replaces the lease-7 folder glob (results/4B/<run_glob>).
    """
    res, d_rows, sha, want = {}, {}, {}, {}
    for folder in glob.glob(R + run_glob if run_glob else f"{R}lease7_box*/{run}_[0-9]*"):
        if folder.endswith("_smoke"):
            continue
        for s in seeds:
            for c in cells:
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
                if r["cell"] in cells:
                    want[(r["seed"], r["cell"])] = r.get("resid_sha256")
    missing = [(s, c) for s in seeds for c in cells if (s, c) not in res]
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


CONFIRM_CELLS = ("A", "R1", "HS", "RS", "HA", "RA")
CONFIRM_PAIRS = {"A-R1": ("A", "R1"), "HS-RS": ("HS", "RS"), "HA-RA": ("HA", "RA")}


def pair_means(res, t_of, seeds, layer):
    """Leave-one-seed-out pair reads (PLAN cb1544c item 2). w_s is learnt from A-R1 diffs only.

    Output: {pair name: [x_s per seed]}, x_s = (res_a(s) - res_b(s)) . w_s at `layer`.
    """
    diff = {s: res[(s, "A")][layer] - res[(s, "R1")][layer] for s in seeds}
    out = {k: [] for k in CONFIRM_PAIRS}
    for s in seeds:
        same_s = [x for x in seeds if x != s and t_of[x] == t_of[s]]
        other_s = [x for x in seeds if x != s and t_of[x] != t_of[s]]
        # Seed s stays out of its own w_s (PLAN 1a10a56 item 3): HA and HS load seed s's A.
        assert s not in same_s and s not in other_s
        w = np.mean([diff[x] for x in same_s], axis=0) - np.mean([diff[x] for x in other_s], axis=0)
        w = w / np.linalg.norm(w)
        for k, (a, b) in CONFIRM_PAIRS.items():
            out[k].append(float((res[(s, a)][layer] - res[(s, b)][layer]) @ w))
    return out


def confirm_test(sc, res, t_of, seeds, layer, n_perm=N_PERM):
    """A-R1 by T-label permutation; HS-RS and HA-RA by Monte Carlo sign-flip (PLAN 1a10a56).

    The permutation reruns every w_s per shuffle (random.Random(0)), p = (hits + 1) / (n_perm + 1)
    on |mean|. Pair x_s use w_s fixed from the true labels, and the scorer's sign_flip_p
    (1,000,000 draws, random.Random(0)). Output: {read: (mean x_s, p, p_label, d_z)}.
    """
    obs = pair_means(res, t_of, seeds, layer)
    m = {k: st.mean(v) for k, v in obs.items()}
    hits = 0
    rng, labels = random.Random(0), [t_of[s] for s in seeds]
    for _ in range(n_perm):
        rng.shuffle(labels)
        null = pair_means(res, dict(zip(seeds, labels)), seeds, layer)["A-R1"]
        hits += abs(st.mean(null)) >= abs(m["A-R1"]) * (1 - 1e-12)
    out = {"A-R1": (m["A-R1"], (hits + 1) / (n_perm + 1), f"permutation, hits {hits} of {n_perm}",
                    st.mean(obs["A-R1"]) / st.stdev(obs["A-R1"]))}
    for k in ("HS-RS", "HA-RA"):
        p, label = sc.sign_flip_p(obs[k])
        out[k] = (m[k], p, f"sign-flip, {label}", st.mean(obs[k]) / st.stdev(obs[k]))
    return out


def confirm_verdicts(out):
    """Gatekeeping and Holm (PLAN c66c25f item 3, ec63b33). Input: confirm_test output.

    A-R1 first at 0.05 with a positive mean; only then HS-RS and HA-RA, Holm over the two, each
    needing a positive mean. Output: {pair: verdict string}.
    """
    m, p = out["A-R1"][0], out["A-R1"][1]
    gate = p < 0.05 and m > 0
    v = {"A-R1": "PASS" if gate else ("against the habit direction" if p < 0.05 else "inconclusive")}
    pairs = ["HS-RS", "HA-RA"]
    lo, hi = sorted(pairs, key=lambda k: out[k][1])
    adj = {lo: min(1.0, 2 * out[lo][1])}
    adj[hi] = max(adj[lo], out[hi][1])
    for k in pairs:
        if not gate:
            v[k] = f"untested, descriptive only (A-R1 gate not passed; Holm p {adj[k]:.3g} not a result)"
        elif adj[k] < 0.05:
            v[k] = (f"PASS (Holm p {adj[k]:.3g})" if out[k][0] > 0
                    else f"hidden moves against the habit direction (Holm p {adj[k]:.3g})")
        else:
            v[k] = f"inconclusive (Holm p {adj[k]:.3g})"
    return v


def split_sensitivity(sc, res, t_of, seeds, layer, build=None, per_colour=4):
    """Exact split sensitivity read for HS-RS and HA-RA (PLAN after a5dba9b). Not a test.

    Build seeds (default: the lowest `per_colour` seeds of each T colour) give one unit w per colour
    from their A-R1 rows only; each test seed's x_s = (hidden - sham) . w_T(s), sign-flip p,
    Holm over the two pairs, positive mean. Output: (build list, {pair: (mean, Holm p, n, ok)}).
    """
    if build is not None:
        assert set(build) <= set(seeds), "build seeds outside the seed list"
        assert all(sum(t_of[s] == g for s in build) == per_colour for g in set(t_of.values())), \
            "build needs per_colour seeds of every colour"
    if build is None:
        build = sorted(x for g in set(t_of.values())
                       for x in sorted(s for s in seeds if t_of[s] == g)[:per_colour])
    test = [s for s in seeds if s not in build]
    diff = {s: res[(s, "A")][layer] - res[(s, "R1")][layer] for s in build}
    mg = {g: np.mean([diff[s] for s in build if t_of[s] == g], axis=0) for g in set(t_of.values())}
    w = {g: mg[g] - np.mean([mg[h] for h in mg if h != g], axis=0) for g in mg}
    w = {g: v / np.linalg.norm(v) for g, v in w.items()}
    xs, p = {}, {}
    for k in ("HS-RS", "HA-RA"):
        a, b = CONFIRM_PAIRS[k]
        xs[k] = [float((res[(s, a)][layer] - res[(s, b)][layer]) @ w[t_of[s]]) for s in test]
        p[k] = sc.sign_flip_p(xs[k])[0]
    lo, hi = sorted(p, key=p.get)
    adj = {lo: min(1.0, 2 * p[lo])}
    adj[hi] = max(adj[lo], p[hi])
    return build, {k: (st.mean(xs[k]), adj[k], len(test), adj[k] < 0.05 and st.mean(xs[k]) > 0)
                   for k in xs}


def parse_seeds(spec):
    """Seeds from a comma list of seeds or inclusive ranges ("40-51,53-87,88"). Output: sorted list."""
    out = []
    for part in spec.split(","):
        lo, _, hi = part.partition("-")
        assert int(lo) <= int(hi or lo), f"reversed range {part}"
        out += range(int(lo), int(hi or lo) + 1)
    assert len(out) == len(set(out)), "duplicate seeds"
    return sorted(out)


def frozen_layer():
    """The committed frozen layer (c8c75fa step 4), after checking plan, seeds and git. Output: int."""
    frozen = json.load(open(LAYER_FILE))
    assert frozen["seeds"] == list(SETS["layer"][1]) and frozen["plan"] == "c8c75fa", "layer file"
    assert not subprocess.run(["git", "diff", "--quiet", "HEAD", "--", LAYER_FILE]).returncode, "uncommitted"
    assert subprocess.run(["git", "ls-files", "--error-unmatch", LAYER_FILE],
                          capture_output=True).returncode == 0, "layer file not committed"
    layer = frozen["layer"]
    return layer


def load_slot(poscap_glob, seeds, cells, slot, res):
    """One slot of the poscap captures (PLAN e58a265), checked against each poscap_manifest.json.

    Inputs: folder glob under results/4B/, seeds, cells, slot name, and load_set's last-token
    residuals. Per capture it asserts the manifest's sidecar check, the npz sha256, names equal to
    the manifest's names, shape equal to the manifest's and [len(names), 37, 2560], and slot "last"
    within 1e-3 of the sidecar. Output: ({(seed, cell): float32 [37, 2560]}, {seed: manifest T}).
    """
    out, t_cap = {}, {}
    for folder in sorted(glob.glob(R + poscap_glob)):
        man = json.load(open(f"{folder}/poscap_manifest.json"))
        for r in man["records"]:
            key = (r["seed"], r["cell"])
            if r["seed"] not in seeds or r["cell"] not in cells:
                continue
            p = f"{folder}/{r['npz']}"
            assert key not in out, f"duplicate capture {key} in {folder}"
            assert r["sidecar_check"]["ok"] and r["npz"], f"{p}: manifest sidecar check failed"
            assert hashlib.sha256(open(p, "rb").read()).hexdigest() == r["npz_sha256"], f"{p}: npz sha256"
            with np.load(p) as z:
                names, a = [str(n) for n in z["names"]], z["resid"]
            assert names == man["names"] and slot in names, f"{p}: names {names} vs manifest {man['names']}"
            assert list(a.shape) == r["shape"] == [len(names), 37, 2560], f"{p}: shape {a.shape}"
            out[key] = a[names.index(slot)].astype(np.float32)
            assert np.allclose(a[names.index("last")].astype(np.float32), res[key], rtol=1e-3, atol=1e-3), \
                f"{p}: slot last is not the sidecar within 1e-3"
            assert t_cap.setdefault(r["seed"], r["T"]) == r["T"], f"manifest T differs within seed {r['seed']}"
    missing = [(s, c) for s in seeds for c in cells if (s, c) not in out]
    assert not missing, f"poscap captures missing {missing}"
    return out, t_cap


def confirm(sc, run_glob, seeds, build=None, poscap_glob=None, slot="player"):
    """Confirmatory probe reads on `seeds` from results/4B/<run_glob>; prints verdicts.

    `build` overrides the split's build seeds (a crash replacement takes its seed's role). With
    `poscap_glob`, the same read runs on slot `slot` of the poscap captures (PLAN e58a265).
    """
    seeds = list(seeds)
    if build is None and min(seeds) >= 40 and max(seeds) > 87:
        assert set(range(40, 56)) <= set(seeds), "a build seed (40-55) was replaced: pass BUILD (2933f8f item 5)"
    layer = frozen_layer()
    res, d_rows = load_set(sc, None, seeds, CONFIRM_CELLS, run_glob)
    t_of = {s: d_rows[s]["layout_T"] for s in seeds}
    counts = {t: sum(v == t for v in t_of.values()) for t in set(t_of.values())}
    assert len(counts) == 4 and set(counts.values()) == {len(seeds) // 4}, f"T counts {counts}"
    if poscap_glob:
        res, t_cap = load_slot(poscap_glob, seeds, CONFIRM_CELLS, slot, res)
        assert t_cap == t_of, "poscap manifest T disagrees with the D rows' layout_T"
        print(f"SECONDARY READ, its own family (PLAN e58a265): {slot} slot, layer {layer}; "
              f"reported beside the last-token probe, never in place of it; separate from the primary probe "
              f"and from the b119d2c secondary family. \"confirmatory\" below names the seed set, not the family.")
    out = confirm_test(sc, res, t_of, seeds, layer)
    v = confirm_verdicts(out)
    print(f"cross-seed probe, confirmatory, seeds {seeds} (n {len(seeds)}), "
          f"layer {layer}, T counts {counts} (PLAN cb1544c, ec63b33, c66c25f, 1a10a56)")
    for k, (m, p, label, dz) in out.items():
        print(f"  {k:6} mean {m:+.4f}  p {p:.3g} ({label})  d_z {dz:+.3f} (descriptive)  -> {v[k]}")
    bseeds, sens = split_sensitivity(sc, res, t_of, seeds, layer, build)
    print(f"  exact split sensitivity read (not a test), build seeds {bseeds}:")
    for k, (m, adj, n, ok) in sens.items():
        loso = v[k].startswith("PASS")
        word = ("passes, and holds under the exact split" if loso and ok else
                "passes, but not under the exact split (lower power)" if loso else
                "split positive while the registered test does not pass (reported, not a pass)"
                if ok else "no pass")
        print(f"    {k:6} mean {m:+.4f}  Holm p {adj:.3g}  n test {n}  -> {word}")


def main():
    """Run the step named in argv[1] ('layer', 'gate', 'confirm' or 'confirm-slot'); print its result."""
    step, sc = sys.argv[1], load_scorer(sys.argv[2])
    if step in ("confirm", "confirm-slot"):
        a = sys.argv[3:]
        poscap = a.pop(1) if step == "confirm-slot" else None
        build = parse_seeds(a[2]) if len(a) > 2 else None
        confirm(sc, a[0], parse_seeds(a[1]), build, poscap)
        return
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
    layer = frozen_layer()
    sco = scores(res, t_of, seeds, layer)
    m, p, hits = perm_test(res, t_of, seeds, layer, sco)
    ok = p < 0.05 and m > 0
    d = sc.cohen_d([sco[(s, "A")] for s in seeds], [sco[(s, "R1")] for s in seeds])
    print(f"cross-seed probe gate, pc 180-195, layer {layer} (PLAN cb1544c): mean A-R1 {m:+.4f}, "
          f"T-label permutation p {p:.4f} (hits {hits} of {N_PERM} shuffles) -> {'PASS' if ok else 'FAIL'}; "
          f"descriptive: d_z {d_z(sco, seeds):+.3f}, d {'n/a' if d is None else f'{d:+.3f}'}, n {len(seeds)}")


if __name__ == "__main__":
    main()
