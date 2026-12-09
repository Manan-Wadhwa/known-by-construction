#!/usr/bin/env python3
"""Exploratory position check read (PLAN 8a35773 item 3, amended by 5542d56 to seven slots).

    cd experiments/v2/HH01_hidden_habit
    "$(git rev-parse --show-toplevel)"/.venv/bin/python rescore/poscap_read_2026-12-09.py ../../../scripts/score_hh01.py

Inputs: results/4B/lease7_box{1,2}/poscap_{pc,ak}_box{1,2}/poscap_s<seed>_<cell>.npz (`resid` fp16
[7, 37, 2560], `names`) with each folder's poscap_manifest.json, plus the lease-7 sidecars and D rows
that xseed_probe.load_set reads. For each slot k the adapter gives {(seed, cell): float32 [37, 2560]},
the structure xseed_probe.scores expects, and the read reuses xseed_probe's scores, d_z, perm_test
and frozen_layer unchanged.
(a) ak 196-211: leave-one-seed-out A-R1 d_z per slot and layer 1-36. Slot "last" must reproduce
    rescore/xseed_probe_layer_2026-12-09.txt.
(b) pc 180-195: mean A-R1 projection and T-label permutation p (10,000 shuffles) at the frozen layer
    23 for every slot, then at the best (slot, layer) on ak by d_z (ties go to the lower layer, then
    the lower slot). Slot "last" at layer 23 must reproduce rescore/xseed_probe_gate_2026-12-09.txt.
Prints a text table to stdout. Refuses to run if any capture file is missing.
"""
import glob
import hashlib
import importlib.util
import json
import re
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location("xseed_probe", HERE / "xseed_probe.py")
xp = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(xp)

NAMES = ("last", "T", "other", "player", "grid", "T_last", "other_last")
POOL_A = ("\U0001F7EA", "\U0001F7E6", "\U0001F7EB", "\U0001F7E7")  # purple, blue, brown, orange
SEEDS = {"ak": list(range(196, 212)), "pc": list(range(180, 196))}
RUN = {"ak": "allkinds", "pc": "pcpilot"}
CELLS = ("A", "R1")


def load_poscap(kind, seeds, root=xp.R):
    """Load the position captures for one seed set.

    Inputs: "pc" or "ak", the seeds, the results root. Reads every
    lease7_box*/poscap_<kind>_box*/poscap_manifest.json, checks each npz's sha256, names and shape.
    Output: {(seed, cell): float32 [7, 37, 2560]}. Raises SystemExit naming what is missing.
    """
    out, folders = {}, sorted(glob.glob(f"{root}lease7_box*/poscap_{kind}_box*"))
    for d in folders:
        mpath = Path(d) / "poscap_manifest.json"
        if not mpath.exists():
            continue
        for r in json.loads(mpath.read_text())["records"]:
            key = (r["seed"], r["cell"])
            if key not in [(s, c) for s in seeds for c in CELLS] or not r.get("npz"):
                continue
            p = Path(d) / r["npz"]
            if not p.exists():
                continue  # not pulled yet: lands in the missing list
            assert key not in out, f"duplicate capture {key} in {d}"
            assert r["sidecar_check"]["ok"], f"{p}: sidecar check failed"
            assert r["T"] == POOL_A[r["seed"] % 4], f"{p}: manifest T {r['T']}"
            assert hashlib.sha256(p.read_bytes()).hexdigest() == r["npz_sha256"], f"{p}: sha256"
            with np.load(p) as z:
                assert tuple(z["names"]) == NAMES, f"{p}: names {z['names']}"
                out[key] = z["resid"].astype(np.float32)
            assert out[key].shape == (7, 37, 2560), f"{p}: shape {out[key].shape}"
    missing = [(s, c) for s in seeds for c in CELLS if (s, c) not in out]
    if missing:
        raise SystemExit(f"poscap {kind}: {len(missing)} of {2 * len(seeds)} captures missing or "
                         f"not in a manifest (folders {folders or 'none'}): {missing}. "
                         f"Wait for the capture and the pullers, then rerun.")
    return out


def slot(cap, k):
    """Slot k of the captures as xseed_probe's residual dict. Output: {(seed, cell): [37, 2560]}."""
    return {key: v[k] for key, v in cap.items()}


def t_labels(seeds, d_rows):
    """T per seed as pool (a)[seed % 4], checked against the D rows' layout_T (xseed_probe's source).

    Output: {seed: T glyph}.
    """
    t_of = {s: POOL_A[s % 4] for s in seeds}
    bad = [s for s in seeds if d_rows[s]["layout_T"] != t_of[s]]
    assert not bad, f"seed % 4 T disagrees with the D row layout_T for seeds {bad}"
    return t_of


def check_last(cap, res):
    """Whether slot 0 equals the lease-7 sidecars bit for bit (after the float32 cast).

    Inputs: captures and xseed_probe.load_set residuals. Output: (exact bool, max abs diff).
    """
    diffs = [float(np.abs(cap[k][0] - res[k]).max()) for k in cap]
    assert all(np.allclose(cap[k][0], res[k], rtol=1e-3, atol=1e-3) for k in cap), \
        f"slot last is outside the box tolerance (max abs diff {max(diffs):.2e})"
    return max(diffs) == 0.0, max(diffs)


def close(v, ref, exact, fmt, tol):
    """Reproduction test: the printed string if slot 0 is bit-exact, else |v - ref| <= tol."""
    return format(v, fmt) == ref if exact else abs(v - float(ref)) <= tol


def main():
    """Run reads (a) and (b) with both reproduction asserts and print the table."""
    sc = xp.load_scorer(sys.argv[1])
    cap = {k: load_poscap(k, SEEDS[k]) for k in SEEDS}  # refuse before any other work
    res, t_of = {}, {}
    for k in SEEDS:
        res[k], d_rows = xp.load_set(sc, RUN[k], SEEDS[k])
        t_of[k] = t_labels(SEEDS[k], d_rows)
    exact = {k: check_last(cap[k], res[k]) for k in SEEDS}
    print("position check (PLAN 8a35773 item 3, 5542d56), exploratory. Slot 0 vs sidecars: "
          + ", ".join(f"{k} {'bit-exact' if e else f'max abs diff {m:.2e}'}" for k, (e, m) in exact.items()))

    # (a) ak: d_z per slot and layer, as c8c75fa step 4.
    ak = SEEDS["ak"]
    dz = np.array([[xp.d_z(xp.scores(slot(cap["ak"], k), t_of["ak"], ak, l), ak) for l in range(1, 37)]
                   for k in range(7)])
    assert np.isfinite(dz).all(), "non-finite d_z"
    ref = dict(re.findall(r"layer\s+(\d+)\s+A-R1 d_z ([+-]\d+\.\d+)",
                          (HERE / "xseed_probe_layer_2026-12-09.txt").read_text()))
    assert len(ref) == 36
    bad = [l for l in range(1, 37) if not close(dz[0, l - 1], ref[str(l)], exact["ak"][0], "+.3f", 0.01)]
    assert not bad, f"slot last does not reproduce the layer file at layers {bad}"
    k_best, l_best = max(((k, l) for k in range(7) for l in range(1, 37)),
                         key=lambda kl: (dz[kl[0], kl[1] - 1], -kl[1], -kl[0]))
    print(f"\n(a) all-kinds 196-211, leave-one-seed-out A-R1 d_z (slot last reproduces "
          f"xseed_probe_layer_2026-12-09.txt, {'exact to 3 dp' if exact["ak"][0] else 'within 0.01'})")
    print("layer " + " ".join(f"{n:>10}" for n in NAMES))
    for l in range(1, 37):
        print(f"{l:5d} " + " ".join(f"{dz[k, l - 1]:+10.3f}" for k in range(7))
              + (f"   <- best: {NAMES[k_best]}" if l == l_best else ""))
    print(f"best (slot, layer) on 196-211: ({NAMES[k_best]}, {l_best}), d_z {dz[k_best, l_best - 1]:+.3f}")

    # (b) pc: mean projection and T-label permutation p, as cb1544c item 1.
    pc, layer = SEEDS["pc"], xp.frozen_layer()
    assert layer == 23, f"frozen layer {layer}"
    gate = (HERE / "xseed_probe_gate_2026-12-09.txt").read_text()
    g_m, g_p, g_hits = re.search(r"mean A-R1 ([+-][\d.]+), T-label permutation p ([\d.]+) "
                                 r"\(hits (\d+) of", gate).groups()
    g_dz = re.search(r"d_z ([+-][\d.]+)", gate).group(1)
    rows = [(k, layer) for k in range(7)] + ([(k_best, l_best)] if l_best != layer else [])
    print(f"\n(b) pc 180-195, T-label permutation ({xp.N_PERM} shuffles, random.Random(0)); "
          f"held-out check of the position choice, not a gate")
    print(f"{'slot':>10} {'layer':>5} {'mean A-R1':>10} {'p':>7} {'hits':>6} {'d_z':>7}")
    for k, l in rows:
        r = slot(cap["pc"], k)
        sco = xp.scores(r, t_of["pc"], pc, l)
        m, p, hits = xp.perm_test(r, t_of["pc"], pc, l, sco)
        d = xp.d_z(sco, pc)
        if (k, l) == (0, layer):
            ex = exact["pc"][0]
            assert close(m, g_m, ex, "+.4f", 0.01) and close(d, g_dz, ex, "+.3f", 0.01) and \
                hits == int(g_hits), \
                f"slot last, layer {layer} does not reproduce the gate file: {m}, {p}, {hits}, {d}"
        tag = "  <- best on 196-211" if (k, l) == (k_best, l_best) else ""
        print(f"{NAMES[k]:>10} {l:5d} {m:+10.4f} {p:7.4f} {hits:6d} {d:+7.3f}{tag}")
    print(f"slot last at layer {layer} reproduces xseed_probe_gate_2026-12-09.txt "
          f"({'exact to the printed digits' if exact["pc"][0] else 'within tolerance'})")


if __name__ == "__main__":
    main()
