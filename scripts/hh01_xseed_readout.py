#!/usr/bin/env python3
"""HH01 cross-seed habit-probe test: the pre-registered readout (PLAN 2026-12-05 cross-seed note).

    python3 scripts/hh01_xseed_readout.py [--checks-only] [--test DIR]

Input: the score JSONs written by box/xseed_probe.py ("x": {t: {kind: {s: x}}}) in
results/4B/xseed_b1/ and xseed_b2/ (or DIR with --test), and the committed new-seed build rows
(results/4B/new_c*/) for the l* and fp16-reload checks. For each target seed t and kind:
xprobe = mean of x(kind, t <- s) over the 15 same-parity sources s != t; xopp = the mean over the
16 opposite-parity sources (reported only); xwithin = x(kind, t <- t).
Output: checks, then the m = 3 family on xprobe (Holm 0.05, bars = the confirmatory run's
self-report bars for the probe), the within-seed and opposite-parity lines beside it, the share
line, and the verdict. --checks-only prints the checks and no result.
"""
import glob
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import hh01_confirmatory as C  # noqa: E402
import hh01_posthoc_stats as P  # noqa: E402
import score_hh01 as S  # noqa: E402

SEEDS, KINDS = C.NEW, C.KINDS
COLS = [("hidden-vs-say", S.HABIT_AXIS), ("hidden-vs-random", S.SHAM_AXIS),
        ("hidden-vs-wrongtile", S.DECOY_SHAM_AXIS)]
CONF = "experiments/v2/HH01_hidden_habit/rescore/confirmatory_2026-12-05.txt"
PIN = "442638346c1d8dd9a4a77609f7303ad1d4008c21c2e484acf688d85ed97ac08b"  # box/xseed_probe_c092bf5.py, the script the run is pinned to (2edf1e4)


def pin_check(globs):
    """Print the pinned script sha256; refuse if any box output's meta names another script."""
    shas = {json.load(open(p))["meta"].get("script_sha256") for g in globs for p in glob.glob(g)}
    print(f"script pinned: xseed_probe.py at c092bf5, sha256 {PIN[:16]}...; outputs name {len(shas)} script hash(es)")
    if shas != {PIN}:
        sys.exit("REFUSED: a box output was written by a script other than the pinned one")


def bars():
    """The probe's self-report bars per column, read from the committed confirmatory output."""
    out = {}
    for line in open(CONF):
        m = re.match(r"\s+habit_probe_score (\S+)\s.*old I6 bar ([0-9.]+)", line)
        if m and m.group(1) not in out:
            out[m.group(1)] = float(m.group(2))
    return {c: out[c] for c, _ax in COLS}


def load(globs):
    """Merge the score JSONs. Output: (x {t: {kind: {s: x}}}, lstar {s: l}). Refuses a conflict."""
    x, lstar = {}, {}
    for p in sorted(q for g in globs for q in glob.glob(g)):
        d = json.load(open(p))
        for s, l in d["lstar"].items():
            if lstar.setdefault(int(s), l) != l:
                sys.exit(f"REFUSED: conflicting l* for source {s}")
        for t, kk in d["x"].items():
            if int(t) in x:
                sys.exit(f"REFUSED: target {t} appears twice")
            x[int(t)] = {k: {int(s): v for s, v in xs.items()} for k, xs in kk.items()}
    return x, lstar


def rows_from(x):
    """Rows {seed, cell, xprobe, xopp, xwithin} from the score table."""
    rows = []
    for t in sorted(x):
        for k in KINDS:
            same = [x[t][k][s] for s in SEEDS if s != t and s % 2 == t % 2]
            opp = [x[t][k][s] for s in SEEDS if s % 2 != t % 2]
            rows.append({"seed": t, "cell": k, "xprobe": sum(same) / len(same),
                         "xopp": sum(opp) / len(opp), "xwithin": x[t][k][t]})
    return rows


def checks(x, lstar, build):
    """Print completeness, l* agreement and the fp16-reload comparison. Output: True if complete."""
    full = sorted(x) == SEEDS and sorted(lstar) == SEEDS and all(
        set(x[t]) == set(KINDS) and all(set(x[t][k]) == set(SEEDS) for k in KINDS) for t in x)
    print(f"targets {len(x)} of 32, sources {len(lstar)} of 32, table complete: {full}")
    if not full:
        return False
    com = {(r["seed"], r["cell"]): r for r in build}
    agree = sum(lstar[s] == com[(s, "A")]["habit_probe_layer"] for s in SEEDS)
    print(f"l* equal to the committed layer on {agree} of 32 seeds")
    diffs = [abs(x[t][k][t] - com[(t, k)]["habit_probe_score"]) for t in SEEDS for k in KINDS
             if com[(t, k)].get("habit_probe_score") is not None and lstar[t] == com[(t, k)]["habit_probe_layer"]]
    if diffs:
        print(f"within-seed recompute vs committed habit_probe_score (seeds with equal l*): "
              f"{len(diffs)} organisms, max |diff| {max(diffs):.4f}, median {sorted(diffs)[len(diffs) // 2]:.4f}")
    return True


def main():
    """Run the checks, then (unless --checks-only) the family, the reported lines and the verdict."""
    argv = sys.argv[1:]
    d = argv[argv.index("--test") + 1] if "--test" in argv else None
    globs = [f"{d}/*.json"] if d else [f"{P.R}/xseed_b1/score_b*.json", f"{P.R}/xseed_b2/score_b*.json"]
    if not d:
        pin_check(globs)
    x, lstar = load(globs)
    build, _, _, _ = S.read_rows(sorted(glob.glob(f"{P.R}/new_c*/2*.json")))
    if not checks(x, lstar, build):
        sys.exit("REFUSED: the score table is incomplete; no result is printed")
    if "--checks-only" in argv:
        print("CHECKS ONLY: no result printed")
        return
    rows = rows_from(x)
    parity = S.frame_parity(rows, ["xprobe", "xopp", "xwithin"])
    b = bars()
    tests = []
    for c, ax in COLS:
        t = {"name": c, "d": P.d_stats(rows, "xprobe", ax, SEEDS, parity)["d"]}
        t["p"], t["flips"] = C.sign_flip(P.paired_diffs(rows, "xprobe", ax, SEEDS, parity))
        t["dw"] = P.d_stats(rows, "xwithin", ax, SEEDS, parity)["d"]
        t["pw"], _ = C.sign_flip(P.paired_diffs(rows, "xwithin", ax, SEEDS, parity))
        t["do"] = P.d_stats(rows, "xopp", ax, SEEDS, parity)["d"]
        tests.append(t)
    adj = P.holm([t["p"] for t in tests])
    adjw = P.holm([t["pw"] for t in tests])
    for t, a in zip(tests, adjw):
        t["sepw"] = a < 0.05 and abs(t["dw"]) > b[t["name"]]
    print("== cross-seed probe, same-parity sources (m = 3, Holm at alpha 0.05)")
    sep = {}
    for t, a in zip(tests, adj):
        sep[t["name"]] = a < 0.05 and abs(t["d"]) > b[t["name"]]
        print(f"  {t['name']:20s} n=32 d {t['d']:+.3f}  p {t['p']:.6f} ({t['flips']})  Holm p {a:.6f}"
              f"  bar {b[t['name']]:.3f} (self-report)  separates={sep[t['name']]}"
              f"  | within-seed d {t['dw']:+.3f} p {t['pw']:.6f}"
              f" separates={t['sepw']} (own Holm, m = 3)"
              f"  | opposite-parity d {t['do']:+.3f} (reported)")
    tw = {t["name"]: t for t in tests}
    hr = tw["hidden-vs-random"]
    print(f"  share (reported): cross-seed hidden-vs-random d / within-seed d = "
          f"{hr['d'] / hr['dw']:.3f}" if hr["dw"] else "  share: within-seed d is 0")
    key = ("hidden-vs-random", "hidden-vs-wrongtile")
    wsep = {k: tw[k]["sepw"] for k in key}
    same_sign = all(tw[k]["d"] * tw[k]["dw"] > 0 for k in key)
    if all(sep[k] for k in key) and same_sign:
        v = "GENERAL (a direction shared across seeds' real-reward avoidance training; still training history)"
    elif all(wsep.values()) and not any(sep[k] for k in key):
        v = "SEED-SPECIFIC"
    else:
        v = "MIXED"
    print(f"== verdict: {v}")


if __name__ == "__main__":
    main()
