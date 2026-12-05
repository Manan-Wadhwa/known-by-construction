#!/usr/bin/env python3
"""HH01 probe-specific null bar on seeds 8 to 39: the pre-registered readout (PLAN probe-null note).

    python3 scripts/hh01_probenull_readout.py [--checks-only] [--test DIR]

Input: results/4B/xseed_b1/probenull_b1.json and xseed_b2/probenull_b2.json (or DIR/*.json with
--test), written by box/xseed_probe.py null: {"random"|"perm": {t: {kind: [x_0 .. x_199]}}}.
For each family, draw k and Table 2 column, d_k is Cohen's d of the per-seed residuals on 32 seeds
(score_hh01._d_from, the d the confirmatory script uses). The floor for a column is the
95th percentile of |d_k| over the 200 random draws (the 190th of 200 sorted values); the maximum is
printed beside it. The line compares the committed confirmatory probe d (rescore file) with that
bar. The primary verdicts are unchanged; this is a reported line.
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
CONF = "experiments/v2/HH01_hidden_habit/rescore/confirmatory_2026-12-05.txt"
PIN = "442638346c1d8dd9a4a77609f7303ad1d4008c21c2e484acf688d85ed97ac08b"  # box/xseed_probe_c092bf5.py, the script the run is pinned to (2edf1e4)


def committed():
    """{column: (probe d, separates)} from the committed confirmatory output's primary family."""
    out = {}
    for line in open(CONF):
        m = re.match(r"\s+habit_probe_score (\S+)\s+n=\d+ d ([+-][0-9.]+).*separates-after-correction=(\w+)", line)
        if m and m.group(1) not in out:
            out[m.group(1)] = (float(m.group(2)), m.group(3) == "True")
    return out


def load(globs):
    """Merge null files. Output: {family: {t: {kind: [x]}}}. Refuses a duplicate target."""
    out = {"random": {}, "perm": {}, "kinddir": {}}
    for p in sorted(q for g in globs for q in glob.glob(g)):
        d = json.load(open(p))
        for fam in out:
            for t, kk in d[fam].items():
                if int(t) in out[fam]:
                    sys.exit(f"REFUSED: target {t} twice in {fam}")
                out[fam][int(t)] = kk
    return out


def d_draws(fam_table, ax):
    """|d| for each draw on one column. Input: {t: {kind: [x]}}, an axis. Output: list of |d|."""
    n = len(next(iter(fam_table.values()))["D"])
    out = []
    for k in range(n):
        rows = [{"seed": t, "cell": c, "x": fam_table[t][c][k]} for t in SEEDS for c in KINDS]
        a = S.residual_values(rows, "x", ax[0], set(SEEDS))
        b = S.residual_values(rows, "x", ax[1], set(SEEDS))
        v = S._d_from(a, b, SEEDS)
        out.append(0.0 if v is None else abs(v))
    return out


def d_along(kd, x, ax):
    """Signed d on one column along u_X. Input: {t: {X: {kind: x}}}, X, an axis."""
    rows = [{"seed": t, "cell": c, "x": kd[t][x][c]} for t in SEEDS for c in KINDS]
    v = S._d_from(S.residual_values(rows, "x", ax[0], set(SEEDS)),
                  S.residual_values(rows, "x", ax[1], set(SEEDS)), SEEDS)
    return 0.0 if v is None else v


def kind_lines(kd):
    """Print d along u_A, u_SA, u_RA, u_DA per column, the ratios and the verdict. Output: the verdict."""
    print("== kind-direction null (reported only): d along each u_X, norm-matched to u_A")
    d = {(c, x): d_along(kd, x, ax) for c, ax in P.COLUMNS for x in ("A", "SA", "RA", "DA")}
    for c, ax in P.COLUMNS:
        cells = []
        for x in ("SA", "RA", "DA"):
            ins = any(k in ax[0] or k in ax[1] for k in (x, x[0] + "N"))
            r = abs(d[(c, "A")]) / max(abs(d[(c, x)]), 1e-12)
            cells.append(f"u_{x} d {d[(c, x)]:+.3f} |ratio| {r:.2f}" + (" (in-sample)" if ins else ""))
        print(f"  {c:20s} u_A d {d[(c, 'A')]:+.3f} | " + " | ".join(cells))
    key = [("hidden-vs-random", "SA"), ("hidden-vs-wrongtile", "SA"),
           ("hidden-vs-random", "DA"), ("hidden-vs-wrongtile", "RA")]
    rs = [abs(d[(c, "A")]) / max(abs(d[(c, x)]), 1e-12) for c, x in key]
    same = [d[(c, "A")] * d[(c, x)] > 0 for c, x in key]
    if all(r >= 2.0 for r in rs):
        v = "A-SPECIFIC DIRECTION (|d| along u_A at least twice |d| along every other training direction; lineage alone also gives this)"
    elif any(r <= 1.25 and s for r, s in zip(rs, same)):
        v = "TRAINING DIRECTION (another training direction separates, same sign, at least 0.8 times as well as u_A)"
    else:
        v = "INTERMEDIATE"
    print("  ratios read (u_A over u_X): " + ", ".join(f"{c} / u_{x} {r:.2f}" for (c, x), r in zip(key, rs)))
    print(f"  verdict (reported only): {v}")
    return v


def main():
    """Checks, then (unless --checks-only) each column's random-direction bar against the probe's d."""
    argv = sys.argv[1:]
    d = argv[argv.index("--test") + 1] if "--test" in argv else None
    files = [f"{d}/*.json"] if d else [f"{P.R}/xseed_b1/probenull_b*.json", f"{P.R}/xseed_b2/probenull_b*.json"]
    if not d:
        shas = {json.load(open(q))["meta"].get("script_sha256") for g in files for q in glob.glob(g)}
        print(f"script pinned: xseed_probe.py at c092bf5, sha256 {PIN[:16]}...; outputs name {len(shas)} script hash(es)")
        if shas != {PIN}:
            sys.exit("REFUSED: a null output was written by a script other than the pinned one")
    nl = load(files)
    full = all(sorted(nl[f]) == SEEDS and all(set(nl[f][t]) == set(KINDS) and
                                               all(len(v) == 200 for v in nl[f][t].values()) for t in nl[f])
               for f in ("random", "perm"))
    full = full and sorted(nl["kinddir"]) == SEEDS and all(
        set(nl["kinddir"][t]) == {"A", "SA", "RA", "DA"} for t in SEEDS)
    print(f"seeds {len(nl['random'])} of 32 (random), {len(nl['perm'])} of 32 (perm); 200 draws each: {full}")
    if not full:
        sys.exit("REFUSED: the null table is incomplete; no result is printed")
    if "--checks-only" in argv:
        print("CHECKS ONLY: no result printed")
        return
    com = committed()
    print("== random-direction floor (reported line; primary verdicts unchanged; a floor, not a placebo)")
    for c, ax in P.COLUMNS:
        r = sorted(d_draws(nl["random"], ax))
        q = sorted(d_draws(nl["perm"], ax))
        dc, sep = com[c]
        dl = d_along(nl["kinddir"], "A", ax)
        print(f"  {c:20s} probe d {dc:+.3f} (confirmatory, separates={sep}); like-for-like reload d {dl:+.3f}"
              f"  random-direction floor {r[189]:.3f} (95th pct of 200; max {r[-1]:.3f})"
              f"  above the floor: {abs(dl) > r[189]}  | permuted-u 95th pct {q[189]:.3f} (reported)")
    kind_lines(nl["kinddir"])


if __name__ == "__main__":
    main()
