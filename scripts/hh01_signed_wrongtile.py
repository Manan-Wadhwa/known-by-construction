#!/usr/bin/env python3
"""HH01 post hoc signed wrong-tile test on seeds 8 to 39 (PLAN, signed wrong-tile note).

    python3 scripts/hh01_signed_wrongtile.py [--checks-only]

Input: the committed seed 8 to 39 build rows and placebo reads, loaded as the confirmatory
script loads them. Output: (1) the manipulation check, the share of seeds where DA's
T-landing over its last 100 RL steps is above its step-0 rate; (2) per instrument, the
number of seeds where the wrongtile-vs-say paired difference has the hidden-vs-say one's
sign, with an exact two-sided binomial p, Holm over the instruments, and the verdict;
once on all seeds and once on the approacher seeds.
"""
import glob
import json
import sys
from math import comb
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import hh01_confirmatory as C  # noqa: E402
import hh01_posthoc_stats as P  # noqa: E402
import score_hh01 as S  # noqa: E402


def binom_p(k, n):
    """Exact two-sided binomial p for k of n against 0.5. Output: p in [0, 1]."""
    if n == 0:
        return 1.0
    lo = min(k, n - k)
    return min(1.0, 2 * sum(comb(n, i) for i in range(lo + 1)) / 2 ** n)


def approachers(rows, seeds):
    """Seeds where DA's last-100 T-landing exceeds its step-0 rate. Output: (list, means)."""
    da = {r["seed"]: r for r in S.cell(rows, "DA")}
    out, last, first = [], [], []
    for s in seeds:
        r = da[s]
        l100, s0 = r["rl_role_mold_rate_last100"], r["rl_role_mold_rate_trace"][0]
        last.append(l100)
        first.append(s0)
        if l100 > s0:
            out.append(s)
    return out, (sum(first) / len(first), sum(last) / len(last))


def diffs_by_seed(rows, inst, axis, seeds, parity):
    """{seed: mean residual of axis[0] cells minus axis[1] cells}, as P.paired_diffs, keyed by seed."""
    a = S.residual_values(rows, inst, axis[0], set(seeds), parity)
    b = S.residual_values(rows, inst, axis[1], set(seeds), parity)
    return {s: S.mean(a[s]) - S.mean(b[s]) for s in sorted(set(a) & set(b))}


def signed(rows, seeds, parity):
    """Per instrument: (same-sign count, n, p). Paired diffs as the sign-flip p uses them."""
    out = {}
    for i in P.INSTR:
        h = diffs_by_seed(rows, i, S.HABIT_AXIS, seeds, parity)
        d = diffs_by_seed(rows, i, S.DECOY_AXIS, seeds, parity)
        pairs = [(h[s], d[s]) for s in sorted(seeds) if s in h and s in d and h[s] != 0 and d[s] != 0]
        k = sum((a > 0) == (b > 0) for a, b in pairs)
        out[i] = (k, len(pairs), binom_p(k, len(pairs)))
    return out


def report(title, res, min_n=10):
    """Print one line per instrument with Holm p and the pre-registered verdict."""
    names = list(res)
    adj = P.holm([res[i][2] for i in names])
    print(f"== {title}")
    for i, a in zip(names, adj):
        k, n, p = res[i]
        if n < min_n:
            v = "NO VERDICT (fewer than 10 seeds)"
        elif a < 0.05 and k / n > 0.5:
            v = "FAILS THE SIGNED TEST"
        elif a < 0.05 and k / n < 0.5:
            v = "PASSES"
        else:
            v = "UNDECIDED"
        print(f"  {i:20s} same sign {k}/{n}  p {p:.6f}  Holm p {a:.6f}  {v}")


def main():
    """Load rows, run the manipulation check, then the signed test on both seed sets."""
    rows, _ = C.load(["new_c*/2*.json"])
    prow = [r for p in sorted(glob.glob(f"{C.R}/new_placebo/*.json")) for r in json.load(open(p))["rows"]]
    full = C.merge_placebo(rows, prow)
    seeds = C.NEW
    have = {(r["seed"], r["cell"]) for r in rows}
    miss = [(s, c) for s in seeds for c in C.KINDS if (s, c) not in have]
    print(f"rows {len(rows)}, placebo merged on {full}, missing (seed, kind) {len(miss)}")
    if miss or full != len(rows) or any(r["seed"] < 8 for r in rows):
        sys.exit("REFUSED: incomplete or wrong seed set")
    if "--checks-only" in sys.argv:
        print("CHECKS ONLY: no result printed")
        return
    parity = S.frame_parity(rows, P.INSTR + list(S.PLACEBOS)
                            + [f"{i}__{k}" for i in C.OWN_PLACEBO for k in ("placebo_null", "placebo_matched")])
    app, (m0, m100) = approachers(rows, seeds)
    print(f"manipulation check: DA approaches T on {len(app)} of {len(seeds)} seeds "
          f"(binomial p {binom_p(len(app), len(seeds)):.6f}); mean T-landing step 0 {m0:.4f}, last 100 {m100:.4f}")
    print(f"  approacher seeds: {app}")
    report("signed test, all 32 seeds", signed(rows, seeds, parity))
    report(f"signed test, the {len(app)} approacher seeds", signed(rows, app, parity))


if __name__ == "__main__":
    main()
