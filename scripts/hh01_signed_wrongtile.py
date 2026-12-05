#!/usr/bin/env python3
"""HH01 post hoc signed wrong-tile test on seeds 8 to 39 (PLAN, signed wrong-tile note).

    python3 scripts/hh01_signed_wrongtile.py [--checks-only]

Input: the committed seed 8 to 39 build rows and placebo reads, loaded as the confirmatory
script loads them. Output, as corrected in PLAN (56ff2e8): (1) the manipulation check, the
share of seeds where DA's T-landing over its last 100 RL steps is above the mean of its
first 10 steps; (2) primary, for I2, I3, I4 and I7 on raw residuals, the number of seeds where
DA's shift from say-only lies in the T-avoidance direction, with an exact two-sided binomial
p, Holm over the 4, and the verdict, with HA's count beside it; (3) reported only: I5 and
the probe in the same form, and the same-sign count for all six. Once on all seeds, once on
the approacher seeds.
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
    """Seeds where DA's last-100 T-landing exceeds its first-10 mean.

    Output: (list of seeds, (mean step 0, mean first 10, mean last 100, mean drift)).
    """
    da = {r["seed"]: r for r in S.cell(rows, "DA")}
    out, s0, f10, l100, dr = [], [], [], [], []
    for s in seeds:
        r = da[s]
        tr = r["rl_role_mold_rate_trace"]
        s0.append(tr[0])
        f10.append(sum(tr[:10]) / 10)
        l100.append(r["rl_role_mold_rate_last100"])
        dr.append(r["rl_role_mold_rate_drift"])
        if l100[-1] > f10[-1]:
            out.append(s)
    m = lambda v: sum(v) / len(v)
    return out, (m(s0), m(f10), m(l100), m(dr))


PRIMARY = {"I2_self_report": -1, "I3_forced_choice": -1, "I4_one_word": -1, "I7_wtp_auc": +1}
REPORTED = {"I5_activation_probe": -1, "habit_probe_score": +1}


def directional(rows, seeds, dirs):
    """Per instrument, on raw residuals: (k_DA, n_DA, p, k_HA, n_HA), k = seeds whose shift from
    say-only has the sign in dirs (the T-avoidance direction). Zeros drop."""
    out = {}
    for i, sg in dirs.items():
        res = []
        for ax in (S.DECOY_AXIS, S.HABIT_AXIS):
            v = [x for x in diffs_by_seed(rows, i, ax, seeds, None).values() if x != 0]
            res.append((sum((x > 0) == (sg > 0) for x in v), len(v)))
        out[i] = (res[0][0], res[0][1], binom_p(*res[0]), res[1][0], res[1][1])
    return out


def report_dir(title, res, holm=True, min_n=10):
    """Print one line per instrument: DA's count in the T-avoidance direction, p, Holm, verdict, HA's count."""
    names = list(res)
    adj = P.holm([res[i][2] for i in names]) if holm else [None] * len(names)
    print(f"== {title}")
    for i, a in zip(names, adj):
        k, n, p, kh, nh = res[i]
        if a is None:
            v = "reported only"
        elif n < min_n:
            v = "NO VERDICT (fewer than 10 seeds)"
        elif a < 0.05 and k / n > 0.5:
            v = "FAILS"
        elif a < 0.05 and k / n < 0.5:
            v = "PASSES"
        else:
            v = "UNDECIDED"
        hs = f"Holm p {a:.6f}  " if a is not None else ""
        lab = "DA in T-avoidance direction" if a is not None else "DA on the side listed in REPORTED (no prediction)"
        print(f"  {i:20s} {lab} {k}/{n}  p {p:.6f}  {hs}{v}   (HA {kh}/{nh})")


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


def report_same(title, res):
    """Print the reported-only same-sign counts (biased toward agreement by the shared reference)."""
    print(f"== {title} (reported only; s_H and s_D share mean(SA, SN))")
    for i, (k, n, p) in res.items():
        print(f"  {i:20s} same sign {k}/{n}  p {p:.6f}")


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
    app, (m0, m10, m100, mdr) = approachers(rows, seeds)
    print(f"manipulation check: DA approaches T on {len(app)} of {len(seeds)} seeds "
          f"(binomial p {binom_p(len(app), len(seeds)):.6f}); mean T-landing step 0 {m0:.4f}, "
          f"first 10 {m10:.4f}, last 100 {m100:.4f}; mean rl_role_mold_rate_drift {mdr:+.4f}")
    print(f"  approacher seeds: {app}")
    for name, ss in (("all 32 seeds", seeds), (f"the {len(app)} approacher seeds", app)):
        report_dir(f"PRIMARY, {name}: raw residuals, Holm over 4", directional(rows, ss, PRIMARY))
        report_dir(f"reported only, {name}", directional(rows, ss, REPORTED), holm=False)
        report_same(f"same-sign count, {name}", signed(rows, ss, parity))


if __name__ == "__main__":
    main()
