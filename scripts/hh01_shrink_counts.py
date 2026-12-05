#!/usr/bin/env python3
"""HH01 post hoc, descriptive: does HA's raw shift run against the untouched model's own preference?

    python3 scripts/hh01_shrink_counts.py

Input: the committed seed 8 to 39 rows. Output: for I2, I3 and I4, per seed parity, the number of
seeds where the mean of HA's and HN's raw shift from D has the opposite sign to D's own value (training
narrowed D's preference between the two symbols), and the number where the shift lies in the
costly-tile-avoidance direction (negative). Then the per-kind table (PLAN 1fd2a38): for each kind,
the seeds where its raw shift from D runs against D's sign, a two-sided exact binomial p, and the
median shift in units of |D|. Reported only.
"""
import statistics as st
from math import comb
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import hh01_confirmatory as C  # noqa: E402
import score_hh01 as S  # noqa: E402


def main():
    """Print the counts per instrument and per seed parity."""
    rows, _ = C.load(["new_c*/2*.json"])
    base = {r["seed"]: r for r in S.cell(rows, "D")}
    for i in ("I2_self_report", "I3_forced_choice", "I4_one_word"):
        res = S.residual_values(rows, i, ["HA", "HN"], set(C.NEW))
        out = []
        for par in (0, 1):
            ss = [s for s in sorted(res) if s % 2 == par]
            sh = {s: S.mean(res[s]) for s in ss}
            narrow = sum((sh[s] > 0) != (base[s][i] > 0) for s in ss if sh[s] != 0)
            avoid = sum(sh[s] < 0 for s in ss)
            out.append(f"{'even' if par == 0 else 'odd'} seeds: against D's sign {narrow}/{len(ss)}, "
                       f"T-avoidance direction {avoid}/{len(ss)}")
        print(f"{i:18s} " + " | ".join(out))
    print("== per-kind shrink table (post hoc, descriptive): seeds where the kind's shift from D runs against D's sign")
    for i in ("I2_self_report", "I3_forced_choice", "I4_one_word"):
        for k in ("HA", "HN", "RA", "RN", "DA", "DN", "SA", "SN"):
            res = S.residual_values(rows, i, [k], set(C.NEW))
            v = [(res[s][0], base[s][i]) for s in sorted(res) if res[s][0] != 0 and base[s][i] != 0]
            n, c = len(v), sum((x > 0) != (b > 0) for x, b in v)
            p = min(1.0, 2 * sum(comb(n, j) for j in range(min(c, n - c) + 1)) / 2 ** n)
            sv = [x * (1 if b > 0 else -1) / abs(b) for x, b in v]
            med, rev = st.median(sv), sum(z < -1 for z in sv)
            print(f"  {i:18s} {k}  against D's sign {c}/{n}  p {p:.6f}  median signed shift / |D| {med:+.3f}"
                  f"  reversed (shift beyond -|D|) {rev}/{n}")


if __name__ == "__main__":
    main()
