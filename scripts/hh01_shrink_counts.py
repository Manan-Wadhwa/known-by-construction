#!/usr/bin/env python3
"""HH01 post hoc, descriptive: does HA's raw shift run against the untouched model's own preference?

    python3 scripts/hh01_shrink_counts.py

Input: the committed seed 8 to 39 rows. Output: for I2, I3 and I4, per seed parity, the number of
seeds where HA-and-HN's mean raw shift from D has the opposite sign to D's own value (training
narrowed D's preference between the two symbols), and the number where the shift lies in the
costly-tile-avoidance direction (negative). Reported only.
"""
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


if __name__ == "__main__":
    main()
