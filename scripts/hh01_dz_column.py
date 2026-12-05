#!/usr/bin/env python3
"""HH01 reported-only paired effect size d_z beside the pooled d (PLAN, d_z note).

    python3 scripts/hh01_dz_column.py

Input: the committed seed 8 to 39 build rows and placebo reads, loaded as the
confirmatory script loads them. Output: one line per primary cell with pooled d
(the verdict statistic) and d_z = mean / SD of the per-seed paired differences.
Refuses if any pooled d differs from the committed confirmatory output.
"""
import glob
import json
import re
import statistics as st
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import hh01_confirmatory as C  # noqa: E402
import hh01_posthoc_stats as P  # noqa: E402
import score_hh01 as S  # noqa: E402

CONF = "experiments/v2/HH01_hidden_habit/rescore/confirmatory_2026-12-05.txt"


def committed_d():
    """{(instrument, column): pooled d} from the committed primary family (its first 30 lines)."""
    out = {}
    for line in open(CONF):
        m = re.match(r"\s+(\S+) (\S+)\s+n=\d+ d ([+-][0-9.]+)", line)
        if m and (m.group(1), m.group(2)) not in out:
            out[(m.group(1), m.group(2))] = float(m.group(3))
    return out


def dz(diffs):
    """Paired effect size. Input: per-seed differences. Output: mean / sample SD, or None."""
    return st.mean(diffs) / st.stdev(diffs) if len(diffs) > 1 and st.stdev(diffs) else None


def main():
    """Load as the confirmatory script does, check pooled d, print d_z per cell."""
    rows, _ = C.load(["new_c*/2*.json"])
    prow = [r for p in sorted(glob.glob(f"{C.R}/new_placebo/*.json")) for r in json.load(open(p))["rows"]]
    C.merge_placebo(rows, prow)
    parity = S.frame_parity(rows, P.INSTR + list(S.PLACEBOS)
                            + [f"{i}__{k}" for i in C.OWN_PLACEBO for k in ("placebo_null", "placebo_matched")])
    com, seeds, out = committed_d(), C.NEW, []
    for i in P.INSTR:
        for c, ax in P.COLUMNS:
            a = S.residual_values(rows, i, ax[0], set(seeds), parity)
            b = S.residual_values(rows, i, ax[1], set(seeds), parity)
            d = S._d_from(a, b, sorted(seeds))
            diffs = P.paired_diffs(rows, i, ax, seeds, parity)
            if round(d, 3) != com[(i, c)]:
                sys.exit(f"REFUSED: pooled d {d:+.3f} for {i} {c} differs from committed {com[(i, c)]:+.3f}")
            out.append((i, c, d, dz(diffs), len(diffs)))
    print(f"pooled d matches the committed confirmatory output on {len(out)} of 30 cells")
    for i, c, d, z, n in out:
        print(f"  {i:20s} {c:20s} n={n} pooled d {d:+.3f}  d_z {z:+.3f}")


if __name__ == "__main__":
    main()
