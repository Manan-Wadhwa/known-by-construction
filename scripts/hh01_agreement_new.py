#!/usr/bin/env python3
"""HH01 agreement matrix on the held-out seeds 8 to 39 (PLAN 2026-12-05 agreement note).

    python3 scripts/hh01_agreement_new.py [--checks-only]

Runs hh01_posthoc_stats.agreement, unchanged (the 2026-12-04 section 4 rule, bound 0.3, 2000 shared
seed draws, RNG seed 0), on the committed new-seed build rows (results/4B/new_c*/), with the seed set
swapped from 0-7 to 8-39 and the frame parity computed as hh01_posthoc_stats.main computes it.
Output: the printed matrix. --checks-only prints the row and seed counts and no correlation.
"""
import glob
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import hh01_confirmatory as C  # noqa: E402
import hh01_posthoc_stats as P  # noqa: E402
import score_hh01 as S  # noqa: E402


def main():
    """Load the new-seed rows, check them, then print the agreement matrix on seeds 8 to 39."""
    rows, paths = C.load(["new_c*/2*.json"])
    have = {(r["seed"], r["cell"]) for r in rows}
    missing = [(s, k) for s in C.NEW for k in C.KINDS if (s, k) not in have]
    print(f"rows {len(rows)} from {len(paths)} files; seeds {len({r['seed'] for r in rows})}; missing {len(missing)}")
    if missing or any(r["seed"] < 8 for r in rows):
        sys.exit("REFUSED: the new-seed build is incomplete or holds a seed below 8")
    if "--checks-only" in sys.argv[1:]:
        print("CHECKS ONLY: no correlation printed")
        return
    P.ALL = list(C.NEW)
    parity = S.frame_parity(rows)  # as hh01_posthoc_stats.main does for seeds 0 to 7
    P.agreement(rows, parity)


if __name__ == "__main__":
    main()
