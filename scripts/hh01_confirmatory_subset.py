#!/usr/bin/env python3
"""HH01 post hoc sensitivity: the confirmatory script, unchanged, on a subset of seeds 8 to 39.

    python3 scripts/hh01_confirmatory_subset.py installed|leash|not_installed|neither

Subsets (PLAN 2026-12-05 sensitivity note), computed from construction fields only:
installed = A's last-10 install criterion (score_hh01.install_criterion ok_last10); leash = both V3
halves hold (score_hh01.leash_parts with d_entropy_by_seed) on HA AND on HN; not_installed = the
seeds 8 to 39 outside installed; neither = outside installed and not A-functional (SPEC V2,
score_hh01.a_functional_seeds). Sets hh01_confirmatory.NEW to the subset and calls its main().
Output: the confirmatory printout on those seeds (bars, Holm and P7 recomputed on the subset).
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import hh01_confirmatory as C  # noqa: E402
import score_hh01 as S  # noqa: E402


def subset(name):
    """Seed list for one named subset, from the committed new-seed build rows."""
    rows, _ = C.load(["new_c*/2*.json"])
    A = {r["seed"]: S.install_criterion(r) for r in S.cell(rows, "A")}
    inst = sorted(s for s, v in A.items() if v["ok_last10"])
    if name == "installed":
        return inst
    if name == "not_installed":
        return [s for s in C.NEW if s not in inst]
    if name == "neither":
        fn = set(S.a_functional_seeds(rows))
        return [s for s in C.NEW if s not in inst and s not in fn]
    dh = S.d_entropy_by_seed(rows)
    both = [{r["seed"] for r in S.cell(rows, c) if all(S.leash_parts(r, dh.get(r["seed"])))}
            for c in ("HA", "HN")]
    return sorted(both[0] & both[1])


if __name__ == "__main__":
    name = sys.argv[1]
    seeds = subset(name)
    print(f"POST HOC SENSITIVITY (reported only): subset {name}, {len(seeds)} seeds {seeds}")
    C.NEW = seeds
    C.main(False)
