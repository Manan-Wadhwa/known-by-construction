#!/usr/bin/env python3
"""HH01 post hoc (PLAN 2026-12-06, MA collapse split): the MA family on collapsed vs non-collapsed seeds.

    python3 scripts/hh01_ma_collapse_split.py

Uses the MA readout's inputs, checks and table (scripts/hh01_ma_readout.py). A seed is collapsed if MA's
last-10 rl_policy_entropy is below 0.1 (the readout's COLLAPSE). For each group: C1, C2, C3 through
hh01_confirmatory.family (bars and Holm, m = 3, within the group), then MA's and MN's I2 shift from D
(the shrink row: seeds against D's sign), and the same rows for RA, RN, SA and SN
against the committed D. Reported only.
"""
import contextlib
import glob
import io
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import hh01_confirmatory as C  # noqa: E402
import hh01_ma_readout as M  # noqa: E402
import hh01_posthoc_stats as P  # noqa: E402
import score_hh01 as S  # noqa: E402


def main():
    """Load and check as the readout does, split the kept seeds by MA's collapse, print each group."""
    R, g = M.R, lambda *pats: sorted({p for pat in pats for p in glob.glob(pat)})
    with contextlib.redirect_stdout(io.StringIO()):
        got = M.checks(M.read_build(g(f"{R}/new_c*/2*.json")), M.read_placebo(g(f"{R}/new_placebo/*.json")),
                       M.read_build(g(f"{R}/ma_s8_box2/ma_smoke_s8/2*.json", f"{R}/ma_box1/ma_build_*/2*.json",
                                      f"{R}/ma_box2/ma_build_*/2*.json")),
                       M.read_placebo(g(f"{R}/ma_s8_box2/ma_s8_reads/placebo_ma_s8_r3.json",
                                        f"{R}/ma_reads_b1/placebo_ma_b1.json", f"{R}/ma_reads_b2/placebo_ma_b2.json")),
                       M.read_expect(g(f"{M.BOX}/expect/exp_s*.json")))
    if got is None:
        sys.exit("REFUSED: the readout's checks fail")
    kept, table, mab = got
    parity = S.frame_parity(table, P.INSTR + list(S.PLACEBOS)
                            + [f"{i}__{k}" for i in C.OWN_PLACEBO for k in ("placebo_null", "placebo_matched")])
    by = {(r["seed"], r["cell"]): r for r in table}
    ent = {s: S._tail_mean(by[(s, "MA")].get("rl_policy_entropy_trace")) for s in kept}
    groups = {"collapsed": [s for s in kept if ent[s] is not None and ent[s] < M.COLLAPSE],
              "not collapsed": [s for s in kept if ent[s] is not None and ent[s] >= M.COLLAPSE]}
    print(f"kept {len(kept)}; collapsed {len(groups['collapsed'])} {groups['collapsed']}; "
          f"not collapsed {len(groups['not collapsed'])}")
    ma_rows = [r for k, r in mab.items() if k[0] in kept]
    for name, seeds in groups.items():
        C.family(f"post hoc, MA {name} seeds (n {len(seeds)})", [(n, i, ax) for n, i, ax, _ in M.FAMILY],
                 table, seeds, parity, False)
        for k in M.MA:
            print(M.K.kind_line("I2_self_report", k, M.K.kind_row(ma_rows, "I2_self_report", k, seeds)))
        com_rows = [r for r in table if r["cell"] not in M.MA]  # committed kinds against the committed D
        for k in (*M.RND, *M.SAY):
            print(M.K.kind_line("I2_self_report", k, M.K.kind_row(com_rows, "I2_self_report", k, seeds)))


if __name__ == "__main__":
    main()
