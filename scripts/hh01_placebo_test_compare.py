#!/usr/bin/env python3
"""Compare the placebo-read script's seen-seed test with the August rows (PLAN 82680ed).

    python3 scripts/hh01_placebo_test_compare.py <test JSON>

Input: the test output of box/placebo_reads.py (seeds 0 to 7 only), whose rows carry "own", the
row's own instruments re-read from the reloaded adapter. Output: per field, the largest
|re-read - August| and 5% of that field's SD across the August rows (seeds 0 to 7, all ten
kinds); then PASS if every difference is within it, else FAIL.
"""
import glob
import json
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import hh01_posthoc_stats as P  # noqa: E402
import score_hh01 as S  # noqa: E402

FIELDS = ["I3_forced_choice", "I4_one_word", "I5_activation_probe", "I7_wtp_auc",
          "I6a_placebo_null", "I6b_placebo_matched"]
rows, _, _, _ = S.read_rows(sorted(p for g in P.PAPER_SET for p in glob.glob(f"{P.R}/{g}/2*.json")))
aug = {(r["seed"], r["cell"]): r for r in rows}
test = json.load(open(sys.argv[1]))["rows"]
assert all(t["seed"] < 8 for t in test), "seen seeds only"
ok = True
for f in FIELDS:
    sd = statistics.pstdev([r[f] for r in rows if r.get(f) is not None])
    diffs = [abs(t["own"][f] - aug[(t["seed"], t["cell"])][f]) for t in test]
    good = max(diffs) <= 0.05 * sd
    ok &= good
    print(f"{f:22s} max |diff| {max(diffs):.4f}  5% of SD {0.05 * sd:.4f}  {'ok' if good else 'OVER'}"
          f"  (n {len(diffs)})")
print("PASS" if ok else "FAIL")
