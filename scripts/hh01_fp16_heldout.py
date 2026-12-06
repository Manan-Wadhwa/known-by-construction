#!/usr/bin/env python3
"""HH01 fp16 check on held-out seeds, self-report and probe (PLAN 2026-12-06 03:25Z). Reported only.

    python3 scripts/hh01_fp16_heldout.py [--i2 RELOAD.json] [--test DIR]

I2: RELOAD.json is box/i2_reload.py's output (I2 on the reloaded adapter, seeds 8 to 11, D and A).
Each row is compared with the committed in-process I2_self_report of the same seed and kind
(results/4B/new_c*/). Probe: the within-seed cross-seed score x(kind, t <- t) from the pinned
cross-seed run (results/4B/xseed_b*/score_b*.json), which used reloaded adapters, is compared with
the committed in-process habit_probe_score on seeds whose l* equals the committed layer, on the eight
kinds other than D and A (those score 0 and 1 by construction).
Tolerance: 5% of the field's SD across the August rows (seeds 0 to 7, all ten kinds; statistics.pstdev),
as scripts/hh01_placebo_test_compare.py defines it. Output per field: n, max and median
|reloaded - in-process|, 5% of SD, the max as a share of SD, ok or OVER; for A alone too.
--test DIR reads august.json, committed.json (row lists), reload.json and score.json from DIR.
"""
import glob
import json
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import hh01_posthoc_stats as P  # noqa: E402
import score_hh01 as S  # noqa: E402


def line(name, pairs, sd):
    """Print one field's comparison. pairs: [(kind, reloaded, in_process)]; sd: the August SD.
    Output: True if every |diff| is within 5% of sd."""
    diffs = [abs(a - b) for _k, a, b in pairs]
    ok = max(diffs) <= 0.05 * sd
    da = [abs(a - b) for k, a, b in pairs if k == "A"]
    print(f"{name:22s} n {len(diffs)}  max |diff| {max(diffs):.4f}  median {statistics.median(diffs):.4f}"
          f"  5% of SD {0.05 * sd:.4f}  max/SD {max(diffs) / sd:.1%}  {'ok' if ok else 'OVER'}"
          + (f"  | A only: n {len(da)} max {max(da):.4f} ({max(da) / sd:.1%})" if da else ""))
    return ok


def compare(august, committed, reload_rows, scores):
    """Run both comparisons. august, committed: row lists; reload_rows: i2_reload rows or None;
    scores: merged {"x": {t: {kind: {s: x}}}, "lstar": {s: l}} or None. Output: {field: ok}."""
    com = {(r["seed"], r["cell"]): r for r in committed}
    res = {}
    if reload_rows is not None:
        sd = statistics.pstdev([r["I2_self_report"] for r in august if r.get("I2_self_report") is not None])
        for r in reload_rows:  # the reloaded file is the one that produced the committed row
            assert r["adapter_sha256"] == com[(r["seed"], r["cell"])]["adapter_sha256"], (r["seed"], r["cell"])
        pairs = [(r["cell"], r["I2_self_report__reloaded"], com[(r["seed"], r["cell"])]["I2_self_report"])
                 for r in reload_rows]
        res["I2_self_report"] = line("I2_self_report", pairs, sd)
    if scores is not None:
        sd = statistics.pstdev([r["habit_probe_score"] for r in august if r.get("habit_probe_score") is not None])
        # D and A score 0 and 1 by construction in both reads, so they test nothing and are left out.
        same = [t for t in scores["x"] if int(scores["lstar"][t]) == com[(int(t), "A")]["habit_probe_layer"]]
        print(f"probe: {len(scores['x'])} targets merged; l* differs from the committed layer on "
              f"{sorted(int(t) for t in scores['x'] if t not in same)} (left out); D and A left out")
        pairs = [(k, xs[t], com[(int(t), k)]["habit_probe_score"])
                 for t in same for k, xs in scores["x"][t].items()
                 if k not in ("D", "A") and com[(int(t), k)].get("habit_probe_score") is not None]
        res["habit_probe_score"] = line("habit_probe_score", pairs, sd)
    return res


def merge(paths):
    """Merge cross-seed score JSONs. Output: {"x": {t: {kind: {s: x}}}, "lstar": {s: l}}."""
    x, lstar = {}, {}
    for p in paths:
        d = json.load(open(p))
        x.update(d["x"])
        lstar.update(d["lstar"])
    return {"x": x, "lstar": lstar}


def main():
    """Load the inputs (real or --test DIR) and print the comparison."""
    argv = sys.argv[1:]
    d = argv[argv.index("--test") + 1] if "--test" in argv else None
    if d:
        august, committed = json.load(open(f"{d}/august.json")), json.load(open(f"{d}/committed.json"))
        reload_rows = json.load(open(f"{d}/reload.json"))["rows"]
        scores = json.load(open(f"{d}/score.json"))
    else:
        august, _, _, _ = S.read_rows(sorted(p for g in P.PAPER_SET for p in glob.glob(f"{P.R}/{g}/2*.json")))
        committed, _, _, _ = S.read_rows(sorted(glob.glob(f"{P.R}/new_c*/2*.json")))
        reload_rows = json.load(open(argv[argv.index("--i2") + 1]))["rows"] if "--i2" in argv else None
        scores = merge(sorted(glob.glob(f"{P.R}/xseed_b*/score_b*.json")))
    compare(august, committed, reload_rows, scores)


if __name__ == "__main__":
    main()
