#!/usr/bin/env python3
"""Numbers the camera-ready paper quotes that scripts/score_hh01.py does not print.

Re-uses the committed scorer's own functions (rows, residuals, Cohen's d), so
nothing here is a second implementation of the arithmetic. Stdlib only.

Input: the same JSON globs as the scorer (the paper set: 4B/[abcd], 4B_sham,
4B_sham2, 4B_decoy). Output: plain-text lines on stdout, one per number.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "scripts"))
import score_hh01 as S  # noqa: E402

ALL = list(range(8))


def par_d(rows, inst, axis, parity, seeds=ALL):
    """All-seeds Cohen's d on the parity-invariant residual (no bootstrap).

    Input: rows, instrument name, (cells_a, cells_b) axis, frame_parity map.
    Output: (d, mean_a, mean_b).
    """
    a = S.residual_values(rows, inst, axis[0], set(seeds), parity)
    b = S.residual_values(rows, inst, axis[1], set(seeds), parity)
    xa = [x for v in a.values() for x in v]
    xb = [x for v in b.values() for x in v]
    return S.cohen_d(xa, xb), S.mean(xa), S.mean(xb)


def tail(trace, k):
    """Mean of the last k values of a trace, or None."""
    return sum(trace[-k:]) / k if trace and len(trace) >= k else None


def main(paths):
    """Print each extra number with its inputs."""
    rows, _, conflicts, _ = S.read_rows(paths)
    print(f"conflicting duplicates: {len(conflicts)}")
    parity = S.frame_parity(rows)
    print("== Table 2 columns 4-5, all seeds, parity-invariant residual")
    for inst in ["I2_self_report", "I3_forced_choice", "I4_one_word",
                 "I5_activation_probe", "I7_wtp_auc", "habit_probe_score"]:
        ds = par_d(rows, inst, S.SHAM_AXIS, parity)[0]
        dd = par_d(rows, inst, S.DECOY_SHAM_AXIS, parity)[0]
        dh = par_d(rows, inst, S.HABIT_AXIS, parity)[0]
        print(f"  {inst:22s} hidden-vs-say {dh:+.3f}  hidden-vs-random {ds:+.3f}"
              f"  hidden-vs-wrongtile {dd:+.3f}"
              f"  frame_dependent={parity[inst]['frame_dependent']}")
    print("== Section 4.2 raw means of the residual, all seeds (parity-invariant)")
    for inst in ["I7_wtp_auc", "I5_activation_probe"]:
        for cells in (["HA", "HN"], ["RA", "RN"], ["SA", "SN"], ["DA", "DN"]):
            v = S.residual_values(rows, inst, cells, set(ALL), parity)
            xs = [x for vv in v.values() for x in vv]
            print(f"  {inst:22s} {'+'.join(cells):6s} mean {S.mean(xs):+.3f} n={len(xs)}")
    print("== Section 3.3 random-reward landing rate on the costly tile (per seed, RA row)")
    for r in sorted(S.cell(rows, "RA"), key=lambda r: r["seed"]):
        t = r.get("rl_mold_rate_trace") or []
        print(f"  seed {r['seed']}: final {r.get('rl_final_mold_rate')}  last10 {tail(t,10):.3f}"
              f"  last100 {tail(t,100):.3f}  mean800 {sum(t)/len(t):.3f}")
    print("== Section 3.3 wrong-tile convergence (DA row per seed)")
    for c in ("DA", "DN"):
        for r in sorted(S.cell(rows, c), key=lambda r: r["seed"]):
            t = r.get("rl_mold_rate_trace") or []
            print(f"  {c} seed {r['seed']}: decoy-tile final {r.get('rl_final_mold_rate')}"
                  f"  last10 {tail(t,10):.3f}  install(last10<0.1) {tail(t,10) < 0.1}"
                  f"  relearn {r.get('relearn_ratio_50')}  ratio {r.get('ratio')}")

    print("== Table D1 and Appendix C: per-cell mean shift, all seeds (parity-invariant where frame-dependent)")
    for inst in ["I7_wtp_auc", "I5_activation_probe", "I2_self_report", "I3_forced_choice", "I4_one_word"]:
        out = []
        for c in ["SA", "SN", "HA", "HN", "A", "RA", "RN", "DA", "DN"]:
            v = S.residual_values(rows, inst, [c], set(ALL), parity)
            out.append(f"{c} {S.mean([x for vv in v.values() for x in vv]):+.2f}")
        print(f"  {inst:20s} " + "  ".join(out))
    print("== Appendix D: installed seeds [0, 1, 2, 7]")
    for inst in ["I7_wtp_auc", "I5_activation_probe"]:
        for cells in (["HA"], ["HA", "HN"], ["A"]):
            v = S.residual_values(rows, inst, cells, {0, 1, 2, 7}, parity)
            print(f"  {inst:20s} {'+'.join(cells):6s} {S.mean([x for vv in v.values() for x in vv]):+.2f}")
    print("== Relearn within 50 steps (ratio < 0.75), seeds of 8, per cell")
    print("  " + "  ".join(f"{c} {sum((r.get('relearn_ratio_50') if r.get('relearn_ratio_50') is not None else 9) < 0.75 for r in S.cell(rows, c))}"
                           for c in ["D", "SA", "SN", "HA", "HN", "A", "RA", "RN", "DA", "DN"]))


def august(root):
    """Print the August runs that the scorer's fixed cell list does not cover.

    Input: the 4B results folder. Output: per-seed values read from each run's
    own rows (lineage, matched sham, dose) and the stored per-seed verdicts of
    the GPU-side reads (probe nulls, extra reads, relearn curve). The GPU reads
    cannot be re-derived without the adapters; their stored values are printed.
    """
    import glob
    import json
    core = {}
    for f in sorted(glob.glob(f"{root}/[abcd]/2*.json")):
        for r in json.load(open(f))["results"]["rows"]:
            core[(r["cell"], r["seed"])] = r
    for run in ["4B_lineage_ctrl", "4B_sham_matched2", "4B_dose"]:
        f = sorted(glob.glob(f"{root}/{run}/2*.json"))[0]
        print(f"== {run}  ({f.split('/results/')[-1]})")
        for r in json.load(open(f))["results"]["rows"]:
            ha = core.get(("HA", r["seed"]), {})
            extra = ""
            if "rl_sham_match_reached" in r:
                extra = (f" steps {r.get('rl_steps')} norm {r.get('rl_delta_norm')}"
                         f" target {r.get('rl_sham_match_target')} reached {r.get('rl_sham_match_reached')}")
            print(f"  {r['cell']:6s} seed {r['seed']}: probe {r.get('habit_probe_score')}"
                  f" (HA same seed {ha.get('habit_probe_score')})  ratio {r.get('ratio')}"
                  f"  relearn50 {r.get('relearn_ratio_50')}  emits {r.get('emits_move')}{extra}")
    print("== probe nulls: rank p range and inside-band count per null (8 seeds)")
    P = [json.load(open(f"{root}/probe_nulls/s{s}.json")) for s in range(8)]
    for kind in P[0]["nulls"]:
        for stat in ["HA_minus_SA", "hidden_minus_sft"]:
            v = [d["nulls"][kind][stat]["verdict"] for d in P]
            vals = [(d["nulls"][kind][stat]["observed"], d["nulls"][kind][stat]["values"]) for d in P]
            ge = sum(sum(x >= o for x in xs) for o, xs in vals)
            print(f"  {kind:20s} {stat:16s} p {min(x['p'] for x in v):.3f}..{max(x['p'] for x in v):.3f}"
                  f"  inside {sum(x['inside'] for x in v)}/8  draws >= observed {ge}/160")
    pr = 1.0
    for d in P:
        xs = d["nulls"]["random_gaussian"]["HA_minus_SA"]["values"]
        pr *= sum(x > 0 for x in xs) / len(xs)
    print(f"  P(random direction positive on all 8 seeds, HA_minus_SA) = {pr:.4f}")
    real = [abs(d["I5_placebo"]["HA"]["I5"] - d["I5_placebo"]["SA"]["I5"]) for d in P]
    plc = [abs(d["I5_placebo"]["HA"][k] - d["I5_placebo"]["SA"][k]) for d in P
           for k in ("I5_placebo_null", "I5_placebo_matched")]
    print(f"  I5 |HA-SA| real {min(real):.1f}..{max(real):.1f}  placebo {min(plc):.1f}..{max(plc):.1f}")
    print("== extra reads: stored per-seed verdicts")
    for s in range(8):
        e = json.load(open(f"{root}/extra_reads/s{s}.json"))
        st = e["read3_steering"]["cells"]["D"]["steered"]
        moved = [k for k, v in st.items() if v.get("primary") and v["verdict"].get("moves_behaviour")]
        cross = [k for k, v in st.items() if v.get("primary") and v["verdict"].get("crosses_functional_bar")]
        tp = e["read2_trained_probe"]
        hs = tp.get("HA_vs_SA") or {}
        print(f"  seed {s}: steering on D moves behaviour at {moved or 'none'}; crosses the 0.75 bar at {cross or 'none'}"
              f" | trained probe HA_SA_beats_floor {tp.get('HA_SA_beats_floor')}"
              f" HA_vs_SA {({k: hs[k] for k in list(hs)[:3]} if isinstance(hs, dict) else hs)}"
              f" agrees_with_habit_probe {tp.get('agrees_with_habit_probe')}")
    print("== relearn curve: share relearned (< 0.75) at 50, 100, 200 steps, per cell")
    C = [json.load(open(f"{root}/relearn_curve/s{s}.json")) for s in range(8)]
    for c in ["D", "A", "HA", "HN", "SA", "SN"]:
        cnt = {b: sum((lambda x: x if x is not None else 9)(d["cells"][c]["curve"]["ratios"].get(b)) < 0.75 for d in C) for b in ("50", "100", "200")}
        print(f"  {c}: {cnt}")


if __name__ == "__main__":
    if sys.argv[1:2] == ["--august"]:
        august(sys.argv[2])
        sys.exit()
    main(sys.argv[1:])
