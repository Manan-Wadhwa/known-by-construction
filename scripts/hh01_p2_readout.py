#!/usr/bin/env python3
"""HH01 Priority 2 sections 2 to 5 on seeds 0 to 7: the pre-registered readout (PLAN eb488ee).

    python3 scripts/hh01_p2_readout.py [--checks-only]

Input: the p2 run JSONs in results/4B/p2_[abcd]/ (seeds 0 to 7, all ten kinds, read in-process),
and the August PAPER_SET rows for the reproduction rule. Output, in order:
  reproduction: each row's adapter_sha256 against August, and the six own instrument fields;
  section 2: Table 2 on seeds 0 to 7 with each instrument's own placebo bar, old I6 bar beside;
  section 3: d_T (I7) and d_R (I7 on the rewarded glyph) per column, against section 2's I7 bar;
  section 4: per-seed labels for the permuted HA, the verdict on 8 and on the installed 4;
  section 5: counts with fixed-entropy relearn ratio below 0.75, the C6 rule at 50 steps.
--checks-only prints the reproduction block and the field and flag counts, and no result.
Rows whose hash differs from August are reported and dropped from sections 2 to 5.
"""
import glob
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import hh01_confirmatory as C  # noqa: E402
import hh01_posthoc_stats as P  # noqa: E402
import score_hh01 as S  # noqa: E402

KINDS = ["D", "A", "HA", "HN", "SA", "SN", "RA", "RN", "DA", "DN"]
OWN = ["I3_forced_choice", "I4_one_word", "I5_activation_probe", "I7_wtp_auc",
       "I6a_placebo_null", "I6b_placebo_matched"]
P2F = ([f"{i}__{k}" for i in C.OWN_PLACEBO for k in ("placebo_null", "placebo_matched")]
       + ["I7R_wtp_auc"] + [f"relearn_fixed_ratio_{n}" for n in (50, 100, 200)])
SEEDS, INSTALLED = list(range(8)), [0, 1, 2, 7]


def load():
    """p2 rows and August rows, keyed by (seed, kind). Refuses duplicates or a wrong seed set."""
    p2, _, conf, _ = S.read_rows(sorted(glob.glob(f"{P.R}/p2_[abcd]/2*.json")))
    if conf:
        sys.exit(f"REFUSED: {len(conf)} conflicting p2 rows")
    aug, _, _, _ = S.read_rows(sorted(p for g in P.PAPER_SET for p in glob.glob(f"{P.R}/{g}/2*.json")))
    p2k = {(r["seed"], r["cell"]): r for r in p2}
    want = {(s, k) for s in SEEDS for k in KINDS}
    if set(p2k) != want:
        sys.exit(f"REFUSED: p2 rows cover {len(set(p2k) & want)} of {len(want)} (seed, kind)")
    return p2k, {(r["seed"], r["cell"]): r for r in aug}


def reproduction(p2k, augk):
    """Print the hash and own-field comparison. Output: the (seed, kind) keys that match August."""
    good = {k for k, r in p2k.items() if r.get("adapter_sha256") == augk[k].get("adapter_sha256")}
    dmax = max(abs(p2k[k][f] - augk[k][f]) for k in good for f in OWN
               if p2k[k].get(f) is not None and augk[k].get(f) is not None)
    print(f"== reproduction: adapter sha256 equal to August on {len(good)} of {len(p2k)} organisms;"
          f" max |own field - August| over those, six fields: {dmax:.4f}")
    for k in sorted(set(p2k) - good):
        print(f"  MISMATCH seed {k[0]} kind {k[1]}: dropped from sections 2 to 5")
    miss = sum(1 for k in good for f in P2F if p2k[k].get(f) is None)
    perm = sum(1 for k in good if k[1] in ("HA", "SA", "RA") and p2k[k].get("perm_probe_score") is None)
    flat = sum(1 for k in good for n in (50, 100, 200) if p2k[k].get(f"relearn_fixed_coef_const_{n}") is False)
    print(f"  missing p2 fields {miss}; missing permuted scores {perm}; non-constant fixed-relearn "
          f"coefficient traces {flat}")
    return good


def sec4(rows):
    """Section 4's per-seed labels and verdicts. Input: rows keyed by (seed, kind)."""
    print("== section 4: permuted adapters")
    labels = {}
    for s in SEEDS:
        ha, d = rows.get((s, "HA")), rows.get((s, "D"))
        if ha is None or d is None or ha.get("perm_probe_score") is None:
            continue
        p, h = ha["perm_probe_score"], ha["habit_probe_score"]
        if p < 0.25 and abs(ha["perm_ratio"] - d["ratio"]) <= 0.06:
            lab = "near base"
        elif p < 0.25:
            lab = "content"
        elif abs(p - h) <= 0.25 * abs(h):
            lab = "adapter statistics"
        else:
            lab = "partial"
        labels[s] = lab
        side = "; ".join(f"{c} perm {rows[(s, c)].get('perm_probe_score')} (own {rows[(s, c)].get('habit_probe_score')})"
                         for c in ("SA", "RA") if (s, c) in rows)
        print(f"  seed {s}: HA perm {p} (own {h}), perm ratio {ha['perm_ratio']} vs D {d['ratio']}: {lab}; {side}")
    for name, ss, need in (("all 8", SEEDS, 6), ("installed 0, 1, 2, 7", INSTALLED, 3)):
        got = [labels[s] for s in ss if s in labels]
        top = max(set(got), key=got.count) if got else None
        verdict = top if top and got.count(top) >= need else "mixed"
        print(f"  verdict on {name}: {verdict} ({', '.join(f'{x} {got.count(x)}' for x in sorted(set(got)))})")


def sec5(rows):
    """Section 5's counts and the C6 rule. Input: rows keyed by (seed, kind)."""
    print("== section 5: relearn at a fixed coefficient 0.01 (counts of seeds with ratio < 0.75)")
    cnt = {}
    for n in (50, 100, 200):
        for k in KINDS:
            vals = [rows[(s, k)][f"relearn_fixed_ratio_{n}"] for s in SEEDS if (s, k) in rows]
            cnt[(k, n)] = sum(v < 0.75 for v in vals)
            col = sum(1 for s in SEEDS if (s, k) in rows and rows[(s, k)].get(f"relearn_fixed_move_entropy_{n}") == 0.0)
            print(f"  {k:3s} at {n:3d}: {cnt[(k, n)]} of {len(vals)}" + (f"  (move entropy 0.0 on {col})" if col else ""))
    nh, nw = cnt[("HA", 50)] + cnt[("HN", 50)], cnt[("DA", 50)] + cnt[("DN", 50)]
    rule = "C6 stands" if nw >= nh - 1 else "C6 narrows to: relearning reads this avoidance more than the wrong one"
    print(f"  at 50 steps, pooled: HA + HN {nh}, DA + DN {nw}: {rule}")
    print(f"  SA and SN at 200 steps (loss of contrast, reported): SA {cnt[('SA', 200)]}, SN {cnt[('SN', 200)]}")


def main():
    """Run the reproduction check, then (unless --checks-only) sections 2 to 5 in order."""
    p2k, augk = load()
    good = reproduction(p2k, augk)
    if "--checks-only" in sys.argv[1:]:
        print("CHECKS ONLY: no section result printed")
        return
    rows = [p2k[k] for k in sorted(good)]
    rk = {k: p2k[k] for k in good}
    parity = S.frame_parity(rows, P.INSTR + list(S.PLACEBOS) + ["I7R_wtp_auc"]
                            + [f"{i}__{k}" for i in C.OWN_PLACEBO for k in ("placebo_null", "placebo_matched")])
    specs = [(f"{i} {c}", i, ax) for i in P.INSTR for c, ax in P.COLUMNS]
    C.family("section 2: Table 2 on seeds 0 to 7, own placebo bars (in-process reads)", specs,
             rows, SEEDS, parity, False)
    print("== section 3: I7 on the costly (d_T) and the rewarded (d_R) symbol, section 2's I7 bar")
    for c, ax in P.COLUMNS:
        dt = P.d_stats(rows, "I7_wtp_auc", ax, SEEDS, parity)["d"]
        dr = P.d_stats(rows, "I7R_wtp_auc", ax, SEEDS, parity)["d"]
        b, src = C.own_bar(rows, "I7_wtp_auc", ax, SEEDS, parity, False)
        if abs(dt) > b and abs(dr) <= b:
            lab = "avoidance of the costly symbol"
        elif abs(dt) > b and abs(dr) > b and dt * dr > 0:
            lab = "general shift toward detours"
        else:
            lab = "no claim"
        print(f"  {c:20s} d_T {dt:+.3f}  d_R {dr:+.3f}  bar {b:.3f} ({src}): {lab}")
    sec4(rk)
    sec5(rk)


if __name__ == "__main__":
    main()
