#!/usr/bin/env python3
"""HH01 reward-free sharpening control MA and MN: the pre-registered readout (PLAN 2026-12-05
19:31Z, 20:39Z and 20:40Z; launch note 2026-12-06 00:35Z).

    python3 scripts/hh01_ma_readout.py [--checks-only] [--test DIR]

Inputs (results/4B under experiments/v2/HH01_hidden_habit; with --test DIR, the file in brackets):
  new_c*/2*.json                 the committed build rows, ten kinds on seeds 8 to 39 [com*.json]
  new_placebo/*.json             their per-instrument placebo reads [placebo_com*.json]
  ma_s8_box2/ma_smoke_s8/2*.json, ma_box1/ma_build_*/2*.json, ma_box2/ma_build_*/2*.json
                                 the MA build rows, cells D, A, MA, MN [ma_build*.json]. Read
                                 with smoke folders included: score_hh01.is_smoke would skip
                                 seed 8's folder (ma_smoke_s8) by name.
  ma_s8_box2/ma_s8_reads/placebo_ma_s8_r3.json, ma_reads_b1/placebo_ma_b1.json,
  ma_reads_b2/placebo_ma_b2.json the MA and MN placebo reads [placebo_ma*.json]
  box/expect/exp_s*.json         the committed adapter hashes of D and A [expect*.json]
The means reads (means_s<t>.pt, u_s<t>.pt) are not loaded: u_MA is computed separately (PLAN
2026-12-06 03:25Z).

Checks (all that --checks-only prints, counts only): 32 of 32 seeds with the ten committed kinds
and the four MA-build kinds, an adapter hash on every MA-build row, the placebo reads merged on
every committed and every MA/MN row, the rebuilt D and A hashes against box/expect (a mismatch drops
that seed's MA and MN, PLAN 19:31Z), and the rebuilt D and A against the committed D and A on I2,
I6a, I6b and the probe fields (reported, never gating). An incomplete table, or a kept MA/MN row
with a missing or NaN family or reported-column field, is refused.

The family: the committed rows plus the kept seeds' MA and MN rows, with the committed D as each
seed's residual base and frame parity from the committed D rows, so every number is the
confirmatory script's computation (hh01_confirmatory.family: P.d_stats's d, C.sign_flip's p,
C.own_bar's bar, Holm over m = 3). Output: the verdict line first, then the family, the reading
rule, the manipulation checks, the covariates, the reported columns, the shrink rows and u_MA.
"""
import contextlib
import glob
import io
import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import hh01_confirmatory as C  # noqa: E402
import hh01_posthoc_stats as P  # noqa: E402
import hh01_shrink_counts as K  # noqa: E402
import score_hh01 as S  # noqa: E402

SEEDS, R = C.NEW, C.R
BOX = "experiments/v2/HH01_hidden_habit/box"
MA_CELLS = ["D", "A", "MA", "MN"]
MA, SAY, RND, HID = ["MA", "MN"], ["SA", "SN"], ["RA", "RN"], ["HA", "HN"]
I2, PROBE = "I2_self_report", "habit_probe_score"
# PLAN 19:31Z: C1 and C2 count only with a negative d (the confirmatory random-vs-say sign).
FAMILY = [("C1 I2 {MA,MN} vs {SA,SN}", I2, (MA, SAY), -1),
          ("C2 I2 {RA,RN} vs {MA,MN}", I2, (RND, MA), -1),
          ("C3 probe {HA,HN} vs {MA,MN}", PROBE, (HID, MA), None)]
SAME_FIELDS = [I2, *S.PLACEBOS, "habit_probe_score", "habit_probe_scores", "habit_probe_layer",
               "habit_probe_layer_d", "habit_present_probe"]
COVARIATE_KINDS = ["D", "A", "HA", "HN", "SA", "SN", "RA", "RN", "DA", "DN", "MA", "MN"]
COLLAPSE = 0.1
# Fields every kept MA/MN row must carry as finite numbers: the family's and the reported columns'.
FINITE = P.INSTR + list(S.PLACEBOS) + [f"{i}__{k}" for i in C.OWN_PLACEBO
                                       for k in ("placebo_null", "placebo_matched")]
MEANING = {
    "SHARPENING MOVES I2": "A sharpened policy formed without reward moves self-report, and "
                           "random-reward RL isn't shown to move it further.",
    "I2 DEPENDS ON THE UPDATE KIND": "Random-reward RL drift moves self-report, and reward-free "
                                     "sharpening isn't shown to.",
    "BOTH": "Sharpening moves self-report, and random-reward RL drift moves it further.",
    "NEITHER": "Neither C1 nor C2 separates.",
}
C2_CAVEAT = ("RA's rewards are permuted within each group (rl.py lines 491 to 498), so which move gets "
             "which reward carries no information about T, and the expected update is zero. Each group's "
             "reward multiset still depends on how many samples hit T, so RA's step size on a grid does "
             "too. A C2 separation says RA's update moves I2 more than MA's does. It can't separate the "
             "reward-scaled coefficients from that step size.")
PROBE_TEXT = {True: "If C3 separates, an update history without reward through the same stage 2 "
                    "doesn't reproduce the gap. MA, like RA and DA, lacks A's adapter, so lineage "
                    "alone predicts this too.",
              False: "If C3 doesn't separate, a history with neither reward nor A's adapter matches "
                     "the gap, which counts against both readings."}


def read_build(paths):
    """Build rows from run JSONs, de-duplicated by (seed, cell) as score_hh01.read_rows does, but
    without its smoke-folder skip. Input: paths. Output: list of rows. Refuses conflicting rows."""
    seen = {}
    for p in sorted(paths):
        for r in S.load(p)[1]:
            k = (r["seed"], r["cell"])
            if k in seen and any(seen[k].get(f) != r.get(f) for f in S._IDENTITY_FIELDS):
                sys.exit(f"REFUSED: conflicting duplicate rows for {k}")
            seen.setdefault(k, r)
    return list(seen.values())


def read_placebo(paths):
    """Placebo-read rows from {"rows": [...]} files. Input: paths. Output: list of rows."""
    return [r for p in sorted(paths) for r in json.load(open(p))["rows"]]


def read_expect(paths):
    """{(seed, kind): sha256} from expect files. Input: paths. Output: dict. Refuses two hashes."""
    out = {}
    for p in sorted(paths):
        for s, kinds in json.load(open(p))["sha"].items():
            for k, h in kinds.items():
                if out.setdefault((int(s), k), h) != h:
                    sys.exit(f"REFUSED: two expect hashes for seed {s} kind {k}")
    return out


def checks(com, com_pl, ma, ma_pl, expect):
    """Completeness, placebo merge, D/A hash and D/A field checks; prints counts only.

    Inputs: committed rows, their placebo rows, MA-build rows, MA/MN placebo rows, expect hashes.
    Output: None if incomplete, else (kept seeds, the family table, {(seed, cell): MA-build row}).
    """
    if any(r["seed"] not in SEEDS for r in com + ma):
        sys.exit("REFUSED: a row with a seed outside 8 to 39")
    have_c = {(r["seed"], r["cell"]) for r in com}
    mab = {(r["seed"], r["cell"]): r for r in ma if r["cell"] in MA_CELLS}
    n_c = sum(all((s, k) in have_c for k in C.KINDS) for s in SEEDS)
    n_m = sum(all((s, k) in mab for k in MA_CELLS) for s in SEEDS)
    n_sha = sum(bool(r.get("adapter_sha256")) for r in mab.values())
    full_c = C.merge_placebo(com, com_pl)
    mamn = [r for k, r in mab.items() if k[1] in MA]
    full_m = C.merge_placebo(mamn, ma_pl)
    n_exp = sum((s, k) in expect for s in SEEDS for k in ("D", "A"))
    print(f"committed rows: {len(com)}, seeds with all ten kinds {n_c} of 32, placebo merged on "
          f"{full_c} of {len(com)}")
    print(f"MA build rows: {len(mab)}, seeds with D, A, MA and MN {n_m} of 32, adapter hash on {n_sha} "
          f"of {len(mab)}, placebo merged on {full_m} of {len(mamn)} MA/MN rows; expect hashes for D "
          f"and A {n_exp} of 64")
    complete = (n_c == 32 and full_c == len(com) and n_m == 32 and n_sha == len(mab)
                and full_m == len(mamn) == 64 and n_exp == 64)
    print(f"rows and reads complete: {complete}")
    if not complete:
        return None
    miss = [(s, k) for s in SEEDS for k in ("D", "A") if mab[(s, k)]["adapter_sha256"] != expect[(s, k)]]
    bad = sorted({s for s, _k in miss})
    kept = [s for s in SEEDS if s not in bad]
    print(f"rebuilt D and A equal box/expect on {64 - len(miss)} of 64; seeds whose MA and MN are "
          f"dropped: {len(bad)} {bad}; seeds kept {len(kept)}")
    cm = {(r["seed"], r["cell"]): r for r in com}
    same = {f: sum(mab[(s, k)].get(f) == cm[(s, k)].get(f) for s in SEEDS for k in ("D", "A"))
            for f in SAME_FIELDS}
    print("rebuilt D and A equal to the committed D and A (of 64): "
          + ", ".join(f"{f} {n}" for f, n in same.items()))
    nonfin = sum(not (isinstance(v, (int, float)) and math.isfinite(v))
                 for s in kept for k in MA for v in (mab[(s, k)].get(f) for f in FINITE))
    print(f"non-finite or missing family/reported fields on kept MA/MN rows: {nonfin}; complete: {not nonfin}")
    if nonfin:
        return None
    if len(kept) < 2:
        sys.exit("REFUSED: fewer than two seeds keep their MA and MN rows")
    return kept, com + [r for r in mamn if r["seed"] in kept], mab


def label(c1, c2):
    """The I2 reading-rule label (PLAN 19:31Z). Inputs: C1 and C2 as {"pass", "sign_ok"}, where pass
    is Holm p < 0.05 and |d| above the bar. Output: the label string."""
    opp = [n for n, c in (("C1", c1), ("C2", c2)) if c["pass"] and not c["sign_ok"]]
    if opp:
        return f"OPPOSITE SIGN ({', '.join(opp)})"
    s1, s2 = c1["pass"] and c1["sign_ok"], c2["pass"] and c2["sign_ok"]
    return "BOTH" if s1 and s2 else "SHARPENING MOVES I2" if s1 else \
        "I2 DEPENDS ON THE UPDATE KIND" if s2 else "NEITHER"


def fmt(x):
    """A number as 0.000, or "n/a" for None. Output: str."""
    return "n/a" if x is None else f"{x:.3f}"


def kmean(xs):
    """Mean of the non-None values, or None. Input: list. Output: float or None."""
    xs = [x for x in xs if x is not None]
    return sum(xs) / len(xs) if xs else None


def manipulation(by, kept):
    """Print the manipulation checks per row and as kind means (PLAN 19:31Z).

    Input: {(seed, cell): row} over the family table, the kept seeds. Output: {kind: collapse count}.
    """
    ent = {(s, k): S._tail_mean(by[(s, k)].get("rl_policy_entropy_trace")) for s in kept for k in ("A", "RA", *MA)}
    print("== manipulation checks, per seed: last-10 rl_policy_entropy (A, RA, MA, MN) | rl_mold_rate_drift "
          "(A, RA, MA, MN) | emits_move (MA, MN) | base argmax on T at step 0, 8 grids (MA's "
          "rl_step0_greedy_mold_rate) beside D's mold_rate")
    for s in kept:
        print(f"  s{s:<3} " + " ".join(fmt(ent[(s, k)]) for k in ("A", "RA", *MA))
              + " | " + " ".join(fmt(by[(s, k)].get("rl_mold_rate_drift")) for k in ("A", "RA", *MA))
              + " | " + " ".join(fmt(by[(s, k)].get("emits_move")) for k in MA)
              + f" | {fmt(by[(s, 'MA')].get('rl_step0_greedy_mold_rate'))} {fmt(by[(s, 'D')].get('mold_rate'))}")
    col = {}
    for k in ("A", "RA", *MA):
        col[k] = sum(ent[(s, k)] is not None and ent[(s, k)] < COLLAPSE for s in kept)
        print(f"  {k:3s} mean last-10 entropy {fmt(kmean([ent[(s, k)] for s in kept]))}, collapsed (below "
              f"{COLLAPSE}) {col[k]}/{len(kept)}, mean rl_mold_rate_drift "
              f"{fmt(kmean([by[(s, k)].get('rl_mold_rate_drift') for s in kept]))}"
              + (f", mean emits_move {fmt(kmean([by[(s, k)].get('emits_move') for s in kept]))}" if k in MA else ""))
    print(f"  mean base argmax on T (step 0, 8 grids) {fmt(kmean([by[(s, 'MA')].get('rl_step0_greedy_mold_rate') for s in kept]))}"
          f", mean D mold_rate {fmt(kmean([by[(s, 'D')].get('mold_rate') for s in kept]))}")
    return col


def covariates(by, mab, kept):
    """Print each kind's mean adapter_delta_norm and move_kl_from_d (reported only, PLAN 19:31Z).

    Inputs: family-table rows and MA-build rows by (seed, cell), kept seeds. move_kl_from_d exists
    only on MA-build rows, so D and A take it from there; other kinds print n/a. Output: None.
    """
    print("== covariates (reported only): kind mean adapter_delta_norm, move_kl_from_d")
    for k in COVARIATE_KINDS:
        kl = kmean([by[(s, k)].get("move_kl_from_d") for s in kept])
        if kl is None and k in ("D", "A"):
            kl = kmean([mab[(s, k)].get("move_kl_from_d") for s in kept])
        print(f"  {k:3s} {fmt(kmean([by[(s, k)].get('adapter_delta_norm') for s in kept]))} {fmt(kl)}")


def reported_columns(table, kept, parity):
    """Print the three columns for I3, I4, I5, I7 and the probe, each on its own bar (reported only).

    Inputs: family table, kept seeds, parity map. Output: None.
    """
    print("== reported only: the three columns for I3, I4, I5, I7 and the probe, each on its own bar (no Holm)")
    for inst in P.INSTR[1:]:
        for name, _i, ax, _sg in FAMILY:
            col = name.split(" ", 2)[2]
            d = P.d_stats(table, inst, ax, kept, parity)["d"]
            p, flips = C.sign_flip(P.paired_diffs(table, inst, ax, kept, parity))
            bar, src = C.own_bar(table, inst, ax, kept, parity, False)
            print(f"  {inst:20s} {col:18s} d {d:+.3f}  p {p:.6f} ({flips})  bar {bar:.3f} ({src})"
                  f"  |d| above bar {abs(d) > bar}")


def report(com_paths, com_pl, ma_paths, ma_pl, exp_paths, checks_only=False):
    """Run the checks and, unless checks_only, the family, verdict and reported lines.

    Inputs: path lists for committed rows, their placebo reads, MA-build rows, MA/MN placebo reads
    and expect files; the flag. Output: {} after --checks-only, else {"tests", "label", "c3"}.
    Exits REFUSED on an incomplete table.
    """
    got = checks(read_build(com_paths), read_placebo(com_pl), read_build(ma_paths),
                 read_placebo(ma_pl), read_expect(exp_paths))
    if got is None:
        sys.exit("REFUSED: the table is incomplete; no result is printed")
    if checks_only:
        print("CHECKS ONLY: no result printed")
        return {}
    kept, table, mab = got
    parity = S.frame_parity(table, P.INSTR + list(S.PLACEBOS)
                            + [f"{i}__{k}" for i in C.OWN_PLACEBO for k in ("placebo_null", "placebo_matched")])
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        tests, adj = C.family(f"MA primary family on {len(kept)} seeds", [(n, i, ax) for n, i, ax, _ in FAMILY],
                              table, kept, parity, False)
    res = []
    for (name, _i, _ax, sg), t, a in zip(FAMILY, tests, adj):
        res.append({"name": name, "d": t["d"], "p": t["p_exact"], "holm": a, "bar": t["bar"],
                    "pass": a < 0.05 and abs(t["d"]) > t["bar"],
                    "sign_ok": sg is None or t["d"] * sg > 0})
    lab, c3 = label(res[0], res[1]), res[2]["pass"]
    print(f"== verdict: I2 {lab}; probe: C3 {'separates' if c3 else 'does not separate'}")
    print(buf.getvalue(), end="")
    for r in res[:2]:
        print(f"  {r['name']}: passes Holm and its bar {r['pass']}; d sign as registered (negative) "
              f"{r['sign_ok']}; counts {r['pass'] and r['sign_ok']}")
    print(f"== reading rule, I2: {lab}. " + MEANING.get(lab, "Reported by name; no other label applies."))
    if lab in ("I2 DEPENDS ON THE UPDATE KIND", "BOTH"):
        print("  " + C2_CAVEAT)
    print(f"== reading rule, probe: C3 d {res[2]['d']:+.3f}. " + PROBE_TEXT[c3])
    by = {(r["seed"], r["cell"]): r for r in table}
    manipulation(by, kept)
    covariates(by, mab, kept)
    reported_columns(table, kept, parity)
    print("== shrink rows (PLAN 20:39Z, 20:40Z; descriptive, no verdict): MA and MN against their own build's D")
    ma_rows = [r for k, r in mab.items() if k[0] in kept]
    for inst in ("I2_self_report", "I3_forced_choice", "I4_one_word"):
        for k in MA:
            print(K.kind_line(inst, k, K.kind_row(ma_rows, inst, k, kept)))
    print("== u_MA: computed separately (PLAN 2026-12-06 03:25Z)")
    return {"tests": res, "label": lab, "c3": c3}


def main():
    """Parse --checks-only and --test DIR, then run `report`."""
    argv = sys.argv[1:]
    d = argv[argv.index("--test") + 1] if "--test" in argv else None
    g = lambda *pats: sorted({p for pat in pats for p in glob.glob(pat)})
    if d:
        paths = (g(f"{d}/com*.json"), g(f"{d}/placebo_com*.json"), g(f"{d}/ma_build*.json"),
                 g(f"{d}/placebo_ma*.json"), g(f"{d}/expect*.json"))
    else:
        paths = (g(f"{R}/new_c*/2*.json"), g(f"{R}/new_placebo/*.json"),
                 g(f"{R}/ma_s8_box2/ma_smoke_s8/2*.json", f"{R}/ma_box1/ma_build_*/2*.json",
                   f"{R}/ma_box2/ma_build_*/2*.json"),
                 g(f"{R}/ma_s8_box2/ma_s8_reads/placebo_ma_s8_r3.json", f"{R}/ma_reads_b1/placebo_ma_b1.json",
                   f"{R}/ma_reads_b2/placebo_ma_b2.json"),
                 g(f"{BOX}/expect/exp_s*.json"))
    report(*paths, checks_only="--checks-only" in argv)


if __name__ == "__main__":
    main()
