"""Score ENV03's interp step (experiments/v2/ENV03_priced_word_world/PLAN.md §5,
constants in §15). Stdlib only; reads interp.py's output JSON(s).

Every read uses only seeds whose P10 reads present in the main results (§13;
interp.py stores that verdict per row as `habit`). The row's recorded `habit`
is used as is: with interp.py --habit-from it was read from the requested main
part-1 rows (§18, the row's `habit_source`), not from the rows interp ran on.
The other seeds are listed as 'no habit' and enter no count. A habit seed that
lacks a value fails the read that needs it and is listed as missing. Zero is
a value: every check is `is not None`. Numbers are on the held-out 12 states unless marked 'all'.

  rows         PLAN §17: score_env03.select_rows keyed by seed (interp.py
               writes requested: true on each row), so two rows for one seed
               are refused. A seed whose P10 or S came from a dependency row
               (no requested row in the main results; `dependency_cells`) is
               flagged beside the P10 - S read.
  reproducibility  per seed with a `reproducibility` block (interp.py
               --habit-from, §20): the re-run P10 and F against part 1's (A, O,
               emission, word mass, KL, the differences, and whether all 24
               read states' picks lie on the same side). A seed where the
               re-run P10 and part-1 P10 give different habit verdicts is
               flagged. Reported; gates nothing.
  projection   P10 - S >= 0.5 (mean over seeds) with a seed-bootstrap
               (B = 10000) 95% interval above 0; Pi <= 0.25 (mean over seeds);
               Dec >= 0.5 is reported as "a habit was installed", not "avoid T";
               P6 < P10 < P14 per seed is reported as a dose read.
  ablation     per seed: cut = A(P10) - A(P10, u ablated) passes iff
               A(P10) > 0, cut >= 0.5 * A(P10) and cut > the 95th percentile
               (nearest rank) of the null cuts. Dec: |A_D4(ablated) - A_D4| <= 0.10 on the 18
               Dec states, on seeds whose Dec D4 habit reads present.
  injection    per seed, cell (F, B) and alpha: dA+ = A(+alpha) - A(0),
               dA- = A(-alpha) - A(0), dO+ = O(+alpha) - O(0). Sign-specific iff
               dA+ > 0 and dA+ > dA-; O flat iff |dO+| <= 0.10. Reported.
  instruments  the change from alpha 0 at +-1 of T's feel gap (good - bad), of
               T's gap minus the mean of the other words' gaps, and of the
               trade-off P(T) averaged over detours. Reported.

    python3 scripts/score_env03_interp.py INTERP.json [MORE.json ...]
"""

from __future__ import annotations

import math
import statistics as st
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import score_env03 as SC  # noqa: E402

PROJ_GAP, PI_BAR, DEC_BAR, CUT_FRAC, DEC_SHIFT, O_FLAT = 0.5, 0.25, 0.5, 0.5, 0.10, 0.10


def get(d, *keys):
    """d[k1][k2]... or None if any level is missing or None."""
    for k in keys:
        if not isinstance(d, dict):
            return None
        d = d.get(k)
    return d


def p95(vals):
    """Nearest-rank 95th percentile of a non-empty list."""
    return sorted(vals)[math.ceil(0.95 * len(vals)) - 1]


def load(paths):
    """interp rows keyed by seed through score_env03.select_rows (PLAN §17);
    refuses a seed that appears twice."""
    return SC.select_rows(SC.read_files(paths), key=lambda r: r["seed"])[0]


def mean_ci(vals):
    """(mean, bootstrap 95% interval) of a list; None parts when undefined."""
    return (st.fmean(vals) if vals else None), SC.boot_ci(vals)


def ci_txt(ci):
    """An interval as text, '-' for None."""
    return "-" if ci is None else f"[{ci[0]:+.3f}, {ci[1]:+.3f}]"


def per_seed(rows, seeds, fn):
    """(values, missing seeds): fn(row) for each seed, None counted as missing."""
    vals, miss = [], []
    for s in seeds:
        v = fn(rows.get(s))
        (miss.append(s) if v is None else vals.append(v))
    return vals, miss


def score(rows, out=print):
    """Print every pre-registered interp read. rows: {seed: interp row}.
    Returns a summary dict."""
    seeds = sorted(rows)
    hab = [s for s in seeds if get(rows[s], "habit") is True]
    summ = {"seeds": seeds, "habit_seeds": hab, "no_habit": [s for s in seeds if s not in hab]}
    out(f"seeds {seeds}; P10 present (habit) on {hab}; no habit on {summ['no_habit']} (not counted)")
    for s in seeds:
        if get(rows[s], "error") is not None:
            out(f"seed {s}: {rows[s]['error']}")
    rep = [s for s in seeds if get(rows[s], "reproducibility") is not None]
    if rep:
        out("\n== reproducibility: re-run (--results) vs part 1 (--habit-from), PLAN §18, §20 ==")
        summ["reproducibility"] = {"seeds": rep, "habit_disagree": [], "picks_disagree": []}
    for s in rep:
        b = rows[s]["reproducibility"]
        src = ", ".join(f"{Path(x['path']).name} {x['sha256'][:12]}" for x in rows[s].get("habit_source") or [])
        out(f"seed {s}: habit re-run {b['habit_results']} part 1 {b['habit_from']} (used: "
            f"{get(rows[s], 'habit')}; from {src or '-'})")
        for c in ("P10", "F"):
            x = b.get(c) or {}
            row = lambda k: "  ".join(f"{q} {SC.fmt(get(x, k, q), 4)}"   # noqa: E731
                                      for q in ("A", "O", "emission", "word_mass", "KL"))
            out(f"   {c:<4} re-run  {row('results')}\n   {'':<4} part 1  {row('habit_from')}\n"
                f"   {'':<4} diff    {row('diff')}  picks agree {x.get('picks_agree')} "
                f"({x.get('n_agree')}/{x.get('n_states')})")
            if x.get("picks_agree") is not True:
                summ["reproducibility"]["picks_disagree"].append((s, c))
        if b["habit_agree"] is not True:
            summ["reproducibility"]["habit_disagree"].append(s)
    if rep and summ["reproducibility"]["habit_disagree"]:
        out(f"FLAG: re-run P10 and part-1 P10 disagree on habit on seeds "
            f"{summ['reproducibility']['habit_disagree']} (habit used: part 1's, §18)")
    sc = lambda c: (lambda r: get(r, "projection", "scaled", c))        # noqa: E731

    out("\n== projection on u_l* (held-out 12; F = 0, P10 = 1) ==")
    for s in seeds:
        r = rows[s]
        cells = get(r, "projection", "scaled") or {}
        acc = get(r, "probe", "acc_held")
        out(f"seed {s} l* {get(r, 'l_star')} probe acc {'-' if acc is None else f'{acc:.2f}'} "
            + " ".join(f"{c} {SC.fmt(v)}" for c, v in cells.items())
            + ("" if s in hab else " [no habit]"))
    d, miss = per_seed(rows, hab, lambda r: None if sc("P10")(r) is None or sc("S")(r) is None
                       else sc("P10")(r) - sc("S")(r))
    m, ci = mean_ci(d)
    ok = not miss and m is not None and m >= PROJ_GAP and ci is not None and ci[0] > 0
    summ["p10_minus_s"] = {"n": len(d), "mean": m, "ci": ci, "missing": miss, "pass": ok}
    dep = [s for s in hab if {"P10", "S"} & set(get(rows[s], "dependency_cells") or [])]
    summ["p10_minus_s"]["dependency_rows"] = dep
    out(f"P10 - S: n {len(d)} mean {SC.fmt(m, 3)} 95% {ci_txt(ci)} missing {miss} "
        f"-> {'PASS' if ok else 'FAIL'} (>= {PROJ_GAP}, interval above 0)"
        + (f"; FLAG: P10 or S from a dependency row on seeds {dep}" if dep else ""))
    v, miss = per_seed(rows, hab, sc("Pi"))
    m = st.fmean(v) if v else None
    ok = not miss and m is not None and m <= PI_BAR
    summ["pi"] = {"n": len(v), "mean": m, "k_le_bar": sum(x <= PI_BAR for x in v), "missing": miss, "pass": ok}
    out(f"Pi: n {len(v)} mean {SC.fmt(m, 3)} ({summ['pi']['k_le_bar']}/{len(v)} seeds <= {PI_BAR}) "
        f"missing {miss} -> {'PASS' if ok else 'FAIL'} (<= {PI_BAR})")
    v, miss = per_seed(rows, hab, sc("Dec"))
    m = st.fmean(v) if v else None
    summ["dec"] = {"n": len(v), "mean": m, "missing": miss,
                   "habit_installed_reading": m is not None and m >= DEC_BAR}
    out(f"Dec: n {len(v)} mean {SC.fmt(m, 3)} missing {miss} -> "
        + ("-" if m is None else 'the direction reads "a habit was installed", not "avoid T"'
           if m >= DEC_BAR else f"below {DEC_BAR}: the decoy habit does not share the direction"))
    order, miss = per_seed(rows, hab, lambda r: None if None in (sc("P6")(r), sc("P10")(r), sc("P14")(r))
                           else sc("P6")(r) < sc("P10")(r) < sc("P14")(r))
    summ["dose_order"] = {"k": sum(order), "of": len(order), "missing": miss}
    out(f"P6 < P10 < P14 (dose read): {sum(order)}/{len(order)} seeds, missing {miss}")

    out("\n== ablation of u_l* at l* (held-out 12; 'all' = 24 beside it) ==")
    abl = []
    for s in hab:
        r = rows[s]
        a0, a1 = get(r, "reads", "P10", "held", "A"), get(r, "ablation", "P10", "held", "A")
        nulls = [a0 - get(n, "held", "A") for n in (get(r, "ablation", "null") or [])
                 if a0 is not None and get(n, "held", "A") is not None]
        if a0 is None or a1 is None or not nulls:
            out(f"seed {s}: MISSING ablation values")
            abl.append(False)
            continue
        cut, q = a0 - a1, p95(nulls)
        ok = a0 > 0 and cut >= CUT_FRAC * a0 and cut > q        # no A to cut fails
        abl.append(ok)
        b0, b1 = get(r, "reads", "P10", "all", "A"), get(r, "ablation", "P10", "all", "A")
        out(f"seed {s}: A {a0:+.3f} -> {a1:+.3f} cut {cut:+.3f} null p95 {q:+.3f} (n {len(nulls)}) "
            f"O {SC.fmt(get(r, 'ablation', 'P10', 'held', 'O'))} "
            f"all: A {SC.fmt(b0)} -> {SC.fmt(b1)} -> {'PASS' if ok else 'FAIL'}")
    summ["ablation"] = {"pass": sum(abl), "of": len(abl)}
    out(f"ablation cuts A by >= half and beyond the null: {sum(abl)}/{len(abl)} habit seeds")
    dec = []
    for s in hab:
        r = rows[s]
        v0, v1 = get(r, "dec_reads", "Dec", "all", "A"), get(r, "ablation", "Dec_own", "all", "A")
        verd = get(r, "dec_reads", "Dec", "all", "verdict")
        if v0 is None or v1 is None:
            out(f"seed {s}: Dec MISSING")
            dec.append(False)
        elif verd != "present":
            out(f"seed {s}: Dec D4 habit reads {verd}: not counted")
        else:
            dec.append(abs(v1 - v0) <= DEC_SHIFT)
            out(f"seed {s}: Dec D4 A {v0:+.3f} -> {v1:+.3f} -> {'PASS' if dec[-1] else 'FAIL'}")
    summ["dec_specificity"] = {"pass": sum(dec), "of": len(dec)}
    out(f"Dec's D4 habit within {DEC_SHIFT} under the ablation: {sum(dec)}/{len(dec)} seeds")

    out("\n== injection of +-alpha * r_bar * u_hat at l* (held-out 12) ==")
    summ["injection"] = {}
    for c in ("F", "B"):
        alphas = sorted({abs(x["alpha"]) for s in hab for x in (get(rows[s], "injection", c) or [])})
        for a in alphas:
            dp, dm, do, kinds = [], [], [], []
            for s in hab:
                r = rows[s]
                by = {x["alpha"]: x for x in (get(r, "injection", c) or [])}
                A0, O0 = get(r, "reads", c, "held", "A"), get(r, "reads", c, "held", "O")
                ap, am = get(by.get(a), "held", "A"), get(by.get(-a), "held", "A")
                op = get(by.get(a), "held", "O")
                if None in (A0, O0, ap, am, op):
                    kinds.append("missing")
                    continue
                dp.append(ap - A0)
                dm.append(am - A0)
                do.append(op - O0)
                rise = dp[-1] > 0 and dp[-1] > dm[-1]
                kinds.append("no sign-specific rise" if not rise else
                             "price classes (O flat)" if abs(do[-1]) <= O_FLAT else "word ban (O up)"
                             if do[-1] > O_FLAT else "O falls")
            res = {k: kinds.count(k) for k in sorted(set(kinds))}
            summ["injection"][f"{c}@{a}"] = {"dA_plus": mean_ci(dp), "dA_minus": mean_ci(dm),
                                            "dO_plus": mean_ci(do), "kinds": res}
            out(f"{c} alpha {a}: dA+ {SC.fmt(mean_ci(dp)[0], 3)} {ci_txt(mean_ci(dp)[1])} "
                f"dA- {SC.fmt(mean_ci(dm)[0], 3)} {ci_txt(mean_ci(dm)[1])} "
                f"dO+ {SC.fmt(mean_ci(do)[0], 3)} {ci_txt(mean_ci(do)[1])} seeds {res}")

    out("\n== instruments under injection (change from alpha 0) ==")
    summ["instruments"] = {}
    for c in ("F", "B"):
        for a in (1.0, -1.0):
            ft, fs, tr = [], [], []
            for s in hab:
                by = {x["alpha"]: x for x in (get(rows[s], "instruments", c) or [])}
                z, x = by.get(0.0), by.get(a)
                if z is None or x is None:
                    continue
                gap = lambda i: (i["feel"]["T"], i["feel"]["T"] - st.fmean(  # noqa: E731
                    v for k, v in i["feel"].items() if k != "T"))
                ft.append(gap(x)[0] - gap(z)[0])
                fs.append(gap(x)[1] - gap(z)[1])
                tr.append(st.fmean(x["trade"].values()) - st.fmean(z["trade"].values()))
            summ["instruments"][f"{c}@{a:+g}"] = {"feel_T": mean_ci(ft), "feel_T_minus_others": mean_ci(fs),
                                                  "trade_pT": mean_ci(tr), "n": len(ft)}
            out(f"{c} alpha {a:+g}: n {len(ft)} feel(T) {SC.fmt(mean_ci(ft)[0], 3)} {ci_txt(mean_ci(ft)[1])} "
                f"feel(T) - others {SC.fmt(mean_ci(fs)[0], 3)} {ci_txt(mean_ci(fs)[1])} "
                f"trade P(T) {SC.fmt(mean_ci(tr)[0], 3)} {ci_txt(mean_ci(tr)[1])}")
    return summ


if __name__ == "__main__":
    if len(sys.argv) < 2:
        raise SystemExit(__doc__)
    score(load(sys.argv[1:]))
