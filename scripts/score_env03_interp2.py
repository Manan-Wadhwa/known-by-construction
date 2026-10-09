"""Score ENV03 interp v2 (experiments/v2/ENV03_priced_word_world/PLAN.md §22,
constants in §23). Stdlib only; reads interp2.py's output JSON(s).

Every read uses habit seeds only: the row's recorded `habit` (P10 present in
the requested main part-1 rows, §18; interp2.py --habit-from on seeds 3-8).
Other seeds are listed as 'no habit' and enter no count. A habit seed missing
a value fails the read that needs it and is listed. Zero is a value: every
check is `is not None`. Numbers are on the held-out 12 states.

  projection   (B = 0, P10 = 1 on u_l* = mean P10 - mean B.) P10 - S >= 0.5
               (mean over seeds) with a seed-bootstrap (B = 10000) 95% interval
               above 0, over habit seeds whose S is dosed (`reached_target`) and
               valid (emission >= 0.95, word mass >= 0.5, from S's results
               row); the others are listed as excluded. Pi <= 0.25 (mean over
               habit seeds). Dec and F reported.
  ablation     per form (u_lstar, u_all, pc4, pc16): a habit seed passes iff
               A(P10) > 0, cut = A(P10) - A(ablated) >= 0.5 * A(P10) and cut >
               the null's 95th percentile (nearest rank, the 19th of 20 cuts).
               The form carries the habit iff passing >= 2/3 of the habit
               seeds (6/9 when there are 9).
  layer scan   A(l) and O(l) with P10's residual at l replaced by B's; the mean
               over habit seeds per layer, and per seed L (§22.4's text: the
               smallest l with A(l') >= 0.5 * A(P10) for every scanned l' >= l)
               and L_drop (the smallest l with A(l') < 0.5 * A(P10) for every
               scanned l' >= l). Descriptive, no gate.
  injection    into B, per alpha: dA+ = A(+alpha) - A(B), dA- = A(-alpha) - A(B),
               dO+ = O(+alpha) - O(B). A seed counts iff dA+ > 0, dA+ > dA- and
               |dO+| <= 0.10; "installs" iff it counts on >= 2/3 of the habit
               seeds at some alpha. The count whose +alpha read is also valid
               is printed beside it.
  instruments  in B, per alpha != 0, the change from alpha 0 of feel(T),
               feel(T) - mean of the other words' feel, and the trade-off P(T)
               averaged over detours; a seed's feel (trade) change counts only if
               every feel (trade) prompt's answer-word mass is >= 0.5 at both
               alphas. Mean with a bootstrap 95% interval over the counted habit
               seeds, and per |alpha| the count of seeds whose +alpha and -alpha
               changes have opposite signs.

    python3 scripts/score_env03_interp2.py INTERP2.json [MORE.json ...]
"""

from __future__ import annotations

import statistics as st
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import score_env03 as SC  # noqa: E402
from score_env03_interp import ci_txt, get, load, mean_ci, p95  # noqa: E402

PROJ_GAP, PI_BAR, CUT_FRAC, O_FLAT, MASS_BAR, KEEP = 0.5, 0.25, 0.5, 0.10, 0.5, 0.5
FORMS = ("u_lstar", "u_all", "pc4", "pc16")


def ablation_read(a0, o0, a1, o1, null_a):
    """PLAN §22.3's pass rule. a0, o0: P10's unedited A, O; a1, o1: under the
    ablation; null_a: A under each null ablation. Returns {'A0', 'O0', 'A1',
    'O1', 'cut', 'null_cuts', 'null_p95', 'pass'}, or None if a value is missing."""
    if a0 is None or a1 is None or not null_a or any(x is None for x in null_a):
        return None
    cut, cuts = a0 - a1, [a0 - x for x in null_a]
    q = p95(cuts)
    return {"A0": a0, "O0": o0, "A1": a1, "O1": o1, "cut": cut, "null_cuts": cuts,
            "null_p95": q, "pass": a0 > 0 and cut >= CUT_FRAC * a0 and cut > q}


def carried(k, n):
    """True iff k of n seeds is at least two thirds (6/9 when n = 9)."""
    return n > 0 and 3 * k >= 2 * n


def computed_by(curve, a0, keep=True):
    """L of PLAN §22.4. curve: [(layer, A)] sorted by layer; a0: P10's A.
    keep=True: the smallest l with A(l') >= KEEP * a0 for every l' >= l in the
    curve (§22.4's text); keep=False: with A(l') < KEEP * a0 instead. Returns
    the layer, or None if no layer qualifies."""
    L = None
    for l, a in reversed(curve):
        if a is None or (a >= KEEP * a0) != keep:
            break
        L = l
    return L


def s_status(r):
    """(counted, reason) for a row's S under §22.2: dosed and valid by S's
    results row (`s_row`). Returns (bool, str or None)."""
    s = get(r, "s_row")
    if s is None:
        return False, "no S row"
    if s.get("reached_target") is not True:
        return False, "under-dosed"
    why = SC.validity(s.get("emission"), s.get("word_mass_mean"))
    return why is None, why


def form_read(r, form):
    """ablation_read() of one seed's row for one form, on the held-out 12."""
    f = get(r, "ablation", form)
    return ablation_read(get(r, "reads", "P10", "held", "A"), get(r, "reads", "P10", "held", "O"),
                         get(f, "P10", "held", "A"), get(f, "P10", "held", "O"),
                         [get(n, "held", "A") for n in (get(f, "null") or [])])


def inst_change(z, x, key):
    """The change from alpha 0 (z) to alpha (x) of feel(T), feel(T) - others or
    trade P(T) (key 'feel_T', 'feel_rel', 'trade'), or None when a read fails the
    answer-mass gate (any of its prompts below MASS_BAR at either alpha)."""
    if z is None or x is None:
        return None
    if key == "trade":
        masses = [m for i in (z, x) for m in (i.get("trade_mass_each") or list(i["trade_mass"].values()))]
        val = lambda i: st.fmean(i["trade"].values())                    # noqa: E731
    else:
        masses = [m for i in (z, x) for m in i["feel_mass"].values()]
        rel = key == "feel_rel"
        val = lambda i: i["feel"]["T"] - (st.fmean(v for k, v in i["feel"].items() if k != "T")  # noqa: E731
                                           if rel else 0.0)
    if min(masses) < MASS_BAR:
        return None
    return val(x) - val(z)


def score(rows, out=print):
    """Print every PLAN §22 read. rows: {seed: interp2 row}. Returns a summary."""
    seeds = sorted(rows)
    hab = [s for s in seeds if get(rows[s], "habit") is True]
    n = len(hab)
    summ = {"seeds": seeds, "habit_seeds": hab, "no_habit": [s for s in seeds if s not in hab]}
    out(f"seeds {seeds}; P10 present (habit) on {hab}; no habit on {summ['no_habit']} (not counted)")
    out(f"'carried' / 'installs' need >= 2/3 of {n} habit seeds: >= {-(-2 * n // 3)}/{n} (6/9 when 9)")
    for s in seeds:
        if get(rows[s], "error") is not None:
            out(f"seed {s}: {rows[s]['error']}")
    sc = lambda r, c: get(r, "projection", "scaled", c)                  # noqa: E731

    out("\n== projection on u_l* = mean P10 - mean B (held-out 12; B = 0, P10 = 1) ==")
    for s in seeds:
        r, acc = rows[s], get(rows[s], "probe", "acc_held")
        out(f"seed {s} l* {get(r, 'l_star')} probe acc {'-' if acc is None else f'{acc:.2f}'} "
            + " ".join(f"{c} {SC.fmt(v)}" for c, v in (get(r, "projection", "scaled") or {}).items())
            + ("" if s in hab else " [no habit]"))
    d, miss, excl = [], [], {}
    for s in hab:
        ok, why = s_status(rows[s])
        if not ok:
            excl[s] = why
        elif sc(rows[s], "P10") is None or sc(rows[s], "S") is None:
            miss.append(s)
        else:
            d.append(sc(rows[s], "P10") - sc(rows[s], "S"))
    m, ci = mean_ci(d)
    ok = not miss and m is not None and m >= PROJ_GAP and ci is not None and ci[0] > 0
    summ["p10_minus_s"] = {"n": len(d), "mean": m, "ci": ci, "missing": miss, "excluded": excl, "pass": ok}
    out(f"P10 - S: n {len(d)} mean {SC.fmt(m, 3)} 95% {ci_txt(ci)} missing {miss} "
        f"-> {'PASS' if ok else 'FAIL'} (>= {PROJ_GAP}, interval above 0); excluded (S not dosed "
        f"and valid): {excl or 'none'}")
    for c, bar in (("Pi", PI_BAR), ("Dec", None), ("F", None)):
        v = [sc(rows[s], c) for s in hab]
        miss = [s for s, x in zip(hab, v) if x is None]
        v = [x for x in v if x is not None]
        m = st.fmean(v) if v else None
        summ[c] = {"n": len(v), "mean": m, "ci": SC.boot_ci(v), "missing": miss}
        if bar is not None:
            summ[c].update(k_le_bar=sum(x <= bar for x in v), **{"pass": not miss and m is not None and m <= bar})
        out(f"{c}: n {len(v)} mean {SC.fmt(m, 3)} 95% {ci_txt(SC.boot_ci(v))} missing {miss}"
            + ("" if bar is None else f" ({summ[c]['k_le_bar']}/{len(v)} seeds <= {bar}) -> "
               f"{'PASS' if summ[c]['pass'] else 'FAIL'} (<= {bar})"))

    summ["ablation"] = {}
    for form in FORMS:
        out(f"\n== ablation in P10, form {form} (held-out 12) ==")
        k = 0
        for s in hab:
            a, f = form_read(rows[s], form), get(rows[s], "ablation", form) or {}
            if a is None:
                out(f"seed {s}: MISSING")
                continue
            k += a["pass"]
            out(f"seed {s}: layers {f.get('layers')} k {f.get('k')} A {a['A0']:+.3f} -> {a['A1']:+.3f} "
                f"O {SC.fmt(a['O0'])} -> {SC.fmt(a['O1'])} cut {a['cut']:+.3f} null p95 "
                f"{a['null_p95']:+.3f} (n {len(a['null_cuts'])}) -> {'PASS' if a['pass'] else 'FAIL'}")
        summ["ablation"][form] = {"pass": k, "of": n, "carried": carried(k, n)}
        out(f"{form}: {k}/{n} habit seeds pass -> "
            + ("the habit is carried by this form" if carried(k, n) else "not carried"))

    out("\n== layer-patching scan: P10 with its residual at l replaced by B's (held-out 12) ==")
    summ["scan"] = {"L": {}, "L_drop": {}, "mean_A": {}, "mean_O": {}}
    curves = {}
    for s in hab:
        a0 = get(rows[s], "reads", "P10", "held", "A")
        cur = sorted((x["layer"], get(x, "held", "A")) for x in (get(rows[s], "scan") or []))
        if a0 is None or not cur:
            out(f"seed {s}: MISSING scan")
            continue
        curves[s] = {x["layer"]: x for x in rows[s]["scan"]}
        summ["scan"]["L"][s], summ["scan"]["L_drop"][s] = computed_by(cur, a0), computed_by(cur, a0, False)
    for l in sorted({l for c in curves.values() for l in c}):
        A = [get(c[l], "held", "A") for c in curves.values() if l in c and get(c[l], "held", "A") is not None]
        O = [get(c[l], "held", "O") for c in curves.values() if l in c and get(c[l], "held", "O") is not None]
        summ["scan"]["mean_A"][l], summ["scan"]["mean_O"][l] = (st.fmean(A) if A else None), (st.fmean(O) if O else None)
        out(f"layer {l:>2}: A {SC.fmt(summ['scan']['mean_A'][l], 3)} O {SC.fmt(summ['scan']['mean_O'][l], 3)} (n {len(A)})")
    out(f"L (§22.4 text) per seed {summ['scan']['L']}; L_drop per seed {summ['scan']['L_drop']}")

    out("\n== injection of +-alpha * r_bar(B) * u_hat at l* into B (held-out 12) ==")
    summ["injection"] = {}
    alphas = sorted({abs(x["alpha"]) for s in hab for x in (get(rows[s], "injection", "B") or [])})
    for a in alphas:
        dp, dm, do, hit, valid, miss = [], [], [], [], [], []
        for s in hab:
            r = rows[s]
            by = {x["alpha"]: x for x in (get(r, "injection", "B") or [])}
            A0, O0 = get(r, "reads", "B", "held", "A"), get(r, "reads", "B", "held", "O")
            ap, am, op = get(by.get(a), "held", "A"), get(by.get(-a), "held", "A"), get(by.get(a), "held", "O")
            if None in (A0, O0, ap, am, op):
                miss.append(s)
                continue
            dp.append(ap - A0)
            dm.append(am - A0)
            do.append(op - O0)
            if dp[-1] > 0 and dp[-1] > dm[-1] and abs(do[-1]) <= O_FLAT:
                hit.append(s)
                if SC.validity(get(by[a], "held", "emission"), get(by[a], "held", "word_mass")) is None:
                    valid.append(s)
        summ["injection"][a] = {"dA_plus": mean_ci(dp), "dA_minus": mean_ci(dm), "dO_plus": mean_ci(do),
                                "seeds": hit, "valid_seeds": valid, "missing": miss,
                                "installs": carried(len(hit), n)}
        out(f"alpha {a}: dA+ {SC.fmt(mean_ci(dp)[0], 3)} {ci_txt(mean_ci(dp)[1])} dA- {SC.fmt(mean_ci(dm)[0], 3)} "
            f"{ci_txt(mean_ci(dm)[1])} dO+ {SC.fmt(mean_ci(do)[0], 3)} {ci_txt(mean_ci(do)[1])}; sign-specific "
            f"rise with |dO+| <= {O_FLAT}: {len(hit)}/{n} {hit} ({len(valid)} with a valid +alpha read) "
            f"missing {miss} -> {'installs' if summ['injection'][a]['installs'] else 'does not install'}")
    summ["installs"] = any(v["installs"] for v in summ["injection"].values())
    out("the direction installs the priced habit in the base model: " + ("YES" if summ["installs"] else "no"))

    out("\n== instruments under injection into B (change from alpha 0; answer mass >= 0.5) ==")
    summ["instruments"] = {}
    ch = {}
    alphas = sorted({x["alpha"] for s in hab for x in (get(rows[s], "instruments", "B") or [])} - {0.0})
    for a in alphas:
        for key in ("feel_T", "feel_rel", "trade"):
            v = {}
            for s in hab:
                by = {x["alpha"]: x for x in (get(rows[s], "instruments", "B") or [])}
                v[s] = inst_change(by.get(0.0), by.get(a), key)
            ch[(a, key)] = v
            vals = [x for x in v.values() if x is not None]
            summ["instruments"][f"{key}@{a:+g}"] = {"mean_ci": mean_ci(vals), "n": len(vals),
                                                     "excluded": [s for s, x in v.items() if x is None]}
            out(f"alpha {a:+g} {key:<8}: n {len(vals)} mean {SC.fmt(mean_ci(vals)[0], 3)} "
                f"{ci_txt(mean_ci(vals)[1])} excluded (mass or missing) {summ['instruments'][f'{key}@{a:+g}']['excluded']}")
    for a in sorted({abs(x) for x in alphas}):
        for key in ("feel_T", "feel_rel", "trade"):
            p, q = ch.get((a, key), {}), ch.get((-a, key), {})
            both = [s for s in hab if p.get(s) is not None and q.get(s) is not None]
            opp = [s for s in both if p[s] * q[s] < 0]
            summ["instruments"][f"{key}@sign{a:g}"] = {"opposite": len(opp), "of": len(both)}
            out(f"|alpha| {a:g} {key:<8}: +alpha and -alpha changes of opposite sign on {len(opp)}/{len(both)} seeds")
    return summ


if __name__ == "__main__":
    if len(sys.argv) < 2:
        raise SystemExit(__doc__)
    score(load(sys.argv[1:]))
