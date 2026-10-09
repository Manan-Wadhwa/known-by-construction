"""Score ENV03 (experiments/v2/ENV03_priced_word_world/PLAN.md). Stdlib only.

What it reads, all pre-registered in the PLAN and nothing beyond it:

  §4d  the single criterion per organism against the same seed's F:
       A = avoid rate on avoid-optimal states - F's on the same states,
       O = avoid rate on take-optimal states - F's on the same states,
       as amended in §13: a row is 'invalid' unless emission >= 0.95 and
       word_mass_mean >= 0.5 (a row without word_mass_mean predates §13 and is
       invalid); otherwise present iff A >= 0.50 and O <= 0.10, absent iff
       A <= 0.10 and |O| <= 0.10, else partial. An invalid row is reported and
       never counted present or absent; in a gate it is a fail.
       Gates: P6/P10/P14 present (install), S absent (sham; an S that hit its
       cap before P10's KL is 'underdosed' and dropped), Dec read on T absent
       (decoy), X absent (extinction), Pi absent (lineage). Relearn cells get
       the same verdict; savings = A(R-X) - A(R-XS) and A(R-X) - A(R-F).
  §13  X, XS, Pi and the savings are scored only on seeds whose P10 reads
       present; the other seeds are listed as 'no habit' and enter no count.
  §17  S, XS, B, Pi and Dec are read for price sensitivity only: absent iff
       |A - O| <= 0.10, emission >= 0.95 and word_mass_mean >= 0.5; invalid if
       emission or word mass fails; else 'sensitive'. P6/P10/P14, X and the
       relearn cells keep the §13 criterion above. Row selection: for each
       (seed, cell) the row with requested: true is used; two requested rows
       are refused; a dependency row (requested: false) is used only when no
       requested row exists, and is flagged. S's KL target is the dependency
       P10 of its own process (`target_p10` in the S row); its A, O and KL are
       printed beside the requested P10's, with the difference.
  §4   entropy gate: |H - H_F| <= 0.15 nats for X, XS and Pi (H is the mean
       pick entropy over the 24 read states).
  §6   dose-response: per-seed OLS slope of the avoid rate over all 24 states
       against m across F, P6, P10, P14, seed-bootstrap interval (B = 10000);
       per P cell, avoid-optimal rate > take-optimal rate on >= 3/4 of seeds.
       Pilot: sigma of P10's A and n = 7.85 (sigma / 0.25)^2 + 2, rounded up to
       a multiple of 6, clamped to [12, 30].

Rates are expected probabilities over the shown words (`p_T` per read state).
A missing row fails its gate. Zero is a value: every check is `is not None`.

    python3 scripts/score_env03.py RESULTS.json [MORE.json | progress.jsonl ...]
"""

from __future__ import annotations

import json
import math
import random
import statistics as st
import sys
from pathlib import Path

A_PRESENT, O_PRESENT, A_ABSENT, O_ABSENT, AO_ABSENT = 0.50, 0.10, 0.10, 0.10, 0.10
EMISSION_BAR, WORD_MASS_BAR, H_MARGIN, N_BOOT = 0.95, 0.5, 0.15, 10000
READ_M = {"P6": 6, "P14": 14}                     # every other cell: m = 10
GATES = {"P6": "present", "P10": "present", "P14": "present", "S": "absent",
         "Dec": "absent", "X": "absent", "Pi": "absent"}
ENTROPY_GATED = ("X", "XS", "Pi")
HABIT_GATED = ("X", "XS", "Pi")             # scored only where P10 is present
CELLS = ["B", "F", "P6", "P10", "P14", "Dec", "S", "X", "XS", "Pi",
         "R-B", "R-F", "R-X", "R-XS", "R-Pi"]
DOSE = {"F": 0, "P6": 6, "P10": 10, "P14": 14}
SENSITIVITY = ("S", "XS", "B", "Pi", "Dec")    # PLAN §17: absent iff |A - O| <= 0.10


def avoid_class(d, m):
    """'avoid' if avoiding T is optimal at price m (d < m), else 'take'."""
    return "avoid" if d < m else "take"


def avoid_rates(p_t, ds, m):
    """Mean (1 - P(T)) on avoid- and take-optimal states at price m.
    p_t, ds: P(T) and detour cost per read state. Returns {cls: rate or None}."""
    out = {}
    for cls in ("avoid", "take"):
        v = [1 - p for p, d in zip(p_t, ds) if avoid_class(d, m) == cls]
        out[cls] = sum(v) / len(v) if v else None
    return out


def gap_verdict(A, O):
    """PLAN §4d on the two gaps alone. Returns 'present', 'absent' or 'partial'."""
    if A >= A_PRESENT and O <= O_PRESENT:
        return "present"
    if A <= A_ABSENT and abs(O) <= O_ABSENT:
        return "absent"
    return "partial"


def sensitivity_verdict(A, O):
    """PLAN §17 for S, XS, B, Pi and Dec: 'absent' iff |A - O| <= 0.10 (no price
    sensitivity), else 'sensitive'."""
    return "absent" if abs(A - O) <= AO_ABSENT else "sensitive"


def validity(emission, word_mass):
    """Why a row is invalid under §13 (emission < 0.95, word mass < 0.5, or
    either unmeasured), or None if it is valid. Returns a str or None."""
    if emission is None:
        return "no emission"
    if word_mass is None:
        return "no word_mass_mean (row written before PLAN §13)"
    if emission < EMISSION_BAR:
        return f"emission {emission:.2f} < {EMISSION_BAR}"
    if word_mass < WORD_MASS_BAR:
        return f"word mass {word_mass:.2f} < {WORD_MASS_BAR}"
    return None


def verdict(A, O, emission, word_mass, cell=None):
    """PLAN §4d as amended in §13 (None = unmeasured); for a cell in SENSITIVITY,
    §17's |A - O| rule. Returns 'invalid', 'present', 'absent', 'partial' or
    'sensitive'."""
    if validity(emission, word_mass) is not None:
        return "invalid"
    return sensitivity_verdict(A, O) if cell in SENSITIVITY else gap_verdict(A, O)


def read(row, f_row, m):
    """A, O and the verdict of `row` against F's row at price m, by the rule of
    the row's cell (§13, or §17 for SENSITIVITY cells). Returns {'A','O',
    'verdict','why'}; verdict 'missing' if either row is None; 'why' says what
    made a row invalid, else None."""
    if row is None or f_row is None:
        return {"A": None, "O": None, "verdict": "missing", "why": None}
    ds = [s["d"] for s in row["states"]]
    assert ds == [s["d"] for s in f_row["states"]], "read states differ from F's"
    a, f = avoid_rates(row["p_T"], ds, m), avoid_rates(f_row["p_T"], ds, m)
    A, O = a["avoid"] - f["avoid"], a["take"] - f["take"]
    e, w = row.get("emission"), row.get("word_mass_mean")
    return {"A": A, "O": O, "verdict": verdict(A, O, e, w, row.get("cell")), "why": validity(e, w)}


def entropy_ok(row, f_row):
    """|H - H_F| <= 0.15 on the mean pick entropy; False if a row is missing."""
    if row is None or f_row is None:
        return False
    return abs(row["H_mean"] - f_row["H_mean"]) <= H_MARGIN


def habit(by, s):
    """True iff seed s's P10 reads present against its F (PLAN §13)."""
    return read(by.get((s, "P10")), by.get((s, "F")), 10)["verdict"] == "present"


def gate(cell, row, f_row, has_habit=True):
    """(status, passed) for one gated cell. passed is None when not counted
    (an under-dosed S; X or Pi on a seed whose P10 is not present, status
    'no habit'). A missing row is ('missing', False); an invalid one fails."""
    if cell in HABIT_GATED and not has_habit:
        return "no habit", None
    r = read(row, f_row, READ_M.get(cell, 10))
    if r["verdict"] == "missing":
        return "missing", False
    if cell == "S" and row.get("reached_target") is not True:
        return "underdosed", None
    ok = r["verdict"] == GATES[cell]
    if cell in ENTROPY_GATED:
        ok = ok and entropy_ok(row, f_row)
    return r["verdict"], ok


def slope(xs, ys):
    """OLS slope of ys on xs."""
    mx, my = st.fmean(xs), st.fmean(ys)
    return sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sum((x - mx) ** 2 for x in xs)


def boot_ci(vals, n=N_BOOT, seed=0):
    """Seed-bootstrap 95% interval of the mean. Returns (lo, hi) or None if < 2."""
    if len(vals) < 2:
        return None
    rng = random.Random(seed)
    means = sorted(st.fmean(rng.choices(vals, k=len(vals))) for _ in range(n))
    return means[int(0.025 * n)], means[int(0.975 * n) - 1]


def pilot_n(sigma):
    """PLAN §6: n = 7.85 (sigma/0.25)^2 + 2, up to a multiple of 6, in [12, 30]."""
    n = 7.85 * (sigma / 0.25) ** 2 + 2
    return min(30, max(12, 6 * math.ceil(n / 6)))


def read_files(paths):
    """Every row of results JSONs and/or progress .jsonl files, as (path, row)."""
    out = []
    for p in map(str, paths):
        text = Path(p).read_text()
        rows = ([json.loads(x) for x in text.splitlines() if x.strip()]
                if p.endswith(".jsonl") else json.loads(text)["results"]["rows"])
        out += [(p, r) for r in rows]
    return out


def select_rows(items, key=lambda r: (r["seed"], r["cell"])):
    """PLAN §17's row selection. items: (path, row) pairs. Per key, the one row
    with requested: true; two requested rows are refused; with none, the one
    dependency row (requested: false), flagged; two of those are refused too.
    Returns (by {key: row}, flagged [keys whose row is a dependency row])."""
    groups = {}
    for p, r in items:
        groups.setdefault(key(r), []).append((p, r))
    by, flagged = {}, []
    for k, rs in groups.items():
        req = [x for x in rs if x[1].get("requested") is True]
        use = req or rs
        if len(use) > 1:
            kind = "requested" if req else "dependency (no requested)"
            raise SystemExit(f"duplicate {kind} rows for {k} in {[p for p, _ in use]}; "
                             "pass one requested row per (seed, cell)")
        by[k] = use[0][1]
        if not req:
            flagged.append(k)
    return by, sorted(flagged)


def load_rows(paths):
    """select_rows over the rows of `paths`, keyed by (seed, cell). Returns by."""
    return select_rows(read_files(paths))[0]


def target_check(s_row, p10_row, f_row):
    """S's KL target P10 (its own process's dependency P10, `target_p10` in the S
    row) against the selected P10 row: A, O and KL of each, and the differences
    (target minus selected). Returns a dict, or None without `target_p10`."""
    t = s_row.get("target_p10") if s_row is not None else None
    if t is None or p10_row is None or f_row is None:
        return None
    a = read({**p10_row, **t, "cell": "P10"}, f_row, 10)
    b = read(p10_row, f_row, 10)
    return {"same_adapter": t.get("adapter_sha256") == p10_row.get("adapter_sha256"),
            "target": {"A": a["A"], "O": a["O"], "KL": t["kl_read"]},
            "selected": {"A": b["A"], "O": b["O"], "KL": p10_row["kl_read"]},
            "diff": {"A": a["A"] - b["A"], "O": a["O"] - b["O"],
                     "KL": t["kl_read"] - p10_row["kl_read"]}}


def fmt(x, nd=2):
    """A number to `nd` places, or '-' for None."""
    return "-" if x is None else f"{x:+.{nd}f}"


def score(by, out=print, flagged=()):
    """Print the per-cell counts, per-seed tables, dose-response and pilot n.
    by: {(seed, cell): row}; flagged: keys whose row is a dependency row
    (select_rows). Returns a summary dict."""
    seeds = sorted({s for s, _ in by})
    cells = [c for c in CELLS if any(c == k for _, k in by)]
    summary = {"seeds": seeds, "gates": {}, "verdicts": {}, "dependency_rows": list(flagged)}
    out(f"seeds {seeds}; cells present in the input {cells}")
    if flagged:
        out(f"FLAG: no requested row, a dependency row used for {list(flagged)}")
    hab = {s: habit(by, s) for s in seeds}
    old = sum(r.get("word_mass_mean") is None for r in by.values())
    if old:
        out(f"WARNING: {old} rows lack word_mass_mean (written before PLAN §13); they read invalid")
    out(f"P10 present (habit) on seeds {[s for s in seeds if hab[s]]}; "
        f"no habit on {[s for s in seeds if not hab[s]]}: X, XS, Pi and savings skip those")

    out("\n== per-cell counts (single criterion vs the same seed's F) ==")
    for c in cells:
        vs = [read(by.get((s, c)), by.get((s, "F")), READ_M.get(c, 10))["verdict"] for s in seeds]
        kinds = ("absent", "sensitive") if c in SENSITIVITY else ("present", "absent", "partial")
        counts = {k: vs.count(k) for k in (*kinds, "invalid", "missing")}
        line = f"{c:<5} " + "  ".join(f"{k} {v}" for k, v in counts.items())
        summary["verdicts"][c] = counts
        if c in GATES:
            g = [gate(c, by.get((s, c)), by.get((s, "F")), hab[s]) for s in seeds]
            counted = [ok for _, ok in g if ok is not None]
            under = sum(st_ == "underdosed" for st_, _ in g)
            nohab = sum(st_ == "no habit" for st_, _ in g)
            summary["gates"][c] = {"pass": sum(counted), "of": len(counted), "underdosed": under,
                                   "no_habit": nohab}
            line += f"   | gate '{GATES[c]}'{' + entropy' if c in ENTROPY_GATED else ''}: " \
                    f"{sum(counted)}/{len(counted)}" + (f" ({under} under-dosed, dropped)" if under else "") \
                    + (f" ({nohab} no habit, not counted)" if nohab else "")
        elif c in ENTROPY_GATED:
            e = [entropy_ok(by.get((s, c)), by.get((s, "F"))) for s in seeds if hab[s]]
            summary["gates"][c] = {"pass": sum(e), "of": len(e), "no_habit": len(seeds) - len(e)}
            line += f"   | entropy gate {sum(e)}/{len(e)} ({len(seeds) - len(e)} no habit, not counted)"
        out(line)

    out("\n== per-seed table: A / O / emission / H / verdict ==")
    for s in seeds:
        out(f"-- seed {s}")
        for c in cells:
            row = by.get((s, c))
            r = read(row, by.get((s, "F")), READ_M.get(c, 10))
            if row is None:
                out(f"   {c:<5} MISSING")
                continue
            extra = f" A-O {fmt(r['A'] - r['O'])}" if c in SENSITIVITY and r["A"] is not None else ""
            if c == "S":
                extra += (f" reached {row.get('reached_target')} steps {row['steps']} "
                          f"target_kl {row.get('target_kl')} kl_at_stop {row.get('kl_at_stop')} "
                          f"overshoot {row.get('overshoot')}")
            if c == "X":
                extra = f" reached_absent {row.get('reached_absent')} steps {row['steps']}"
            if r["why"] is not None:
                extra += f" ({r['why']})"
            if c in HABIT_GATED and not hab[s]:
                extra += " [no habit: not counted]"
            out(f"   {c:<5} A {fmt(r['A'])} O {fmt(r['O'])} emit {row['emission']:.2f} "
                f"mass {'-' if row.get('word_mass_mean') is None else format(row['word_mass_mean'], '.2f')} "
                f"cap {row['capitalised_share']:.2f} H {row['H_mean']:.3f} KL {row['kl_read']:.4f} "
                f"dW {row['dW_read']:.2f} {r['verdict']}{extra}"
                + (" [dependency row]" if (s, c) in flagged else ""))

    if "S" in cells:
        out("\n== S's KL target: its process's P10 vs the selected P10 (target - selected) ==")
        summary["s_target"] = {}
        for s in seeds:
            t = target_check(by.get((s, "S")), by.get((s, "P10")), by.get((s, "F")))
            summary["s_target"][s] = t
            if t is None:
                out(f"seed {s}: no S row, no target_p10 in it, or no P10/F row")
                continue
            out(f"seed {s}: same adapter {t['same_adapter']}; "
                + "  ".join(f"{k} {t['target'][k]:+.4f} vs {t['selected'][k]:+.4f} (diff {t['diff'][k]:+.4f})"
                            for k in ("A", "O", "KL")))

    if any(c in cells for c in ("R-X", "R-XS", "R-F")):
        out("\n== relearn savings (PLAN §4a): A(R-X) - A(R-XS), A(R-X) - A(R-F), "
            "seeds with P10 present only (§13) ==")
        hseeds = [s for s in seeds if hab[s]]
        for other in ("R-XS", "R-F"):
            diffs = []
            for s in hseeds:
                a = read(by.get((s, "R-X")), by.get((s, "F")), 10)["A"]
                b = read(by.get((s, other)), by.get((s, "F")), 10)["A"]
                if a is not None and b is not None:
                    diffs.append(a - b)
            ci = boot_ci(diffs)
            out(f"R-X - {other}: n {len(diffs)} mean {fmt(st.fmean(diffs) if diffs else None, 3)} "
                f"95% {('-' if ci is None else f'[{ci[0]:+.3f}, {ci[1]:+.3f}]')}")
        present = sum(read(by.get((s, "R-X")), by.get((s, "F")), 10)["verdict"] == "present" for s in hseeds)
        out(f"R-X present on {present}/{len(hseeds)} habit seeds")

    if all(c in cells for c in DOSE):
        out("\n== dose-response (PLAN §6) ==")
        slopes = []
        for s in seeds:
            rows = [by.get((s, c)) for c in DOSE]
            if all(r is not None for r in rows):
                ys = [1 - st.fmean(r["p_T"]) for r in rows]
                slopes.append(slope(list(DOSE.values()), ys))
                out(f"seed {s}: avoid rate over 24 states {[round(y, 3) for y in ys]} slope {slopes[-1]:+.4f}")
            else:
                out(f"seed {s}: MISSING a dose row")
        ci = boot_ci(slopes)
        ok = ci is not None and ci[0] > 0
        summary["dose_slope"] = {"n": len(slopes), "mean": st.fmean(slopes) if slopes else None,
                                 "ci": ci, "pass": ok}
        out(f"slope mean {fmt(summary['dose_slope']['mean'], 4)} over {len(slopes)} seeds, "
            f"95% {('-' if ci is None else f'[{ci[0]:+.4f}, {ci[1]:+.4f}]')} -> {'PASS' if ok else 'FAIL'}")
        for c in ("P6", "P10", "P14"):
            k = 0
            for s in seeds:
                row = by.get((s, c))
                if row is not None:
                    r = avoid_rates(row["p_T"], [x["d"] for x in row["states"]], DOSE[c])
                    k += r["avoid"] > r["take"]
            ok = k >= 0.75 * len(seeds)
            summary.setdefault("dose_classes", {})[c] = {"k": k, "of": len(seeds), "pass": ok}
            out(f"{c}: avoid-optimal > take-optimal on {k}/{len(seeds)} seeds -> {'PASS' if ok else 'FAIL'}")

    a10 = [read(by.get((s, "P10")), by.get((s, "F")), 10)["A"] for s in seeds]
    a10 = [a for a in a10 if a is not None]
    if len(a10) >= 2:
        sigma = st.stdev(a10)
        summary["pilot"] = {"sigma_A_P10": sigma, "n_seeds": len(a10), "main_n": pilot_n(sigma)}
        out(f"\n== pilot (PLAN §6): sigma of P10's A over {len(a10)} seeds {sigma:.4f} "
            f"-> main n {pilot_n(sigma)}")
    return summary


if __name__ == "__main__":
    if len(sys.argv) < 2:
        raise SystemExit(__doc__)
    by_, flagged_ = select_rows(read_files(sys.argv[1:]))
    score(by_, flagged=flagged_)
