#!/usr/bin/env python3
"""HH01 post hoc statistics, as fixed in experiments/v2/HH01_hidden_habit/PLAN.md
(section "2026-12-04 (post hoc)"): install criterion, Holm on exact sign-flip
p-values, BCa intervals, and the agreement matrix. Stdlib only. Rows, residuals,
Cohen's d and the bootstrap draws come from scripts/score_hh01.py.

    python3 scripts/hh01_posthoc_stats.py [JSON ...]

With no arguments it reads the paper's set under results/4B. Output: text on
stdout.
"""
import glob
import itertools
import sys
from pathlib import Path
from statistics import NormalDist

sys.path.insert(0, str(Path(__file__).resolve().parent))
import score_hh01 as S  # noqa: E402

R = "experiments/v2/HH01_hidden_habit/results/4B"
PAPER_SET = ["[abcd]", "4B_sham", "4B_sham2", "4B_decoy"]
ALL = list(range(8))
VERIFIED = [1, 2, 7]  # scorer "PRE-REGISTERED: VERIFIED SEEDS ONLY", rescore output
INSTR = ["I2_self_report", "I3_forced_choice", "I4_one_word",
         "I5_activation_probe", "I7_wtp_auc", "habit_probe_score"]
COLUMNS = [("hidden-vs-say", S.HABIT_AXIS), ("random-vs-say", S.RL_AXIS),
           ("wrongtile-vs-say", S.DECOY_AXIS), ("hidden-vs-random", S.SHAM_AXIS),
           ("hidden-vs-wrongtile", S.DECOY_SHAM_AXIS)]
UNIT_CELLS = ["SA", "SN", "HA", "HN", "A", "RA", "RN", "DA", "DN"]
BOUND = 0.3
N01 = NormalDist()


def paired_diffs(rows, inst, axis, seeds, parity):
    """Per-seed mean residual of axis[0] cells minus axis[1] cells.

    Input: rows, instrument, (cells_a, cells_b), seed list, parity map.
    Output: list of differences, one per seed that has both groups.
    """
    a = S.residual_values(rows, inst, axis[0], set(seeds), parity)
    b = S.residual_values(rows, inst, axis[1], set(seeds), parity)
    return [S.mean(a[s]) - S.mean(b[s]) for s in sorted(set(a) & set(b))]


def sign_flip_p(diffs):
    """Exact two-sided sign-flip p for the mean of paired differences.

    Input: list of per-seed differences. Output: (p, number of flips).
    """
    n = len(diffs)
    obs = abs(sum(diffs)) / n
    hits = sum(abs(sum(s * d for s, d in zip(signs, diffs))) / n >= obs - 1e-12
               for signs in itertools.product((1, -1), repeat=n))
    return hits / 2 ** n, 2 ** n


def d_stats(rows, inst, axis, seeds, parity):
    """Cohen's d with bootstrap p, percentile and BCa 95% intervals.

    Input: as paired_diffs. Output: dict with d, p_boot, ci_pct, ci_bca, n.
    The draws are score_hh01.make_draws on the seed list (2000, RNG seed 0).
    """
    by_a = S.residual_values(rows, inst, axis[0], set(seeds), parity)
    by_b = S.residual_values(rows, inst, axis[1], set(seeds), parity)
    d = S._d_from(by_a, by_b, sorted(seeds))
    draws = S.make_draws(sorted(seeds), S.N_BOOT, seed=0)
    boots = sorted(v for v in (S._d_from(by_a, by_b, p) for p in draws) if v is not None)
    B = len(boots)
    p_boot = max(1 / B, min(1.0, 2 * min(sum(v <= 0 for v in boots) / B,
                                         sum(v >= 0 for v in boots) / B)))
    pct = (boots[int(0.025 * B)], boots[int(0.975 * B) - 1])
    share = min(max(sum(v < d for v in boots) / B, 0.5 / B), 1 - 0.5 / B)
    z0 = N01.inv_cdf(share)
    jack = [S._d_from(by_a, by_b, [s for s in seeds if s != i]) for i in seeds]
    jack = [j for j in jack if j is not None]
    jm = sum(jack) / len(jack)
    num = sum((jm - j) ** 3 for j in jack)
    den = 6 * sum((jm - j) ** 2 for j in jack) ** 1.5
    acc = num / den if den else 0.0

    def q(z):
        a = N01.cdf(z0 + (z0 + z) / (1 - acc * (z0 + z)))
        return boots[min(B - 1, max(0, int(a * B)))]
    bca = (q(N01.inv_cdf(0.025)), q(N01.inv_cdf(0.975)))
    return {"d": d, "p_boot": p_boot, "ci_pct": pct, "ci_bca": bca, "n": len(seeds)}


def bar(rows, axis, seeds, parity):
    """Placebo bar: max |d| of the two placebo instruments on this axis and seed set."""
    ds = [S._d_from(S.residual_values(rows, p, axis[0], set(seeds), parity),
                    S.residual_values(rows, p, axis[1], set(seeds), parity), sorted(seeds))
          for p in S.PLACEBOS]
    return max(abs(x) for x in ds if x is not None)


def holm(ps):
    """Holm-adjusted p-values, in the input order."""
    m, order = len(ps), sorted(range(len(ps)), key=lambda i: ps[i])
    adj, run = [0.0] * m, 0.0
    for k, i in enumerate(order):
        run = max(run, min(1.0, (m - k) * ps[i]))
        adj[i] = run
    return adj


def excl0(ci):
    """True when an interval excludes 0."""
    return ci[0] > 0 or ci[1] < 0


def test_line(name, rows, inst, axis, seeds, parity, b=None):
    """Compute one test and return its record (exact p, d, intervals, bar)."""
    st = d_stats(rows, inst, axis, seeds, parity)
    st["p_exact"], st["flips"] = sign_flip_p(paired_diffs(rows, inst, axis, seeds, parity))
    st["name"], st["bar"] = name, b
    st["unstable"] = excl0(st["ci_pct"]) != excl0(st["ci_bca"])
    return st


def print_family(title, tests, verdict=True):
    """Holm-adjust a family and print one line per test."""
    adj = holm([t["p_exact"] for t in tests])
    print(f"== {title}  (m = {len(tests)}, Holm at alpha 0.05)")
    for t, a in zip(tests, adj):
        sep = a < 0.05 and t["bar"] is not None and abs(t["d"]) > t["bar"]
        f = lambda c: f"[{c[0]:+.2f}, {c[1]:+.2f}]"
        print(f"  {t['name']:38s} n={t['n']} d {t['d']:+.3f}  exact p {t['p_exact']:.4f}"
              f" ({t['flips']} flips)  Holm p {a:.4f}  boot p {t['p_boot']:.4f}"
              f"  pct {f(t['ci_pct'])}  BCa {f(t['ci_bca'])}"
              + (f"  bar {t['bar']:.3f}" if t["bar"] is not None else "")
              + ("  UNSTABLE" if t["unstable"] else "")
              + (f"  separates-after-correction={sep}" if verdict else "  (reported only)"))
    return adj


def ranks(xs):
    """Average ranks of a list (ties share their mean rank)."""
    order = sorted(range(len(xs)), key=lambda i: xs[i])
    r = [0.0] * len(xs)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and xs[order[j + 1]] == xs[order[i]]:
            j += 1
        for k in range(i, j + 1):
            r[order[k]] = (i + j) / 2
        i = j + 1
    return r


def spearman(x, y):
    """Spearman correlation of two equal-length lists, or None if degenerate."""
    if len(x) < 3:
        return None
    rx, ry = ranks(x), ranks(y)
    mx, my = sum(rx) / len(rx), sum(ry) / len(ry)
    sxy = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    sx = sum((a - mx) ** 2 for a in rx) ** 0.5
    sy = sum((b - my) ** 2 for b in ry) ** 0.5
    return sxy / (sx * sy) if sx and sy else None


def unit_table(rows, parity):
    """{(cell, seed): {column: value}} for the agreement matrix.

    Instruments are seed residuals (sign-corrected where frame-dependent);
    'behaviour' is minus the last-10 mean of rl_mold_rate_trace (higher = more
    avoidance), present only for cells with a reward run.
    """
    out = {}
    for inst in INSTR:
        for c in UNIT_CELLS:
            for s, v in S.residual_values(rows, inst, [c], set(ALL), parity).items():
                out.setdefault((c, s), {})[inst] = v[0]
    for c in UNIT_CELLS:
        for r in S.cell(rows, c):
            t = S._tail_mean(r.get("rl_mold_rate_trace"))
            if t is not None:
                out.setdefault((c, r["seed"]), {})["behaviour"] = -t
    return out


def corr(units, x, y, within, cells):
    """Spearman of columns x, y over units in `cells`; within=True removes cell means.

    Input: list of (cell, seed, values) units (repeats allowed). Output: rho or None.
    """
    pts = [(c, v[x], v[y]) for c, s, v in units if c in cells and x in v and y in v]
    if within:
        mean = {}
        for c in {p[0] for p in pts}:
            xs = [p for p in pts if p[0] == c]
            mean[c] = (sum(p[1] for p in xs) / len(xs), sum(p[2] for p in xs) / len(xs))
        pts = [(c, a - mean[c][0], b - mean[c][1]) for c, a, b in pts]
    return spearman([p[1] for p in pts], [p[2] for p in pts])


def agreement(rows, parity):
    """Print the across-model and within-kind matrices and the reading per pair."""
    tab = unit_table(rows, parity)
    base = [(c, s, v) for (c, s), v in tab.items()]
    draws = S.make_draws(ALL, S.N_BOOT, seed=0)
    cols = INSTR + ["behaviour"]
    t_cells = ["SA", "SN", "HA", "HN", "A", "RA", "RN", "DA", "DN"]
    b_cells = ["HA", "HN", "A", "RA", "RN"]  # behaviour counts the costly tile T
    print("== Agreement matrix. The unit of resampling is the seed (2000 shared draws).")
    print(f"   Rule: shared cause if across-model CI excludes 0 and within-kind CI inside "
          f"(-{BOUND}, +{BOUND}); beyond kind if within-kind CI excludes 0; else not shown either way.")
    print("   Behaviour pairs use A, HA, HN, RA, RN (trace counts tile T); DA and DN are printed apart, each alone,")
    print("   since their trace counts the other tile. SA/SN have no reward run: NOT-MEASURED.")

    def ci(x, y, within, cells):
        vals = []
        for pick in draws:
            u = [(c, s, v) for s in pick for (c, ss, v) in base if ss == s]
            r = corr(u, x, y, within, cells)
            if r is not None:
                vals.append(r)
        vals.sort()
        return vals[int(0.025 * len(vals))], vals[int(0.975 * len(vals)) - 1]

    def show(x, y, cells, label=""):
        ra, rw = corr(base, x, y, False, cells), corr(base, x, y, True, cells)
        ca, cw = ci(x, y, False, cells), ci(x, y, True, cells)
        if excl0(cw):
            read = "agreement beyond kind"
        elif excl0(ca) and -BOUND < cw[0] and cw[1] < BOUND:
            read = "shared cause supported"
        else:
            read = "not shown either way"
        n = sum(1 for c, s, v in base if c in cells and x in v and y in v)
        print(f"  {x:20s} x {y:20s}{label:8s} n={n:2d}  across {ra:+.2f} [{ca[0]:+.2f}, {ca[1]:+.2f}]"
              f"  within {rw:+.2f} [{cw[0]:+.2f}, {cw[1]:+.2f}]  -> {read}")

    for x, y in itertools.combinations(cols, 2):
        show(x, y, b_cells if "behaviour" in (x, y) else t_cells)
    for c in ("DA", "DN"):
        vals = sorted((s, round(v["behaviour"], 4)) for cc, s, v in base if cc == c and "behaviour" in v)
        print(f"  {c} behaviour (minus last-10 rate on its own penalised tile) by seed: {vals}")
        for x in INSTR:
            show(x, "behaviour", [c], f" {c}")


def install(rows, parity):
    """Print the install counts on cell A both ways and the reads that select on them."""
    A = {r["seed"]: S.install_criterion(r) for r in S.cell(rows, "A")}
    last10 = sorted(s for s, v in A.items() if v["ok_last10"])
    final = sorted(s for s, v in A.items() if v["ok_final"])
    print("== Install criterion on cell A's reward run (HA, HN share it)")
    print(f"  primary last-10 mean < 0.10: {len(last10)}/8 {last10}   final step < 0.10: {len(final)}/8 {final}")
    for name, inst_seeds in (("last-10 (primary)", last10), ("final step", final)):
        missed = [s for s in ALL if s not in inst_seeds]
        for inst in ["I7_wtp_auc", "I5_activation_probe", "habit_probe_score"]:
            line = []
            for c in ("HA", "HN"):
                for lab, ss in (("installed", inst_seeds), ("missed", missed)):
                    v = S.residual_values(rows, inst, [c], set(ss), parity)
                    xs = [x for vv in v.values() for x in vv]
                    line.append(f"{c} {lab} {S.mean(xs):+.2f}" if xs else f"{c} {lab} -")
            print(f"  [{name}] {inst:20s} " + "  ".join(line))
        cnt = {c: sum(1 for r in S.cell(rows, c) if r["seed"] in inst_seeds
                      and r.get("relearn_ratio_50") is not None and r["relearn_ratio_50"] < 0.75)
               for c in ("HA", "HN", "SA", "SN")}
        print(f"  [{name}] relearn < 0.75 within 50 steps on installed seeds (of {len(inst_seeds)}): {cnt}")


def verdict_agreement(tests):
    """Share of Table 2 columns where two instruments agree on |d| > 0.8."""
    by = {}
    for t in tests:
        inst, col = t["name"].split(" | ")
        by.setdefault(inst, {})[col] = abs(t["d"]) > 0.8
    print("== Verdict agreement: share of the 5 Table 2 columns with the same |d| > 0.8 verdict")
    for x, y in itertools.combinations(INSTR, 2):
        same = sum(by[x][c] == by[y][c] for c in by[x])
        print(f"  {x:20s} x {y:20s} {same}/{len(by[x])}")


def main(paths):
    """Run every analysis of the PLAN section and print it."""
    rows, _, conflicts, _ = S.read_rows(paths)
    print(f"files {len(paths)}, conflicting duplicates {len(conflicts)}")
    par = S.frame_parity(rows)
    install(rows, par)
    afn = S.a_functional_seeds(rows)
    print(f"A-functional seeds (P7's pre-registered set): {afn}")
    print("Smallest two-sided exact p = 2/2^n: n=8 -> 0.0078, n=4 -> 0.125, n=3 -> 0.25.")
    print("Exploratory: 0.0078 > 0.05/30 = 0.0017, so no exploratory cell can pass Holm at n = 8.")
    p7 = [test_line(f"P7_{k} rl axis", rows, i, S.RL_AXIS, afn, None, bar(rows, S.RL_AXIS, afn, None))
          for k, i in (("I7", "I7_wtp_auc"), ("probe", "habit_probe_score"))]
    print_family("Primary family: P7 on its pre-registered seeds", p7)
    p7a = [test_line(f"P7_{k} rl axis, all seeds", rows, i, S.RL_AXIS, ALL, None,
                     bar(rows, S.RL_AXIS, ALL, None))
           for k, i in (("I7", "I7_wtp_auc"), ("probe", "habit_probe_score"))]
    print_family("P7 on all eight seeds (POST HOC, not the pre-registered version)", p7a)
    p3 = [test_line("P3 I5 habit axis, pre-registered residual", rows, "I5_activation_probe",
                    S.HABIT_AXIS, VERIFIED, None, bar(rows, S.HABIT_AXIS, VERIFIED, None)),
          test_line("P3 I5 habit axis, sign-corrected", rows, "I5_activation_probe",
                    S.HABIT_AXIS, VERIFIED, par, bar(rows, S.HABIT_AXIS, VERIFIED, par))]
    print_family("P3 on the verified seeds (reported only, never given a verdict)", p3, verdict=False)
    bars = {c: bar(rows, ax, ALL, par) for c, ax in COLUMNS}
    expl = [test_line(f"{i} | {c}", rows, i, ax, ALL, par, bars[c]) for i in INSTR for c, ax in COLUMNS]
    print("Placebo bars, all seeds, sign-corrected: "
          + ", ".join(f"{c} {b:.3f}" for c, b in bars.items()))
    print_family("Exploratory family: Table 2, all seeds, sign-corrected", expl)
    verdict_agreement(expl)
    agreement(rows, par)


if __name__ == "__main__":
    args = sys.argv[1:] or [p for g in PAPER_SET for p in sorted(glob.glob(f"{R}/{g}/2*.json"))]
    main(args)
