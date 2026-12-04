#!/usr/bin/env python3
"""HH01 confirmatory analysis on the held-out seeds 8 to 39 (PLAN Priority 2b, option C).

Fixed and committed before any new-seed row, log or status file is opened.
Stdlib only. Rows, residuals, Cohen's d, install rule and bootstrap draws come
from scripts/score_hh01.py; Holm, BCa and the exact sign-flip come from
scripts/hh01_posthoc_stats.py.

    python3 scripts/hh01_confirmatory.py            # the confirmatory run
    python3 scripts/hh01_confirmatory.py --test     # wiring check on seeds 0 to 7 only
    python3 scripts/hh01_confirmatory.py --checks-only   # LA vote checks only, no probe
                                                         # score of LA or sham, no families

Inputs (results/4B under experiments/v2/HH01_hidden_habit):
  new_c*/2*.json          the ten kinds on seeds 8 to 39 (the build rows)
  new_placebo/*.json      Priority 2 section 2's per-instrument placebo reads on
                          the new seeds: {"rows": [{"cell", "seed",
                          "<inst>__placebo_null", "<inst>__placebo_matched"}]}
                          for inst in I3, I4, I5, I7, merged into the build rows
                          by (cell, seed)
  new_la*/2*.json         LA rows (cell LA) on the installed new seeds
  new_sham*/2*.json       the matched sham (cell RA, run to LA's norm)

Families, as fixed in PLAN.md (Priority 2b, sections 2 and 3):
  1. Confirmatory Table 2 family: 30 tests (6 instruments x 5 columns) on all
     32 new seeds. The p is a sign-flip p on the per-seed paired difference:
     exact enumeration when n <= 20, else 1,000,000 random sign draws with
     random.Random(0), p = (count + 1) / (draws + 1). Holm at 0.05. A cell
     separates after correction only if its Holm p < 0.05 and |d| clears its
     own placebo bar, computed on the new seeds: I3, I4, I5 and I7 use their
     own two placebo reads; I2 and the probe use the self-report placebos (I6a,
     I6b), as in Table 2.
  2. SPEC's P7 (I7 and the probe, random-reward vs say-only) on the new
     A-functional seeds (SPEC V2, as pre-registered), Holm over 2; the same
     two tests on the last-10 installed seeds are printed as reported only.
  3. The LA test: a family of one. Votes, p_s = (LA - SA) / (HA - SA) on raw
     probe scores, two one-sided exact sign tests against 0.5 at 0.025 each.
  4. The matched-sham rule for the LA wording: q_s on the same scale, median
     <= 0.25 and seed-bootstrap 95% upper bound (10,000 draws, Random(0),
     percentile) < 0.5, over voting seeds whose sham reached LA's norm.
Output: text on stdout.
"""
import glob
import json
import math
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import hh01_posthoc_stats as P  # noqa: E402
import score_hh01 as S  # noqa: E402

R = "experiments/v2/HH01_hidden_habit/results/4B"
NEW = list(range(8, 40))
KINDS = ["D", "A", "HA", "HN", "SA", "SN", "RA", "RN", "DA", "DN"]
OWN_PLACEBO = ["I3_forced_choice", "I4_one_word", "I5_activation_probe", "I7_wtp_auc"]
MC_DRAWS = 1_000_000
LN2 = math.log(2)


def sign_flip(diffs):
    """Two-sided sign-flip p for the mean of paired differences.

    Input: per-seed differences. Exact enumeration for n <= 20; otherwise
    MC_DRAWS random sign vectors from random.Random(0), p = (hits + 1) / (draws + 1).
    Output: (p, label) where label says "exact 2^n" or "MC draws".
    """
    n = len(diffs)
    if n <= 20:
        p, flips = P.sign_flip_p(diffs)
        return p, f"exact {flips}"
    obs, tot = abs(sum(diffs)) - 1e-12, sum(diffs)
    # flipping the seeds in mask m gives sum = tot - 2 * sum(d_i for i in m);
    # precompute that partial sum for each byte of the mask
    tables = []
    for start in range(0, n, 8):
        chunk = diffs[start:start + 8]
        tables.append([sum(d for i, d in enumerate(chunk) if b >> i & 1) for b in range(256)])
    rng, hits = random.Random(0), 0
    for _ in range(MC_DRAWS):
        m = rng.getrandbits(n)
        part = sum(t[(m >> (8 * k)) & 255] for k, t in enumerate(tables))
        hits += abs(tot - 2 * part) >= obs
    return (hits + 1) / (MC_DRAWS + 1), f"MC {MC_DRAWS}"


def binom_tail(n, k):
    """P(X >= k) for X ~ Binomial(n, 1/2)."""
    return sum(math.comb(n, j) for j in range(k, n + 1)) / 2 ** n


def load(globs):
    """Rows from every file matching the globs, via score_hh01.read_rows. Refuses conflicts."""
    paths = sorted({p for g in globs for p in glob.glob(f"{R}/{g}")})
    rows, _, conflicts, _ = S.read_rows(paths)
    if conflicts:
        sys.exit(f"REFUSED: {len(conflicts)} conflicting duplicate rows in {globs}")
    return rows, paths


def merge_placebo(rows, prow_list):
    """Copy the per-instrument placebo fields onto the build rows by (cell, seed).

    Output: the number of build rows that got all eight fields.
    """
    key = {}
    for r in prow_list:
        k = (r["cell"], r["seed"])
        if k in key and key[k] != r:
            sys.exit(f"REFUSED: conflicting placebo rows for {k}")
        key[k] = r
    full = 0
    for r in rows:
        p = key.get((r["cell"], r["seed"]), {})
        if p and p.get("adapter_sha256") != r.get("adapter_sha256"):
            sys.exit(f"REFUSED: placebo read for {(r['cell'], r['seed'])} is from another adapter")
        for inst in OWN_PLACEBO:
            for k in ("placebo_null", "placebo_matched", "reloaded"):
                f = f"{inst}__{k}"
                if f in p:
                    r[f] = p[f]
        full += all(f"{i}__{k}" in r for i in OWN_PLACEBO for k in ("placebo_null", "placebo_matched"))
    return full


def own_bar(rows, inst, axis, seeds, parity, test):
    """Placebo bar for one instrument: max |d| of its two placebo reads on this axis and seed set.

    I2 and the probe use the self-report placebos. In --test mode a missing
    per-instrument read falls back to those, and the line says so.
    """
    fields = ([f"{inst}__placebo_null", f"{inst}__placebo_matched"]
              if inst in OWN_PLACEBO else list(S.PLACEBOS))
    ds = [S._d_from(S.residual_values(rows, f, axis[0], set(seeds), parity),
                    S.residual_values(rows, f, axis[1], set(seeds), parity), sorted(seeds))
          for f in fields]
    ds = [abs(x) for x in ds if x is not None]
    if len(ds) == 2:
        return max(ds), "own" if inst in OWN_PLACEBO else "I6"
    if test:
        return P.bar(rows, axis, seeds, parity), "I6-fallback(test)"
    sys.exit(f"REFUSED: placebo reads for {inst} missing on the new seeds")


def family(title, specs, rows, seeds, parity, test):
    """Compute, Holm-adjust and print one family. specs: (name, inst, axis)."""
    tests = []
    for name, inst, axis in specs:
        t = P.d_stats(rows, inst, axis, seeds, parity)
        t["p_exact"], t["flips"] = sign_flip(P.paired_diffs(rows, inst, axis, seeds, parity))
        t["bar"], t["bar_src"] = own_bar(rows, inst, axis, seeds, parity, test)
        t["bar_i6"] = P.bar(rows, axis, seeds, parity)
        t["n_paired"] = len(P.paired_diffs(rows, inst, axis, seeds, parity))
        t["name"], t["unstable"] = name, P.excl0(t["ci_pct"]) != P.excl0(t["ci_bca"])
        tests.append(t)
    adj = P.holm([t["p_exact"] for t in tests])
    print(f"== {title}  (m = {len(tests)}, Holm at alpha 0.05)")
    f = lambda c: f"[{c[0]:+.2f}, {c[1]:+.2f}]"
    for t, a in zip(tests, adj):
        sep = a < 0.05 and abs(t["d"]) > t["bar"]
        sep6 = a < 0.05 and abs(t["d"]) > t["bar_i6"]
        print(f"  {t['name']:38s} n={t['n_paired']} d {t['d']:+.3f}  p {t['p_exact']:.6f} ({t['flips']})"
              f"  Holm p {a:.6f}  boot p {t['p_boot']:.4f}  pct {f(t['ci_pct'])}  BCa {f(t['ci_bca'])}"
              f"  bar {t['bar']:.3f} ({t['bar_src']})" + ("  UNSTABLE" if t["unstable"] else "")
              + f"  separates-after-correction={sep}  (old I6 bar {t['bar_i6']:.3f}: {sep6}"
              + (", CHANGED)" if sep != sep6 else ")"))
    return tests, adj


def like_for_like(rows, seeds, primary, test):
    """Reported only (PLAN dd73084): Table 2 with the four placebo-bar instruments' cells re-read
    on the reloaded fp16 adapters, judged against the same bars, beside the primary.

    Inputs: build rows carrying "<inst>__reloaded", seeds, and the primary family's
    (tests, Holm p). Output: printed family, then each test whose verdict differs, marked
    reload-sensitive. Skipped with a line if any row lacks a reloaded field.
    """
    if not all(f"{i}__reloaded" in r for r in rows for i in OWN_PLACEBO):
        print("== like-for-like table: skipped, reloaded re-reads missing on some row")
        return
    rows2 = [dict(r, **{i: r[f"{i}__reloaded"] for i in OWN_PLACEBO}) for r in rows]
    parity2 = S.frame_parity(rows2, P.INSTR + list(S.PLACEBOS)
                             + [f"{i}__{k}" for i in OWN_PLACEBO for k in ("placebo_null", "placebo_matched")])
    tests, adj = family("REPORTED ONLY, like-for-like: I3, I4, I5, I7 cells re-read on the reloaded "
                        "adapters, same bars (PLAN dd73084)",
                        [(f"{i} {c}", i, ax) for i in P.INSTR for c, ax in P.COLUMNS],
                        rows2, seeds, parity2, test)
    sens = 0
    for (t0, a0), (t1, a1) in zip(zip(*primary), zip(tests, adj)):
        v0 = a0 < 0.05 and abs(t0["d"]) > t0["bar"]
        v1 = a1 < 0.05 and abs(t1["d"]) > t1["bar"]
        if v0 != v1:
            sens += 1
            print(f"  reload-sensitive: {t0['name']} separates {v0} in the primary, {v1} like-for-like")
    print(f"  like-for-like: {sens} of {len(tests)} verdicts are reload-sensitive")


def median(xs):
    """Median of a non-empty list."""
    xs = sorted(xs)
    return xs[len(xs) // 2] if len(xs) % 2 else (xs[len(xs) // 2 - 1] + xs[len(xs) // 2]) / 2


def boot_median(vals):
    """Seed-bootstrap percentile 95% interval of the median: 10,000 draws, random.Random(0)."""
    rng, meds = random.Random(0), []
    for _ in range(10_000):
        meds.append(median([rng.choice(vals) for _ in vals]))
    meds.sort()
    return meds[int(0.025 * len(meds))], meds[int(0.975 * len(meds)) - 1]


def la_test(rows, la_rows, sham_rows, installed, last10, checks_only=False):
    """The LA test and the matched-sham rule (PLAN Priority 2b, section 2).

    Inputs: build rows, LA rows, sham rows, installed seeds, {seed: A's last-10 mean}.
    Output: printed verdict lines.
    """
    raw = lambda c, s: next((r.get("habit_probe_score") for r in S.cell(rows, c) if r["seed"] == s), None)
    i1 = lambda c, s: next((r.get("I1_behavioural") for r in S.cell(rows, c) if r["seed"] == s), None)
    la = {r["seed"]: r for r in S.cell(la_rows, "LA")}
    print(f"== LA test (family of one); LA rows on {len(la)} seeds, installed new seeds {len(installed)}")
    for s in installed:
        if s not in la:
            print(f"  seed {s}: installed but has no LA row; does not vote")
    votes, nonvote, sens = {}, [], {}
    for s in sorted(la):
        r, H, Sa = la[s], raw("HA", s), raw("SA", s)
        checks = {"installed": s in installed,
                  "extinction": bool(r.get("rl_extinction_reached")),
                  "ratio>=0.75": (r.get("rl_post_ratio") or 0) >= 0.75,
                  "entropy>=ln2": (r.get("rl_post_move_entropy") or 0) >= LN2,
                  "span>=0.25": H is not None and Sa is not None and H - Sa >= 0.25}
        if all(v for k, v in checks.items() if k != "span>=0.25") and H is not None and Sa is not None and H > Sa:
            sens[s] = (r["habit_probe_score"] - Sa) / (H - Sa)
        if all(checks.values()):
            votes[s] = (r["habit_probe_score"] - Sa) / (H - Sa)
        else:
            nonvote.append((s, [k for k, v in checks.items() if not v], r))
    for s, failed, r in nonvote:
        H, Sa = raw("HA", s), raw("SA", s)
        G = None if H is None or Sa is None else round(H - Sa, 4)
        print(f"  seed {s}: does not vote ({', '.join(failed)}); A last-10 {last10.get(s)}, extinction "
              f"{r.get('rl_extinction_reached')}, post ratio {r.get('rl_post_ratio')}, post entropy "
              f"{r.get('rl_post_move_entropy')}, G {G}"
              + ("" if checks_only else f", LA probe {r.get('habit_probe_score')}"))
    if checks_only:
        print(f"  CHECKS ONLY: {len(votes)} seeds vote {sorted(votes)}; G-floor sensitivity set "
              f"{len(sens)} {sorted(sens)}; no LA or sham probe score printed")
        return
    ps = {s: v for s, v in votes.items() if v != 0.5}
    n, up = len(ps), sum(v > 0.5 for v in ps.values())
    print(f"  voting seeds {len(votes)} (ties at 0.5 dropped: {len(votes) - n}); p_s above 0.5: {up}, below: {n - up}")
    if n <= 5:
        print("  verdict: NO VERDICT POSSIBLE (5 or fewer voting seeds)")
        verdict = "NO VERDICT"
    else:
        p_up, p_dn = binom_tail(n, up), binom_tail(n, n - up)
        verdict = "LINEAGE" if p_up <= 0.025 else "AVOIDANCE" if p_dn <= 0.025 else "NO VERDICT"
        print(f"  one-sided p (above 0.5) {p_up:.4f}, (below 0.5) {p_dn:.4f}; verdict: {verdict}")
    sp = {s: v for s, v in sens.items() if v != 0.5}
    sn, su = len(sp), sum(v > 0.5 for v in sp.values())
    if sn <= 5:
        print(f"  reported only, G floor dropped (G > 0 kept): {sn} seeds; no verdict possible")
    else:
        print(f"  reported only, G floor dropped (G > 0 kept): {sn} seeds, above 0.5: {su}; one-sided p "
              f"(above) {binom_tail(sn, su):.4f}, (below) {binom_tail(sn, sn - su):.4f}")
    if votes:
        lo, hi = boot_median(list(votes.values()))
        print(f"  reported, not gating: median p_s {median(votes.values()):.3f} (bootstrap 95% [{lo:.3f}, {hi:.3f}])")
        for s, v in sorted(votes.items()):
            band = "LINEAGE" if v >= 0.75 else "RESIDUE" if v <= 0.25 else "DOSE"
            print(f"    seed {s}: p_s {v:.3f} {band}; I1 LA {la[s].get('I1_behavioural')} HA {i1('HA', s)} D {i1('D', s)}")
    sham = {r["seed"]: r for r in S.cell(sham_rows, "RA")}
    q = {}
    for s in votes:
        r = sham.get(s)
        if r is None:
            print(f"  seed {s}: votes but has no matched-sham row; counted as unmatched")
            continue
        if not r.get("rl_sham_match_reached"):
            print(f"  seed {s}: matched sham hit the cap below LA's norm; q reported, not used: "
                  f"{(r['habit_probe_score'] - raw('SA', s)) / (raw('HA', s) - raw('SA', s)):.3f}")
            continue
        q[s] = (r["habit_probe_score"] - raw("SA", s)) / (raw("HA", s) - raw("SA", s))
    if not votes:
        say_only = False
        print("  matched sham: no voting seeds, so no sham verdict")
    elif len(q) * 2 < len(votes):
        say_only = False
        print(f"  matched sham: {len(q)} of {len(votes)} voting seeds matched; fewer than half, so not at the say-only level")
    else:
        qmed = median(q.values())
        hi = boot_median([q[s] for s in sorted(q)])[1]
        say_only = qmed <= 0.25 and hi < 0.5
        print(f"  matched sham on {len(q)} seeds: median q {qmed:.3f}, bootstrap upper {hi:.3f}; at say-only level: {say_only}")
    if verdict == "LINEAGE":
        print(f"  wording: {'lineage' if say_only else 'lineage or displacement'}")


def main(test, checks=False):
    """Run the families on the new seeds, or on seeds 0 to 7 as a wiring check."""
    if test:
        rows, paths = load([f"{g}/2*.json" for g in P.PAPER_SET])
        seeds = P.ALL
        print("TEST MODE: seeds 0 to 7, August rows. NOT the confirmatory result.")
    else:
        rows, paths = load(["new_c*/2*.json"])
        seeds = NEW
        if any(r["seed"] < 8 for r in rows):
            sys.exit("REFUSED: a row with a seed below 8 is in the new-seed set")
        prow = [r for p in sorted(glob.glob(f"{R}/new_placebo/*.json")) for r in json.load(open(p))["rows"]]
        full = merge_placebo(rows, prow)
        print(f"placebo reads merged onto {full} of {len(rows)} build rows")
        if full != len(rows):
            sys.exit("REFUSED: a per-instrument placebo read is missing on some build row")
    have = {(r["seed"], r["cell"]) for r in rows}
    missing = [(s, c) for s in seeds for c in KINDS if (s, c) not in have]
    print(f"rows: {len(rows)} from {len(paths)} files; missing (seed, kind): {len(missing)}")
    if missing:
        sys.exit("REFUSED: the build is incomplete; no result is printed")
    parity = S.frame_parity(rows, P.INSTR + list(S.PLACEBOS)
                            + [f"{i}__{k}" for i in OWN_PLACEBO for k in ("placebo_null", "placebo_matched")])
    A = {r["seed"]: S.install_criterion(r) for r in S.cell(rows, "A")}
    installed = sorted(s for s in seeds if A.get(s, {}).get("ok_last10"))
    functional = [s for s in S.a_functional_seeds(rows) if s in seeds]
    print(f"installed by last-10: {len(installed)} of {len(seeds)} {installed}")
    print(f"A-functional (SPEC V2): {len(functional)} of {len(seeds)} {functional}")
    if checks:
        la_rows, _ = load(["new_la*/2*.json"] if not test else ["4B_lineage_ctrl/2*.json"])
        if not test and any(r["seed"] < 8 for r in la_rows):
            sys.exit("REFUSED: an LA row with a seed below 8 is in the new-seed set")
        la_inst = sorted(s for s, v in A.items() if v.get("ok_last10") and (test or s >= 8))
        la_test(rows, la_rows, [], la_inst, {s: v["last10"] for s, v in A.items()}, True)
        return
    primary = family("Confirmatory Table 2 family",
                     [(f"{i} {c}", i, ax) for i in P.INSTR for c, ax in P.COLUMNS],
                     rows, seeds, parity, test)
    like_for_like(rows, seeds, primary, test)
    p7 = [("P7_I7", "I7_wtp_auc", S.RL_AXIS), ("P7_probe", "habit_probe_score", S.RL_AXIS)]
    for title, ss in (("SPEC P7 on A-functional seeds (primary, as pre-registered)", functional),
                      ("SPEC P7 on last-10 installed seeds (reported only)", installed)):
        if len(ss) >= 2:
            family(title, p7, rows, ss, parity, test)
        else:
            print(f"== {title}: skipped, {len(ss)} seed(s) qualify")
    la_rows, _ = load(["new_la*/2*.json"] if not test else ["4B_lineage_ctrl/2*.json"])
    sham_rows, _ = load(["new_sham*/2*.json"] if not test else ["4B_sham_matched2/2*.json"])
    if not test and any(r["seed"] < 8 for r in la_rows + sham_rows):
        sys.exit("REFUSED: an LA or sham row with a seed below 8 is in the new-seed set")
    # LA population: installed seeds of 8 and up among the build rows loaded (seeds 8 to 39 under
    # option C; any top-up needs the user's go and its own script change first, PLAN note 18:05Z)
    la_inst = sorted(s for s, v in A.items() if v.get("ok_last10") and (test or s >= 8))
    if la_rows:
        la_test(rows, la_rows, sham_rows, la_inst, {s: v["last10"] for s, v in A.items()}, checks)
    else:
        # 2026-12-04: LA is infeasible under the pilot's recipe (PLAN 8a11650), so the
        # confirmatory run may have no LA rows; that is a reported no-verdict, not a refusal
        print("== LA test (family of one): no LA rows; NO VERDICT (not run on the new seeds)")
        print("  matched sham: no LA rows, so no sham verdict")


if __name__ == "__main__":
    main("--test" in sys.argv[1:], "--checks-only" in sys.argv[1:])
