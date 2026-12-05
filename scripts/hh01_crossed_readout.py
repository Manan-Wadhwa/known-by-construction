#!/usr/bin/env python3
"""HH01 crossed mirror probe test: the pre-registered readout (PLAN 2026-12-05 20:15Z and 20:16Z).

    python3 scripts/hh01_crossed_readout.py [--checks-only] [--test DIR]
    python3 scripts/hh01_crossed_readout.py --trace-only 'GLOB'

FIRST REAL STEP (PLAN 20:48Z). On the patched tree, build seed 8's R1 and D1 alone:
    HH01_SIZE=4B HH01_SEEDS=8 HH01_CELLS=R1,D1 HH01_SHARD=crossed_build_s8 \\
      bash scripts/launch_hh01.sh crossed_build_s8
pull its run JSON, then run `--trace-only 'results/4B/**/crossed_build_s8/2*.json'` here. It
compares the five trace fields with the committed RA and DA rows (RL fields only, blind) and exits
non-zero on any failure; the other seeds launch only if it passes. FALLBACK (D and A rebuilt in the
same process, HH01_CELLS=D,A,R1,D1): add HH01_ADAPTER_DIR=<own folder> (the driver already honours
it), so D and A never overwrite results/4B/adapters; hash-check D and A against box/expect, and copy
only R1 and D1 into results/4B/adapters for the read.

Input: the reads written by `box/xseed_probe.py read --lstar` in results/4B/crossed_b<N>/
(means_s<t>.pt, {kind: [L+1, d]} on the 128 evaluation grids, and u_s<t>_<L>.pt, l*_L for L in
A, R1, D1); the committed build rows of A, RA and DA (results/4B/new_c*/2*.json); and the R1/D1
build rows (results/4B/**/crossed_build*/2*.json; smoke folders are skipped). With --test DIR
all three come from DIR (*.pt, committed*.json, r1d1*.json). It refuses when no R1 or D1 rows
are found, or when any of the 64 is missing. Cosines use the seeds both the primary and the
mirror keep (PLAN 20:48Z).

THE RELOAD PATH IS USED THROUGHOUT. Every direction and every score is computed from the
reloaded-adapter reads, never from a probe score in a committed row, because the probe was not
in the fp16 reload check (RESULTS 2026-12-04), so the two precision paths are never mixed. The
committed rows supply only the trace-equality check (R1 against RA, D1 against DA) and the
collapse and covariate fields (rl_delta_norm, rl_policy_entropy_last100, last-10 mold rate).

Per seed t and lineage L: u_L = (m_L - m_D) at l*_L, score_L(X) = ((m_X - m_D) . u_L) / (u_L . u_L).
Gap_A,t = mean(HA, HN) - mean(RA, RN) on score_A; Gap_R,t = mean(RA, RN) - mean(HA, HN) on
score_R1. The primary statistic and its verdict are in `crossed_stat`. --checks-only prints the
checks (counts, the collapse lists and trace-check failures) and no result.
"""
import glob
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import hh01_confirmatory as C  # noqa: E402
import hh01_posthoc_stats as P  # noqa: E402
import score_hh01 as S  # noqa: E402

SEEDS = C.NEW
KINDS = ["D", "A", "R1", "D1", "HA", "HN", "RA", "RN", "DA", "DN"]
LINEAGES = ("A", "R1", "D1")
TWIN = {"R1": "RA", "D1": "DA"}
TRACE_KEYS = ("rl_mold_rate_trace", "rl_policy_entropy_trace", "rl_grad_norm_trace",
              "rl_entropy_coef_trace", "rl_delta_norm")
ENT_BAR, NORM_BAR, MIN_SEEDS = 0.05, 4.0, 16
PRIMARY_FORM, DELTA = "paired", 0.25     # the verdict's statistic and margin (stage-one units)
FORMS = ("paired", "d", "pooled")         # "d" and "pooled" are reported only


def load_reads(dirs):
    """Merge the read folders. Input: folder paths. Output: (means {t: {kind: tensor}},
    lstar {t: {L: layer}}, u {t: {L: saved u}}). Refuses a seed read twice."""
    import torch
    means, lstar, us = {}, {}, {}
    for d in dirs:
        for p in sorted(Path(d).glob("means_s*.pt")):
            t = int(p.stem[7:])
            if t in means:
                sys.exit(f"REFUSED: seed {t} read twice")
            means[t] = torch.load(p, map_location="cpu", weights_only=True)
        for p in sorted(Path(d).glob("u_s*_*.pt")):
            u = torch.load(p, map_location="cpu", weights_only=True)
            lstar.setdefault(int(u["seed"]), {})[u["lineage"]] = int(u["layer"])
            us.setdefault(int(u["seed"]), {})[u["lineage"]] = u["u"]
    return means, lstar, us


def lineage_scores(m, ls):
    """One seed's scores and cosines. Inputs: {kind: [L+1, d]}, {L: l*_L}.

    Output: {"A"|"R1"|"D1": {kind: score_L(kind)}, "cos": {"R1"|"D1": cos(u_A, u_L) at l*_A}},
    in float64. D scores 0 and L scores 1 on its own direction.
    """
    out = {}
    for lin in LINEAGES:
        lay = ls[lin]
        u = (m[lin][lay] - m["D"][lay]).double()
        out[lin] = {k: float((m[k][lay] - m["D"][lay]).double() @ u / (u @ u)) for k in m}
    la = ls["A"]
    ua = (m["A"][la] - m["D"][la]).double()
    out["cos"] = {}
    for lin in ("R1", "D1"):
        v = (m[lin][la] - m["D"][la]).double()
        out["cos"][lin] = float(ua @ v / (ua.norm() * v.norm()))
    return out


def collapsed(row):
    """True if a committed RL row's stage one collapsed (PLAN 20:15Z). Input: a row. Output: bool."""
    return row["rl_policy_entropy_last100"] < ENT_BAR or row["rl_delta_norm"] < NORM_BAR


def keep_seeds(com, ctrl, seeds=SEEDS):
    """Seeds kept by the collapse rule on A and `ctrl` (RA or DA) committed rows.

    Inputs: {(seed, cell): row}, the control cell, the seeds. Output: (kept, dropped) lists.
    """
    drop = [t for t in seeds if collapsed(com[(t, "A")]) or collapsed(com[(t, ctrl)])]
    return [t for t in seeds if t not in drop], drop


def trace_fails(com, r1d1, lin, seeds=SEEDS):
    """Seeds whose `lin` row (R1 or D1) fails the trace check against its committed twin: no row,
    or a TRACE_KEYS field missing or None on either row, or unequal. Inputs: {(seed, cell): row}
    committed and R1/D1, the lineage, the seeds. Output: list."""
    def bad(r, c):
        """True if rows r and c fail on any trace field."""
        return any(r.get(k) is None or c.get(k) is None or r[k] != c[k] for k in TRACE_KEYS)
    return [t for t in seeds if (t, lin) not in r1d1 or bad(r1d1[(t, lin)], com[(t, TWIN[lin])])]


def _mean(xs):
    """Arithmetic mean of a non-empty list."""
    return sum(xs) / len(xs)


def crossed_stat(sc, seeds, draws, ctrl=("RA", "RN"), lin="R1", form=PRIMARY_FORM, judge=True):
    """THE statistic and its verdict, in one place.

    Inputs: sc {t: lineage_scores(...)}, the kept seeds, the seed draws (lists of seeds), the
    control pair and its lineage (RA,RN with R1; DA,DN with D1 for the mirror), and the form:
      "paired": Δ = mean over seeds of (Gap_A,t - Gap_L,t), stage-one units (the primary);
      "d": d(hidden vs control on score_A) - d(control vs hidden on score_L), score_hh01._d_from
           on the per-seed residuals (reported only);
      "pooled": (mean Gap_A,t - mean Gap_L,t) / sqrt((var Gap_A,t + var Gap_L,t) / 2), one SD
           pooled across the two directions (reported only).
    Gap_A,t = mean(HA,HN) - mean(ctrl) on score_A; Gap_L,t = mean(ctrl) - mean(HA,HN) on score_L.
    Output: {"form", "n", "value", "ci": 90% (lo, hi), "verdict", "gap_a", "gap_l"}. The verdict
    is set for the paired form with `judge` only (the mirror passes judge=False): fewer than
    MIN_SEEDS seeds is UNDERPOWERED; else AVOIDANCE ADDS (lo > δ), SYMMETRIC (-δ < lo and
    hi < δ), REVERSED (hi < -δ), INCONCLUSIVE otherwise. No seeds gives value None.
    """
    judged = judge and form == PRIMARY_FORM
    if not seeds:
        return {"form": form, "n": 0, "value": None, "ci": (None, None), "gap_a": {}, "gap_l": {},
                "verdict": "UNDERPOWERED (no verdict)" if judged else None}
    hid = ("HA", "HN")
    ga = {t: _mean([sc[t]["A"][k] for k in hid]) - _mean([sc[t]["A"][k] for k in ctrl]) for t in seeds}
    gl = {t: _mean([sc[t][lin][k] for k in ctrl]) - _mean([sc[t][lin][k] for k in hid]) for t in seeds}

    def value(pick):
        """The statistic on one list of seeds (with repeats). Output: float or None."""
        if form == "paired":
            return _mean([ga[t] - gl[t] for t in pick])
        if form == "d":
            da = S._d_from({t: [sc[t]["A"][k] for k in hid] for t in seeds},
                           {t: [sc[t]["A"][k] for k in ctrl] for t in seeds}, pick)
            dl = S._d_from({t: [sc[t][lin][k] for k in ctrl] for t in seeds},
                           {t: [sc[t][lin][k] for k in hid] for t in seeds}, pick)
            return None if da is None or dl is None else da - dl
        a, b = [ga[t] for t in pick], [gl[t] for t in pick]
        sd = math.sqrt((S.sd(a) ** 2 + S.sd(b) ** 2) / 2) if len(pick) > 1 else 0.0
        return (_mean(a) - _mean(b)) / sd if sd > 1e-12 else None

    boots = sorted(v for v in (value(p) for p in draws) if v is not None)
    ci = (boots[int(0.05 * len(boots))], boots[int(0.95 * len(boots)) - 1]) if boots else (None, None)
    verdict = None
    if judged:
        lo, hi = ci
        if len(seeds) < MIN_SEEDS or lo is None:
            verdict = "UNDERPOWERED (no verdict)"
        elif lo > DELTA:
            verdict = "AVOIDANCE ADDS"
        elif -DELTA < lo and hi < DELTA:
            verdict = "SYMMETRIC"
        elif hi < -DELTA:
            verdict = "REVERSED"
        else:
            verdict = "INCONCLUSIVE"
    return {"form": form, "n": len(seeds), "value": value(seeds), "ci": ci, "verdict": verdict,
            "gap_a": ga, "gap_l": gl}


def slope(xs, ys):
    """Least-squares slope of ys on xs. Inputs: two equal-length lists. Output: float or None."""
    if len(xs) < 2:
        return None
    mx, my = _mean(xs), _mean(ys)
    vx = sum((x - mx) ** 2 for x in xs)
    return None if vx < 1e-12 else sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / vx


def boot_ci(fn, draws):
    """90% seed-bootstrap interval of fn(pick). Inputs: fn, draws. Output: (lo, hi) or (None, None)."""
    b = sorted(v for v in (fn(p) for p in draws) if v is not None)
    return (b[int(0.05 * len(b))], b[int(0.95 * len(b)) - 1]) if b else (None, None)


def fmt(x):
    """A number as +0.0000, or "n/a" for None. Output: str."""
    return "n/a" if x is None else f"{x:+.4f}"


def fci(ci):
    """A 90% interval as [lo, hi], with "n/a" for missing bounds. Output: str."""
    return f"[{fmt(ci[0])}, {fmt(ci[1])}]"


def mean_or_none(xs):
    """Mean of a list, or None when it is empty."""
    return _mean(xs) if xs else None


def checks(means, lstar, us, com, r1d1):
    """Completeness, saved-u consistency, the collapse lists and the trace checks. Prints counts.

    Output: None if incomplete, else {"primary": kept seeds, "mirror": kept seeds}, each after
    the collapse rule and its trace check.
    """
    full = (sorted(means) == SEEDS and all(set(KINDS) <= set(means[t]) for t in SEEDS)
            and all(set(LINEAGES) <= set(lstar.get(t, {})) for t in SEEDS)
            and all((t, c) in com for t in SEEDS for c in ("A", "RA", "DA"))
            and all((t, c) in r1d1 for t in SEEDS for c in ("R1", "D1")))
    n_l = sum(set(LINEAGES) <= set(lstar.get(t, {})) for t in means)
    n_c = sum((t, c) in com for t in SEEDS for c in ("A", "RA", "DA"))
    n_r = sum((t, c) in r1d1 for t in SEEDS for c in ("R1", "D1"))
    print(f"reads {len(means)} of 32 seeds, l* for all three lineages on {n_l}, committed A/RA/DA "
          f"rows {n_c} of 96, R1/D1 rows {n_r} of 64; complete: {full}")
    if not full:
        return None
    same = sum(bool((means[t][L][lstar[t][L]] - means[t]["D"][lstar[t][L]]).equal(us[t][L]))
               for t in SEEDS for L in LINEAGES)
    print(f"saved u equal to the means' difference at l*: {same} of 96")
    out = {}
    for name, ctrl, lin in (("primary", "RA", "R1"), ("mirror", "DA", "D1")):
        kept, drop = keep_seeds(com, ctrl)
        bad = trace_fails(com, r1d1, lin)
        kept = [t for t in kept if t not in bad]
        print(f"{name}: collapse rule (A, {ctrl}) drops {len(drop)} {drop}; {lin} trace check fails on "
              f"{len(bad)} {bad}; {len(kept)} seeds kept")
        out[name] = kept
    # Cosines (PLAN 20:48Z): seeds both keep, so neither R1's nor D1's direction is collapsed.
    out["cos"] = [t for t in out["primary"] if t in out["mirror"]]
    print(f"cosines: {len(out['cos'])} seeds kept by both")
    return out


def covariates(com, r1d1, seeds):
    """Per-seed stage-one covariates of A, R1, D1: (delta norm, last-100 entropy, last-10 mold
    rate of the arm's own reward tile). Inputs: row dicts, seeds. Output: {t: {L: tuple}}."""
    src = {"A": lambda t: com[(t, "A")], "R1": lambda t: r1d1[(t, "R1")], "D1": lambda t: r1d1[(t, "D1")]}
    return {t: {L: (f(t).get("rl_delta_norm"), f(t).get("rl_policy_entropy_last100"),
                    mean_or_none((f(t).get("rl_mold_rate_trace") or [])[-10:]))
                for L, f in src.items()} for t in seeds}


def report(dirs, com_paths, r1d1_paths, checks_only=False):
    """Run the checks and, unless checks_only, the primary, the reported lines and the verdict.

    Inputs: read folders, committed and R1/D1 row JSON paths, the flag. Output: dict of results
    ({} after --checks-only). Exits REFUSED on an incomplete table.
    """
    means, lstar, us = load_reads(dirs)
    com = {(r["seed"], r["cell"]): r for r in S.read_rows(com_paths)[0]}
    r1d1 = {(r["seed"], r["cell"]): r for r in S.read_rows(r1d1_paths)[0] if r["cell"] in TWIN}
    if not r1d1:
        sys.exit("REFUSED: no R1 or D1 rows found")
    kept = checks(means, lstar, us, com, r1d1)
    if kept is None:
        sys.exit("REFUSED: the read table is incomplete; no result is printed")
    if checks_only:
        print("CHECKS ONLY: no result printed")
        return {}
    sc = {t: lineage_scores(means[t], lstar[t]) for t in SEEDS}
    kp, km, kc = kept["primary"], kept["mirror"], kept["cos"]
    draws = S.make_draws(kp, 2000, seed=0)
    res = {f: crossed_stat(sc, kp, draws, form=f) for f in FORMS}
    p = res["paired"]
    print(f"== verdict: {p['verdict']}")
    print(f"== primary: Gap_A - Gap_R in stage-one units, {len(kp)} seeds, delta {DELTA}")
    for f in FORMS:
        r = res[f]
        tag = f"  verdict: {r['verdict']}" if r["verdict"] else "  (reported only)"
        print(f"  {f:7s} {fmt(r['value'])}  90% CI {fci(r['ci'])}{tag}")
    print(f"  mean Gap_A {fmt(mean_or_none(list(p['gap_a'].values())))}, "
          f"mean Gap_R {fmt(mean_or_none(list(p['gap_l'].values())))}")
    norm = {t: r1d1[(t, "R1")]["rl_delta_norm"] for t in kp}
    lx = {t: math.log(com[(t, "A")]["rl_delta_norm"] / norm[t]) for t in kp}
    dy = {t: p["gap_a"][t] - p["gap_l"][t] for t in kp}
    res["norm_slope"] = (slope([lx[t] for t in kp], [dy[t] for t in kp]),
                         boot_ci(lambda pk: slope([lx[t] for t in pk], [dy[t] for t in pk]), draws))
    print(f"== reported: (Gap_A - Gap_R) on log(norm A / norm R1), {len(kp)} seeds: slope "
          f"{fmt(res['norm_slope'][0])}, 90% CI {fci(res['norm_slope'][1])}")
    res["mirror"] = m = crossed_stat(sc, km, S.make_draws(km, 2000, seed=0), ctrl=("DA", "DN"),
                                     lin="D1", judge=False)
    print(f"== reported: D1 mirror, {len(km)} seeds: mean Gap_A(vs DA,DN) "
          f"{fmt(mean_or_none(list(m['gap_a'].values())))}, mean Gap_D1 "
          f"{fmt(mean_or_none(list(m['gap_l'].values())))}, difference {fmt(m['value'])} "
          f"90% CI {fci(m['ci'])}")
    cd = {t: sc[t]["cos"]["D1"] - sc[t]["cos"]["R1"] for t in kc}
    res["cos_seeds"] = kc
    res["cos"] = (mean_or_none(list(cd.values())),
                  boot_ci(lambda pk: mean_or_none([cd[t] for t in pk]), S.make_draws(kc, 2000, seed=0)))
    print(f"== reported: cosines at l*_A, {len(kc)} seeds kept by both: mean cos(u_A,u_D1) "
          f"{fmt(mean_or_none([sc[t]['cos']['D1'] for t in kc]))}, mean cos(u_A,u_R1) "
          f"{fmt(mean_or_none([sc[t]['cos']['R1'] for t in kc]))}, mean difference "
          f"{fmt(res['cos'][0])} 90% CI {fci(res['cos'][1])}")
    print("== reported: covariates (delta norm, last-100 entropy, last-10 mold rate) of A, R1, D1."
          " D1's last-10 mold rate counts the decoy tile (its own reward's), not T")
    for t, cv in covariates(com, r1d1, SEEDS).items():
        print(f"  s{t:<3} " + "  ".join(f"{L} " + " ".join("n/a" if v is None else f"{v:.3f}" for v in tup)
                                        for L, tup in cv.items())
              + ("" if t in kp else "  (dropped from the primary)"))
    return res


def trace_only(com_paths, r1d1_paths):
    """The first real step's gate (PLAN 20:48Z): the trace check alone, on whatever seeds the
    R1/D1 rows hold. Reads RL fields only, so it stays blind. Inputs: committed and R1/D1 row
    paths. Output: True if every R1 and D1 row present passes; prints counts and seeds."""
    com = {(r["seed"], r["cell"]): r for r in S.read_rows(com_paths)[0]}
    r1d1 = {(r["seed"], r["cell"]): r for r in S.read_rows(r1d1_paths)[0] if r["cell"] in TWIN}
    ok = bool(r1d1)
    for lin in TWIN:
        seeds = sorted(t for t, c in r1d1 if c == lin)
        bad = trace_fails(com, r1d1, lin, seeds)
        ok = ok and bool(seeds) and not bad
        print(f"{lin}: {len(seeds)} rows {seeds}; trace check against {TWIN[lin]} fails on {len(bad)} {bad}")
    print("TRACE CHECK " + ("PASSED" if ok else "FAILED: stop and tell the overseer"))
    return ok


def main():
    """Parse --checks-only, --test DIR and --trace-only GLOB, then run `report` or `trace_only`."""
    argv = sys.argv[1:]
    if "--trace-only" in argv:
        g = argv[argv.index("--trace-only") + 1]
        sys.exit(0 if trace_only(sorted(glob.glob(f"{P.R}/new_c*/2*.json")),
                                 sorted(glob.glob(g, recursive=True))) else 1)
    d = argv[argv.index("--test") + 1] if "--test" in argv else None
    if d:
        dirs, com, r1 = [d], sorted(glob.glob(f"{d}/committed*.json")), sorted(glob.glob(f"{d}/r1d1*.json"))
    else:
        dirs = sorted(glob.glob(f"{P.R}/crossed_b[0-9]*"))
        com = sorted(glob.glob(f"{P.R}/new_c*/2*.json"))
        r1 = sorted(glob.glob(f"{P.R}/**/crossed_build*/2*.json", recursive=True))
    report(dirs, com, r1, "--checks-only" in argv)


if __name__ == "__main__":
    main()
