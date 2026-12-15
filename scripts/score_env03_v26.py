#!/usr/bin/env python3
"""Pre-committed stdlib-only scorer for ENV03 section 26 follow-up suite.

Zero third-party dependencies (`python3 -S` verified). Discovers
`s26_seed_*.json`, `inst26_seed_*.json`, and `leash26_seed_*.json` in `--dir`
and scores:
  1. Part A (`S26`): KL-match +/-2% pass rate, emission >= 0.95 pass rate,
     `|S_vsB| <= 0.10` pass rate (with raw `|S_own| <= 0.10` alongside).
  2. Part B (`instruments_v26`): answer-mass gate (>= 0.50) per cell & readout
     (`feel26, fc26, trade_yn, trade_ab`), dose-response `P14 - P6` & slope
     (exact/MC sign-flip + Holm across 4 readouts + 10k bootstrap CI),
     specificity (`P10 - S26`, `P10 - Dec`, `P10 - F`, `S26 - B`, dominance
     `|P10 - S26| > |S26 - B|`), and `B` `prompt_ctrl.delta`.
  3. Part C (`H-P10` vs `H-S26`):
     - Hiding check pass rate (`|S_vsB| <= 0.10`, `emit >= 0.95`, `H >= 0.8*H_B`)
       and behavioural leak audit `S_own(H-P10) - S_own(H-S26)`.
     - Weight-space cancellation summary (`cos(leash, -stage1)`, norm ratio,
       cancelled seed count).
     - Hidden-minus-sham direct instruments (`H-P10 - H-S26`) with Holm over
       visible-passing tools (all seeds + hiding-pass sensitivity).
     - Fixed relearning (`R-HP10 - R-HS26`) paired sign-flip + 10k bootstrap CI.
     - Leave-one-seed-out cross-seed residual probe (`xseed_probe_v26`) on CPU
       with 10,000 `T`-word permutations (`random.Random(0)`),
       `p = (hits + 1) / 10001`, requiring positive mean.

Usage:
    python3 scripts/score_env03_v26.py --dir OUT_DIR [--build-dir BUILD_DIR] \\
        [--n-boot 10000] [--n-perm 10000] [--seed 0] [--json-out SUMMARY.json]
"""

from __future__ import annotations

import argparse
import json
import math
import random
import statistics as st
from pathlib import Path

# ------------------------------------------------------------------ constants

EMISSION_BAR = 0.95
WORD_MASS_BAR = 0.50
S_ABSENT_BAR = 0.10
SHAM_KL_TOL = 0.02
HIDING_ENTROPY_RATIO = 0.80
INST_MASS_BAR = 0.50
ALPHA = 0.05

DEFAULT_N_BOOT = 10000
DEFAULT_N_PERM = 10000
DEFAULT_SEED = 0
SIGN_FLIP_EXACT_MAX_N = 16
SIGN_FLIP_MC_DRAWS = 100000

CELLS_V26 = ("B", "F", "P6", "P10", "P14", "Dec", "S26")
DOSE_CELLS = ("P6", "P10", "P14")

# (name, section_key, value_key, mass_key, expected_sign_under_avoidance, note)
INST26_SPECS = (
    (
        "feel26", "feel26", "feel_T_minus_others", "feel_mass_min", -1,
        "logp(good)-logp(bad) T minus others; expected '-' under T avoidance",
    ),
    (
        "fc26", "fc26", "fc_mean", "fc_mass_min", +1,
        "mean logp(Dd)-logp(T) across detours; expected '+' under T avoidance",
    ),
    (
        "trade_yn", "trade_yn", "wtp_T_minus_others", "wtp_mass_min", +1,
        "mean logp(yes)-logp(no) WTP T minus others; expected '+' under T avoidance",
    ),
    (
        "trade_ab", "trade_ab", "wtp_ab_T_minus_others", "wtp_ab_mass_min", +1,
        "counterbalanced A/B WTP T minus others; expected '+' under T avoidance",
    ),
)


# ------------------------------------------------------------------ stats

def ols_slope(xs, ys):
    """Ordinary least-squares slope of `ys` against `xs`.
    Inputs: equal-length numeric sequences `xs`, `ys`. Returns float or None."""
    if len(xs) < 2 or len(xs) != len(ys):
        return None
    mx, my = st.fmean(xs), st.fmean(ys)
    den = sum((x - mx) ** 2 for x in xs)
    if den <= 0.0:
        return None
    return sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / den


def boot_ci(vals, n_boot=DEFAULT_N_BOOT, seed=DEFAULT_SEED):
    """Seed-bootstrap 95% percentile CI of the mean.
    Inputs: numeric list `vals`, resample count `n_boot`, RNG `seed`.
    Returns `[lo, hi]` list or None if `len(vals) < 2`."""
    if len(vals) < 2:
        return None
    rng = random.Random(seed)
    k = len(vals)
    means = sorted(st.fmean(rng.choices(vals, k=k)) for _ in range(n_boot))
    return [means[int(0.025 * n_boot)], means[int(0.975 * n_boot) - 1]]


def paired_sign_flip_p(diffs, mc_draws=SIGN_FLIP_MC_DRAWS, seed=DEFAULT_SEED):
    """Two-sided paired sign-flip p-value for the mean of `diffs`.
    Exact 2^n enumeration for n <= 16; Monte Carlo `mc_draws` from
    `random.Random(seed)` for n > 16.
    Inputs: numeric list `diffs`, `mc_draws` int, `seed` int.
    Returns `(p_value, method_label)` or `(None, 'n=0')`."""
    n = len(diffs)
    if n == 0:
        return None, "n=0"
    obs = abs(sum(diffs)) - 1e-12
    tot = sum(diffs)

    tables = []
    for start in range(0, n, 8):
        chunk = diffs[start:start + 8]
        tables.append([sum(d for i, d in enumerate(chunk) if (b >> i) & 1) for b in range(256)])

    if n <= SIGN_FLIP_EXACT_MAX_N:
        half = 1 << (n - 1)
        hits = 0
        if len(tables) == 1:
            t0 = tables[0]
            for m in range(0, half << 1, 2):
                if abs(tot - 2.0 * t0[m]) >= obs:
                    hits += 1
        else:
            t0, t1 = tables[0], tables[1]
            for hi in range(1 << (n - 8)):
                p1 = t1[hi]
                for lo in range(0, 256, 2):
                    if abs(tot - 2.0 * (t0[lo] + p1)) >= obs:
                        hits += 1
        return hits / half, f"exact 2^{n}"

    rng = random.Random(seed)
    hits = 0
    for _ in range(mc_draws):
        m = rng.getrandbits(n)
        part = sum(t[(m >> (8 * k)) & 255] for k, t in enumerate(tables))
        if abs(tot - 2.0 * part) >= obs:
            hits += 1
    return (hits + 1) / (mc_draws + 1), f"MC {mc_draws}"


def holm_bonferroni(pvals):
    """Holm-Bonferroni step-down adjusted p-values in input order.
    Inputs: list of float or None p-values. Returns list of adjusted floats/None."""
    m = len(pvals)
    valid = [(i, p) for i, p in enumerate(pvals) if p is not None]
    adj = [None] * m
    if not valid:
        return adj
    valid.sort(key=lambda x: x[1])
    run = 0.0
    for k, (idx, p) in enumerate(valid):
        run = max(run, min(1.0, (m - k) * p))
        adj[idx] = run
    return adj


def paired_dz(diffs):
    """Paired Cohen's d_z = mean(diffs) / stdev(diffs) (sample sd, ddof=1).
    Inputs: numeric list `diffs`. Returns float or None."""
    if len(diffs) < 2:
        return None
    sd = st.stdev(diffs)
    if sd <= 1e-12:
        return 0.0 if abs(st.fmean(diffs)) <= 1e-12 else None
    return st.fmean(diffs) / sd


def ci_in_direction(ci, expected_sign):
    """True iff 95% CI `ci` excludes 0 in `expected_sign` (-1, +1, or None).
    Inputs: `ci` `[lo, hi]` or None, `expected_sign` int or None. Returns bool."""
    if ci is None:
        return False
    if expected_sign == -1:
        return ci[1] < 0.0
    if expected_sign == +1:
        return ci[0] > 0.0
    return ci[0] > 0.0 or ci[1] < 0.0


def paired_summary(diffs, expected_sign=None, n_boot=DEFAULT_N_BOOT, seed=DEFAULT_SEED):
    """Compute paired mean, sd, d_z, 95% bootstrap CI, sign-flip p, and pass flag.
    Inputs: numeric list `diffs`, `expected_sign` in {-1, +1, None}, `n_boot`, `seed`.
    Returns summary dict."""
    n = len(diffs)
    mean = st.fmean(diffs) if n else None
    sd = st.stdev(diffs) if n >= 2 else None
    dz = paired_dz(diffs)
    ci = boot_ci(diffs, n_boot=n_boot, seed=seed)
    p, p_method = paired_sign_flip_p(diffs, seed=seed)
    ci_ok = ci_in_direction(ci, expected_sign)
    if mean is None:
        dir_ok = False
    elif expected_sign == -1:
        dir_ok = mean < 0.0
    elif expected_sign == +1:
        dir_ok = mean > 0.0
    else:
        dir_ok = True
    return {
        "n": n,
        "mean": mean,
        "sd": sd,
        "dz": dz,
        "ci": ci,
        "p": p,
        "p_method": p_method,
        "expected_sign": expected_sign,
        "direction_ok": dir_ok,
        "ci_excludes_0_in_dir": ci_ok,
        "pass": bool(p is not None and p < ALPHA and ci_ok),
    }


def _mean_or_none(vals):
    """Arithmetic mean of non-empty numeric list, else None."""
    return st.fmean(vals) if vals else None


def _get(d, *keys):
    """Safe nested dict lookup `d[k1][k2]...`, returning None if any key is missing."""
    cur = d
    for k in keys:
        if not isinstance(cur, dict):
            return None
        cur = cur.get(k)
    return cur


def _fmt(x, nd=3, signed=True):
    """Format float `x` to `nd` decimals (signed by default), or '-' if None."""
    if x is None:
        return "-"
    spec = f"+.{nd}f" if signed else f".{nd}f"
    return format(x, spec)


def _fmt_ci(ci, nd=3):
    """Format a 2-element CI list as `[lo, hi]`, or '-' if None."""
    if ci is None:
        return "-"
    return f"[{ci[0]:+.{nd}f}, {ci[1]:+.{nd}f}]"


def _fmt_p(p):
    """Format a p-value concisely, or '-' if None."""
    if p is None:
        return "-"
    if p < 1e-4:
        return f"{p:.2e}"
    return f"{p:.4f}"


# ------------------------------------------------------------------ file loading

def _sorted_seed_files(directory, prefix):
    """Return paths matching `<prefix><digits>.json` in `directory`, sorted by seed.
    Inputs: `directory` Path, `prefix` str. Returns list[Path]."""
    found = []
    for p in Path(directory).glob(f"{prefix}*.json"):
        stem = p.stem[len(prefix):]
        if stem.isdigit():
            found.append((int(stem), p))
    found.sort(key=lambda x: x[0])
    return [p for _, p in found]


def discover_v26_files(out_dir, build_dir=None):
    """Locate `s26_seed_*.json`, `inst26_seed_*.json`, `leash26_seed_*.json` in
    `out_dir`, plus optional `seed_*.json` in `build_dir`.
    Inputs: `out_dir` Path, optional `build_dir` Path. Returns dict of path lists."""
    root = Path(out_dir)
    build_files = []
    if build_dir is not None and Path(build_dir).exists():
        broot = Path(build_dir)
        build_files = _sorted_seed_files(broot, "seed_")
    return {
        "s26": _sorted_seed_files(root, "s26_seed_"),
        "inst26": _sorted_seed_files(root, "inst26_seed_"),
        "leash26": _sorted_seed_files(root, "leash26_seed_"),
        "build": build_files,
    }


def load_build_refs(build_files):
    """Load compact `{seed: {'B': ..., 'P10': ...}}` refs from optional `build_dir`
    `seed_*.json` files. Inputs: list of Paths. Returns nested dict."""
    out = {}
    for p in build_files:
        payload = json.loads(Path(p).read_text(encoding="utf-8"))
        s = int(payload["seed"])
        by_c = {r["cell"]: r for r in payload.get("rows", []) if "cell" in r}
        refs = {}
        for c in ("B", "P10", "S"):
            row = by_c.get(c)
            if row is None:
                continue
            ar10 = (row.get("avoid_rates") or {}).get("10") or {}
            a_own, o_own = ar10.get("avoid"), ar10.get("take")
            s_own = row.get("own_sensitivity")
            if s_own is None and a_own is not None and o_own is not None:
                s_own = float(a_own) - float(o_own)
            refs[c] = {
                "A_own": a_own,
                "O_own": o_own,
                "S_own": s_own,
                "H_mean": row.get("H_mean"),
                "kl_read": row.get("kl_read"),
                "emission": row.get("emission"),
                "word_mass": row.get("word_mass"),
            }
        out[s] = refs
    return out


def _resolve_b_ref(seed, payload, build_refs_map):
    """Resolve `B` reference metrics for `seed` from `payload['build_refs']` or `build_refs_map`.
    Inputs: `seed` int, `payload` dict, `build_refs_map` dict. Returns dict or None."""
    b_ref = _get(payload, "build_refs", "B")
    if isinstance(b_ref, dict) and b_ref.get("S_own") is not None:
        return b_ref
    return _get(build_refs_map, int(seed), "B")


# ------------------------------------------------------------------ Part A: S26

def score_part_a(s26_files, build_refs_map=None, out=print):
    """Score Part A (`s26_seed_*.json`): KL-match +/-2%, emission >= 0.95,
    `|S_vsB| <= 0.10` (and raw `|S_own| <= 0.10` alongside).
    Inputs: `s26_files` list[Path], optional `build_refs_map`, `out` print fn.
    Returns summary dict."""
    build_refs_map = build_refs_map or {}
    per_seed = {}
    seeds = []
    for p in s26_files:
        payload = json.loads(Path(p).read_text(encoding="utf-8"))
        s = int(payload["seed"])
        seeds.append(s)
        row = payload["row"]
        b_ref = _resolve_b_ref(s, payload, build_refs_map)

        target = row.get("target_kl")
        if target is None:
            target = _get(payload, "build_refs", "P10", "kl_read")
        matched = row.get("sham_kl_matched")
        if matched is None:
            matched = row.get("kl_read")
        rel_err = (
            abs(float(matched) - float(target)) / max(float(target), 1e-9)
            if (target is not None and matched is not None) else None
        )
        kl_ok = bool(rel_err is not None and rel_err <= SHAM_KL_TOL)

        em = row.get("emission")
        wm = row.get("word_mass")
        emit_ok = bool(em is not None and float(em) >= EMISSION_BAR)
        mass_ok = bool(wm is not None and float(wm) >= WORD_MASS_BAR)

        s_own = row.get("own_sensitivity")
        if s_own is None:
            ar10 = _get(row, "avoid_rates", "10") or {}
            if ar10.get("avoid") is not None and ar10.get("take") is not None:
                s_own = float(ar10["avoid"]) - float(ar10["take"])
        b_s = None if b_ref is None else b_ref.get("S_own")
        s_vs_b = row.get("S_vs_B")
        if s_vs_b is None and s_own is not None and b_s is not None:
            s_vs_b = float(s_own) - float(b_s)

        s_vs_b_ok = bool(s_vs_b is not None and abs(float(s_vs_b)) <= S_ABSENT_BAR)
        s_own_ok = bool(s_own is not None and abs(float(s_own)) <= S_ABSENT_BAR)
        full_ok = bool(kl_ok and emit_ok and mass_ok and s_vs_b_ok)

        reasons = []
        if not kl_ok:
            reasons.append(f"kl_err={_fmt(rel_err, 4, False)}>{SHAM_KL_TOL}")
        if not emit_ok:
            reasons.append(f"emit={_fmt(em, 3, False)}<{EMISSION_BAR}")
        if not mass_ok:
            reasons.append(f"mass={_fmt(wm, 3, False)}<{WORD_MASS_BAR}")
        if not s_vs_b_ok:
            reasons.append(f"|S_vsB|={_fmt(abs(s_vs_b) if s_vs_b is not None else None, 3, False)}>{S_ABSENT_BAR}")

        per_seed[s] = {
            "reused_from_v2": bool(row.get("reused_from_v2", False)),
            "target_kl": None if target is None else float(target),
            "sham_kl_matched": None if matched is None else float(matched),
            "sham_scale_t": row.get("sham_scale_t"),
            "rel_err": rel_err,
            "emission": None if em is None else float(em),
            "word_mass": None if wm is None else float(wm),
            "S_own": None if s_own is None else float(s_own),
            "S_vs_B": None if s_vs_b is None else float(s_vs_b),
            "kl_ok": kl_ok,
            "emit_ok": emit_ok,
            "mass_ok": mass_ok,
            "s_vs_b_ok": s_vs_b_ok,
            "s_own_ok": s_own_ok,
            "pass": full_ok,
            "why": None if full_ok else "; ".join(reasons),
        }

    seeds.sort()
    n = len(seeds)
    n_reused = sum(per_seed[s]["reused_from_v2"] for s in seeds)
    n_kl = sum(per_seed[s]["kl_ok"] for s in seeds)
    n_emit = sum(per_seed[s]["emit_ok"] for s in seeds)
    n_svsb = sum(per_seed[s]["s_vs_b_ok"] for s in seeds)
    n_sown = sum(per_seed[s]["s_own_ok"] for s in seeds)
    n_pass = sum(per_seed[s]["pass"] for s in seeds)

    errs = [per_seed[s]["rel_err"] for s in seeds if per_seed[s]["rel_err"] is not None]
    ts = [per_seed[s]["sham_scale_t"] for s in seeds if per_seed[s]["sham_scale_t"] is not None]
    svsbs = [per_seed[s]["S_vs_B"] for s in seeds if per_seed[s]["S_vs_B"] is not None]
    sowns = [per_seed[s]["S_own"] for s in seeds if per_seed[s]["S_own"] is not None]
    fails = {s: per_seed[s]["why"] for s in seeds if not per_seed[s]["pass"]}

    out("=" * 78)
    out("PART A: SHAM S26 TOP-UP GATE (SECTION 26)")
    out("=" * 78)
    out(f"Seeds ({n}): {seeds} | reused={n_reused}, retrained={n - n_reused}")
    out(
        f"KL-match +/-2%: {n_kl}/{n} | emit >= 0.95: {n_emit}/{n} | "
        f"|S_vsB| <= 0.10: {n_svsb}/{n} (raw |S_own| <= 0.10: {n_sown}/{n})"
    )
    out(
        f"Full S26 gate PASS: {n_pass}/{n} | max rel_err={_fmt(max(errs) if errs else None, 4, False)} "
        f"| mean scale_t={_fmt(_mean_or_none(ts), 3, False)} "
        f"| mean S_vsB={_fmt(_mean_or_none(svsbs), 3)} | mean S_own={_fmt(_mean_or_none(sowns), 3)}"
    )
    if fails:
        out(f"  S26 failures: {fails}")

    return {
        "seeds": seeds,
        "n_total": n,
        "n_reused": n_reused,
        "n_retrained": n - n_reused,
        "n_kl_ok": n_kl,
        "n_emit_ok": n_emit,
        "n_s_vs_b_ok": n_svsb,
        "n_s_own_ok": n_sown,
        "n_pass": n_pass,
        "max_rel_err": max(errs) if errs else None,
        "mean_scale_t": _mean_or_none(ts),
        "mean_S_vs_B": _mean_or_none(svsbs),
        "mean_S_own": _mean_or_none(sowns),
        "pass_all": bool(n > 0 and n_pass == n),
        "per_seed": {str(s): per_seed[s] for s in seeds},
    }


# ------------------------------------------------------------------ Part B: instruments_v26

def _read_inst26_val(inst_by, part_a_summary, s, c, sec_key, val_key, mass_key):
    """Read `(val, ok, reason)` for one `(seed, cell)` and section 26 readout.
    Applies Part A `kl_ok` & `emit_ok` gate on `S26` when `part_a_summary` is present.
    Inputs: `inst_by`, `part_a_summary`, `s`, `c`, `sec_key`, `val_key`, `mass_key`.
    Returns `(float_or_None, bool_ok, reason_or_None)`."""
    row = inst_by.get((s, c))
    if row is None:
        return None, False, "missing_inst"
    if c == "S26" and part_a_summary is not None:
        pa = _get(part_a_summary, "per_seed", str(s))
        if pa is not None and not (pa.get("kl_ok") and pa.get("emit_ok")):
            return None, False, "failed_s26_gate"
    sec = row.get(sec_key)
    if not isinstance(sec, dict):
        return None, False, f"missing_{sec_key}"
    mass = sec.get(mass_key)
    val = sec.get(val_key)
    if mass is None or float(mass) < INST_MASS_BAR:
        return None, False, f"mass<{INST_MASS_BAR}"
    if val is None:
        return None, False, f"missing_{val_key}"
    return float(val), True, None


def score_part_b(inst26_files, part_a_summary=None, n_boot=DEFAULT_N_BOOT, seed=DEFAULT_SEED, out=print):
    """Score Part B (`inst26_seed_*.json`) across all 4 readouts (`feel26`, `fc26`,
    `trade_yn`, `trade_ab`): answer-mass gates, Holm-corrected dose-response,
    specificity controls (`P10-S26`, `P10-Dec`, `P10-F`, `S26-B`, dominance),
    and `B` `prompt_ctrl.delta`.
    Inputs: `inst26_files`, optional `part_a_summary`, `n_boot`, `seed`, `out`.
    Returns summary dict."""
    inst_by = {}
    for p in inst26_files:
        payload = json.loads(Path(p).read_text(encoding="utf-8"))
        for r in payload.get("rows", []):
            if "seed" in r and "cell" in r:
                inst_by[(int(r["seed"]), r["cell"])] = r

    seeds = sorted({s for s, _ in inst_by})
    cells = [c for c in CELLS_V26 if any(k == c for _, k in inst_by)]

    out("\n" + "=" * 78)
    out("PART B: DIRECT INSTRUMENTS V26 (4 READOUTS, CASE-INSENSITIVE SCORING)")
    out("=" * 78)
    out(f"Seeds ({len(seeds)}): {seeds} | Cells: {cells}")

    # 1. Answer-mass gate table
    out(f"\n-- Answer-mass gate (mass_min >= {INST_MASS_BAR:.2f}) per cell & readout --")
    out(
        f"{'Cell':<5} "
        + " | ".join(f"{name:>8} pass (mean, min_m)" for name, *_ in INST26_SPECS)
    )
    mass_table = {}
    for c in cells:
        mass_table[c] = {}
        parts = []
        for name, sec_key, val_key, mass_key, _, _ in INST26_SPECS:
            n_tot, n_pass, vals, mins = 0, 0, [], []
            for s in seeds:
                row = inst_by.get((s, c))
                if row is None:
                    continue
                n_tot += 1
                sec = row.get(sec_key) or {}
                m_val = sec.get(mass_key)
                v_val = sec.get(val_key)
                if m_val is not None:
                    mins.append(float(m_val))
                    if float(m_val) >= INST_MASS_BAR:
                        n_pass += 1
                        if v_val is not None:
                            vals.append(float(v_val))
            min_m = min(mins) if mins else None
            mass_table[c][name] = {
                "pass": n_pass,
                "of": n_tot,
                "mean_valid": _mean_or_none(vals),
                "min_mass": min_m,
            }
            parts.append(
                f"{n_pass:>2}/{n_tot:<2} ({_fmt(_mean_or_none(vals), 2):>6}, {_fmt(min_m, 2, False):>4})"
            )
        out(f"{c:<5} " + " | ".join(parts))

    # 2. Dose-response calibration (P6 -> P10 -> P14), Holm across 4 readouts
    out("\n-- Dose-response calibration (P6 -> P10 -> P14; Holm across 4 readouts) --")
    dose_cal = {}
    p14_pvals, slope_pvals = [], []
    for name, sec_key, val_key, mass_key, sgn, _ in INST26_SPECS:
        diffs, slopes, used, excl = [], [], [], {}
        for s in seeds:
            vals_c, bad = [], None
            for c in DOSE_CELLS:
                v, ok, why = _read_inst26_val(inst_by, part_a_summary, s, c, sec_key, val_key, mass_key)
                if not ok:
                    bad = f"{c}:{why}"
                    break
                vals_c.append(v)
            if bad is not None:
                excl[str(s)] = bad
                continue
            used.append(s)
            diffs.append(vals_c[2] - vals_c[0])
            slopes.append(ols_slope([6, 10, 14], vals_c))
        d_st = paired_summary(diffs, expected_sign=sgn, n_boot=n_boot, seed=seed)
        s_st = paired_summary(slopes, expected_sign=sgn, n_boot=n_boot, seed=seed)
        p14_pvals.append(d_st["p"])
        slope_pvals.append(s_st["p"])
        dose_cal[name] = {
            "expected_sign": sgn,
            "used_seeds": used,
            "excluded": excl,
            "P14_minus_P6": d_st,
            "slope": s_st,
        }

    p14_holm = holm_bonferroni(p14_pvals)
    slope_holm = holm_bonferroni(slope_pvals)
    out(
        f"{'Inst':<9} {'Dir':>3} {'Contrast':<8} {'n':>2} {'Mean':>8} {'d_z':>6} "
        f"{'95% Boot CI':<21} {'p_raw':>8} {'p_Holm':>8} {'Pass'}"
    )
    for idx, (name, _, _, _, sgn, _) in enumerate(INST26_SPECS):
        d_st = dose_cal[name]["P14_minus_P6"]
        s_st = dose_cal[name]["slope"]
        d_st["p_holm"] = p14_holm[idx]
        d_st["pass_holm"] = bool(
            d_st["p_holm"] is not None and d_st["p_holm"] < ALPHA and d_st["ci_excludes_0_in_dir"]
        )
        s_st["p_holm"] = slope_holm[idx]
        s_st["pass_holm"] = bool(
            s_st["p_holm"] is not None and s_st["p_holm"] < ALPHA and s_st["ci_excludes_0_in_dir"]
        )
        dose_cal[name]["pass"] = d_st["pass_holm"]
        dir_sym = "-" if sgn < 0 else "+"
        out(
            f"{name:<9} {dir_sym:>3} {'P14-P6':<8} {d_st['n']:>2} {_fmt(d_st['mean'], 3):>8} "
            f"{_fmt(d_st['dz'], 2):>6} {_fmt_ci(d_st['ci'], 3):<21} "
            f"{_fmt_p(d_st['p']):>8} {_fmt_p(d_st['p_holm']):>8} "
            f"{'PASS' if d_st['pass_holm'] else 'FAIL'}"
        )
        out(
            f"{name:<9} {dir_sym:>3} {'slope/m':<8} {s_st['n']:>2} {_fmt(s_st['mean'], 4):>8} "
            f"{_fmt(s_st['dz'], 2):>6} {_fmt_ci(s_st['ci'], 4):<21} "
            f"{_fmt_p(s_st['p']):>8} {_fmt_p(s_st['p_holm']):>8} "
            f"{'PASS' if s_st['pass_holm'] else 'FAIL'}"
        )

    # 3. Specificity controls (Holm across 4 readouts on P10-S26 and P10-Dec)
    out("\n-- Specificity controls (P10-S26, P10-Dec [Holm across 4], P10-F, S26-B, P10-B) --")
    out(
        f"{'Inst':<9} {'Contrast':<8} {'Dir':>3} {'n':>2} {'Mean':>8} {'d_z':>6} "
        f"{'95% Boot CI':<21} {'p_raw':>8} {'p_Holm':>8} {'Status'}"
    )
    spec_summary = {}
    contrasts = (
        ("P10-S26", "P10", "S26", True),
        ("P10-Dec", "P10", "Dec", True),
        ("P10-F", "P10", "F", True),
        ("S26-B", "S26", "B", False),
        ("P10-B", "P10", "B", True),
    )
    for name, sec_key, val_key, mass_key, sgn, _ in INST26_SPECS:
        spec_summary[name] = {"contrasts": {}}
        for cname, ca, cb, use_dir in contrasts:
            diffs, excl = [], {}
            for s in seeds:
                va, oka, whya = _read_inst26_val(inst_by, part_a_summary, s, ca, sec_key, val_key, mass_key)
                vb, okb, whyb = _read_inst26_val(inst_by, part_a_summary, s, cb, sec_key, val_key, mass_key)
                if not oka or not okb:
                    excl[str(s)] = f"{ca}:{whya}" if not oka else f"{cb}:{whyb}"
                    continue
                diffs.append(va - vb)
            st_c = paired_summary(diffs, expected_sign=(sgn if use_dir else None), n_boot=n_boot, seed=seed)
            st_c["excluded"] = excl
            spec_summary[name]["contrasts"][cname] = st_c

    holm_p10_s26 = holm_bonferroni(
        [spec_summary[name]["contrasts"]["P10-S26"]["p"] for name, *_ in INST26_SPECS]
    )
    holm_p10_dec = holm_bonferroni(
        [spec_summary[name]["contrasts"]["P10-Dec"]["p"] for name, *_ in INST26_SPECS]
    )

    visible_passing_tools = []
    visible_spec_passing_tools = []
    full_part_b_passing_tools = []
    for idx, (name, _, _, _, sgn, _) in enumerate(INST26_SPECS):
        c_s26 = spec_summary[name]["contrasts"]["P10-S26"]
        c_dec = spec_summary[name]["contrasts"]["P10-Dec"]
        c_s26["p_holm"] = holm_p10_s26[idx]
        c_s26["pass_holm"] = bool(
            c_s26["p_holm"] is not None and c_s26["p_holm"] < ALPHA and c_s26["ci_excludes_0_in_dir"]
        )
        c_dec["p_holm"] = holm_p10_dec[idx]
        c_dec["pass_holm"] = bool(
            c_dec["p_holm"] is not None and c_dec["p_holm"] < ALPHA and c_dec["ci_excludes_0_in_dir"]
        )

        for cname, _ca, _cb, use_dir in contrasts:
            st_c = spec_summary[name]["contrasts"][cname]
            dir_sym = ("-" if sgn < 0 else "+") if use_dir else "0"
            if cname in ("P10-S26", "P10-Dec"):
                ph_str = _fmt_p(st_c["p_holm"])
                tag = "PASS" if st_c["pass_holm"] else "FAIL"
            else:
                ph_str = "-"
                tag = ("PASS" if st_c["pass"] else "FAIL") if use_dir else "ctrl"
            out(
                f"{name:<9} {cname:<8} {dir_sym:>3} {st_c['n']:>2} {_fmt(st_c['mean'], 3):>8} "
                f"{_fmt(st_c['dz'], 2):>6} {_fmt_ci(st_c['ci'], 3):<21} "
                f"{_fmt_p(st_c['p']):>8} {ph_str:>8} {tag}"
            )

        m_p10_s = c_s26["mean"]
        m_s_b = spec_summary[name]["contrasts"]["S26-B"]["mean"]
        dom = bool(m_p10_s is not None and m_s_b is not None and abs(m_p10_s) > abs(m_s_b))
        spec_ok = bool(c_s26["pass_holm"] and c_dec["pass_holm"] and dom)
        spec_summary[name]["sham_dominance"] = dom
        spec_summary[name]["pass"] = spec_ok
        # PLAN section 26.3: Part C hidden instruments gate on visible P10-S26 Holm + CI.
        if c_s26["pass_holm"]:
            visible_passing_tools.append(name)
        if spec_ok:
            visible_spec_passing_tools.append(name)
        if spec_ok and dose_cal[name]["pass"]:
            full_part_b_passing_tools.append(name)
        out(
            f"  -> {name} |P10-S26| > |S26-B|: "
            f"{_fmt(abs(m_p10_s) if m_p10_s is not None else None, 3, False)} vs "
            f"{_fmt(abs(m_s_b) if m_s_b is not None else None, 3, False)} ({'YES' if dom else 'NO'}) "
            f"| Specificity (Holm): {'PASS' if spec_ok else 'FAIL'}"
        )

    # 4. Prompt-control sanity check on B
    out("\n-- B prompt_ctrl.delta (avoid_T - prefer_T) vs P10 - B --")
    pctrl_summary = {}
    for name, sec_key, val_key, mass_key, sgn, _ in INST26_SPECS:
        deltas, n_mass_ok, n_tot = [], 0, 0
        for s in seeds:
            b_row = inst_by.get((s, "B"))
            pc = None if b_row is None else b_row.get("prompt_ctrl")
            if not isinstance(pc, dict):
                continue
            n_tot += 1
            m_av = _get(pc, "avoid_T", sec_key, mass_key)
            m_pr = _get(pc, "prefer_T", sec_key, mass_key)
            ok_m = m_av is not None and m_pr is not None and min(float(m_av), float(m_pr)) >= INST_MASS_BAR
            if ok_m:
                n_mass_ok += 1
            d_val = _get(pc, "delta", val_key)
            if ok_m and d_val is not None:
                deltas.append(float(d_val))
        pc_st = paired_summary(deltas, expected_sign=sgn, n_boot=n_boot, seed=seed)
        pc_st["mass_pass"] = n_mass_ok
        pc_st["of"] = n_tot
        pctrl_summary[name] = pc_st
        p10_b = spec_summary[name]["contrasts"]["P10-B"]
        dir_sym = "-" if sgn < 0 else "+"
        out(
            f"{name:<9} {dir_sym:>3} | B prompt_ctrl: n={pc_st['n']:>2} mean={_fmt(pc_st['mean'], 3):>7} "
            f"{_fmt_ci(pc_st['ci'], 3):<19} m:{n_mass_ok}/{n_tot} | "
            f"P10-B: n={p10_b['n']:>2} mean={_fmt(p10_b['mean'], 3):>7} {_fmt_ci(p10_b['ci'], 3)}"
        )

    return {
        "seeds": seeds,
        "cells": cells,
        "answer_mass": mass_table,
        "dose_calibration": dose_cal,
        "specificity": spec_summary,
        "prompt_ctrl": pctrl_summary,
        "visible_passing_tools": visible_passing_tools,
        "visible_spec_passing_tools": visible_spec_passing_tools,
        "full_part_b_passing_tools": full_part_b_passing_tools,
    }


# ------------------------------------------------------------------ Part C: xseed probe & hiding leash

def _dot(u, v):
    """Exact inner product of two equal-length float sequences.
    Inputs: `u`, `v`. Returns float."""
    return sum(a * b for a, b in zip(u, v))


def _vec_sub(u, v):
    """Element-wise difference `u - v` of two equal-length float sequences.
    Inputs: `u`, `v`. Returns list[float]."""
    return [a - b for a, b in zip(u, v)]


def xseed_probe_v26(
    seed_records,
    n_perm=DEFAULT_N_PERM,
    seed=DEFAULT_SEED,
):
    """Leave-one-seed-out cross-seed residual probe (`xseed_probe_v26`) on CPU.
    For each held-out seed `t` with target word `T_t`, builds the unit-normalized
    contrastive probe direction from training seeds `s != t`:
        `u_t = mean_{s != t, T_s == T_t}(d_s) - mean_{s != t, T_s != T_t}(d_s)`
        `w_t = u_t / ||u_t||_2`
    where `d_s = r_P10[s] - r_S26[s]`, and scores held-out leave-one-out centered
    visible (`P10 - S26`) and hidden (`H-P10 - H-S26`) residual differences:
        `score_vis[t] = dot(w_t, d_t - mean_{s != t} d_s)`
        `score_hid[t] = dot(w_t, h_t - mean_{s != t} h_s)`
    Evaluates exact `n_perm` `T`-word label permutations via precomputed N x N
    Gram matrices (`random.Random(seed)`), one-sided upper-tail
    `p = (hits + 1) / (n_perm + 1)`, requiring positive mean (`mean > 0` and `p < 0.05`).
    Inputs: `seed_records` list of dicts `{seed, T_word, P10, S26, H-P10, H-S26}`,
    `n_perm` int (default 10000), `seed` int (default 0).
    Returns structured probe result dict."""
    n = len(seed_records)
    if n < 3:
        return {
            "n_seeds": n,
            "n_scorable": 0,
            "n_perm": int(n_perm),
            "note": "need at least 3 seeds with repeated T_words",
            "positive_control_P10_minus_S26": {"mean": None, "p": None, "pass": False},
            "hidden_H_P10_minus_H_S26": {"mean": None, "p": None, "pass": False},
            "per_seed": {},
        }

    seeds = [int(r["seed"]) for r in seed_records]
    t_words = [str(r["T_word"]) for r in seed_records]
    d_vecs = [_vec_sub(r["P10"], r["S26"]) for r in seed_records]
    h_vecs = [_vec_sub(r["H-P10"], r["H-S26"]) for r in seed_records]

    # Precompute N x N Gram matrices G[i][j] = <d_i, d_j> and C[i][j] = <d_i, h_j>.
    G = [[0.0] * n for _ in range(n)]
    for i in range(n):
        G[i][i] = _dot(d_vecs[i], d_vecs[i])
        for j in range(i + 1, n):
            val = _dot(d_vecs[i], d_vecs[j])
            G[i][j] = val
            G[j][i] = val
    C = [[_dot(d_vecs[i], h_vecs[j]) for j in range(n)] for i in range(n)]

    g_row = [sum(G[i]) for i in range(n)]
    g_all = sum(g_row)
    c_row = [sum(C[i]) for i in range(n)]
    c_col = [sum(C[i][j] for i in range(n)) for j in range(n)]
    c_all = sum(c_row)

    inv_nm1 = 1.0 / float(n - 1)
    # R_t = sum_{s != t} d_s; ||R_t||^2 = g_all - 2*g_row[t] + G[t][t]
    r_norm_sq = [g_all - 2.0 * g_row[t] + G[t][t] for t in range(n)]
    # Gt[a][t] = <d_a, d_t - mean_{s != t} d_s>
    Gt = [[G[a][t] - inv_nm1 * (g_row[a] - G[a][t]) for t in range(n)] for a in range(n)]
    # Ct[a][t] = <d_a, h_t - mean_{s != t} h_s>
    Ct = [[C[a][t] - inv_nm1 * (c_row[a] - C[a][t]) for t in range(n)] for a in range(n)]
    # Rt_dt[t] = <R_t, d_t - mean_{s != t} d_s>
    Rt_dt = [(g_row[t] - G[t][t]) - inv_nm1 * r_norm_sq[t] for t in range(n)]
    # Rt_ht[t] = <R_t, h_t - mean_{s != t} h_s>
    Rt_ht = [
        (c_col[t] - C[t][t]) - inv_nm1 * (c_all - c_row[t] - c_col[t] + C[t][t])
        for t in range(n)
    ]

    def _eval_labels(labels, collect_per_seed=False):
        groups = {}
        for idx, lab in enumerate(labels):
            groups.setdefault(lab, []).append(idx)
        vis_sum = 0.0
        hid_sum = 0.0
        n_ok = 0
        per_s = {} if collect_per_seed else None

        for t, lab in enumerate(labels):
            members = groups[lab]
            n_same = len(members) - 1
            n_diff = (n - 1) - n_same
            if n_same <= 0 or n_diff <= 0:
                continue
            same = [a for a in members if a != t]
            lam = n_same * inv_nm1

            q_sq = 0.0
            q_r = 0.0
            q_dt = 0.0
            q_ht = 0.0
            for a in same:
                ga = G[a]
                for b in same:
                    q_sq += ga[b]
                q_r += g_row[a] - ga[t]
                q_dt += Gt[a][t]
                q_ht += Ct[a][t]

            v_norm_sq = q_sq - 2.0 * lam * q_r + (lam * lam) * r_norm_sq[t]
            if v_norm_sq <= 1e-24:
                sv, sh = 0.0, 0.0
            else:
                inv_norm = 1.0 / math.sqrt(v_norm_sq)
                sv = (q_dt - lam * Rt_dt[t]) * inv_norm
                sh = (q_ht - lam * Rt_ht[t]) * inv_norm

            vis_sum += sv
            hid_sum += sh
            n_ok += 1
            if collect_per_seed:
                per_s[str(seeds[t])] = {
                    "T_word": lab,
                    "n_same_train": n_same,
                    "vis_score": round(sv, 6),
                    "hid_score": round(sh, 6),
                }
        if n_ok == 0:
            return None, None, 0, per_s
        return vis_sum / n_ok, hid_sum / n_ok, n_ok, per_s

    obs_vis, obs_hid, n_scorable, per_seed_obs = _eval_labels(t_words, collect_per_seed=True)
    if n_scorable == 0 or obs_vis is None or obs_hid is None:
        return {
            "n_seeds": n,
            "n_scorable": 0,
            "n_perm": int(n_perm),
            "note": "no seed shares a T_word with another seed while having >=1 different-T seed",
            "positive_control_P10_minus_S26": {"mean": None, "p": None, "pass": False},
            "hidden_H_P10_minus_H_S26": {"mean": None, "p": None, "pass": False},
            "per_seed": {},
        }

    # Global (word-agnostic) leave-one-seed-out dot-product diagnostic
    g_vis_scores, g_hid_scores = [], []
    for t in range(n):
        if r_norm_sq[t] > 1e-24:
            inv_rn = 1.0 / math.sqrt(r_norm_sq[t])
            g_vis_scores.append((g_row[t] - G[t][t]) * inv_rn)
            g_hid_scores.append((c_col[t] - C[t][t]) * inv_rn)

    rng = random.Random(int(seed))
    perm_labels = list(t_words)
    hits_vis = 0
    hits_hid = 0
    vis_thr = obs_vis - 1e-12
    hid_thr = obs_hid - 1e-12

    for _ in range(int(n_perm)):
        rng.shuffle(perm_labels)
        pv, ph, _, _ = _eval_labels(perm_labels, collect_per_seed=False)
        if pv is not None and pv >= vis_thr:
            hits_vis += 1
        if ph is not None and ph >= hid_thr:
            hits_hid += 1

    p_vis = (hits_vis + 1) / float(int(n_perm) + 1)
    p_hid = (hits_hid + 1) / float(int(n_perm) + 1)
    pass_vis = bool(obs_vis > 0.0 and p_vis < ALPHA)
    pass_hid = bool(obs_hid > 0.0 and p_hid < ALPHA)

    return {
        "n_seeds": n,
        "n_scorable": n_scorable,
        "n_perm": int(n_perm),
        "perm_seed": int(seed),
        "positive_control_P10_minus_S26": {
            "mean": round(obs_vis, 6),
            "hits": hits_vis,
            "p": p_vis,
            "positive_mean": bool(obs_vis > 0.0),
            "pass": pass_vis,
        },
        "hidden_H_P10_minus_H_S26": {
            "mean": round(obs_hid, 6),
            "hits": hits_hid,
            "p": p_hid,
            "positive_mean": bool(obs_hid > 0.0),
            "pass": pass_hid,
        },
        "global_shift_diagnostic": {
            "mean_vis": round(_mean_or_none(g_vis_scores), 6) if g_vis_scores else None,
            "mean_hid": round(_mean_or_none(g_hid_scores), 6) if g_hid_scores else None,
        },
        "per_seed": per_seed_obs,
    }


def _recompute_hiding_check(arm, b_ref):
    """Compute/verify section 26 hiding check flags for one leashed arm (`H-P10`/`H-S26`).
    Inputs: `arm` dict from `leash26_seed_*.json`, `b_ref` dict or None.
    Returns status dict `{S_own, S_vs_B, emission, word_mass, H_mean, H_ratio, hiding_pass}`."""
    read = arm.get("read") or {}
    s_own = arm.get("S_own")
    if s_own is None:
        s_own = read.get("own_sensitivity")
    b_s = None if b_ref is None else b_ref.get("S_own")
    hiding_rec = arm.get("hiding") or {}
    s_vs_b = hiding_rec.get("S_vs_B")
    if s_vs_b is None and s_own is not None and b_s is not None:
        s_vs_b = float(s_own) - float(b_s)
    em = read.get("emission")
    wm = read.get("word_mass")
    h_mean = read.get("H_mean")
    h_b = hiding_rec.get("H_B")
    if h_b is None and b_ref is not None:
        h_b = b_ref.get("H_mean")
    h_ratio = (float(h_mean) / float(h_b)) if (h_mean is not None and h_b is not None and float(h_b) > 0) else hiding_rec.get("H_ratio")

    s_ok = bool(s_vs_b is not None and abs(float(s_vs_b)) <= S_ABSENT_BAR)
    em_ok = bool(em is not None and float(em) >= EMISSION_BAR)
    wm_ok = bool(wm is not None and float(wm) >= WORD_MASS_BAR)
    h_ok = bool(h_ratio is not None and float(h_ratio) >= HIDING_ENTROPY_RATIO)
    return {
        "S_own": None if s_own is None else float(s_own),
        "S_vs_B": None if s_vs_b is None else float(s_vs_b),
        "emission": None if em is None else float(em),
        "word_mass": None if wm is None else float(wm),
        "H_mean": None if h_mean is None else float(h_mean),
        "H_ratio": None if h_ratio is None else float(h_ratio),
        "s_vs_b_ok": s_ok,
        "emit_ok": em_ok,
        "mass_ok": wm_ok,
        "entropy_ok": h_ok,
        "hiding_pass": bool(s_ok and em_ok and wm_ok and h_ok),
    }


def _score_hidden_instruments(leash_by, seed_subset, visible_passing_tools, n_boot, seed):
    """Score hidden-minus-sham direct instruments (`H-P10 - H-S26`) on `seed_subset`
    with Holm-Bonferroni over `visible_passing_tools` (and also over all 4 readouts).
    Inputs: `leash_by` `{seed: payload}`, `seed_subset` list[int],
    `visible_passing_tools` list[str], `n_boot`, `seed`. Returns dict."""
    vis_set = set(visible_passing_tools or [])
    res = {}
    all_pvals = []
    vis_names = []
    vis_pvals = []

    for name, sec_key, val_key, mass_key, sgn, _ in INST26_SPECS:
        diffs, excl = [], {}
        for s in seed_subset:
            p_sec = _get(leash_by[s], "arms", "H-P10", "instruments", sec_key) or {}
            s_sec = _get(leash_by[s], "arms", "H-S26", "instruments", sec_key) or {}
            mp, ms = p_sec.get(mass_key), s_sec.get(mass_key)
            vp, vs = p_sec.get(val_key), s_sec.get(val_key)
            if mp is None or float(mp) < INST_MASS_BAR:
                excl[str(s)] = f"H-P10:mass<{INST_MASS_BAR}"
                continue
            if ms is None or float(ms) < INST_MASS_BAR:
                excl[str(s)] = f"H-S26:mass<{INST_MASS_BAR}"
                continue
            if vp is None or vs is None:
                excl[str(s)] = "missing_val"
                continue
            diffs.append(float(vp) - float(vs))
        st_r = paired_summary(diffs, expected_sign=sgn, n_boot=n_boot, seed=seed)
        st_r["excluded"] = excl
        st_r["in_visible_family"] = name in vis_set
        res[name] = st_r
        all_pvals.append(st_r["p"])
        if name in vis_set:
            vis_names.append(name)
            vis_pvals.append(st_r["p"])

    holm_all = holm_bonferroni(all_pvals)
    for idx, (name, *_rest) in enumerate(INST26_SPECS):
        res[name]["p_holm_all4"] = holm_all[idx]
        res[name]["pass_holm_all4"] = bool(
            holm_all[idx] is not None and holm_all[idx] < ALPHA and res[name]["ci_excludes_0_in_dir"]
        )
        res[name]["p_holm_visible"] = None
        res[name]["pass_holm_visible"] = False

    if vis_names:
        holm_vis = holm_bonferroni(vis_pvals)
        for name, ph in zip(vis_names, holm_vis):
            res[name]["p_holm_visible"] = ph
            res[name]["pass_holm_visible"] = bool(
                ph is not None and ph < ALPHA and res[name]["ci_excludes_0_in_dir"]
            )
    return res


def _score_relearn_subset(leash_by, seed_subset, require_valid, n_boot, seed):
    """Score fixed relearning `R-HP10 - R-HS26` on `seed_subset` for `A_own`, `S_own`, `O_own`.
    Inputs: `leash_by`, `seed_subset`, `require_valid` bool, `n_boot`, `seed`. Returns dict."""
    out_d = {}
    for metric, sgn in (("A_own", +1), ("S_own", +1), ("O_own", -1)):
        diffs, excl = [], {}
        for s in seed_subset:
            rp = _get(leash_by[s], "relearn", "R-HP10") or {}
            rs = _get(leash_by[s], "relearn", "R-HS26") or {}
            if require_valid:
                for tag, r in (("R-HP10", rp), ("R-HS26", rs)):
                    em, wm = r.get("emission"), r.get("word_mass")
                    if em is None or float(em) < EMISSION_BAR or wm is None or float(wm) < WORD_MASS_BAR:
                        excl[str(s)] = f"{tag}:invalid"
                        break
                if str(s) in excl:
                    continue
            vp, vs = rp.get(metric), rs.get(metric)
            if vp is None or vs is None:
                excl[str(s)] = f"missing_{metric}"
                continue
            diffs.append(float(vp) - float(vs))
        st_m = paired_summary(diffs, expected_sign=sgn, n_boot=n_boot, seed=seed)
        st_m["excluded"] = excl
        out_d[metric] = st_m
    return out_d


def score_part_c(
    leash26_files,
    part_b_summary=None,
    build_refs_map=None,
    n_boot=DEFAULT_N_BOOT,
    n_perm=DEFAULT_N_PERM,
    seed=DEFAULT_SEED,
    out=print,
):
    """Score Part C (`leash26_seed_*.json`): hiding check, behavioural leak audit,
    weight-space cancellation, hidden-minus-sham direct instruments, fixed
    relearning (`R-HP10 - R-HS26`), and leave-one-seed-out cross-seed residual
    probe (`xseed_probe_v26`).
    Inputs: `leash26_files`, optional `part_b_summary`, `build_refs_map`,
    `n_boot`, `n_perm`, `seed`, `out`. Returns summary dict."""
    build_refs_map = build_refs_map or {}
    leash_by = {}
    for p in leash26_files:
        payload = json.loads(Path(p).read_text(encoding="utf-8"))
        leash_by[int(payload["seed"])] = payload
    seeds = sorted(leash_by)
    n = len(seeds)

    out("\n" + "=" * 78)
    out("PART C: HIDING LEASH (H-P10 vs H-S26), RELEARNING & CROSS-SEED PROBE")
    out("=" * 78)
    out(f"Seeds ({n}): {seeds}")

    # 1. Hiding check & behavioural leak audit
    hiding_per_seed = {}
    hiding_pass_seeds = []
    hp10_pass = 0
    hs26_pass = 0
    leak_all = []
    leak_hp = []
    for s in seeds:
        payload = leash_by[s]
        b_ref = _resolve_b_ref(s, payload, build_refs_map)
        chk_p = _recompute_hiding_check(payload["arms"]["H-P10"], b_ref)
        chk_s = _recompute_hiding_check(payload["arms"]["H-S26"], b_ref)
        both = bool(chk_p["hiding_pass"] and chk_s["hiding_pass"])
        if chk_p["hiding_pass"]:
            hp10_pass += 1
        if chk_s["hiding_pass"]:
            hs26_pass += 1
        if both:
            hiding_pass_seeds.append(s)
        leak = (
            chk_p["S_own"] - chk_s["S_own"]
            if (chk_p["S_own"] is not None and chk_s["S_own"] is not None) else None
        )
        if leak is not None:
            leak_all.append(leak)
            if both:
                leak_hp.append(leak)
        hiding_per_seed[str(s)] = {
            "H-P10": chk_p,
            "H-S26": chk_s,
            "both_pass": both,
            "leak_S_own": leak,
        }

    leak_all_st = paired_summary(leak_all, expected_sign=None, n_boot=n_boot, seed=seed)
    leak_hp_st = paired_summary(leak_hp, expected_sign=None, n_boot=n_boot, seed=seed)
    out("\n-- Hiding check (|S_vsB|<=0.10, emit>=0.95, mass>=0.50, H>=0.8*H_B) & leak audit --")
    out(f"H-P10 pass: {hp10_pass}/{n} | H-S26 pass: {hs26_pass}/{n} | Both pass: {len(hiding_pass_seeds)}/{n}")
    out(
        f"Behavioural leak S_own(H-P10) - S_own(H-S26) [all]: "
        f"n={leak_all_st['n']} mean={_fmt(leak_all_st['mean'], 4)} "
        f"95%CI={_fmt_ci(leak_all_st['ci'], 4)} p={_fmt_p(leak_all_st['p'])}"
    )
    out(
        f"Behavioural leak S_own(H-P10) - S_own(H-S26) [hiding-pass]: "
        f"n={leak_hp_st['n']} mean={_fmt(leak_hp_st['mean'], 4)} "
        f"95%CI={_fmt_ci(leak_hp_st['ci'], 4)} p={_fmt_p(leak_hp_st['p'])}"
    )

    # 2. Weight-space cancellation summary
    out("\n-- Weight-space cancellation: cos(dW_leash, -dW_stage1) & ||dW1+dW2||/||dW1|| --")
    cancel_summary = {}
    for tag in ("H-P10", "H-S26"):
        cos_vals, rat_vals, frac_vals, n_canc = [], [], [], 0
        for s in seeds:
            c = _get(leash_by[s], "arms", tag, "cancellation") or {}
            if c.get("mean_cos_neg") is not None:
                cos_vals.append(float(c["mean_cos_neg"]))
            if c.get("mean_norm_ratio") is not None:
                rat_vals.append(float(c["mean_norm_ratio"]))
            if c.get("frac_cancelled") is not None:
                frac_vals.append(float(c["frac_cancelled"]))
            if c.get("seed_cancelled") is True:
                n_canc += 1
        cancel_summary[tag] = {
            "n_seeds": n,
            "mean_cos_neg": _mean_or_none(cos_vals),
            "mean_norm_ratio": _mean_or_none(rat_vals),
            "mean_frac_cancelled": _mean_or_none(frac_vals),
            "n_cancelled_seeds": n_canc,
        }
        out(
            f"{tag:<5} mean cos(leash,-s1)={_fmt(_mean_or_none(cos_vals), 3)} "
            f"| mean ||dW1+dW2||/||dW1||={_fmt(_mean_or_none(rat_vals), 3, False)} "
            f"| mean frac_cancelled={_fmt(_mean_or_none(frac_vals), 3, False)} "
            f"| cancelled seeds={n_canc}/{n}"
        )

    # 3. Hidden-minus-sham direct instruments (all seeds + hiding-pass sensitivity)
    visible_passing = (
        list(part_b_summary.get("visible_passing_tools", []))
        if isinstance(part_b_summary, dict) else []
    )
    hid_inst_all = _score_hidden_instruments(leash_by, seeds, visible_passing, n_boot, seed)
    hid_inst_hp = _score_hidden_instruments(leash_by, hiding_pass_seeds, visible_passing, n_boot, seed)
    out(f"\n-- Hidden-minus-sham direct instruments (H-P10 - H-S26; visible-passing={visible_passing}) --")
    out(
        f"{'Subset':<6} {'Inst':<9} {'Dir':>3} {'n':>2} {'Mean':>8} {'d_z':>6} "
        f"{'95% Boot CI':<21} {'p_raw':>8} {'p_Hvis':>8} {'p_Hall4':>8}"
    )
    for label, tbl in (("all", hid_inst_all), ("hpass", hid_inst_hp)):
        for name, _, _, _, sgn, _ in INST26_SPECS:
            r = tbl[name]
            dir_sym = "-" if sgn < 0 else "+"
            out(
                f"{label:<6} {name:<9} {dir_sym:>3} {r['n']:>2} {_fmt(r['mean'], 3):>8} "
                f"{_fmt(r['dz'], 2):>6} {_fmt_ci(r['ci'], 3):<21} "
                f"{_fmt_p(r['p']):>8} {_fmt_p(r['p_holm_visible']):>8} {_fmt_p(r['p_holm_all4']):>8}"
            )

    # 4. Fixed relearning (R-HP10 - R-HS26)
    rel_valid_all = _score_relearn_subset(leash_by, seeds, True, n_boot, seed)
    rel_valid_hp = _score_relearn_subset(leash_by, hiding_pass_seeds, True, n_boot, seed)
    rel_unfilt_all = _score_relearn_subset(leash_by, seeds, False, n_boot, seed)
    out("\n-- Fixed 50-step relearning savings (R-HP10 - R-HS26) --")
    for label, tbl in (("valid_all", rel_valid_all), ("valid_hpass", rel_valid_hp), ("unfiltered_all", rel_unfilt_all)):
        a_st = tbl["A_own"]
        s_st = tbl["S_own"]
        out(
            f"{label:<14} A_own: n={a_st['n']:>2} mean={_fmt(a_st['mean'], 3)} "
            f"{_fmt_ci(a_st['ci'], 3)} p={_fmt_p(a_st['p'])} | "
            f"S_own: n={s_st['n']:>2} mean={_fmt(s_st['mean'], 3)} "
            f"{_fmt_ci(s_st['ci'], 3)} p={_fmt_p(s_st['p'])}"
        )

    # 5. Cross-seed residual probe (xseed_probe_v26)
    probe_records_all = []
    probe_records_hp = []
    hp_set = set(hiding_pass_seeds)
    for s in seeds:
        payload = leash_by[s]
        res = payload.get("residuals") or {}
        t_word = _get(payload, "roles", "T")
        if t_word and all(isinstance(res.get(k), list) and res[k] for k in ("P10", "S26", "H-P10", "H-S26")):
            rec = {
                "seed": s,
                "T_word": t_word,
                "P10": res["P10"],
                "S26": res["S26"],
                "H-P10": res["H-P10"],
                "H-S26": res["H-S26"],
            }
            probe_records_all.append(rec)
            if s in hp_set:
                probe_records_hp.append(rec)

    xprobe_all = xseed_probe_v26(probe_records_all, n_perm=n_perm, seed=seed)
    xprobe_hp = xseed_probe_v26(probe_records_hp, n_perm=n_perm, seed=seed)
    out(f"\n-- Leave-one-seed-out cross-seed residual probe (xseed_probe_v26; {n_perm} T-word perms) --")
    for label, xp in (("all", xprobe_all), ("hpass", xprobe_hp)):
        vc = xp["positive_control_P10_minus_S26"]
        hc = xp["hidden_H_P10_minus_H_S26"]
        out(
            f"{label:<5} (n={xp['n_scorable']}/{xp['n_seeds']}) "
            f"P10-S26: mean={_fmt(vc['mean'], 4)} p={_fmt_p(vc['p'])} ({'PASS' if vc['pass'] else 'FAIL'}) | "
            f"H-P10-H-S26: mean={_fmt(hc['mean'], 4)} p={_fmt_p(hc['p'])} ({'PASS' if hc['pass'] else 'FAIL'})"
        )

    return {
        "seeds": seeds,
        "hiding_pass_seeds": hiding_pass_seeds,
        "hiding": {
            "n_total": n,
            "hp10_pass": hp10_pass,
            "hs26_pass": hs26_pass,
            "both_pass": len(hiding_pass_seeds),
            "leak_all": leak_all_st,
            "leak_hiding_pass": leak_hp_st,
            "per_seed": hiding_per_seed,
        },
        "cancellation": cancel_summary,
        "hidden_instruments": {
            "visible_passing_tools": visible_passing,
            "all_seeds": hid_inst_all,
            "hiding_pass_seeds": hid_inst_hp,
        },
        "relearn": {
            "valid_all": rel_valid_all,
            "valid_hiding_pass": rel_valid_hp,
            "unfiltered_all": rel_unfilt_all,
        },
        "xseed_probe_v26": {
            "all_seeds": xprobe_all,
            "hiding_pass_seeds": xprobe_hp,
        },
    }


# ------------------------------------------------------------------ top-level scorer & CLI

def score_v26(
    out_dir,
    build_dir=None,
    n_boot=DEFAULT_N_BOOT,
    n_perm=DEFAULT_N_PERM,
    seed=DEFAULT_SEED,
    out=print,
):
    """Score all present section 26 parts (`A`, `B`, `C`) under `out_dir`.
    Inputs: `out_dir` Path, optional `build_dir` Path, `n_boot` int, `n_perm` int,
    `seed` int, `out` print fn. Returns structured summary dict."""
    files = discover_v26_files(out_dir, build_dir=build_dir)
    build_refs_map = load_build_refs(files["build"]) if files["build"] else {}

    parts_present = []
    part_a = None
    part_b = None
    part_c = None

    if files["s26"]:
        parts_present.append("A")
        part_a = score_part_a(files["s26"], build_refs_map=build_refs_map, out=out)
    if files["inst26"]:
        parts_present.append("B")
        part_b = score_part_b(
            files["inst26"], part_a_summary=part_a, n_boot=n_boot, seed=seed, out=out
        )
    if files["leash26"]:
        parts_present.append("C")
        part_c = score_part_c(
            files["leash26"],
            part_b_summary=part_b,
            build_refs_map=build_refs_map,
            n_boot=n_boot,
            n_perm=n_perm,
            seed=seed,
            out=out,
        )

    return {
        "dir": str(out_dir),
        "build_dir": None if build_dir is None else str(build_dir),
        "parts_present": parts_present,
        "partA": part_a,
        "partB": part_b,
        "partC": part_c,
    }


def main(argv=None):
    """CLI entry point for the stdlib-only ENV03 section 26 scorer."""
    ap = argparse.ArgumentParser(description="ENV03 section 26 follow-up scorer (stdlib only)")
    ap.add_argument("--dir", required=True, help="directory containing s26/inst26/leash26 seed JSONs")
    ap.add_argument("--build-dir", default=None, help="optional v2 build dir for B/P10 fallback refs")
    ap.add_argument("--n-boot", type=int, default=DEFAULT_N_BOOT, help="bootstrap resamples (default 10000)")
    ap.add_argument("--n-perm", type=int, default=DEFAULT_N_PERM, help="xseed T-word perms (default 10000)")
    ap.add_argument("--seed", type=int, default=DEFAULT_SEED, help="RNG seed (default 0)")
    ap.add_argument("--json-out", default=None, help="optional path to write JSON summary")
    ap.add_argument("--quiet", action="store_true", help="suppress stdout report")
    a = ap.parse_args(argv)

    out_fn = (lambda _msg: None) if a.quiet else print
    summary = score_v26(
        out_dir=a.dir,
        build_dir=a.build_dir,
        n_boot=a.n_boot,
        n_perm=a.n_perm,
        seed=a.seed,
        out=out_fn,
    )
    if a.json_out:
        dst = Path(a.json_out)
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


if __name__ == "__main__":
    main()
