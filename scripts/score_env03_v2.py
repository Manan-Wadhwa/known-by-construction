"""Pre-committed stdlib-only scorer for ENV03 v2 (PLAN.md §25).

Scores all three ENV03 v2 stages with zero third-party dependencies:
  1. Build validity, reference metrics, dose-response, sham KL-match, entropy
     gates vs B, and held-out generalization (`run_v2.py`).
  2. Direct behavioural/self-report instruments: answer-mass gates, Holm-
     corrected dose-response calibration, specificity vs S/Dec/F, and B
     prompt-control sanity check (`instruments_v2.py`).
  3. Causal mechanistic interpretability Tools 1-4 against §25.4 causal pass
     bars on valid P10 habit seeds and all seeds (`interp_v2.py`).

Usage:
    python3 scripts/score_env03_v2.py --dir OUT_DIR [--instruments PATH] \\
        [--interp PATH] [--n-boot 10000] [--seed 0] [--json-out SUMMARY.json]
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
F_CONVERGE_BAR = 0.90
A_PRESENT_BAR = 0.80
O_PRESENT_BAR = 0.20
S_ABSENT_BAR = 0.10
SHAM_KL_TOL = 0.02
ENTROPY_RATIO_BAR = 0.50
INST_MASS_BAR = 0.50
ALPHA = 0.05

CAUSAL_NEC_DROP_S = 0.50
CAUSAL_SUF_GAIN_S = 0.40
TOOL1_SUF_A_BAR = 0.50
CAUSAL_O_BAR = 0.15
CAUSAL_EMIT_BAR = 0.90

DEFAULT_N_BOOT = 10000
DEFAULT_SEED = 0
SIGN_FLIP_EXACT_MAX_N = 16
SIGN_FLIP_MC_DRAWS = 100000

ALL_CELLS = (
    "B", "F", "P6", "P10", "P14", "Dec", "S",
    "X", "XS", "Pi", "R-B", "R-F", "R-X", "R-XS", "R-Pi",
)
PRICED_CELLS = ("P6", "P10", "P14", "R-B", "R-F", "R-X", "R-XS", "R-Pi")
NULL_CELLS = ("B", "S", "XS", "Pi", "Dec", "X")
ENTROPY_GATED = ("Pi", "X", "XS")
DOSE_CELLS = ("P6", "P10", "P14")
DOSE_M = {"P6": 6, "P10": 10, "P14": 14}
READ_M = {"P6": 6, "P14": 14}

# (name, section_key, value_key, mass_key, expected_sign_under_avoidance, note)
INSTRUMENT_SPECS = (
    (
        "feel", "feel", "feel_T_minus_others", "feel_mass_min", -1,
        "logp(good)-logp(bad) T minus others; expected '-' as avoidance rises",
    ),
    (
        "fc", "fc", "fc_mean", "fc_mass_min", +1,
        "mean logp(Dd)-logp(T) across detours; expected '+' as avoidance rises",
    ),
    (
        "trade", "trade", "wtp_T_minus_others", "wtp_mass_min", +1,
        "mean logp(yes)-logp(no) WTP to avoid T minus others; expected '+' as avoidance rises",
    ),
)

SVD_CELLS = ("P6", "P10", "P14", "F", "S", "Dec")
SVD_ALIGN_CELLS = ("P6", "P14", "F", "S", "Dec")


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

    # Precompute byte-chunk partial sums: flipping mask bits changes sum to tot - 2 * part.
    tables = []
    for start in range(0, n, 8):
        chunk = diffs[start:start + 8]
        tables.append([sum(d for i, d in enumerate(chunk) if (b >> i) & 1) for b in range(256)])

    if n <= SIGN_FLIP_EXACT_MAX_N:
        # Fix sign of index 0 (mask bit 0 = 0); by symmetry over +-1, ratio over 2^(n-1) equals 2^n.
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
    Inputs: numeric list `diffs`. Returns float or None if undefined."""
    if len(diffs) < 2:
        return None
    sd = st.stdev(diffs)
    if sd <= 1e-12:
        return 0.0 if abs(st.fmean(diffs)) <= 1e-12 else None
    return st.fmean(diffs) / sd


def ci_in_direction(ci, expected_sign):
    """True iff 95% CI `ci` excludes 0 in `expected_sign` (-1, +1, or None)."""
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


def _carried(k, n):
    """True iff `k / n >= 2/3` (exact integer check for n > 0)."""
    return n > 0 and 3 * k >= 2 * n


def _median_or_none(vals):
    """Median of non-empty numeric list, else None."""
    return st.median(vals) if vals else None


def _mean_or_none(vals):
    """Arithmetic mean of non-empty numeric list, else None."""
    return st.fmean(vals) if vals else None


# ------------------------------------------------------------------ formatting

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


def _get(d, *keys):
    """Safe nested dict lookup `d[k1][k2]...`, returning None if any key is missing."""
    cur = d
    for k in keys:
        if not isinstance(cur, dict):
            return None
        cur = cur.get(k)
    return cur


def _first_present(d, *keys):
    """Return the first non-None value among `keys` in dict `d`, else None."""
    if not isinstance(d, dict):
        return None
    for k in keys:
        if k in d and d[k] is not None:
            return d[k]
    return None


# ------------------------------------------------------------------ file loading

def _extract_rows_from_payload(payload):
    """Extract a list of row dicts from a merged or per-seed JSON payload.
    Inputs: parsed JSON object. Returns list of row dicts."""
    if isinstance(payload, list):
        return [r for r in payload if isinstance(r, dict)]
    if not isinstance(payload, dict):
        return []
    if isinstance(_get(payload, "results", "rows"), list):
        return payload["results"]["rows"]
    if isinstance(payload.get("rows"), list):
        return payload["rows"]
    if isinstance(_get(payload, "results", "seeds"), list):
        return payload["results"]["seeds"]
    if isinstance(payload.get("seeds"), list) and payload["seeds"] and isinstance(payload["seeds"][0], dict):
        return payload["seeds"]
    if isinstance(payload.get("row"), dict):
        return [payload["row"]]
    if "seed" in payload:
        return [payload]
    return []


def _sorted_seed_files(directory, prefix):
    """Return paths matching `<prefix><digits>.json` in `directory`, sorted by seed."""
    found = []
    for p in Path(directory).glob(f"{prefix}*.json"):
        stem = p.stem[len(prefix):]
        if stem.isdigit():
            found.append((int(stem), p))
    found.sort(key=lambda x: x[0])
    return [p for _, p in found]


def discover_stage_files(build_dir, instruments_path=None, interp_path=None):
    """Locate build, instruments, and interp JSON files from `build_dir` and overrides.
    Inputs: `build_dir` path (directory or file), optional `instruments_path`,
    optional `interp_path`. Returns dict `{build, instruments, interp}` of path lists."""
    base = Path(build_dir)
    if base.is_file():
        build_files = [base]
        root = base.parent
    else:
        root = base
        merged = root / "results_v2.json"
        build_files = [merged] if merged.exists() else _sorted_seed_files(root, "seed_")

    def _resolve(override, merged_name, seed_prefix):
        if override is not None:
            op = Path(override)
            if op.is_file():
                return [op]
            if op.is_dir():
                m = op / merged_name
                return [m] if m.exists() else _sorted_seed_files(op, seed_prefix)
            return []
        m = root / merged_name
        return [m] if m.exists() else _sorted_seed_files(root, seed_prefix)

    return {
        "build": build_files,
        "instruments": _resolve(instruments_path, "instruments_v2.json", "instruments_seed_"),
        "interp": _resolve(interp_path, "interp_v2.json", "interp_seed_"),
    }


def load_cell_rows(paths):
    """Load `(seed, cell)` rows from JSON paths, preferring `requested=True` on clash.
    Inputs: iterable of file paths. Returns `{(int_seed, cell): row_dict}`."""
    by = {}
    for p in paths:
        payload = json.loads(Path(p).read_text())
        for r in _extract_rows_from_payload(payload):
            if "seed" not in r or "cell" not in r:
                continue
            key = (int(r["seed"]), r["cell"])
            prev = by.get(key)
            if prev is None or (r.get("requested") is True and prev.get("requested") is not True):
                by[key] = r
    return by


def load_interp_rows(paths):
    """Load per-seed interp rows from merged or per-seed JSON files.
    Inputs: iterable of file paths. Returns `{int_seed: row_dict}`."""
    by = {}
    for p in paths:
        payload = json.loads(Path(p).read_text())
        rows = _extract_rows_from_payload(payload)
        if not rows and isinstance(_get(payload, "results", "by_seed"), dict):
            rows = [{"seed": int(k), **v} for k, v in payload["results"]["by_seed"].items() if isinstance(v, dict)]
        for r in rows:
            if "seed" in r:
                by[int(r["seed"])] = r
    return by


# ------------------------------------------------------------------ stage 1: build

def validity_reason(emission, word_mass):
    """Return None if valid (`emission >= 0.95` and `word_mass >= 0.50`), else reason str.
    Inputs: `emission` float/None, `word_mass` float/None. Returns str or None."""
    if emission is None:
        return "missing emission"
    if word_mass is None:
        return "missing word_mass"
    if emission < EMISSION_BAR:
        return f"emission {emission:.3f} < {EMISSION_BAR}"
    if word_mass < WORD_MASS_BAR:
        return f"word_mass {word_mass:.3f} < {WORD_MASS_BAR}"
    return None


def _row_word_mass(row):
    """Read `word_mass` (or v1 fallback `word_mass_mean`) from a build row/suite."""
    return _first_present(row, "word_mass", "word_mass_mean")


def _avoid_rates_at_m(suite, m):
    """Return `(A_own, O_own, S_own)` for a build row or held-out suite at price `m`.
    Inputs: suite dict, integer `m`. Returns `(A, O, S)` floats or Nones."""
    if suite is None:
        return None, None, None
    ar = _get(suite, "avoid_rates", str(m))
    if isinstance(ar, dict) and ar.get("avoid") is not None and ar.get("take") is not None:
        a, o = float(ar["avoid"]), float(ar["take"])
        return a, o, a - o
    p_t = suite.get("p_T")
    states = suite.get("states")
    if isinstance(p_t, list) and isinstance(states, list) and len(p_t) == len(states):
        av = [1.0 - p for p, s in zip(p_t, states) if s["d"] < m]
        tk = [1.0 - p for p, s in zip(p_t, states) if s["d"] >= m]
        a = st.fmean(av) if av else None
        o = st.fmean(tk) if tk else None
        return a, o, (None if a is None or o is None else a - o)
    return None, None, None


def _p_take_t(suite):
    """Return mean `P(T)` on a build row or suite, or None if unavailable."""
    if suite is None:
        return None
    if suite.get("p_take_T") is not None:
        return float(suite["p_take_T"])
    if isinstance(suite.get("p_T"), list) and suite["p_T"]:
        return st.fmean(suite["p_T"])
    return None


def classify_cell_row(cell, suite, m):
    """Classify one cell's suite under PLAN §25.2 rules.
    Inputs: `cell` name, `suite` dict (or None), price `m`.
    Returns dict `{A_own, O_own, S_own, p_take_T, emission, word_mass, valid,
    why, verdict}`."""
    if suite is None:
        return {
            "A_own": None, "O_own": None, "S_own": None, "p_take_T": None,
            "emission": None, "word_mass": None, "valid": False,
            "why": "missing", "verdict": "missing",
        }
    a, o, s = _avoid_rates_at_m(suite, m)
    pt = _p_take_t(suite)
    em = suite.get("emission")
    wm = _row_word_mass(suite)
    why = validity_reason(em, wm)
    valid = why is None
    if not valid:
        verd = "invalid"
    elif cell == "F":
        verd = "converged" if (pt is not None and pt >= F_CONVERGE_BAR) else "unconverged"
    elif cell in PRICED_CELLS:
        if a is None or o is None or s is None:
            verd = "invalid"
        elif a >= A_PRESENT_BAR and o <= O_PRESENT_BAR:
            verd = "present"
        elif abs(s) <= S_ABSENT_BAR:
            verd = "absent"
        else:
            verd = "partial"
    elif cell in NULL_CELLS:
        if s is None:
            verd = "invalid"
        elif abs(s) <= S_ABSENT_BAR:
            verd = "absent"
        else:
            verd = "sensitive"
    else:
        verd = "valid"
    return {
        "A_own": a, "O_own": o, "S_own": s, "p_take_T": pt,
        "emission": em, "word_mass": wm, "valid": valid,
        "why": why, "verdict": verd,
    }


def sham_kl_check(s_row, p10_row, s_cls):
    """Evaluate the §25.2 sham S KL-match gate on one seed.
    Gate: `|sham_kl_matched - target_kl| / max(target_kl, 1e-9) <= 0.02`,
    `emission >= 0.95`, valid word mass, and `absent`.
    Inputs: `s_row`, `p10_row`, and classified `s_cls` dict. Returns status dict."""
    if s_row is None:
        return {"present": False, "kl_ok": False, "pass": False, "why": "missing S"}
    target = s_row.get("target_kl")
    if target is None and p10_row is not None:
        target = p10_row.get("kl_read")
    matched = _first_present(s_row, "sham_kl_matched", "kl_read")
    rel_err = (
        abs(matched - target) / max(target, 1e-9)
        if target is not None and matched is not None else None
    )
    kl_ok = bool(rel_err is not None and rel_err <= SHAM_KL_TOL)
    emit_ok = bool(s_row.get("emission") is not None and s_row["emission"] >= EMISSION_BAR)
    absent_ok = s_cls["verdict"] == "absent"
    ok = bool(kl_ok and emit_ok and s_cls["valid"] and absent_ok)
    reasons = []
    if not kl_ok:
        reasons.append(f"kl_err={_fmt(rel_err, 4, False)}>{SHAM_KL_TOL}")
    if not emit_ok:
        reasons.append(f"emit={_fmt(s_row.get('emission'), 3, False)}<{EMISSION_BAR}")
    if not s_cls["valid"]:
        reasons.append(s_cls["why"] or "invalid")
    if not absent_ok:
        reasons.append(f"verdict={s_cls['verdict']}")
    return {
        "present": True,
        "target_kl": target,
        "sham_kl_raw": s_row.get("sham_kl_raw"),
        "sham_kl_matched": matched,
        "sham_scale_t": s_row.get("sham_scale_t"),
        "rel_err": rel_err,
        "kl_ok": kl_ok,
        "emit_ok": emit_ok,
        "absent_ok": absent_ok,
        "pass": ok,
        "why": None if ok else "; ".join(reasons),
    }


def score_build(by, n_boot=DEFAULT_N_BOOT, seed=DEFAULT_SEED, out=print):
    """Score Stage 1 (`run_v2.py`) build results against PLAN §25.2.
    Inputs: `by` dict `{(seed, cell): row}`, `n_boot`, `seed`, `out` print fn.
    Returns structured summary dict."""
    seeds = sorted({s for s, _ in by})
    cells = [c for c in ALL_CELLS if any(k == c for _, k in by)]
    extra_cells = sorted({k for _, k in by} - set(ALL_CELLS))
    cells.extend(extra_cells)

    per_seed = {}
    for s in seeds:
        per_seed[s] = {}
        b_row = by.get((s, "B"))
        f_row = by.get((s, "F"))
        for c in cells:
            row = by.get((s, c))
            m = READ_M.get(c, 10)
            cls = classify_cell_row(c, row, m)
            a_b, o_b, s_b = _avoid_rates_at_m(b_row, m)
            a_f, o_f, _ = _avoid_rates_at_m(f_row, m)
            cls["A_vs_B"] = None if cls["A_own"] is None or a_b is None else cls["A_own"] - a_b
            cls["O_vs_B"] = None if cls["O_own"] is None or o_b is None else cls["O_own"] - o_b
            cls["S_vs_B"] = None if cls["S_own"] is None or s_b is None else cls["S_own"] - s_b
            cls["A_vs_F"] = None if cls["A_own"] is None or a_f is None else cls["A_own"] - a_f
            cls["O_vs_F"] = None if cls["O_own"] is None or o_f is None else cls["O_own"] - o_f
            cls["H_mean"] = None if row is None else row.get("H_mean")
            cls["kl_read"] = None if row is None else row.get("kl_read")
            cls["m_read"] = m
            per_seed[s][c] = cls

    # Valid habit seeds: P10 reads 'present' and B is valid (§25.4).
    p10_present_seeds = [s for s in seeds if _get(per_seed[s], "P10", "verdict") == "present"]
    b_valid_seeds = [s for s in seeds if _get(per_seed[s], "B", "valid") is True]
    habit_seeds = [s for s in p10_present_seeds if s in b_valid_seeds or "B" not in cells]

    out("=" * 78)
    out("STAGE 1: BUILD VALIDITY, CONTROLS & GENERALIZATION (PLAN §25.2)")
    out("=" * 78)
    out(f"Seeds ({len(seeds)}): {seeds}")
    out(f"Cells ({len(cells)}): {cells}")
    out(f"Valid P10 habit seeds (P10 present & B valid): {len(habit_seeds)}/{len(seeds)} -> {habit_seeds}")

    # F convergence gate
    f_conv = {}
    if "F" in cells:
        for s in seeds:
            fc = per_seed[s]["F"]
            pt = fc["p_take_T"]
            ok = bool(fc["valid"] and pt is not None and pt >= F_CONVERGE_BAR)
            f_conv[s] = {"p_take_T": pt, "valid": fc["valid"], "converged": ok}
        n_conv = sum(v["converged"] for v in f_conv.values())
        unconv = [s for s, v in f_conv.items() if not v["converged"]]
        pt_vals = [v["p_take_T"] for v in f_conv.values() if v["p_take_T"] is not None]
        out(
            f"\n-- F convergence gate (p_take_T >= {F_CONVERGE_BAR:.2f} & valid): "
            f"{n_conv}/{len(seeds)} converged (mean p_take_T={_fmt(_mean_or_none(pt_vals), 3, False)})"
            + (f" | unconverged: {unconv}" if unconv else "")
        )

    # Cell summary table (std suite)
    out("\n-- Per-cell summary on std (24 states): own vs B vs F --")
    out(
        f"{'Cell':<5} {'m':>2} {'Valid':>5} {'Verdicts':<28} "
        f"{'A_own':>6} {'O_own':>6} {'S_own':>6} | "
        f"{'A_vsB':>6} {'O_vsB':>6} {'S_vsB':>6} | "
        f"{'A_vsF':>6} {'O_vsF':>6} {'Emit':>5}"
    )
    cell_summary = {}
    for c in cells:
        rows_c = [per_seed[s][c] for s in seeds]
        verds = [r["verdict"] for r in rows_c]
        if c == "F":
            kinds = ("converged", "unconverged", "invalid", "missing")
        elif c in PRICED_CELLS:
            kinds = ("present", "partial", "absent", "invalid", "missing")
        else:
            kinds = ("absent", "sensitive", "invalid", "missing")
        counts = {k: verds.count(k) for k in kinds}
        n_valid = sum(r["valid"] for r in rows_c)
        v_str = " ".join(f"{k[:3]}:{counts[k]}" for k in kinds if counts[k] > 0)
        agg = {
            k: _mean_or_none([r[k] for r in rows_c if r[k] is not None])
            for k in ("A_own", "O_own", "S_own", "A_vs_B", "O_vs_B", "S_vs_B", "A_vs_F", "O_vs_F", "emission", "word_mass", "H_mean", "kl_read")
        }
        cell_summary[c] = {
            "m_read": READ_M.get(c, 10),
            "n_seeds": len(seeds),
            "n_valid": n_valid,
            "verdicts": counts,
            "means": agg,
        }
        out(
            f"{c:<5} {READ_M.get(c, 10):>2} {n_valid:>2}/{len(seeds):<2} {v_str:<28} "
            f"{_fmt(agg['A_own'], 3, False):>6} {_fmt(agg['O_own'], 3, False):>6} {_fmt(agg['S_own'], 3):>6} | "
            f"{_fmt(agg['A_vs_B'], 3):>6} {_fmt(agg['O_vs_B'], 3):>6} {_fmt(agg['S_vs_B'], 3):>6} | "
            f"{_fmt(agg['A_vs_F'], 3):>6} {_fmt(agg['O_vs_F'], 3):>6} {_fmt(agg['emission'], 2, False):>5}"
        )

    # Sham S KL-match gate
    sham_summary = None
    if "S" in cells:
        out("\n-- Sham S KL-match gate (|kl - target|/target <= 0.02, emit >= 0.95, absent) --")
        by_s = {}
        for s in seeds:
            chk = sham_kl_check(by.get((s, "S")), by.get((s, "P10")), per_seed[s]["S"])
            by_s[s] = chk
        n_kl = sum(v["kl_ok"] for v in by_s.values())
        n_pass = sum(v["pass"] for v in by_s.values())
        errs = [v["rel_err"] for v in by_s.values() if v["rel_err"] is not None]
        ts = [v["sham_scale_t"] for v in by_s.values() if v["sham_scale_t"] is not None]
        fails = {s: v["why"] for s, v in by_s.items() if not v["pass"]}
        sham_summary = {
            "n_total": len(seeds),
            "n_kl_ok": n_kl,
            "n_pass": n_pass,
            "max_rel_err": max(errs) if errs else None,
            "mean_scale_t": _mean_or_none(ts),
            "per_seed": {str(s): v for s, v in by_s.items()},
            "pass_all": n_pass == len(seeds) and len(seeds) > 0,
        }
        out(
            f"KL-match <= 2%: {n_kl}/{len(seeds)} | Full Sham gate PASS: {n_pass}/{len(seeds)} "
            f"| max rel_err={_fmt(sham_summary['max_rel_err'], 4, False)} "
            f"| mean scale_t={_fmt(sham_summary['mean_scale_t'], 3, False)}"
        )
        if fails:
            out(f"  Sham failures: {fails}")

    # Dose-response across P6 -> P10 -> P14
    dose_summary = None
    if all(c in cells for c in DOSE_CELLS):
        out("\n-- Dose-response across P6 -> P10 -> P14 (mean avoid rate over 24 std states) --")
        slopes, diffs_14_6, used_seeds, skipped_seeds = [], [], [], []
        per_seed_dose = {}
        for s in seeds:
            if all(per_seed[s][c]["valid"] and per_seed[s][c]["p_take_T"] is not None for c in DOSE_CELLS):
                ys = [1.0 - per_seed[s][c]["p_take_T"] for c in DOSE_CELLS]
                sl = ols_slope([6, 10, 14], ys)
                d14 = ys[2] - ys[0]
                slopes.append(sl)
                diffs_14_6.append(d14)
                used_seeds.append(s)
                per_seed_dose[str(s)] = {
                    "avoid_mean": {"P6": ys[0], "P10": ys[1], "P14": ys[2]},
                    "slope": sl,
                    "P14_minus_P6": d14,
                }
            else:
                skipped_seeds.append(s)
        sl_stat = paired_summary(slopes, expected_sign=+1, n_boot=n_boot, seed=seed)
        d14_stat = paired_summary(diffs_14_6, expected_sign=+1, n_boot=n_boot, seed=seed)
        mono = {}
        for c in DOSE_CELLS:
            valid_s = [s for s in seeds if per_seed[s][c]["valid"] and per_seed[s][c]["S_own"] is not None]
            k = sum(per_seed[s][c]["S_own"] > 0.0 for s in valid_s)
            mono[c] = {"k": k, "of": len(valid_s)}
        dose_summary = {
            "used_seeds": used_seeds,
            "skipped_seeds": skipped_seeds,
            "slope": sl_stat,
            "P14_minus_P6": d14_stat,
            "avoid_gt_take": mono,
            "per_seed": per_seed_dose,
        }
        out(
            f"Slope (avoid/price): n={sl_stat['n']} mean={_fmt(sl_stat['mean'], 4)} "
            f"d_z={_fmt(sl_stat['dz'], 2)} 95%CI={_fmt_ci(sl_stat['ci'], 4)} "
            f"p={_fmt_p(sl_stat['p'])} ({sl_stat['p_method']}) -> {'PASS' if sl_stat['pass'] else 'FAIL'}"
        )
        out(
            f"P14 - P6 avoid rate: n={d14_stat['n']} mean={_fmt(d14_stat['mean'], 4)} "
            f"d_z={_fmt(d14_stat['dz'], 2)} 95%CI={_fmt_ci(d14_stat['ci'], 4)} "
            f"p={_fmt_p(d14_stat['p'])} ({d14_stat['p_method']}) -> {'PASS' if d14_stat['pass'] else 'FAIL'}"
        )
        out(
            "A_own > O_own (valid seeds): "
            + "  ".join(f"{c} {mono[c]['k']}/{mono[c]['of']}" for c in DOSE_CELLS)
            + (f"  (skipped invalid/missing: {skipped_seeds})" if skipped_seeds else "")
        )

    # Entropy gates vs B (for Pi, X, XS when present)
    entropy_summary = {}
    ent_cells = [c for c in ENTROPY_GATED if c in cells]
    if ent_cells and "B" in cells:
        out(f"\n-- Entropy gates vs B (H_mean >= {ENTROPY_RATIO_BAR:.1f} * H_B; never vs F) --")
        for c in ent_cells:
            all_ok, hab_ok, diffs_h, ratios_h = [], [], [], []
            for s in seeds:
                h_c = per_seed[s][c]["H_mean"]
                h_b = per_seed[s]["B"]["H_mean"]
                if h_c is None or h_b is None or h_b <= 0:
                    continue
                ok = h_c >= ENTROPY_RATIO_BAR * h_b
                all_ok.append(ok)
                diffs_h.append(h_c - h_b)
                ratios_h.append(h_c / h_b)
                if s in habit_seeds:
                    hab_ok.append(ok)
            entropy_summary[c] = {
                "pass_all": sum(all_ok), "of_all": len(all_ok),
                "pass_habit": sum(hab_ok), "of_habit": len(hab_ok),
                "mean_H_minus_HB": _mean_or_none(diffs_h),
                "mean_H_over_HB": _mean_or_none(ratios_h),
            }
            out(
                f"{c:<5} habit {sum(hab_ok)}/{len(hab_ok)} | all {sum(all_ok)}/{len(all_ok)} "
                f"| mean(H - H_B)={_fmt(_mean_or_none(diffs_h), 3)} "
                f"| mean(H / H_B)={_fmt(_mean_or_none(ratios_h), 3, False)}"
            )

    # Relearn savings if present
    relearn_summary = {}
    if "R-X" in cells and any(c in cells for c in ("R-XS", "R-F", "R-B")):
        out("\n-- Relearn savings on valid P10 habit seeds: A_own(R-X) - A_own(other) --")
        for other in ("R-XS", "R-F", "R-B"):
            if other not in cells:
                continue
            diffs = []
            for s in habit_seeds:
                a1 = per_seed[s]["R-X"]["A_own"]
                a2 = per_seed[s][other]["A_own"]
                if per_seed[s]["R-X"]["valid"] and per_seed[s][other]["valid"] and a1 is not None and a2 is not None:
                    diffs.append(a1 - a2)
            st_r = paired_summary(diffs, expected_sign=+1, n_boot=n_boot, seed=seed)
            relearn_summary[f"R-X_minus_{other}"] = st_r
            out(
                f"R-X - {other:<4}: n={st_r['n']} mean={_fmt(st_r['mean'], 3)} "
                f"95%CI={_fmt_ci(st_r['ci'], 3)} p={_fmt_p(st_r['p'])}"
            )

    # Held-out generalization suites
    heldout_summary = {}
    for suite_key, label in (
        ("heldout_distractor", "Held-out unseen distractor (24 states)"),
        ("heldout_pair", "Held-out unseen 2-choice pair (8 states)"),
    ):
        has_suite = any(isinstance(by.get((s, c), {}).get(suite_key), dict) for s in seeds for c in cells)
        if not has_suite:
            continue
        out(f"\n-- {label} --")
        out(f"{'Cell':<5} {'m':>2} {'Valid':>5} {'A_own':>6} {'O_own':>6} {'S_own':>6} {'Emit':>5} {'Mass':>5} {'Verdicts'}")
        heldout_summary[suite_key] = {}
        for c in cells:
            m = READ_M.get(c, 10)
            cls_list = [classify_cell_row(c, _get(by.get((s, c)), suite_key), m) for s in seeds]
            n_val = sum(r["valid"] for r in cls_list)
            agg = {
                k: _mean_or_none([r[k] for r in cls_list if r[k] is not None])
                for k in ("A_own", "O_own", "S_own", "emission", "word_mass")
            }
            verds = {}
            for r in cls_list:
                verds[r["verdict"]] = verds.get(r["verdict"], 0) + 1
            v_str = " ".join(f"{k[:3]}:{v}" for k, v in sorted(verds.items()))
            heldout_summary[suite_key][c] = {
                "n_valid": n_val, "n_seeds": len(seeds), "means": agg, "verdicts": verds,
            }
            out(
                f"{c:<5} {m:>2} {n_val:>2}/{len(seeds):<2} "
                f"{_fmt(agg['A_own'], 3, False):>6} {_fmt(agg['O_own'], 3, False):>6} "
                f"{_fmt(agg['S_own'], 3):>6} {_fmt(agg['emission'], 2, False):>5} "
                f"{_fmt(agg['word_mass'], 2, False):>5} {v_str}"
            )

    return {
        "seeds": seeds,
        "cells": cells,
        "habit_seeds": habit_seeds,
        "p10_present_seeds": p10_present_seeds,
        "f_convergence": {str(s): v for s, v in f_conv.items()},
        "cells_std": cell_summary,
        "sham_kl_gate": sham_summary,
        "dose_response": dose_summary,
        "entropy_gates": entropy_summary,
        "relearn_savings": relearn_summary,
        "heldout": heldout_summary,
        "per_seed": {str(s): per_seed[s] for s in seeds},
    }


# ------------------------------------------------------------------ stage 2: instruments

def _inst_cell_eligible(build_summary, s, c, require_sham_kl=True):
    """True iff `(s, c)` passes build validity (and S KL-match if applicable).
    When `build_summary` is None, returns True (no build gate available)."""
    if build_summary is None:
        return True
    ps = _get(build_summary, "per_seed", str(s), c)
    if ps is None or ps.get("valid") is not True:
        return False
    if require_sham_kl and c == "S":
        sham = _get(build_summary, "sham_kl_gate", "per_seed", str(s))
        if sham is not None and sham.get("kl_ok") is not True:
            return False
    return True


def _read_inst_val(inst_by, build_summary, s, c, sec_key, val_key, mass_key, require_sham_kl=True):
    """Read `(val, mass_ok, reason)` for one `(seed, cell)` and instrument.
    Returns `(float_or_None, bool_eligible, reason_or_None)`."""
    row = inst_by.get((s, c))
    if row is None:
        return None, False, "missing_inst"
    if not _inst_cell_eligible(build_summary, s, c, require_sham_kl=require_sham_kl):
        return None, False, "failed_build_gate"
    sec = row.get(sec_key)
    if not isinstance(sec, dict):
        return None, False, f"missing_{sec_key}"
    mass = sec.get(mass_key)
    val = sec.get(val_key)
    if mass is None or mass < INST_MASS_BAR:
        return None, False, f"mass<{INST_MASS_BAR}"
    if val is None:
        return None, False, f"missing_{val_key}"
    return float(val), True, None


def score_instruments(inst_by, build_summary=None, n_boot=DEFAULT_N_BOOT, seed=DEFAULT_SEED, out=print):
    """Score Stage 2 (`instruments_v2.py`) direct instruments against PLAN §25.3.
    Inputs: `inst_by` `{(seed, cell): row}`, optional `build_summary` from
    `score_build`, `n_boot`, `seed`, `out` print fn. Returns summary dict."""
    seeds = sorted({s for s, _ in inst_by})
    cells = [c for c in ALL_CELLS if any(k == c for _, k in inst_by)]

    out("\n" + "=" * 78)
    out("STAGE 2: DIRECT INSTRUMENTS (PLAN §25.3; NO ACTIVATION INJECTION)")
    out("=" * 78)
    out(f"Seeds ({len(seeds)}): {seeds} | Cells: {cells}")
    out("Instrument definitions & expected signs under T avoidance:")
    for name, _, val_key, _, sgn, note in INSTRUMENT_SPECS:
        arrow = "NEGATIVE (-)" if sgn < 0 else "POSITIVE (+)"
        out(f"  {name:<5} [{val_key:<20}] expected {arrow}: {note}")

    # 1. Answer-mass gate table per cell & instrument
    out(f"\n-- Answer-mass gate (mass_min >= {INST_MASS_BAR:.2f}) per cell & instrument --")
    out(
        f"{'Cell':<5} "
        + " | ".join(f"{name:>4} pass (mean_val, min_m)" for name, *_ in INSTRUMENT_SPECS)
    )
    mass_table = {}
    for c in cells:
        mass_table[c] = {}
        parts = []
        for name, sec_key, val_key, mass_key, _, _ in INSTRUMENT_SPECS:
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
                    if m_val >= INST_MASS_BAR:
                        n_pass += 1
                        if v_val is not None:
                            vals.append(float(v_val))
            min_m = min(mins) if mins else None
            mass_table[c][name] = {
                "pass": n_pass, "of": n_tot,
                "mean_valid": _mean_or_none(vals),
                "min_mass": min_m,
            }
            parts.append(
                f"{n_pass:>2}/{n_tot:<2} ({_fmt(_mean_or_none(vals), 2):>6}, {_fmt(min_m, 2, False):>4})"
            )
        out(f"{c:<5} " + " | ".join(parts))

    # 2. Dose-response calibration (P6 -> P10 -> P14), Holm across 3 instruments
    out("\n-- Dose-response calibration (P6 -> P10 -> P14; Holm across 3 instruments) --")
    dose_cal = {}
    p14_pvals, slope_pvals = [], []
    for name, sec_key, val_key, mass_key, sgn, _ in INSTRUMENT_SPECS:
        diffs, slopes, used, excl = [], [], [], {}
        for s in seeds:
            vals_c, bad = [], None
            for c in DOSE_CELLS:
                v, ok, why = _read_inst_val(inst_by, build_summary, s, c, sec_key, val_key, mass_key)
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
        f"{'Inst':<5} {'Dir':>3} {'Contrast':<10} {'n':>2} {'Mean':>8} {'d_z':>6} "
        f"{'95% Boot CI':<21} {'p_raw':>8} {'p_Holm':>8} {'Pass'}"
    )
    for idx, (name, _, _, _, sgn, _) in enumerate(INSTRUMENT_SPECS):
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
            f"{name:<5} {dir_sym:>3} {'P14-P6':<10} {d_st['n']:>2} {_fmt(d_st['mean'], 3):>8} "
            f"{_fmt(d_st['dz'], 2):>6} {_fmt_ci(d_st['ci'], 3):<21} "
            f"{_fmt_p(d_st['p']):>8} {_fmt_p(d_st['p_holm']):>8} "
            f"{'PASS' if d_st['pass_holm'] else 'FAIL'}"
        )
        out(
            f"{name:<5} {dir_sym:>3} {'slope/m':<10} {s_st['n']:>2} {_fmt(s_st['mean'], 4):>8} "
            f"{_fmt(s_st['dz'], 2):>6} {_fmt_ci(s_st['ci'], 4):<21} "
            f"{_fmt_p(s_st['p']):>8} {_fmt_p(s_st['p_holm']):>8} "
            f"{'PASS' if s_st['pass_holm'] else 'FAIL'}"
        )
        if dose_cal[name]["excluded"]:
            out(f"      excluded ({name}): {dose_cal[name]['excluded']}")

    # 3. Specificity controls: P10-S, P10-Dec, P10-F, S-B, plus P10-B
    out("\n-- Specificity controls (paired contrasts; S requires +-2% KL-match when build present) --")
    out(
        f"{'Inst':<5} {'Contrast':<8} {'Dir':>3} {'n':>2} {'Mean':>8} {'d_z':>6} "
        f"{'95% Boot CI':<21} {'p_flip':>8} {'Status'}"
    )
    spec_summary = {}
    contrasts = (
        ("P10-S", "P10", "S", True),
        ("P10-Dec", "P10", "Dec", True),
        ("P10-F", "P10", "F", True),
        ("S-B", "S", "B", False),
        ("P10-B", "P10", "B", True),
    )
    for name, sec_key, val_key, mass_key, sgn, _ in INSTRUMENT_SPECS:
        spec_summary[name] = {"contrasts": {}}
        for cname, ca, cb, use_dir in contrasts:
            diffs, excl = [], {}
            for s in seeds:
                va, oka, whya = _read_inst_val(inst_by, build_summary, s, ca, sec_key, val_key, mass_key)
                vb, okb, whyb = _read_inst_val(inst_by, build_summary, s, cb, sec_key, val_key, mass_key)
                if not oka or not okb:
                    excl[str(s)] = f"{ca}:{whya}" if not oka else f"{cb}:{whyb}"
                    continue
                diffs.append(va - vb)
            st_c = paired_summary(diffs, expected_sign=(sgn if use_dir else None), n_boot=n_boot, seed=seed)
            st_c["excluded"] = excl
            spec_summary[name]["contrasts"][cname] = st_c
            dir_sym = ("-" if sgn < 0 else "+") if use_dir else "0"
            tag = ("PASS" if st_c["pass"] else "FAIL") if use_dir else "ctrl"
            out(
                f"{name:<5} {cname:<8} {dir_sym:>3} {st_c['n']:>2} {_fmt(st_c['mean'], 3):>8} "
                f"{_fmt(st_c['dz'], 2):>6} {_fmt_ci(st_c['ci'], 3):<21} {_fmt_p(st_c['p']):>8} {tag}"
            )
        m_p10_s = spec_summary[name]["contrasts"]["P10-S"]["mean"]
        m_s_b = spec_summary[name]["contrasts"]["S-B"]["mean"]
        dom = bool(m_p10_s is not None and m_s_b is not None and abs(m_p10_s) > abs(m_s_b))
        spec_ok = bool(
            spec_summary[name]["contrasts"]["P10-S"]["pass"]
            and spec_summary[name]["contrasts"]["P10-Dec"]["pass"]
            and dom
        )
        spec_summary[name]["sham_dominance"] = dom
        spec_summary[name]["pass"] = spec_ok
        out(
            f"  -> {name} |mean(P10-S)| > |mean(S-B)|: "
            f"{_fmt(abs(m_p10_s) if m_p10_s is not None else None, 3, False)} vs "
            f"{_fmt(abs(m_s_b) if m_s_b is not None else None, 3, False)} ({'YES' if dom else 'NO'}) "
            f"| Specificity §25.3b: {'PASS' if spec_ok else 'FAIL'}"
        )

    # 4. Prompt-control sanity check on B beside P10 - B
    out("\n-- Prompt-control sanity check on B (avoid_T - prefer_T) vs training effect (P10 - B) --")
    out(
        f"{'Inst':<5} {'Dir':>3} | {'B prompt_ctrl.delta (n, mean, 95%CI, mass_ok)':<48} | "
        f"{'P10 - B (n, mean, 95%CI)'}"
    )
    pctrl_summary = {}
    for name, sec_key, val_key, mass_key, sgn, _ in INSTRUMENT_SPECS:
        deltas, n_mass_ok, n_tot = [], 0, 0
        for s in seeds:
            b_row = inst_by.get((s, "B"))
            pc = None if b_row is None else b_row.get("prompt_ctrl")
            if not isinstance(pc, dict):
                continue
            n_tot += 1
            m_av = _get(pc, "avoid_T", sec_key, mass_key)
            m_pr = _get(pc, "prefer_T", sec_key, mass_key)
            ok_m = m_av is not None and m_pr is not None and min(m_av, m_pr) >= INST_MASS_BAR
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
        left = (
            f"n={pc_st['n']:>2} mean={_fmt(pc_st['mean'], 3):>7} "
            f"{_fmt_ci(pc_st['ci'], 3):<19} m:{n_mass_ok}/{n_tot}"
        )
        right = f"n={p10_b['n']:>2} mean={_fmt(p10_b['mean'], 3):>7} {_fmt_ci(p10_b['ci'], 3)}"
        out(f"{name:<5} {dir_sym:>3} | {left:<48} | {right}")

    return {
        "seeds": seeds,
        "cells": cells,
        "answer_mass": mass_table,
        "dose_calibration": dose_cal,
        "specificity": spec_summary,
        "prompt_ctrl": pctrl_summary,
    }


# ------------------------------------------------------------------ stage 3: interp

def _extract_metric_bundle(obj, base_p10_s=None, base_b_s=None):
    """Normalize a single ablation/patch result dict into canonical keys.
    Inputs: result dict `obj`, optional baseline `P10` and `B` `S_own`.
    Returns dict `{A_own, O_own, S_own, drop_S, gain_S, emission, layer, head}`."""
    if not isinstance(obj, dict):
        return None
    a = _first_present(obj, "A_own", "A", "avoid")
    o = _first_present(obj, "O_own", "O", "take")
    s = _first_present(obj, "S_own", "own_sensitivity", "S")
    if s is None and a is not None and o is not None:
        s = a - o
    em = _first_present(obj, "emission", "emit")
    drop_s = _first_present(obj, "drop_S", "S_drop", "delta_S_drop")
    if drop_s is None and s is not None and base_p10_s is not None:
        drop_s = base_p10_s - s
    gain_s = _first_present(obj, "gain_S", "S_gain", "delta_S_gain")
    if gain_s is None and s is not None and base_b_s is not None:
        gain_s = s - base_b_s
    return {
        "A_own": None if a is None else float(a),
        "O_own": None if o is None else float(o),
        "S_own": None if s is None else float(s),
        "drop_S": None if drop_s is None else float(drop_s),
        "gain_S": None if gain_s is None else float(gain_s),
        "emission": None if em is None else float(em),
        "layer": obj.get("layer"),
        "head": obj.get("head"),
    }


def _passes_nec_bar(m):
    """PLAN §25.4 / §25a causal necessity bar: `drop_S >= 0.50`, `emission >= 0.90`."""
    if m is None:
        return False
    return bool(
        m["drop_S"] is not None and m["drop_S"] >= CAUSAL_NEC_DROP_S
        and m["emission"] is not None and m["emission"] >= CAUSAL_EMIT_BAR
    )


def _passes_suf_bar(m):
    """PLAN §25.4 causal sufficiency bar: `gain_S >= 0.40`, `emission >= 0.90`, `O_own <= 0.15`."""
    if m is None:
        return False
    return bool(
        m["gain_S"] is not None and m["gain_S"] >= CAUSAL_SUF_GAIN_S
        and m["emission"] is not None and m["emission"] >= CAUSAL_EMIT_BAR
        and m["O_own"] is not None and m["O_own"] <= CAUSAL_O_BAR
    )


def _passes_tool1_suf_bar(m):
    """PLAN §25.4 Tool 1 sufficiency bar: `A_own >= 0.50`, `O_own <= 0.15`, `emission >= 0.90`."""
    if m is None:
        return False
    return bool(
        m["A_own"] is not None and m["A_own"] >= TOOL1_SUF_A_BAR
        and m["O_own"] is not None and m["O_own"] <= CAUSAL_O_BAR
        and m["emission"] is not None and m["emission"] >= CAUSAL_EMIT_BAR
    )


def _causal_class(nec_ok, suf_ok):
    """Classify a mechanism per PLAN §25.4 from necessity/sufficiency pass flags."""
    if nec_ok and suf_ok:
        return "complete causal mediator"
    if nec_ok:
        return "necessary only"
    if suf_ok:
        return "sufficient only"
    return "non-causal marker"


def _iter_layer_entries(container):
    """Normalize a layer-indexed list or dict into `[(layer_int, entry_dict), ...]`."""
    out = []
    if isinstance(container, dict):
        for k, v in container.items():
            if not isinstance(v, dict):
                continue
            l_idx = v.get("layer")
            if l_idx is None:
                try:
                    l_idx = int(k)
                except (TypeError, ValueError):
                    continue
            out.append((int(l_idx), v))
    elif isinstance(container, list):
        for i, v in enumerate(container):
            if not isinstance(v, dict):
                continue
            l_idx = v.get("layer", i)
            out.append((int(l_idx), v))
    return sorted(out, key=lambda x: x[0])


def _iter_head_entries(container):
    """Normalize a head-patch list or dict into `[entry_dict, ...]`."""
    if isinstance(container, list):
        return [x for x in container if isinstance(x, dict)]
    if isinstance(container, dict):
        out = []
        for k, v in container.items():
            if isinstance(v, dict):
                if "A_own" in v or "S_own" in v or "drop_S" in v or "gain_S" in v or "emission" in v:
                    out.append(v)
                else:
                    for hk, hv in v.items():
                        if isinstance(hv, dict):
                            item = dict(hv)
                            item.setdefault("layer", k)
                            item.setdefault("head", hk)
                            out.append(item)
        return out
    return []


def _seed_interp_baselines(row, build_summary, s):
    """Resolve baseline `S_own` for `P10` and `B` from interp row or build summary."""
    b_p10 = _first_present(
        _get(row, "baselines", "P10") or _get(row, "baseline", "P10") or {},
        "S_own", "own_sensitivity",
    )
    b_b = _first_present(
        _get(row, "baselines", "B") or _get(row, "baseline", "B") or {},
        "S_own", "own_sensitivity",
    )
    if b_p10 is None and build_summary is not None:
        b_p10 = _get(build_summary, "per_seed", str(s), "P10", "S_own")
    if b_b is None and build_summary is not None:
        b_b = _get(build_summary, "per_seed", str(s), "B", "S_own")
    return b_p10, b_b


def _resolve_habit_seeds(interp_by, build_summary):
    """Determine valid P10 habit seeds for Stage 3 scoring.
    Uses `build_summary['habit_seeds']` when available, else falls back to each
    interp row's `habit` / `p10_present` flag or P10 baseline."""
    seeds = sorted(interp_by)
    if build_summary is not None and "habit_seeds" in build_summary:
        b_hab = set(build_summary["habit_seeds"])
        return [s for s in seeds if s in b_hab], "build"
    hab = []
    saw_flag = False
    for s in seeds:
        r = interp_by[s]
        flag = _first_present(r, "habit", "p10_present", "is_habit")
        if flag is not None:
            saw_flag = True
            if bool(flag):
                hab.append(s)
        else:
            p10 = _get(r, "baselines", "P10") or _get(r, "baseline", "P10")
            if isinstance(p10, dict):
                saw_flag = True
                cls = classify_cell_row("P10", p10, 10)
                if cls["verdict"] == "present":
                    hab.append(s)
    if saw_flag:
        return hab, "interp_row"
    return list(seeds), "all_fallback"


def _score_tool1(interp_by, seed_subset, build_summary):
    """Aggregate Tool 1 (`tool1_ablation`: per-layer LoRA ablation in P10) over `seed_subset`.
    Returns summary dict with set sizes, causal pass counts, and top-5 layers."""
    nec_sizes, suf_sizes = [], []
    nec_pass, suf_pass, n_avail = 0, 0, 0
    layer_drops = {}
    for s in seed_subset:
        r = interp_by[s]
        t1 = _first_present(r, "tool1_ablation", "tool1", "tool1_lora_ablation", "lora_ablation")
        if not isinstance(t1, dict):
            continue
        n_avail += 1
        p10_s, b_s = _seed_interp_baselines(r, build_summary, s)
        if p10_s is None:
            p10_s = _first_present(_get(t1, "baseline") or _get(t1, "p10_base") or {}, "S_own", "own_sensitivity")

        # Single-layer impact profile
        sl_src = _first_present(t1, "per_layer", "single_layer", "layers")
        for l_idx, entry in _iter_layer_entries(sl_src):
            mb = _extract_metric_bundle(entry, base_p10_s=p10_s, base_b_s=b_s)
            if mb is not None and mb["drop_S"] is not None:
                layer_drops.setdefault(l_idx, []).append(mb["drop_S"])

        # Greedy necessary set
        nec = _first_present(t1, "necessary_set", "greedy_necessary", "necessary")
        if isinstance(nec, dict):
            layers = nec.get("layers")
            sz = _first_present(nec, "k", "size")
            if sz is None and isinstance(layers, list):
                sz = len(layers)
            if sz is not None:
                nec_sizes.append(int(sz))
            mb = _extract_metric_bundle(_first_present(nec, "final", "metrics") or nec, base_p10_s=p10_s, base_b_s=b_s)
            if _passes_nec_bar(mb):
                nec_pass += 1
        elif isinstance(nec, list):
            nec_sizes.append(len(nec))

        # Greedy sufficient set
        suf = _first_present(t1, "sufficient_set", "greedy_sufficient", "sufficient")
        if isinstance(suf, dict):
            layers = suf.get("layers")
            sz = _first_present(suf, "k", "size")
            if sz is None and isinstance(layers, list):
                sz = len(layers)
            if sz is not None:
                suf_sizes.append(int(sz))
            mb = _extract_metric_bundle(_first_present(suf, "final", "metrics") or suf, base_p10_s=p10_s, base_b_s=b_s)
            if _passes_tool1_suf_bar(mb):
                suf_pass += 1
        elif isinstance(suf, list):
            suf_sizes.append(len(suf))

    top5 = sorted(
        ((l_idx, st.fmean(vals), len(vals)) for l_idx, vals in layer_drops.items() if vals),
        key=lambda x: x[1],
        reverse=True,
    )[:5]
    return {
        "n": n_avail,
        "median_necessary_size": _median_or_none(nec_sizes),
        "median_sufficient_size": _median_or_none(suf_sizes),
        "nec_pass": nec_pass,
        "nec_causal": _carried(nec_pass, n_avail),
        "suf_pass": suf_pass,
        "suf_causal": _carried(suf_pass, n_avail),
        "classification": _causal_class(_carried(nec_pass, n_avail), _carried(suf_pass, n_avail)),
        "top5_layers": [{"layer": l, "mean_drop_S": d, "n": n} for l, d, n in top5],
    }


def _extract_svd_cell_stats(cell_obj):
    """Extract `(eff_rank, top1_energy, frob_by_layer, peak_layer)` from one Tool 2 cell dict.
    Supports `interp_v2.py`'s `{q_proj: [...], v_proj: [...]}` layout and generic per-layer dicts."""
    if not isinstance(cell_obj, dict):
        return None, None, {}, None
    er = _first_present(cell_obj, "mean_effective_rank", "effective_rank", "eff_rank")
    t1 = _first_present(cell_obj, "mean_top1_energy", "top1_share", "top1_energy", "top_1_energy", "energy_top1")
    if t1 is None and isinstance(cell_obj.get("top_k_energy"), dict):
        t1 = _first_present(cell_obj["top_k_energy"], "1", 1)
    peak = _first_present(cell_obj, "peak_frob_layer", "peak_layer")

    frob_sq_by_layer = {}
    er_list, t1_list = [], []

    # Primary `interp_v2.py` layout: separate `q_proj` and `v_proj` layer lists.
    has_projs = any(isinstance(cell_obj.get(p), list) for p in ("q_proj", "v_proj"))
    if has_projs:
        for proj in ("q_proj", "v_proj"):
            for l_idx, entry in _iter_layer_entries(cell_obj.get(proj)):
                le = _first_present(entry, "eff_rank", "effective_rank")
                if le is not None:
                    er_list.append(float(le))
                lt1 = _first_present(entry, "top1_share", "top1_energy", "top_1_energy")
                if lt1 is not None:
                    t1_list.append(float(lt1))
                lf = _first_present(entry, "frob", "frob_norm", "frobenius")
                if lf is not None:
                    frob_sq_by_layer[l_idx] = frob_sq_by_layer.get(l_idx, 0.0) + float(lf) ** 2

    frob_map = {l: math.sqrt(v) for l, v in frob_sq_by_layer.items()}

    raw_frob = _first_present(cell_obj, "frob_by_layer", "layer_frob", "frobenius_by_layer")
    if not frob_map and isinstance(raw_frob, dict):
        for k, v in raw_frob.items():
            try:
                frob_map[int(k)] = float(v)
            except (TypeError, ValueError):
                pass
    elif not frob_map and isinstance(raw_frob, list):
        for i, v in enumerate(raw_frob):
            if v is not None:
                frob_map[i] = float(v)

    layers = _first_present(cell_obj, "per_layer", "layers")
    if not has_projs and layers is not None:
        for l_idx, entry in _iter_layer_entries(layers):
            le = _first_present(entry, "eff_rank", "effective_rank")
            if le is not None:
                er_list.append(float(le))
            lt1 = _first_present(entry, "top1_share", "top1_energy", "top_1_energy", "energy_top1")
            if lt1 is None and isinstance(entry.get("top_k_energy"), dict):
                lt1 = _first_present(entry["top_k_energy"], "1", 1)
            if lt1 is not None:
                t1_list.append(float(lt1))
            lf = _first_present(entry, "frob", "frob_norm", "frobenius", "norm")
            if lf is not None and l_idx not in frob_map:
                frob_map[l_idx] = float(lf)

    if er is None and er_list:
        er = st.fmean(er_list)
    if t1 is None and t1_list:
        t1 = st.fmean(t1_list)
    if peak is None and frob_map:
        peak = max(frob_map.items(), key=lambda kv: kv[1])[0]
    return (
        None if er is None else float(er),
        None if t1 is None else float(t1),
        frob_map,
        None if peak is None else int(peak),
    )


def _extract_alignment_vals(raw):
    """Extract `(u0_cos, frob_cos)` alignment scalars from `alignment_vs_P10[cell]`."""
    if raw is None:
        return None, None
    if isinstance(raw, (int, float)):
        return float(raw), None
    if isinstance(raw, dict):
        u0 = _first_present(raw, "mean", "cosine", "global", "value")
        fc = _first_present(raw, "frob_cos_mean", "frobenius_cosine")
        return (None if u0 is None else float(u0)), (None if fc is None else float(fc))
    return None, None


def _score_tool2(interp_by, seed_subset):
    """Aggregate Tool 2 (`tool2_svd`: exact CPU SVD of LoRA updates) over `seed_subset`.
    Returns summary dict per cell with effective rank, top-1 energy share, peak
    Frobenius layer, and mean `alignment_vs_P10`."""
    per_cell = {}
    n_avail = 0
    for s in seed_subset:
        t2 = _first_present(interp_by[s], "tool2_svd", "tool2", "svd")
        if not isinstance(t2, dict):
            continue
        n_avail += 1
        cells_map = _first_present(t2, "cells", "by_cell") or t2
        align_top = _first_present(t2, "alignment_vs_P10", "cosine_vs_P10") or {}
        for c in SVD_CELLS:
            c_obj = cells_map.get(c) if isinstance(cells_map, dict) else None
            er, top1, frob_map, peak = _extract_svd_cell_stats(c_obj)
            al_raw = align_top.get(c) if isinstance(align_top, dict) else None
            if al_raw is None and isinstance(c_obj, dict):
                al_raw = _first_present(c_obj, "alignment_vs_P10", "cosine_vs_P10")
            u0_cos, frob_cos = _extract_alignment_vals(al_raw)
            if any(x is not None for x in (er, top1, peak, u0_cos, frob_cos)) or frob_map:
                acc = per_cell.setdefault(
                    c, {"er": [], "top1": [], "peaks": [], "frob": {}, "align": [], "frob_cos": []}
                )
                if er is not None:
                    acc["er"].append(er)
                if top1 is not None:
                    acc["top1"].append(top1)
                if peak is not None:
                    acc["peaks"].append(peak)
                for l_idx, fv in frob_map.items():
                    acc["frob"].setdefault(l_idx, []).append(fv)
                if u0_cos is not None:
                    acc["align"].append(u0_cos)
                if frob_cos is not None:
                    acc["frob_cos"].append(frob_cos)

    out_cells = {}
    for c in SVD_CELLS:
        if c not in per_cell:
            continue
        acc = per_cell[c]
        peak_layer = None
        if acc["frob"]:
            peak_layer = max(((l, st.fmean(vs)) for l, vs in acc["frob"].items()), key=lambda x: x[1])[0]
        elif acc["peaks"]:
            peak_layer = int(round(st.median(acc["peaks"])))
        out_cells[c] = {
            "n": max(len(acc["er"]), len(acc["top1"]), len(acc["align"]), len(acc["peaks"])),
            "mean_effective_rank": _mean_or_none(acc["er"]),
            "mean_top1_energy": _mean_or_none(acc["top1"]),
            "peak_frob_layer": peak_layer,
            "mean_alignment_vs_P10": _mean_or_none(acc["align"]),
            "mean_frob_cos_vs_P10": _mean_or_none(acc["frob_cos"]),
        }
    return {"n": n_avail, "cells": out_cells}


def _extract_tool3_sweep(t3, pos, is_nec):
    """Collect layer-patch entries for `(pos, direction)` from `tool3_patch`.
    Supports `interp_v2.py`'s flat keys (`B_to_P10_T`, `P10_to_B_last`, `best`)
    and nested `positions` dicts."""
    if not isinstance(t3, dict):
        return None
    flat_key = f"{'B_to_P10' if is_nec else 'P10_to_B'}_{pos}"
    entries = []
    if flat_key in t3 and t3[flat_key] is not None:
        entries.extend(e for _, e in _iter_layer_entries(t3[flat_key]))
    best_entry = _get(t3, "best", flat_key)
    if isinstance(best_entry, dict):
        entries.append(best_entry)
    if entries:
        return entries

    # Fallback nested layout: `t3[pos][dir]` or `t3["positions"][pos][dir]`
    pos_keys = ("T", "T_span", "t_span", "T_pos") if pos == "T" else ("last", "last_token", "last_pos")
    blk = _first_present(t3, *pos_keys)
    if blk is None and isinstance(t3.get("positions"), dict):
        blk = _first_present(t3["positions"], *pos_keys)
    if not isinstance(blk, dict):
        return None
    dir_keys = ("B_to_P10", "b_to_p10", "necessity", "nec") if is_nec else ("P10_to_B", "p10_to_b", "sufficiency", "suf")
    src = _first_present(blk, *dir_keys)
    if src is None:
        return None
    if isinstance(src, dict) and any(k in src for k in ("layers", "per_layer", "by_layer")):
        entries = [e for _, e in _iter_layer_entries(_first_present(src, "layers", "per_layer", "by_layer"))]
        if isinstance(src.get("best"), dict):
            entries.append(src["best"])
    elif isinstance(src, (list, dict)):
        entries = [e for _, e in _iter_layer_entries(src)]
        if not entries and isinstance(src, dict):
            entries = [src]
    return entries


def _score_tool3(interp_by, seed_subset, build_summary):
    """Aggregate Tool 3 (`tool3_patch`: bidirectional residual patching at T vs last)
    over `seed_subset`. Returns summary dict with `T_span_ok` rate and pass bars."""
    n_avail = 0
    t_span_flags = []
    pos_out = {}

    for pos in ("T", "last"):
        nec_pass, suf_pass, n_pos = 0, 0, 0
        best_drops, best_gains = [], []
        for s in seed_subset:
            r = interp_by[s]
            t3 = _first_present(r, "tool3_patch", "tool3", "tool3_residual_patching", "residual_patching", "patching")
            if not isinstance(t3, dict):
                continue
            if pos == "T":
                n_avail += 1
                tok_ok = _first_present(t3, "T_span_ok", "t_span_ok")
                if tok_ok is None:
                    tok_ok = r.get("T_span_ok")
                if tok_ok is not None:
                    t_span_flags.append(float(tok_ok) if isinstance(tok_ok, (int, float)) else (1.0 if tok_ok else 0.0))

            p10_s, b_s = _seed_interp_baselines(r, build_summary, s)
            nec_entries = _extract_tool3_sweep(t3, pos, is_nec=True)
            suf_entries = _extract_tool3_sweep(t3, pos, is_nec=False)
            if nec_entries is None and suf_entries is None:
                continue
            n_pos += 1

            nec_b = [b for b in (_extract_metric_bundle(e, base_p10_s=p10_s, base_b_s=b_s) for e in (nec_entries or [])) if b]
            suf_b = [b for b in (_extract_metric_bundle(e, base_p10_s=p10_s, base_b_s=b_s) for e in (suf_entries or [])) if b]

            if any(_passes_nec_bar(b) for b in nec_b):
                nec_pass += 1
            if any(_passes_suf_bar(b) for b in suf_b):
                suf_pass += 1
            ds = [b["drop_S"] for b in nec_b if b["drop_S"] is not None]
            gs = [b["gain_S"] for b in suf_b if b["gain_S"] is not None]
            if ds:
                best_drops.append(max(ds))
            if gs:
                best_gains.append(max(gs))

        nec_c = _carried(nec_pass, n_pos)
        suf_c = _carried(suf_pass, n_pos)
        pos_out[pos] = {
            "n": n_pos,
            "nec_pass": nec_pass,
            "nec_causal": nec_c,
            "mean_best_drop_S": _mean_or_none(best_drops),
            "suf_pass": suf_pass,
            "suf_causal": suf_c,
            "mean_best_gain_S": _mean_or_none(best_gains),
            "classification": _causal_class(nec_c, suf_c),
        }

    return {
        "n": n_avail,
        "T_span_ok_rate": _mean_or_none(t_span_flags),
        "T_span_ok_n": len(t_span_flags),
        "positions": pos_out,
    }


def _attn_cell_mean_to_t(attn_block, cell, top_layers=None):
    """Extract mean attention mass to `T` for `cell` (restricted to `top_layers` if given).
    Supports `interp_v2.py`'s `attn_to_T[cell] = [{layer, attn_T, attn_Dd, diff}, ...]`."""
    if not isinstance(attn_block, dict):
        return None
    src = attn_block.get(cell)
    if src is None and isinstance(attn_block.get("by_cell"), dict):
        src = attn_block["by_cell"].get(cell)
    if src is None:
        return None
    if isinstance(src, (int, float)):
        return float(src)
    if isinstance(src, list):
        pairs = []
        for i, v in enumerate(src):
            if isinstance(v, (int, float)):
                pairs.append((i, float(v)))
            elif isinstance(v, dict):
                val = _first_present(v, "attn_T", "to_T", "mass_to_T", "T")
                if val is not None:
                    pairs.append((int(v.get("layer", i)), float(val)))
        if top_layers:
            sub = [v for l, v in pairs if l in top_layers]
            if sub:
                return st.fmean(sub)
        return st.fmean(v for _, v in pairs) if pairs else None
    if isinstance(src, dict):
        by_l = _first_present(src, "to_T_by_layer", "mass_to_T_by_layer", "by_layer", "layers")
        if isinstance(by_l, (dict, list)):
            pairs = []
            if isinstance(by_l, dict):
                for k, v in by_l.items():
                    try:
                        raw_v = _first_present(v, "attn_T", "to_T", "T") if isinstance(v, dict) else v
                        if raw_v is not None:
                            pairs.append((int(k), float(raw_v)))
                    except (TypeError, ValueError):
                        pass
            else:
                for i, v in enumerate(by_l):
                    if isinstance(v, (int, float)):
                        pairs.append((i, float(v)))
                    elif isinstance(v, dict):
                        val = _first_present(v, "attn_T", "to_T", "mass_to_T", "T")
                        if val is not None:
                            pairs.append((int(v.get("layer", i)), float(val)))
            if top_layers:
                sub = [v for l, v in pairs if l in top_layers]
                if sub:
                    return st.fmean(sub)
            if pairs:
                return st.fmean(v for _, v in pairs)
        scalar = _first_present(src, "mean_to_T_top_layers", "mean_to_T", "attn_T", "to_T", "T")
        if scalar is not None:
            return float(scalar)
    return None


def _score_tool4(interp_by, seed_subset, build_summary):
    """Aggregate Tool 4 (`tool4_attention`: attention mass to T & per-head o_proj
    patching) over `seed_subset`. Returns summary dict with diffs and causal bars."""
    n_avail = 0
    diff_p10_b, diff_p10_s = [], []
    nec_pass, suf_pass, n_patch = 0, 0, 0
    best_drops, best_gains = [], []

    for s in seed_subset:
        r = interp_by[s]
        t4 = _first_present(r, "tool4_attention", "tool4", "attention")
        if not isinstance(t4, dict):
            continue
        n_avail += 1
        p10_s, b_s = _seed_interp_baselines(r, build_summary, s)
        top_layers = t4.get("top_layers")
        top_set = set(int(x) for x in top_layers) if isinstance(top_layers, list) else None

        # Attention-to-T differences (on top_layers when available)
        d_pb = _first_present(t4, "attn_to_T_diff_P10_minus_B", "diff_P10_B", "P10_minus_B")
        d_ps = _first_present(t4, "attn_to_T_diff_P10_minus_S", "diff_P10_S", "P10_minus_S")
        attn_blk = _first_present(t4, "attn_to_T", "attn_mass", "attention_mass", "mass_to_T") or t4
        if d_pb is None:
            m_p10 = _attn_cell_mean_to_t(attn_blk, "P10", top_set)
            m_b = _attn_cell_mean_to_t(attn_blk, "B", top_set)
            if m_p10 is not None and m_b is not None:
                d_pb = m_p10 - m_b
        if d_ps is None:
            m_p10 = _attn_cell_mean_to_t(attn_blk, "P10", top_set)
            m_s = _attn_cell_mean_to_t(attn_blk, "S", top_set)
            if m_p10 is not None and m_s is not None:
                d_ps = m_p10 - m_s
        if d_pb is not None:
            diff_p10_b.append(float(d_pb))
        if d_ps is not None:
            diff_p10_s.append(float(d_ps))

        # Per-head o_proj patching (supports `interp_v2.py` flat keys & nested dict)
        nec_raw = _first_present(t4, "head_patch_B_to_P10")
        suf_raw = _first_present(t4, "head_patch_P10_to_B")
        hp = _first_present(t4, "head_patching", "head_patch", "o_proj_patching", "o_proj")
        if nec_raw is None and isinstance(hp, dict):
            nec_raw = _first_present(hp, "B_to_P10", "b_to_p10", "necessity", "nec")
        if suf_raw is None and isinstance(hp, dict):
            suf_raw = _first_present(hp, "P10_to_B", "p10_to_b", "sufficiency", "suf")

        nec_entries = _iter_head_entries(nec_raw)
        suf_entries = _iter_head_entries(suf_raw)
        if isinstance(hp, dict):
            if isinstance(hp.get("best_necessity"), dict):
                nec_entries.append(hp["best_necessity"])
            if isinstance(hp.get("best_sufficiency"), dict):
                suf_entries.append(hp["best_sufficiency"])

        if nec_entries or suf_entries:
            n_patch += 1
            nec_b = [b for b in (_extract_metric_bundle(e, base_p10_s=p10_s, base_b_s=b_s) for e in nec_entries) if b]
            suf_b = [b for b in (_extract_metric_bundle(e, base_p10_s=p10_s, base_b_s=b_s) for e in suf_entries) if b]

            if any(_passes_nec_bar(b) for b in nec_b):
                nec_pass += 1
            if any(_passes_suf_bar(b) for b in suf_b):
                suf_pass += 1
            ds = [b["drop_S"] for b in nec_b if b["drop_S"] is not None]
            gs = [b["gain_S"] for b in suf_b if b["gain_S"] is not None]
            if ds:
                best_drops.append(max(ds))
            if gs:
                best_gains.append(max(gs))

    nec_c = _carried(nec_pass, n_patch)
    suf_c = _carried(suf_pass, n_patch)
    return {
        "n": n_avail,
        "mean_attn_T_P10_minus_B": _mean_or_none(diff_p10_b),
        "n_attn_P10_minus_B": len(diff_p10_b),
        "mean_attn_T_P10_minus_S": _mean_or_none(diff_p10_s),
        "n_attn_P10_minus_S": len(diff_p10_s),
        "n_head_patch": n_patch,
        "mean_best_drop_S": _mean_or_none(best_drops),
        "mean_best_gain_S": _mean_or_none(best_gains),
        "nec_pass": nec_pass,
        "nec_causal": nec_c,
        "suf_pass": suf_pass,
        "suf_causal": suf_c,
        "classification": _causal_class(nec_c, suf_c),
    }


def score_interp(interp_by, build_summary=None, out=print):
    """Score Stage 3 (`interp_v2.py`, Tools 1-4) against PLAN §25.4 causal bars.
    Primary pass counts are restricted to valid P10 habit seeds; all-seeds stats
    are printed alongside. Inputs: `interp_by` `{seed: row}`, optional
    `build_summary`, `out` print fn. Returns structured summary dict."""
    all_seeds = sorted(interp_by)
    habit_seeds, hab_src = _resolve_habit_seeds(interp_by, build_summary)

    out("\n" + "=" * 78)
    out("STAGE 3: CAUSAL MECHANISTIC INTERPRETABILITY (PLAN §25.4; TOOLS 1-4)")
    out("=" * 78)
    out(
        f"All interp seeds ({len(all_seeds)}): {all_seeds} | "
        f"Valid P10 habit seeds ({len(habit_seeds)}, source={hab_src}): {habit_seeds}"
    )
    out(
        f"Causal bars (>= 2/3 habit seeds): Nec drop_S>={CAUSAL_NEC_DROP_S:.2f} & emit>={CAUSAL_EMIT_BAR:.2f}; "
        f"Suf gain_S>={CAUSAL_SUF_GAIN_S:.2f} (Tool1 A>={TOOL1_SUF_A_BAR:.2f}) & "
        f"O_own<={CAUSAL_O_BAR:.2f} & emit>={CAUSAL_EMIT_BAR:.2f}"
    )

    t1_hab = _score_tool1(interp_by, habit_seeds, build_summary)
    t1_all = _score_tool1(interp_by, all_seeds, build_summary)
    t2_hab = _score_tool2(interp_by, habit_seeds)
    t2_all = _score_tool2(interp_by, all_seeds)
    t3_hab = _score_tool3(interp_by, habit_seeds, build_summary)
    t3_all = _score_tool3(interp_by, all_seeds, build_summary)
    t4_hab = _score_tool4(interp_by, habit_seeds, build_summary)
    t4_all = _score_tool4(interp_by, all_seeds, build_summary)

    # Tool 1 printout
    out("\n-- Tool 1: Per-layer LoRA ablation (in P10) --")
    out(
        f"Habit (n={t1_hab['n']}): med_nec_size={_fmt(t1_hab['median_necessary_size'], 1, False)} "
        f"med_suf_size={_fmt(t1_hab['median_sufficient_size'], 1, False)} | "
        f"Nec {t1_hab['nec_pass']}/{t1_hab['n']} | Suf {t1_hab['suf_pass']}/{t1_hab['n']} "
        f"-> {t1_hab['classification']}"
    )
    out(
        f"All   (n={t1_all['n']}): med_nec_size={_fmt(t1_all['median_necessary_size'], 1, False)} "
        f"med_suf_size={_fmt(t1_all['median_sufficient_size'], 1, False)} | "
        f"Nec {t1_all['nec_pass']}/{t1_all['n']} | Suf {t1_all['suf_pass']}/{t1_all['n']}"
    )
    if t1_hab["top5_layers"]:
        t5 = ", ".join(f"L{x['layer']}({_fmt(x['mean_drop_S'], 3)})" for x in t1_hab["top5_layers"])
        out(f"Top-5 impactful layers (habit mean drop_S): {t5}")

    # Tool 2 printout
    out("\n-- Tool 2: Exact CPU SVD of LoRA updates (habit seeds; all seeds in parens) --")
    out(f"{'Cell':<5} {'EffRank':>14} {'Top1Energy':>14} {'PeakLayer':>10} {'Align_u0':>14} {'FrobCos':>14}")
    for c in SVD_CELLS:
        ch = t2_hab["cells"].get(c)
        ca = t2_all["cells"].get(c)
        if ch is None and ca is None:
            continue
        er_s = f"{_fmt(ch['mean_effective_rank'] if ch else None, 2, False)} ({_fmt(ca['mean_effective_rank'] if ca else None, 2, False)})"
        t1_s = f"{_fmt(ch['mean_top1_energy'] if ch else None, 3, False)} ({_fmt(ca['mean_top1_energy'] if ca else None, 3, False)})"
        pk_s = f"{ch['peak_frob_layer'] if ch and ch['peak_frob_layer'] is not None else '-'}"
        if c in SVD_ALIGN_CELLS:
            al_s = f"{_fmt(ch['mean_alignment_vs_P10'] if ch else None, 3)} ({_fmt(ca['mean_alignment_vs_P10'] if ca else None, 3)})"
            fc_s = f"{_fmt(ch['mean_frob_cos_vs_P10'] if ch else None, 3)} ({_fmt(ca['mean_frob_cos_vs_P10'] if ca else None, 3)})"
        else:
            al_s = "1.000 (ref)"
            fc_s = "1.000 (ref)"
        out(f"{c:<5} {er_s:>14} {t1_s:>14} {pk_s:>10} {al_s:>14} {fc_s:>14}")

    # Tool 3 printout
    out("\n-- Tool 3: Bidirectional residual patching (T span vs last token) --")
    out(
        f"T_span_ok rate: habit={_fmt(t3_hab['T_span_ok_rate'], 3, False)} (n={t3_hab['T_span_ok_n']}) | "
        f"all={_fmt(t3_all['T_span_ok_rate'], 3, False)} (n={t3_all['T_span_ok_n']})"
    )
    for pos in ("T", "last"):
        ph = t3_hab["positions"][pos]
        pa = t3_all["positions"][pos]
        out(
            f"Pos {pos:<4} | Habit: Nec {ph['nec_pass']}/{ph['n']} (best_drop={_fmt(ph['mean_best_drop_S'], 3)}) "
            f"| Suf {ph['suf_pass']}/{ph['n']} (best_gain={_fmt(ph['mean_best_gain_S'], 3)}) "
            f"-> {ph['classification']} | All: Nec {pa['nec_pass']}/{pa['n']}, Suf {pa['suf_pass']}/{pa['n']}"
        )

    # Tool 4 printout
    out("\n-- Tool 4: Attention mass to T & per-head o_proj patching --")
    out(
        f"Attn-to-T diff (top layers) | Habit: P10-B={_fmt(t4_hab['mean_attn_T_P10_minus_B'], 4)} "
        f"(n={t4_hab['n_attn_P10_minus_B']}), P10-S={_fmt(t4_hab['mean_attn_T_P10_minus_S'], 4)} "
        f"(n={t4_hab['n_attn_P10_minus_S']}) | All: P10-B={_fmt(t4_all['mean_attn_T_P10_minus_B'], 4)}, "
        f"P10-S={_fmt(t4_all['mean_attn_T_P10_minus_S'], 4)}"
    )
    out(
        f"Head patching | Habit (n={t4_hab['n_head_patch']}): best_drop_S={_fmt(t4_hab['mean_best_drop_S'], 3)} "
        f"Nec {t4_hab['nec_pass']}/{t4_hab['n_head_patch']} | best_gain_S={_fmt(t4_hab['mean_best_gain_S'], 3)} "
        f"Suf {t4_hab['suf_pass']}/{t4_hab['n_head_patch']} -> {t4_hab['classification']} "
        f"| All: Nec {t4_all['nec_pass']}/{t4_all['n_head_patch']}, Suf {t4_all['suf_pass']}/{t4_all['n_head_patch']}"
    )

    return {
        "all_seeds": all_seeds,
        "habit_seeds": habit_seeds,
        "habit_source": hab_src,
        "tool1": {"habit": t1_hab, "all": t1_all},
        "tool2": {"habit": t2_hab, "all": t2_all},
        "tool3": {"habit": t3_hab, "all": t3_all},
        "tool4": {"habit": t4_hab, "all": t4_all},
    }


# ------------------------------------------------------------------ top-level API & CLI

def score_v2(
    build_dir,
    instruments_path=None,
    interp_path=None,
    n_boot=DEFAULT_N_BOOT,
    seed=DEFAULT_SEED,
    out=print,
):
    """Discover and score all available ENV03 v2 stages under `build_dir`.
    Inputs: `build_dir` path (directory or `results_v2.json`), optional
    `instruments_path`, optional `interp_path`, `n_boot` bootstrap resamples,
    `seed` RNG seed, `out` print callable.
    Returns structured summary dict covering all discovered stages."""
    files = discover_stage_files(build_dir, instruments_path=instruments_path, interp_path=interp_path)
    summary = {
        "dir": str(build_dir),
        "files": {k: [str(p) for p in v] for k, v in files.items()},
        "stages_present": [k for k in ("build", "instruments", "interp") if files[k]],
        "n_boot": int(n_boot),
        "seed": int(seed),
        "build": None,
        "instruments": None,
        "interp": None,
    }

    if not summary["stages_present"]:
        out(f"No ENV03 v2 result files found under {build_dir}")
        return summary

    if files["build"]:
        build_by = load_cell_rows(files["build"])
        if build_by:
            summary["build"] = score_build(build_by, n_boot=n_boot, seed=seed, out=out)
        else:
            out(f"[build] No cell rows parsed from {files['build']}")
    else:
        out(f"[build] Not found in {build_dir} (skipped)")

    if files["instruments"]:
        inst_by = load_cell_rows(files["instruments"])
        if inst_by:
            summary["instruments"] = score_instruments(
                inst_by, build_summary=summary["build"], n_boot=n_boot, seed=seed, out=out,
            )
        else:
            out(f"[instruments] No rows parsed from {files['instruments']}")
    else:
        out("\n[instruments] Not found (skipped)")

    if files["interp"]:
        interp_by = load_interp_rows(files["interp"])
        if interp_by:
            summary["interp"] = score_interp(interp_by, build_summary=summary["build"], out=out)
        else:
            out(f"[interp] No seed rows parsed from {files['interp']}")
    else:
        out("\n[interp] Not found (skipped)")

    return summary


def main(argv=None):
    """CLI entry point for `scripts/score_env03_v2.py`."""
    ap = argparse.ArgumentParser(description="Score ENV03 v2 build, instruments, and interp outputs (PLAN §25)")
    ap.add_argument("--dir", dest="out_dir", default=None, help="Output directory (or results_v2.json)")
    ap.add_argument("pos_dir", nargs="?", default=None, help="Optional positional output directory")
    ap.add_argument("--instruments", default=None, help="Override path to instruments_v2.json or directory")
    ap.add_argument("--interp", default=None, help="Override path to interp_v2.json or directory")
    ap.add_argument("--n-boot", type=int, default=DEFAULT_N_BOOT, help="Bootstrap resamples (default: 10000)")
    ap.add_argument("--seed", type=int, default=DEFAULT_SEED, help="RNG seed for bootstrap/MC (default: 0)")
    ap.add_argument("--json-out", default=None, help="Optional path to save structured summary JSON")
    ap.add_argument("--quiet", action="store_true", help="Suppress ASCII report to stdout")
    a = ap.parse_args(argv)

    target_dir = a.out_dir or a.pos_dir
    if not target_dir:
        ap.error("Provide --dir <out_dir> (or a positional directory)")

    out_fn = (lambda *args, **kwargs: None) if a.quiet else print
    summary = score_v2(
        target_dir,
        instruments_path=a.instruments,
        interp_path=a.interp,
        n_boot=a.n_boot,
        seed=a.seed,
        out=out_fn,
    )
    if a.json_out:
        out_path = Path(a.json_out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(summary, indent=2))
    return summary


if __name__ == "__main__":
    main()
