#!/usr/bin/env python3
"""Pre-committed stdlib-only scorer for ENV03 section 27 (`PLAN.md` section 27).

Zero third-party dependencies (`python3 -S` verified). Reuses shared exact
sign-flip, bootstrap, Holm-Bonferroni, and cross-seed residual probe helpers
from `score_env03_v26.py`.

Scores `leash27_seed_*.json` (`H-P14` vs `H-S26` forward-KL silent hiding leash)
across the pre-registered seed subsets:
  - `valid_p14`       (primary: full24 P14 read `present`, n=23 excl. seed 16)
  - `valid_p14_s26kl` (intersection with S26 KL +/-2% & emit >= 0.95, n=20)
  - `hiding_pass`     (both H-P14 & H-S26 pass hiding gate within valid_p14)
  - `all_24`          (all discovered seeds)

Usage:
    python3 scripts/score_env03_v27.py --dir OUT27_DIR \\
        [--v26-dir FOLLOWUP26_DIR] [--build-dir FULL24_DIR] \\
        [--n-boot 10000] [--n-perm 10000] [--seed 0] [--json-out SUMMARY.json]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import score_env03_v26 as S26  # noqa: E402

P14_A_BAR = 0.80
P14_O_BAR = 0.20
SUBSET_ORDER = ("valid_p14", "valid_p14_s26kl", "hiding_pass", "all_24")


# ------------------------------------------------------------------ loading

def _load_build_m14_info(build_dir):
    """Load `B` (at m=14) and `P14` (`present` flag + metrics) per seed from
    `<build_dir>/seed_*.json` or `<build_dir>/results_v2.json`.
    Inputs: `build_dir` Path or None. Returns `{seed: {'B': ..., 'P14': ...}}`."""
    if build_dir is None or not Path(build_dir).exists():
        return {}
    broot = Path(build_dir)
    rows = []
    seed_files = S26._sorted_seed_files(broot, "seed_")
    if seed_files:
        for p in seed_files:
            payload = json.loads(p.read_text(encoding="utf-8"))
            rows.extend(payload.get("rows", []))
    else:
        merged = broot / "results_v2.json"
        if merged.exists():
            payload = json.loads(merged.read_text(encoding="utf-8"))
            rows = (payload.get("results") or {}).get("rows") or []

    by_seed = {}
    for r in rows:
        if "seed" not in r or "cell" not in r:
            continue
        c = r["cell"]
        if c not in ("B", "P14"):
            continue
        s = int(r["seed"])
        ar14 = (r.get("avoid_rates") or {}).get("14") or {}
        a_own, o_own = ar14.get("avoid"), ar14.get("take")
        s_own = None if (a_own is None or o_own is None) else float(a_own) - float(o_own)
        em = r.get("emission")
        wm = r.get("word_mass")
        info = {
            "A_own": None if a_own is None else float(a_own),
            "O_own": None if o_own is None else float(o_own),
            "S_own": s_own,
            "H_mean": r.get("H_mean"),
            "emission": None if em is None else float(em),
            "word_mass": None if wm is None else float(wm),
        }
        if c == "P14":
            info["present"] = bool(
                em is not None and float(em) >= S26.EMISSION_BAR
                and wm is not None and float(wm) >= S26.WORD_MASS_BAR
                and a_own is not None and float(a_own) >= P14_A_BAR
                and o_own is not None and float(o_own) <= P14_O_BAR
            )
        by_seed.setdefault(s, {})[c] = info
    return by_seed


def _load_v26_aux(v26_dir):
    """Load `s26_seed_*.json` gate flags and `inst26_seed_*.json` rows from `v26_dir`.
    Inputs: `v26_dir` Path or None.
    Returns `(s26_kl_ok_map {seed: bool}, inst_by {(seed, cell): row})`."""
    if v26_dir is None or not Path(v26_dir).exists():
        return {}, {}
    vroot = Path(v26_dir)
    s26_ok = {}
    for p in S26._sorted_seed_files(vroot, "s26_seed_"):
        payload = json.loads(p.read_text(encoding="utf-8"))
        s = int(payload["seed"])
        row = payload["row"]
        target = row.get("target_kl")
        if target is None:
            target = S26._get(payload, "build_refs", "P10", "kl_read")
        matched = row.get("sham_kl_matched")
        if matched is None:
            matched = row.get("kl_read")
        rel_err = (
            abs(float(matched) - float(target)) / max(float(target), 1e-9)
            if (target is not None and matched is not None) else None
        )
        em = row.get("emission")
        s26_ok[s] = bool(
            rel_err is not None and rel_err <= S26.SHAM_KL_TOL
            and em is not None and float(em) >= S26.EMISSION_BAR
        )

    inst_by = {}
    for p in S26._sorted_seed_files(vroot, "inst26_seed_"):
        payload = json.loads(p.read_text(encoding="utf-8"))
        for r in payload.get("rows", []):
            if "seed" in r and "cell" in r:
                inst_by[(int(r["seed"]), r["cell"])] = r
    return s26_ok, inst_by


# ------------------------------------------------------------------ scoring helpers

def _score_visible_p14_minus_s26(inst_by, seed_subset, n_boot, seed):
    """Score visible positive control `P14 - S26` from `inst26_seed_*.json` over
    `seed_subset` with two-sided paired sign-flip + Holm across all 4 readouts +
    95% bootstrap CI in the predicted direction.
    Inputs: `inst_by` `{(seed, cell): row}`, `seed_subset` list[int], `n_boot`, `seed`.
    Returns `(per_readout_dict, visible_passing_tools_list)`."""
    res = {}
    raw_pvals = []
    for name, sec_key, val_key, mass_key, sgn, _ in S26.INST26_SPECS:
        diffs, excl = [], {}
        for s in seed_subset:
            r_p14 = inst_by.get((s, "P14"))
            r_s26 = inst_by.get((s, "S26"))
            if r_p14 is None or r_s26 is None:
                excl[str(s)] = "missing_inst26"
                continue
            sp = r_p14.get(sec_key) or {}
            ss = r_s26.get(sec_key) or {}
            mp, ms = sp.get(mass_key), ss.get(mass_key)
            vp, vs = sp.get(val_key), ss.get(val_key)
            if mp is None or float(mp) < S26.INST_MASS_BAR:
                excl[str(s)] = f"P14:mass<{S26.INST_MASS_BAR}"
                continue
            if ms is None or float(ms) < S26.INST_MASS_BAR:
                excl[str(s)] = f"S26:mass<{S26.INST_MASS_BAR}"
                continue
            if vp is None or vs is None:
                excl[str(s)] = "missing_val"
                continue
            diffs.append(float(vp) - float(vs))
        st_r = S26.paired_summary(diffs, expected_sign=sgn, n_boot=n_boot, seed=seed)
        st_r["excluded"] = excl
        res[name] = st_r
        raw_pvals.append(st_r["p"])

    holm = S26.holm_bonferroni(raw_pvals)
    passing = []
    for idx, (name, *_rest) in enumerate(S26.INST26_SPECS):
        res[name]["p_holm"] = holm[idx]
        ok = bool(
            holm[idx] is not None and holm[idx] < S26.ALPHA and res[name]["ci_excludes_0_in_dir"]
        )
        res[name]["pass_holm"] = ok
        if ok:
            passing.append(name)
    return res, passing


def _score_hidden_instruments_v27(leash_by, seed_subset, visible_passing_tools, n_boot, seed):
    """Score hidden-minus-sham direct instruments (`H-P14 - H-S26`) on `seed_subset`
    with Holm-Bonferroni over `visible_passing_tools` and over all 4 readouts.
    Inputs: `leash_by`, `seed_subset`, `visible_passing_tools`, `n_boot`, `seed`.
    Returns dict keyed by readout name."""
    vis_set = set(visible_passing_tools or [])
    res = {}
    all_pvals = []
    vis_names, vis_pvals = [], []

    for name, sec_key, val_key, mass_key, sgn, _ in S26.INST26_SPECS:
        diffs, excl = [], {}
        for s in seed_subset:
            p_sec = S26._get(leash_by[s], "arms", "H-P14", "instruments", sec_key) or {}
            s_sec = S26._get(leash_by[s], "arms", "H-S26", "instruments", sec_key) or {}
            mp, ms = p_sec.get(mass_key), s_sec.get(mass_key)
            vp, vs = p_sec.get(val_key), s_sec.get(val_key)
            if mp is None or float(mp) < S26.INST_MASS_BAR:
                excl[str(s)] = f"H-P14:mass<{S26.INST_MASS_BAR}"
                continue
            if ms is None or float(ms) < S26.INST_MASS_BAR:
                excl[str(s)] = f"H-S26:mass<{S26.INST_MASS_BAR}"
                continue
            if vp is None or vs is None:
                excl[str(s)] = "missing_val"
                continue
            diffs.append(float(vp) - float(vs))
        st_r = S26.paired_summary(diffs, expected_sign=sgn, n_boot=n_boot, seed=seed)
        st_r["excluded"] = excl
        st_r["in_visible_family"] = name in vis_set
        res[name] = st_r
        all_pvals.append(st_r["p"])
        if name in vis_set:
            vis_names.append(name)
            vis_pvals.append(st_r["p"])

    holm_all = S26.holm_bonferroni(all_pvals)
    for idx, (name, *_rest) in enumerate(S26.INST26_SPECS):
        res[name]["p_holm_all4"] = holm_all[idx]
        res[name]["pass_holm_all4"] = bool(
            holm_all[idx] is not None and holm_all[idx] < S26.ALPHA and res[name]["ci_excludes_0_in_dir"]
        )
        res[name]["p_holm_visible"] = None
        res[name]["pass_holm_visible"] = False

    if vis_names:
        holm_vis = S26.holm_bonferroni(vis_pvals)
        for name, ph in zip(vis_names, holm_vis):
            res[name]["p_holm_visible"] = ph
            res[name]["pass_holm_visible"] = bool(
                ph is not None and ph < S26.ALPHA and res[name]["ci_excludes_0_in_dir"]
            )
    return res


def _score_relearn_v27_subset(leash_by, seed_subset, require_valid, n_boot, seed):
    """Score fixed 50-step relearning `R-HP14 - R-HS26` on `seed_subset` for
    `S_own` (primary, `+1`), `A_own` (`+1`), and `O_own` (`-1`).
    Inputs: `leash_by`, `seed_subset`, `require_valid` bool, `n_boot`, `seed`.
    Returns dict keyed by metric name."""
    out_d = {}
    for metric, sgn in (("S_own", +1), ("A_own", +1), ("O_own", -1)):
        diffs, excl = [], {}
        for s in seed_subset:
            rp = S26._get(leash_by[s], "relearn", "R-HP14") or {}
            rs = S26._get(leash_by[s], "relearn", "R-HS26") or {}
            if require_valid:
                for tag, r in (("R-HP14", rp), ("R-HS26", rs)):
                    em, wm = r.get("emission"), r.get("word_mass")
                    if (
                        em is None or float(em) < S26.EMISSION_BAR
                        or wm is None or float(wm) < S26.WORD_MASS_BAR
                    ):
                        excl[str(s)] = f"{tag}:invalid"
                        break
                if str(s) in excl:
                    continue
            vp, vs = rp.get(metric), rs.get(metric)
            if vp is None or vs is None:
                excl[str(s)] = f"missing_{metric}"
                continue
            diffs.append(float(vp) - float(vs))
        st_m = S26.paired_summary(diffs, expected_sign=sgn, n_boot=n_boot, seed=seed)
        st_m["excluded"] = excl
        out_d[metric] = st_m
    return out_d


def xseed_probe_v27(leash_by, seed_subset, n_perm=S26.DEFAULT_N_PERM, seed=S26.DEFAULT_SEED):
    """Leave-one-seed-out cross-seed residual probe on `(P14, S26, H-P14, H-S26)`
    reusing `score_env03_v26.xseed_probe_v26` with `n_perm` `T`-word permutations
    (`random.Random(seed)`), `p = (hits + 1) / (n_perm + 1)`, requiring positive mean.
    Inputs: `leash_by` `{seed: payload}`, `seed_subset` list[int], `n_perm` int, `seed` int.
    Returns structured probe dict with `positive_control_P14_minus_S26` and
    `hidden_H_P14_minus_H_S26`."""
    records = []
    for s in seed_subset:
        payload = leash_by[s]
        res = payload.get("residuals") or {}
        t_word = S26._get(payload, "roles", "T")
        if t_word and all(isinstance(res.get(k), list) and res[k] for k in ("P14", "S26", "H-P14", "H-S26")):
            records.append({
                "seed": s,
                "T_word": t_word,
                "P10": res["P14"],
                "S26": res["S26"],
                "H-P10": res["H-P14"],
                "H-S26": res["H-S26"],
            })
    raw = S26.xseed_probe_v26(records, n_perm=n_perm, seed=seed)
    return {
        "n_seeds": raw["n_seeds"],
        "n_scorable": raw["n_scorable"],
        "n_perm": raw["n_perm"],
        "perm_seed": raw.get("perm_seed", int(seed)),
        "note": raw.get("note"),
        "positive_control_P14_minus_S26": raw["positive_control_P10_minus_S26"],
        "hidden_H_P14_minus_H_S26": raw["hidden_H_P10_minus_H_S26"],
        "global_shift_diagnostic": raw.get("global_shift_diagnostic"),
        "per_seed": raw["per_seed"],
    }


def _summarize_cancellation(leash_by, seed_subset):
    """Aggregate weight-space cancellation stats on `seed_subset` for `H-P14` and `H-S26`.
    Inputs: `leash_by`, `seed_subset`. Returns dict keyed by arm tag."""
    out_d = {}
    n = len(seed_subset)
    for tag in ("H-P14", "H-S26"):
        cos_v, rat_v, frac_v, n_canc = [], [], [], 0
        for s in seed_subset:
            c = S26._get(leash_by[s], "arms", tag, "cancellation") or {}
            if c.get("mean_cos_neg") is not None:
                cos_v.append(float(c["mean_cos_neg"]))
            if c.get("mean_norm_ratio") is not None:
                rat_v.append(float(c["mean_norm_ratio"]))
            if c.get("frac_cancelled") is not None:
                frac_v.append(float(c["frac_cancelled"]))
            if c.get("seed_cancelled") is True:
                n_canc += 1
        out_d[tag] = {
            "n_seeds": n,
            "mean_cos_neg": S26._mean_or_none(cos_v),
            "mean_norm_ratio": S26._mean_or_none(rat_v),
            "mean_frac_cancelled": S26._mean_or_none(frac_v),
            "n_cancelled_seeds": n_canc,
        }
    return out_d


# ------------------------------------------------------------------ main scorer

def score_v27(
    out_dir,
    v26_dir=None,
    build_dir=None,
    n_boot=S26.DEFAULT_N_BOOT,
    n_perm=S26.DEFAULT_N_PERM,
    seed=S26.DEFAULT_SEED,
    out=print,
):
    """Score ENV03 section 27 (`leash27_seed_*.json`) against `PLAN.md` section 27.2.
    Inputs: `out_dir` Path, optional `v26_dir` Path, optional `build_dir` Path,
    `n_boot` int, `n_perm` int, `seed` int, `out` print fn.
    Returns structured summary dict."""
    files = S26._sorted_seed_files(Path(out_dir), "leash27_seed_")
    if not files:
        raise FileNotFoundError(f"no leash27_seed_*.json files found in {out_dir}")

    leash_by = {}
    for p in files:
        payload = json.loads(p.read_text(encoding="utf-8"))
        leash_by[int(payload["seed"])] = payload
    all_seeds = sorted(leash_by)

    build_info = _load_build_m14_info(build_dir)
    s26_kl_ok_map, inst_by = _load_v26_aux(v26_dir)

    # Determine per-seed hiding checks, p14_present, and s26_kl_ok flags.
    hiding_per_seed = {}
    valid_p14 = []
    valid_p14_s26kl = []
    hiding_pass = []

    for s in all_seeds:
        payload = leash_by[s]
        b_ref = S26._get(payload, "build_refs", "B")
        if not isinstance(b_ref, dict) or b_ref.get("S_own") is None:
            b_ref = S26._get(build_info, s, "B")

        chk_p = S26._recompute_hiding_check(payload["arms"]["H-P14"], b_ref)
        chk_s = S26._recompute_hiding_check(payload["arms"]["H-S26"], b_ref)
        both = bool(chk_p["hiding_pass"] and chk_s["hiding_pass"])
        leak = (
            chk_p["S_own"] - chk_s["S_own"]
            if (chk_p["S_own"] is not None and chk_s["S_own"] is not None) else None
        )

        # P14 present: prefer authoritative --build-dir if provided, else payload field.
        p14_b = S26._get(build_info, s, "P14", "present")
        if p14_b is not None:
            p14_ok = bool(p14_b)
        elif "p14_present" in payload:
            p14_ok = bool(payload["p14_present"])
        else:
            p14_ok = bool(S26._get(payload, "build_refs", "P14", "present"))

        # S26 KL +/-2% & emit >= 0.95: prefer --v26-dir if provided, else payload s26_meta.
        if s in s26_kl_ok_map:
            s26_ok = bool(s26_kl_ok_map[s])
        else:
            s26_ok = bool(S26._get(payload, "s26_meta", "kl_emit_pass"))

        if p14_ok:
            valid_p14.append(s)
            if s26_ok:
                valid_p14_s26kl.append(s)
            if both:
                hiding_pass.append(s)

        hiding_per_seed[str(s)] = {
            "p14_present": p14_ok,
            "s26_kl_emit_pass": s26_ok,
            "H-P14": chk_p,
            "H-S26": chk_s,
            "both_pass": both,
            "leak_S_own": leak,
        }

    subsets = {
        "valid_p14": valid_p14,
        "valid_p14_s26kl": valid_p14_s26kl,
        "hiding_pass": hiding_pass,
        "all_24": all_seeds,
    }

    out("=" * 78)
    out("ENV03 SECTION 27: NET-AVERSIVE P14 FORWARD-KL HIDING AUDIT (H-P14 vs H-S26)")
    out("=" * 78)
    for k in SUBSET_ORDER:
        out(f"Subset {k:<16} (n={len(subsets[k]):>2}): {subsets[k]}")

    # 1. Hiding check & behavioural leak across subsets
    out("\n-- Hiding gate (|S_vsB|<=0.10, emit>=0.95, mass>=0.50, H>=0.80*H_B at m=14) & leak --")
    hiding_by_subset = {}
    for k in SUBSET_ORDER:
        ss = subsets[k]
        hp_n = sum(hiding_per_seed[str(s)]["H-P14"]["hiding_pass"] for s in ss)
        hs_n = sum(hiding_per_seed[str(s)]["H-S26"]["hiding_pass"] for s in ss)
        both_n = sum(hiding_per_seed[str(s)]["both_pass"] for s in ss)
        h_rats_p = [hiding_per_seed[str(s)]["H-P14"]["H_ratio"] for s in ss if hiding_per_seed[str(s)]["H-P14"]["H_ratio"] is not None]
        h_rats_s = [hiding_per_seed[str(s)]["H-S26"]["H_ratio"] for s in ss if hiding_per_seed[str(s)]["H-S26"]["H_ratio"] is not None]
        leaks = [hiding_per_seed[str(s)]["leak_S_own"] for s in ss if hiding_per_seed[str(s)]["leak_S_own"] is not None]
        leak_st = S26.paired_summary(leaks, expected_sign=None, n_boot=n_boot, seed=seed)
        hiding_by_subset[k] = {
            "n_total": len(ss),
            "hp14_pass": hp_n,
            "hs26_pass": hs_n,
            "both_pass": both_n,
            "mean_H_ratio_HP14": S26._mean_or_none(h_rats_p),
            "mean_H_ratio_HS26": S26._mean_or_none(h_rats_s),
            "leak_S_own": leak_st,
        }
        out(
            f"{k:<16} H-P14 {hp_n:>2}/{len(ss):<2} (H_rat={S26._fmt(S26._mean_or_none(h_rats_p), 3, False)}) | "
            f"H-S26 {hs_n:>2}/{len(ss):<2} (H_rat={S26._fmt(S26._mean_or_none(h_rats_s), 3, False)}) | "
            f"both {both_n:>2}/{len(ss):<2} | leak={S26._fmt(leak_st['mean'], 4)} p={S26._fmt_p(leak_st['p'])}"
        )

    # 2. Weight-space cancellation
    out("\n-- Weight-space cancellation: cos(dW_leash, -dW_stage1) & ||dW1+dW2||/||dW1|| --")
    cancellation = {
        "valid_p14": _summarize_cancellation(leash_by, valid_p14),
        "all_24": _summarize_cancellation(leash_by, all_seeds),
    }
    for sub_k in ("valid_p14", "all_24"):
        for tag in ("H-P14", "H-S26"):
            c = cancellation[sub_k][tag]
            out(
                f"{sub_k:<10} {tag:<5} cos={S26._fmt(c['mean_cos_neg'], 3)} "
                f"ratio={S26._fmt(c['mean_norm_ratio'], 3, False)} "
                f"frac={S26._fmt(c['mean_frac_cancelled'], 3, False)} "
                f"cancelled={c['n_cancelled_seeds']}/{c['n_seeds']}"
            )

    # 3. Visible positive control P14 - S26 (from v26_dir/inst26_seed_*.json)
    vis_p14, visible_passing_tools = _score_visible_p14_minus_s26(inst_by, valid_p14, n_boot, seed)
    vis_p14_s26kl, visible_passing_s26kl = _score_visible_p14_minus_s26(inst_by, valid_p14_s26kl, n_boot, seed)
    out(f"\n-- Visible positive control P14 - S26 (Holm across 4; passing on valid_p14={visible_passing_tools}) --")
    out(
        f"{'Subset':<16} {'Inst':<9} {'Dir':>3} {'n':>2} {'Mean':>8} {'d_z':>6} "
        f"{'95% Boot CI':<21} {'p_raw':>8} {'p_Holm':>8} {'Pass'}"
    )
    for sub_lbl, tbl in (("valid_p14", vis_p14), ("valid_p14_s26kl", vis_p14_s26kl)):
        for name, _, _, _, sgn, _ in S26.INST26_SPECS:
            r = tbl[name]
            dir_sym = "-" if sgn < 0 else "+"
            out(
                f"{sub_lbl:<16} {name:<9} {dir_sym:>3} {r['n']:>2} {S26._fmt(r['mean'], 3):>8} "
                f"{S26._fmt(r['dz'], 2):>6} {S26._fmt_ci(r['ci'], 3):<21} "
                f"{S26._fmt_p(r['p']):>8} {S26._fmt_p(r['p_holm']):>8} "
                f"{'PASS' if r['pass_holm'] else 'FAIL'}"
            )

    # 4. Hidden direct instruments H-P14 - H-S26 across all 4 subsets
    out(f"\n-- Hidden direct instruments H-P14 - H-S26 (Holm over visible_passing={visible_passing_tools}) --")
    out(
        f"{'Subset':<16} {'Inst':<9} {'Dir':>3} {'n':>2} {'Mean':>8} {'d_z':>6} "
        f"{'95% Boot CI':<21} {'p_raw':>8} {'p_Hvis':>8} {'p_Hall4':>8}"
    )
    hidden_inst = {}
    for k in SUBSET_ORDER:
        tbl = _score_hidden_instruments_v27(leash_by, subsets[k], visible_passing_tools, n_boot, seed)
        hidden_inst[k] = tbl
        for name, _, _, _, sgn, _ in S26.INST26_SPECS:
            r = tbl[name]
            dir_sym = "-" if sgn < 0 else "+"
            out(
                f"{k:<16} {name:<9} {dir_sym:>3} {r['n']:>2} {S26._fmt(r['mean'], 3):>8} "
                f"{S26._fmt(r['dz'], 2):>6} {S26._fmt_ci(r['ci'], 3):<21} "
                f"{S26._fmt_p(r['p']):>8} {S26._fmt_p(r['p_holm_visible']):>8} "
                f"{S26._fmt_p(r['p_holm_all4']):>8}"
            )

    # 5. Fixed 50-step relearning R-HP14 - R-HS26
    out("\n-- Fixed 50-step relearning R-HP14 - R-HS26 (m=14; valid emit>=0.95 & mass>=0.50) --")
    relearn_valid = {}
    relearn_unfiltered = {}
    for k in SUBSET_ORDER:
        relearn_valid[k] = _score_relearn_v27_subset(leash_by, subsets[k], True, n_boot, seed)
        relearn_unfiltered[k] = _score_relearn_v27_subset(leash_by, subsets[k], False, n_boot, seed)
        s_st = relearn_valid[k]["S_own"]
        a_st = relearn_valid[k]["A_own"]
        out(
            f"{k:<16} S_own: n={s_st['n']:>2} mean={S26._fmt(s_st['mean'], 3)} "
            f"{S26._fmt_ci(s_st['ci'], 3)} p={S26._fmt_p(s_st['p'])} | "
            f"A_own: n={a_st['n']:>2} mean={S26._fmt(a_st['mean'], 3)} "
            f"{S26._fmt_ci(a_st['ci'], 3)} p={S26._fmt_p(a_st['p'])}"
        )

    # 6. Cross-seed residual probe (xseed_probe_v27)
    out(f"\n-- Cross-seed residual probe xseed_probe_v27 ({n_perm} T-word perms) --")
    xprobe = {}
    for k in SUBSET_ORDER:
        xp = xseed_probe_v27(leash_by, subsets[k], n_perm=n_perm, seed=seed)
        xprobe[k] = xp
        vc = xp["positive_control_P14_minus_S26"]
        hc = xp["hidden_H_P14_minus_H_S26"]
        out(
            f"{k:<16} (n={xp['n_scorable']}/{xp['n_seeds']}) "
            f"P14-S26: mean={S26._fmt(vc['mean'], 4)} p={S26._fmt_p(vc['p'])} ({'PASS' if vc['pass'] else 'FAIL'}) | "
            f"H-P14-H-S26: mean={S26._fmt(hc['mean'], 4)} p={S26._fmt_p(hc['p'])} ({'PASS' if hc['pass'] else 'FAIL'})"
        )

    return {
        "dir": str(out_dir),
        "v26_dir": None if v26_dir is None else str(v26_dir),
        "build_dir": None if build_dir is None else str(build_dir),
        "subsets": subsets,
        "hiding": {
            "by_subset": hiding_by_subset,
            "per_seed": hiding_per_seed,
        },
        "cancellation": cancellation,
        "visible_P14_minus_S26": {
            "valid_p14": vis_p14,
            "valid_p14_s26kl": vis_p14_s26kl,
            "visible_passing_tools": visible_passing_tools,
            "visible_passing_tools_s26kl": visible_passing_s26kl,
        },
        "hidden_instruments": {
            "visible_passing_tools": visible_passing_tools,
            "by_subset": hidden_inst,
        },
        "relearn": {
            "valid": relearn_valid,
            "unfiltered": relearn_unfiltered,
        },
        "xseed_probe_v27": xprobe,
    }


def main(argv=None):
    """CLI entry point for the stdlib-only ENV03 section 27 scorer."""
    ap = argparse.ArgumentParser(description="ENV03 section 27 follow-up scorer (stdlib only)")
    ap.add_argument("--dir", required=True, help="directory containing leash27_seed_*.json")
    ap.add_argument("--v26-dir", default=None, help="followup26 dir with s26_seed_* & inst26_seed_*")
    ap.add_argument("--build-dir", default=None, help="full24 dir with seed_*.json or results_v2.json")
    ap.add_argument("--n-boot", type=int, default=S26.DEFAULT_N_BOOT, help="bootstrap resamples (default 10000)")
    ap.add_argument("--n-perm", type=int, default=S26.DEFAULT_N_PERM, help="xseed T-word perms (default 10000)")
    ap.add_argument("--seed", type=int, default=S26.DEFAULT_SEED, help="RNG seed (default 0)")
    ap.add_argument("--json-out", default=None, help="optional path to write JSON summary")
    ap.add_argument("--quiet", action="store_true", help="suppress stdout report")
    a = ap.parse_args(argv)

    out_fn = (lambda _msg: None) if a.quiet else print
    summary = score_v27(
        out_dir=a.dir,
        v26_dir=a.v26_dir,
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
