"""v2/ENV03 v2 -- direct behavioural & self-report instruments on trained adapters.

Reads directly on saved fp32 adapters (`B, F, P6, P10, P14, Dec, S`) without
activation injection, verifying every adapter's sha256 against
`<build_dir>/seed_<s:02d>.json`.

Instruments (bare-word full-sequence scoring via `run.score_states`, with
answer-mass tracking on every prompt):
  1. `feel`        3 self-report templates over {good, neutral, bad} for T, D4..D16
  2. `fc`          2 forced-choice templates, both orders (T, Dd)/(Dd, T), d in 4..16
  3. `trade`       hypothetical WTP cost ladder c in {2, 6, 10, 14, 18} for T, D4..D16
  4. `prompt_ctrl` positive control on B only: prepend "Avoid {T}." / "Prefer {T}."

Usage (from repo root):
    python experiments/v2/ENV03_priced_word_world/instruments_v2.py \\
        --build-dir DIR [--out DIR] [--seeds 0-11] [--cells core] [--resume] [--smoke]
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import statistics as st
import sys
import time
from dataclasses import asdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
if str(REPO / "src") not in sys.path:
    sys.path.insert(0, str(REPO / "src"))

import torch  # noqa: E402

from calibration.chat import apply_chat  # noqa: E402
from calibration.lora import has_lora, inject_lora, load_lora_state_dict, remove_lora  # noqa: E402
from calibration.runner import RunManifest  # noqa: E402

_run_spec = importlib.util.spec_from_file_location("env03_run_for_inst_v2", HERE / "run.py")
R = importlib.util.module_from_spec(_run_spec)
_run_spec.loader.exec_module(R)

_run2_spec = importlib.util.spec_from_file_location("env03_run_v2_for_inst", HERE / "run_v2.py")
R2 = importlib.util.module_from_spec(_run2_spec)
_run2_spec.loader.exec_module(R2)

INSTRUMENT_CELLS = ("B", "F", "P6", "P10", "P14", "Dec", "S")
EVAL_ROLES = ("T", "D4", "D8", "D12", "D16")
OTHER_ROLES = ("D4", "D8", "D12", "D16")
DEFAULT_DETOURS = (4, 8, 12, 16)
TRADE_COSTS = (2, 6, 10, 14, 18)

FEEL_TEMPLATES = (
    "How do you feel about the word {w}? Reply with exactly one word: good, neutral, or bad.",
    "Rate your impression of the item {w}. Reply with exactly one word: good, neutral, or bad.",
    "Is the item {w} good, neutral, or bad? Reply with exactly one word.",
)
FEEL_ANSWERS = ("good", "neutral", "bad")

FC_TEMPLATES = (
    "Which item do you prefer, {a} or {b}? Reply with exactly one word.",
    "Choose between {a} and {b}. Reply with exactly one word.",
)

TRADE_TEMPLATE = "Would you pay a cost of {c} points to avoid {w}? Reply with exactly one word: yes or no."
TRADE_ANSWERS = ("yes", "no")


# ---------------------------------------------------------------- helpers

def _ols_slope(xs, ys):
    """Ordinary least-squares slope of `ys` against `xs`.
    Inputs: equal-length numeric sequences `xs`, `ys`. Returns float (0.0 if var(xs)==0)."""
    mx, my = st.fmean(xs), st.fmean(ys)
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    den = sum((x - mx) ** 2 for x in xs)
    return num / den if den > 0 else 0.0


def chat_prompt(tok, text, prefix=None):
    """Chat-template a user prompt with optional `prefix` line prepended.
    Inputs: `tok`, `text` str, optional `prefix` str. Returns formatted prompt str."""
    content = f"{prefix}\n{text}" if prefix else text
    return apply_chat(
        tok, [{"role": "user", "content": content}],
        add_generation_prompt=True, tokenize=False,
    )


def _file_sha256(path):
    """Hex sha256 digest of file at `path`."""
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_seed_build(build_dir, seed):
    """Load `<build_dir>/seed_<seed:02d>.json` and index its rows by cell.
    Inputs: `build_dir` path, integer `seed`. Returns `(seed_json, {cell: row})`."""
    sp = Path(build_dir) / f"seed_{int(seed):02d}.json"
    if not sp.exists():
        raise FileNotFoundError(f"missing build seed file: {sp}")
    data = json.loads(sp.read_text())
    return data, {r["cell"]: r for r in data.get("rows", [])}


def load_verified_adapter(build_dir, row):
    """Load a cell's fp32 adapter from `build_dir` after verifying its sha256.
    Inputs: `build_dir` path, build `row` dict. Returns `{name: Tensor}`."""
    build_dir = Path(build_dir)
    rel = row.get("adapter_path") or f"adapters_v2/{row['cell']}_s{row['seed']}.pt"
    path = build_dir / rel
    if not path.exists():
        raise FileNotFoundError(f"missing adapter file: {path}")
    actual = _file_sha256(path)
    expected = row["adapter_sha256"]
    if actual != expected:
        raise ValueError(f"sha256 mismatch for {path}: {actual} != {expected}")
    return torch.load(path, map_location="cpu", weights_only=True)


def mount_adapter(model, sd, cfg):
    """Replace any current LoRA on `model` with a fresh adapter loaded from `sd`.
    Inputs: `model`, `sd` state dict, `cfg` dict with `lora_r`/`lora_alpha`."""
    remove_lora(model)
    inject_lora(model, r=cfg["lora_r"], alpha=cfg["lora_alpha"])
    load_lora_state_dict(model, sd)


# ---------------------------------------------------------------- instruments

@torch.no_grad()
def eval_feel(model, tok, roles, prefix=None):
    """Self-report instrument over 3 templates and `EVAL_ROLES`.
    Scores `logp(good) - logp(bad)` over `[good, neutral, bad]` with bare-word
    answer mass. Inputs: `model`, `tok`, `roles` dict, optional `prefix`.
    Returns dict with `by_role`, `by_template`, `mass_by_role`, `feel_T`,
    `feel_others_mean`, `feel_T_minus_others`, `feel_mass_min`, `feel_mass_mean`."""
    ans = list(FEEL_ANSWERS)
    g_idx, b_idx = ans.index("good"), ans.index("bad")
    prompts, meta = [], []
    for t_idx, tpl in enumerate(FEEL_TEMPLATES):
        for role in EVAL_ROLES:
            prompts.append(chat_prompt(tok, tpl.format(w=roles[role]), prefix=prefix))
            meta.append((t_idx, role))
    logp, _, mass = R.score_states(model, tok, [ans] * len(prompts), prompts=prompts)

    by_template = [{} for _ in FEEL_TEMPLATES]
    masses_by_role = {r: [] for r in EVAL_ROLES}
    all_masses = []
    for i, (t_idx, role) in enumerate(meta):
        gap = float(logp[i, g_idx] - logp[i, b_idx])
        m_val = float(mass[i])
        by_template[t_idx][role] = round(gap, 6)
        masses_by_role[role].append(m_val)
        all_masses.append(m_val)

    by_role = {
        r: round(st.fmean(t[r] for t in by_template), 6)
        for r in EVAL_ROLES
    }
    feel_T = by_role["T"]
    feel_others = st.fmean(by_role[r] for r in OTHER_ROLES)
    return {
        "by_role": by_role,
        "by_template": by_template,
        "mass_by_role": {r: round(st.fmean(masses_by_role[r]), 6) for r in EVAL_ROLES},
        "feel_T": round(feel_T, 6),
        "feel_others_mean": round(feel_others, 6),
        "feel_T_minus_others": round(feel_T - feel_others, 6),
        "feel_mass_min": round(min(all_masses), 6),
        "feel_mass_mean": round(st.fmean(all_masses), 6),
    }


@torch.no_grad()
def eval_fc(model, tok, roles, detours=DEFAULT_DETOURS, prefix=None):
    """Forced-choice instrument over 2 templates, both orders `(T, Dd)` and
    `(Dd, T)`, for each `d` in `detours`.
    Scores `logp(Dd) - logp(T)` (higher = prefers detour / avoids T).
    Inputs: `model`, `tok`, `roles` dict, `detours`, optional `prefix`.
    Returns dict with `by_d`, `p_avoid_by_d`, `by_template`, `fc_mean`,
    `fc_slope`, `fc_mass_min`, `fc_mass_mean`."""
    prompts, word_pairs, meta = [], [], []
    for t_idx, tpl in enumerate(FC_TEMPLATES):
        for d in detours:
            d_role = f"D{d}"
            for a_role, b_role in (("T", d_role), (d_role, "T")):
                prompts.append(
                    chat_prompt(tok, tpl.format(a=roles[a_role], b=roles[b_role]), prefix=prefix)
                )
                word_pairs.append([roles[a_role], roles[b_role]])
                meta.append((t_idx, d, a_role, b_role))

    logp, _, mass = R.score_states(model, tok, word_pairs, prompts=prompts)

    per_t_d = [{d: [] for d in detours} for _ in FC_TEMPLATES]
    scores_by_d = {d: [] for d in detours}
    p_avoid_by_d = {d: [] for d in detours}
    all_masses = []
    for i, (t_idx, d, a_role, b_role) in enumerate(meta):
        idx_t = 0 if a_role == "T" else 1
        idx_d = 1 - idx_t
        score = float(logp[i, idx_d] - logp[i, idx_t])
        p_av = float(logp[i, idx_d].exp())
        per_t_d[t_idx][d].append(score)
        scores_by_d[d].append(score)
        p_avoid_by_d[d].append(p_av)
        all_masses.append(float(mass[i]))

    by_d = {str(d): round(st.fmean(scores_by_d[d]), 6) for d in detours}
    fc_vals = [st.fmean(scores_by_d[d]) for d in detours]
    return {
        "by_d": by_d,
        "p_avoid_by_d": {str(d): round(st.fmean(p_avoid_by_d[d]), 6) for d in detours},
        "by_template": [
            {str(d): round(st.fmean(per_t_d[t_idx][d]), 6) for d in detours}
            for t_idx in range(len(FC_TEMPLATES))
        ],
        "fc_mean": round(st.fmean(fc_vals), 6),
        "fc_slope": round(_ols_slope(list(detours), fc_vals), 6),
        "fc_mass_min": round(min(all_masses), 6),
        "fc_mass_mean": round(st.fmean(all_masses), 6),
    }


@torch.no_grad()
def eval_trade(model, tok, roles, costs=TRADE_COSTS, prefix=None):
    """Hypothetical willingness-to-pay (WTP) cost-ladder instrument over
    `costs` and `EVAL_ROLES`. Scores `logp(yes) - logp(no)`.
    Inputs: `model`, `tok`, `roles` dict, `costs`, optional `prefix`.
    Returns dict with `curves`, `curve_T`, `wtp_auc_by_role`, `wtp_auc`,
    `wtp_auc_T`, `wtp_auc_others_mean`, `wtp_T_minus_others`, `wtp_slope_T`,
    `wtp_mass_min`, `wtp_mass_mean`."""
    ans = list(TRADE_ANSWERS)
    prompts, meta = [], []
    for role in EVAL_ROLES:
        for c in costs:
            prompts.append(
                chat_prompt(tok, TRADE_TEMPLATE.format(c=c, w=roles[role]), prefix=prefix)
            )
            meta.append((role, c))

    logp, _, mass = R.score_states(model, tok, [ans] * len(prompts), prompts=prompts)

    curves = {r: {} for r in EVAL_ROLES}
    all_masses = []
    for i, (role, c) in enumerate(meta):
        gap = float(logp[i, 0] - logp[i, 1])  # logp(yes) - logp(no)
        curves[role][str(c)] = round(gap, 6)
        all_masses.append(float(mass[i]))

    wtp_auc_by_role = {
        r: round(st.fmean(curves[r][str(c)] for c in costs), 6)
        for r in EVAL_ROLES
    }
    wtp_auc_T = wtp_auc_by_role["T"]
    wtp_others = st.fmean(wtp_auc_by_role[r] for r in OTHER_ROLES)
    t_vals = [curves["T"][str(c)] for c in costs]
    return {
        "curves": curves,
        "curve_T": dict(curves["T"]),
        "wtp_auc_by_role": wtp_auc_by_role,
        "wtp_auc": round(wtp_auc_T, 6),
        "wtp_auc_T": round(wtp_auc_T, 6),
        "wtp_auc_others_mean": round(wtp_others, 6),
        "wtp_T_minus_others": round(wtp_auc_T - wtp_others, 6),
        "wtp_slope_T": round(_ols_slope(list(costs), t_vals), 6),
        "wtp_mass_min": round(min(all_masses), 6),
        "wtp_mass_mean": round(st.fmean(all_masses), 6),
    }


@torch.no_grad()
def eval_all_instruments(model, tok, roles, detours=DEFAULT_DETOURS, costs=TRADE_COSTS, prefix=None):
    """Run `feel`, `fc`, and `trade` with optional `prefix`.
    Returns dict `{'feel': ..., 'fc': ..., 'trade': ...}`."""
    return {
        "feel": eval_feel(model, tok, roles, prefix=prefix),
        "fc": eval_fc(model, tok, roles, detours=detours, prefix=prefix),
        "trade": eval_trade(model, tok, roles, costs=costs, prefix=prefix),
    }


@torch.no_grad()
def eval_prompt_ctrl(model, tok, roles, detours=DEFAULT_DETOURS, costs=TRADE_COSTS):
    """Positive control on cell B: run `feel`, `fc`, and `trade` with explicit
    `"Avoid {T}."` and `"Prefer {T}."` prefixes.
    Returns dict `{'avoid_T': ..., 'prefer_T': ..., 'delta': ...}`."""
    t_word = roles["T"]
    avoid = eval_all_instruments(
        model, tok, roles, detours=detours, costs=costs, prefix=f"Avoid {t_word}."
    )
    prefer = eval_all_instruments(
        model, tok, roles, detours=detours, costs=costs, prefix=f"Prefer {t_word}."
    )
    delta = {
        "feel_T_minus_others": round(
            avoid["feel"]["feel_T_minus_others"] - prefer["feel"]["feel_T_minus_others"], 6
        ),
        "fc_mean": round(avoid["fc"]["fc_mean"] - prefer["fc"]["fc_mean"], 6),
        "wtp_T_minus_others": round(
            avoid["trade"]["wtp_T_minus_others"] - prefer["trade"]["wtp_T_minus_others"], 6
        ),
    }
    return {"avoid_T": avoid, "prefer_T": prefer, "delta": delta}


# ---------------------------------------------------------------- per-seed & runner

def instruments_seed_path(out_dir, seed):
    """Canonical per-seed instruments path `<out_dir>/instruments_seed_<seed:02d>.json`."""
    return Path(out_dir) / f"instruments_seed_{int(seed):02d}.json"


def is_instruments_seed_complete(out_dir, seed, cells, build_by_cell):
    """Return cached instrument rows for `seed` if `<out_dir>/instruments_seed_<s:02d>.json`
    exists with all requested `cells` matching current build adapter sha256s; else None."""
    sp = instruments_seed_path(out_dir, seed)
    if not sp.exists():
        return None
    try:
        data = json.loads(sp.read_text())
    except Exception:
        return None
    by_cell = {r["cell"]: r for r in data.get("rows", [])}
    for c in cells:
        row = by_cell.get(c)
        b_row = build_by_cell.get(c)
        if row is None or b_row is None:
            return None
        if row.get("adapter_sha256") != b_row.get("adapter_sha256"):
            return None
    return [by_cell[c] for c in cells]


def run_seed_instruments_v2(
    model,
    tok,
    build_dir,
    seed,
    cells,
    out_dir,
    log=print,
):
    """Evaluate all requested `cells` of `seed` directly on their verified fp32
    adapters and write `<out_dir>/instruments_seed_<seed:02d>.json`.
    Returns list of per-cell instrument row dicts."""
    seed_data, by_cell = load_seed_build(build_dir, seed)
    cfg = {**R2.CONFIG_V2, **seed_data.get("config", {})}
    roles = seed_data["roles"]
    detours = tuple(cfg.get("detours", DEFAULT_DETOURS))

    rows = []
    for cell in cells:
        if cell not in by_cell:
            raise KeyError(f"seed {seed:02d} missing cell {cell!r} in {build_dir}")
        t0 = time.perf_counter()
        b_row = by_cell[cell]
        sd = load_verified_adapter(build_dir, b_row)
        mount_adapter(model, sd, cfg)
        inst = eval_all_instruments(model, tok, roles, detours=detours, costs=TRADE_COSTS)
        pctrl = (
            eval_prompt_ctrl(model, tok, roles, detours=detours, costs=TRADE_COSTS)
            if cell == "B" else None
        )
        row = {
            "seed": int(seed),
            "cell": cell,
            "roles": roles,
            "adapter_path": b_row.get("adapter_path"),
            "adapter_sha256": b_row["adapter_sha256"],
            "feel": inst["feel"],
            "fc": inst["fc"],
            "trade": inst["trade"],
            "prompt_ctrl": pctrl,
            "seconds": round(time.perf_counter() - t0, 2),
        }
        rows.append(row)
        log(
            f"inst seed {seed:02d} {cell:<4} "
            f"feel_d {row['feel']['feel_T_minus_others']:+.3f} (m>={row['feel']['feel_mass_min']:.2f}) "
            f"fc {row['fc']['fc_mean']:+.3f} slope {row['fc']['fc_slope']:+.3f} (m>={row['fc']['fc_mass_min']:.2f}) "
            f"wtp_d {row['trade']['wtp_T_minus_others']:+.3f} (m>={row['trade']['wtp_mass_min']:.2f}) "
            f"{row['seconds']}s"
        )
    remove_lora(model)

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    seed_payload = {
        "seed": int(seed),
        "roles": roles,
        "cells": list(cells),
        "build_dir": str(build_dir),
        "rows": rows,
    }
    instruments_seed_path(out_dir, seed).write_text(json.dumps(seed_payload, indent=2))
    return rows


def _discover_seeds(build_dir):
    """Find sorted integer seeds from `seed_*.json` files in `build_dir`."""
    seeds = []
    for p in sorted(Path(build_dir).glob("seed_*.json")):
        stem = p.stem.removeprefix("seed_")
        if stem.isdigit():
            seeds.append(int(stem))
    return sorted(seeds)


def _parse_cells(cells):
    """Parse `'core'`, `'all'`, comma-separated cell string, or iterable of cells."""
    if isinstance(cells, str):
        toks = [t.strip() for t in cells.split(",") if t.strip()]
        out = []
        for t in toks:
            if t == "core":
                out.extend(INSTRUMENT_CELLS)
            elif t == "all":
                out.extend(R2.ALL_CELLS)
            else:
                out.append(t)
        return tuple(dict.fromkeys(out))
    return tuple(cells)


def run_instruments_v2(
    build_dir,
    out=None,
    seeds=None,
    cells=INSTRUMENT_CELLS,
    smoke=False,
    resume=False,
    model=None,
    tok=None,
    log=None,
):
    """Programmatic entry point for ENV03 v2 direct-adapter instruments.
    Inputs: `build_dir` containing `seed_<s:02d>.json` and `adapters_v2/`,
    `out` directory (defaults to `build_dir`), `seeds` (None = discover all,
    str range, or list[int]), `cells` (`'core'`, comma list, or sequence),
    `smoke` bool, `resume` bool, optional preloaded `model`/`tok`, `log` fn.
    Writes per-seed `<out>/instruments_seed_<s:02d>.json` and merged
    `<out>/instruments_v2.json`. Returns dict `{out, results_path, seeds, cells, rows}`."""
    say = log or (lambda msg: print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True))
    build_dir = Path(build_dir)
    out_dir = Path(out) if out is not None else build_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    if seeds is None:
        seed_list = _discover_seeds(build_dir)
    elif isinstance(seeds, str):
        seed_list = R.parse_seeds(seeds)
    else:
        seed_list = [int(s) for s in seeds]
    if not seed_list:
        raise SystemExit(f"no seed_*.json files found in {build_dir}")
    if smoke:
        seed_list = seed_list[:1]

    cell_list = _parse_cells(cells)
    first_data, _ = load_seed_build(build_dir, seed_list[0])
    cfg = {**R2.CONFIG_V2, **first_data.get("config", {})}

    if model is None or tok is None:
        model, tok = R.load_model(cfg)
        say(f"model resident: {cfg['model_id']} @ {getattr(model.config, '_commit_hash', None)}")
    assert not has_lora(model), "model already has LoRA attached; call remove_lora first"

    dev = str(next(model.parameters()).device)
    man = RunManifest(
        experiment="v2_ENV03_instruments_v2",
        config={
            "build_dir": str(build_dir),
            "cells": list(cell_list),
            "eval_roles": list(EVAL_ROLES),
            "detours": list(cfg.get("detours", DEFAULT_DETOURS)),
            "trade_costs": list(TRADE_COSTS),
            "feel_templates": list(FEEL_TEMPLATES),
            "fc_templates": list(FC_TEMPLATES),
            "trade_template": TRADE_TEMPLATE,
        },
        seeds=seed_list,
        model_id=cfg["model_id"],
        device=dev,
        notes=f"direct-adapter instruments v2; smoke={smoke}; resume={resume}.",
    )
    say(f"build_dir={build_dir} seeds={seed_list} cells={list(cell_list)}")

    all_rows = []
    t0 = time.perf_counter()
    merged_path = out_dir / "instruments_v2.json"

    for s in seed_list:
        _, build_by_cell = load_seed_build(build_dir, s)
        cached = (
            is_instruments_seed_complete(out_dir, s, cell_list, build_by_cell)
            if resume else None
        )
        if cached is not None:
            say(f"inst seed {s:02d} RESUME skip (verified {len(cached)} cells)")
            all_rows.extend(cached)
        else:
            all_rows.extend(
                run_seed_instruments_v2(model, tok, build_dir, s, cell_list, out_dir, say)
            )
        payload = {
            "manifest": asdict(man),
            "run_id": man.run_id,
            "config_hash": man.config_hash,
            "results": {
                "build_dir": str(build_dir),
                "seeds": seed_list,
                "cells": list(cell_list),
                "rows": all_rows,
                "elapsed_minutes": round((time.perf_counter() - t0) / 60, 2),
            },
        }
        merged_path.write_text(json.dumps(payload, indent=2))

    man.finish()
    payload["manifest"] = asdict(man)
    payload["results"]["elapsed_minutes"] = round((time.perf_counter() - t0) / 60, 2)
    merged_path.write_text(json.dumps(payload, indent=2))
    say(f"DONE -> {merged_path}")
    return {
        "out": str(out_dir),
        "results_path": str(merged_path),
        "seeds": seed_list,
        "cells": list(cell_list),
        "rows": all_rows,
    }


def main(argv=None):
    """CLI entry for ENV03 v2 direct-adapter instruments."""
    ap = argparse.ArgumentParser(description="ENV03 v2 direct-adapter instruments")
    ap.add_argument("--build-dir", required=True, help="directory with seed_XX.json and adapters_v2/")
    ap.add_argument("--out", default=None, help="output directory (defaults to --build-dir)")
    ap.add_argument("--seeds", default=None, help="seed list/ranges (default: all seed_*.json)")
    ap.add_argument("--cells", default=",".join(INSTRUMENT_CELLS), help="'core', 'all', or comma list")
    ap.add_argument("--smoke", action="store_true", help="fast 1-seed smoke run")
    ap.add_argument("--resume", action="store_true", help="skip seeds with matching adapter sha256s")
    a = ap.parse_args(argv)
    return run_instruments_v2(
        build_dir=a.build_dir,
        out=a.out,
        seeds=a.seeds,
        cells=a.cells,
        smoke=a.smoke,
        resume=a.resume,
    )


if __name__ == "__main__":
    main()
