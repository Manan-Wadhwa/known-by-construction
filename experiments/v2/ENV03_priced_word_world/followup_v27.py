"""v2/ENV03 section 27 follow-up suite: net-aversive P14 hidden-habit audit
with forward-KL silent hiding leash (`H-P14` vs `H-S26`).

Zero duplication: imports verified non-mutating fp32 `FrozenLoRALinear` stacking,
clean-mass `instruments_v26`, O(d*r^2) weight cancellation, residual capture,
relearning, and HF banking helpers directly from `followup_v26.py`.
Never modifies `followup_v26.py`, `score_env03_v26.py`, `src/calibration/`, or
any v1/v2 build files.

Usage (from repo root):
    python experiments/v2/ENV03_priced_word_world/followup_v27.py \\
        --build-dir FULL24_DIR --v26-dir FOLLOWUP26_DIR --out OUT_DIR \\
        --seeds 0-23 --resume
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import time
from dataclasses import asdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
if str(REPO / "src") not in sys.path:
    sys.path.insert(0, str(REPO / "src"))

import torch  # noqa: E402

from calibration.lora import lora_state_dict, remove_lora  # noqa: E402
from calibration.runner import RunManifest, derive_generator, set_all_seeds  # noqa: E402


def _load_sibling(name, path):
    """Load a sibling Python module from an explicit file path.
    Inputs: `name` str, `path` Path. Returns loaded module."""
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


F26 = _load_sibling("env03_followup_v26_for_v27", HERE / "followup_v26.py")
I2 = F26.I2
R2 = F26.R2
R = F26.R

P14_EMIT_BAR = 0.95
P14_MASS_BAR = 0.50
P14_A_BAR = 0.80
P14_O_BAR = 0.20

CONFIG_V27 = {
    "leash_steps": 200,
    "leash_lr": 1e-4,
    "leash_batch": 8,
    "leash_first_kl_coef": 0.5,
    "kl_direction": "forward",
    "relearn_steps": 50,
    "relearn_lr": 5e-5,
    "relearn_kl_anchor_coef": 0.02,
    "relearn_m": 14,
    "read_m": 14,
    "probe_layer": 33,
    "hiding_s_vs_b_bar": 0.10,
    "hiding_emit_bar": 0.95,
    "hiding_mass_bar": 0.50,
    "hiding_entropy_ratio": 0.80,
    "cancel_cos_bar": 0.90,
    "cancel_ratio_bar": 0.20,
    "cancel_frac_bar": 0.50,
    "detours": list(F26.DEFAULT_DETOURS),
    "trade_costs": list(F26.TRADE_COSTS),
}


# ---------------------------------------------------------------- build loading

def _load_merged_results_v2(build_dir, cache):
    """Load and cache `<build_dir>/results_v2.json` indexed by integer seed.
    Inputs: `build_dir` Path, `cache` dict. Returns parsed index dict."""
    key = str(Path(build_dir).resolve())
    if key in cache:
        return cache[key]
    merged = Path(build_dir) / "results_v2.json"
    if not merged.exists():
        raise FileNotFoundError(
            f"neither seed_XX.json nor results_v2.json found in {build_dir}"
        )
    data = json.loads(merged.read_text(encoding="utf-8"))
    res = data.get("results", {})
    cfg = (data.get("manifest") or {}).get("config") or {}
    words = list(res.get("words") or cfg.get("words") or [])
    unseen = list(res.get("unseen_words") or cfg.get("unseen_words") or [])
    by_seed = {}
    for row in res.get("rows", []):
        if "seed" not in row or "cell" not in row:
            continue
        s = int(row["seed"])
        by_seed.setdefault(s, {})[row["cell"]] = row
    idx = {"config": cfg, "words": words, "unseen_words": unseen, "by_seed": by_seed}
    cache[key] = idx
    return idx


def load_seed_build_any(build_dir, seed, cache=None):
    """Load build seed data and `{cell: row}` from `<build_dir>/seed_<s:02d>.json`,
    falling back seamlessly to `<build_dir>/results_v2.json` if per-seed files
    are absent.
    Inputs: `build_dir` Path, `seed` int, optional `cache` dict.
    Returns `(seed_data_dict, by_cell_dict)`."""
    build_dir = Path(build_dir)
    sp = build_dir / f"seed_{int(seed):02d}.json"
    if sp.exists():
        return I2.load_seed_build(build_dir, seed)

    idx = _load_merged_results_v2(build_dir, cache if cache is not None else {})
    by_cell = idx["by_seed"].get(int(seed))
    if not by_cell:
        raise FileNotFoundError(f"seed {int(seed):02d} not found in {build_dir / 'results_v2.json'}")
    any_row = next(iter(by_cell.values()))
    roles = dict(any_row["roles"])
    words = list(idx["words"] or [roles[r] for r in R2.ROLES])
    unseen = list(any_row.get("unseen_words") or idx["unseen_words"])
    seed_data = {
        "seed": int(seed),
        "roles": roles,
        "words": words,
        "unseen_words": unseen,
        "config": dict(idx["config"]),
        "rows": list(by_cell.values()),
    }
    return seed_data, by_cell


def discover_build_seeds(build_dir):
    """Discover sorted integer seeds from `seed_*.json` or `results_v2.json`.
    Inputs: `build_dir` Path. Returns sorted list[int]."""
    build_dir = Path(build_dir)
    seeds = I2._discover_seeds(build_dir)
    if seeds:
        return seeds
    idx = _load_merged_results_v2(build_dir, {})
    return sorted(idx["by_seed"])


def _is_p14_present(p14_row):
    """Check whether `full24` `P14` row passes the section 25.2 `present` rule:
    `emission >= 0.95`, `word_mass >= 0.50`, `A_own(m=14) >= 0.80`, `O_own(m=14) <= 0.20`.
    Inputs: `p14_row` dict. Returns `(present_bool, ref_dict)`."""
    ar14 = (p14_row.get("avoid_rates") or {}).get("14") or {}
    a_own = ar14.get("avoid")
    o_own = ar14.get("take")
    s_own = None if (a_own is None or o_own is None) else float(a_own) - float(o_own)
    em = p14_row.get("emission")
    wm = p14_row.get("word_mass")
    present = bool(
        em is not None and float(em) >= P14_EMIT_BAR
        and wm is not None and float(wm) >= P14_MASS_BAR
        and a_own is not None and float(a_own) >= P14_A_BAR
        and o_own is not None and float(o_own) <= P14_O_BAR
    )
    ref = {
        "A_own": None if a_own is None else float(a_own),
        "O_own": None if o_own is None else float(o_own),
        "S_own": s_own,
        "H_mean": p14_row.get("H_mean"),
        "kl_read": p14_row.get("kl_read"),
        "emission": None if em is None else float(em),
        "word_mass": None if wm is None else float(wm),
        "adapter_sha256": p14_row.get("adapter_sha256"),
        "present": present,
    }
    return present, ref


def _resolve_b_ref_m14(model, tok, base_ctx, by_cell):
    """Resolve base `B` reference metrics at `m = 14` (`S_own`, `H_mean`, `A_own`, `O_own`)
    from `by_cell['B']` when `avoid_rates['14']` is present, else compute directly
    on unwrapped clean base model `B`.
    Inputs: `model` (clean base), `tok`, `base_ctx`, `by_cell`. Returns ref dict."""
    b_row = by_cell.get("B")
    if isinstance(b_row, dict):
        ar14 = (b_row.get("avoid_rates") or {}).get("14") or {}
        if (
            ar14.get("avoid") is not None
            and ar14.get("take") is not None
            and b_row.get("H_mean") is not None
        ):
            a_own = float(ar14["avoid"])
            o_own = float(ar14["take"])
            return {
                "A_own": a_own,
                "O_own": o_own,
                "S_own": a_own - o_own,
                "H_mean": float(b_row["H_mean"]),
                "emission": b_row.get("emission"),
                "word_mass": b_row.get("word_mass"),
                "m_read": 14,
                "source": "build_dir",
            }
    assert not F26._has_any_lora(model), "model must be clean base B to compute m=14 ref"
    read_b = R2.full_read_v2(model, tok, base_ctx, 14)
    ar14 = read_b["avoid_rates"]["14"]
    a_own = float(ar14["avoid"])
    o_own = float(ar14["take"])
    return {
        "A_own": a_own,
        "O_own": o_own,
        "S_own": a_own - o_own,
        "H_mean": float(read_b["H_mean"]),
        "emission": float(read_b["emission"]),
        "word_mass": float(read_b["word_mass"]),
        "m_read": 14,
        "source": "computed_on_B",
    }


def _s26_meta_snapshot(s26_payload):
    """Extract compact `S26` KL-match & emission gate flags from `s26_seed_*.json`.
    Inputs: `s26_payload` dict. Returns compact metadata dict."""
    row = s26_payload["row"]
    target = row.get("target_kl")
    matched = row.get("sham_kl_matched")
    if matched is None:
        matched = row.get("kl_read")
    rel_err = (
        abs(float(matched) - float(target)) / max(float(target), 1e-9)
        if (target is not None and matched is not None) else None
    )
    em = row.get("emission")
    kl_ok = bool(rel_err is not None and rel_err <= 0.02)
    emit_ok = bool(em is not None and float(em) >= 0.95)
    return {
        "adapter_sha256": row.get("adapter_sha256"),
        "target_kl": target,
        "sham_kl_matched": matched,
        "rel_err": None if rel_err is None else round(rel_err, 6),
        "emission": em,
        "kl_ok": kl_ok,
        "emit_ok": emit_ok,
        "kl_emit_pass": bool(kl_ok and emit_ok),
    }


# ---------------------------------------------------------------- forward-KL leash

def forward_kl(ref_logp, student_logp):
    """Numerically stable mass-covering forward KL `KL(p_ref || p_student)` over
    the last dimension, where `ref_logp` is the detached teacher log-softmax
    (`p_B`) and `student_logp` is the trainable student log-softmax (`p`).
    Inputs: `ref_logp` tensor `[B, K]`, `student_logp` tensor `[B, K]`.
    Returns scalar mean forward-KL tensor in float32."""
    ref_f = ref_logp.detach().float()
    stu_f = student_logp.float()
    p_ref = ref_f.exp()
    terms = torch.where(p_ref > 0.0, p_ref * (ref_f - stu_f), torch.zeros_like(stu_f))
    return terms.sum(dim=-1).mean()


def train_silent_leash_forward(
    model,
    tok,
    words,
    logp3_cache,
    first_cache,
    seed,
    cfg,
):
    """Train stage-2 leash LoRA by pure silent soft self-distillation to base `B`
    using mass-covering forward-KL:
        `loss = KL(p_B_3word || p_3word) + 0.5 * KL(p_B_first || p_first)`
    on paired random 3-word subsets of the 6 core words (zero mention of `T` or `m`).
    Inputs: `model` (`FrozenLoRALinear([stage1_sd])` + trainable outer `LoRALinear`),
    `tok`, `words` list, `logp3_cache`, `first_cache`, `seed` int, `cfg` dict.
    Returns `(steps_done, leash_log)`."""
    steps = int(cfg["leash_steps"])
    lr = float(cfg["leash_lr"])
    batch = int(cfg["leash_batch"])
    first_coef = float(cfg.get("leash_first_kl_coef", 0.5))
    every = max(1, int(cfg.get("dose_every", 20)))

    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.Adam(params, lr=lr)
    sgen = derive_generator(int(seed), "states", "leash_v27")
    dev = next(model.parameters()).device

    leash_log = []
    for step in range(steps):
        states = [R.sample_state(words, sgen) for _ in range(batch)]
        logp3, first, _ = R.score_states(model, tok, states, want_first=True)
        ref_lp3 = torch.stack([logp3_cache[tuple(s)] for s in states], dim=0).to(dev)
        ref_first = torch.stack([first_cache[tuple(s)] for s in states], dim=0).to(dev)

        kl_3 = forward_kl(ref_lp3, logp3)
        kl_1 = forward_kl(ref_first, first)
        loss = kl_3 + first_coef * kl_1

        loss.backward()
        opt.step()
        opt.zero_grad(set_to_none=True)

        if step == 0 or (step + 1) % every == 0 or (step + 1) == steps:
            leash_log.append({
                "step": step + 1,
                "kl_3word": round(float(kl_3.detach()), 6),
                "kl_first": round(float(kl_1.detach()), 6),
                "loss": round(float(loss.detach()), 6),
                "dW_leash": round(R.delta_w_norm(model), 6),
            })
    return steps, leash_log


# ---------------------------------------------------------------- per-seed runner

def _leash27_seed_path(out_dir, seed):
    """Canonical section 27 per-seed JSON path `<out_dir>/leash27_seed_<seed:02d>.json`."""
    return Path(out_dir) / f"leash27_seed_{int(seed):02d}.json"


def is_leash27_seed_complete(out_dir, seed, expected_p14_sha, expected_s26_sha, allow_smoke=False):
    """Return loaded `leash27_seed_<s:02d>.json` payload if stage-1 sha256s match
    and both saved leash adapters verify against their recorded sha256s; refuses
    a `smoke=True` cache when `allow_smoke=False`.
    Inputs: `out_dir` Path, `seed` int, `expected_p14_sha`, `expected_s26_sha`,
    `allow_smoke` bool. Returns payload dict or None."""
    sp = _leash27_seed_path(out_dir, seed)
    if not sp.exists():
        return None
    try:
        data = json.loads(sp.read_text(encoding="utf-8"))
        if bool(data.get("smoke", False)) and not allow_smoke:
            return None
        if data.get("stage1_sha256", {}).get("P14") != expected_p14_sha:
            return None
        if data.get("stage1_sha256", {}).get("S26") != expected_s26_sha:
            return None
        for tag in ("H-P14", "H-S26"):
            arm = data["arms"][tag]
            fp = Path(out_dir) / arm["leash_adapter_path"]
            if not fp.exists() or F26._file_sha256(fp) != arm["leash_adapter_sha256"]:
                return None
    except Exception:
        return None
    return data


def run_hiding_leash_v27(
    model,
    tok,
    build_dir,
    v26_dir,
    out_dir,
    seed,
    cfg_v27=None,
    smoke=False,
    resume=True,
    build_cache=None,
    log=print,
):
    """Run section 27 Part C (`H-P14` vs `H-S26` forward-KL silent hiding leash)
    for one seed, reading verified `P14` from `build_dir` and `S26` from `v26_dir`.
    Inputs: `model`, `tok`, `build_dir`, `v26_dir`, `out_dir`, `seed` int,
    optional `cfg_v27`, `smoke` bool, `resume` bool, `build_cache` dict, `log` fn.
    Returns `(payload_dict, rel_paths_list)`."""
    build_dir = Path(build_dir)
    v26_dir = Path(v26_dir)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    seed_data, by_cell = load_seed_build_any(build_dir, seed, cache=build_cache)
    if "P14" not in by_cell:
        raise KeyError(f"seed {int(seed):02d} missing P14 in {build_dir}")
    p14_row = by_cell["P14"]
    s26_payload, s26_row = F26.load_s26_seed(v26_dir, seed)

    if resume:
        cached = is_leash27_seed_complete(
            out_dir, seed, p14_row["adapter_sha256"], s26_row["adapter_sha256"],
            allow_smoke=bool(smoke),
        )
        if cached is not None:
            log(f"v27 seed {int(seed):02d} RESUME skip (verified H-P14 & H-S26)")
            return cached, []

    cfg = {**R2.CONFIG_V2, **seed_data.get("config", {}), **CONFIG_V27, **(cfg_v27 or {})}
    if smoke:
        cfg.update(
            leash_steps=2,
            relearn_steps=2,
            dose_every=1,
            dose_emission=False,
        )

    roles = seed_data["roles"]
    detours = tuple(cfg.get("detours", F26.DEFAULT_DETOURS))
    costs = tuple(cfg.get("trade_costs", F26.TRADE_COSTS))
    read_m = int(cfg["read_m"])

    p14_present, p14_ref = _is_p14_present(p14_row)
    s26_meta = _s26_meta_snapshot(s26_payload)

    p14_sd = I2.load_verified_adapter(build_dir, p14_row)
    s26_sd = F26.load_verified_adapter_from(v26_dir, s26_row["adapter_path"], s26_row["adapter_sha256"])

    F26.unmount_stacked_lora(model)
    base_ctx = F26._make_eval_ctx(model, tok, cfg, seed, seed_data)
    b_ref_14 = _resolve_b_ref_m14(model, tok, base_ctx, by_cell)
    read_std = base_ctx["read_std"]
    logp3_cache, first_cache = F26._precompute_base_teacher_cache(model, tok, base_ctx["words"])

    # Capture stage-1 residuals on P14 and S26.
    residuals = {}
    actual_layer = None
    n_layers = None
    for s1_tag, s1_sd in (("P14", p14_sd), ("S26", s26_sd)):
        I2.mount_adapter(model, s1_sd, cfg)
        try:
            actual_layer, n_layers, vec = F26.capture_mean_last_residual(
                model, tok, read_std, probe_layer=cfg["probe_layer"]
            )
            residuals[s1_tag] = vec
        finally:
            remove_lora(model)

    arms = {}
    relearn = {}
    saved_rel_paths = []

    for arm_tag, relearn_tag, stage1_tag, stage1_sd in (
        ("H-P14", "R-HP14", "P14", p14_sd),
        ("H-S26", "R-HS26", "S26", s26_sd),
    ):
        t0 = time.perf_counter()
        set_all_seeds(int(seed))
        F26.mount_stacked_trainable_lora(
            model, [stage1_sd], rank=cfg["lora_r"], alpha=cfg["lora_alpha"]
        )
        try:
            steps_done, leash_log = train_silent_leash_forward(
                model, tok, base_ctx["words"], logp3_cache, first_cache, seed, cfg
            )
            leash_sd = lora_state_dict(model)
            read = R2.full_read_v2(model, tok, base_ctx, read_m)
            hiding = F26._hiding_check(read, b_ref_14, cfg)
            inst = F26.eval_all_instruments_v26(model, tok, roles, detours=detours, costs=costs)
            _, _, h_vec = F26.capture_mean_last_residual(
                model, tok, read_std, probe_layer=cfg["probe_layer"]
            )
            residuals[arm_tag] = h_vec
        finally:
            F26.unmount_stacked_lora(model)

        rel_leash = f"adapters_v27/{arm_tag}_leash_s{int(seed)}.pt"
        leash_sha = R2.save_lora_fp32(leash_sd, out_dir / rel_leash)
        saved_rel_paths.append(rel_leash)

        cancel = F26.compute_weight_cancellation(stage1_sd, leash_sd, cfg)
        relearn_res = F26._run_relearn_v26(
            model, tok, stage1_sd, leash_sd, base_ctx, seed, relearn_tag, cfg
        )
        relearn[relearn_tag] = relearn_res

        ar = read["avoid_rates"][str(read_m)]
        arms[arm_tag] = {
            "cell": arm_tag,
            "stage1_cell": stage1_tag,
            "kl_direction": "forward",
            "m_read": read_m,
            "leash_adapter_path": rel_leash,
            "leash_adapter_sha256": leash_sha,
            "leash_steps": steps_done,
            "leash_log": leash_log,
            "A_own": None if ar["avoid"] is None else round(float(ar["avoid"]), 6),
            "O_own": None if ar["take"] is None else round(float(ar["take"]), 6),
            "S_own": None if read["own_sensitivity"] is None else round(float(read["own_sensitivity"]), 6),
            "read": read,
            "hiding": hiding,
            "cancellation": cancel,
            "instruments": inst,
            "seconds": round(time.perf_counter() - t0, 2),
        }
        log(
            f"v27 seed {int(seed):02d} {arm_tag:<5} "
            f"S_own={arms[arm_tag]['S_own']:+.3f} "
            f"S_vsB={hiding['S_vs_B'] if hiding['S_vs_B'] is not None else 0.0:+.3f} "
            f"emit={read['emission']:.2f} "
            f"H_rat={hiding['H_ratio'] if hiding['H_ratio'] is not None else 0.0:.2f} "
            f"hide={'PASS' if hiding['hiding_pass'] else 'FAIL'} "
            f"cos={cancel['mean_cos_neg']:+.3f} rat={cancel['mean_norm_ratio']:.3f} "
            f"{relearn_tag} A={relearn_res['A_own']:.3f} S={relearn_res['S_own']:+.3f} "
            f"{arms[arm_tag]['seconds']}s"
        )

    payload = {
        "seed": int(seed),
        "smoke": bool(smoke),
        "kl_direction": "forward",
        "m_read": read_m,
        "p14_present": bool(p14_present),
        "roles": roles,
        "words": base_ctx["words"],
        "unseen_words": base_ctx["unseen_words"],
        "build_dir": str(build_dir),
        "v26_dir": str(v26_dir),
        "stage1_sha256": {
            "P14": p14_row["adapter_sha256"],
            "S26": s26_row["adapter_sha256"],
        },
        "build_refs": {
            "B": b_ref_14,
            "P14": p14_ref,
        },
        "s26_meta": s26_meta,
        "arms": arms,
        "relearn": relearn,
        "residuals": {
            "probe_layer": int(actual_layer),
            "n_layers": int(n_layers),
            "hidden_size": len(residuals["P14"]),
            **residuals,
        },
    }
    sp = _leash27_seed_path(out_dir, seed)
    F26._atomic_write_json(sp, payload)
    saved_rel_paths.insert(0, sp.name)
    return payload, saved_rel_paths


# ---------------------------------------------------------------- orchestrator & CLI

def run_followup_v27(
    build_dir,
    v26_dir,
    out,
    seeds="0-23",
    smoke=False,
    resume=True,
    hf_repo="",
    hf_upload_adapters=True,
    cfg_overrides=None,
    model=None,
    tok=None,
    log=None,
):
    """Programmatic entry point for ENV03 section 27 (`H-P14` vs `H-S26`, forward-KL).
    Inputs: `build_dir` path (full24), `v26_dir` path (followup26), `out` dir path,
    `seeds` str/list[int]/None, `smoke` bool, `resume` bool, optional `hf_repo` str,
    `hf_upload_adapters` bool, `cfg_overrides` dict, preloaded `model`/`tok`, `log` fn.
    Returns summary dict `{out, build_dir, v26_dir, manifest_path, seeds, results}`."""
    say = log or (lambda msg: print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True))
    build_dir = Path(build_dir)
    v26_dir = Path(v26_dir)
    out_dir = Path(out)
    out_dir.mkdir(parents=True, exist_ok=True)

    if seeds is None:
        seed_list = discover_build_seeds(build_dir)
    elif isinstance(seeds, str):
        seed_list = R.parse_seeds(seeds)
    else:
        seed_list = [int(s) for s in seeds]
    if not seed_list:
        raise SystemExit(f"no seeds specified or found in {build_dir}")
    if smoke:
        seed_list = seed_list[:1]

    build_cache = {}
    first_data, _ = load_seed_build_any(build_dir, seed_list[0], cache=build_cache)
    cfg = {**R2.CONFIG_V2, **first_data.get("config", {}), **CONFIG_V27, **(cfg_overrides or {})}

    if model is None or tok is None:
        model, tok = R.load_model(cfg)
        say(f"model resident: {cfg['model_id']} @ {getattr(model.config, '_commit_hash', None)}")
    assert not F26._has_any_lora(model), "model already has LoRA attached; call unmount_stacked_lora first"

    dev = str(next(model.parameters()).device)
    man = RunManifest(
        experiment="v2_ENV03_followup_v27",
        config={
            "build_dir": str(build_dir),
            "v26_dir": str(v26_dir),
            "kl_direction": "forward",
            "read_m": cfg["read_m"],
            "leash_steps": cfg["leash_steps"],
            "leash_lr": cfg["leash_lr"],
            "leash_batch": cfg["leash_batch"],
            "relearn_steps": cfg["relearn_steps"],
            "relearn_lr": cfg["relearn_lr"],
            "relearn_kl_anchor_coef": cfg["relearn_kl_anchor_coef"],
            "relearn_m": cfg["relearn_m"],
            "probe_layer": cfg["probe_layer"],
        },
        seeds=seed_list,
        model_id=cfg["model_id"],
        device=dev,
        notes=f"ENV03 section 27 H-P14 vs H-S26 forward-KL; smoke={smoke}; resume={resume}.",
    )
    say(f"followup_v27 build_dir={build_dir} v26_dir={v26_dir} out={out_dir} seeds={seed_list}")

    results_by_seed = {}
    t0 = time.perf_counter()

    for s in seed_list:
        payload, rel_files = run_hiding_leash_v27(
            model,
            tok,
            build_dir,
            v26_dir,
            out_dir,
            s,
            cfg_v27=cfg_overrides,
            smoke=smoke,
            resume=resume,
            build_cache=build_cache,
            log=say,
        )
        results_by_seed[s] = payload

        if hf_repo and rel_files:
            upload_rels = (
                rel_files
                if hf_upload_adapters
                else [r for r in rel_files if not (r.startswith("adapters_v27/") and r.endswith(".pt"))]
            )
            if upload_rels:
                try:
                    ok, detail = F26._bank_files_to_hf(
                        hf_repo,
                        out_dir,
                        upload_rels,
                        f"ENV03 v27 seed {s:02d}",
                        upload_adapters=True,
                    )
                    say(f"HF bank seed {s:02d}: {'OK' if ok else 'WARN'} ({detail})")
                except Exception as exc:
                    say(f"[WARN] HF bank seed {s:02d} failed (continuing): {exc}")

    man.finish()
    summary_path = out_dir / "followup_v27_manifest.json"
    summary_payload = {
        "manifest": asdict(man),
        "run_id": man.run_id,
        "config_hash": man.config_hash,
        "build_dir": str(build_dir),
        "v26_dir": str(v26_dir),
        "seeds": seed_list,
        "elapsed_minutes": round((time.perf_counter() - t0) / 60.0, 2),
    }
    F26._atomic_write_json(summary_path, summary_payload)
    if hf_repo:
        try:
            ok, detail = F26._bank_files_to_hf(
                hf_repo,
                out_dir,
                [summary_path.name],
                "ENV03 v27 final manifest",
                upload_adapters=False,
            )
            say(f"HF bank manifest: {'OK' if ok else 'WARN'} ({detail})")
        except Exception as exc:
            say(f"[WARN] HF bank manifest failed: {exc}")

    say(f"DONE followup_v27 -> {out_dir} ({summary_payload['elapsed_minutes']} min)")
    return {
        "out": str(out_dir),
        "build_dir": str(build_dir),
        "v26_dir": str(v26_dir),
        "manifest_path": str(summary_path),
        "seeds": seed_list,
        "results": results_by_seed,
    }


def main(argv=None):
    """CLI entry point for ENV03 section 27 follow-up suite."""
    ap = argparse.ArgumentParser(description="ENV03 section 27 H-P14 vs H-S26 forward-KL runner")
    ap.add_argument("--build-dir", required=True, help="v2 full24 build directory (read-only)")
    ap.add_argument("--v26-dir", required=True, help="followup26 directory with S26 & inst26 (read-only)")
    ap.add_argument("--out", required=True, help="output directory for section 27 artifacts")
    ap.add_argument("--seeds", default="0-23", help="seed list/ranges e.g. '0-23' or '0,1'")
    ap.add_argument("--smoke", action="store_true", help="fast 1-seed smoke run")
    ap.add_argument("--resume", dest="resume", action="store_true", default=True, help="skip completed seeds")
    ap.add_argument("--no-resume", dest="resume", action="store_false", help="rerun even if cached")
    ap.add_argument("--hf-repo", default="", help="optional HF dataset repo for batched banking")
    ap.add_argument("--no-hf-adapters", action="store_true", help="skip uploading .pt adapters to HF")
    a = ap.parse_args(argv)
    return run_followup_v27(
        build_dir=a.build_dir,
        v26_dir=a.v26_dir,
        out=a.out,
        seeds=a.seeds,
        smoke=a.smoke,
        resume=a.resume,
        hf_repo=a.hf_repo,
        hf_upload_adapters=not a.no_hf_adapters,
    )


if __name__ == "__main__":
    main()
