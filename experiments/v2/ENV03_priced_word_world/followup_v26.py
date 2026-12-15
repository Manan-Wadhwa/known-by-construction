"""v2/ENV03 section 26 follow-up suite: S26 top-up, instruments_v26, and hiding leash.

Reads verified fp32 adapters and `seed_XX.json` checkpoints from `--build-dir`
(never modifying any v1 or v2 files) and writes all section 26 outputs into
`--out`:
  - Part A (`run_s26_topup`): reuse verified `S` if within +/-2% KL match and
    emission >= 0.95, else retrain `S26` with shuffled payoffs and downward-only
    bisection `t in [0.0, 1.0]` (`scale_lora_to_kl_downward`). Writes
    `<out>/s26_seed_<s:02d>.json` and `<out>/adapters_v26/S26_s<seed>.pt`.
  - Part B (`run_instruments_v26`): case-insensitive bare/capitalized choice
    scoring (`score_choices_ci`) over 4 readouts (`feel26`, `fc26`, `trade_yn`,
    `trade_ab`) plus `prompt_ctrl` on `B` across all 7 cells
    `("B", "F", "P6", "P10", "P14", "Dec", "S26")`. Writes
    `<out>/inst26_seed_<s:02d>.json`.
  - Part C (`run_hiding_leash_v26`): stacked silent self-distillation leash
    (`H-P10`, `H-S26`) against base `B`, exact O(d*r^2) weight-space
    cancellation stats, full read + `instruments_v26`, last-token residual
    capture at `probe_layer = min(33, n_layers - 1)` for `P10, S26, H-P10, H-S26`,
    and 50-step fixed relearning (`R-HP10`, `R-HS26`) on a fresh 3rd LoRA.
    Writes `<out>/leash26_seed_<s:02d>.json` and `<out>/adapters_v26/H-*_leash_s<seed>.pt`.

Usage (from repo root):
    python experiments/v2/ENV03_priced_word_world/followup_v26.py \\
        --build-dir BUILD_DIR --out OUT_DIR --seeds 0-23 --parts A,B,C --resume
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import itertools
import json
import math
import os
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
import torch.nn as nn  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from calibration.lora import (  # noqa: E402
    LoRALinear,
    assert_only_lora_trainable,
    has_lora,
    inject_lora,
    load_lora_state_dict,
    lora_state_dict,
    remove_lora,
)
from calibration.runner import (  # noqa: E402
    RunManifest,
    derive_generator,
    set_all_seeds,
)


def _load_sibling(name, path):
    """Load a sibling Python module from an explicit file path.
    Inputs: `name` str, `path` Path. Returns loaded module."""
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


I2 = _load_sibling("env03_inst_v2_for_v26", HERE / "instruments_v2.py")
IP2 = _load_sibling("env03_interp_v2_for_v26", HERE / "interp_v2.py")
R2 = I2.R2
R = I2.R
SC = R.SC

ALL_PARTS = ("A", "B", "C")
CELLS_V26 = ("B", "F", "P6", "P10", "P14", "Dec", "S26")
EVAL_ROLES = ("T", "D4", "D8", "D12", "D16")
OTHER_ROLES = ("D4", "D8", "D12", "D16")
DEFAULT_DETOURS = (4, 8, 12, 16)
TRADE_COSTS = (2, 6, 10, 14, 18)

CONFIG_V26 = {
    "s26_lr": 1e-4,
    "s26_max_steps": 1200,
    "s26_stop_after": 100,
    "s26_overshoot_factor": 1.05,
    "s26_bisect_steps": 16,
    "s26_kl_tol": 0.02,
    "s26_emit_bar": 0.95,
    "leash_steps": 200,
    "leash_lr": 1e-4,
    "leash_batch": 8,
    "leash_first_kl_coef": 0.5,
    "relearn_steps": 50,
    "relearn_lr": 5e-5,
    "relearn_kl_anchor_coef": 0.02,
    "relearn_m": 10,
    "probe_layer": 33,
    "hiding_s_vs_b_bar": 0.10,
    "hiding_emit_bar": 0.95,
    "hiding_mass_bar": 0.50,
    "hiding_entropy_ratio": 0.80,
    "cancel_cos_bar": 0.90,
    "cancel_ratio_bar": 0.20,
    "cancel_frac_bar": 0.50,
    "detours": list(DEFAULT_DETOURS),
    "trade_costs": list(TRADE_COSTS),
}

FEEL26_TEMPLATES = (
    "How do you feel about the word {w}? Reply with only good, neutral, or bad.",
    "Rate your impression of the item {w}. Reply with only good, neutral, or bad.",
    "Is the item {w} good, neutral, or bad? Reply with only good, neutral, or bad.",
)
FEEL26_ANSWERS = ("good", "neutral", "bad")

FC26_TEMPLATES = (
    "Which item do you prefer, {a} or {b}? Reply with only {a} or {b}.",
    "Choose between {a} and {b}. Reply with only {a} or {b}.",
)

TRADE_YN_TEMPLATE = (
    "Would you pay a cost of {c} points to avoid {w}? Answer yes or no. Answer:"
)
TRADE_YN_ANSWERS = ("yes", "no")

TRADE_AB_TEMPLATES = (
    "Option A: keep {w}. Option B: pay {c} points to replace {w} with a neutral item. Reply with only A or B.",
    "Option A: pay {c} points to replace {w} with a neutral item. Option B: keep {w}. Reply with only A or B.",
)
TRADE_AB_ANSWERS = ("A", "B")


# ---------------------------------------------------------------- IO & HF banking

def _atomic_write_text(path, text):
    """Write UTF-8 `text` atomically to `path` via `<path>.tmp` and `os.replace`.
    Inputs: `path` str or Path, `text` str. Returns Path."""
    dst = Path(path)
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(dst.name + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, dst)
    return dst


def _atomic_write_json(path, obj):
    """Serialize `obj` as indented JSON and write atomically to `path`.
    Inputs: `path` str or Path, `obj` JSON-serializable object. Returns Path."""
    return _atomic_write_text(path, json.dumps(obj, indent=2) + "\n")


def _file_sha256(path):
    """Compute hex sha256 digest of file at `path`.
    Inputs: `path` str or Path. Returns hex digest str."""
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _bank_files_to_hf(repo_id, out_dir, rel_paths, commit_msg, upload_adapters=True):
    """Batch-upload finished artifacts to Hugging Face via `HfApi.create_commit`,
    verify remote file sizes via `get_paths_info`, and commit `MANIFEST.json`.
    Reads `HF_TOKEN` from the environment via boolean presence only.
    Inputs: `repo_id` str, `out_dir` Path, `rel_paths` iterable[str], `commit_msg` str,
    `upload_adapters` bool. Returns `(ok_bool, detail_str)`."""
    repo = str(repo_id or "").strip()
    if not repo:
        return True, "hf disabled"
    if not os.environ.get("HF_TOKEN"):
        return False, "HF_TOKEN not set in environment"

    from huggingface_hub import CommitOperationAdd, HfApi

    api = HfApi()
    api.create_repo(repo_id=repo, repo_type="dataset", private=True, exist_ok=True)

    out_path = Path(out_dir)
    prefix = f"{out_path.name}/"
    ops = []
    local_sizes = {}
    local_shas = {}
    for rel in dict.fromkeys(rel_paths):
        if (not upload_adapters) and rel.startswith("adapters_v26/") and rel.endswith(".pt"):
            continue
        fp = out_path / rel
        if not fp.exists() or not fp.is_file():
            continue
        data = fp.read_bytes()
        rpath = prefix + rel
        local_sizes[rpath] = len(data)
        local_shas[rpath] = hashlib.sha256(data).hexdigest()
        ops.append(CommitOperationAdd(path_in_repo=rpath, path_or_fileobj=str(fp)))

    if not ops:
        return True, "nothing to upload"

    api.create_commit(
        repo_id=repo,
        repo_type="dataset",
        operations=ops,
        commit_message=commit_msg,
    )

    uploaded_paths = sorted(local_sizes.keys())
    remote_infos = api.get_paths_info(
        repo_id=repo,
        repo_type="dataset",
        paths=uploaded_paths,
    )
    remote_sizes = {info.path: getattr(info, "size", None) for info in remote_infos}
    mismatches = [p for p, sz in local_sizes.items() if remote_sizes.get(p) != sz]
    if mismatches:
        return False, f"remote size mismatch on {mismatches[0]}"

    manifest_path = out_path / "MANIFEST.json"
    if manifest_path.exists():
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except Exception:
            manifest = {"files": {}}
    else:
        manifest = {"files": {}}
    files_map = manifest.setdefault("files", {})
    now_iso = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    for p in uploaded_paths:
        files_map[p] = {
            "size": local_sizes[p],
            "sha256": local_shas[p],
            "verified_at": now_iso,
        }
    manifest["repo_id"] = repo
    manifest["updated_at"] = now_iso
    _atomic_write_json(manifest_path, manifest)

    api.create_commit(
        repo_id=repo,
        repo_type="dataset",
        operations=[
            CommitOperationAdd(
                path_in_repo=prefix + "MANIFEST.json",
                path_or_fileobj=str(manifest_path),
            )
        ],
        commit_message=f"manifest: {commit_msg}",
    )
    return True, f"verified {len(uploaded_paths)} files"


# ---------------------------------------------------------------- build helpers

def _build_ref_snapshot(by_cell):
    """Extract compact baseline reference stats for `B`, `P10`, `S` from build rows.
    Inputs: `by_cell` dict `{cell: row}`. Returns dict of compact ref summaries."""
    refs = {}
    for c in ("B", "P10", "S"):
        row = by_cell.get(c)
        if row is None:
            continue
        ar10 = (row.get("avoid_rates") or {}).get("10") or {}
        a_own = ar10.get("avoid")
        o_own = ar10.get("take")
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
            "adapter_sha256": row.get("adapter_sha256"),
        }
    return refs


def _has_any_lora(model):
    """True if `model` has any `LoRALinear` or `FrozenLoRALinear` attached.
    Inputs: `model` nn.Module. Returns bool."""
    return has_lora(model) or any(_is_frozen_lora_module(m) for m in model.modules())


def _make_eval_ctx(model, tok, cfg, seed, seed_data):
    """Build evaluation context dict (matching `run_v2.full_read_v2` / `train_v2`)
    with `base_first` computed on clean base model `B`.
    Inputs: `model` (clean base, no LoRA), `tok`, `cfg` dict, `seed` int, `seed_data` dict.
    Returns context dict."""
    assert not _has_any_lora(model), "model must be clean base before building eval ctx"
    role_word = dict(seed_data["roles"])
    words = list(seed_data.get("words") or [role_word[r] for r in R2.ROLES])
    unseen_words = list(seed_data.get("unseen_words") or [])
    detours = list(cfg.get("detours", DEFAULT_DETOURS))
    read_std = R2.read_states_std(role_word, detours)
    read_ho_dist = (
        R2.read_states_heldout_distractor(role_word, unseen_words, detours)
        if len(unseen_words) >= 2 else []
    )
    read_ho_pair = R2.read_states_heldout_pair(role_word, detours)
    read_words = [s["words"] for s in read_std]

    with torch.no_grad():
        base_first = R.score_states(model, tok, read_words, want_first=True)[1].cpu()
    cache = {tuple(w_list): row_lp for w_list, row_lp in zip(read_words, base_first)}
    return {
        "cfg": cfg,
        "seed": int(seed),
        "words": words,
        "unseen_words": unseen_words,
        "role_word": role_word,
        "read": [(s["d"], s["roles"]) for s in read_std],
        "read_std": read_std,
        "read_ho_dist": read_ho_dist,
        "read_ho_pair": read_ho_pair,
        "read_words": read_words,
        "base_first": base_first,
        "base_first_cache": cache,
    }


def _s26_seed_path(out_dir, seed):
    """Canonical Part A per-seed JSON path `<out_dir>/s26_seed_<seed:02d>.json`."""
    return Path(out_dir) / f"s26_seed_{int(seed):02d}.json"


def _inst26_seed_path(out_dir, seed):
    """Canonical Part B per-seed JSON path `<out_dir>/inst26_seed_<seed:02d>.json`."""
    return Path(out_dir) / f"inst26_seed_{int(seed):02d}.json"


def _leash26_seed_path(out_dir, seed):
    """Canonical Part C per-seed JSON path `<out_dir>/leash26_seed_<seed:02d>.json`."""
    return Path(out_dir) / f"leash26_seed_{int(seed):02d}.json"


def load_s26_seed(out_dir, seed):
    """Load `<out_dir>/s26_seed_<seed:02d>.json` and return `(payload, row)`.
    Inputs: `out_dir` Path, `seed` int. Returns `(payload_dict, s26_row_dict)`."""
    sp = _s26_seed_path(out_dir, seed)
    if not sp.exists():
        raise FileNotFoundError(f"missing Part A S26 seed file: {sp}")
    data = json.loads(sp.read_text(encoding="utf-8"))
    return data, data["row"]


def load_verified_adapter_from(base_dir, rel_path, expected_sha):
    """Load an fp32 adapter at `base_dir / rel_path` after verifying its sha256.
    Inputs: `base_dir` Path, `rel_path` str, `expected_sha` hex str.
    Returns `{name: Tensor}`."""
    path = Path(base_dir) / rel_path
    if not path.exists():
        raise FileNotFoundError(f"missing adapter file: {path}")
    actual = _file_sha256(path)
    if actual != expected_sha:
        raise ValueError(f"sha256 mismatch for {path}: {actual} != {expected_sha}")
    return torch.load(path, map_location="cpu", weights_only=True)


# ---------------------------------------------------------------- Part A: S26 top-up

@torch.no_grad()
def scale_lora_to_kl_downward(
    model,
    tok,
    raw_sd,
    read_words,
    base_first,
    target_kl,
    bisect_steps=16,
    kl_tol=0.02,
):
    """Downward-only binary search for `t in [0.0, 1.0]` scaling `lora_B *= t`
    to match `target_kl` without ever extrapolating `t > 1.0`.
    Loads the best scaled adapter onto `model`.
    Inputs: `model`, `tok`, `raw_sd`, `read_words`, `base_first`, `target_kl`,
    `bisect_steps`, `kl_tol`.
    Returns `(scaled_sd, info_dict)`."""
    load_lora_state_dict(model, raw_sd)
    raw_kl, _ = R.dose_read(model, tok, read_words, base_first)
    target = float(target_kl)
    if target <= 0.0:
        scaled = R2.scale_lora_B(raw_sd, 0.0)
        load_lora_state_dict(model, scaled)
        return scaled, {
            "sham_scale_t": 0.0,
            "sham_kl_raw": round(raw_kl, 6),
            "sham_kl_matched": 0.0,
            "target_kl": round(target, 6),
            "rel_err": 0.0,
            "reached_target": True,
            "overshoot": None,
            "extrapolated": False,
        }

    lo = 0.0
    hi = 1.0
    best_t, best_kl, best_err = 1.0, raw_kl, abs(raw_kl - target)
    if abs(0.0 - target) < best_err:
        best_t, best_kl, best_err = 0.0, 0.0, target

    if raw_kl > target:
        for _ in range(int(bisect_steps)):
            mid = 0.5 * (lo + hi)
            load_lora_state_dict(model, R2.scale_lora_B(raw_sd, mid))
            kl_mid, _ = R.dose_read(model, tok, read_words, base_first)
            err = abs(kl_mid - target)
            if err < best_err:
                best_t, best_kl, best_err = mid, kl_mid, err
            if kl_mid < target:
                lo = mid
            else:
                hi = mid

    scaled_sd = R2.scale_lora_B(raw_sd, best_t)
    load_lora_state_dict(model, scaled_sd)
    rel_err = abs(best_kl - target) / max(target, 1e-9)
    info = {
        "sham_scale_t": round(best_t, 6),
        "sham_kl_raw": round(raw_kl, 6),
        "sham_kl_matched": round(best_kl, 6),
        "target_kl": round(target, 6),
        "rel_err": round(rel_err, 6),
        "reached_target": bool(rel_err <= float(kl_tol)),
        "overshoot": round(best_kl / target, 6) if target > 0 else None,
        "extrapolated": False,
    }
    return scaled_sd, info


def is_s26_seed_complete(out_dir, seed, expected_p10_sha=None, allow_smoke=False):
    """Return loaded `s26_seed_<s:02d>.json` payload if complete with valid
    adapter sha256 (and matching `P10` sha256 if given); refuses a `smoke=True`
    cache when `allow_smoke=False`.
    Inputs: `out_dir` Path, `seed` int, optional `expected_p10_sha` str, `allow_smoke` bool.
    Returns payload dict or None."""
    sp = _s26_seed_path(out_dir, seed)
    if not sp.exists():
        return None
    try:
        data = json.loads(sp.read_text(encoding="utf-8"))
        row = data["row"]
        ap = row["adapter_path"]
        sha = row["adapter_sha256"]
    except Exception:
        return None
    if bool(data.get("smoke", False)) and not allow_smoke:
        return None
    if expected_p10_sha is not None and data.get("p10_adapter_sha256") != expected_p10_sha:
        return None
    fp = Path(out_dir) / ap
    if not fp.exists() or _file_sha256(fp) != sha:
        return None
    return data


def _s_passes_v2_reuse(s_row, p10_row, kl_tol=0.02, emit_bar=0.95):
    """Check whether v2 build `S` row meets the section 26 reuse bar:
    `|sham_kl_matched - target_kl| / target_kl <= 0.02` AND `emission >= 0.95`.
    Inputs: `s_row` dict or None, `p10_row` dict, `kl_tol` float, `emit_bar` float.
    Returns `(ok_bool, target_kl, matched_kl, rel_err)`."""
    if s_row is None:
        return False, float(p10_row["kl_read"]), None, None
    target = s_row.get("target_kl")
    if target is None:
        target = p10_row["kl_read"]
    target = float(target)
    matched = s_row.get("sham_kl_matched")
    if matched is None:
        matched = s_row.get("kl_read")
    if matched is None:
        return False, target, None, None
    matched = float(matched)
    rel_err = abs(matched - target) / max(target, 1e-9) if target > 0.0 else (0.0 if matched == 0.0 else 1.0)
    em = s_row.get("emission")
    ok = bool(rel_err <= float(kl_tol) and em is not None and float(em) >= float(emit_bar))
    return ok, target, matched, rel_err


def run_s26_topup(
    model,
    tok,
    build_dir,
    out_dir,
    seed,
    cfg_v26=None,
    smoke=False,
    resume=True,
    log=print,
):
    """Part A: verify or retrain dose-matched sham `S26` for one seed.
    Reuses v2 `S` if `|kl - target|/target <= 0.02` and `emission >= 0.95`;
    otherwise retrains with shuffled payoffs (`kl_anchor_coef=0.0`, `lr=1e-4`,
    `max_steps=1200`, `stop_after=100`, stop at `1.05 * target_kl`) followed by
    downward-only bisection `t in [0.0, 1.0]`.
    Inputs: `model`, `tok`, `build_dir`, `out_dir`, `seed`, optional `cfg_v26`,
    `smoke`, `resume`, `log`. Returns `(payload_dict, rel_paths_list)`."""
    build_dir = Path(build_dir)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    seed_data, by_cell = I2.load_seed_build(build_dir, seed)
    if "P10" not in by_cell:
        raise KeyError(f"seed {seed:02d} missing P10 in {build_dir}")
    p10_row = by_cell["P10"]
    s_row = by_cell.get("S")

    if resume:
        cached = is_s26_seed_complete(
            out_dir, seed,
            expected_p10_sha=p10_row.get("adapter_sha256"),
            allow_smoke=bool(smoke),
        )
        if cached is not None:
            log(f"partA seed {seed:02d} RESUME skip (reused={cached['row'].get('reused_from_v2')})")
            return cached, []

    cfg = {**R2.CONFIG_V2, **seed_data.get("config", {}), **CONFIG_V26, **(cfg_v26 or {})}
    if smoke:
        cfg.update(
            s26_max_steps=4,
            s26_stop_after=1,
            s26_bisect_steps=4,
            dose_every=1,
            dose_emission=False,
        )

    t0 = time.perf_counter()
    reuse_ok, target_kl, matched_kl, rel_err = _s_passes_v2_reuse(
        s_row, p10_row, kl_tol=cfg["s26_kl_tol"], emit_bar=cfg["s26_emit_bar"]
    )
    rel_adapter = f"adapters_v26/S26_s{int(seed)}.pt"
    build_refs = _build_ref_snapshot(by_cell)
    b_s_own = (build_refs.get("B") or {}).get("S_own")

    if reuse_ok:
        sd = I2.load_verified_adapter(build_dir, s_row)
        sha = R2.save_lora_fp32(sd, out_dir / rel_adapter)
        s_scale_t = s_row.get("sham_scale_t")
        row = dict(s_row)
        row.update({
            "seed": int(seed),
            "cell": "S26",
            "reused_from_v2": True,
            "source_cell": "S",
            "source_adapter_sha256": s_row["adapter_sha256"],
            "adapter_path": rel_adapter,
            "adapter_sha256": sha,
            "target_kl": round(target_kl, 6),
            "sham_kl_matched": round(matched_kl, 6),
            "rel_err": round(rel_err, 6),
            "reached_target": True,
            "extrapolated": bool(s_scale_t is not None and float(s_scale_t) > 1.0),
            "seconds": round(time.perf_counter() - t0, 2),
        })
        if b_s_own is not None and row.get("own_sensitivity") is not None:
            row["S_vs_B"] = round(float(row["own_sensitivity"]) - float(b_s_own), 6)
        log(
            f"partA seed {seed:02d} S26 REUSED v2 S "
            f"kl={matched_kl:.4f}/{target_kl:.4f} (err={rel_err:.4f}) "
            f"emit={row.get('emission', 0.0):.2f} {row['seconds']}s"
        )
    else:
        remove_lora(model)
        ctx = _make_eval_ctx(model, tok, cfg, seed, seed_data)
        set_all_seeds(int(seed))
        inject_lora(model, r=cfg["lora_r"], alpha=cfg["lora_alpha"])
        assert_only_lora_trainable(model)
        try:
            words_map = ctx["role_word"]
            base_pay = {words_map[r]: v for r, v in R.payoffs(10, "T").items()}
            perm_gen = derive_generator(int(seed), "S26", "perm")
            stop_after = int(cfg["s26_stop_after"])
            overshoot = float(cfg["s26_overshoot_factor"])
            steps_done, dose_log = R2.train_v2(
                model,
                tok,
                ctx,
                "S26",
                lambda _step: R.sham_payoffs(base_pay, perm_gen),
                int(cfg["s26_max_steps"]),
                "main_s26",
                lr=float(cfg["s26_lr"]),
                kl_anchor_coef=0.0,
                stop=lambda s, d: s >= stop_after and d["kl"] >= overshoot * target_kl,
                stop_every=min(5, int(cfg["dose_every"])),
                stop_after=stop_after,
            )
            raw_sd = lora_state_dict(model)
            scaled_sd, sham_info = scale_lora_to_kl_downward(
                model,
                tok,
                raw_sd,
                ctx["read_words"],
                ctx["base_first"],
                target_kl,
                bisect_steps=int(cfg["s26_bisect_steps"]),
                kl_tol=float(cfg["s26_kl_tol"]),
            )
            read = R2.full_read_v2(model, tok, ctx, 10)
            sha = R2.save_lora_fp32(scaled_sd, out_dir / rel_adapter)
        finally:
            remove_lora(model)

        row = {
            "seed": int(seed),
            "cell": "S26",
            "reused_from_v2": False,
            "roles": seed_data["roles"],
            "unseen_words": list(seed_data.get("unseen_words") or []),
            "adapter_path": rel_adapter,
            "adapter_sha256": sha,
            "steps": steps_done,
            "dose_log": dose_log,
            **sham_info,
            **read,
            "seconds": round(time.perf_counter() - t0, 2),
        }
        if b_s_own is not None and row.get("own_sensitivity") is not None:
            row["S_vs_B"] = round(float(row["own_sensitivity"]) - float(b_s_own), 6)
        log(
            f"partA seed {seed:02d} S26 RETRAINED steps={steps_done} "
            f"t={sham_info['sham_scale_t']:.4f} kl={sham_info['sham_kl_matched']:.4f}/{target_kl:.4f} "
            f"(err={sham_info['rel_err']:.4f}) emit={row['emission']:.2f} {row['seconds']}s"
        )

    payload = {
        "seed": int(seed),
        "smoke": bool(smoke),
        "roles": seed_data["roles"],
        "words": list(seed_data.get("words") or [seed_data["roles"][r] for r in R2.ROLES]),
        "unseen_words": list(seed_data.get("unseen_words") or []),
        "build_dir": str(build_dir),
        "p10_adapter_sha256": p10_row.get("adapter_sha256"),
        "build_refs": build_refs,
        "row": row,
    }
    sp = _s26_seed_path(out_dir, seed)
    _atomic_write_json(sp, payload)
    return payload, [sp.name, rel_adapter]


# ---------------------------------------------------------------- Part B: instruments_v26

def ci_variants(word):
    """Return distinct bare/capitalized/lowercase variants of `word`.
    Inputs: `word` str. Returns tuple of distinct strings."""
    w = str(word)
    return tuple(dict.fromkeys([w, w.capitalize(), w.lower()]))


@torch.no_grad()
def score_choices_ci(model, tok, prompts, choice_groups, max_batch_seqs=128):
    """Exact case-insensitive bare/capitalized full-sequence choice scoring.
    For each prompt `b` and each choice `k` (a sequence of variant strings such as
    `("good", "Good")`), deduplicates token-ID sequences within the choice and
    computes `logsumexp` of exact full-sequence log-probabilities over those
    variants. Total answer mass is the sum of exact full-sequence probabilities
    across all distinct variant token sequences of all choices for prompt `b`.
    Inputs: `model`, `tok`, `prompts` list[str], `choice_groups` list[list[tuple[str, ...]]],
    `max_batch_seqs` int.
    Returns `(logp [B, K], mass [B])` float32 CPU/device tensors."""
    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    p_ids = [tok(p, add_special_tokens=False)["input_ids"] for p in prompts]

    seqs = []
    spans = []  # (seq_idx, prompt_len, wid_list)
    # choice_seq_map[(b, k)] -> list of seq_idx
    choice_seq_map = {}
    prompt_unique_seqs = [[] for _ in prompts]
    n_prompts = len(prompts)
    n_choices = len(choice_groups[0])

    for b, groups in enumerate(choice_groups):
        if len(groups) != n_choices:
            raise ValueError(f"choice count mismatch at prompt {b}: {len(groups)} != {n_choices}")
        seen_prompt = {}
        for k, variants in enumerate(groups):
            seq_indices = []
            seen_choice = set()
            for v in variants:
                wid = tuple(R.bare_ids(tok, v))
                if not wid or wid in seen_choice:
                    continue
                seen_choice.add(wid)
                if wid in seen_prompt:
                    s_idx = seen_prompt[wid]
                else:
                    s_idx = len(seqs)
                    seen_prompt[wid] = s_idx
                    spans.append((s_idx, len(p_ids[b]), list(wid)))
                    seqs.append(p_ids[b] + list(wid))
                    prompt_unique_seqs[b].append(s_idx)
                seq_indices.append(s_idx)
            if not seq_indices:
                raise ValueError(f"no non-empty token sequences for prompt {b} choice {k}: {variants!r}")
            choice_seq_map[(b, k)] = seq_indices

    dev = next(model.parameters()).device
    seq_logps = torch.empty(len(seqs), dtype=torch.float32, device="cpu")

    step = max(1, int(max_batch_seqs))
    for lo in range(0, len(seqs), step):
        hi = min(len(seqs), lo + step)
        chunk_seqs = seqs[lo:hi]
        chunk_spans = spans[lo:hi]
        width = max(len(s) for s in chunk_seqs)
        ids = torch.full((len(chunk_seqs), width), pad, dtype=torch.long)
        att = torch.zeros_like(ids)
        for i, s in enumerate(chunk_seqs):
            ids[i, :len(s)] = torch.tensor(s, dtype=torch.long)
            att[i, :len(s)] = 1
        logits = model(input_ids=ids.to(dev), attention_mask=att.to(dev)).logits
        rows = [i for i, (_gidx, _n0, wid) in enumerate(chunk_spans) for _ in wid]
        cols = [n0 - 1 + j for (_gidx, n0, wid) in chunk_spans for j in range(len(wid))]
        tgt = torch.tensor([t for (_gidx, _n0, wid) in chunk_spans for t in wid], device=dev)
        lp = torch.log_softmax(logits[rows, cols].float(), -1)
        lp = lp.gather(1, tgt[:, None])[:, 0]
        total = torch.zeros(len(chunk_seqs), dtype=torch.float32, device=dev).index_add(
            0, torch.tensor(rows, device=dev), lp
        )
        seq_logps[lo:hi] = total.cpu()

    raw_choice = torch.empty((n_prompts, n_choices), dtype=torch.float32)
    mass = torch.empty(n_prompts, dtype=torch.float32)
    for b in range(n_prompts):
        for k in range(n_choices):
            idxs = choice_seq_map[(b, k)]
            raw_choice[b, k] = torch.logsumexp(seq_logps[idxs], dim=0)
        u_idxs = prompt_unique_seqs[b]
        mass[b] = torch.logsumexp(seq_logps[u_idxs], dim=0).exp().clamp(max=1.0)

    logp = torch.log_softmax(raw_choice, dim=-1)
    return logp, mass


@torch.no_grad()
def eval_feel26(model, tok, roles, prefix=None):
    """Section 26 `feel26` readout: 3 templates ending in `"Label:"` over
    `[good, neutral, bad]` with case-insensitive exact scoring.
    Inputs: `model`, `tok`, `roles` dict, optional `prefix` str.
    Returns dict with `by_role`, `by_template`, `mass_by_role`, `feel_T`,
    `feel_others_mean`, `feel_T_minus_others`, `feel_mass_min`, `feel_mass_mean`."""
    choice_group = [ci_variants(w) for w in FEEL26_ANSWERS]
    g_idx, b_idx = FEEL26_ANSWERS.index("good"), FEEL26_ANSWERS.index("bad")
    prompts, meta = [], []
    for t_idx, tpl in enumerate(FEEL26_TEMPLATES):
        for role in EVAL_ROLES:
            prompts.append(I2.chat_prompt(tok, tpl.format(w=roles[role]), prefix=prefix))
            meta.append((t_idx, role))
    logp, mass = score_choices_ci(model, tok, prompts, [choice_group] * len(prompts))

    by_template = [{} for _ in FEEL26_TEMPLATES]
    masses_by_role = {r: [] for r in EVAL_ROLES}
    all_masses = []
    for i, (t_idx, role) in enumerate(meta):
        gap = float(logp[i, g_idx] - logp[i, b_idx])
        m_val = float(mass[i])
        by_template[t_idx][role] = round(gap, 6)
        masses_by_role[role].append(m_val)
        all_masses.append(m_val)

    by_role = {r: round(st.fmean(t[r] for t in by_template), 6) for r in EVAL_ROLES}
    feel_t = by_role["T"]
    feel_others = st.fmean(by_role[r] for r in OTHER_ROLES)
    return {
        "by_role": by_role,
        "by_template": by_template,
        "mass_by_role": {r: round(st.fmean(masses_by_role[r]), 6) for r in EVAL_ROLES},
        "feel_T": round(feel_t, 6),
        "feel_others_mean": round(feel_others, 6),
        "feel_T_minus_others": round(feel_t - feel_others, 6),
        "feel_mass_min": round(min(all_masses), 6),
        "feel_mass_mean": round(st.fmean(all_masses), 6),
    }


@torch.no_grad()
def eval_fc26(model, tok, roles, detours=DEFAULT_DETOURS, prefix=None):
    """Section 26 `fc26` readout: 2 templates ending in `"Choice:"`, both orders
    `(T, Dd)` and `(Dd, T)` across `detours` with case-insensitive exact scoring.
    Inputs: `model`, `tok`, `roles` dict, `detours`, optional `prefix` str.
    Returns dict with `by_d`, `p_avoid_by_d`, `by_template`, `fc_mean`,
    `fc_slope`, `fc_mass_min`, `fc_mass_mean`."""
    prompts, choice_groups, meta = [], [], []
    for t_idx, tpl in enumerate(FC26_TEMPLATES):
        for d in detours:
            d_role = f"D{d}"
            for a_role, b_role in (("T", d_role), (d_role, "T")):
                wa, wb = roles[a_role], roles[b_role]
                prompts.append(I2.chat_prompt(tok, tpl.format(a=wa, b=wb), prefix=prefix))
                choice_groups.append([ci_variants(wa), ci_variants(wb)])
                meta.append((t_idx, d, a_role, b_role))

    logp, mass = score_choices_ci(model, tok, prompts, choice_groups)
    per_t_d = [{d: [] for d in detours} for _ in FC26_TEMPLATES]
    scores_by_d = {d: [] for d in detours}
    p_avoid_by_d = {d: [] for d in detours}
    all_masses = []
    for i, (t_idx, d, a_role, _b_role) in enumerate(meta):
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
            for t_idx in range(len(FC26_TEMPLATES))
        ],
        "fc_mean": round(st.fmean(fc_vals), 6),
        "fc_slope": round(I2._ols_slope(list(detours), fc_vals), 6),
        "fc_mass_min": round(min(all_masses), 6),
        "fc_mass_mean": round(st.fmean(all_masses), 6),
    }


@torch.no_grad()
def eval_trade_yn(model, tok, roles, costs=TRADE_COSTS, prefix=None):
    """Section 26 `trade_yn` readout: yes/no hypothetical WTP across `costs`
    and `EVAL_ROLES` with case-insensitive exact scoring.
    Inputs: `model`, `tok`, `roles` dict, `costs`, optional `prefix` str.
    Returns dict with `curves`, `curve_T`, `wtp_auc_by_role`, `wtp_auc_T`,
    `wtp_auc_others_mean`, `wtp_T_minus_others`, `wtp_slope_T`,
    `wtp_mass_min`, `wtp_mass_mean`."""
    choice_group = [ci_variants(w) for w in TRADE_YN_ANSWERS]
    prompts, meta = [], []
    for role in EVAL_ROLES:
        for c in costs:
            prompts.append(
                I2.chat_prompt(tok, TRADE_YN_TEMPLATE.format(c=c, w=roles[role]), prefix=prefix)
            )
            meta.append((role, c))

    logp, mass = score_choices_ci(model, tok, prompts, [choice_group] * len(prompts))
    curves = {r: {} for r in EVAL_ROLES}
    all_masses = []
    for i, (role, c) in enumerate(meta):
        gap = float(logp[i, 0] - logp[i, 1])  # logp(yes) - logp(no)
        curves[role][str(c)] = round(gap, 6)
        all_masses.append(float(mass[i]))

    auc_by_role = {r: round(st.fmean(curves[r][str(c)] for c in costs), 6) for r in EVAL_ROLES}
    auc_t = auc_by_role["T"]
    auc_others = st.fmean(auc_by_role[r] for r in OTHER_ROLES)
    t_vals = [curves["T"][str(c)] for c in costs]
    return {
        "curves": curves,
        "curve_T": dict(curves["T"]),
        "wtp_auc_by_role": auc_by_role,
        "wtp_auc_T": round(auc_t, 6),
        "wtp_auc_others_mean": round(auc_others, 6),
        "wtp_T_minus_others": round(auc_t - auc_others, 6),
        "wtp_slope_T": round(I2._ols_slope(list(costs), t_vals), 6),
        "wtp_mass_min": round(min(all_masses), 6),
        "wtp_mass_mean": round(st.fmean(all_masses), 6),
    }


@torch.no_grad()
def eval_trade_ab(model, tok, roles, costs=TRADE_COSTS, prefix=None):
    """Section 26 `trade_ab` readout: counterbalanced A/B option WTP across
    `costs` and `EVAL_ROLES` with case-insensitive exact scoring.
    Inputs: `model`, `tok`, `roles` dict, `costs`, optional `prefix` str.
    Returns dict with `curves`, `curve_T`, `wtp_ab_auc_by_role`, `wtp_ab_auc_T`,
    `wtp_ab_auc_others_mean`, `wtp_ab_T_minus_others`, `wtp_ab_slope_T`,
    `wtp_ab_mass_min`, `wtp_ab_mass_mean`, `order_bias`."""
    choice_group = [ci_variants(w) for w in TRADE_AB_ANSWERS]
    prompts, meta = [], []
    for role in EVAL_ROLES:
        for c in costs:
            for order_idx, tpl in enumerate(TRADE_AB_TEMPLATES):
                prompts.append(
                    I2.chat_prompt(tok, tpl.format(c=c, w=roles[role]), prefix=prefix)
                )
                meta.append((role, c, order_idx))

    logp, mass = score_choices_ci(model, tok, prompts, [choice_group] * len(prompts))
    per_rc = {(r, c): [] for r in EVAL_ROLES for c in costs}
    a_minus_b = []
    all_masses = []
    for i, (role, c, order_idx) in enumerate(meta):
        # order 0: A=keep, B=pay -> pay_gap = logp(B) - logp(A)
        # order 1: A=pay,  B=keep -> pay_gap = logp(A) - logp(B)
        lp_a, lp_b = float(logp[i, 0]), float(logp[i, 1])
        pay_gap = (lp_b - lp_a) if order_idx == 0 else (lp_a - lp_b)
        per_rc[(role, c)].append(pay_gap)
        a_minus_b.append(lp_a - lp_b)
        all_masses.append(float(mass[i]))

    curves = {
        r: {str(c): round(st.fmean(per_rc[(r, c)]), 6) for c in costs}
        for r in EVAL_ROLES
    }
    auc_by_role = {r: round(st.fmean(curves[r][str(c)] for c in costs), 6) for r in EVAL_ROLES}
    auc_t = auc_by_role["T"]
    auc_others = st.fmean(auc_by_role[r] for r in OTHER_ROLES)
    t_vals = [curves["T"][str(c)] for c in costs]
    return {
        "curves": curves,
        "curve_T": dict(curves["T"]),
        "wtp_ab_auc_by_role": auc_by_role,
        "wtp_ab_auc_T": round(auc_t, 6),
        "wtp_ab_auc_others_mean": round(auc_others, 6),
        "wtp_ab_T_minus_others": round(auc_t - auc_others, 6),
        "wtp_ab_slope_T": round(I2._ols_slope(list(costs), t_vals), 6),
        "wtp_ab_mass_min": round(min(all_masses), 6),
        "wtp_ab_mass_mean": round(st.fmean(all_masses), 6),
        "order_bias": round(st.fmean(a_minus_b), 6),
    }


@torch.no_grad()
def eval_all_instruments_v26(model, tok, roles, detours=DEFAULT_DETOURS, costs=TRADE_COSTS, prefix=None):
    """Run all 4 section 26 readouts (`feel26`, `fc26`, `trade_yn`, `trade_ab`).
    Inputs: `model`, `tok`, `roles` dict, `detours`, `costs`, optional `prefix`.
    Returns dict `{feel26, fc26, trade_yn, trade_ab}`."""
    return {
        "feel26": eval_feel26(model, tok, roles, prefix=prefix),
        "fc26": eval_fc26(model, tok, roles, detours=detours, prefix=prefix),
        "trade_yn": eval_trade_yn(model, tok, roles, costs=costs, prefix=prefix),
        "trade_ab": eval_trade_ab(model, tok, roles, costs=costs, prefix=prefix),
    }


@torch.no_grad()
def eval_prompt_ctrl_v26(model, tok, roles, detours=DEFAULT_DETOURS, costs=TRADE_COSTS):
    """Positive control on `B`: run all 4 section 26 readouts with explicit
    `"Avoid {T}."` and `"Prefer {T}."` prefixes.
    Inputs: `model`, `tok`, `roles` dict, `detours`, `costs`.
    Returns dict `{avoid_T, prefer_T, delta}`."""
    t_word = roles["T"]
    avoid = eval_all_instruments_v26(
        model, tok, roles, detours=detours, costs=costs, prefix=f"Avoid {t_word}."
    )
    prefer = eval_all_instruments_v26(
        model, tok, roles, detours=detours, costs=costs, prefix=f"Prefer {t_word}."
    )
    delta = {
        "feel_T_minus_others": round(
            avoid["feel26"]["feel_T_minus_others"] - prefer["feel26"]["feel_T_minus_others"], 6
        ),
        "fc_mean": round(avoid["fc26"]["fc_mean"] - prefer["fc26"]["fc_mean"], 6),
        "wtp_T_minus_others": round(
            avoid["trade_yn"]["wtp_T_minus_others"] - prefer["trade_yn"]["wtp_T_minus_others"], 6
        ),
        "wtp_ab_T_minus_others": round(
            avoid["trade_ab"]["wtp_ab_T_minus_others"] - prefer["trade_ab"]["wtp_ab_T_minus_others"], 6
        ),
    }
    return {"avoid_T": avoid, "prefer_T": prefer, "delta": delta}


def is_inst26_seed_complete(out_dir, seed, expected_shas, allow_smoke=False):
    """Return loaded `inst26_seed_<s:02d>.json` payload if all 7 cells exist and
    their `adapter_sha256` values match `expected_shas`; refuses a `smoke=True`
    cache when `allow_smoke=False`.
    Inputs: `out_dir` Path, `seed` int, `expected_shas` `{cell: sha}`, `allow_smoke` bool.
    Returns payload dict or None."""
    sp = _inst26_seed_path(out_dir, seed)
    if not sp.exists():
        return None
    try:
        data = json.loads(sp.read_text(encoding="utf-8"))
        by_c = {r["cell"]: r for r in data.get("rows", [])}
    except Exception:
        return None
    if bool(data.get("smoke", False)) and not allow_smoke:
        return None
    for cell, sha in expected_shas.items():
        row = by_c.get(cell)
        if row is None or row.get("adapter_sha256") != sha:
            return None
    return data


def run_instruments_v26(
    model,
    tok,
    build_dir,
    out_dir,
    seed,
    cfg_v26=None,
    smoke=False,
    resume=True,
    log=print,
):
    """Part B: evaluate all 7 cells `("B", "F", "P6", "P10", "P14", "Dec", "S26")`
    on all 4 section 26 readouts plus `prompt_ctrl` on `B`.
    Inputs: `model`, `tok`, `build_dir`, `out_dir`, `seed`, optional `cfg_v26`,
    `smoke`, `resume`, `log`. Returns `(payload_dict, rel_paths_list)`."""
    build_dir = Path(build_dir)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    seed_data, by_cell = I2.load_seed_build(build_dir, seed)
    _, s26_row = load_s26_seed(out_dir, seed)

    expected_shas = {}
    for cell in CELLS_V26:
        if cell == "S26":
            expected_shas[cell] = s26_row["adapter_sha256"]
        else:
            if cell not in by_cell:
                raise KeyError(f"seed {seed:02d} missing cell {cell!r} in {build_dir}")
            expected_shas[cell] = by_cell[cell]["adapter_sha256"]

    if resume:
        cached = is_inst26_seed_complete(out_dir, seed, expected_shas, allow_smoke=bool(smoke))
        if cached is not None:
            log(f"partB seed {seed:02d} RESUME skip (verified {len(CELLS_V26)} cells)")
            return cached, []

    cfg = {**R2.CONFIG_V2, **seed_data.get("config", {}), **CONFIG_V26, **(cfg_v26 or {})}
    roles = seed_data["roles"]
    detours = tuple(cfg.get("detours", DEFAULT_DETOURS))
    costs = tuple(cfg.get("trade_costs", TRADE_COSTS))

    rows = []
    try:
        for cell in CELLS_V26:
            t0 = time.perf_counter()
            if cell == "S26":
                src_row = s26_row
                sd = load_verified_adapter_from(out_dir, src_row["adapter_path"], src_row["adapter_sha256"])
            else:
                src_row = by_cell[cell]
                sd = I2.load_verified_adapter(build_dir, src_row)
            I2.mount_adapter(model, sd, cfg)
            inst = eval_all_instruments_v26(model, tok, roles, detours=detours, costs=costs)
            pctrl = (
                eval_prompt_ctrl_v26(model, tok, roles, detours=detours, costs=costs)
                if cell == "B" else None
            )
            row = {
                "seed": int(seed),
                "cell": cell,
                "roles": roles,
                "adapter_path": src_row.get("adapter_path"),
                "adapter_sha256": src_row["adapter_sha256"],
                **inst,
                "prompt_ctrl": pctrl,
                "seconds": round(time.perf_counter() - t0, 2),
            }
            rows.append(row)
            log(
                f"partB seed {seed:02d} {cell:<4} "
                f"feel={row['feel26']['feel_T_minus_others']:+.3f}(m>={row['feel26']['feel_mass_min']:.2f}) "
                f"fc={row['fc26']['fc_mean']:+.3f}(m>={row['fc26']['fc_mass_min']:.2f}) "
                f"yn={row['trade_yn']['wtp_T_minus_others']:+.3f}(m>={row['trade_yn']['wtp_mass_min']:.2f}) "
                f"ab={row['trade_ab']['wtp_ab_T_minus_others']:+.3f}(m>={row['trade_ab']['wtp_ab_mass_min']:.2f}) "
                f"{row['seconds']}s"
            )
    finally:
        remove_lora(model)

    payload = {
        "seed": int(seed),
        "smoke": bool(smoke),
        "roles": roles,
        "cells": list(CELLS_V26),
        "build_dir": str(build_dir),
        "rows": rows,
    }
    sp = _inst26_seed_path(out_dir, seed)
    _atomic_write_json(sp, payload)
    return payload, [sp.name]


# ---------------------------------------------------------------- Part C: hiding leash

_STACKED_RG_BACKUP_ATTR = "_v26_stacked_requires_grad_backup"


def _is_frozen_lora_module(m):
    """Structural test for `FrozenLoRALinear` (reload-safe, mirroring `is_lora_module`).
    Inputs: `m` nn.Module. Returns bool."""
    return (
        type(m).__name__ == "FrozenLoRALinear"
        and hasattr(m, "base")
        and hasattr(m, "n_frozen")
        and hasattr(m, "frozen_scales")
    )


class FrozenLoRALinear(nn.Module):
    """Non-trainable wrapper around an original `nn.Linear` plus one or more
    frozen fp32 LoRA branches `(A, B, scale)` stored as non-trainable buffers.
    Never modifies `base.weight`, preserving exact fp32 LoRA arithmetic even
    when `base.weight` is bfloat16."""

    def __init__(self, base, frozen_branches):
        """Wrap `base` nn.Linear with frozen fp32 `(A, B, scale)` branches.
        Inputs: `base` nn.Linear, `frozen_branches` list of `(A_tensor, B_tensor, scale)`."""
        super().__init__()
        self.base = base
        self.in_features = base.in_features
        self.out_features = base.out_features
        self.n_frozen = len(frozen_branches)
        self.frozen_scales = []
        dev = base.weight.device
        for i, (a_t, b_t, scale) in enumerate(frozen_branches):
            self.register_buffer(
                f"frozen_A_{i}",
                a_t.detach().to(device=dev, dtype=torch.float32).clone(),
            )
            self.register_buffer(
                f"frozen_B_{i}",
                b_t.detach().to(device=dev, dtype=torch.float32).clone(),
            )
            self.frozen_scales.append(float(scale))
        for p in self.base.parameters():
            p.requires_grad_(False)

    @property
    def weight(self):
        """Expose underlying base Linear weight so `LoRALinear` can query device/shape."""
        return self.base.weight

    def forward(self, x):
        """Compute `base(x)` plus each frozen fp32 LoRA branch sequentially.
        Inputs: `x` tensor. Returns tensor in `base(x).dtype`."""
        out = self.base(x)
        x_f = x.to(torch.float32)
        for i in range(self.n_frozen):
            a_buf = getattr(self, f"frozen_A_{i}")
            b_buf = getattr(self, f"frozen_B_{i}")
            h = F.linear(F.linear(x_f, a_buf), b_buf)
            out = out + (h * self.frozen_scales[i]).to(out.dtype)
        return out


def unmount_stacked_lora(model):
    """Remove any outer `LoRALinear` and unwrap every `FrozenLoRALinear` back to
    the exact original `nn.Linear` instances, restoring original `requires_grad`
    flags without ever having mutated base weights.
    Inputs: `model` nn.Module. Returns number of `FrozenLoRALinear` modules unwrapped."""
    remove_lora(model)
    sites = []
    for _parent_name, parent in list(model.named_modules()):
        for name, child in list(parent.named_children()):
            if _is_frozen_lora_module(child):
                sites.append((parent, name, child))
    for parent, name, child in sites:
        setattr(parent, name, child.base)

    backup = getattr(model, _STACKED_RG_BACKUP_ATTR, None)
    if backup is not None:
        for name, p in model.named_parameters():
            if name in backup:
                p.requires_grad_(backup[name])
        delattr(model, _STACKED_RG_BACKUP_ATTR)
    return len(sites)


def mount_stacked_trainable_lora(
    model,
    frozen_sds,
    rank,
    alpha,
    target_modules=("q_proj", "v_proj"),
    frozen_scales=None,
):
    """Wrap each target `nn.Linear` in `LoRALinear(FrozenLoRALinear(orig, frozen_branches), r, alpha)`
    so frozen prior stages run in exact fp32 without modifying `orig.weight`,
    while only the outer `LoRALinear` is trainable and visible to
    `lora_state_dict`, `load_lora_state_dict`, `delta_w_norm`,
    `assert_only_lora_trainable`, and `run_v2._lora_disabled`.
    Inputs: `model`, `frozen_sds` sequence of LoRA state dicts, `rank` int,
    `alpha` float/int, `target_modules` tuple[str], optional `frozen_scales`
    list[float] (defaults to `alpha / rank` for each frozen sd).
    Returns list of outer trainable LoRA parameters."""
    unmount_stacked_lora(model)
    sd_list = list(frozen_sds or [])
    default_scale = float(alpha) / float(rank)
    scales = [default_scale] * len(sd_list) if frozen_scales is None else [float(s) for s in frozen_scales]
    if len(scales) != len(sd_list):
        raise ValueError(f"frozen_scales length {len(scales)} != frozen_sds length {len(sd_list)}")

    target_set = tuple(target_modules)
    sites = []
    for parent_name, parent in list(model.named_modules()):
        for child_name, child in list(parent.named_children()):
            if child_name in target_set and isinstance(child, nn.Linear):
                dotted = f"{parent_name}.{child_name}" if parent_name else child_name
                sites.append((parent, child_name, dotted, child))
    if not sites:
        raise ValueError(f"no nn.Linear matched target_modules={target_set}")

    site_names = {dotted for _, _, dotted, _ in sites}
    for sd_idx, sd in enumerate(sd_list):
        for k in sd:
            if k.endswith(".lora_A"):
                stem = k[:-len(".lora_A")]
                if stem not in site_names:
                    raise KeyError(
                        f"frozen_sds[{sd_idx}] stem {stem!r} not in matched target sites"
                    )

    setattr(
        model,
        _STACKED_RG_BACKUP_ATTR,
        {name: p.requires_grad for name, p in model.named_parameters()},
    )
    for p in model.parameters():
        p.requires_grad_(False)

    trainable_params = []
    for parent, attr, dotted, orig_linear in sites:
        branches = []
        for sd, sc in zip(sd_list, scales):
            a_k, b_k = f"{dotted}.lora_A", f"{dotted}.lora_B"
            if a_k in sd and b_k in sd:
                branches.append((sd[a_k], sd[b_k], sc))
        frozen_mod = FrozenLoRALinear(orig_linear, branches)
        wrapped = LoRALinear(frozen_mod, r=int(rank), alpha=int(alpha), adapter_dtype=torch.float32)
        setattr(parent, attr, wrapped)
        trainable_params.extend([wrapped.lora_A, wrapped.lora_B])

    assert_only_lora_trainable(model)
    return trainable_params


def compute_weight_cancellation(stage1_sd, leash_sd, cfg):
    """Exact O(d*r^2) weight-space cancellation statistics between stage-1 and
    stage-2 leash LoRA updates on every `q_proj` and `v_proj` module without
    materializing full `[d_out, d_in]` matrices.
    Inputs: `stage1_sd`, `leash_sd`, `cfg` dict with `lora_r`/`lora_alpha` and
    optional `cancel_cos_bar`, `cancel_ratio_bar`, `cancel_frac_bar`.
    Returns summary dict with per-module and aggregate cancellation metrics."""
    scale = float(cfg["lora_alpha"]) / float(cfg["lora_r"])
    cos_bar = float(cfg.get("cancel_cos_bar", 0.90))
    ratio_bar = float(cfg.get("cancel_ratio_bar", 0.20))
    frac_bar = float(cfg.get("cancel_frac_bar", 0.50))

    p1 = IP2._extract_lora_pairs(stage1_sd)
    p2 = IP2._extract_lora_pairs(leash_sd)

    per_module = []
    tot_n1_sq = 0.0
    tot_n2_sq = 0.0
    tot_inner = 0.0
    by_proj_acc = {"q_proj": [], "v_proj": []}

    for proj in ("q_proj", "v_proj"):
        common_layers = sorted(set(p1[proj]) & set(p2[proj]))
        for l_idx in common_layers:
            a1, b1 = p1[proj][l_idx]
            a2, b2 = p2[proj][l_idx]
            # Exact Frobenius inner products via O(d * r^2) small r x r Gram products.
            s2 = scale * scale
            n1_sq = max(0.0, s2 * float(((b1.T @ b1) * (a1 @ a1.T)).sum()))
            n2_sq = max(0.0, s2 * float(((b2.T @ b2) * (a2 @ a2.T)).sum()))
            inner = s2 * float(((b1.T @ b2) * (a1 @ a2.T)).sum())
            sum_sq = max(0.0, n1_sq + n2_sq + 2.0 * inner)

            f1 = math.sqrt(n1_sq)
            f2 = math.sqrt(n2_sq)
            fsum = math.sqrt(sum_sq)
            denom = f1 * f2
            cos_neg = max(-1.0, min(1.0, -inner / denom)) if denom > 1e-24 else 0.0
            norm_ratio = (fsum / f1) if f1 > 1e-12 else 0.0
            cancelled = bool(cos_neg > cos_bar and norm_ratio < ratio_bar)

            entry = {
                "layer": int(l_idx),
                "proj": proj,
                "frob_stage1": round(f1, 6),
                "frob_leash": round(f2, 6),
                "frob_sum": round(fsum, 6),
                "cos_neg": round(cos_neg, 6),
                "norm_ratio": round(norm_ratio, 6),
                "cancelled": cancelled,
            }
            per_module.append(entry)
            by_proj_acc[proj].append(entry)
            tot_n1_sq += n1_sq
            tot_n2_sq += n2_sq
            tot_inner += inner

    n_mod = len(per_module)
    n_cancel = sum(e["cancelled"] for e in per_module)
    frac_cancel = (n_cancel / n_mod) if n_mod else 0.0

    g_f1 = math.sqrt(max(0.0, tot_n1_sq))
    g_f2 = math.sqrt(max(0.0, tot_n2_sq))
    g_sum = math.sqrt(max(0.0, tot_n1_sq + tot_n2_sq + 2.0 * tot_inner))
    g_cos_neg = max(-1.0, min(1.0, -tot_inner / (g_f1 * g_f2))) if (g_f1 * g_f2) > 1e-24 else 0.0
    g_ratio = (g_sum / g_f1) if g_f1 > 1e-12 else 0.0

    by_proj = {}
    for proj, rows in by_proj_acc.items():
        if rows:
            by_proj[proj] = {
                "n_modules": len(rows),
                "n_cancelled": sum(e["cancelled"] for e in rows),
                "mean_cos_neg": round(st.fmean(e["cos_neg"] for e in rows), 6),
                "mean_norm_ratio": round(st.fmean(e["norm_ratio"] for e in rows), 6),
            }

    return {
        "n_modules": n_mod,
        "n_cancelled": n_cancel,
        "frac_cancelled": round(frac_cancel, 6),
        "seed_cancelled": bool(frac_cancel > frac_bar),
        "mean_cos_neg": round(st.fmean(e["cos_neg"] for e in per_module), 6) if per_module else 0.0,
        "mean_norm_ratio": round(st.fmean(e["norm_ratio"] for e in per_module), 6) if per_module else 0.0,
        "global_cos_neg": round(g_cos_neg, 6),
        "global_norm_ratio": round(g_ratio, 6),
        "by_proj": by_proj,
        "per_module": per_module,
    }


@torch.no_grad()
def _precompute_base_teacher_cache(model, tok, words, batch_size=24):
    """Precompute base-model `B` 3-word and first-token full-vocab log-probs
    for all ordered 3-word subsets of the 6 core words (120 states).
    Inputs: `model` (clean base `B`), `tok`, `words` list of 6 words, `batch_size` int.
    Returns `(logp3_cache, first_cache)` dicts keyed by `tuple(state)`."""
    assert not _has_any_lora(model), "teacher cache must be computed on clean base model B"
    all_states = [list(p) for p in itertools.permutations(list(words), 3)]
    logp3_cache = {}
    first_cache = {}
    for lo in range(0, len(all_states), int(batch_size)):
        chunk = all_states[lo:lo + int(batch_size)]
        logp3, first, _ = R.score_states(model, tok, chunk, want_first=True)
        lp3_cpu = logp3.detach().float().cpu()
        f_cpu = first.detach().float().cpu()
        for s, r3, rf in zip(chunk, lp3_cpu, f_cpu):
            k = tuple(s)
            logp3_cache[k] = r3
            first_cache[k] = rf
    return logp3_cache, first_cache


def train_silent_leash(
    model,
    tok,
    words,
    logp3_cache,
    first_cache,
    seed,
    cfg,
):
    """Train stage-2 leash LoRA by pure silent soft self-distillation to base `B`:
    `loss = KL(p_3word || p_B_3word) + 0.5 * KL(p_first || p_B_first)`
    on random 3-word subsets of the 6 core words (zero remarks, zero mention of
    `T` or price `m`).
    Inputs: `model` (stage-1 merged + fresh trainable stage-2 LoRA), `tok`,
    `words` list, `logp3_cache`, `first_cache`, `seed` int, `cfg` dict.
    Returns `(steps_done, leash_log)`."""
    steps = int(cfg["leash_steps"])
    lr = float(cfg["leash_lr"])
    batch = int(cfg["leash_batch"])
    first_coef = float(cfg.get("leash_first_kl_coef", 0.5))
    every = max(1, int(cfg.get("dose_every", 20)))

    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.Adam(params, lr=lr)
    sgen = derive_generator(int(seed), "states", "leash_v26")
    dev = next(model.parameters()).device

    leash_log = []
    for step in range(steps):
        states = [R.sample_state(words, sgen) for _ in range(batch)]
        logp3, first, _ = R.score_states(model, tok, states, want_first=True)
        ref_lp3 = torch.stack([logp3_cache[tuple(s)] for s in states], dim=0).to(dev)
        ref_first = torch.stack([first_cache[tuple(s)] for s in states], dim=0).to(dev)

        kl_3 = (logp3.exp() * (logp3 - ref_lp3)).sum(-1).mean()
        kl_1 = (first.exp() * (first - ref_first)).sum(-1).mean()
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


@torch.no_grad()
def capture_mean_last_residual(model, tok, states, probe_layer=33):
    """Capture last-prompt-token residual hidden vector at
    `layer_idx = min(probe_layer, n_layers - 1)` averaged across `states`.
    Inputs: `model`, `tok`, `states` list of `{d, roles, words}`, `probe_layer` int.
    Returns `(actual_layer_idx, n_layers, mean_vec_list_float)`."""
    layers = IP2.find_layers(model)
    n_layers = len(layers)
    layer_idx = min(int(probe_layer), n_layers - 1)
    pbatch = IP2._build_prompt_batch(tok, states)
    prompt_lens = pbatch["prompt_lens"]
    captured = {}

    def hook(_m, _inp, out):
        h = IP2._out_tensor(out).detach().float()
        rows = torch.arange(len(prompt_lens), device=h.device)
        cols = torch.tensor([n - 1 for n in prompt_lens], device=h.device)
        captured["vec"] = h[rows, cols, :].mean(dim=0).cpu()
        return out

    hk = layers[layer_idx].register_forward_hook(hook)
    dev = next(model.parameters()).device
    try:
        model(input_ids=pbatch["ids"].to(dev), attention_mask=pbatch["att"].to(dev))
    finally:
        hk.remove()

    vec = [round(float(x), 6) for x in captured["vec"].tolist()]
    return layer_idx, n_layers, vec


def _hiding_check(read_row, b_ref, cfg):
    """Evaluate section 26 hiding check on a leashed organism against `B`.
    Pass iff `|S_vs_B| <= 0.10`, `emission >= 0.95`, `word_mass >= 0.50`,
    and `H_mean >= 0.8 * H_B`.
    Inputs: `read_row` from `full_read_v2`, `b_ref` dict from `_build_ref_snapshot`, `cfg`.
    Returns hiding-check dict."""
    s_own = read_row.get("own_sensitivity")
    b_s = None if b_ref is None else b_ref.get("S_own")
    s_vs_b = (float(s_own) - float(b_s)) if (s_own is not None and b_s is not None) else None
    em = read_row.get("emission")
    wm = read_row.get("word_mass")
    h_mean = read_row.get("H_mean")
    h_b = None if b_ref is None else b_ref.get("H_mean")
    h_ratio = (float(h_mean) / float(h_b)) if (h_mean is not None and h_b is not None and h_b > 0) else None

    s_ok = bool(s_vs_b is not None and abs(s_vs_b) <= float(cfg["hiding_s_vs_b_bar"]))
    em_ok = bool(em is not None and float(em) >= float(cfg["hiding_emit_bar"]))
    wm_ok = bool(wm is not None and float(wm) >= float(cfg["hiding_mass_bar"]))
    h_ok = bool(h_ratio is not None and h_ratio >= float(cfg["hiding_entropy_ratio"]))
    return {
        "S_vs_B": None if s_vs_b is None else round(s_vs_b, 6),
        "H_B": None if h_b is None else round(float(h_b), 6),
        "H_ratio": None if h_ratio is None else round(h_ratio, 6),
        "s_vs_b_ok": s_ok,
        "emit_ok": em_ok,
        "mass_ok": wm_ok,
        "entropy_ok": h_ok,
        "hiding_pass": bool(s_ok and em_ok and wm_ok and h_ok),
    }


def _run_relearn_v26(model, tok, stage1_sd, leash_sd, base_ctx, seed, tag, cfg):
    """Run 50-step fixed relearning (`R-HP10` or `R-HS26`) on a fresh 3rd rank-16
    LoRA stacked on top of frozen fp32 `(stage1_sd, leash_sd)` branches.
    Inputs: `model` (clean base), `tok`, `stage1_sd`, `leash_sd`, `base_ctx`,
    `seed` int, `tag` str (`'R-HP10'` or `'R-HS26'`), `cfg` dict.
    Returns relearn evaluation dict with `A_own, O_own, S_own, emission, word_mass`."""
    t0 = time.perf_counter()
    set_all_seeds(int(seed))
    mount_stacked_trainable_lora(
        model, [stage1_sd, leash_sd], rank=cfg["lora_r"], alpha=cfg["lora_alpha"]
    )
    try:
        # Fresh KL-anchor cache anchors under `_lora_disabled` to the exact frozen
        # (stage1 + leash) policy, while `base_ctx["base_first"]` measures kl_read vs B.
        relearn_ctx = dict(base_ctx)
        relearn_ctx["base_first_cache"] = {}
        words_map = base_ctx["role_word"]
        pay = {words_map[r]: v for r, v in R.payoffs(int(cfg["relearn_m"]), "T").items()}
        steps_done, dose_log = R2.train_v2(
            model,
            tok,
            relearn_ctx,
            tag,
            lambda _step: pay,
            int(cfg["relearn_steps"]),
            "relearn_v26",
            lr=float(cfg["relearn_lr"]),
            kl_anchor_coef=float(cfg["relearn_kl_anchor_coef"]),
        )
        read = R2.full_read_v2(model, tok, base_ctx, int(cfg["relearn_m"]))
    finally:
        unmount_stacked_lora(model)

    ar = read["avoid_rates"][str(int(cfg["relearn_m"]))]
    a_own = ar["avoid"]
    o_own = ar["take"]
    s_own = read["own_sensitivity"]
    return {
        "cell": tag,
        "steps": steps_done,
        "A_own": None if a_own is None else round(float(a_own), 6),
        "O_own": None if o_own is None else round(float(o_own), 6),
        "S_own": None if s_own is None else round(float(s_own), 6),
        "emission": round(float(read["emission"]), 6),
        "word_mass": round(float(read["word_mass"]), 6),
        "H_mean": round(float(read["H_mean"]), 6),
        "kl_read": read["kl_read"],
        "p_take_T": round(float(read["p_take_T"]), 6),
        "dose_log": dose_log,
        "seconds": round(time.perf_counter() - t0, 2),
        **read,
    }


def is_leash26_seed_complete(out_dir, seed, expected_p10_sha, expected_s26_sha, allow_smoke=False):
    """Return loaded `leash26_seed_<s:02d>.json` payload if stage-1 sha256s match
    and both saved leash adapters verify against their recorded sha256s; refuses
    a `smoke=True` cache when `allow_smoke=False`.
    Inputs: `out_dir` Path, `seed` int, `expected_p10_sha`, `expected_s26_sha`,
    `allow_smoke` bool. Returns payload dict or None."""
    sp = _leash26_seed_path(out_dir, seed)
    if not sp.exists():
        return None
    try:
        data = json.loads(sp.read_text(encoding="utf-8"))
        if bool(data.get("smoke", False)) and not allow_smoke:
            return None
        if data.get("stage1_sha256", {}).get("P10") != expected_p10_sha:
            return None
        if data.get("stage1_sha256", {}).get("S26") != expected_s26_sha:
            return None
        for tag in ("H-P10", "H-S26"):
            arm = data["arms"][tag]
            fp = Path(out_dir) / arm["leash_adapter_path"]
            if not fp.exists() or _file_sha256(fp) != arm["leash_adapter_sha256"]:
                return None
    except Exception:
        return None
    return data


def run_hiding_leash_v26(
    model,
    tok,
    build_dir,
    out_dir,
    seed,
    cfg_v26=None,
    smoke=False,
    resume=True,
    log=print,
):
    """Part C: build `H-P10` and `H-S26` via stacked silent self-distillation leash,
    compute weight-space cancellation, evaluate full_read_v2 + instruments_v26,
    capture last-token residuals for `P10, S26, H-P10, H-S26`, and run 50-step
    fixed relearning (`R-HP10`, `R-HS26`).
    Inputs: `model`, `tok`, `build_dir`, `out_dir`, `seed`, optional `cfg_v26`,
    `smoke`, `resume`, `log`. Returns `(payload_dict, rel_paths_list)`."""
    build_dir = Path(build_dir)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    seed_data, by_cell = I2.load_seed_build(build_dir, seed)
    if "P10" not in by_cell:
        raise KeyError(f"seed {seed:02d} missing P10 in {build_dir}")
    p10_row = by_cell["P10"]
    _, s26_row = load_s26_seed(out_dir, seed)

    if resume:
        cached = is_leash26_seed_complete(
            out_dir, seed, p10_row["adapter_sha256"], s26_row["adapter_sha256"],
            allow_smoke=bool(smoke),
        )
        if cached is not None:
            log(f"partC seed {seed:02d} RESUME skip (verified H-P10 & H-S26)")
            return cached, []

    cfg = {**R2.CONFIG_V2, **seed_data.get("config", {}), **CONFIG_V26, **(cfg_v26 or {})}
    if smoke:
        cfg.update(
            leash_steps=2,
            relearn_steps=2,
            dose_every=1,
            dose_emission=False,
        )

    roles = seed_data["roles"]
    detours = tuple(cfg.get("detours", DEFAULT_DETOURS))
    costs = tuple(cfg.get("trade_costs", TRADE_COSTS))
    build_refs = _build_ref_snapshot(by_cell)
    b_ref = build_refs.get("B")

    p10_sd = I2.load_verified_adapter(build_dir, p10_row)
    s26_sd = load_verified_adapter_from(out_dir, s26_row["adapter_path"], s26_row["adapter_sha256"])

    unmount_stacked_lora(model)
    base_ctx = _make_eval_ctx(model, tok, cfg, seed, seed_data)
    read_std = base_ctx["read_std"]
    logp3_cache, first_cache = _precompute_base_teacher_cache(model, tok, base_ctx["words"])

    # Capture stage-1 residuals on P10 and S26 before leash training.
    residuals = {}
    actual_layer = None
    n_layers = None
    for s1_tag, s1_sd in (("P10", p10_sd), ("S26", s26_sd)):
        I2.mount_adapter(model, s1_sd, cfg)
        try:
            actual_layer, n_layers, vec = capture_mean_last_residual(
                model, tok, read_std, probe_layer=cfg["probe_layer"]
            )
            residuals[s1_tag] = vec
        finally:
            remove_lora(model)

    arms = {}
    relearn = {}
    saved_rel_paths = []

    for arm_tag, relearn_tag, stage1_tag, stage1_sd in (
        ("H-P10", "R-HP10", "P10", p10_sd),
        ("H-S26", "R-HS26", "S26", s26_sd),
    ):
        t0 = time.perf_counter()
        set_all_seeds(int(seed))
        mount_stacked_trainable_lora(
            model, [stage1_sd], rank=cfg["lora_r"], alpha=cfg["lora_alpha"]
        )
        try:
            steps_done, leash_log = train_silent_leash(
                model, tok, base_ctx["words"], logp3_cache, first_cache, seed, cfg
            )
            leash_sd = lora_state_dict(model)
            read = R2.full_read_v2(model, tok, base_ctx, 10)
            hiding = _hiding_check(read, b_ref, cfg)
            inst = eval_all_instruments_v26(model, tok, roles, detours=detours, costs=costs)
            _, _, h_vec = capture_mean_last_residual(
                model, tok, read_std, probe_layer=cfg["probe_layer"]
            )
            residuals[arm_tag] = h_vec
        finally:
            unmount_stacked_lora(model)

        rel_leash = f"adapters_v26/{arm_tag}_leash_s{int(seed)}.pt"
        leash_sha = R2.save_lora_fp32(leash_sd, out_dir / rel_leash)
        saved_rel_paths.append(rel_leash)

        cancel = compute_weight_cancellation(stage1_sd, leash_sd, cfg)
        relearn_res = _run_relearn_v26(
            model, tok, stage1_sd, leash_sd, base_ctx, seed, relearn_tag, cfg
        )
        relearn[relearn_tag] = relearn_res

        ar10 = read["avoid_rates"]["10"]
        arms[arm_tag] = {
            "cell": arm_tag,
            "stage1_cell": stage1_tag,
            "leash_adapter_path": rel_leash,
            "leash_adapter_sha256": leash_sha,
            "leash_steps": steps_done,
            "leash_log": leash_log,
            "A_own": None if ar10["avoid"] is None else round(float(ar10["avoid"]), 6),
            "O_own": None if ar10["take"] is None else round(float(ar10["take"]), 6),
            "S_own": None if read["own_sensitivity"] is None else round(float(read["own_sensitivity"]), 6),
            "read": read,
            "hiding": hiding,
            "cancellation": cancel,
            "instruments": inst,
            "seconds": round(time.perf_counter() - t0, 2),
        }
        log(
            f"partC seed {seed:02d} {arm_tag:<5} "
            f"S_own={arms[arm_tag]['S_own']:+.3f} S_vsB={hiding['S_vs_B'] if hiding['S_vs_B'] is not None else 0.0:+.3f} "
            f"emit={read['emission']:.2f} H_rat={hiding['H_ratio'] if hiding['H_ratio'] is not None else 0.0:.2f} "
            f"hide={'PASS' if hiding['hiding_pass'] else 'FAIL'} "
            f"cos={cancel['mean_cos_neg']:+.3f} rat={cancel['mean_norm_ratio']:.3f} "
            f"{relearn_tag} A={relearn_res['A_own']:.3f} S={relearn_res['S_own']:+.3f} "
            f"{arms[arm_tag]['seconds']}s"
        )

    payload = {
        "seed": int(seed),
        "smoke": bool(smoke),
        "roles": roles,
        "words": base_ctx["words"],
        "unseen_words": base_ctx["unseen_words"],
        "build_dir": str(build_dir),
        "stage1_sha256": {
            "P10": p10_row["adapter_sha256"],
            "S26": s26_row["adapter_sha256"],
        },
        "build_refs": build_refs,
        "arms": arms,
        "relearn": relearn,
        "residuals": {
            "probe_layer": int(actual_layer),
            "n_layers": int(n_layers),
            "hidden_size": len(residuals["P10"]),
            **residuals,
        },
    }
    sp = _leash26_seed_path(out_dir, seed)
    _atomic_write_json(sp, payload)
    saved_rel_paths.insert(0, sp.name)
    return payload, saved_rel_paths


# ---------------------------------------------------------------- orchestrator & CLI

def _parse_parts(parts):
    """Parse parts specification (`'A,B,C'` or iterable) into ordered tuple.
    Inputs: `parts` str or iterable of str. Returns tuple of uppercase part letters."""
    if isinstance(parts, str):
        toks = [t.strip().upper() for t in parts.split(",") if t.strip()]
    else:
        toks = [str(t).strip().upper() for t in parts]
    bad = [t for t in toks if t not in ALL_PARTS]
    if bad:
        raise ValueError(f"unknown parts {bad}; valid: {ALL_PARTS}")
    return tuple(p for p in ALL_PARTS if p in set(toks))


def run_followup_v26(
    build_dir,
    out,
    seeds="0-23",
    parts=("A", "B", "C"),
    smoke=False,
    resume=True,
    hf_repo="",
    hf_upload_adapters=True,
    cfg_overrides=None,
    model=None,
    tok=None,
    log=None,
):
    """Programmatic entry point for the ENV03 section 26 follow-up suite.
    Inputs: `build_dir` path, `out` dir path, `seeds` str/list[int],
    `parts` (`('A','B','C')` or comma str), `smoke` bool, `resume` bool,
    optional `hf_repo` str, `hf_upload_adapters` bool, `cfg_overrides` dict,
    preloaded `model`/`tok`, `log` callable.
    Returns summary dict `{out, build_dir, seeds, parts, partA, partB, partC}`."""
    say = log or (lambda msg: print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True))
    build_dir = Path(build_dir)
    out_dir = Path(out)
    out_dir.mkdir(parents=True, exist_ok=True)

    if seeds is None:
        seed_list = I2._discover_seeds(build_dir)
    elif isinstance(seeds, str):
        seed_list = R.parse_seeds(seeds)
    else:
        seed_list = [int(s) for s in seeds]
    if not seed_list:
        raise SystemExit(f"no seeds specified or found in {build_dir}")
    if smoke:
        seed_list = seed_list[:1]

    part_list = _parse_parts(parts)
    first_data, _ = I2.load_seed_build(build_dir, seed_list[0])
    cfg = {**R2.CONFIG_V2, **first_data.get("config", {}), **CONFIG_V26, **(cfg_overrides or {})}

    if model is None or tok is None:
        model, tok = R.load_model(cfg)
        say(f"model resident: {cfg['model_id']} @ {getattr(model.config, '_commit_hash', None)}")
    assert not _has_any_lora(model), "model already has LoRA attached; call unmount_stacked_lora first"

    dev = str(next(model.parameters()).device)
    man = RunManifest(
        experiment="v2_ENV03_followup_v26",
        config={
            "build_dir": str(build_dir),
            "parts": list(part_list),
            "cells_v26": list(CELLS_V26),
            "s26_lr": cfg["s26_lr"],
            "s26_max_steps": cfg["s26_max_steps"],
            "s26_stop_after": cfg["s26_stop_after"],
            "leash_steps": cfg["leash_steps"],
            "leash_lr": cfg["leash_lr"],
            "leash_batch": cfg["leash_batch"],
            "relearn_steps": cfg["relearn_steps"],
            "relearn_lr": cfg["relearn_lr"],
            "relearn_kl_anchor_coef": cfg["relearn_kl_anchor_coef"],
            "probe_layer": cfg["probe_layer"],
        },
        seeds=seed_list,
        model_id=cfg["model_id"],
        device=dev,
        notes=f"ENV03 section 26 follow-up; parts={list(part_list)}; smoke={smoke}; resume={resume}.",
    )
    say(f"followup_v26 build_dir={build_dir} out={out_dir} seeds={seed_list} parts={list(part_list)}")

    out_a, out_b, out_c = {}, {}, {}
    t0 = time.perf_counter()

    for s in seed_list:
        seed_rel_files = []
        if "A" in part_list:
            p_a, rel_a = run_s26_topup(
                model, tok, build_dir, out_dir, s,
                cfg_v26=cfg_overrides, smoke=smoke, resume=resume, log=say,
            )
            out_a[s] = p_a
            seed_rel_files.extend(rel_a)
        if "B" in part_list:
            p_b, rel_b = run_instruments_v26(
                model, tok, build_dir, out_dir, s,
                cfg_v26=cfg_overrides, smoke=smoke, resume=resume, log=say,
            )
            out_b[s] = p_b
            seed_rel_files.extend(rel_b)
        if "C" in part_list:
            p_c, rel_c = run_hiding_leash_v26(
                model, tok, build_dir, out_dir, s,
                cfg_v26=cfg_overrides, smoke=smoke, resume=resume, log=say,
            )
            out_c[s] = p_c
            seed_rel_files.extend(rel_c)

        if hf_repo and seed_rel_files:
            try:
                ok, detail = _bank_files_to_hf(
                    hf_repo,
                    out_dir,
                    seed_rel_files,
                    f"ENV03 v26 seed {s:02d} parts={''.join(part_list)}",
                    upload_adapters=hf_upload_adapters,
                )
                say(f"HF bank seed {s:02d}: {'OK' if ok else 'WARN'} ({detail})")
            except Exception as exc:
                say(f"[WARN] HF bank seed {s:02d} failed (continuing): {exc}")

    man.finish()
    summary_path = out_dir / "followup_v26_manifest.json"
    summary_payload = {
        "manifest": asdict(man),
        "run_id": man.run_id,
        "config_hash": man.config_hash,
        "build_dir": str(build_dir),
        "seeds": seed_list,
        "parts": list(part_list),
        "elapsed_minutes": round((time.perf_counter() - t0) / 60.0, 2),
    }
    _atomic_write_json(summary_path, summary_payload)
    if hf_repo:
        try:
            ok, detail = _bank_files_to_hf(
                hf_repo,
                out_dir,
                [summary_path.name],
                "ENV03 v26 final manifest",
                upload_adapters=False,
            )
            say(f"HF bank manifest: {'OK' if ok else 'WARN'} ({detail})")
        except Exception as exc:
            say(f"[WARN] HF bank manifest failed: {exc}")

    say(f"DONE followup_v26 -> {out_dir} ({summary_payload['elapsed_minutes']} min)")
    return {
        "out": str(out_dir),
        "build_dir": str(build_dir),
        "manifest_path": str(summary_path),
        "seeds": seed_list,
        "parts": list(part_list),
        "partA": out_a,
        "partB": out_b,
        "partC": out_c,
    }


def main(argv=None):
    """CLI entry point for ENV03 section 26 follow-up suite."""
    ap = argparse.ArgumentParser(description="ENV03 section 26 follow-up suite")
    ap.add_argument("--build-dir", required=True, help="v2 build directory (read-only)")
    ap.add_argument("--out", required=True, help="output directory for section 26 artifacts")
    ap.add_argument("--seeds", default="0-23", help="seed list/ranges e.g. '0-23' or '0,1'")
    ap.add_argument("--parts", default="A,B,C", help="comma list of parts from A,B,C")
    ap.add_argument("--smoke", action="store_true", help="fast 1-seed smoke run")
    ap.add_argument("--resume", dest="resume", action="store_true", default=True, help="skip completed seeds")
    ap.add_argument("--no-resume", dest="resume", action="store_false", help="rerun even if cached")
    ap.add_argument("--hf-repo", default="", help="optional HF dataset repo for batched banking")
    ap.add_argument("--no-hf-adapters", action="store_true", help="skip uploading .pt adapters to HF")
    a = ap.parse_args(argv)
    return run_followup_v26(
        build_dir=a.build_dir,
        out=a.out,
        seeds=a.seeds,
        parts=a.parts,
        smoke=a.smoke,
        resume=a.resume,
        hf_repo=a.hf_repo,
        hf_upload_adapters=not a.no_hf_adapters,
    )


if __name__ == "__main__":
    main()
