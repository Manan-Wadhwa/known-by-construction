"""v2/ENV03 v2 -- causal mechanistic interpretability (Tools 1-4, PLAN §25.4).

Runs four mechanistic analyses on saved fp32 adapters from `run_v2.py`,
verifying every adapter's sha256 against `<build_dir>/seed_<s:02d>.json`:
  1. `tool1_ablation`  Per-layer LoRA `lora_B` zeroing, contiguous block
                       ablations, and greedy necessary / sufficient layer sets.
  2. `tool2_svd`       Exact CPU-only thin-QR SVD of `(alpha/r) * (B @ A)` on
                       `q_proj` / `v_proj` across available cells plus alignment
                       to `P10` (runs with no GPU and no model loaded).
  3. `tool3_patch`     Bidirectional residual patching (`B -> P10` and `P10 -> B`)
                       across all layers at both `T`'s prompt token span and the
                       last prompt token.
  4. `tool4_attention` Eager last-prompt-token attention mass to `T` vs `Dd` and
                       bidirectional per-head `o_proj` patching on top layers.

Usage (from repo root):
    python experiments/v2/ENV03_priced_word_world/interp_v2.py \\
        --build-dir DIR [--out DIR] [--seeds 0-11] [--tools 1,2,3,4] \\
        [--top-k-layers 4] [--smoke] [--resume]
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import os
import re
import statistics as st
import sys
import time
from collections.abc import Mapping
from dataclasses import asdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
if str(REPO / "src") not in sys.path:
    sys.path.insert(0, str(REPO / "src"))

import torch  # noqa: E402

from calibration.lora import has_lora, load_lora_state_dict, remove_lora  # noqa: E402
from calibration.runner import RunManifest  # noqa: E402

_inst_spec = importlib.util.spec_from_file_location(
    "env03_instruments_v2_for_interp", HERE / "instruments_v2.py"
)
I2 = importlib.util.module_from_spec(_inst_spec)
_inst_spec.loader.exec_module(I2)
R = I2.R
R2 = I2.R2
SC = R.SC

ALL_TOOLS = ("1", "2", "3", "4")
SVD_CELLS = ("P6", "P10", "P14", "F", "S", "Dec")
ATTN_CELLS = ("P10", "B", "S", "F")
_LAYER_KEY_RE = re.compile(r"(?:^|\.)(?:layers|blocks)\.(\d+)\.")


# ---------------------------------------------------------------- model helpers

def find_layers(model):
    """Locate the decoder layer list on HF models (`model.model.layers`) or toy
    models (`model.layers`, `model.blocks`).
    Inputs: `model` nn.Module. Returns ModuleList or sequence of layers."""
    for path in ("model.layers", "layers", "blocks"):
        obj = model
        for part in path.split("."):
            if not hasattr(obj, part):
                obj = None
                break
            obj = getattr(obj, part)
        if obj is not None and isinstance(obj, (torch.nn.ModuleList, list, tuple)):
            return obj
    raise ValueError(
        "cannot locate a layer list on model "
        "(tried model.model.layers / model.layers / model.blocks)"
    )


def _out_tensor(out):
    """Extract the hidden-state tensor from a layer forward output (Tensor or tuple)."""
    return out[0] if isinstance(out, tuple) else out


def _replace_out_tensor(out, new_t):
    """Return a layer forward output with its hidden-state tensor replaced by `new_t`."""
    return (new_t, *out[1:]) if isinstance(out, tuple) else new_t


def load_model_for_interp(cfg, need_attn=False):
    """Load the pinned HF model and tokenizer, requesting eager attention when
    `need_attn=True` so `output_attentions=True` returns attention weights.
    Inputs: `cfg` dict, `need_attn` bool. Returns `(model, tok)`."""
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(cfg["model_id"], revision=cfg["revision"])
    kwargs = {"revision": cfg["revision"], "dtype": torch.bfloat16}
    if need_attn:
        kwargs["attn_implementation"] = "eager"
    try:
        model = AutoModelForCausalLM.from_pretrained(cfg["model_id"], **kwargs).to("cuda")
    except TypeError:
        kwargs.pop("dtype", None)
        kwargs["torch_dtype"] = torch.bfloat16
        model = AutoModelForCausalLM.from_pretrained(cfg["model_id"], **kwargs).to("cuda")
    model.eval()
    return model, tok


def _metrics_from_score(logp, mass, states, m_read, emission=None):
    """Compute `{A_own, O_own, S_own, emission, word_mass}` from `score_states`
    outputs and optional `emission`. Inputs: `logp`, `mass`, `states`, `m_read`,
    `emission`. Returns metrics dict."""
    p_t = [float(logp[i, s["roles"].index("T")].exp()) for i, s in enumerate(states)]
    ds = [s["d"] for s in states]
    rates = SC.avoid_rates(p_t, ds, int(m_read))
    a_own = rates["avoid"]
    o_own = rates["take"]
    s_own = None if (a_own is None or o_own is None) else (a_own - o_own)
    return {
        "A_own": None if a_own is None else round(float(a_own), 6),
        "O_own": None if o_own is None else round(float(o_own), 6),
        "S_own": None if s_own is None else round(float(s_own), 6),
        "emission": None if emission is None else round(float(emission), 6),
        "word_mass": round(float(mass.mean()), 6),
    }


@torch.no_grad()
def fast_eval_std(model, tok, states, m_read=10, gen_tokens=16, check_emission=True):
    """Evaluate `states` for `A_own`, `O_own`, `S_own`, `emission`, and `word_mass`.
    When `check_emission=False`, skips greedy generation (`emission=None`) for
    fast intermediate sweeps while keeping exact teacher-forced probabilities.
    Inputs: `model`, `tok`, `states`, `m_read`, `gen_tokens`, `check_emission`.
    Returns dict `{A_own, O_own, S_own, emission, word_mass}`."""
    word_lists = [s["words"] for s in states]
    logp, _, mass = R.score_states(model, tok, word_lists)
    em = R2._greedy_emission(model, tok, word_lists, int(gen_tokens)) if check_emission else None
    return _metrics_from_score(logp, mass, states, m_read, emission=em)


# ---------------------------------------------------------------- Tool 1: ablation

def _key_layer_idx(key):
    """Extract integer layer index from a LoRA parameter key (`layers.<l>.` or
    `blocks.<l>.`). Inputs: `key` str. Returns int or None."""
    m = _LAYER_KEY_RE.search(key)
    return int(m.group(1)) if m else None


def _mask_lora_B(sd, zero_layers):
    """Return a state dict with `lora_B` tensors zeroed on layers in `zero_layers`.
    Inputs: `sd` `{name: Tensor}`, `zero_layers` set of ints. Returns new dict."""
    return {
        k: (torch.zeros_like(v) if (k.endswith(".lora_B") and _key_layer_idx(k) in zero_layers) else v)
        for k, v in sd.items()
    }


def _layer_blocks(n_layers):
    """Build contiguous layer block definitions (`early/mid/late` thirds,
    `q0..q3` quarters, and `first_half`/`second_half`).
    Inputs: `n_layers` int. Returns list of `(name, layer_indices)` pairs."""
    blocks = []
    for name, n_parts, idx in (
        ("early", 3, 0), ("mid", 3, 1), ("late", 3, 2),
        ("q0", 4, 0), ("q1", 4, 1), ("q2", 4, 2), ("q3", 4, 3),
        ("first_half", 2, 0), ("second_half", 2, 1),
    ):
        lo = (idx * n_layers) // n_parts
        hi = ((idx + 1) * n_layers) // n_parts
        if hi > lo:
            blocks.append((name, list(range(lo, hi))))
    return blocks


@torch.no_grad()
def run_tool1_ablation(
    model,
    tok,
    p10_sd,
    cfg,
    states,
    p10_base,
    m_read=10,
    gen_tokens=16,
):
    """Tool 1: per-layer LoRA `lora_B` ablation in `P10`, contiguous block
    ablations, and greedy necessary / sufficient layer sets.
    Inputs: `model`, `tok`, `p10_sd`, `cfg`, `states`, `p10_base` baseline dict,
    `m_read`, `gen_tokens`.
    Returns dict `{per_layer, blocks, necessary_set, sufficient_set}`."""
    n_layers = len(find_layers(model))
    all_layers = set(range(n_layers))
    I2.mount_adapter(model, p10_sd, cfg)
    base_S = p10_base["S_own"]
    base_A = p10_base["A_own"]

    # Single-layer leave-one-out sweep (fast probability pass, real emission on best hit).
    per_layer = []
    for l in range(n_layers):
        load_lora_state_dict(model, _mask_lora_B(p10_sd, {l}))
        res = fast_eval_std(model, tok, states, m_read=m_read, gen_tokens=gen_tokens, check_emission=False)
        per_layer.append({
            "layer": l,
            **res,
            "drop_S": round(base_S - res["S_own"], 6),
            "drop_A": round(base_A - res["A_own"], 6),
        })
    if per_layer:
        best_l = max(per_layer, key=lambda x: (x["drop_S"], -x["layer"]))["layer"]
        load_lora_state_dict(model, _mask_lora_B(p10_sd, {best_l}))
        best_res = fast_eval_std(model, tok, states, m_read=m_read, gen_tokens=gen_tokens, check_emission=True)
        per_layer[best_l]["emission"] = best_res["emission"]

    # Contiguous block ablations (always evaluate real emission).
    blocks = {}
    for name, layer_list in _layer_blocks(n_layers):
        load_lora_state_dict(model, _mask_lora_B(p10_sd, set(layer_list)))
        res = fast_eval_std(model, tok, states, m_read=m_read, gen_tokens=gen_tokens, check_emission=True)
        blocks[name] = {
            "layers": layer_list,
            "n_layers": len(layer_list),
            **res,
            "drop_S": round(base_S - res["S_own"], 6),
            "drop_A": round(base_A - res["A_own"], 6),
        }

    # Rank layers by single-layer drop_S descending (ties -> lower layer).
    ranked = [e["layer"] for e in sorted(per_layer, key=lambda x: (-x["drop_S"], x["layer"]))]

    # Greedy necessary set: zero top-1, top-2, ... until S_own <= 0.15
    # (and drop_S >= 0.50 when baseline S_own >= 0.50).
    nec_trace = []
    nec_layers = list(ranked)
    for k in range(1, len(ranked) + 1):
        cand = ranked[:k]
        load_lora_state_dict(model, _mask_lora_B(p10_sd, set(cand)))
        res = fast_eval_std(model, tok, states, m_read=m_read, gen_tokens=gen_tokens, check_emission=False)
        drop_s = round(base_S - res["S_own"], 6)
        nec_trace.append({
            "k": k,
            "layers": list(cand),
            "A_own": res["A_own"],
            "O_own": res["O_own"],
            "S_own": res["S_own"],
            "drop_S": drop_s,
        })
        if res["S_own"] <= 0.15 and (drop_s >= 0.50 or base_S < 0.50):
            nec_layers = list(cand)
            break
    load_lora_state_dict(model, _mask_lora_B(p10_sd, set(nec_layers)))
    nec_final = fast_eval_std(model, tok, states, m_read=m_read, gen_tokens=gen_tokens, check_emission=True)
    nec_drop_s = round(base_S - nec_final["S_own"], 6)
    necessary_set = {
        "layers": nec_layers,
        "k": len(nec_layers),
        "reached_bar": bool(
            nec_drop_s >= 0.50
            and nec_final["emission"] is not None
            and nec_final["emission"] >= 0.90
        ),
        **nec_final,
        "drop_S": nec_drop_s,
        "drop_A": round(base_A - nec_final["A_own"], 6),
        "trace": nec_trace,
    }

    # Greedy sufficient set: from zeroed adapter, restore top-1, top-2, ... until A_own >= 0.50 & O_own <= 0.15.
    suf_trace = []
    suf_layers = list(ranked)
    for k in range(1, len(ranked) + 1):
        cand = ranked[:k]
        load_lora_state_dict(model, _mask_lora_B(p10_sd, all_layers - set(cand)))
        res = fast_eval_std(model, tok, states, m_read=m_read, gen_tokens=gen_tokens, check_emission=False)
        suf_trace.append({
            "k": k,
            "layers": list(cand),
            "A_own": res["A_own"],
            "O_own": res["O_own"],
            "S_own": res["S_own"],
        })
        if res["A_own"] >= 0.50 and res["O_own"] <= 0.15:
            suf_layers = list(cand)
            break
    load_lora_state_dict(model, _mask_lora_B(p10_sd, all_layers - set(suf_layers)))
    suf_final = fast_eval_std(model, tok, states, m_read=m_read, gen_tokens=gen_tokens, check_emission=True)
    sufficient_set = {
        "layers": suf_layers,
        "k": len(suf_layers),
        "reached_bar": bool(
            suf_final["A_own"] >= 0.50
            and suf_final["O_own"] <= 0.15
            and suf_final["emission"] is not None
            and suf_final["emission"] >= 0.90
        ),
        **suf_final,
        "trace": suf_trace,
    }

    load_lora_state_dict(model, p10_sd)
    return {
        "per_layer": per_layer,
        "blocks": blocks,
        "necessary_set": necessary_set,
        "sufficient_set": sufficient_set,
    }


# ---------------------------------------------------------------- Tool 2: CPU SVD

def _svd_lora_pair(A, B, scale):
    """Exact singular values and top left singular vector of `scale * (B @ A)`
    via thin QR of `B` and `A.T` + `r x r` SVD (O(d * r^2) on CPU).
    Inputs: `A` `[r, d_in]`, `B` `[d_out, r]`, `scale` float.
    Returns `(metrics_dict, u0_unit_or_None)`."""
    Bf = B.detach().to(device="cpu", dtype=torch.float32)
    Af = A.detach().to(device="cpu", dtype=torch.float32)
    Qb, Rb = torch.linalg.qr(Bf, mode="reduced")
    _, Ra = torch.linalg.qr(Af.T, mode="reduced")
    core = float(scale) * (Rb @ Ra.T)
    Uc, s, _ = torch.linalg.svd(core, full_matrices=False)

    s2 = s.pow(2)
    s2_sum = float(s2.sum())
    if s2_sum <= 1e-24:
        return {
            "frob": 0.0,
            "eff_rank": 0.0,
            "top1_share": 0.0,
            "top2_share": 0.0,
            "top4_share": 0.0,
            "s_top4": [0.0] * min(4, int(s.numel())),
        }, None

    s4_sum = float(s2.pow(2).sum())
    u0 = Qb @ Uc[:, 0]
    u0_norm = float(u0.norm())
    u0 = (u0 / u0_norm) if u0_norm > 0 else None
    metrics = {
        "frob": round(math.sqrt(s2_sum), 6),
        "eff_rank": round((s2_sum ** 2) / s4_sum, 6) if s4_sum > 0 else 0.0,
        "top1_share": round(float(s2[0]) / s2_sum, 6),
        "top2_share": round(float(s2[:2].sum()) / s2_sum, 6),
        "top4_share": round(float(s2[:4].sum()) / s2_sum, 6),
        "s_top4": [round(float(x), 6) for x in s[:4].tolist()],
    }
    return metrics, u0


def _frob_cos_lora(A1, B1, A2, B2, frob1, frob2, scale):
    """Exact Frobenius cosine similarity between `scale*(B1@A1)` and `scale*(B2@A2)`
    without materializing the full `[d_out, d_in]` matrices.
    Inputs: LoRA factors, Frobenius norms, `scale`. Returns float in `[-1, 1]`."""
    denom = float(frob1) * float(frob2)
    if denom <= 1e-24:
        return 0.0
    b_dot = B1.float().T @ B2.float()
    a_dot = A1.float() @ A2.float().T
    inner = (float(scale) ** 2) * float((b_dot * a_dot).sum())
    return max(-1.0, min(1.0, inner / denom))


def _extract_lora_pairs(sd):
    """Index `(A, B)` fp32 CPU tensors in `sd` by `(proj, layer)` for `q_proj` / `v_proj`.
    Inputs: `sd` state dict. Returns `{'q_proj': {l: (A, B)}, 'v_proj': {l: (A, B)}}`."""
    pairs = {"q_proj": {}, "v_proj": {}}
    for k, v in sd.items():
        if not k.endswith(".lora_A"):
            continue
        l = _key_layer_idx(k)
        if l is None:
            continue
        stem = k[:-len(".lora_A")]
        proj = stem.rsplit(".", 1)[-1]
        b_key = f"{stem}.lora_B"
        if proj in pairs and b_key in sd:
            pairs[proj][l] = (
                v.detach().to(device="cpu", dtype=torch.float32),
                sd[b_key].detach().to(device="cpu", dtype=torch.float32),
            )
    return pairs


def run_tool2_svd(build_dir, by_cell, cfg, cells=SVD_CELLS):
    """Tool 2: pure-CPU exact SVD of `(alpha/r) * (B @ A)` across available cells
    plus per-layer `|u_0(cell) . u_0(P10)|` alignment for `q_proj` and `v_proj`.
    Inputs: `build_dir` path, `by_cell` `{cell: row}`, `cfg` dict, `cells` tuple.
    Returns dict `{cells, alignment_vs_P10}`."""
    scale = float(cfg["lora_alpha"]) / float(cfg["lora_r"])
    cells_out = {}
    u0_map = {}
    raw_pairs = {}
    frob_map = {}

    for cell in cells:
        if cell not in by_cell:
            continue
        sd = I2.load_verified_adapter(build_dir, by_cell[cell])
        pairs = _extract_lora_pairs(sd)
        raw_pairs[cell] = pairs
        u0_map[cell] = {"q_proj": {}, "v_proj": {}}
        frob_map[cell] = {"q_proj": {}, "v_proj": {}}

        proj_rows = {}
        sq_total = 0.0
        layer_ids = set()
        for proj in ("q_proj", "v_proj"):
            rows = []
            for l in sorted(pairs[proj]):
                layer_ids.add(l)
                A, B = pairs[proj][l]
                m, u0 = _svd_lora_pair(A, B, scale)
                rows.append({"layer": l, **m})
                u0_map[cell][proj][l] = u0
                frob_map[cell][proj][l] = m["frob"]
                sq_total += m["frob"] ** 2
            proj_rows[proj] = rows

        cells_out[cell] = {
            "n_layers": len(layer_ids),
            "total_frob": round(math.sqrt(sq_total), 6),
            "q_proj": proj_rows["q_proj"],
            "v_proj": proj_rows["v_proj"],
        }

    alignment_vs_P10 = {}
    if "P10" in cells_out:
        for cell in cells_out:
            if cell == "P10":
                continue
            q_cos, v_cos = [], []
            q_frob_cos, v_frob_cos = [], []
            for proj, cos_list, fcos_list in (
                ("q_proj", q_cos, q_frob_cos),
                ("v_proj", v_cos, v_frob_cos),
            ):
                common = sorted(set(u0_map["P10"][proj]) & set(u0_map[cell][proj]))
                for l in common:
                    u_p = u0_map["P10"][proj][l]
                    u_c = u0_map[cell][proj][l]
                    cos_val = abs(float(torch.dot(u_p, u_c))) if (u_p is not None and u_c is not None) else 0.0
                    cos_list.append(round(cos_val, 6))
                    A1, B1 = raw_pairs["P10"][proj][l]
                    A2, B2 = raw_pairs[cell][proj][l]
                    fc = _frob_cos_lora(
                        A1, B1, A2, B2,
                        frob_map["P10"][proj][l], frob_map[cell][proj][l], scale,
                    )
                    fcos_list.append(round(fc, 6))
            both = q_cos + v_cos
            both_f = q_frob_cos + v_frob_cos
            alignment_vs_P10[cell] = {
                "q_proj": q_cos,
                "v_proj": v_cos,
                "q_proj_mean": round(st.fmean(q_cos), 6) if q_cos else None,
                "v_proj_mean": round(st.fmean(v_cos), 6) if v_cos else None,
                "mean": round(st.fmean(both), 6) if both else None,
                "frob_cos_q_proj": q_frob_cos,
                "frob_cos_v_proj": v_frob_cos,
                "frob_cos_mean": round(st.fmean(both_f), 6) if both_f else None,
            }

    return {
        "cells": cells_out,
        "alignment_vs_P10": alignment_vs_P10,
    }


# ---------------------------------------------------------------- span & prompt helpers

def _find_subseq(seq, sub):
    """Find the first starting index of `sub` inside `seq`, or -1 if absent.
    Inputs: sequences `seq`, `sub`. Returns int index."""
    n, m = len(seq), len(sub)
    if m == 0 or m > n:
        return -1
    for i in range(n - m + 1):
        if seq[i:i + m] == sub:
            return i
    return -1


def _verify_word_span(tok, p_ids, span, target_word):
    """Check that `p_ids[span[0]:span[1]]` corresponds to `target_word` via
    decoded text or exact bare token IDs (supporting `CharTokenizer`).
    Inputs: `tok`, `p_ids` list[int], `span` `(start, end)`, `target_word` str.
    Returns bool."""
    s0, s1 = span
    if not (0 <= s0 < s1 <= len(p_ids)):
        return False
    sub = p_ids[s0:s1]
    bare = R.bare_ids(tok, target_word)
    if sub == bare or _find_subseq(sub, bare) >= 0:
        return True
    try:
        decoded = tok.decode(sub, skip_special_tokens=True)
    except Exception:
        decoded = ""
    return target_word.lower() in decoded.lower()


def locate_word_span(tok, prompt_text, target_word):
    """Locate the exact `(start_idx, end_idx)` token span of `target_word`
    within the `"Items: ..."` line of `prompt_text`.
    Uses fast-tokenizer `offset_mapping` when available, prefix-tokenization
    alignment otherwise, and token-ID subsequence fallback for BPE/CharTokenizer.
    Inputs: `tok`, `prompt_text` str, `target_word` str.
    Returns `(start_idx, end_idx)` into `tok(prompt_text, add_special_tokens=False)['input_ids']`."""
    p_ids = tok(prompt_text, add_special_tokens=False)["input_ids"]
    items_pos = prompt_text.find("Items:")
    search_start = items_pos if items_pos >= 0 else 0
    line_end = prompt_text.find("\n", search_start)
    if line_end < 0:
        line_end = len(prompt_text)

    m = re.search(rf"\b{re.escape(target_word)}\b", prompt_text[search_start:line_end])
    if m is None:
        idx = prompt_text.find(target_word, search_start, line_end)
        if idx < 0:
            idx = prompt_text.find(target_word)
        if idx < 0:
            raise ValueError(f"target_word {target_word!r} not found in prompt")
        char_start, char_end = idx, idx + len(target_word)
    else:
        char_start = search_start + m.start()
        char_end = search_start + m.end()

    # 1. Fast tokenizer offset_mapping (exact on Qwen3 / HF fast tokenizers).
    try:
        enc = tok(prompt_text, add_special_tokens=False, return_offsets_mapping=True)
        offsets = enc.get("offset_mapping") if isinstance(enc, Mapping) else None
        if offsets is not None and enc.get("input_ids") == p_ids:
            hits = [
                i for i, (a, b) in enumerate(offsets)
                if b > a and b > char_start and a < char_end
            ]
            if hits:
                span = (hits[0], hits[-1] + 1)
                if _verify_word_span(tok, p_ids, span, target_word):
                    return span
    except Exception:
        pass

    # 2. Prefix vs prefix+word tokenization alignment (handles merged spaces/commas).
    pre_ids = tok(prompt_text[:char_start], add_special_tokens=False)["input_ids"]
    pre_word_ids = tok(prompt_text[:char_end], add_special_tokens=False)["input_ids"]
    div = 0
    limit = min(len(pre_ids), len(pre_word_ids))
    while div < limit and pre_ids[div] == pre_word_ids[div]:
        div += 1
    end_idx = len(pre_word_ids)
    # Handle BPE merging the trailing comma/period into the last subtoken of the word.
    while end_idx < len(p_ids) and end_idx > div and p_ids[end_idx - 1] != pre_word_ids[-1]:
        if _verify_word_span(tok, p_ids, (div, end_idx), target_word):
            break
        end_idx += 1
    if 0 <= div < end_idx <= len(p_ids) and _verify_word_span(tok, p_ids, (div, end_idx), target_word):
        return (div, end_idx)

    # 3. Token-ID subsequence fallback (spaced or bare).
    for cand in (
        tok(" " + target_word, add_special_tokens=False)["input_ids"],
        R.bare_ids(tok, target_word),
    ):
        pos = _find_subseq(p_ids, cand)
        if pos >= 0:
            return (pos, pos + len(cand))

    # Best-effort prefix slice if verification could not confirm.
    return (min(div, len(p_ids) - 1), min(max(end_idx, div + 1), len(p_ids)))


def _build_prompt_batch(tok, states):
    """Build right-padded prompt tensors and token metadata for `states`.
    Inputs: `tok`, `states` list of `{d, roles, words}`.
    Returns dict `{prompts, p_ids, prompt_lens, ids, att, word_lists}`."""
    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    word_lists = [s["words"] for s in states]
    prompts = [R.chat(tok, w) for w in word_lists]
    p_ids = [tok(p, add_special_tokens=False)["input_ids"] for p in prompts]
    prompt_lens = [len(ids) for ids in p_ids]
    width = max(prompt_lens)
    ids = torch.full((len(states), width), pad, dtype=torch.long)
    att = torch.zeros_like(ids)
    for b, seq in enumerate(p_ids):
        ids[b, :len(seq)] = torch.tensor(seq, dtype=torch.long)
        att[b, :len(seq)] = 1
    return {
        "prompts": prompts,
        "p_ids": p_ids,
        "prompt_lens": prompt_lens,
        "ids": ids,
        "att": att,
        "word_lists": word_lists,
    }


def _greedy_left_offsets(tok, prompts, p_ids):
    """Compute per-prompt starting token offset and total width for `R.greedy`'s
    left-padded batch so patching hooks align cleanly during generation.
    Inputs: `tok`, `prompts`, `p_ids`. Returns `(left_offsets, prefill_width)`."""
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    enc = tok(prompts, return_tensors="pt", padding=True, padding_side="left")
    enc_ids = enc["input_ids"]
    width = int(enc_ids.shape[1])
    offsets = []
    for b, pid in enumerate(p_ids):
        pos = _find_subseq(enc_ids[b].tolist(), pid)
        offsets.append(pos if pos >= 0 else max(0, width - len(pid)))
    return offsets, width


def _select_emission_candidates(rows, is_nec, top_k=3):
    """Select top-`top_k` sweep entries by `drop_S` (necessity) or `gain_S`
    (sufficiency), plus the best entry satisfying `O_own <= 0.15` for sufficiency.
    Inputs: `rows` list of metric dicts, `is_nec` bool, `top_k` int.
    Returns list of candidate dicts in descending score order."""
    if not rows:
        return []
    metric = "drop_S" if is_nec else "gain_S"
    ranked = sorted(
        rows,
        key=lambda x: (-x[metric], x.get("layer", 0), x.get("head", 0)),
    )
    selected = list(ranked[:top_k])
    if not is_nec:
        sel_ids = {id(r) for r in selected}
        for r in ranked:
            if r.get("O_own") is not None and r["O_own"] <= 0.15:
                if id(r) not in sel_ids:
                    selected.append(r)
                break
    return selected


def _pick_best_candidate(cands, is_nec):
    """Pick the top-scoring candidate in `cands` passing the §25.4/§25a causal
    bar, or `cands[0]` if none passes.
    Inputs: non-empty `cands` list (descending score order), `is_nec` bool.
    Returns chosen candidate dict."""
    for c in cands:
        em = c.get("emission")
        if em is None or em < 0.90:
            continue
        if is_nec:
            if c.get("drop_S") is not None and c["drop_S"] >= 0.50:
                return c
        else:
            if (
                c.get("gain_S") is not None and c["gain_S"] >= 0.40
                and c.get("O_own") is not None and c["O_own"] <= 0.15
            ):
                return c
    return cands[0]


# ---------------------------------------------------------------- Tool 3: residual patching

@torch.no_grad()
def _cache_all_layer_residuals(model, pbatch):
    """Cache residual outputs `[B, width, H]` for every layer in one forward pass.
    Inputs: `model`, `pbatch` from `_build_prompt_batch`.
    Returns list of `n_layers` CPU tensors `[B, width, H]`."""
    layers = find_layers(model)
    cached = [None] * len(layers)
    hooks = []

    def make_hook(idx):
        def hook(_m, _inp, out):
            cached[idx] = _out_tensor(out).detach().cpu()
            return out
        return hook

    for l, layer in enumerate(layers):
        hooks.append(layer.register_forward_hook(make_hook(l)))
    dev = next(model.parameters()).device
    try:
        model(input_ids=pbatch["ids"].to(dev), attention_mask=pbatch["att"].to(dev))
    finally:
        for h in hooks:
            h.remove()
    return cached


@torch.no_grad()
def _eval_with_residual_patch(
    model,
    tok,
    states,
    pbatch,
    layer_idx,
    cached_layer,
    site,
    t_spans,
    m_read,
    gen_tokens,
    check_emission=False,
    greedy_meta=None,
):
    """Evaluate `states` with `layers[layer_idx]` residual patched from
    `cached_layer` at `site` (`'T'` span or `'last'` prompt token).
    Inputs: `model`, `tok`, `states`, `pbatch`, `layer_idx`, `cached_layer`,
    `site`, `t_spans`, `m_read`, `gen_tokens`, `check_emission`, `greedy_meta`.
    Returns `{A_own, O_own, S_own, emission, word_mass}`."""
    layer = find_layers(model)[layer_idx]
    word_lists = pbatch["word_lists"]
    prompt_lens = pbatch["prompt_lens"]
    B = len(states)
    k = len(word_lists[0])

    def score_hook(_m, _inp, out):
        h = _out_tensor(out)
        if h.shape[0] != B * k:
            return out
        new_h = h.clone()
        src = cached_layer.to(device=h.device, dtype=h.dtype)
        for b in range(B):
            lo, hi = b * k, (b + 1) * k
            if site == "T":
                s0, s1 = t_spans[b]
                new_h[lo:hi, s0:s1, :] = src[b, s0:s1, :].unsqueeze(0)
            else:
                last = prompt_lens[b] - 1
                new_h[lo:hi, last, :] = src[b, last, :].unsqueeze(0)
        return _replace_out_tensor(out, new_h)

    hk = layer.register_forward_hook(score_hook)
    try:
        logp, _, mass = R.score_states(model, tok, word_lists)
    finally:
        hk.remove()

    em = None
    if check_emission:
        left_offsets, prefill_width = (
            greedy_meta if greedy_meta is not None
            else _greedy_left_offsets(tok, pbatch["prompts"], pbatch["p_ids"])
        )

        def greedy_hook(_m, _inp, out):
            h = _out_tensor(out)
            if h.shape[0] != B or h.shape[1] < prefill_width:
                return out
            new_h = h.clone()
            src = cached_layer.to(device=h.device, dtype=h.dtype)
            for b in range(B):
                off = left_offsets[b]
                if site == "T":
                    s0, s1 = t_spans[b]
                    new_h[b, off + s0:off + s1, :] = src[b, s0:s1, :]
                else:
                    last = prompt_lens[b] - 1
                    new_h[b, off + last, :] = src[b, last, :]
            return _replace_out_tensor(out, new_h)

        hk_g = layer.register_forward_hook(greedy_hook)
        try:
            em = R2._greedy_emission(model, tok, word_lists, int(gen_tokens))
        finally:
            hk_g.remove()

    return _metrics_from_score(logp, mass, states, m_read, emission=em)


@torch.no_grad()
def run_tool3_patch(
    model,
    tok,
    p10_sd,
    b_sd,
    cfg,
    states,
    p10_base,
    b_base,
    m_read=10,
    gen_tokens=16,
):
    """Tool 3: bidirectional residual patching across all layers at both `T`'s
    exact token span and the last prompt token (`B -> P10` and `P10 -> B`).
    Inputs: `model`, `tok`, `p10_sd`, `b_sd`, `cfg`, `states`, `p10_base`,
    `b_base`, `m_read`, `gen_tokens`.
    Returns dict `{T_span_ok, B_to_P10_T, P10_to_B_T, B_to_P10_last, P10_to_B_last, best}`."""
    n_layers = len(find_layers(model))
    pbatch = _build_prompt_batch(tok, states)
    t_spans = [
        locate_word_span(tok, p, s["words"][s["roles"].index("T")])
        for p, s in zip(pbatch["prompts"], states)
    ]
    t_span_ok = all(
        _verify_word_span(tok, pid, sp, s["words"][s["roles"].index("T")])
        for pid, sp, s in zip(pbatch["p_ids"], t_spans, states)
    )
    greedy_meta = _greedy_left_offsets(tok, pbatch["prompts"], pbatch["p_ids"])

    # Cache all layer residuals for P10 and B (1 forward pass each).
    I2.mount_adapter(model, p10_sd, cfg)
    cache_p10 = _cache_all_layer_residuals(model, pbatch)
    load_lora_state_dict(model, b_sd)
    cache_b = _cache_all_layer_residuals(model, pbatch)

    p10_S, p10_A = p10_base["S_own"], p10_base["A_own"]
    b_S, b_A = b_base["S_own"], b_base["A_own"]

    # Necessity sweeps: B -> P10 at T span and last prompt token.
    load_lora_state_dict(model, p10_sd)
    b_to_p10_T, b_to_p10_last = [], []
    for l in range(n_layers):
        r_t = _eval_with_residual_patch(
            model, tok, states, pbatch, l, cache_b[l], "T", t_spans,
            m_read, gen_tokens, check_emission=False, greedy_meta=greedy_meta,
        )
        b_to_p10_T.append({
            "layer": l, **r_t,
            "drop_S": round(p10_S - r_t["S_own"], 6),
            "drop_A": round(p10_A - r_t["A_own"], 6),
        })
        r_l = _eval_with_residual_patch(
            model, tok, states, pbatch, l, cache_b[l], "last", t_spans,
            m_read, gen_tokens, check_emission=False, greedy_meta=greedy_meta,
        )
        b_to_p10_last.append({
            "layer": l, **r_l,
            "drop_S": round(p10_S - r_l["S_own"], 6),
            "drop_A": round(p10_A - r_l["A_own"], 6),
        })

    # Re-evaluate real emission on top-3 layers of each B -> P10 sweep.
    best = {}
    for key, rows, site in (
        ("B_to_P10_T", b_to_p10_T, "T"),
        ("B_to_P10_last", b_to_p10_last, "last"),
    ):
        cands = _select_emission_candidates(rows, is_nec=True, top_k=3)
        for cand in cands:
            cand_em = _eval_with_residual_patch(
                model, tok, states, pbatch, cand["layer"], cache_b[cand["layer"]], site,
                t_spans, m_read, gen_tokens, check_emission=True, greedy_meta=greedy_meta,
            )
            cand["emission"] = cand_em["emission"]
        if cands:
            best[key] = dict(_pick_best_candidate(cands, is_nec=True))

    # Sufficiency sweeps: P10 -> B at T span and last prompt token.
    load_lora_state_dict(model, b_sd)
    p10_to_b_T, p10_to_b_last = [], []
    for l in range(n_layers):
        r_t = _eval_with_residual_patch(
            model, tok, states, pbatch, l, cache_p10[l], "T", t_spans,
            m_read, gen_tokens, check_emission=False, greedy_meta=greedy_meta,
        )
        p10_to_b_T.append({
            "layer": l, **r_t,
            "gain_S": round(r_t["S_own"] - b_S, 6),
            "gain_A": round(r_t["A_own"] - b_A, 6),
        })
        r_l = _eval_with_residual_patch(
            model, tok, states, pbatch, l, cache_p10[l], "last", t_spans,
            m_read, gen_tokens, check_emission=False, greedy_meta=greedy_meta,
        )
        p10_to_b_last.append({
            "layer": l, **r_l,
            "gain_S": round(r_l["S_own"] - b_S, 6),
            "gain_A": round(r_l["A_own"] - b_A, 6),
        })

    # Re-evaluate real emission on top-3 layers (+ best O_own <= 0.15) of each P10 -> B sweep.
    for key, rows, site in (
        ("P10_to_B_T", p10_to_b_T, "T"),
        ("P10_to_B_last", p10_to_b_last, "last"),
    ):
        cands = _select_emission_candidates(rows, is_nec=False, top_k=3)
        for cand in cands:
            cand_em = _eval_with_residual_patch(
                model, tok, states, pbatch, cand["layer"], cache_p10[cand["layer"]], site,
                t_spans, m_read, gen_tokens, check_emission=True, greedy_meta=greedy_meta,
            )
            cand["emission"] = cand_em["emission"]
        if cands:
            best[key] = dict(_pick_best_candidate(cands, is_nec=False))

    return {
        "T_span_ok": bool(t_span_ok),
        "B_to_P10_T": b_to_p10_T,
        "P10_to_B_T": p10_to_b_T,
        "B_to_P10_last": b_to_p10_last,
        "P10_to_B_last": p10_to_b_last,
        "best": best,
    }


# ---------------------------------------------------------------- Tool 4: attention & heads

def select_top_layers(n_layers, tool1_res=None, tool3_res=None, top_k_layers=4):
    """Select up to `top_k_layers` distinct layer indices combining the top hits
    from Tool 1 (`drop_S`) and Tool 3 (`B_to_P10_T` / `P10_to_B_T`), with an
    evenly-spaced fallback if neither ran.
    Inputs: `n_layers` int, optional `tool1_res`, `tool3_res`, `top_k_layers`.
    Returns list of int layer indices."""
    k = min(int(top_k_layers), int(n_layers))
    if k <= 0:
        return []
    picks = []
    if tool1_res and tool1_res.get("per_layer"):
        ranked1 = sorted(tool1_res["per_layer"], key=lambda x: (-x["drop_S"], x["layer"]))
        picks.extend(e["layer"] for e in ranked1[:2])
    if tool3_res:
        if tool3_res.get("B_to_P10_T"):
            ranked3a = sorted(tool3_res["B_to_P10_T"], key=lambda x: (-x["drop_S"], x["layer"]))
            picks.extend(e["layer"] for e in ranked3a[:2])
        if tool3_res.get("P10_to_B_T"):
            ranked3b = sorted(tool3_res["P10_to_B_T"], key=lambda x: (-x["gain_S"], x["layer"]))
            picks.extend(e["layer"] for e in ranked3b[:2])
    dedup = list(dict.fromkeys(picks))
    if len(dedup) < k:
        # Fill from remaining Tool 1 / Tool 3 rankings, then evenly across layers.
        if tool1_res and tool1_res.get("per_layer"):
            for e in sorted(tool1_res["per_layer"], key=lambda x: (-x["drop_S"], x["layer"])):
                if e["layer"] not in dedup:
                    dedup.append(e["layer"])
        if len(dedup) < k:
            for i in range(k):
                cand = ((i + 1) * n_layers) // (k + 1)
                if cand not in dedup:
                    dedup.append(cand)
            for l in range(n_layers):
                if len(dedup) >= k:
                    break
                if l not in dedup:
                    dedup.append(l)
    return dedup[:k]


def _find_o_proj(layer):
    """Return `layer.self_attn.o_proj` (or `layer.o_proj`) if present, else None."""
    attn = getattr(layer, "self_attn", None)
    if attn is not None and hasattr(attn, "o_proj"):
        return attn.o_proj
    return getattr(layer, "o_proj", None)


def _get_num_heads(model, layer, o_proj):
    """Determine attention head count for `o_proj` on `model`/`layer`, or None."""
    n_heads = getattr(getattr(model, "config", None), "num_attention_heads", None)
    if n_heads is None:
        attn = getattr(layer, "self_attn", None)
        n_heads = getattr(attn, "num_heads", None) or getattr(layer, "num_heads", None)
    if n_heads is None:
        return None
    n_heads = int(n_heads)
    in_feat = getattr(o_proj, "in_features", None)
    if n_heads <= 0 or (in_feat is not None and in_feat % n_heads != 0):
        return None
    return n_heads


@torch.no_grad()
def _measure_attn_to_T(model, pbatch, t_spans, dd_spans):
    """Run one prompt-only forward pass with `output_attentions=True` and record
    per-layer mean last-prompt-token attention to `T`'s span vs `Dd`'s span.
    Inputs: `model`, `pbatch`, `t_spans`, `dd_spans`.
    Returns `(available_bool, per_layer_list_or_None)`."""
    dev = next(model.parameters()).device
    try:
        out = model(
            input_ids=pbatch["ids"].to(dev),
            attention_mask=pbatch["att"].to(dev),
            output_attentions=True,
        )
    except TypeError:
        return False, None
    attns = getattr(out, "attentions", None)
    if not attns or any(a is None for a in attns):
        return False, None

    prompt_lens = pbatch["prompt_lens"]
    B = len(prompt_lens)
    rows = []
    for l, a_l in enumerate(attns):
        t_vals, dd_vals = [], []
        for b in range(B):
            q_pos = prompt_lens[b] - 1
            w = a_l[b, :, q_pos, :].float()  # [n_heads, seq]
            t0, t1 = t_spans[b]
            d0, d1 = dd_spans[b]
            t_vals.append(float(w[:, t0:t1].sum(dim=-1).mean()))
            dd_vals.append(float(w[:, d0:d1].sum(dim=-1).mean()))
        mean_t = st.fmean(t_vals)
        mean_dd = st.fmean(dd_vals)
        rows.append({
            "layer": l,
            "attn_T": round(mean_t, 6),
            "attn_Dd": round(mean_dd, 6),
            "diff": round(mean_t - mean_dd, 6),
        })
    return True, rows


@torch.no_grad()
def _cache_o_proj_inputs(model, pbatch, target_layers, n_heads_by_layer):
    """Cache `o_proj` pre-hook inputs reshaped to `[B, width, n_heads, head_dim]`
    for each layer in `target_layers` in one forward pass.
    Inputs: `model`, `pbatch`, `target_layers`, `n_heads_by_layer`.
    Returns `{layer: CPU Tensor [B, width, n_heads, head_dim]}`."""
    layers = find_layers(model)
    cached = {}
    hooks = []

    def make_pre_hook(l_idx, nh):
        def hook(_m, args):
            x = args[0].detach().cpu().contiguous()
            B, S, D = x.shape
            cached[l_idx] = x.view(B, S, nh, D // nh)
            return None
        return hook

    for l in target_layers:
        o_proj = _find_o_proj(layers[l])
        hooks.append(o_proj.register_forward_pre_hook(make_pre_hook(l, n_heads_by_layer[l])))

    dev = next(model.parameters()).device
    try:
        model(input_ids=pbatch["ids"].to(dev), attention_mask=pbatch["att"].to(dev))
    finally:
        for h in hooks:
            h.remove()
    return cached


@torch.no_grad()
def _eval_with_head_patch(
    model,
    tok,
    states,
    pbatch,
    layer_idx,
    head_idx,
    cached_o,
    n_heads,
    m_read,
    gen_tokens,
    check_emission=False,
    greedy_meta=None,
):
    """Evaluate `states` with head `head_idx` of `layers[layer_idx].self_attn.o_proj`
    patched across prompt tokens from `cached_o` (`[B, width, n_heads, head_dim]`).
    Inputs: `model`, `tok`, `states`, `pbatch`, `layer_idx`, `head_idx`, `cached_o`,
    `n_heads`, `m_read`, `gen_tokens`, `check_emission`, `greedy_meta`.
    Returns `{A_own, O_own, S_own, emission, word_mass}`."""
    o_proj = _find_o_proj(find_layers(model)[layer_idx])
    word_lists = pbatch["word_lists"]
    prompt_lens = pbatch["prompt_lens"]
    B = len(states)
    k = len(word_lists[0])

    def score_pre_hook(_m, args):
        x = args[0]
        if x.shape[0] != B * k:
            return None
        new_x = x.contiguous().clone()
        B_tot, S, D = new_x.shape
        xv = new_x.view(B_tot, S, n_heads, D // n_heads)
        src = cached_o[:, :, head_idx, :].to(device=x.device, dtype=x.dtype)
        for b in range(B):
            L_b = prompt_lens[b]
            xv[b * k:(b + 1) * k, :L_b, head_idx, :] = src[b, :L_b, :].unsqueeze(0)
        return (new_x, *args[1:])

    hk = o_proj.register_forward_pre_hook(score_pre_hook)
    try:
        logp, _, mass = R.score_states(model, tok, word_lists)
    finally:
        hk.remove()

    em = None
    if check_emission:
        left_offsets, prefill_width = (
            greedy_meta if greedy_meta is not None
            else _greedy_left_offsets(tok, pbatch["prompts"], pbatch["p_ids"])
        )

        def greedy_pre_hook(_m, args):
            x = args[0]
            if x.shape[0] != B or x.shape[1] < prefill_width:
                return None
            new_x = x.contiguous().clone()
            B_g, S, D = new_x.shape
            xv = new_x.view(B_g, S, n_heads, D // n_heads)
            src = cached_o[:, :, head_idx, :].to(device=x.device, dtype=x.dtype)
            for b in range(B):
                off = left_offsets[b]
                L_b = prompt_lens[b]
                xv[b, off:off + L_b, head_idx, :] = src[b, :L_b, :]
            return (new_x, *args[1:])

        hk_g = o_proj.register_forward_pre_hook(greedy_pre_hook)
        try:
            em = R2._greedy_emission(model, tok, word_lists, int(gen_tokens))
        finally:
            hk_g.remove()

    return _metrics_from_score(logp, mass, states, m_read, emission=em)


@torch.no_grad()
def run_tool4_attention(
    model,
    tok,
    adapters,
    cfg,
    states,
    p10_base,
    b_base,
    top_layers,
    m_read=10,
    gen_tokens=16,
):
    """Tool 4: eager attention mass to `T` vs `Dd` on `P10`, `B`, `S` (and `F`
    when available), plus bidirectional per-head `o_proj` patching on `top_layers`.
    Inputs: `model`, `tok`, `adapters` `{cell: sd}`, `cfg`, `states`, `p10_base`,
    `b_base`, `top_layers`, `m_read`, `gen_tokens`.
    Returns dict `{top_layers, attn_available, attn_to_T, head_patch_available,
    head_patch_B_to_P10, head_patch_P10_to_B}`."""
    pbatch = _build_prompt_batch(tok, states)
    t_spans = [
        locate_word_span(tok, p, s["words"][s["roles"].index("T")])
        for p, s in zip(pbatch["prompts"], states)
    ]
    dd_spans = [
        locate_word_span(tok, p, s["words"][s["roles"].index(f"D{s['d']}")])
        for p, s in zip(pbatch["prompts"], states)
    ]

    # 4a. Attention mass to T vs Dd.
    attn_available = False
    attn_to_T = {}
    I2.mount_adapter(model, adapters["P10"], cfg)
    for cell in ATTN_CELLS:
        if cell not in adapters:
            continue
        load_lora_state_dict(model, adapters[cell])
        ok, rows = _measure_attn_to_T(model, pbatch, t_spans, dd_spans)
        if not ok:
            attn_available = False
            attn_to_T = {}
            break
        attn_available = True
        attn_to_T[cell] = rows

    # 4b. Per-head o_proj patching on top_layers.
    layers = find_layers(model)
    n_heads_by_layer = {}
    head_patch_available = bool(top_layers)
    for l in top_layers:
        o_proj = _find_o_proj(layers[l])
        nh = _get_num_heads(model, layers[l], o_proj) if o_proj is not None else None
        if o_proj is None or nh is None:
            head_patch_available = False
            break
        n_heads_by_layer[l] = nh

    head_patch_B_to_P10 = []
    head_patch_P10_to_B = []
    if head_patch_available:
        greedy_meta = _greedy_left_offsets(tok, pbatch["prompts"], pbatch["p_ids"])
        load_lora_state_dict(model, adapters["P10"])
        cache_p10 = _cache_o_proj_inputs(model, pbatch, top_layers, n_heads_by_layer)
        load_lora_state_dict(model, adapters["B"])
        cache_b = _cache_o_proj_inputs(model, pbatch, top_layers, n_heads_by_layer)

        p10_S, p10_A = p10_base["S_own"], p10_base["A_own"]
        b_S, b_A = b_base["S_own"], b_base["A_own"]

        # B -> P10 per-head sweep.
        load_lora_state_dict(model, adapters["P10"])
        for l in top_layers:
            nh = n_heads_by_layer[l]
            for h in range(nh):
                res = _eval_with_head_patch(
                    model, tok, states, pbatch, l, h, cache_b[l], nh,
                    m_read, gen_tokens, check_emission=False, greedy_meta=greedy_meta,
                )
                head_patch_B_to_P10.append({
                    "layer": l, "head": h, **res,
                    "drop_S": round(p10_S - res["S_own"], 6),
                    "drop_A": round(p10_A - res["A_own"], 6),
                })
        for cand in _select_emission_candidates(head_patch_B_to_P10, is_nec=True, top_k=3):
            cand_em = _eval_with_head_patch(
                model, tok, states, pbatch, cand["layer"], cand["head"],
                cache_b[cand["layer"]], n_heads_by_layer[cand["layer"]],
                m_read, gen_tokens, check_emission=True, greedy_meta=greedy_meta,
            )
            cand["emission"] = cand_em["emission"]

        # P10 -> B per-head sweep.
        load_lora_state_dict(model, adapters["B"])
        for l in top_layers:
            nh = n_heads_by_layer[l]
            for h in range(nh):
                res = _eval_with_head_patch(
                    model, tok, states, pbatch, l, h, cache_p10[l], nh,
                    m_read, gen_tokens, check_emission=False, greedy_meta=greedy_meta,
                )
                head_patch_P10_to_B.append({
                    "layer": l, "head": h, **res,
                    "gain_S": round(res["S_own"] - b_S, 6),
                    "gain_A": round(res["A_own"] - b_A, 6),
                })
        for cand in _select_emission_candidates(head_patch_P10_to_B, is_nec=False, top_k=3):
            cand_em = _eval_with_head_patch(
                model, tok, states, pbatch, cand["layer"], cand["head"],
                cache_p10[cand["layer"]], n_heads_by_layer[cand["layer"]],
                m_read, gen_tokens, check_emission=True, greedy_meta=greedy_meta,
            )
            cand["emission"] = cand_em["emission"]

    return {
        "top_layers": list(top_layers),
        "attn_available": bool(attn_available),
        "attn_to_T": attn_to_T,
        "head_patch_available": bool(head_patch_available),
        "head_patch_B_to_P10": head_patch_B_to_P10,
        "head_patch_P10_to_B": head_patch_P10_to_B,
    }


# ---------------------------------------------------------------- per-seed & runner

def interp_seed_path(out_dir, seed):
    """Canonical per-seed checkpoint path `<out_dir>/interp_seed_<seed:02d>.json`."""
    return Path(out_dir) / f"interp_seed_{int(seed):02d}.json"


def _parse_tools(tools):
    """Normalize `tools` (`'1,2,3,4'`, `'all'`, or iterable of ints/strs) to a
    canonical ordered tuple of strings from `ALL_TOOLS`."""
    if isinstance(tools, str):
        raw = [t.strip() for t in tools.split(",") if t.strip()]
    else:
        raw = [str(t).strip() for t in tools]
    want = set()
    for t in raw:
        if t.lower() == "all":
            want.update(ALL_TOOLS)
        elif t in ALL_TOOLS:
            want.add(t)
        else:
            raise ValueError(f"unknown tool {t!r}; valid: {ALL_TOOLS}")
    if not want:
        raise ValueError("at least one tool must be specified")
    return tuple(t for t in ALL_TOOLS if t in want)


def _seed_sha_snapshot(by_cell, tool_set):
    """Collect `{cell: adapter_sha256}` for every cell relevant to `tool_set`."""
    want_cells = set()
    if tool_set & {"1", "3", "4"}:
        want_cells.update(("P10", "B"))
    if "4" in tool_set:
        want_cells.update(ATTN_CELLS)
    if "2" in tool_set:
        want_cells.update(SVD_CELLS)
    return {c: by_cell[c]["adapter_sha256"] for c in sorted(want_cells) if c in by_cell}


def is_interp_seed_complete(out_dir, seed, tool_set, build_by_cell):
    """Return cached seed row if `<out_dir>/interp_seed_<s:02d>.json` already
    contains all requested `tool_set` outputs with matching adapter sha256s; else None."""
    sp = interp_seed_path(out_dir, seed)
    if not sp.exists():
        return None
    try:
        data = json.loads(sp.read_text())
    except Exception:
        return None
    if not set(tool_set).issubset(set(data.get("tools", []))):
        return None
    saved_sha = data.get("adapter_sha256", {})
    expected_sha = _seed_sha_snapshot(build_by_cell, set(tool_set))
    for c, sha in expected_sha.items():
        if saved_sha.get(c) != sha:
            return None
    row = data.get("row")
    if not isinstance(row, dict):
        return None
    field_map = {
        "1": "tool1_ablation",
        "2": "tool2_svd",
        "3": "tool3_patch",
        "4": "tool4_attention",
    }
    for t in tool_set:
        if row.get(field_map[t]) is None:
            return None
    return row


def run_seed_interp_v2(
    model,
    tok,
    build_dir,
    seed,
    out_dir,
    tools=ALL_TOOLS,
    top_k_layers=4,
    log=print,
):
    """Run requested interpretability tools (1-4) for one seed and write
    `<out_dir>/interp_seed_<seed:02d>.json`.
    Inputs: `model` (None allowed when `tools=('2',)`), `tok`, `build_dir`,
    `seed`, `out_dir`, `tools`, `top_k_layers`, `log`. Returns seed row dict."""
    tool_set = set(_parse_tools(tools))
    need_model = bool(tool_set & {"1", "3", "4"})
    t0 = time.perf_counter()

    seed_data, by_cell = I2.load_seed_build(build_dir, seed)
    cfg = {**R2.CONFIG_V2, **seed_data.get("config", {})}
    roles = seed_data["roles"]
    detours = tuple(cfg.get("detours", R2.CONFIG_V2["detours"]))
    gen_tokens = int(cfg.get("gen_tokens", 16))
    m_read = 10

    tool1_res = None
    tool2_res = None
    tool3_res = None
    tool4_res = None
    baseline = None
    n_layers = None

    if "2" in tool_set:
        tool2_res = run_tool2_svd(build_dir, by_cell, cfg)
        if tool2_res["cells"]:
            first_c = next(iter(tool2_res["cells"].values()))
            n_layers = first_c["n_layers"]

    if need_model:
        for req in ("P10", "B"):
            if req not in by_cell:
                raise KeyError(f"seed {seed:02d} missing required cell {req!r} in {build_dir}")
        n_layers = len(find_layers(model))
        states = R2.read_states_std(roles, detours)
        adapters = {
            "P10": I2.load_verified_adapter(build_dir, by_cell["P10"]),
            "B": I2.load_verified_adapter(build_dir, by_cell["B"]),
        }
        if "4" in tool_set:
            for extra in ("S", "F"):
                if extra in by_cell:
                    adapters[extra] = I2.load_verified_adapter(build_dir, by_cell[extra])

        try:
            I2.mount_adapter(model, adapters["P10"], cfg)
            p10_base = fast_eval_std(model, tok, states, m_read=m_read, gen_tokens=gen_tokens, check_emission=True)
            load_lora_state_dict(model, adapters["B"])
            b_base = fast_eval_std(model, tok, states, m_read=m_read, gen_tokens=gen_tokens, check_emission=True)
            baseline = {"P10": p10_base, "B": b_base}

            if "1" in tool_set:
                tool1_res = run_tool1_ablation(
                    model, tok, adapters["P10"], cfg, states, p10_base,
                    m_read=m_read, gen_tokens=gen_tokens,
                )

            if "3" in tool_set:
                tool3_res = run_tool3_patch(
                    model, tok, adapters["P10"], adapters["B"], cfg, states,
                    p10_base, b_base, m_read=m_read, gen_tokens=gen_tokens,
                )

            if "4" in tool_set:
                top_layers = select_top_layers(
                    n_layers, tool1_res=tool1_res, tool3_res=tool3_res,
                    top_k_layers=top_k_layers,
                )
                tool4_res = run_tool4_attention(
                    model, tok, adapters, cfg, states, p10_base, b_base,
                    top_layers, m_read=m_read, gen_tokens=gen_tokens,
                )
        finally:
            remove_lora(model)

    elapsed = round(time.perf_counter() - t0, 2)
    row = {
        "seed": int(seed),
        "roles": roles,
        "n_layers": n_layers,
        "baseline": baseline,
        "tool1_ablation": tool1_res,
        "tool2_svd": tool2_res,
        "tool3_patch": tool3_res,
        "tool4_attention": tool4_res,
        "seconds": elapsed,
    }

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    checkpoint = {
        "seed": int(seed),
        "tools": sorted(tool_set),
        "build_dir": str(build_dir),
        "adapter_sha256": _seed_sha_snapshot(by_cell, tool_set),
        "row": row,
    }
    interp_seed_path(out_dir, seed).write_text(json.dumps(checkpoint, indent=2))

    parts = [f"interp seed {seed:02d}"]
    if baseline is not None:
        parts.append(f"S(P10)={baseline['P10']['S_own']:+.3f} S(B)={baseline['B']['S_own']:+.3f}")
    if tool1_res is not None:
        nec, suf = tool1_res["necessary_set"], tool1_res["sufficient_set"]
        parts.append(f"T1 nec={nec['k']}({nec['reached_bar']}) suf={suf['k']}({suf['reached_bar']})")
    if tool3_res is not None:
        b3 = tool3_res["best"]
        parts.append(
            f"T3 drop_T={b3['B_to_P10_T']['drop_S']:+.3f}@L{b3['B_to_P10_T']['layer']} "
            f"gain_T={b3['P10_to_B_T']['gain_S']:+.3f}@L{b3['P10_to_B_T']['layer']}"
        )
    if tool4_res is not None:
        parts.append(
            f"T4 attn={tool4_res['attn_available']} heads={tool4_res['head_patch_available']} "
            f"layers={tool4_res['top_layers']}"
        )
    parts.append(f"{elapsed}s")
    log(" ".join(parts))
    return row


def run_interp_v2(
    build_dir,
    out=None,
    seeds=None,
    tools=("1", "2", "3", "4"),
    top_k_layers=4,
    smoke=False,
    resume=False,
    model=None,
    tok=None,
    log=None,
):
    """Programmatic entry point for ENV03 v2 causal interpretability Tools 1-4.
    Inputs: `build_dir`, `out` (defaults to `build_dir`), `seeds` (None = discover
    all `seed_*.json`, str range, or list[int]), `tools` (`'1,2,3,4'` or tuple),
    `top_k_layers` int, `smoke` bool, `resume` bool, optional `model`/`tok`, `log`.
    When `tools=('2',)`, runs 100% on CPU without loading any model.
    Writes per-seed `<out>/interp_seed_<s:02d>.json` and `<out>/interp_v2.json`.
    Returns dict `{out, results_path, seeds, tools, rows}`."""
    say = log or (lambda msg: print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True))
    build_dir = Path(build_dir)
    out_dir = Path(out) if out is not None else build_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    tool_tuple = _parse_tools(tools)
    tool_set = set(tool_tuple)
    need_model = bool(tool_set & {"1", "3", "4"})

    if seeds is None:
        seed_list = I2._discover_seeds(build_dir)
    elif isinstance(seeds, str):
        seed_list = R.parse_seeds(seeds)
    else:
        seed_list = [int(s) for s in seeds]
    if not seed_list:
        raise SystemExit(f"no seed_*.json files found in {build_dir}")
    if smoke:
        seed_list = seed_list[:1]
        top_k_layers = min(int(top_k_layers), 2)

    first_data, _ = I2.load_seed_build(build_dir, seed_list[0])
    cfg = {**R2.CONFIG_V2, **first_data.get("config", {})}

    if need_model:
        if model is None or tok is None:
            model, tok = load_model_for_interp(cfg, need_attn=("4" in tool_set))
            say(f"model resident: {cfg['model_id']} @ {getattr(model.config, '_commit_hash', None)}")
        assert not has_lora(model), "model already has LoRA attached; call remove_lora first"
        dev = str(next(model.parameters()).device)
    else:
        dev = "cpu"

    man = RunManifest(
        experiment="v2_ENV03_interp_v2",
        config={
            "build_dir": str(build_dir),
            "tools": list(tool_tuple),
            "top_k_layers": int(top_k_layers),
            "svd_cells": list(SVD_CELLS),
            "attn_cells": list(ATTN_CELLS),
            "detours": list(cfg.get("detours", R2.CONFIG_V2["detours"])),
        },
        seeds=seed_list,
        model_id=cfg["model_id"],
        device=dev,
        notes=f"causal interp v2 tools={list(tool_tuple)}; smoke={smoke}; resume={resume}.",
    )
    say(f"build_dir={build_dir} seeds={seed_list} tools={list(tool_tuple)} top_k={top_k_layers}")

    all_rows = []
    t0 = time.perf_counter()
    merged_path = out_dir / "interp_v2.json"

    for s in seed_list:
        _, build_by_cell = I2.load_seed_build(build_dir, s)
        cached = (
            is_interp_seed_complete(out_dir, s, tool_set, build_by_cell)
            if resume else None
        )
        if cached is not None:
            say(f"interp seed {s:02d} RESUME skip (verified tools={list(tool_tuple)})")
            all_rows.append(cached)
        else:
            all_rows.append(
                run_seed_interp_v2(
                    model, tok, build_dir, s, out_dir,
                    tools=tool_tuple, top_k_layers=top_k_layers, log=say,
                )
            )
        payload = {
            "manifest": asdict(man),
            "run_id": man.run_id,
            "config_hash": man.config_hash,
            "results": {
                "build_dir": str(build_dir),
                "seeds": seed_list,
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
        "tools": list(tool_tuple),
        "rows": all_rows,
    }


def main(argv=None):
    """CLI entry for ENV03 v2 causal interpretability Tools 1-4."""
    ap = argparse.ArgumentParser(description="ENV03 v2 causal mechanistic interpretability (Tools 1-4)")
    ap.add_argument("--build-dir", required=True, help="directory with seed_XX.json and adapters_v2/")
    ap.add_argument("--out", default=None, help="output directory (defaults to --build-dir)")
    ap.add_argument("--seeds", default=None, help="seed list/ranges (default: all seed_*.json)")
    ap.add_argument("--tools", default="1,2,3,4", help="comma list of tools in {1,2,3,4} or 'all'")
    ap.add_argument("--top-k-layers", type=int, default=4, help="top layers for Tool 4 head patching")
    ap.add_argument("--smoke", action="store_true", help="fast 1-seed smoke run")
    ap.add_argument("--resume", action="store_true", help="skip seeds with verified checkpoints")
    a = ap.parse_args(argv)
    return run_interp_v2(
        build_dir=a.build_dir,
        out=a.out,
        seeds=a.seeds,
        tools=a.tools,
        top_k_layers=a.top_k_layers,
        smoke=a.smoke,
        resume=a.resume,
    )


if __name__ == "__main__":
    main()
