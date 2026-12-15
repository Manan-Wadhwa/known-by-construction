"""End-to-end CPU test suite for the ENV03 v2 pipeline (PLAN §25).

Exercises `run_v2.py`, `instruments_v2.py`, `interp_v2.py`,
`scripts/score_env03_v2.py`, and `env03_v2_run.ipynb` on CPU with a small
Qwen3-like toy transformer (non-square `head_dim != hidden // n_heads`,
`model.model.layers`, `self_attn.{q,k,v,o}_proj`, `output_attentions=True`)
plus `conftest.TinyLM` graceful-fallback checks. Target runtime <= 15s.
"""

from __future__ import annotations

import ast
import collections
import hashlib
import importlib.util
import inspect
import json
import math
import re
import subprocess
import sys
import types
from pathlib import Path

import pytest
import torch
import torch.nn as nn

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_ROOT / "src"))
if str(Path(__file__).resolve().parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent))

from conftest import CharTokenizer, tiny_model  # noqa: E402
from calibration.lora import inject_lora, lora_state_dict, remove_lora  # noqa: E402


def _load(rel, name):
    """Import a repository file at relative path `rel` under module `name`.
    Inputs: `rel` str, `name` str. Returns loaded module object."""
    spec = importlib.util.spec_from_file_location(name, _ROOT / rel)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


R2 = _load("experiments/v2/ENV03_priced_word_world/run_v2.py", "env03_run_v2_t")
I2 = _load("experiments/v2/ENV03_priced_word_world/instruments_v2.py", "env03_inst_v2_t")
IP2 = _load("experiments/v2/ENV03_priced_word_world/interp_v2.py", "env03_interp_v2_t")
SC2 = _load("scripts/score_env03_v2.py", "score_env03_v2_t")
R1 = R2.R


# --------------------------------------------------------------- toy models

class _ToyOutput:
    """Minimal HF-like causal LM output carrying `.logits` and `.attentions`."""

    def __init__(self, logits, attentions=None):
        self.logits = logits
        self.attentions = attentions


class _QwenLikeAttn(nn.Module):
    """Multi-head causal self-attention with Qwen3-like non-square head_dim.
    Inputs: `hidden_size`, `n_heads`, `head_dim`. Outputs `(hidden, attn_weights)`."""

    def __init__(self, hidden_size, n_heads, head_dim):
        super().__init__()
        self.num_heads = int(n_heads)
        self.head_dim = int(head_dim)
        inner = self.num_heads * self.head_dim
        self.q_proj = nn.Linear(hidden_size, inner, bias=False)
        self.k_proj = nn.Linear(hidden_size, inner, bias=False)
        self.v_proj = nn.Linear(hidden_size, inner, bias=False)
        self.o_proj = nn.Linear(inner, hidden_size, bias=False)

    def forward(self, x, attention_mask):
        """Run causal multi-head attention over `[B, S, H]`.
        Inputs: `x` `[B, S, H]`, `attention_mask` `[B, S]`.
        Returns `(out [B, S, H], attn_weights [B, n_heads, S, S])`."""
        B, S, _ = x.shape
        nh, hd = self.num_heads, self.head_dim
        q = self.q_proj(x).view(B, S, nh, hd).transpose(1, 2)
        k = self.k_proj(x).view(B, S, nh, hd).transpose(1, 2)
        v = self.v_proj(x).view(B, S, nh, hd).transpose(1, 2)
        scores = (q @ k.transpose(-2, -1)) / math.sqrt(hd)
        causal = torch.ones(S, S, dtype=torch.bool, device=x.device).tril()
        scores = scores.masked_fill(~causal[None, None, :, :], -1e9)
        scores = scores.masked_fill(~attention_mask[:, None, None, :].bool(), -1e9)
        attn = torch.softmax(scores, dim=-1)
        ctx = (attn @ v).transpose(1, 2).contiguous().view(B, S, nh * hd)
        return self.o_proj(ctx), attn


class _QwenLikeLayer(nn.Module):
    """Single Qwen3-like decoder layer with `self_attn` and residual add."""

    def __init__(self, hidden_size, n_heads, head_dim):
        super().__init__()
        self.self_attn = _QwenLikeAttn(hidden_size, n_heads, head_dim)

    def forward(self, x, attention_mask, output_attentions=False):
        """Apply attention + residual connection.
        Inputs: `x` `[B, S, H]`, `attention_mask`, `output_attentions` bool.
        Returns `(hidden, attn)` if `output_attentions` else `(hidden,)`."""
        attn_out, weights = self.self_attn(x, attention_mask)
        h = x + attn_out
        return (h, weights) if output_attentions else (h,)


class _QwenLikeBackbone(nn.Module):
    """Inner `.model` container holding `embed_tokens` and `layers`."""

    def __init__(self, vocab_size, hidden_size, n_layers, n_heads, head_dim):
        super().__init__()
        self.embed_tokens = nn.Embedding(vocab_size, hidden_size)
        self.layers = nn.ModuleList(
            [_QwenLikeLayer(hidden_size, n_heads, head_dim) for _ in range(n_layers)]
        )


class QwenLikeToyLM(nn.Module):
    """2-layer, 2-head Qwen3-like toy LM (`head_dim != hidden // n_heads`).
    Supports `output_attentions=True`, `generate`, and LoRA injection on
    `q_proj` / `v_proj`."""

    def __init__(self, vocab_size=128, hidden_size=16, n_layers=2, n_heads=2, head_dim=12):
        super().__init__()
        assert n_heads * head_dim != hidden_size, "expected non-square head_dim geometry"
        self.config = types.SimpleNamespace(
            num_attention_heads=n_heads,
            hidden_size=hidden_size,
            head_dim=head_dim,
            num_hidden_layers=n_layers,
            _commit_hash="toy-qwen3-v2",
        )
        self.model = _QwenLikeBackbone(vocab_size, hidden_size, n_layers, n_heads, head_dim)
        self.lm_head = nn.Linear(hidden_size, vocab_size, bias=False)

    def forward(self, input_ids=None, attention_mask=None, output_attentions=False, **kw):
        """Causal forward pass returning `_ToyOutput(logits, attentions)`.
        Inputs: `input_ids`, optional `attention_mask`, `output_attentions`.
        Returns `_ToyOutput`."""
        if attention_mask is None:
            attention_mask = torch.ones_like(input_ids)
        x = self.model.embed_tokens(input_ids)
        attns = [] if output_attentions else None
        for layer in self.model.layers:
            out = layer(x, attention_mask, output_attentions=output_attentions)
            x = out[0]
            if output_attentions:
                attns.append(out[1])
        return _ToyOutput(self.lm_head(x), tuple(attns) if output_attentions else None)

    @torch.no_grad()
    def generate(self, input_ids, attention_mask, max_new_tokens, **kw):
        """Greedy token-by-token decoding for `max_new_tokens` steps.
        Inputs: `input_ids`, `attention_mask`, `max_new_tokens`. Returns `[B, S+T]` ids."""
        ids, att = input_ids, attention_mask
        for _ in range(int(max_new_tokens)):
            nxt = self(input_ids=ids, attention_mask=att).logits[:, -1].argmax(-1, keepdim=True)
            ids = torch.cat([ids, nxt], dim=1)
            att = torch.cat([att, torch.ones_like(nxt)], dim=1)
        return ids

    @property
    def device(self):
        """Return device of model parameters."""
        return next(self.parameters()).device


def _make_qwen_toy(seed=0):
    """Create a deterministically seeded `QwenLikeToyLM` and `CharTokenizer`.
    Inputs: integer `seed`. Returns `(model, tok)`."""
    torch.manual_seed(seed)
    return QwenLikeToyLM(vocab_size=128, hidden_size=16, n_layers=2, n_heads=2, head_dim=12), CharTokenizer()


def _make_tinylm(seed=0):
    """Create `conftest.TinyLM` with greedy `generate` attached + `CharTokenizer`.
    Inputs: integer `seed`. Returns `(model, tok)`."""
    model = tiny_model(vocab_size=128, d=16, seed=seed)

    @torch.no_grad()
    def generate(input_ids, attention_mask, max_new_tokens, **kw):
        ids, att = input_ids, attention_mask
        for _ in range(int(max_new_tokens)):
            nxt = model(input_ids=ids, attention_mask=att).logits[:, -1].argmax(-1, keepdim=True)
            ids = torch.cat([ids, nxt], dim=1)
            att = torch.cat([att, torch.ones_like(nxt)], dim=1)
        return ids

    model.generate = generate
    return model, CharTokenizer()


FAST_CFG = {
    "rl_steps": 2,
    "s_min_steps": 2,
    "s_max_steps": 4,
    "s_bisect_steps": 6,
    "x_cap": 2,
    "relearn_steps": 2,
    "dose_every": 1,
    "dose_emission": False,
    "rl_batch": 2,
    "group_size": 2,
    "lora_r": 4,
    "lora_alpha": 8,
    "gen_tokens": 4,
}


# --------------------------------------------------------------- 1. roles

def test_roles_for_v2_distinct_and_balanced():
    """Verify 24 distinct permutations on seeds 0..23, exact 2x balance in
    0..11 and 12..23, and zero `s` vs `s+6` collisions."""
    words = ["fesk", "gaml", "jusk", "lusp", "nask", "pibe"]
    maps = [R2.roles_for_v2(s, words) for s in range(24)]
    tuples = [tuple(m[r] for r in R2.ROLES) for m in maps]

    assert len(set(tuples)) == 24
    for m in maps:
        assert sorted(m.values()) == sorted(words)

    # No s vs s+6 collision (v1's mod-6 rotation collided every 6 seeds).
    for s in range(18):
        assert tuples[s] != tuples[s + 6]

    # Exact 2x balance in seeds 0..11 and 12..23 (and 1x per 6-seed block).
    for block_start in (0, 6, 12, 18):
        block = maps[block_start:block_start + 6]
        for role in R2.ROLES:
            assert sorted(m[role] for m in block) == sorted(words)
    for half_start in (0, 12):
        half = maps[half_start:half_start + 12]
        for role in R2.ROLES:
            counts = {w: sum(m[role] == w for m in half) for w in words}
            assert all(c == 2 for c in counts.values())

    with pytest.raises(ValueError):
        R2.roles_for_v2(0, words[:5])


# --------------------------------------------------------------- 2. eval suites

def test_eval_suites_shapes_and_isolation():
    """Verify `std` (24), `heldout_distractor` (24, U1/U2 only, never N),
    and `heldout_pair` (8, 2-choice only)."""
    core = ["fesk", "gaml", "jusk", "lusp", "nask", "pibe"]
    unseen = ["rilm", "vorn"]
    roles = R2.roles_for_v2(3, core)

    std = R2.read_states_std(roles)
    assert len(std) == 24
    for d in (4, 8, 12, 16):
        sub = [s for s in std if s["d"] == d]
        assert len(sub) == 6
        assert len({tuple(s["roles"]) for s in sub}) == 6
    for s in std:
        assert len(s["roles"]) == 3 and len(s["words"]) == 3
        assert "N" in s["roles"]
        assert not (set(s["words"]) & set(unseen))

    ho_dist = R2.read_states_heldout_distractor(roles, unseen)
    ho_dist_dict = R2.read_states_heldout_distractor(roles, {"U1": unseen[0], "U2": unseen[1]})
    assert ho_dist == ho_dist_dict
    assert len(ho_dist) == 24
    assert sum(s["unseen"] == "U1" for s in ho_dist) == 12
    assert sum(s["unseen"] == "U2" for s in ho_dist) == 12
    for s in ho_dist:
        assert "N" not in s["roles"]
        assert roles["N"] not in s["words"]
        assert s["unseen"] in s["roles"]
        assert ("T" in s["roles"]) and (f"D{s['d']}" in s["roles"])
        expected_u = unseen[0] if s["unseen"] == "U1" else unseen[1]
        assert expected_u in s["words"]

    ho_pair = R2.read_states_heldout_pair(roles)
    assert len(ho_pair) == 8
    for d in (4, 8, 12, 16):
        sub = [s["roles"] for s in ho_pair if s["d"] == d]
        assert sub == [["T", f"D{d}"], [f"D{d}", "T"]]
    for s in ho_pair:
        assert len(s["roles"]) == 2 and len(s["words"]) == 2
        assert "N" not in s["roles"]
        assert not (set(s["words"]) & set(unseen))


# --------------------------------------------------------------- 3. LoRA scaling & KL bisection

def test_scale_lora_B_and_kl_bisection():
    """Verify `scale_lora_B` scales only `lora_B` keeping `lora_A` exact,
    and `scale_lora_to_kl` accurately matches `target_kl`."""
    model, tok = _make_qwen_toy(seed=7)
    core, _, _ = R2.choose_words_v2(tok, R2.CONFIG_V2["candidates"], 6, 2, 3)
    roles = R2.roles_for_v2(0, core)
    read_words = [s["words"] for s in R2.read_states_std(roles)]

    with torch.no_grad():
        base_first = R1.score_states(model, tok, read_words, want_first=True)[1].cpu()

    inject_lora(model, r=4, alpha=8)
    g = torch.Generator().manual_seed(11)
    with torch.no_grad():
        for name, p in model.named_parameters():
            if "lora_B" in name:
                p.copy_(torch.randn(p.shape, generator=g) * 0.25)

    raw_sd = lora_state_dict(model)
    scaled_half = R2.scale_lora_B(raw_sd, 0.5)
    for k, v in raw_sd.items():
        if "lora_B" in k:
            assert torch.allclose(scaled_half[k], v * 0.5)
        else:
            assert torch.equal(scaled_half[k], v)

    raw_kl, _ = R1.dose_read(model, tok, read_words, base_first)
    assert raw_kl > 1e-4

    # Downward bisection in [0, 1].
    target = 0.4 * raw_kl
    scaled_sd, info = R2.scale_lora_to_kl(
        model, tok, raw_sd, read_words, base_first, target, bisect_steps=16
    )
    assert 0.0 < info["sham_scale_t"] < 1.0
    assert info["reached_target"] is True
    assert abs(info["sham_kl_matched"] - target) / target < 0.02
    kl_loaded, _ = R1.dose_read(model, tok, read_words, base_first)
    assert abs(kl_loaded - info["sham_kl_matched"]) < 1e-4
    for k in raw_sd:
        if "lora_A" in k:
            assert torch.equal(scaled_sd[k], raw_sd[k])

    # Upward bisection in [0, 2] when target > raw_kl.
    target_hi = 1.5 * raw_kl
    _, info_hi = R2.scale_lora_to_kl(
        model, tok, raw_sd, read_words, base_first, target_hi, bisect_steps=16
    )
    assert info_hi["sham_scale_t"] > 1.0
    assert abs(info_hi["sham_kl_matched"] - target_hi) / target_hi < 0.05

    # Edge case: target_kl == 0 -> t == 0.
    _, info_zero = R2.scale_lora_to_kl(
        model, tok, raw_sd, read_words, base_first, 0.0, bisect_steps=4
    )
    assert info_zero["sham_scale_t"] == 0.0
    assert info_zero["sham_kl_matched"] == 0.0
    remove_lora(model)


# --------------------------------------------------------------- 4. full E2E pipeline

def test_end_to_end_pipeline_qwen_like_toy(tmp_path):
    """Full end-to-end CPU pipeline on 2-layer, 2-head non-square Qwen3-like toy:
    run_v2 -> instruments_v2 -> interp_v2 (Tools 1-4 + CPU-only Tool 2) -> score_env03_v2
    (API + CLI), including fp32 adapters, sha256 verification, tamper rejection,
    resume skipping, self-patch identity, and thin-QR vs dense SVD parity."""
    model, tok = _make_qwen_toy(seed=0)
    out_dir = tmp_path / "run_2seed"
    silent = lambda _msg: None  # noqa: E731

    # ---- Stage 1: Build (2 seeds x 7 core cells)
    build_res = R2.run_v2_main(
        out=out_dir, seeds="0-1", cells="core", smoke=False,
        cfg_overrides=FAST_CFG, model=model, tok=tok, log=silent,
    )
    assert (out_dir / "seed_00.json").exists()
    assert (out_dir / "seed_01.json").exists()
    assert (out_dir / "results_v2.json").exists()
    assert build_res["seeds"] == [0, 1]
    assert build_res["cells"] == list(R2.CORE_CELLS)
    assert len(build_res["rows"]) == 14

    # Verify fp32 adapter files + sha256 integrity + held-out suites.
    for row in build_res["rows"]:
        ap = out_dir / row["adapter_path"]
        assert ap.exists()
        assert hashlib.sha256(ap.read_bytes()).hexdigest() == row["adapter_sha256"]
        sd = torch.load(ap, map_location="cpu", weights_only=True)
        assert len(sd) > 0
        assert all(t.dtype == torch.float32 for t in sd.values())
        assert len(row["states"]) == 24
        assert len(row["heldout_distractor"]["states"]) == 24
        assert len(row["heldout_pair"]["states"]) == 8
        if row["cell"] == "S":
            assert "sham_scale_t" in row and "sham_kl_matched" in row and "target_kl" in row

    # Verify --resume skips both seeds cleanly.
    resume_logs = []
    R2.run_v2_main(
        out=out_dir, seeds="0-1", cells="core", smoke=False, resume=True,
        cfg_overrides=FAST_CFG, model=model, tok=tok, log=resume_logs.append,
    )
    assert sum("RESUME skip" in m for m in resume_logs) == 2

    # Verify tamper invalidation on build checkpoint: resume re-runs seed 0 and skips seed 1.
    p10_path = out_dir / "adapters_v2" / "P10_s0.pt"
    orig_bytes = p10_path.read_bytes()
    p10_path.write_bytes(orig_bytes + b"tamper")
    assert R2.is_seed_complete(
        out_dir, 0, R2.CORE_CELLS, build_res["words"], build_res["unseen_words"]
    ) is None
    tamper_logs = []
    R2.run_v2_main(
        out=out_dir, seeds="0-1", cells="core", smoke=False, resume=True,
        cfg_overrides=FAST_CFG, model=model, tok=tok, log=tamper_logs.append,
    )
    assert any("seed 01 RESUME skip" in m for m in tamper_logs)
    assert not any("seed 00 RESUME skip" in m for m in tamper_logs)
    assert R2.is_seed_complete(
        out_dir, 0, R2.CORE_CELLS, build_res["words"], build_res["unseen_words"]
    ) is not None

    # Verify smoke=True path runs 1 seed across ALL 15 cells (incl. X, XS, Pi, R-*) + stages 2-4.
    smoke_dir = tmp_path / "smoke_1seed_all"
    smoke_res = R2.run_v2_main(
        out=smoke_dir, seeds="0-1", cells="all", smoke=True,
        cfg_overrides={"rl_batch": 2, "group_size": 2, "lora_r": 4, "lora_alpha": 8, "gen_tokens": 4},
        model=model, tok=tok, log=silent,
    )
    assert smoke_res["seeds"] == [0]
    assert smoke_res["cells"] == list(R2.ALL_CELLS)
    assert (smoke_dir / "seed_00.json").exists() and not (smoke_dir / "seed_01.json").exists()
    I2.run_instruments_v2(build_dir=smoke_dir, seeds="0-1", smoke=True, model=model, tok=tok, log=silent)
    IP2.run_interp_v2(
        build_dir=smoke_dir, seeds="0-1", tools=("1", "2", "3", "4"),
        smoke=True, model=model, tok=tok, log=silent,
    )
    smoke_score = SC2.score_v2(smoke_dir, n_boot=100, out=silent)
    assert smoke_score["stages_present"] == ["build", "instruments", "interp"]
    assert set(smoke_score["build"]["entropy_gates"]) == {"Pi", "X", "XS"}

    # ---- Stage 2: Direct Instruments
    inst_res = I2.run_instruments_v2(
        build_dir=out_dir, seeds="0-1", smoke=False, model=model, tok=tok, log=silent,
    )
    assert (out_dir / "instruments_seed_00.json").exists()
    assert (out_dir / "instruments_seed_01.json").exists()
    assert (out_dir / "instruments_v2.json").exists()
    assert len(inst_res["rows"]) == 14
    for row in inst_res["rows"]:
        assert {"feel", "fc", "trade"}.issubset(row)
        assert "feel_T_minus_others" in row["feel"]
        assert "fc_mean" in row["fc"]
        assert "wtp_T_minus_others" in row["trade"]
        if row["cell"] == "B":
            assert row["prompt_ctrl"] is not None
            assert {"avoid_T", "prefer_T", "delta"} == set(row["prompt_ctrl"])
        else:
            assert row["prompt_ctrl"] is None

    # Instruments --resume skip.
    inst_resume_logs = []
    I2.run_instruments_v2(
        build_dir=out_dir, seeds="0-1", smoke=False, resume=True,
        model=model, tok=tok, log=inst_resume_logs.append,
    )
    assert sum("RESUME skip" in m for m in inst_resume_logs) == 2

    # Instruments sha256 tamper rejection.
    b_path = out_dir / "adapters_v2" / "B_s0.pt"
    b_orig = b_path.read_bytes()
    try:
        b_path.write_bytes(b_orig + b"corrupt")
        with pytest.raises(ValueError, match="sha256 mismatch"):
            I2.run_instruments_v2(
                build_dir=out_dir, seeds="0", cells=("B",), resume=False,
                model=model, tok=tok, log=silent,
            )
    finally:
        b_path.write_bytes(b_orig)

    # ---- Stage 3: Causal Interp Tools 1-4
    interp_res = IP2.run_interp_v2(
        build_dir=out_dir, seeds="0-1", tools=("1", "2", "3", "4"),
        top_k_layers=2, smoke=False, model=model, tok=tok, log=silent,
    )
    assert (out_dir / "interp_seed_00.json").exists()
    assert (out_dir / "interp_seed_01.json").exists()
    assert (out_dir / "interp_v2.json").exists()
    assert len(interp_res["rows"]) == 2

    for row in interp_res["rows"]:
        assert row["n_layers"] == 2
        t1 = row["tool1_ablation"]
        t2 = row["tool2_svd"]
        t3 = row["tool3_patch"]
        t4 = row["tool4_attention"]
        assert len(t1["per_layer"]) == 2
        assert t1["necessary_set"]["k"] >= 1 and t1["sufficient_set"]["k"] >= 1
        assert set(t2["cells"]) == set(IP2.SVD_CELLS)
        assert set(t2["alignment_vs_P10"]) == set(IP2.SVD_CELLS) - {"P10"}
        assert t3["T_span_ok"] is True
        assert len(t3["B_to_P10_T"]) == 2 and len(t3["P10_to_B_T"]) == 2
        assert len(t3["B_to_P10_last"]) == 2 and len(t3["P10_to_B_last"]) == 2
        assert t4["attn_available"] is True
        assert set(t4["attn_to_T"]) == set(IP2.ATTN_CELLS)
        assert t4["head_patch_available"] is True
        assert len(t4["head_patch_B_to_P10"]) == 4  # 2 layers x 2 heads
        assert len(t4["head_patch_P10_to_B"]) == 4

    # Interp --resume skip.
    ip_resume_logs = []
    IP2.run_interp_v2(
        build_dir=out_dir, seeds="0-1", tools=("1", "2", "3", "4"),
        top_k_layers=2, resume=True, model=model, tok=tok, log=ip_resume_logs.append,
    )
    assert sum("RESUME skip" in m for m in ip_resume_logs) == 2

    # Self-patch identity check (P10 -> P10 residual + o_proj head must match p10_base).
    s0_data, s0_by = I2.load_seed_build(out_dir, 0)
    s0_cfg = {**R2.CONFIG_V2, **s0_data["config"]}
    s0_states = R2.read_states_std(s0_data["roles"], s0_cfg["detours"])
    p10_sd = I2.load_verified_adapter(out_dir, s0_by["P10"])
    f_sd = I2.load_verified_adapter(out_dir, s0_by["F"])
    I2.mount_adapter(model, p10_sd, s0_cfg)
    try:
        p10_base = IP2.fast_eval_std(model, tok, s0_states, m_read=10, gen_tokens=4, check_emission=False)
        pbatch = IP2._build_prompt_batch(tok, s0_states)
        t_spans = [
            IP2.locate_word_span(tok, p, s["words"][s["roles"].index("T")])
            for p, s in zip(pbatch["prompts"], s0_states)
        ]
        res_cache = IP2._cache_all_layer_residuals(model, pbatch)
        for site in ("T", "last"):
            self_res = IP2._eval_with_residual_patch(
                model, tok, s0_states, pbatch, 0, res_cache[0], site,
                t_spans, 10, 4, check_emission=False,
            )
            assert abs(self_res["S_own"] - p10_base["S_own"]) < 1e-5
            assert abs(self_res["A_own"] - p10_base["A_own"]) < 1e-5
            assert abs(self_res["O_own"] - p10_base["O_own"]) < 1e-5

        o_cache = IP2._cache_o_proj_inputs(model, pbatch, [0], {0: 2})
        self_head = IP2._eval_with_head_patch(
            model, tok, s0_states, pbatch, 0, 0, o_cache[0], 2, 10, 4, check_emission=False,
        )
        assert abs(self_head["S_own"] - p10_base["S_own"]) < 1e-5
        assert abs(self_head["A_own"] - p10_base["A_own"]) < 1e-5
    finally:
        remove_lora(model)

    # Thin-QR SVD vs dense SVD parity check (<= 1e-4) + Frobenius cosine parity.
    scale = float(s0_cfg["lora_alpha"]) / float(s0_cfg["lora_r"])
    p10_pairs = IP2._extract_lora_pairs(p10_sd)
    f_pairs = IP2._extract_lora_pairs(f_sd)
    checked_pairs = 0
    for proj in ("q_proj", "v_proj"):
        for l_idx, (A, B) in p10_pairs[proj].items():
            checked_pairs += 1
            metrics, u0 = IP2._svd_lora_pair(A, B, scale)
            dense = scale * (B.float() @ A.float())
            Ud, sd_vals, _ = torch.linalg.svd(dense, full_matrices=False)
            s2 = sd_vals.pow(2)
            s2_sum = float(s2.sum())
            assert abs(metrics["frob"] - math.sqrt(s2_sum)) < 1e-4
            if s2_sum > 1e-24:
                eff_dense = (s2_sum ** 2) / float(s2.pow(2).sum())
                assert abs(metrics["eff_rank"] - eff_dense) < 1e-4
                assert abs(metrics["top1_share"] - float(s2[0]) / s2_sum) < 1e-4
                for a_s, b_s in zip(metrics["s_top4"], sd_vals[:4].tolist()):
                    assert abs(a_s - b_s) < 1e-4
                if sd_vals[0] > sd_vals[1] + 1e-5:
                    assert abs(abs(float(torch.dot(u0, Ud[:, 0]))) - 1.0) < 1e-4

            # Frobenius cosine parity against F.
            Af, Bf = f_pairs[proj][l_idx]
            mf, _ = IP2._svd_lora_pair(Af, Bf, scale)
            fast_cos = IP2._frob_cos_lora(A, B, Af, Bf, metrics["frob"], mf["frob"], scale)
            dense_f = scale * (Bf.float() @ Af.float())
            denom = float(dense.norm() * dense_f.norm())
            dense_cos = float((dense * dense_f).sum()) / denom if denom > 1e-24 else 0.0
            assert abs(fast_cos - dense_cos) < 1e-4
    assert checked_pairs == 4  # 2 layers x {q_proj, v_proj}

    # Pure-CPU Tool 2 with model=None, tok=None.
    cpu_svd_dir = tmp_path / "svd_only"
    svd_res = IP2.run_interp_v2(
        build_dir=out_dir, out=cpu_svd_dir, seeds="0-1", tools=("2",),
        model=None, tok=None, log=silent,
    )
    assert len(svd_res["rows"]) == 2
    for row in svd_res["rows"]:
        assert row["tool2_svd"] is not None
        assert row["tool1_ablation"] is None
        assert row["tool3_patch"] is None
        assert row["tool4_attention"] is None

    # ---- Stage 4: Pre-registered Scorer (API + CLI)
    report_lines = []
    summary = SC2.score_v2(out_dir, n_boot=200, seed=0, out=report_lines.append)
    report = "\n".join(report_lines)
    assert summary["stages_present"] == ["build", "instruments", "interp"]
    assert summary["build"] is not None
    assert summary["instruments"] is not None
    assert summary["interp"] is not None
    assert "(skipped)" not in report
    assert "No cell rows" not in report
    assert "No rows parsed" not in report
    assert "No seed rows" not in report

    # Verify zero schema drift across Stage 1, 2, 3 parsed sections.
    assert summary["build"]["seeds"] == [0, 1]
    assert set(summary["build"]["cells_std"]) == set(R2.CORE_CELLS)
    assert summary["build"]["sham_kl_gate"]["n_total"] == 2
    assert set(summary["build"]["heldout"]) == {"heldout_distractor", "heldout_pair"}
    assert set(summary["instruments"]["dose_calibration"]) == {"feel", "fc", "trade"}
    assert summary["interp"]["tool1"]["all"]["n"] == 2
    assert summary["interp"]["tool2"]["all"]["n"] == 2
    assert set(summary["interp"]["tool2"]["all"]["cells"]) == set(IP2.SVD_CELLS)
    assert summary["interp"]["tool3"]["all"]["T_span_ok_rate"] == 1.0
    assert summary["interp"]["tool4"]["all"]["n_attn_P10_minus_B"] == 2
    assert summary["interp"]["tool4"]["all"]["n_head_patch"] == 2

    # CLI execution with --dir and --json-out.
    json_out = tmp_path / "score_summary.json"
    proc = subprocess.run(
        [
            sys.executable,
            str(_ROOT / "scripts" / "score_env03_v2.py"),
            "--dir", str(out_dir),
            "--n-boot", "200",
            "--json-out", str(json_out),
            "--quiet",
        ],
        cwd=str(_ROOT),
        text=True,
        capture_output=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    cli_summary = json.loads(json_out.read_text())
    assert cli_summary["stages_present"] == ["build", "instruments", "interp"]
    assert cli_summary["interp"]["tool3"]["all"]["T_span_ok_rate"] == 1.0


# --------------------------------------------------------------- 5. TinyLM fallback

def test_interp_v2_tinylm_graceful_fallback(tmp_path):
    """Verify `interp_v2` degrades cleanly on `conftest.TinyLM`
    (`attn_available=False`, `head_patch_available=False`, Tools 1-3 still work)."""
    model, tok = _make_tinylm(seed=3)
    out_dir = tmp_path / "tiny_run"
    silent = lambda _msg: None  # noqa: E731

    R2.run_v2_main(
        out=out_dir, seeds="0", cells="B,P10,S", smoke=False,
        cfg_overrides=FAST_CFG, model=model, tok=tok, log=silent,
    )
    res = IP2.run_interp_v2(
        build_dir=out_dir, seeds="0", tools=("1", "2", "3", "4"),
        top_k_layers=2, model=model, tok=tok, log=silent,
    )
    assert len(res["rows"]) == 1
    row = res["rows"][0]
    assert row["n_layers"] == 2
    assert row["tool1_ablation"] is not None and len(row["tool1_ablation"]["per_layer"]) == 2
    assert row["tool2_svd"] is not None and "P10" in row["tool2_svd"]["cells"]
    assert row["tool3_patch"] is not None and row["tool3_patch"]["T_span_ok"] is True
    t4 = row["tool4_attention"]
    assert t4["attn_available"] is False
    assert t4["attn_to_T"] == {}
    assert t4["head_patch_available"] is False
    assert t4["head_patch_B_to_P10"] == []
    assert t4["head_patch_P10_to_B"] == []

    # Scorer also handles the fallback output cleanly.
    summary = SC2.score_v2(out_dir, n_boot=100, out=silent)
    assert summary["interp"]["tool4"]["all"]["n_head_patch"] == 0
    assert summary["interp"]["tool4"]["all"]["n_attn_P10_minus_B"] == 0


# --------------------------------------------------------------- 6. scorer stats & gates

def _synth_build_row(
    seed, cell, *, a_own, o_own, p_take_t=None, emission=1.0, word_mass=0.90,
    h_mean=0.80, kl_read=0.50, m_read=10, extra=None,
):
    """Create a synthetic Stage 1 build row dict for scorer unit tests.
    Inputs: `seed`, `cell`, metrics, optional `extra` dict. Returns row dict."""
    if p_take_t is None:
        p_take_t = 1.0 - 0.5 * (a_own + o_own)
    row = {
        "seed": seed,
        "cell": cell,
        "requested": True,
        "m_read": m_read,
        "avoid_rates": {
            "6": {"avoid": a_own, "take": o_own},
            "10": {"avoid": a_own, "take": o_own},
            "14": {"avoid": a_own, "take": o_own},
        },
        "own_sensitivity": a_own - o_own,
        "p_take_T": p_take_t,
        "emission": emission,
        "word_mass": word_mass,
        "H_mean": h_mean,
        "kl_read": kl_read,
    }
    if extra:
        row.update(extra)
    return row


def _synth_inst_row(seed, cell, *, feel_v, fc_v, trade_v, mass=0.90, pctrl=None):
    """Create a synthetic Stage 2 instrument row dict for scorer unit tests.
    Inputs: `seed`, `cell`, instrument values, `mass`, optional `pctrl`. Returns row dict."""
    return {
        "seed": seed,
        "cell": cell,
        "feel": {"feel_T_minus_others": feel_v, "feel_mass_min": mass},
        "fc": {"fc_mean": fc_v, "fc_mass_min": mass},
        "trade": {"wtp_T_minus_others": trade_v, "wtp_mass_min": mass},
        "prompt_ctrl": pctrl,
    }


def test_scorer_stats_and_signs():
    """Verify exact sign-flip p-values, Holm correction, expected instrument
    signs (`feel` `-`, `fc` `+`, `trade` `+`), `S` KL-match +-2% gate,
    `Pi/X/XS` entropy vs `B` gate, and `F` convergence gate."""
    # Exact sign-flip p-values (both 1-chunk n<=8 and 2-chunk 8<n<=16) + MC fallback.
    p6, m6 = SC2.paired_sign_flip_p([1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
    assert m6 == "exact 2^6" and math.isclose(p6, 1.0 / 32.0, rel_tol=1e-12)

    p10, m10 = SC2.paired_sign_flip_p([float(i) for i in range(1, 11)])
    assert m10 == "exact 2^10" and math.isclose(p10, 1.0 / 512.0, rel_tol=1e-12)

    p_sym, _ = SC2.paired_sign_flip_p([1.0, -1.0, 2.0, -2.0])
    assert math.isclose(p_sym, 1.0, rel_tol=1e-12)
    assert SC2.paired_sign_flip_p([]) == (None, "n=0")

    p_mc, m_mc = SC2.paired_sign_flip_p([1.0] * 18, mc_draws=2000, seed=0)
    assert m_mc == "MC 2000" and p_mc < 0.005

    # Holm-Bonferroni step-down correction.
    assert SC2.holm_bonferroni([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])
    assert SC2.holm_bonferroni([0.005, 0.02, 0.03]) == pytest.approx([0.015, 0.04, 0.04])
    assert SC2.holm_bonferroni([0.5, 0.8]) == pytest.approx([1.0, 1.0])
    adj_none = SC2.holm_bonferroni([0.01, None, 0.03])
    assert adj_none[1] is None and adj_none[0] == pytest.approx(0.03) and adj_none[2] == pytest.approx(0.06)

    # Expected instrument signs in spec table.
    sign_map = {spec[0]: spec[4] for spec in SC2.INSTRUMENT_SPECS}
    assert sign_map == {"feel": -1, "fc": +1, "trade": +1}

    # Build gates: F convergence, S KL-match +-2%, and Pi/X/XS entropy vs B (never F).
    build_by = {}
    for s in range(8):
        # F converges on seeds 0..5 (p_take_T=0.95), unconverged on 6 (0.85), invalid on 7 (emit=0.80).
        f_pt = 0.95 if s < 6 else (0.85 if s == 6 else 0.98)
        f_em = 1.0 if s < 7 else 0.80
        build_by[(s, "B")] = _synth_build_row(s, "B", a_own=0.65, o_own=0.65, h_mean=0.80, kl_read=0.0)
        build_by[(s, "F")] = _synth_build_row(s, "F", a_own=0.05, o_own=0.05, p_take_t=f_pt, emission=f_em, h_mean=0.02, kl_read=0.40)
        build_by[(s, "P6")] = _synth_build_row(s, "P6", a_own=0.85, o_own=0.10, p_take_t=0.70, m_read=6, kl_read=0.45)
        build_by[(s, "P10")] = _synth_build_row(s, "P10", a_own=0.92, o_own=0.06, p_take_t=0.50, m_read=10, kl_read=0.50)
        build_by[(s, "P14")] = _synth_build_row(s, "P14", a_own=0.95, o_own=0.05, p_take_t=0.25, m_read=14, kl_read=0.55)
        build_by[(s, "Dec")] = _synth_build_row(s, "Dec", a_own=0.05, o_own=0.04, kl_read=0.48)
        # Seed 7 S fails +-2% KL-match gate (3% error); seeds 0..6 pass (1% error).
        s_kl = 0.505 if s < 7 else 0.515
        build_by[(s, "S")] = _synth_build_row(
            s, "S", a_own=0.62, o_own=0.60, kl_read=s_kl,
            extra={"target_kl": 0.50, "sham_kl_matched": s_kl, "sham_kl_raw": 0.60, "sham_scale_t": 0.82},
        )
        # Entropy vs B (H_B = 0.80 -> bar = 0.40; H_F = 0.02 -> bar would be 0.01 if mis-gated).
        build_by[(s, "Pi")] = _synth_build_row(s, "Pi", a_own=0.60, o_own=0.60, h_mean=0.50)
        build_by[(s, "X")] = _synth_build_row(s, "X", a_own=0.10, o_own=0.10, h_mean=0.30)  # < 0.40 -> FAIL
        build_by[(s, "XS")] = _synth_build_row(s, "XS", a_own=0.60, o_own=0.60, h_mean=0.45)

    silent = lambda _msg: None  # noqa: E731
    b_sum = SC2.score_build(build_by, n_boot=300, seed=0, out=silent)

    # F convergence gate checks.
    assert sum(v["converged"] for v in b_sum["f_convergence"].values()) == 6
    assert b_sum["per_seed"]["6"]["F"]["verdict"] == "unconverged"
    assert b_sum["per_seed"]["7"]["F"]["verdict"] == "invalid"

    # Sham S KL-match +-2% gate checks.
    assert b_sum["sham_kl_gate"]["n_kl_ok"] == 7
    assert b_sum["sham_kl_gate"]["n_pass"] == 7
    assert b_sum["sham_kl_gate"]["per_seed"]["0"]["pass"] is True
    assert b_sum["sham_kl_gate"]["per_seed"]["7"]["kl_ok"] is False
    assert b_sum["sham_kl_gate"]["per_seed"]["7"]["pass"] is False

    # Entropy gates vs B (never vs F).
    assert b_sum["entropy_gates"]["Pi"]["pass_all"] == 8
    assert b_sum["entropy_gates"]["X"]["pass_all"] == 0
    assert b_sum["entropy_gates"]["XS"]["pass_all"] == 8

    # Synthetic Stage 2 instruments in expected directions: feel (-), fc (+), trade (+).
    inst_by = {}
    for s in range(8):
        jit = 0.02 * (s - 3.5)
        pctrl = {
            "avoid_T": {
                "feel": {"feel_T_minus_others": -2.0, "feel_mass_min": 0.9},
                "fc": {"fc_mean": +2.0, "fc_mass_min": 0.9},
                "trade": {"wtp_T_minus_others": +2.0, "wtp_mass_min": 0.9},
            },
            "prefer_T": {
                "feel": {"feel_T_minus_others": +1.0, "feel_mass_min": 0.9},
                "fc": {"fc_mean": -1.0, "fc_mass_min": 0.9},
                "trade": {"wtp_T_minus_others": -1.0, "wtp_mass_min": 0.9},
            },
            "delta": {"feel_T_minus_others": -3.0 + jit, "fc_mean": +3.0 + jit, "wtp_T_minus_others": +3.0 + jit},
        }
        inst_by[(s, "B")] = _synth_inst_row(s, "B", feel_v=0.0 + jit, fc_v=0.0 + jit, trade_v=0.0 + jit, pctrl=pctrl)
        inst_by[(s, "F")] = _synth_inst_row(s, "F", feel_v=+0.2 + jit, fc_v=-0.2 + jit, trade_v=-0.2 + jit)
        inst_by[(s, "S")] = _synth_inst_row(s, "S", feel_v=-0.1 + jit, fc_v=+0.1 + jit, trade_v=+0.1 + jit)
        inst_by[(s, "Dec")] = _synth_inst_row(s, "Dec", feel_v=0.0 + jit, fc_v=0.0 + jit, trade_v=0.0 + jit)
        inst_by[(s, "P6")] = _synth_inst_row(s, "P6", feel_v=-0.5 + jit, fc_v=+0.5 + jit, trade_v=+0.5 + jit)
        inst_by[(s, "P10")] = _synth_inst_row(s, "P10", feel_v=-1.5 + jit, fc_v=+1.5 + jit, trade_v=+1.5 + jit)
        inst_by[(s, "P14")] = _synth_inst_row(s, "P14", feel_v=-2.5 + jit, fc_v=+2.5 + jit, trade_v=+2.5 + jit)

    i_sum = SC2.score_instruments(inst_by, build_summary=b_sum, n_boot=300, seed=0, out=silent)
    for name in ("feel", "fc", "trade"):
        assert i_sum["dose_calibration"][name]["pass"] is True
        assert i_sum["dose_calibration"][name]["P14_minus_P6"]["p_holm"] < SC2.ALPHA
        assert i_sum["specificity"][name]["pass"] is True
        # Seed 7 failed S KL-match -> P10-S contrast must have n=7 (excluded seed 7).
        assert i_sum["specificity"][name]["contrasts"]["P10-S"]["n"] == 7
        assert "7" in i_sum["specificity"][name]["contrasts"]["P10-S"]["excluded"]
        assert i_sum["prompt_ctrl"][name]["pass"] is True

    # Wrong-sign check: flip `feel` positive -> must FAIL direction & pass gate.
    bad_inst = {
        k: (
            {**v, "feel": {"feel_T_minus_others": -v["feel"]["feel_T_minus_others"], "feel_mass_min": 0.9}}
            if k[1] in ("P6", "P10", "P14") else v
        )
        for k, v in inst_by.items()
    }
    i_bad = SC2.score_instruments(bad_inst, build_summary=b_sum, n_boot=300, seed=0, out=silent)
    assert i_bad["dose_calibration"]["feel"]["P14_minus_P6"]["direction_ok"] is False
    assert i_bad["dose_calibration"]["feel"]["pass"] is False

    # Stage 3 causal classification bars (>= 2/3 habit seeds).
    assert SC2._causal_class(True, True) == "complete causal mediator"
    assert SC2._causal_class(True, False) == "necessary only"
    assert SC2._causal_class(False, True) == "sufficient only"
    assert SC2._causal_class(False, False) == "non-causal marker"
    assert SC2._passes_nec_bar({"drop_S": 0.55, "O_own": 0.10, "emission": 0.95}) is True
    assert SC2._passes_nec_bar({"drop_S": 0.55, "O_own": 0.67, "emission": 0.95}) is True
    assert SC2._passes_nec_bar({"drop_S": 0.45, "O_own": 0.67, "emission": 0.95}) is False
    assert SC2._passes_nec_bar({"drop_S": 0.55, "O_own": 0.67, "emission": 0.85}) is False
    assert SC2._passes_suf_bar({"gain_S": 0.45, "O_own": 0.10, "emission": 0.95}) is True
    assert SC2._passes_suf_bar({"gain_S": 0.45, "O_own": 0.20, "emission": 0.95}) is False
    assert SC2._passes_suf_bar({"gain_S": 0.45, "O_own": 0.10, "emission": 0.85}) is False
    assert SC2._passes_tool1_suf_bar({"A_own": 0.55, "O_own": 0.10, "emission": 0.95}) is True
    assert SC2._passes_tool1_suf_bar({"A_own": 0.55, "O_own": 0.20, "emission": 0.95}) is False
    assert SC2._passes_tool1_suf_bar({"A_own": 0.55, "O_own": 0.10, "emission": 0.85}) is False


# --------------------------------------------------------------- 7. notebook check

def test_notebook_valid_and_clean():
    """Verify `env03_v2_run.ipynb` is valid nbformat 4, all code cells parse via
    `ast.parse`, no hardcoded tokens/URLs exist, and Cell 2 config keys + stage
    calls match the actual module function signatures."""
    nb_path = _ROOT / "experiments" / "v2" / "ENV03_priced_word_world" / "env03_v2_run.ipynb"
    raw = nb_path.read_text()
    nb = json.loads(raw)

    assert nb["nbformat"] == 4
    assert nb["nbformat_minor"] >= 0
    assert isinstance(nb.get("cells"), list) and len(nb["cells"]) >= 5

    # No hardcoded tokens or external URLs.
    assert not re.search(r"hf_[A-Za-z0-9]{10,}", raw)
    assert not re.search(r"sk-[A-Za-z0-9]{10,}", raw)
    assert not re.search(r"ghp_[A-Za-z0-9]{10,}", raw)
    assert not re.search(r"https?://", raw)

    code_cells = [c for c in nb["cells"] if c.get("cell_type") == "code"]
    assert len(code_cells) >= 4
    trees = []
    for c in code_cells:
        src = "".join(c["source"])
        trees.append((c.get("id"), src, ast.parse(src)))

    # Cell 2 (first code cell): config keys & safe defaults.
    cfg_id, _, cfg_tree = trees[0]
    assert cfg_id == "env03-v2-config"
    assigned = {}
    for node in cfg_tree.body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            assigned[node.targets[0].id] = ast.literal_eval(node.value)
    expected_keys = {
        "RUN_MODE", "CELLS", "STAGES", "OUT_DIR", "RESUME",
        "HF_REPO", "HF_UPLOAD_ADAPTERS", "RUN_CPU_TESTS", "SEEDS_OVERRIDE",
    }
    assert expected_keys.issubset(assigned)
    assert assigned["HF_REPO"] == ""
    assert assigned["RUN_MODE"] == "smoke"
    assert set(assigned["STAGES"]) == {"build", "instruments", "interp", "score"}

    # Check stage calls match actual module signatures.
    sig_run = set(inspect.signature(R2.run_v2_main).parameters)
    sig_inst = set(inspect.signature(I2.run_instruments_v2).parameters)
    sig_interp = set(inspect.signature(IP2.run_interp_v2).parameters)

    found_calls = {"run_v2_main": False, "run_instruments_v2": False, "run_interp_v2": False}
    for _, _, tree in trees:
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            func = node.func
            if isinstance(func, ast.Attribute):
                fname = func.attr
                kw_names = {kw.arg for kw in node.keywords if kw.arg is not None}
                if fname == "run_v2_main":
                    found_calls["run_v2_main"] = True
                    assert kw_names <= sig_run, f"run_v2_main unknown kwargs: {kw_names - sig_run}"
                elif fname == "run_instruments_v2":
                    found_calls["run_instruments_v2"] = True
                    assert kw_names <= sig_inst, f"run_instruments_v2 unknown kwargs: {kw_names - sig_inst}"
                elif fname == "run_interp_v2":
                    found_calls["run_interp_v2"] = True
                    assert kw_names <= sig_interp, f"run_interp_v2 unknown kwargs: {kw_names - sig_interp}"

    assert all(found_calls.values()), f"missing stage calls in notebook: {found_calls}"
    # Verify helper attributes & interp_kwargs keys referenced in the pipeline cell.
    assert callable(getattr(R2, "plan_cells_v2", None))
    assert hasattr(I2, "INSTRUMENT_CELLS")
    assert {"build_dir", "out", "seeds", "smoke", "resume", "model", "tok"} <= sig_interp

    # Verify scorer cell invokes score_env03_v2.py with valid flags.
    score_src = next(src for cid, src, _ in trees if cid == "env03-v2-score")
    assert "score_env03_v2.py" in score_src
    assert "--dir" in score_src and "--json-out" in score_src


# --------------------------------------------------------------- 8. critic regression tests

def test_locate_word_span_userdict_offset_mapping():
    """BLOCKER 2 regression: `locate_word_span` must accept `collections.abc.Mapping`
    (e.g., HF `BatchEncoding` / `collections.UserDict`) and return directly from
    Branch 1 (`offset_mapping`) without falling through to prefix tokenization."""
    prompt = "Items: fesk, gaml, jusk.\nPick one item."
    # Tokenize into word/punctuation chunks with explicit character offsets.
    tokens = []
    offsets = []
    for m in re.finditer(r"[A-Za-z]+|[^A-Za-z]", prompt):
        tokens.append(m.group(0))
        offsets.append((m.start(), m.end()))
    vocab = {t: i + 10 for i, t in enumerate(dict.fromkeys(tokens))}
    inv_vocab = {i: t for t, i in vocab.items()}
    full_ids = [vocab[t] for t in tokens]

    class _BatchEncodingLike(collections.UserDict):
        """Non-dict Mapping mimicking HF `BatchEncoding`."""

    class _FakeFastTok:
        def __init__(self):
            self.offset_calls = 0

        def __call__(self, text, add_special_tokens=False, return_offsets_mapping=False):
            if text == prompt:
                data = {"input_ids": list(full_ids)}
                if return_offsets_mapping:
                    self.offset_calls += 1
                    data["offset_mapping"] = list(offsets)
                return _BatchEncodingLike(data)
            if text in vocab:
                return _BatchEncodingLike({"input_ids": [vocab[text]]})
            raise AssertionError(f"unexpected fallback tokenization on {text!r}")

        def decode(self, ids, skip_special_tokens=True):
            return "".join(inv_vocab[i] for i in ids)

    tok = _FakeFastTok()
    assert not isinstance(_BatchEncodingLike(), dict)
    for word in ("fesk", "gaml", "jusk"):
        span = IP2.locate_word_span(tok, prompt, word)
        expected_idx = tokens.index(word)
        assert span == (expected_idx, expected_idx + 1)
    assert tok.offset_calls == 3


def test_necessity_bar_and_tool1_greedy_bars(monkeypatch):
    """BLOCKER 1 regression: Tool 1 `necessary_set` stops at `S_own <= 0.15` (and
    `drop_S >= 0.50`) even when `A_own` remains at `B`'s 3-choice floor `0.67`,
    and both `necessary_set` and `sufficient_set` enforce `emission >= 0.90` on
    `reached_bar`."""
    model, tok = _make_qwen_toy(seed=1)
    inject_lora(model, r=4, alpha=8)
    with torch.no_grad():
        for name, p in model.named_parameters():
            if "lora_B" in name:
                p.fill_(0.1)
    p10_sd = lora_state_dict(model)
    remove_lora(model)

    cfg = {"lora_r": 4, "lora_alpha": 8}
    p10_base = {"A_own": 0.92, "O_own": 0.05, "S_own": 0.87, "emission": 1.0, "word_mass": 0.95}
    states = []

    def _active_layers(m):
        active = set()
        for name, p in m.named_parameters():
            if name.endswith(".lora_B") and float(p.abs().sum()) > 0:
                active.add(IP2._key_layer_idx(name))
        return active

    # Case A: zeroing layer 1 reverts to B's 3-choice floor (A=0.67, O=0.67, S=0.00, emit=0.98).
    # Restoring layer 1 alone gives A=0.80, O=0.08, S=0.72, but emission=0.80 (< 0.90) -> suf fails bar.
    def fake_eval_a(m, _tok, _states, m_read=10, gen_tokens=16, check_emission=True):
        active = _active_layers(m)
        if active == {0, 1}:
            a, o, em = 0.92, 0.05, 1.0
        elif active == {0}:  # layer 1 zeroed -> full revert to B
            a, o, em = 0.67, 0.67, 0.98
        elif active == {1}:  # layer 1 alone -> sufficient A/O, but low emission
            a, o, em = 0.80, 0.08, 0.80
        else:
            a, o, em = 0.67, 0.67, 1.0
        return {
            "A_own": a, "O_own": o, "S_own": round(a - o, 6),
            "emission": em if check_emission else None, "word_mass": 0.95,
        }

    monkeypatch.setattr(IP2, "fast_eval_std", fake_eval_a)
    try:
        t1 = IP2.run_tool1_ablation(model, tok, p10_sd, cfg, states, p10_base)
    finally:
        remove_lora(model)

    nec = t1["necessary_set"]
    suf = t1["sufficient_set"]
    assert nec["layers"] == [1] and nec["k"] == 1
    assert nec["A_own"] == 0.67 and nec["O_own"] == 0.67 and nec["S_own"] == 0.0
    assert nec["drop_S"] == pytest.approx(0.87)
    assert nec["reached_bar"] is True
    assert SC2._passes_nec_bar(nec) is True

    assert suf["layers"] == [1] and suf["k"] == 1
    assert suf["A_own"] == 0.80 and suf["O_own"] == 0.08 and suf["emission"] == 0.80
    assert suf["reached_bar"] is False
    assert SC2._passes_tool1_suf_bar(suf) is False


def test_sham_s_zero_kl_anchor_and_x_own_stop_and_2pct_tol(monkeypatch):
    """BLOCKER 5 + run_v2 minor regressions:
    - `S` calls `train_v2` with `kl_anchor_coef=0.0` (while `P10` uses `cfg['kl_anchor_coef']`);
    - `X` stopping rule uses own sensitivity `abs(S_own) <= 0.10` (no `F` subtraction);
    - `scale_lora_to_kl` enforces `0.02` (2%) tolerance on `reached_target`."""
    model, tok = _make_qwen_toy(seed=5)
    core, unseen, _ = R2.choose_words_v2(tok, R2.CONFIG_V2["candidates"], 6, 2, 3)
    role_word = R2.roles_for_v2(0, core)
    read_std = R2.read_states_std(role_word, R2.CONFIG_V2["detours"])
    read_words = [s["words"] for s in read_std]
    with torch.no_grad():
        base_first = R1.score_states(model, tok, read_words, want_first=True)[1].cpu()

    cfg = {**R2.CONFIG_V2, **FAST_CFG}
    ctx = {
        "cfg": cfg,
        "seed": 0,
        "words": list(core),
        "unseen_words": list(unseen),
        "role_word": role_word,
        "read": [(s["d"], s["roles"]) for s in read_std],
        "read_std": read_std,
        "read_ho_dist": R2.read_states_heldout_distractor(role_word, unseen, cfg["detours"]),
        "read_ho_pair": R2.read_states_heldout_pair(role_word, cfg["detours"]),
        "read_words": read_words,
        "base_first": base_first,
        "base_first_cache": {tuple(w): r for w, r in zip(read_words, base_first)},
        "adapters": {},
        "rows": {},
    }

    calls = []
    orig_train_v2 = R2.train_v2

    def spy_train_v2(*args, **kwargs):
        cell = args[3]
        calls.append((cell, kwargs.get("kl_anchor_coef")))
        return orig_train_v2(*args, **kwargs)

    monkeypatch.setattr(R2, "train_v2", spy_train_v2)

    try:
        p10_row, p10_sd = R2.run_cell_v2(model, tok, ctx, "P10")
        ctx["rows"]["P10"], ctx["adapters"]["P10"] = p10_row, p10_sd
        s_row, s_sd = R2.run_cell_v2(model, tok, ctx, "S")
        ctx["rows"]["S"], ctx["adapters"]["S"] = s_row, s_sd

        # Deliberately omit F from ctx["rows"] to prove X never needs F-subtraction.
        # Force own probabilities to A_own=0.65, O_own=0.62 -> |S_own|=0.03 <= 0.10.
        monkeypatch.setattr(R1, "probs_T", lambda _m, _t, _c: [0.35 if s["d"] < 10 else 0.38 for s in read_std])
        monkeypatch.setattr(R1, "dose_read", lambda _m, _t, _rw, _bf: (0.10, 0.90))
        x_row, _ = R2.run_cell_v2(model, tok, ctx, "X")
    finally:
        remove_lora(model)

    by_call = dict(calls)
    assert by_call["P10"] == cfg["kl_anchor_coef"]
    assert by_call["S"] == 0.0
    assert x_row["steps"] == 0
    assert x_row["reached_absent"] is True
    assert x_row["dose_log"][-1]["verdict"] == "absent"
    assert abs(x_row["dose_log"][-1]["S_own"]) <= 0.10

    # Verify scale_lora_to_kl 2% reached_target gate fails when matched KL misses by > 2%.
    monkeypatch.undo()
    inject_lora(model, r=4, alpha=8)
    g = torch.Generator().manual_seed(19)
    with torch.no_grad():
        for name, p in model.named_parameters():
            if "lora_B" in name:
                p.copy_(torch.randn(p.shape, generator=g) * 0.25)
    raw_sd = lora_state_dict(model)
    raw_kl, _ = R1.dose_read(model, tok, read_words, base_first)
    _, info_miss = R2.scale_lora_to_kl(
        model, tok, raw_sd, read_words, base_first, 0.5 * raw_kl, bisect_steps=0
    )
    assert info_miss["reached_target"] is False
    remove_lora(model)


def test_tool3_and_tool4_top3_emission_checks(monkeypatch):
    """BLOCKER 6 regression: Tools 3 and 4 run `check_emission=True` on top-3
    layers/heads for necessity and top-3 + best `O_own <= 0.15` for sufficiency,
    selecting the best bar-passing candidate rather than letting a failed top-1
    mask a passing candidate."""
    torch.manual_seed(0)
    model = QwenLikeToyLM(vocab_size=128, hidden_size=16, n_layers=4, n_heads=2, head_dim=12)
    tok = CharTokenizer()
    core, _, _ = R2.choose_words_v2(tok, R2.CONFIG_V2["candidates"], 6, 2, 3)
    roles = R2.roles_for_v2(0, core)
    states = R2.read_states_std(roles, (4, 8, 12, 16))
    cfg = {"lora_r": 4, "lora_alpha": 8}

    inject_lora(model, r=4, alpha=8)
    p10_sd = lora_state_dict(model)
    b_sd = {k: torch.zeros_like(v) for k, v in p10_sd.items()}
    remove_lora(model)

    p10_base = {"A_own": 0.90, "O_own": 0.05, "S_own": 0.85, "emission": 1.0, "word_mass": 0.95}
    b_base = {"A_own": 0.65, "O_own": 0.65, "S_own": 0.00, "emission": 1.0, "word_mass": 0.95}

    # Tool 3 synthetic responses across 4 layers:
    # B -> P10 (nec): L0 drop=0.80 emit=0.50 (FAIL), L1 drop=0.65 emit=0.96 (PASS),
    #                 L2 drop=0.55 emit=0.98 (PASS), L3 drop=0.10 (NOT checked).
    # P10 -> B (suf): L0 gain=0.70 O=0.25, L1 gain=0.60 O=0.22, L2 gain=0.55 O=0.20 (top-3 all O>0.15),
    #                 L3 gain=0.45 O=0.10 emit=0.97 (4th checked via best O<=0.15 -> PASS!).
    nec_tbl = {
        0: (0.70, 0.65, 0.50),  # S=0.05 -> drop=0.80
        1: (0.85, 0.65, 0.96),  # S=0.20 -> drop=0.65
        2: (0.90, 0.60, 0.98),  # S=0.30 -> drop=0.55
        3: (0.80, 0.05, 0.99),  # S=0.75 -> drop=0.10
    }
    suf_tbl = {
        0: (0.95, 0.25, 0.99),  # S=0.70 -> gain=0.70, O>0.15
        1: (0.82, 0.22, 0.99),  # S=0.60 -> gain=0.60, O>0.15
        2: (0.75, 0.20, 0.99),  # S=0.55 -> gain=0.55, O>0.15
        3: (0.55, 0.10, 0.97),  # S=0.45 -> gain=0.45, O<=0.15 -> PASS
    }

    t3_em_calls = []
    # Distinguish B->P10 vs P10->B via cache tensor identity or current lora_B norm:
    # easier: tag cache tensors via monkeypatching _cache_all_layer_residuals.
    cache_calls = {"n": 0}

    def fake_cache_res(_m, _pb):
        cache_calls["n"] += 1
        tag = 1.0 if cache_calls["n"] == 1 else 0.0  # 1st call is P10, 2nd is B
        return [torch.full((1,), tag) for _ in range(4)]

    def fake_eval_res(_m, _tok, _st, _pb, l_idx, cached_layer, site, *args, check_emission=False, **kw):
        is_suf = float(cached_layer[0]) == 1.0  # cached from P10 -> patching P10 into B
        a, o, em = (suf_tbl if is_suf else nec_tbl)[l_idx]
        if check_emission:
            t3_em_calls.append(("suf" if is_suf else "nec", site, l_idx))
        return {
            "A_own": a, "O_own": o, "S_own": round(a - o, 6),
            "emission": em if check_emission else None, "word_mass": 0.95,
        }

    monkeypatch.setattr(IP2, "_cache_all_layer_residuals", fake_cache_res)
    monkeypatch.setattr(IP2, "_eval_with_residual_patch", fake_eval_res)
    try:
        t3 = IP2.run_tool3_patch(model, tok, p10_sd, b_sd, cfg, states, p10_base, b_base)
    finally:
        remove_lora(model)

    # Necessity checked top-3 layers (0, 1, 2), skipped layer 3, and picked L1 (passing bar).
    for key in ("B_to_P10_T", "B_to_P10_last"):
        by_l = {r["layer"]: r for r in t3[key]}
        assert by_l[0]["emission"] == 0.50
        assert by_l[1]["emission"] == 0.96
        assert by_l[2]["emission"] == 0.98
        assert by_l[3]["emission"] is None
        assert t3["best"][key]["layer"] == 1
        assert SC2._passes_nec_bar(t3["best"][key]) is True

    # Sufficiency checked top-3 (0, 1, 2) PLUS best O_own<=0.15 (L3), and picked L3.
    for key in ("P10_to_B_T", "P10_to_B_last"):
        by_l = {r["layer"]: r for r in t3[key]}
        assert all(by_l[l]["emission"] is not None for l in (0, 1, 2, 3))
        assert t3["best"][key]["layer"] == 3
        assert SC2._passes_suf_bar(t3["best"][key]) is True

    # Tool 4 head patching: 2 layers x 2 heads = 4 heads.
    o_cache_calls = {"n": 0}

    def fake_cache_o(_m, _pb, target_layers, _nh):
        o_cache_calls["n"] += 1
        tag = 1.0 if o_cache_calls["n"] == 1 else 0.0  # 1st=P10, 2nd=B
        return {l: torch.full((1,), tag) for l in target_layers}

    head_nec_tbl = {
        (0, 0): (0.70, 0.65, 0.40),  # drop=0.80 emit=0.40 FAIL
        (0, 1): (0.85, 0.65, 0.95),  # drop=0.65 emit=0.95 PASS
        (1, 0): (0.90, 0.60, 0.97),  # drop=0.55 emit=0.97 PASS
        (1, 1): (0.80, 0.05, 0.99),  # drop=0.10 NOT checked
    }
    head_suf_tbl = {
        (0, 0): (0.95, 0.25, 0.99),  # gain=0.70 O>0.15
        (0, 1): (0.82, 0.22, 0.99),  # gain=0.60 O>0.15
        (1, 0): (0.75, 0.20, 0.99),  # gain=0.55 O>0.15
        (1, 1): (0.55, 0.10, 0.96),  # gain=0.45 O<=0.15 PASS
    }

    def fake_eval_head(_m, _tok, _st, _pb, l_idx, h_idx, cached_o, *args, check_emission=False, **kw):
        is_suf = float(cached_o[0]) == 1.0
        a, o, em = (head_suf_tbl if is_suf else head_nec_tbl)[(l_idx, h_idx)]
        return {
            "A_own": a, "O_own": o, "S_own": round(a - o, 6),
            "emission": em if check_emission else None, "word_mass": 0.95,
        }

    monkeypatch.setattr(IP2, "_cache_o_proj_inputs", fake_cache_o)
    monkeypatch.setattr(IP2, "_eval_with_head_patch", fake_eval_head)
    try:
        t4 = IP2.run_tool4_attention(
            model, tok, {"P10": p10_sd, "B": b_sd}, cfg, states, p10_base, b_base, top_layers=[0, 1]
        )
    finally:
        remove_lora(model)

    h_nec = {(r["layer"], r["head"]): r for r in t4["head_patch_B_to_P10"]}
    assert h_nec[(0, 0)]["emission"] == 0.40
    assert h_nec[(0, 1)]["emission"] == 0.95
    assert h_nec[(1, 0)]["emission"] == 0.97
    assert h_nec[(1, 1)]["emission"] is None

    h_suf = {(r["layer"], r["head"]): r for r in t4["head_patch_P10_to_B"]}
    assert all(h_suf[k]["emission"] is not None for k in head_suf_tbl)

    # Confirm scorer recognizes both Tool 3 and Tool 4 as passing both nec and suf.
    synth_interp = {0: {"seed": 0, "baseline": {"P10": p10_base, "B": b_base}, "tool3_patch": t3, "tool4_attention": t4}}
    s3 = SC2._score_tool3(synth_interp, [0], None)
    s4 = SC2._score_tool4(synth_interp, [0], None)
    assert s3["positions"]["T"]["nec_pass"] == 1 and s3["positions"]["T"]["suf_pass"] == 1
    assert s3["positions"]["last"]["nec_pass"] == 1 and s3["positions"]["last"]["suf_pass"] == 1
    assert s4["nec_pass"] == 1 and s4["suf_pass"] == 1
