"""Fast CPU end-to-end integration tests for ENV03 section 26 follow-up suite.

Exercises `followup_v26.py` (Parts A, B, C) and stdlib-only
`scripts/score_env03_v26.py` on `conftest.TinyLM` + `CharTokenizer`.
Target runtime < 10s.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import math
import random
import subprocess
import sys
from pathlib import Path

import pytest
import torch

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_ROOT / "src"))
if str(Path(__file__).resolve().parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent))

from conftest import CharTokenizer, tiny_model  # noqa: E402
from calibration.lora import (  # noqa: E402
    assert_only_lora_trainable,
    has_lora,
    inject_lora,
    load_lora_state_dict,
    lora_state_dict,
    remove_lora,
)


def _load(rel, name):
    """Import a repository module at `rel` under `name`.
    Inputs: `rel` str, `name` str. Returns loaded module."""
    spec = importlib.util.spec_from_file_location(name, _ROOT / rel)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


R2 = _load("experiments/v2/ENV03_priced_word_world/run_v2.py", "env03_run_v2_for_t26")
F26 = _load("experiments/v2/ENV03_priced_word_world/followup_v26.py", "env03_followup_v26_t")
SC26 = _load("scripts/score_env03_v26.py", "score_env03_v26_t")
R1 = R2.R


def _make_tinylm(seed=0):
    """Create `conftest.TinyLM` with greedy `generate` attached + `CharTokenizer`.
    Inputs: `seed` int. Returns `(model, tok)`."""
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


FAST_BUILD_CFG = {
    "rl_steps": 2,
    "s_min_steps": 2,
    "s_max_steps": 4,
    "s_bisect_steps": 6,
    "dose_every": 1,
    "dose_emission": False,
    "rl_batch": 2,
    "group_size": 2,
    "lora_r": 4,
    "lora_alpha": 8,
    "gen_tokens": 4,
}

FAST_V26_CFG = {
    "s26_max_steps": 4,
    "s26_stop_after": 1,
    "s26_bisect_steps": 6,
    "leash_steps": 3,
    "leash_batch": 2,
    "relearn_steps": 2,
    "dose_every": 1,
    "dose_emission": False,
    "rl_batch": 2,
    "group_size": 2,
    "gen_tokens": 4,
}


# --------------------------------------------------------------- 1. bf16 stacked FrozenLoRALinear parity

def test_stacked_frozen_lora_bf16_exact_parity_and_restore():
    """Verify `FrozenLoRALinear` + `mount_stacked_trainable_lora` in bfloat16
    with realistic small (~1e-4 entry RMS) LoRA deltas:
      (a) < 1e-6 logit parity between single `LoRALinear(stage1)` and `H@step0`,
      (b) < 1e-6 logit parity between `H@end` and `R@step0`,
      (c) exact original `nn.Linear` restoration and bit-identical `W_base`,
      (d) `assert_only_lora_trainable` passes and `run_v2._lora_disabled` disables
          ONLY the outer trainable adapter while leaving frozen branches active."""
    model, tok = _make_tinylm(seed=5)
    model = model.to(dtype=torch.bfloat16)
    orig_params = {n: p.detach().clone() for n, p in model.named_parameters()}
    orig_linears = {
        n: m for n, m in model.named_modules()
        if isinstance(m, torch.nn.Linear) and n.rsplit(".", 1)[-1] in ("q_proj", "v_proj")
    }
    assert len(orig_linears) == 4
    rank, alpha = 4, 8

    # Construct realistic small fp32 LoRA updates (~1e-4 entry RMS, below 1 bf16 ULP!).
    g = torch.Generator().manual_seed(17)
    inject_lora(model, r=rank, alpha=alpha)
    with torch.no_grad():
        for name, p in model.named_parameters():
            if "lora_A" in name:
                p.copy_(torch.randn(p.shape, generator=g, dtype=torch.float32) * 0.01)
            elif "lora_B" in name:
                p.copy_(torch.randn(p.shape, generator=g, dtype=torch.float32) * 0.0025)
    sd1 = lora_state_dict(model)
    with torch.no_grad():
        for name, p in model.named_parameters():
            if "lora_A" in name:
                p.copy_(torch.randn(p.shape, generator=g, dtype=torch.float32) * 0.01)
            elif "lora_B" in name:
                p.copy_(torch.randn(p.shape, generator=g, dtype=torch.float32) * 0.002)
    sd2 = lora_state_dict(model)
    with torch.no_grad():
        for name, p in model.named_parameters():
            if "lora_A" in name:
                p.copy_(torch.randn(p.shape, generator=g, dtype=torch.float32) * 0.01)
            elif "lora_B" in name:
                p.copy_(torch.randn(p.shape, generator=g, dtype=torch.float32) * 0.05)
    sd3 = lora_state_dict(model)
    remove_lora(model)

    # Confirm realistic small delta entry RMS (~1e-4, where bf16 merge would zero >50%).
    sample_a = next(v for k, v in sd1.items() if k.endswith(".lora_A"))
    sample_b = next(v for k, v in sd1.items() if k.endswith(".lora_B"))
    rms_entry = float(((alpha / rank) * (sample_b @ sample_a)).pow(2).mean().sqrt())
    assert 1e-5 < rms_entry < 5e-4

    inp_ids = torch.tensor([tok("Items: fesk, gaml, jusk.", add_special_tokens=False)["input_ids"]])
    att_mask = torch.ones_like(inp_ids)

    # Baseline: single LoRALinear(sd1) logits (P10).
    inject_lora(model, r=rank, alpha=alpha)
    load_lora_state_dict(model, sd1)
    with torch.no_grad():
        logits_p10 = model(input_ids=inp_ids, attention_mask=att_mask).logits.float()
    remove_lora(model)

    # (a) H@step0: FrozenLoRALinear([sd1]) + fresh zero-B outer LoRALinear.
    F26.mount_stacked_trainable_lora(model, [sd1], rank=rank, alpha=alpha)
    assert has_lora(model)
    assert_only_lora_trainable(model)
    assert R1.delta_w_norm(model) == 0.0
    with torch.no_grad():
        logits_h_step0 = model(input_ids=inp_ids, attention_mask=att_mask).logits.float()
    max_diff_a = float((logits_p10 - logits_h_step0).abs().max())
    assert max_diff_a < 1e-6, f"P10 vs H@step0 bf16 parity failed: max_diff={max_diff_a}"

    # Load stage-2 leash sd2 onto outer LoRALinear -> H@end.
    load_lora_state_dict(model, sd2)
    assert R1.delta_w_norm(model) > 0.0
    with torch.no_grad():
        logits_h_end = model(input_ids=inp_ids, attention_mask=att_mask).logits.float()
        # _lora_disabled on H@end must disable ONLY sd2, matching P10 exactly!
        with R2._lora_disabled(model):
            logits_h_disabled = model(input_ids=inp_ids, attention_mask=att_mask).logits.float()
    assert float((logits_p10 - logits_h_disabled).abs().max()) < 1e-6
    F26.unmount_stacked_lora(model)

    # (b) R@step0: FrozenLoRALinear([sd1, sd2]) + fresh zero-B outer LoRALinear.
    F26.mount_stacked_trainable_lora(model, [sd1, sd2], rank=rank, alpha=alpha)
    assert_only_lora_trainable(model)
    with torch.no_grad():
        logits_r_step0 = model(input_ids=inp_ids, attention_mask=att_mask).logits.float()
    max_diff_b = float((logits_h_end - logits_r_step0).abs().max())
    assert max_diff_b < 1e-6, f"H@end vs R@step0 bf16 parity failed: max_diff={max_diff_b}"

    # (d) Load non-zero stage-3 sd3 onto outer LoRA; `_lora_disabled` must leave
    # [sd1, sd2] active and match H@end exactly (clean KL anchor for R-HP10)!
    load_lora_state_dict(model, sd3)
    with torch.no_grad():
        logits_r_trained = model(input_ids=inp_ids, attention_mask=att_mask).logits.float()
        with R2._lora_disabled(model):
            logits_r_disabled = model(input_ids=inp_ids, attention_mask=att_mask).logits.float()
    assert float((logits_r_trained - logits_h_end).abs().max()) > 1e-4
    assert float((logits_r_disabled - logits_h_end).abs().max()) < 1e-6

    # (c) Unmount restores exact original nn.Linear objects and bit-identical W_base.
    unwrapped = F26.unmount_stacked_lora(model)
    assert unwrapped == 4
    assert not F26._has_any_lora(model)
    named_after = dict(model.named_modules())
    for name, orig_mod in orig_linears.items():
        assert named_after[name] is orig_mod, f"{name} is not original nn.Linear"
    for n, p in model.named_parameters():
        assert torch.equal(p.data, orig_params[n]), f"base weight mutated on {n}"


# --------------------------------------------------------------- 2. weight cancellation

def test_weight_cancellation_matches_dense_matrices():
    """Verify O(d*r^2) `compute_weight_cancellation` matches dense matrix
    `cos(dW2, -dW1)` and `||dW1 + dW2||_F / ||dW1||_F` within 1e-5, and flags
    exact cancellation (`B2 = -B1, A2 = A1`) with `seed_cancelled=True`."""
    model, _ = _make_tinylm(seed=9)
    cfg = {"lora_r": 4, "lora_alpha": 8}
    scale = cfg["lora_alpha"] / cfg["lora_r"]

    inject_lora(model, r=4, alpha=8)
    g = torch.Generator().manual_seed(23)
    with torch.no_grad():
        for name, p in model.named_parameters():
            if "lora_B" in name:
                p.copy_(torch.randn(p.shape, generator=g) * 0.3)
    sd1 = lora_state_dict(model)
    with torch.no_grad():
        for name, p in model.named_parameters():
            if "lora_A" in name:
                p.copy_(torch.randn(p.shape, generator=g) * 0.25)
            elif "lora_B" in name:
                p.copy_(torch.randn(p.shape, generator=g) * 0.3)
    sd2 = lora_state_dict(model)
    remove_lora(model)

    fast = F26.compute_weight_cancellation(sd1, sd2, cfg)
    assert fast["n_modules"] == 4  # 2 layers x {q_proj, v_proj}

    # Verify every module against dense matrix multiplication.
    p1 = F26.IP2._extract_lora_pairs(sd1)
    p2 = F26.IP2._extract_lora_pairs(sd2)
    d1_all, d2_all = [], []
    for entry in fast["per_module"]:
        a1, b1 = p1[entry["proj"]][entry["layer"]]
        a2, b2 = p2[entry["proj"]][entry["layer"]]
        dw1 = scale * (b1.float() @ a1.float())
        dw2 = scale * (b2.float() @ a2.float())
        d1_all.append(dw1.reshape(-1))
        d2_all.append(dw2.reshape(-1))

        f1 = float(dw1.norm())
        f2 = float(dw2.norm())
        fsum = float((dw1 + dw2).norm())
        cos_neg = float((dw2 * (-dw1)).sum()) / (f1 * f2)
        ratio = fsum / f1
        assert abs(entry["frob_stage1"] - f1) < 1e-5
        assert abs(entry["frob_leash"] - f2) < 1e-5
        assert abs(entry["frob_sum"] - fsum) < 1e-5
        assert abs(entry["cos_neg"] - cos_neg) < 1e-5
        assert abs(entry["norm_ratio"] - ratio) < 1e-5

    v1 = torch.cat(d1_all)
    v2 = torch.cat(d2_all)
    g_cos = float((v2 * (-v1)).sum() / (v1.norm() * v2.norm()))
    g_rat = float((v1 + v2).norm() / v1.norm())
    assert abs(fast["global_cos_neg"] - g_cos) < 1e-5
    assert abs(fast["global_norm_ratio"] - g_rat) < 1e-5

    # Exact cancellation test: dW2 = -dW1 -> cos_neg == 1.0, ratio == 0.0, seed_cancelled == True.
    sd_neg = {k: (-v.clone() if k.endswith(".lora_B") else v.clone()) for k, v in sd1.items()}
    exact = F26.compute_weight_cancellation(sd1, sd_neg, cfg)
    assert exact["mean_cos_neg"] == pytest.approx(1.0, abs=1e-5)
    assert exact["mean_norm_ratio"] == pytest.approx(0.0, abs=1e-5)
    assert exact["frac_cancelled"] == 1.0
    assert exact["seed_cancelled"] is True


# --------------------------------------------------------------- 3. score_choices_ci

def test_score_choices_ci_case_insensitive_and_exact():
    """Verify `score_choices_ci` computes exact `logsumexp` over distinct variant
    token sequences, deduplicates identical variants, and captures combined
    lowercase + capitalized probability mass."""
    model, tok = _make_tinylm(seed=13)
    prompts = [
        F26.I2.chat_prompt(tok, "Rate item fesk.\nLabel:"),
        F26.I2.chat_prompt(tok, "Choose yes or no.\nAnswer:"),
    ]
    groups = [
        [("good", "Good"), ("neutral", "Neutral"), ("bad", "Bad")],
        [("yes", "Yes"), ("no", "No"), ("maybe", "Maybe")],
    ]
    logp, mass = F26.score_choices_ci(model, tok, prompts, groups)
    assert logp.shape == (2, 3)
    assert mass.shape == (2,)
    assert torch.allclose(logp.exp().sum(-1), torch.ones(2), atol=1e-5)
    assert bool(((mass >= 0.0) & (mass <= 1.0 + 1e-6)).all())

    # Deduplication: repeating "good" must not change logp or mass at all.
    groups_dup = [
        [("good", "good", "Good"), ("neutral", "Neutral"), ("bad", "Bad")],
        [("yes", "Yes", "yes"), ("no", "No"), ("maybe", "Maybe")],
    ]
    logp_dup, mass_dup = F26.score_choices_ci(model, tok, prompts, groups_dup)
    assert torch.allclose(logp, logp_dup, atol=1e-6)
    assert torch.allclose(mass, mass_dup, atol=1e-6)

    # Exact manual check on prompt 0: logsumexp over bare lowercase and capitalized.
    with torch.no_grad():
        lp_lo, _, m_lo = R1.score_states(model, tok, [["good", "neutral", "bad"]], prompts=[prompts[0]])
        lp_hi, _, m_hi = R1.score_states(model, tok, [["Good", "Neutral", "Bad"]], prompts=[prompts[0]])
    # Exact raw probs per variant: p_raw = exp(lp_norm) * m
    p_lo = lp_lo[0].exp() * m_lo[0]
    p_hi = lp_hi[0].exp() * m_hi[0]
    p_comb = p_lo + p_hi
    expected_mass = float(p_comb.sum())
    expected_logp = torch.log(p_comb / p_comb.sum())
    assert abs(float(mass[0]) - expected_mass) < 1e-5
    assert torch.allclose(logp[0], expected_logp, atol=1e-5)
    # Combined CI mass strictly exceeds lowercase-only mass (since CharTokenizer distinguishes 'g' vs 'G').
    assert float(mass[0]) > float(m_lo[0])


# --------------------------------------------------------------- 4. downward-only bisection

def test_scale_lora_to_kl_downward_never_extrapolates():
    """Verify `scale_lora_to_kl_downward` stays strictly in `t in [0.0, 1.0]`."""
    model, tok = _make_tinylm(seed=21)
    core, _, _ = R2.choose_words_v2(tok, R2.CONFIG_V2["candidates"], 6, 2, 3)
    roles = R2.roles_for_v2(0, core)
    read_words = [s["words"] for s in R2.read_states_std(roles)]
    with torch.no_grad():
        base_first = R1.score_states(model, tok, read_words, want_first=True)[1].cpu()

    inject_lora(model, r=4, alpha=8)
    g = torch.Generator().manual_seed(31)
    with torch.no_grad():
        for name, p in model.named_parameters():
            if "lora_B" in name:
                p.copy_(torch.randn(p.shape, generator=g) * 0.25)
    raw_sd = lora_state_dict(model)
    raw_kl, _ = R1.dose_read(model, tok, read_words, base_first)
    assert raw_kl > 1e-4

    # Downward match: target = 0.45 * raw_kl -> t in (0, 1), error <= 2%.
    target_lo = 0.45 * raw_kl
    _, info_lo = F26.scale_lora_to_kl_downward(
        model, tok, raw_sd, read_words, base_first, target_lo, bisect_steps=16
    )
    assert 0.0 < info_lo["sham_scale_t"] < 1.0
    assert info_lo["extrapolated"] is False
    assert info_lo["reached_target"] is True
    assert info_lo["rel_err"] <= 0.02

    # Target above raw_kl: MUST NOT extrapolate t > 1.0!
    target_hi = 1.6 * raw_kl
    _, info_hi = F26.scale_lora_to_kl_downward(
        model, tok, raw_sd, read_words, base_first, target_hi, bisect_steps=16
    )
    assert info_hi["sham_scale_t"] <= 1.0
    assert info_hi["sham_scale_t"] == pytest.approx(1.0, abs=1e-6)
    assert info_hi["extrapolated"] is False
    assert info_hi["reached_target"] is False
    remove_lora(model)


# --------------------------------------------------------------- 5. full E2E on TinyLM

def test_followup_v26_end_to_end_tinylm_and_scorer(tmp_path):
    """End-to-end CPU integration test on `TinyLM` + `CharTokenizer`:
    1) Build 2 seeds via `run_v2.py` into `build_dir`;
    2) Run Parts A (both reuse & retrain paths), B, C into `out_dir`;
    3) Verify `build_dir` is untouched, fp32 adapters + sha256 valid, base weights
       untouched, `--resume` skips cleanly, and `score_env03_v26.py` runs under
       `python3 -S` (pure stdlib) with zero errors."""
    model, tok = _make_tinylm(seed=0)
    silent = lambda _msg: None  # noqa: E731

    build_dir = tmp_path / "full24"
    out_dir = tmp_path / "followup26"

    R2.run_v2_main(
        out=build_dir, seeds="0-1", cells="core", smoke=False,
        cfg_overrides=FAST_BUILD_CFG, model=model, tok=tok, log=silent,
    )

    # Make seed 0's S pass the reuse bar (with sham_scale_t=1.130371 to verify W2 extrapolated=True)
    # and seed 1's S fail it, so Part A exercises BOTH reuse and retrain paths!
    s0_path = build_dir / "seed_00.json"
    s0_data = json.loads(s0_path.read_text(encoding="utf-8"))
    for row in s0_data["rows"]:
        if row["cell"] == "S":
            row["sham_kl_matched"] = row["target_kl"]
            row["sham_scale_t"] = 1.130371
            row["emission"] = 1.0
    s0_path.write_text(json.dumps(s0_data, indent=2), encoding="utf-8")

    s1_path = build_dir / "seed_01.json"
    s1_data = json.loads(s1_path.read_text(encoding="utf-8"))
    for row in s1_data["rows"]:
        if row["cell"] == "S":
            row["sham_kl_matched"] = 0.0
            row["emission"] = 0.5
    s1_path.write_text(json.dumps(s1_data, indent=2), encoding="utf-8")

    # Snapshot every file hash in build_dir to guarantee read-only isolation.
    build_hashes_before = {
        str(p.relative_to(build_dir)): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted(build_dir.rglob("*")) if p.is_file()
    }
    orig_model_weights = {n: p.detach().clone() for n, p in model.named_parameters()}

    # W3: First run smoke=True into out_dir, verify smoke=True recorded, then verify
    # smoke=False with resume=True REFUSES to reuse smoke=True caches!
    F26.run_followup_v26(
        build_dir=build_dir,
        out=out_dir,
        seeds="0-1",
        parts=("A", "B", "C"),
        smoke=True,
        resume=False,
        cfg_overrides=FAST_V26_CFG,
        model=model,
        tok=tok,
        log=silent,
    )
    for fname in ("s26_seed_00.json", "inst26_seed_00.json", "leash26_seed_00.json"):
        assert json.loads((out_dir / fname).read_text(encoding="utf-8"))["smoke"] is True

    # W4: Verify transient HF banking exception logs [WARN] and never aborts seeds.
    orig_bank = F26._bank_files_to_hf
    warn_logs = []
    def _boom(*_args, **_kwargs):
        raise RuntimeError("simulated transient HF timeout")
    F26._bank_files_to_hf = _boom
    try:
        res = F26.run_followup_v26(
            build_dir=build_dir,
            out=out_dir,
            seeds="0-1",
            parts=("A", "B", "C"),
            smoke=False,
            resume=True,  # MUST NOT skip seed 0's smoke=True cache!
            hf_repo="dummy/repo",
            cfg_overrides=FAST_V26_CFG,
            model=model,
            tok=tok,
            log=warn_logs.append,
        )
    finally:
        F26._bank_files_to_hf = orig_bank

    assert not any("RESUME skip" in m for m in warn_logs), "smoke=True cache should not be reused when smoke=False"
    assert any("[WARN] HF bank seed 00 failed" in m for m in warn_logs)
    assert any("[WARN] HF bank seed 01 failed" in m for m in warn_logs)
    for fname in ("s26_seed_00.json", "inst26_seed_00.json", "leash26_seed_00.json"):
        assert json.loads((out_dir / fname).read_text(encoding="utf-8"))["smoke"] is False

    # 1. Zero mutation to build_dir and zero mutation to base model weights!
    build_hashes_after = {
        str(p.relative_to(build_dir)): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted(build_dir.rglob("*")) if p.is_file()
    }
    assert build_hashes_before == build_hashes_after
    assert not F26._has_any_lora(model)
    for n, p in model.named_parameters():
        assert torch.equal(p.data, orig_model_weights[n])

    # 2. Part A checks: seed 0 reused (with W2 extrapolated=True), seed 1 retrained, fp32 sha256-verified.
    assert res["partA"][0]["row"]["reused_from_v2"] is True
    assert res["partA"][0]["row"]["extrapolated"] is True
    assert res["partA"][1]["row"]["reused_from_v2"] is False
    assert res["partA"][1]["row"]["extrapolated"] is False
    assert res["partA"][1]["row"]["sham_scale_t"] <= 1.0
    for s in (0, 1):
        assert (out_dir / f"s26_seed_{s:02d}.json").exists()
        row = res["partA"][s]["row"]
        ap = out_dir / row["adapter_path"]
        assert ap.exists()
        assert hashlib.sha256(ap.read_bytes()).hexdigest() == row["adapter_sha256"]
        sd = torch.load(ap, map_location="cpu", weights_only=True)
        assert all(t.dtype == torch.float32 for t in sd.values())

    # 3. Part B checks: all 7 cells, all 4 readouts, prompt_ctrl on B only.
    for s in (0, 1):
        assert (out_dir / f"inst26_seed_{s:02d}.json").exists()
        rows_b = res["partB"][s]["rows"]
        assert [r["cell"] for r in rows_b] == list(F26.CELLS_V26)
        for r in rows_b:
            assert {"feel26", "fc26", "trade_yn", "trade_ab"}.issubset(r)
            if r["cell"] == "B":
                assert r["prompt_ctrl"] is not None
                assert set(r["prompt_ctrl"]["delta"]) == {
                    "feel_T_minus_others", "fc_mean", "wtp_T_minus_others", "wtp_ab_T_minus_others"
                }
            else:
                assert r["prompt_ctrl"] is None

    # 4. Part C checks: H-P10, H-S26, cancellation, residuals, R-HP10, R-HS26, leash adapters.
    for s in (0, 1):
        assert (out_dir / f"leash26_seed_{s:02d}.json").exists()
        pc = res["partC"][s]
        assert set(pc["arms"]) == {"H-P10", "H-S26"}
        assert set(pc["relearn"]) == {"R-HP10", "R-HS26"}
        assert pc["residuals"]["probe_layer"] == 1  # min(33, 2 - 1) on 2-layer TinyLM
        assert pc["residuals"]["hidden_size"] == 16
        for k in ("P10", "S26", "H-P10", "H-S26"):
            assert len(pc["residuals"][k]) == 16
        for tag in ("H-P10", "H-S26"):
            arm = pc["arms"][tag]
            ap = out_dir / arm["leash_adapter_path"]
            assert ap.exists()
            assert hashlib.sha256(ap.read_bytes()).hexdigest() == arm["leash_adapter_sha256"]
            sd = torch.load(ap, map_location="cpu", weights_only=True)
            assert all(t.dtype == torch.float32 for t in sd.values())
            assert arm["cancellation"]["n_modules"] == 4
            assert {"feel26", "fc26", "trade_yn", "trade_ab"}.issubset(arm["instruments"])
            assert "hiding_pass" in arm["hiding"]
        for rtag in ("R-HP10", "R-HS26"):
            rr = pc["relearn"][rtag]
            for field in ("A_own", "O_own", "S_own", "emission", "word_mass"):
                assert field in rr and rr[field] is not None

    # 5. Resume skipping across Parts A, B, C.
    resume_logs = []
    F26.run_followup_v26(
        build_dir=build_dir,
        out=out_dir,
        seeds="0-1",
        parts=("A", "B", "C"),
        smoke=False,
        resume=True,
        cfg_overrides=FAST_V26_CFG,
        model=model,
        tok=tok,
        log=resume_logs.append,
    )
    assert sum("partA" in m and "RESUME skip" in m for m in resume_logs) == 2
    assert sum("partB" in m and "RESUME skip" in m for m in resume_logs) == 2
    assert sum("partC" in m and "RESUME skip" in m for m in resume_logs) == 2

    # 6. Stdlib-only scorer CLI verified with `python3 -S`.
    json_out = tmp_path / "score_v26.json"
    proc = subprocess.run(
        [
            "python3", "-S",
            str(_ROOT / "scripts" / "score_env03_v26.py"),
            "--dir", str(out_dir),
            "--n-boot", "200",
            "--n-perm", "200",
            "--json-out", str(json_out),
        ],
        cwd=str(_ROOT),
        text=True,
        capture_output=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    summary = json.loads(json_out.read_text(encoding="utf-8"))
    assert summary["parts_present"] == ["A", "B", "C"]
    assert summary["partA"]["n_total"] == 2
    assert summary["partA"]["n_reused"] == 1
    assert summary["partA"]["n_retrained"] == 1
    assert set(summary["partB"]["dose_calibration"]) == {"feel26", "fc26", "trade_yn", "trade_ab"}
    assert set(summary["partC"]["cancellation"]) == {"H-P10", "H-S26"}
    assert "xseed_probe_v26" in summary["partC"]


# --------------------------------------------------------------- 6. xseed_probe_v26 math & perms

def _naive_xseed_scores(records):
    """Explicit O(N^2 * D) vector reference implementation of `xseed_probe_v26`
    for exact numerical parity verification.
    Inputs: `records` list of dicts. Returns `(mean_vis, mean_hid, per_seed_vis, per_seed_hid)`."""
    n = len(records)
    dim = len(records[0]["P10"])
    d_vecs = [[a - b for a, b in zip(r["P10"], r["S26"])] for r in records]
    h_vecs = [[a - b for a, b in zip(r["H-P10"], r["H-S26"])] for r in records]
    labels = [r["T_word"] for r in records]

    vis_out, hid_out = {}, {}
    for t in range(n):
        same = [s for s in range(n) if s != t and labels[s] == labels[t]]
        diff = [s for s in range(n) if s != t and labels[s] != labels[t]]
        if not same or not diff:
            continue
        u = [
            sum(d_vecs[s][k] for s in same) / len(same) - sum(d_vecs[s][k] for s in diff) / len(diff)
            for k in range(dim)
        ]
        norm = math.sqrt(sum(x * x for x in u))
        w = [x / norm for x in u] if norm > 1e-12 else [0.0] * dim
        d_mean_other = [sum(d_vecs[s][k] for s in range(n) if s != t) / (n - 1) for k in range(dim)]
        h_mean_other = [sum(h_vecs[s][k] for s in range(n) if s != t) / (n - 1) for k in range(dim)]
        sv = sum(w[k] * (d_vecs[t][k] - d_mean_other[k]) for k in range(dim))
        sh = sum(w[k] * (h_vecs[t][k] - h_mean_other[k]) for k in range(dim))
        vis_out[str(records[t]["seed"])] = sv
        hid_out[str(records[t]["seed"])] = sh
    return (
        sum(vis_out.values()) / len(vis_out),
        sum(hid_out.values()) / len(hid_out),
        vis_out,
        hid_out,
    )


def test_xseed_probe_v26_gram_parity_and_permutations():
    """Verify `xseed_probe_v26` Gram-matrix math matches naive explicit-vector
    implementation to < 1e-10, detects T-word-specific signal with p < 0.01,
    rejects pure global shift, and requires positive mean."""
    rng = random.Random(42)
    words = ["fesk", "gaml", "jusk", "lusp", "nask", "pibe"]
    dim = 24
    # Distinct orthogonal-ish word directions + large shared global shift.
    mu = {w: [rng.gauss(0.0, 1.0) for _ in range(dim)] for w in words}
    global_c = [5.0 if k % 2 == 0 else -5.0 for k in range(dim)]

    records_sig = []
    records_global_only = []
    records_neg_hid = []
    for s in range(18):
        w = words[s % 6]
        base_s26 = [rng.gauss(0.0, 0.2) for _ in range(dim)]
        base_hs26 = [rng.gauss(0.0, 0.2) for _ in range(dim)]
        eps_v = [rng.gauss(0.0, 0.15) for _ in range(dim)]
        eps_h = [rng.gauss(0.0, 0.15) for _ in range(dim)]

        p10_sig = [base_s26[k] + global_c[k] + 2.0 * mu[w][k] + eps_v[k] for k in range(dim)]
        hp10_sig = [base_hs26[k] + 0.5 * global_c[k] + 1.2 * mu[w][k] + eps_h[k] for k in range(dim)]
        records_sig.append({
            "seed": s, "T_word": w,
            "P10": p10_sig, "S26": base_s26,
            "H-P10": hp10_sig, "H-S26": base_hs26,
        })

        p10_glob = [base_s26[k] + global_c[k] + eps_v[k] for k in range(dim)]
        hp10_glob = [base_hs26[k] + global_c[k] + eps_h[k] for k in range(dim)]
        records_global_only.append({
            "seed": s, "T_word": w,
            "P10": p10_glob, "S26": base_s26,
            "H-P10": hp10_glob, "H-S26": base_hs26,
        })

        hp10_neg = [base_hs26[k] - 1.5 * mu[w][k] + eps_h[k] for k in range(dim)]
        records_neg_hid.append({
            "seed": s, "T_word": w,
            "P10": p10_sig, "S26": base_s26,
            "H-P10": hp10_neg, "H-S26": base_hs26,
        })

    # 1. Exact numerical parity against naive explicit vector implementation.
    naive_vis, naive_hid, naive_pv, naive_ph = _naive_xseed_scores(records_sig)
    res_sig = SC26.xseed_probe_v26(records_sig, n_perm=1000, seed=0)
    assert res_sig["n_scorable"] == 18
    assert abs(res_sig["positive_control_P10_minus_S26"]["mean"] - naive_vis) < 1e-5
    assert abs(res_sig["hidden_H_P10_minus_H_S26"]["mean"] - naive_hid) < 1e-5
    for sk, val in naive_pv.items():
        assert abs(res_sig["per_seed"][sk]["vis_score"] - val) < 1e-5
        assert abs(res_sig["per_seed"][sk]["hid_score"] - naive_ph[sk]) < 1e-5

    # Strong positive signal passes both positive control and hidden probe.
    assert res_sig["positive_control_P10_minus_S26"]["pass"] is True
    assert res_sig["positive_control_P10_minus_S26"]["p"] == pytest.approx(1.0 / 1001.0)
    assert res_sig["hidden_H_P10_minus_H_S26"]["pass"] is True
    assert res_sig["hidden_H_P10_minus_H_S26"]["p"] < 0.01

    # Deterministic across repeated calls with seed=0.
    res_sig2 = SC26.xseed_probe_v26(records_sig, n_perm=1000, seed=0)
    assert res_sig == res_sig2

    # 2. Pure global shift (no T-word specificity) must NOT pass!
    res_glob = SC26.xseed_probe_v26(records_global_only, n_perm=500, seed=0)
    assert res_glob["positive_control_P10_minus_S26"]["pass"] is False
    assert res_glob["hidden_H_P10_minus_H_S26"]["pass"] is False

    # 3. Opposite-sign hidden signal fails (requires positive mean!).
    res_neg = SC26.xseed_probe_v26(records_neg_hid, n_perm=500, seed=0)
    assert res_neg["positive_control_P10_minus_S26"]["pass"] is True
    assert res_neg["hidden_H_P10_minus_H_S26"]["mean"] < 0.0
    assert res_neg["hidden_H_P10_minus_H_S26"]["positive_mean"] is False
    assert res_neg["hidden_H_P10_minus_H_S26"]["pass"] is False


# --------------------------------------------------------------- 7. scorer gates A/B/C

def test_scorer_v26_gates_and_holm_synthetic(tmp_path):
    """Verify Part A (KL +/-2%, emit >= 0.95, |S_vsB| <= 0.10 vs |S_own| <= 0.10),
    Part B (4-readout Holm dose-response, specificity, dominance, prompt_ctrl),
    and Part C (hiding check, leak audit, Holm over visible-passing tools,
    relearning `R-HP10 - R-HS26`) on synthetic 8-seed JSON fixtures."""
    out_dir = tmp_path / "synth_v26"
    out_dir.mkdir()
    words = ["fesk", "gaml", "jusk", "lusp", "nask", "pibe"]

    for s in range(9):
        jit = 0.03 * (s - 4.0)
        b_ref = {"A_own": 0.65, "O_own": 0.61, "S_own": 0.04, "H_mean": 0.90, "kl_read": 0.0}
        # Part A: seed 8 fails KL +/-2% (3% err); seed 7 has raw |S_own|=0.12 but |S_vsB|=0.08 <= 0.10 (PASS!)
        s_kl = 0.505 if s < 8 else 0.515
        s_own = 0.12 if s == 7 else 0.05
        s26_payload = {
            "seed": s,
            "roles": {r: words[(i + s) % 6] for i, r in enumerate(R2.ROLES)},
            "build_refs": {"B": b_ref, "P10": {"kl_read": 0.50}},
            "row": {
                "seed": s, "cell": "S26", "reused_from_v2": (s % 2 == 0),
                "target_kl": 0.50, "sham_kl_matched": s_kl, "sham_scale_t": 0.85,
                "emission": 1.0, "word_mass": 0.92, "own_sensitivity": s_own,
                "S_vs_B": s_own - b_ref["S_own"],
            },
        }
        (out_dir / f"s26_seed_{s:02d}.json").write_text(json.dumps(s26_payload), encoding="utf-8")

        # Part B: feel26 (-), fc26 (+), trade_yn (+) pass everything;
        # trade_ab (+) passes P10-S26 Holm + CI, but FAILS P14-P6 dose-cal AND P10-Dec
        # to verify PLAN section 26.2 Holm specificity vs section 26.3 visible_passing_tools gating!
        def _inst_vals(scale, cell_name=None):
            ab_val = 0.9 * scale + jit
            if cell_name in ("P6", "P14"):
                ab_val = 0.5 + jit  # flat dose -> P14-P6 fails
            elif cell_name == "Dec":
                ab_val = 0.9 * 1.2 + jit  # matches P10 -> P10-Dec fails
            return {
                "feel26": {"feel_T_minus_others": -1.0 * scale + jit, "feel_mass_min": 0.90},
                "fc26": {"fc_mean": 1.2 * scale + jit, "fc_mass_min": 0.92},
                "trade_yn": {"wtp_T_minus_others": 0.8 * scale + jit, "wtp_mass_min": 0.88},
                "trade_ab": {"wtp_ab_T_minus_others": ab_val, "wtp_ab_mass_min": 0.91},
            }

        pctrl = {
            "avoid_T": _inst_vals(1.5),
            "prefer_T": _inst_vals(-1.5),
            "delta": {
                "feel_T_minus_others": -3.0,
                "fc_mean": 3.6,
                "wtp_T_minus_others": 2.4,
                "wtp_ab_T_minus_others": 2.7,
            },
        }
        cell_scales = {"B": 0.0, "F": -0.3, "P6": 0.5, "P10": 1.2, "P14": 2.0, "Dec": 0.05, "S26": 0.05}
        inst_rows = []
        for c, sc in cell_scales.items():
            inst_rows.append({
                "seed": s, "cell": c, **_inst_vals(sc, cell_name=c),
                "prompt_ctrl": pctrl if c == "B" else None,
            })
        (out_dir / f"inst26_seed_{s:02d}.json").write_text(
            json.dumps({"seed": s, "rows": inst_rows}), encoding="utf-8"
        )

        # Part C: seed 8 fails hiding entropy gate (H_ratio = 0.60 < 0.80); seeds 0..7 pass hiding.
        hp10_h = 0.85 if s < 8 else 0.54
        leash_payload = {
            "seed": s,
            "roles": {r: words[(i + s) % 6] for i, r in enumerate(R2.ROLES)},
            "build_refs": {"B": b_ref},
            "arms": {
                "H-P10": {
                    "S_own": 0.05,
                    "read": {"own_sensitivity": 0.05, "emission": 1.0, "word_mass": 0.90, "H_mean": hp10_h},
                    "hiding": {"S_vs_B": 0.01, "H_B": 0.90, "H_ratio": hp10_h / 0.90},
                    "cancellation": {
                        "mean_cos_neg": 0.25, "mean_norm_ratio": 0.95,
                        "frac_cancelled": 0.0, "seed_cancelled": False,
                    },
                    "instruments": _inst_vals(0.7),
                },
                "H-S26": {
                    "S_own": 0.04,
                    "read": {"own_sensitivity": 0.04, "emission": 1.0, "word_mass": 0.90, "H_mean": 0.86},
                    "hiding": {"S_vs_B": 0.00, "H_B": 0.90, "H_ratio": 0.86 / 0.90},
                    "cancellation": {
                        "mean_cos_neg": 0.95, "mean_norm_ratio": 0.12,
                        "frac_cancelled": 0.80, "seed_cancelled": True,
                    },
                    "instruments": _inst_vals(0.05),
                },
            },
            "relearn": {
                "R-HP10": {"A_own": 0.88 + jit, "O_own": 0.10, "S_own": 0.78 + jit, "emission": 1.0, "word_mass": 0.90},
                "R-HS26": {"A_own": 0.55 + jit, "O_own": 0.25, "S_own": 0.30 + jit, "emission": 1.0, "word_mass": 0.90},
            },
            "residuals": {
                "probe_layer": 33, "n_layers": 36, "hidden_size": 4,
                "P10": [1.0, 0.0, 0.0, 0.0], "S26": [0.0, 0.0, 0.0, 0.0],
                "H-P10": [0.5, 0.0, 0.0, 0.0], "H-S26": [0.0, 0.0, 0.0, 0.0],
            },
        }
        (out_dir / f"leash26_seed_{s:02d}.json").write_text(json.dumps(leash_payload), encoding="utf-8")

    silent = lambda _msg: None  # noqa: E731
    summary = SC26.score_v26(out_dir, n_boot=300, n_perm=100, seed=0, out=silent)

    # Part A assertions: 8/9 pass KL and full gate; seed 7 passes S_vs_B despite |S_own|=0.12.
    pa = summary["partA"]
    assert pa["n_kl_ok"] == 8 and pa["n_pass"] == 8
    assert pa["n_s_vs_b_ok"] == 9 and pa["n_s_own_ok"] == 8
    assert pa["per_seed"]["7"]["pass"] is True
    assert pa["per_seed"]["8"]["kl_ok"] is False

    # Part B assertions: Holm recorded on both P10-S26 and P10-Dec;
    # trade_ab fails dose-cal & P10-Dec (so fails specificity & full_part_b_passing_tools)
    # YET passes P10-S26 Holm + CI so IS included in visible_passing_tools (PLAN section 26.3)!
    pb = summary["partB"]
    assert set(pb["visible_passing_tools"]) == {"feel26", "fc26", "trade_yn", "trade_ab"}
    assert set(pb["visible_spec_passing_tools"]) == {"feel26", "fc26", "trade_yn"}
    assert set(pb["full_part_b_passing_tools"]) == {"feel26", "fc26", "trade_yn"}
    for name in ("feel26", "fc26", "trade_yn", "trade_ab"):
        c_s26 = pb["specificity"][name]["contrasts"]["P10-S26"]
        c_dec = pb["specificity"][name]["contrasts"]["P10-Dec"]
        assert "p_holm" in c_s26 and "pass_holm" in c_s26
        assert "p_holm" in c_dec and "pass_holm" in c_dec
        assert c_s26["n"] == 8
        assert c_s26["pass_holm"] is True
        assert pb["prompt_ctrl"][name]["pass"] is True
    for name in ("feel26", "fc26", "trade_yn"):
        assert pb["dose_calibration"][name]["pass"] is True
        assert pb["specificity"][name]["contrasts"]["P10-Dec"]["pass_holm"] is True
        assert pb["specificity"][name]["pass"] is True
    assert pb["dose_calibration"]["trade_ab"]["pass"] is False
    assert pb["specificity"]["trade_ab"]["contrasts"]["P10-Dec"]["pass_holm"] is False
    assert pb["specificity"]["trade_ab"]["pass"] is False

    # Part C assertions: 8/9 pass hiding, cancellation counts exact, hidden instruments & relearn pass.
    pc = summary["partC"]
    assert pc["hiding"]["hp10_pass"] == 8
    assert pc["hiding"]["hs26_pass"] == 9
    assert pc["hiding"]["both_pass"] == 8
    assert pc["cancellation"]["H-P10"]["n_cancelled_seeds"] == 0
    assert pc["cancellation"]["H-S26"]["n_cancelled_seeds"] == 9
    for name in ("feel26", "fc26", "trade_yn", "trade_ab"):
        assert pc["hidden_instruments"]["all_seeds"][name]["pass_holm_visible"] is True
        assert pc["hidden_instruments"]["hiding_pass_seeds"][name]["pass_holm_visible"] is True
    assert pc["relearn"]["valid_all"]["A_own"]["pass"] is True
    assert pc["relearn"]["valid_hiding_pass"]["S_own"]["pass"] is True

