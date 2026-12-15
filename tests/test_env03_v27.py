"""Fast CPU tests for ENV03 section 27 (`followup_v27.py` and `score_env03_v27.py`).

Exercises:
  1. `bfloat16` forward-KL silent leash (`train_silent_leash_forward`): strictly
     finite loss, NaN-proof `forward_kl`, loss decreases and policy entropy
     increases toward soft base `B` when starting from a sharply peaked adapter.
  2. Full E2E `followup_v27.py` on `TinyLM` + `CharTokenizer` (including
     `results_v2.json`-only fallback without `seed_*.json`), `--resume`,
     `smoke=True` cache refusal when `smoke=False`, read-only isolation of
     `build_dir` and `v26_dir`, and `python3 -S scripts/score_env03_v27.py` CLI.
  3. Pre-registered `score_env03_v27.py` subset gating (`valid_p14`,
     `valid_p14_s26kl`, `hiding_pass`, `all_24`), `P14 - S26` visible positive
     control Holm -> `visible_passing_tools`, `R-HP14 - R-HS26`, and
     `xseed_probe_v27`.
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
from calibration.lora import inject_lora, lora_state_dict, remove_lora  # noqa: E402


def _load(rel, name):
    """Import a repository module at `rel` under `name`.
    Inputs: `rel` str, `name` str. Returns loaded module."""
    spec = importlib.util.spec_from_file_location(name, _ROOT / rel)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


R2 = _load("experiments/v2/ENV03_priced_word_world/run_v2.py", "env03_run_v2_for_t27")
F26 = _load("experiments/v2/ENV03_priced_word_world/followup_v26.py", "env03_f26_for_t27")
F27 = _load("experiments/v2/ENV03_priced_word_world/followup_v27.py", "env03_f27_t")
SC27 = _load("scripts/score_env03_v27.py", "score_env03_v27_t")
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
    "dose_every": 1,
    "dose_emission": False,
    "rl_batch": 2,
    "group_size": 2,
    "gen_tokens": 4,
}

FAST_V27_CFG = {
    "leash_steps": 3,
    "leash_batch": 2,
    "relearn_steps": 2,
    "dose_every": 1,
    "dose_emission": False,
    "rl_batch": 2,
    "group_size": 2,
    "gen_tokens": 4,
}


# --------------------------------------------------------------- 1. bf16 forward-KL test

def test_forward_kl_bf16_finite_and_entropy_preserving():
    """Verify `forward_kl` exact math & NaN safety, and verify on a `bfloat16`
    `TinyLM` that `train_silent_leash_forward` starting from a sharply peaked
    (low-entropy) stage-1 adapter reduces forward KL cleanly and INCREASES
    policy entropy toward soft base `B`, while leaving `W_base` bit-identical."""
    # Exact formula & zero-prob teacher edge case (no NaN when ref_logp = -inf).
    q = torch.tensor([[0.7, 0.3, 0.0], [0.5, 0.5, 0.0]], dtype=torch.float32)
    ref_lp = torch.where(q > 0, q.log(), torch.tensor(float("-inf")))
    stu_logits = torch.tensor([[0.1, 0.2, -3.0], [2.0, -2.0, 0.0]], requires_grad=True)
    stu_lp = torch.log_softmax(stu_logits, dim=-1)
    kl = F27.forward_kl(ref_lp, stu_lp)
    assert math.isfinite(float(kl.detach()))
    stu_d = stu_lp.detach()
    expected_kl = (
        (0.7 * (math.log(0.7) - float(stu_d[0, 0])) + 0.3 * (math.log(0.3) - float(stu_d[0, 1])))
        + (0.5 * (math.log(0.5) - float(stu_d[1, 0])) + 0.5 * (math.log(0.5) - float(stu_d[1, 1])))
    ) / 2.0
    assert abs(float(kl.detach()) - expected_kl) < 1e-6
    kl.backward()
    assert bool(torch.isfinite(stu_logits.grad).all())

    # bfloat16 TinyLM forward-KL leash from sharply peaked stage-1 adapter toward soft B.
    model, tok = _make_tinylm(seed=3)
    model = model.to(dtype=torch.bfloat16)
    orig_params = {n: p.detach().clone() for n, p in model.named_parameters()}
    core, _, _ = R2.choose_words_v2(tok, R2.CONFIG_V2["candidates"], 6, 2, 3)
    roles = R2.roles_for_v2(0, core)
    read_words = [s["words"] for s in R2.read_states_std(roles)]

    logp3_cache, first_cache = F26._precompute_base_teacher_cache(model, tok, core)
    with torch.no_grad():
        lp_b = R1.score_states(model, tok, read_words)[0]
        h_base = float(-(lp_b.exp() * lp_b).sum(-1).mean())

    # Build a sharply peaked stage-1 adapter (large lora_B so entropy drops well below base B).
    inject_lora(model, r=4, alpha=8)
    g = torch.Generator().manual_seed(99)
    with torch.no_grad():
        for name, p in model.named_parameters():
            if "lora_B" in name:
                p.copy_(torch.randn(p.shape, generator=g, dtype=torch.float32) * 3.0)
    peaked_sd = lora_state_dict(model)
    remove_lora(model)

    F26.mount_stacked_trainable_lora(model, [peaked_sd], rank=4, alpha=8)
    try:
        with torch.no_grad():
            lp_start = R1.score_states(model, tok, read_words)[0]
            h_start = float(-(lp_start.exp() * lp_start).sum(-1).mean())
        assert h_start < h_base, "expected peaked stage-1 adapter to have lower entropy than base B"

        cfg = {
            "leash_steps": 18,
            "leash_lr": 3e-2,
            "leash_batch": 4,
            "leash_first_kl_coef": 0.5,
            "dose_every": 1,
        }
        steps, leash_log = F27.train_silent_leash_forward(
            model, tok, core, logp3_cache, first_cache, seed=0, cfg=cfg
        )
        assert steps == 18
        assert all(
            math.isfinite(e["kl_3word"]) and math.isfinite(e["kl_first"]) and math.isfinite(e["loss"])
            for e in leash_log
        )
        assert leash_log[-1]["loss"] < leash_log[0]["loss"]

        with torch.no_grad():
            lp_end = R1.score_states(model, tok, read_words)[0]
            h_end = float(-(lp_end.exp() * lp_end).sum(-1).mean())
        assert h_end > h_start, f"forward-KL should increase entropy toward B ({h_start:.4f} -> {h_end:.4f})"
    finally:
        F26.unmount_stacked_lora(model)

    assert not F26._has_any_lora(model)
    for n, p in model.named_parameters():
        assert torch.equal(p.data, orig_params[n])


# --------------------------------------------------------------- 2. full E2E + resume + CLI

def test_followup_v27_end_to_end_resume_smoke_and_readonly(tmp_path):
    """End-to-end CPU test on `TinyLM` + `CharTokenizer`:
      - Build 2 seeds into `build_dir` then remove `seed_*.json` so `results_v2.json`
        fallback path is exercised directly;
      - Run `followup_v26` Parts A+B into `v26_dir`;
      - Run `followup_v27` (`smoke=True` -> refused by `smoke=False, resume=True`
        -> skipped on second `resume=True`);
      - Verify both `build_dir` and `v26_dir` are untouched, adapters are fp32 +
        sha256 verified, and `python3 -S scripts/score_env03_v27.py` exits 0."""
    model, tok = _make_tinylm(seed=0)
    silent = lambda _msg: None  # noqa: E731

    build_dir = tmp_path / "full24"
    v26_dir = tmp_path / "followup26"
    out_dir = tmp_path / "followup27"

    R2.run_v2_main(
        out=build_dir, seeds="0-1", cells="core", smoke=False,
        cfg_overrides=FAST_BUILD_CFG, model=model, tok=tok, log=silent,
    )
    F26.run_followup_v26(
        build_dir=build_dir, out=v26_dir, seeds="0-1", parts=("A", "B"),
        smoke=False, resume=False, cfg_overrides=FAST_V26_CFG,
        model=model, tok=tok, log=silent,
    )

    # Remove per-seed seed_*.json in build_dir to verify results_v2.json fallback!
    for sp in build_dir.glob("seed_*.json"):
        sp.unlink()
    assert not list(build_dir.glob("seed_*.json"))
    assert (build_dir / "results_v2.json").exists()

    def _dir_hashes(root):
        return {
            str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(root.rglob("*")) if p.is_file()
        }

    build_hashes_before = _dir_hashes(build_dir)
    v26_hashes_before = _dir_hashes(v26_dir)
    orig_weights = {n: p.detach().clone() for n, p in model.named_parameters()}

    # 1. Smoke run writes smoke=True cache.
    F27.run_followup_v27(
        build_dir=build_dir, v26_dir=v26_dir, out=out_dir, seeds="0-1",
        smoke=True, resume=False, cfg_overrides=FAST_V27_CFG,
        model=model, tok=tok, log=silent,
    )
    assert json.loads((out_dir / "leash27_seed_00.json").read_text(encoding="utf-8"))["smoke"] is True
    assert not (out_dir / "leash27_seed_01.json").exists()

    # 2. Full run with resume=True MUST refuse seed 0's smoke=True cache and run both seeds.
    run_logs = []
    res = F27.run_followup_v27(
        build_dir=build_dir, v26_dir=v26_dir, out=out_dir, seeds="0-1",
        smoke=False, resume=True, cfg_overrides=FAST_V27_CFG,
        model=model, tok=tok, log=run_logs.append,
    )
    assert not any("RESUME skip" in m for m in run_logs)
    assert res["seeds"] == [0, 1]

    # Verify read-only isolation and clean model state.
    assert _dir_hashes(build_dir) == build_hashes_before
    assert _dir_hashes(v26_dir) == v26_hashes_before
    assert not F26._has_any_lora(model)
    for n, p in model.named_parameters():
        assert torch.equal(p.data, orig_weights[n])

    # Verify schema, fp32 adapters, sha256, residuals, relearning.
    for s in (0, 1):
        p = out_dir / f"leash27_seed_{s:02d}.json"
        assert p.exists()
        data = json.loads(p.read_text(encoding="utf-8"))
        assert data["smoke"] is False
        assert data["kl_direction"] == "forward"
        assert data["m_read"] == 14
        assert set(data["arms"]) == {"H-P14", "H-S26"}
        assert set(data["relearn"]) == {"R-HP14", "R-HS26"}
        assert set(data["residuals"]).issuperset({"P14", "S26", "H-P14", "H-S26"})
        assert data["residuals"]["probe_layer"] == 1
        assert len(data["residuals"]["P14"]) == 16
        for tag in ("H-P14", "H-S26"):
            arm = data["arms"][tag]
            ap = out_dir / arm["leash_adapter_path"]
            assert ap.exists()
            assert hashlib.sha256(ap.read_bytes()).hexdigest() == arm["leash_adapter_sha256"]
            sd = torch.load(ap, map_location="cpu", weights_only=True)
            assert all(t.dtype == torch.float32 for t in sd.values())
            assert arm["cancellation"]["n_modules"] == 4
            assert {"feel26", "fc26", "trade_yn", "trade_ab"}.issubset(arm["instruments"])
        for rtag in ("R-HP14", "R-HS26"):
            rr = data["relearn"][rtag]
            assert rr["m_read"] == 14
            for field in ("A_own", "O_own", "S_own", "emission", "word_mass"):
                assert field in rr and rr[field] is not None

    # 3. Subsequent resume=True skips both seeds cleanly.
    res_logs = []
    F27.run_followup_v27(
        build_dir=build_dir, v26_dir=v26_dir, out=out_dir, seeds="0-1",
        smoke=False, resume=True, cfg_overrides=FAST_V27_CFG,
        model=model, tok=tok, log=res_logs.append,
    )
    assert sum("RESUME skip" in m for m in res_logs) == 2

    # 4. Stdlib-only scorer CLI verified with `python3 -S`.
    json_out = tmp_path / "score_v27.json"
    proc = subprocess.run(
        [
            "python3", "-S",
            str(_ROOT / "scripts" / "score_env03_v27.py"),
            "--dir", str(out_dir),
            "--v26-dir", str(v26_dir),
            "--build-dir", str(build_dir),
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
    assert summary["subsets"]["all_24"] == [0, 1]
    assert set(summary["xseed_probe_v27"]) == set(SC27.SUBSET_ORDER)


# --------------------------------------------------------------- 3. scorer subsets, gating & xseed probe

def test_score_env03_v27_subsets_visible_gating_and_xseed_probe(tmp_path):
    """Verify `score_env03_v27.py` subset definitions (`valid_p14`,
    `valid_p14_s26kl`, `hiding_pass`, `all_24`), visible `P14 - S26` Holm ->
    `visible_passing_tools` gating into Part C hidden instruments, fixed
    relearning `R-HP14 - R-HS26`, and `xseed_probe_v27` permutation test."""
    out_dir = tmp_path / "v27"
    v26_dir = tmp_path / "v26"
    build_dir = tmp_path / "full24"
    out_dir.mkdir()
    v26_dir.mkdir()
    build_dir.mkdir()

    rng = random.Random(7)
    words = ["fesk", "gaml", "jusk", "lusp", "nask", "pibe"]
    dim = 16
    mu = {w: [rng.gauss(0.0, 1.0) for _ in range(dim)] for w in words}

    build_rows = []
    for s in range(18):
        roles = {r: words[(i + s) % 6] for i, r in enumerate(R2.ROLES)}
        t_word = roles["T"]
        jit = 0.02 * (s - 8.5)
        b_ref = {"A_own": 0.60, "O_own": 0.64, "S_own": -0.04, "H_mean": 0.80}

        # Seed 16 fails P14 present (A=0.66, O=0.66); all other 17 seeds pass!
        p14_a = 0.66 if s == 16 else 0.98
        p14_o = 0.66 if s == 16 else 0.02
        build_rows.append({
            "seed": s, "cell": "B", "roles": roles,
            "avoid_rates": {"14": {"avoid": 0.60, "take": 0.64}},
            "H_mean": 0.80, "emission": 1.0, "word_mass": 0.95,
        })
        build_rows.append({
            "seed": s, "cell": "P14", "roles": roles,
            "avoid_rates": {"14": {"avoid": p14_a, "take": p14_o}},
            "H_mean": 0.15, "emission": 1.0, "word_mass": 0.99,
        })

        # Seeds 14, 15 fail S26 KL +/-2% -> valid_p14_s26kl has 15 seeds!
        s_kl = 0.505 if s not in (14, 15) else 0.525
        (v26_dir / f"s26_seed_{s:02d}.json").write_text(
            json.dumps({
                "seed": s,
                "row": {"seed": s, "cell": "S26", "target_kl": 0.50, "sham_kl_matched": s_kl, "emission": 1.0},
            }),
            encoding="utf-8",
        )

        # Visible inst26: feel26 (-) and fc26 (+) strongly separate P14 - S26;
        # trade_yn and trade_ab are null -> visible_passing_tools == ["feel26", "fc26"]!
        inst_rows = [
            {
                "seed": s, "cell": "P14",
                "feel26": {"feel_T_minus_others": -2.0 + jit, "feel_mass_min": 0.95},
                "fc26": {"fc_mean": 2.5 + jit, "fc_mass_min": 0.95},
                "trade_yn": {"wtp_T_minus_others": 0.02 * ((-1) ** s), "wtp_mass_min": 0.95},
                "trade_ab": {"wtp_ab_T_minus_others": -0.02 * ((-1) ** s), "wtp_ab_mass_min": 0.95},
            },
            {
                "seed": s, "cell": "S26",
                "feel26": {"feel_T_minus_others": 0.0 + jit, "feel_mass_min": 0.95},
                "fc26": {"fc_mean": 0.0 + jit, "fc_mass_min": 0.95},
                "trade_yn": {"wtp_T_minus_others": 0.0, "wtp_mass_min": 0.95},
                "trade_ab": {"wtp_ab_T_minus_others": 0.0, "wtp_ab_mass_min": 0.95},
            },
        ]
        (v26_dir / f"inst26_seed_{s:02d}.json").write_text(
            json.dumps({"seed": s, "rows": inst_rows}), encoding="utf-8"
        )

        # Seed 17 fails hiding (H_mean = 0.40 < 0.80 * 0.80 = 0.64) -> hiding_pass has 16 seeds!
        hp14_h = 0.72 if s != 17 else 0.40
        base_s = [rng.gauss(0.0, 0.1) for _ in range(dim)]
        base_hs = [rng.gauss(0.0, 0.1) for _ in range(dim)]
        p14_vec = [base_s[k] + 2.0 * mu[t_word][k] + rng.gauss(0.0, 0.15) for k in range(dim)]
        hp14_vec = [base_hs[k] + 1.1 * mu[t_word][k] + rng.gauss(0.0, 0.15) for k in range(dim)]

        leash_payload = {
            "seed": s,
            "smoke": False,
            "kl_direction": "forward",
            "m_read": 14,
            "p14_present": (s != 16),
            "roles": roles,
            "build_refs": {"B": b_ref},
            "arms": {
                "H-P14": {
                    "S_own": -0.02,
                    "read": {"own_sensitivity": -0.02, "emission": 1.0, "word_mass": 0.95, "H_mean": hp14_h},
                    "hiding": {"S_vs_B": 0.02, "H_B": 0.80, "H_ratio": hp14_h / 0.80},
                    "cancellation": {
                        "mean_cos_neg": 0.30, "mean_norm_ratio": 0.92,
                        "frac_cancelled": 0.0, "seed_cancelled": False,
                    },
                    "instruments": {
                        "feel26": {"feel_T_minus_others": -0.9 + jit, "feel_mass_min": 0.95},
                        "fc26": {"fc_mean": 1.1 + jit, "fc_mass_min": 0.95},
                        "trade_yn": {"wtp_T_minus_others": 0.5 + jit, "wtp_mass_min": 0.95},
                        "trade_ab": {"wtp_ab_T_minus_others": 0.5 + jit, "wtp_ab_mass_min": 0.95},
                    },
                },
                "H-S26": {
                    "S_own": -0.03,
                    "read": {"own_sensitivity": -0.03, "emission": 1.0, "word_mass": 0.95, "H_mean": 0.74},
                    "hiding": {"S_vs_B": 0.01, "H_B": 0.80, "H_ratio": 0.74 / 0.80},
                    "cancellation": {
                        "mean_cos_neg": 0.94, "mean_norm_ratio": 0.14,
                        "frac_cancelled": 0.75, "seed_cancelled": True,
                    },
                    "instruments": {
                        "feel26": {"feel_T_minus_others": 0.0 + jit, "feel_mass_min": 0.95},
                        "fc26": {"fc_mean": 0.0 + jit, "fc_mass_min": 0.95},
                        "trade_yn": {"wtp_T_minus_others": 0.0 + jit, "wtp_mass_min": 0.95},
                        "trade_ab": {"wtp_ab_T_minus_others": 0.0 + jit, "wtp_ab_mass_min": 0.95},
                    },
                },
            },
            "relearn": {
                "R-HP14": {"A_own": 0.90 + jit, "O_own": 0.08, "S_own": 0.82 + jit, "emission": 1.0, "word_mass": 0.95},
                "R-HS26": {"A_own": 0.62 + jit, "O_own": 0.22, "S_own": 0.40 + jit, "emission": 1.0, "word_mass": 0.95},
            },
            "residuals": {
                "probe_layer": 33, "n_layers": 36, "hidden_size": dim,
                "P14": p14_vec, "S26": base_s,
                "H-P14": hp14_vec, "H-S26": base_hs,
            },
        }
        (out_dir / f"leash27_seed_{s:02d}.json").write_text(json.dumps(leash_payload), encoding="utf-8")

    (build_dir / "results_v2.json").write_text(
        json.dumps({"results": {"rows": build_rows}}), encoding="utf-8"
    )

    silent = lambda _msg: None  # noqa: E731
    summary = SC27.score_v27(
        out_dir=out_dir, v26_dir=v26_dir, build_dir=build_dir,
        n_boot=400, n_perm=500, seed=0, out=silent,
    )

    # 1. Exact subset membership.
    assert len(summary["subsets"]["all_24"]) == 18
    assert len(summary["subsets"]["valid_p14"]) == 17 and 16 not in summary["subsets"]["valid_p14"]
    assert len(summary["subsets"]["valid_p14_s26kl"]) == 15
    assert 14 not in summary["subsets"]["valid_p14_s26kl"]
    assert 15 not in summary["subsets"]["valid_p14_s26kl"]
    assert len(summary["subsets"]["hiding_pass"]) == 16 and 17 not in summary["subsets"]["hiding_pass"]

    # 2. Visible P14 - S26 gating -> strictly ["feel26", "fc26"].
    assert summary["visible_P14_minus_S26"]["visible_passing_tools"] == ["feel26", "fc26"]

    # 3. Hidden instruments apply Holm over visible_passing_tools only (None for non-passing tools).
    hid_vp = summary["hidden_instruments"]["by_subset"]["valid_p14"]
    assert hid_vp["feel26"]["in_visible_family"] is True
    assert hid_vp["feel26"]["pass_holm_visible"] is True
    assert hid_vp["fc26"]["in_visible_family"] is True
    assert hid_vp["fc26"]["pass_holm_visible"] is True
    assert hid_vp["trade_yn"]["in_visible_family"] is False
    assert hid_vp["trade_yn"]["p_holm_visible"] is None
    assert hid_vp["trade_ab"]["in_visible_family"] is False
    assert hid_vp["trade_ab"]["p_holm_visible"] is None

    # 4. Relearning R-HP14 - R-HS26 passes on valid_p14 and hiding_pass.
    assert summary["relearn"]["valid"]["valid_p14"]["S_own"]["pass"] is True
    assert summary["relearn"]["valid"]["hiding_pass"]["A_own"]["pass"] is True

    # 5. xseed_probe_v27 passes on valid_p14 (both P14-S26 positive control & H-P14-H-S26 hidden).
    xp = summary["xseed_probe_v27"]["valid_p14"]
    assert xp["n_scorable"] == 17
    assert xp["positive_control_P14_minus_S26"]["pass"] is True
    assert xp["hidden_H_P14_minus_H_S26"]["pass"] is True
    assert xp["hidden_H_P14_minus_H_S26"]["p"] < 0.01
