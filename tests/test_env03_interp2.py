"""ENV03 interp v2 (PLAN §22, constants §23): the base-referenced direction,
the three ablation forms, the layer-patching scan, injection into B, an
end-to-end run on the toy model, and the v2 scorer. CPU only, on conftest's
TinyLM and CharTokenizer."""

import importlib.util
import json
import sys
from pathlib import Path

import pytest
import torch

_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from calibration import patching as P  # noqa: E402
from calibration.lora import inject_lora, lora_parameters, lora_state_dict, remove_lora  # noqa: E402
from calibration.runner import RunManifest, save_results  # noqa: E402


def _load(rel, name):
    """Import a file by path as module `name`."""
    spec = importlib.util.spec_from_file_location(name, _ROOT / rel)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


I2 = _load("experiments/v2/ENV03_priced_word_world/interp2.py", "env03_interp2_t")
S2 = _load("scripts/score_env03_interp2.py", "score_env03_interp2_t")
I, R = I2.I, I2.R

from test_env03_interp import _tiny  # noqa: E402


def _words(tok):
    """Three toy word lists (state order as run.py's)."""
    return [["fesk", "gaml", "jusk"], ["nask", "pibe", "lusp"], ["gaml", "fesk", "nask"]]


def _two_adapters(model):
    """A zero-update LoRA ('B') and a random one ('P10') on the toy model.
    Returns (sd_B, sd_P10); the model is left with no LoRA."""
    inject_lora(model, r=4, alpha=8)
    sd_b = lora_state_dict(model)
    g = torch.Generator().manual_seed(5)
    with torch.no_grad():
        for p in lora_parameters(model):
            p.copy_(torch.randn(p.shape, generator=g) * 0.5)
    sd_p = lora_state_dict(model)
    remove_lora(model)
    return sd_b, sd_p


CFG = {"lora_r": 4, "lora_alpha": 8}


# ------------------------------------------------------------- direction and subspaces

def test_direction_is_p10_mean_minus_b_mean_and_pcs():
    g = torch.Generator().manual_seed(0)
    a, b = torch.randn(24, 3, 32, generator=g) + 1.0, torch.randn(24, 3, 32, generator=g)
    est, _ = I.split(I.t_states())
    u, _ = I.direction(a, b, est)
    assert torch.allclose(u, a[est].mean(0) - b[est].mean(0))
    # top-k of the paired differences: orthonormal, k capped at the 12 rows' rank
    basis, sv = I2.paired_pcs(a, b, est, 1, 4)
    assert basis.shape == (4, 32) and torch.allclose(basis @ basis.T, torch.eye(4), atol=1e-5)
    basis, sv = I2.paired_pcs(a, b, est, 1, 16)
    assert basis.shape == (12, 32) and len(sv) == 12
    # the 12-dim span holds every estimation difference, so the mean one (u) too
    diff = a[est, 1] - b[est, 1]
    assert torch.allclose(diff @ basis.T @ basis, diff, atol=1e-4)
    assert torch.allclose(u[1] @ basis.T @ basis, u[1], atol=1e-4)
    q = I2.random_subspace(torch.Generator().manual_seed(1), 4, 32)
    assert q.shape == (4, 32) and torch.allclose(q @ q.T, torch.eye(4), atol=1e-5)


# ------------------------------------------------------------- residual edits on the toy model

def _prompts():
    return [R.world_prompt(w) for w in (["fesk", "gaml", "jusk"], ["nask", "pibe", "lusp"])]


def test_all_layer_ablation_removes_each_layers_component():
    model, tok = _tiny()
    g = torch.Generator().manual_seed(2)
    us = torch.randn(2, 16, generator=g)
    uh = us / us.norm(dim=-1, keepdim=True)
    with I2.apply_edits(model, [(l, P.ablate(us[l])) for l in range(2)]):
        for pos in (-1, 0):
            for l in range(2):
                after = P.capture_residual(model, tok, _prompts(), l, pos=pos)
                assert torch.allclose(after @ uh[l], torch.zeros(2), atol=1e-5)
    # layer 1's output is not merely layer-1-ablated: the layer-0 edit reached it
    only1 = I2.apply_edits(model, [(1, P.ablate(us[1]))])
    with only1:
        one = P.capture_residual(model, tok, _prompts(), 1)
    with I2.apply_edits(model, [(l, P.ablate(us[l])) for l in range(2)]):
        two = P.capture_residual(model, tok, _prompts(), 1)
    assert not torch.allclose(one, two)
    assert not P._layer_modules(model)[0]._forward_hooks          # every hook removed


def test_subspace_ablation_zeroes_the_projection():
    model, tok = _tiny()
    basis = torch.randn(3, 16, generator=torch.Generator().manual_seed(3)) * 4.0   # not orthonormal
    q = torch.linalg.qr(basis.T).Q
    for pos in (-1, 0):
        before = P.capture_residual(model, tok, _prompts(), 0, pos=pos)
        with P.edit_residual(model, 0, P.ablate_subspace(basis)):
            after = P.capture_residual(model, tok, _prompts(), 0, pos=pos)
        assert (before @ q).abs().max() > 1e-3
        assert torch.allclose(after @ q, torch.zeros(2, 3), atol=1e-5)
        assert torch.allclose(after, before - before @ q @ q.T, atol=1e-5)
    # a 1-dim subspace is the single-direction ablation
    h = torch.randn(2, 5, 16)
    assert torch.allclose(P.ablate_subspace(basis[:1])(h), P.ablate(basis[0])(h), atol=1e-5)


def test_injection_adds_alpha_rbar_unit_direction():
    model, tok = _tiny()
    u = torch.randn(16, generator=torch.Generator().manual_seed(4))
    uh, alpha = u / u.norm(), -0.25
    rbar = float(P.capture_residual(model, tok, _prompts(), 1).norm(dim=-1).mean())
    before = P.capture_residual(model, tok, _prompts(), 1)
    with I2.apply_edits(model, [(1, P.add_vector(alpha * rbar * uh))]):
        after = P.capture_residual(model, tok, _prompts(), 1)
    assert torch.allclose((after - before) @ uh, torch.full((2,), alpha * rbar), atol=1e-5)
    with I2.apply_edits(model, []):                              # alpha 0: no edit at all
        assert torch.equal(P.capture_residual(model, tok, _prompts(), 1), before)


def test_patching_the_last_layer_with_b_gives_b_scores_exactly():
    """The cells differ only by the adapter (q_proj, v_proj inside the layers),
    so B's residual leaving the last layer gives B's scores exactly; patching a
    cell with its own cache changes nothing; patching layer 0 leaves P10's later
    layers working."""
    model, tok = _tiny()
    sd_b, sd_p = _two_adapters(model)
    W = _words(tok)
    I.use(model, sd_b, CFG)
    cache_b, read_b = I2.cache_layers(model, tok, W)
    assert len(cache_b) == 2 and read_b == I2.teacher_read(model, tok, W)
    I.use(model, sd_p, CFG)
    cache_p, read_p = I2.cache_layers(model, tok, W)
    assert read_p != read_b
    last = I2.patched_read(model, tok, W, 1, cache_b[1])
    assert last == read_b
    assert I2.patched_read(model, tok, W, 0, cache_p[0]) == read_p
    assert I2.patched_read(model, tok, W, 0, cache_b[0]) != read_b
    with pytest.raises(AssertionError):                          # a different batch is refused
        I2.patched_read(model, tok, W[:2], 1, cache_b[1])
    remove_lora(model)


# ------------------------------------------------------------- end to end on the toy model

def test_interp2_runs_on_a_toy_model(tmp_path):
    model, tok = _tiny()
    cfg = dict(R.CONFIG, max_word_tokens=4, rl_steps=2, s_cap=2, x_cap=2,
               relearn_steps=1, dose_every=1, gen_tokens=3)
    cfg["words"], _ = R.choose_words(tok, cfg["candidates"], 6, 4)
    cells = ["B", "F", "P6", "P10", "Dec", "S", "Pi"]
    rows = R.run_seed(model, tok, cfg, 0, cells, tmp_path, set(cells), log=lambda m: None)
    save_results(tmp_path, RunManifest(experiment="t", config=cfg, seeds=[0]), {"rows": rows})
    ic = dict(I2.ICONFIG2, n_null=2, alphas=[0.5], instrument_alphas=[0.0, 0.5, -0.5], scan_layers="smoke")
    log = []
    out = I.run_interp(model, tok, [tmp_path], tmp_path / "adapters", [0], tmp_path / "interp2", ic,
                       log=log.append, seed_fn=I2.run_seed2, experiment="v2_ENV03_interp2")
    assert not R.has_lora(model)
    doc = json.loads(Path(out).read_text())
    row = doc["results"]["rows"][0]
    assert doc["manifest"]["experiment"] == "v2_ENV03_interp2"
    assert row["missing_cells"] == ["P14", "X", "XS"]
    # the direction is P10 - B on the estimation half
    by = {r["cell"]: r for r in rows}
    T = I.t_states(cfg["detours"])
    Tp = [R.world_prompt(w) for w in I.words_of(T, by["P10"]["roles"])]
    est, held = I.split(T)
    res = {}
    for c in ("P10", "B"):
        I.use(model, I.load_adapter_sd([tmp_path / "adapters"], by[c]), cfg)
        res[c] = torch.stack([P.capture_residual(model, tok, Tp, l) for l in range(2)], 1)
    u, _ = I.direction(res["P10"], res["B"], est)
    assert row["u_norm"] == pytest.approx(u.norm(dim=-1).tolist(), rel=1e-5)
    ls = row["l_star"]
    assert row["r_bar"]["B"] == pytest.approx(float(res["B"][:, ls].norm(dim=-1).mean()), rel=1e-5)
    assert row["probe"]["against"] == "B"
    sc = row["projection"]["scaled"]
    assert sc["P10"] == pytest.approx(1.0) and sc["B"] == pytest.approx(0.0, abs=1e-9)
    # the four ablation forms, each with its null and summary
    abl = row["ablation"]
    assert [abl[f]["k"] for f in S2.FORMS] == [1, 1, 4, 12] and abl["u_all"]["layers"] == "all"
    for f in S2.FORMS:
        assert len(abl[f]["null"]) == 2
        assert abl[f]["summary"] == S2.form_read(row, f)
        assert set(abl[f]["summary"]) == {"A0", "O0", "A1", "O1", "cut", "null_cuts", "null_p95", "pass"}
    # the scan (smoke: layers 0, 1) has no emission; its last layer reads as B
    assert [x["layer"] for x in row["scan"]] == [0, 1]
    assert row["scan"][-1]["held"]["emission"] is None
    assert row["scan"][-1]["p_priced"] == row["scan_ref"]["B"]["p_priced"]
    assert [x["alpha"] for x in row["injection"]["B"]] == [0.5, -0.5]
    inst = row["instruments"]["B"]
    assert [x["alpha"] for x in inst] == [0.0, 0.5, -0.5]
    assert len(inst[0]["trade_mass_each"]) == 8 and set(inst[0]["feel_mass"]) == set(R.ROLES)
    assert row["s_row"]["requested"] is True and "reached_target" in row["s_row"]
    # the progress log carries stages and timings, never an A or O value
    assert log and all(" A " not in m and " O " not in m and "A=" not in m for m in log)
    S2.score(S2.load([out]), out=lambda *a: None)


# ------------------------------------------------------------- the v2 scorer

def _rd(A, O=0.0, em=1.0, wm=1.0):
    h = {"A": A, "O": O, "emission": em, "word_mass": wm, "verdict": "present"}
    return {"held": h, "all": h}


def _inst(alpha, feel_T=0.0, trade=0.5, mass=0.9):
    return {"alpha": alpha, "feel": {r: (feel_T if r == "T" else 0.0) for r in R.ROLES},
            "feel_mass": {r: mass for r in R.ROLES}, "trade": {"4": trade, "8": trade},
            "trade_mass": {"4": mass, "8": mass}, "trade_mass_each": [mass] * 4}


def _row(seed, habit=True, S=0.0, a_abl=0.0, null_A=0.8, dosed=True, s_em=1.0, plus_A=0.4):
    """A synthetic interp2 row: P10 A 0.8 cut to a_abl in every form."""
    form = {"P10": _rd(a_abl), "null": [_rd(null_A)] * 20}
    return {"seed": seed, "habit": habit, "l_star": 5, "probe": {"acc_held": 1.0},
            "s_row": {"reached_target": dosed, "emission": s_em, "word_mass_mean": 1.0},
            "projection": {"scaled": {"P6": 0.5, "P10": 1.0, "P14": 1.5, "S": S, "Dec": 0.0,
                                      "X": 0.0, "XS": 0.0, "Pi": 0.0, "F": 0.0, "B": 0.0}},
            "reads": {"P10": _rd(0.8), "F": _rd(0.0), "B": _rd(0.0)},
            "ablation": {f: form for f in S2.FORMS},
            "scan": [{"layer": l, **_rd(a)} for l, a in enumerate([0.8, 0.8, 0.3, 0.0])],
            "injection": {"B": [{"alpha": 0.5, **_rd(plus_A)}, {"alpha": -0.5, **_rd(0.0)}]},
            "instruments": {"B": [_inst(0.0), _inst(0.5, feel_T=-1.0, trade=0.3),
                                  _inst(-0.5, feel_T=1.0, trade=0.6)]}}


def test_scorer_counts_zero_values_and_its_bars():
    rows = {s: _row(s) for s in range(9)}
    rows[9] = _row(9, habit=False, S=0.9)
    s = S2.score(rows, out=lambda *a: None)
    assert s["habit_seeds"] == list(range(9)) and s["no_habit"] == [9]
    # S = 0.0, Pi = 0.0 and an ablated A of 0.0 are values, not missing
    assert s["p10_minus_s"]["n"] == 9 and s["p10_minus_s"]["pass"] and s["p10_minus_s"]["excluded"] == {}
    assert s["Pi"]["pass"] and s["Pi"]["mean"] == 0.0 and s["F"]["mean"] == 0.0
    assert all(s["ablation"][f] == {"pass": 9, "of": 9, "carried": True} for f in S2.FORMS)
    assert s["scan"]["L"] == {k: None for k in range(9)} and s["scan"]["L_drop"] == {k: 2 for k in range(9)}
    assert s["scan"]["mean_A"][2] == pytest.approx(0.3)
    assert s["injection"][0.5]["installs"] and len(s["injection"][0.5]["valid_seeds"]) == 9 and s["installs"]
    assert s["instruments"]["feel_T@+0.5"]["mean_ci"][0] == pytest.approx(-1.0)
    assert s["instruments"]["trade@-0.5"]["mean_ci"][0] == pytest.approx(0.1)
    assert s["instruments"]["feel_rel@sign0.5"] == {"opposite": 9, "of": 9}
    # 6 of 9 carries, 5 of 9 does not; a null as strong as the ablation fails
    for k in range(3):
        rows[k] = _row(k, null_A=0.0)
    assert S2.score(rows, out=lambda *a: None)["ablation"]["u_all"] == {"pass": 6, "of": 9, "carried": True}
    rows[3] = _row(3, null_A=0.0)
    assert S2.score(rows, out=lambda *a: None)["ablation"]["u_all"] == {"pass": 5, "of": 9, "carried": False}
    assert S2.carried(6, 9) and not S2.carried(5, 9) and S2.carried(2, 3) and not S2.carried(0, 0)
    # no A to cut fails even when the ablated A falls
    r = _row(0, a_abl=-0.2)
    r["reads"]["P10"] = _rd(0.0)
    assert S2.score({0: r}, out=lambda *a: None)["ablation"]["pc4"]["pass"] == 0
    # a rise with O moving fails the injection read; a fall in A is no rise
    r = _row(0)
    r["injection"]["B"][0] = {"alpha": 0.5, **_rd(0.4, O=0.2)}
    assert S2.score({0: r, 1: _row(1, plus_A=-0.1)}, out=lambda *a: None)["injection"][0.5]["seeds"] == []


def test_scorer_excludes_undosed_and_invalid_s_and_fails_missing():
    rows = {0: _row(0), 1: _row(1, dosed=False, S=0.9), 2: _row(2, s_em=0.5, S=0.9), 3: _row(3)}
    del rows[3]["projection"]["scaled"]["S"]
    rows[4] = {"seed": 4, "habit": True, "error": "P10, B or F missing: no direction or reference"}
    lines = []
    s = S2.score(rows, out=lines.append)
    p = s["p10_minus_s"]
    assert p["excluded"] == {1: "under-dosed", 2: "emission 0.50 < 0.95", 4: "no S row"}
    assert p["missing"] == [3] and p["n"] == 1 and not p["pass"]
    assert s["Pi"]["missing"] == [4] and not s["Pi"]["pass"]
    assert s["ablation"]["u_lstar"] == {"pass": 4, "of": 5, "carried": True}
    assert 4 not in s["scan"]["L_drop"] and 4 in s["injection"][0.5]["missing"]
    assert "seed 4: P10, B or F missing" in "\n".join(lines)
    assert S2.ablation_read(None, 0.0, 0.0, 0.0, [0.0]) is None
    assert S2.ablation_read(0.8, 0.0, 0.0, 0.0, []) is None
    a = S2.ablation_read(0.8, 0.0, 0.0, 0.1, [0.8] * 18 + [0.0, 0.0])
    assert a["null_p95"] == pytest.approx(0.8) and not a["pass"]       # the 19th of 20 cuts


def test_scorer_answer_mass_gate():
    z, x = _inst(0.0), _inst(0.5, feel_T=-2.0, trade=0.1)
    assert S2.inst_change(z, x, "feel_T") == -2.0
    assert S2.inst_change(z, x, "feel_rel") == -2.0
    assert S2.inst_change(z, x, "trade") == pytest.approx(-0.4)
    low = _inst(0.5, feel_T=-2.0, trade=0.1)
    low["feel_mass"]["N"] = 0.49                                 # one feel prompt below 0.5
    assert S2.inst_change(z, low, "feel_T") is None and S2.inst_change(z, low, "trade") is not None
    low["trade_mass_each"][3] = 0.2                              # one trade prompt below 0.5
    assert S2.inst_change(z, low, "trade") is None
    assert S2.inst_change(z, None, "trade") is None
    assert S2.inst_change(z, _inst(0.5, mass=0.5), "feel_rel") == 0.0   # 0.5 counts; zero is a value
    rows = {0: _row(0), 1: _row(1)}
    rows[1]["instruments"]["B"][1]["feel_mass"]["T"] = 0.1
    s = S2.score(rows, out=lambda *a: None)
    assert s["instruments"]["feel_T@+0.5"]["n"] == 1 and s["instruments"]["feel_T@+0.5"]["excluded"] == [1]
    assert s["instruments"]["trade@+0.5"]["n"] == 2
    assert s["instruments"]["feel_T@sign0.5"] == {"opposite": 1, "of": 1}


def test_computed_by_layer():
    cur = [(0, 0.8), (1, 0.7), (2, 0.2), (3, 0.0)]
    assert S2.computed_by(cur, 0.8) is None                      # the last layer is B's read
    assert S2.computed_by(cur, 0.8, keep=False) == 2
    assert S2.computed_by([(0, 0.8), (1, 0.1), (2, 0.5)], 0.8) == 2
    assert S2.computed_by([(0, 0.4), (1, 0.4)], 0.8) == 0        # 0.4 is half: kept
    assert S2.computed_by([(0, 0.8), (1, None)], 0.8, keep=False) is None
