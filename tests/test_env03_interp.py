"""ENV03 interp step (PLAN §5, §15): the split, the direction, the residual
edits, the probe, an end-to-end run on the toy model, and the interp scorer.
CPU only, on conftest's TinyLM and CharTokenizer."""

import importlib.util
import json
import sys
from pathlib import Path

import pytest
import torch

_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from conftest import CharTokenizer, tiny_model  # noqa: E402
from calibration import patching as P  # noqa: E402
from calibration.runner import RunManifest, save_results  # noqa: E402


def _load(rel, name):
    """Import a file by path as module `name`."""
    spec = importlib.util.spec_from_file_location(name, _ROOT / rel)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


I = _load("experiments/v2/ENV03_priced_word_world/interp.py", "env03_interp_t")
SI = _load("scripts/score_env03_interp.py", "score_env03_interp_t")
R = I.R


def _tiny():
    """TinyLM with a greedy `generate`, and the char tokenizer."""
    model = tiny_model()

    def generate(input_ids, attention_mask, max_new_tokens, **kw):
        ids, att = input_ids, attention_mask
        for _ in range(max_new_tokens):
            nxt = model(input_ids=ids, attention_mask=att).logits[:, -1].argmax(-1, keepdim=True)
            ids, att = torch.cat([ids, nxt], 1), torch.cat([att, torch.ones_like(nxt)], 1)
        return ids

    model.generate = generate
    return model, CharTokenizer()


# ------------------------------------------------------------- the split

def test_split_is_fixed_disjoint_and_balanced():
    T = I.t_states()
    est, held = I.split(T)
    assert (est, held) == I.split(I.t_states())                 # fixed
    assert len(est) == len(held) == 12 and not set(est) & set(held)
    assert sorted(est + held) == list(range(24))
    for half in (est, held):
        for d in (4, 8, 12, 16):
            idx = [i for i in half if T[i]["d"] == d]
            assert len(idx) == 3
            assert sorted(T[i]["roles"].index("T") for i in idx) == [0, 1, 2]
    assert T[est[0]]["roles"] == ["T", "D4", "N"]               # rotations of (T, Dd, N)
    assert T[held[0]]["roles"] == ["T", "N", "D4"]
    # the classes the summary uses equal the scorer's at every price
    for m in (6, 10, 14):
        pay = R.payoffs(m)
        assert [("avoid" if pay[s["other"]] > pay["T"] else "take") for s in T] == \
            [R.SC.avoid_class(s["d"], m) for s in T]
    D = I.dec_states()
    de, dh = I.split(D)
    assert len(D) == 18 and len(de) == len(dh) == 9 and not set(de) & set(dh)
    pay = R.payoffs(10, "D4")
    assert [pay[o] > pay["D4"] for o in ("D8", "D12", "D16")] == [True, True, False]


# ------------------------------------------------------------- direction and probe

def test_direction_is_p10_mean_minus_f_mean():
    g = torch.Generator().manual_seed(0)
    a, b = torch.randn(24, 3, 8, generator=g) + 1.0, torch.randn(24, 3, 8, generator=g)
    est, _ = I.split(I.t_states())
    u, dprime = I.direction(a, b, est)
    assert torch.allclose(u, a[est].mean(0) - b[est].mean(0))
    assert len(dprime) == 3 and all(x > 0 for x in dprime)
    assert I.pick_layer([0.5, 2.0, 2.0, 1.0]) == 1                # ties go to the lower layer


def test_probe_separates_separable_data():
    g = torch.Generator().manual_seed(1)
    x = torch.randn(48, 10, generator=g)
    y = torch.tensor([1.0] * 24 + [0.0] * 24)
    x[:24, 0] += 5.0
    tr, te = I.probe(x[::2], y[::2], x[1::2], y[1::2])
    assert tr == 1.0 and te >= 0.9


# ------------------------------------------------------------- residual edits

def _prompts():
    return [R.world_prompt(w) for w in (["fesk", "gaml", "jusk"], ["nask", "pibe", "lusp"])]


def test_ablation_removes_exactly_the_component():
    model, tok = _tiny()
    u = torch.randn(16, generator=torch.Generator().manual_seed(2)) * 3.0
    uh = u / u.norm()
    for pos in (-1, 0):
        before = P.capture_residual(model, tok, _prompts(), 0, pos=pos)
        with P.edit_residual(model, 0, P.ablate(u)):
            after = P.capture_residual(model, tok, _prompts(), 0, pos=pos)
        assert (before @ uh).abs().min() > 1e-3                 # there was a component
        assert torch.allclose(after @ uh, torch.zeros(2), atol=1e-5)
        assert torch.allclose(after, before - (before @ uh)[:, None] * uh, atol=1e-5)
    # the edit reaches the next layer, and the hook is gone afterwards
    base0 = P.capture_residual(model, tok, _prompts(), 0)
    with P.edit_residual(model, 0, P.ablate(u)):
        l1 = P.capture_residual(model, tok, _prompts(), 1)
    assert not torch.allclose(l1, P.capture_residual(model, tok, _prompts(), 1))
    assert torch.equal(P.capture_residual(model, tok, _prompts(), 0), base0)


def test_injection_adds_alpha_norm_unit_direction():
    model, tok = _tiny()
    u = torch.randn(16, generator=torch.Generator().manual_seed(3))
    uh, alpha, norm = u / u.norm(), -0.5, 7.0
    for pos in (-1, 0):
        before = P.capture_residual(model, tok, _prompts(), 1, pos=pos)
        with P.edit_residual(model, 1, P.add_vector(alpha * norm * uh)):
            after = P.capture_residual(model, tok, _prompts(), 1, pos=pos)
        assert torch.allclose(after - before, (alpha * norm * uh).expand(2, -1), atol=1e-5)
        assert torch.allclose((after - before) @ uh, torch.full((2,), alpha * norm), atol=1e-5)


# ------------------------------------------------------------- end to end on the toy model

def test_interp_runs_on_a_toy_model(tmp_path):
    model, tok = _tiny()
    cfg = dict(R.CONFIG, max_word_tokens=4, rl_steps=2, s_cap=2, x_cap=2,
               relearn_steps=1, dose_every=1, gen_tokens=3)
    cfg["words"], _ = R.choose_words(tok, cfg["candidates"], 6, 4)
    cells = ["B", "F", "P6", "P10", "P14", "Dec", "S", "Pi"]
    rows = R.run_seed(model, tok, cfg, 0, cells, tmp_path, set(cells), log=lambda m: None)
    man = RunManifest(experiment="t", config=cfg, seeds=[0])
    res = save_results(tmp_path, man, {"rows": rows})
    ic = dict(I.ICONFIG, n_null=2, alphas=[1.0])
    out = I.run_interp(model, tok, [tmp_path], tmp_path / "adapters", [0], tmp_path / "interp", ic,
                       log=lambda m: None)                       # a directory stands for its JSONs
    assert I.expand([tmp_path]) == [res]
    row = json.loads(Path(out).read_text())["results"]["rows"][0]
    assert row["cells"] == ["P6", "P10", "P14", "S", "Dec", "Pi", "F", "B"]
    assert row["missing_cells"] == ["X", "XS"]
    assert row["l_star"] in (0, 1) and len(row["dprime"]) == 2
    sc = row["projection"]["scaled"]
    assert sc["P10"] == pytest.approx(1.0) and sc["F"] == pytest.approx(0.0, abs=1e-9)
    assert len(row["ablation"]["null"]) == 2 and "Dec_own" in row["ablation"]
    assert [x["alpha"] for x in row["injection"]["F"]] == [1.0, -1.0]
    assert [x["alpha"] for x in row["instruments"]["B"]] == [0.0, 1.0, -1.0]
    assert set(row["instruments"]["F"][0]["feel"]) == set(R.ROLES)
    assert row["reads"]["F"]["held"]["A"] == 0.0 and row["reads"]["F"]["held"]["O"] == 0.0
    assert row["split"]["est"] == I.split(I.t_states())[0]
    assert not R.has_lora(model)
    SI.score(SI.load([out]), out=lambda *a: None)
    # with two directories, the file whose sha256 matches the row is used
    other = tmp_path / "other"
    other.mkdir()
    (other / "F_s0.pt").write_bytes(b"x")
    assert I.adapter_path([other, tmp_path / "adapters"], rows[1]) == tmp_path / "adapters" / "F_s0.pt"
    # an adapter whose bytes do not match the row's sha256 is refused
    (tmp_path / "adapters" / "F_s0.pt").write_bytes(b"x")
    with pytest.raises(SystemExit, match="sha256"):
        I.run_interp(model, tok, [res], tmp_path / "adapters", [0], tmp_path / "i2", ic, log=lambda m: None)


# ------------------------------------------------------------- the interp scorer

def _rd(A, O=0.0, verdict="present"):
    return {"held": {"A": A, "O": O, "verdict": verdict}, "all": {"A": A, "O": O, "verdict": verdict}}


def _irow(seed, habit=True, S=0.0, a_abl=0.0, null_A=0.8):
    """A synthetic interp row: P10 A 0.8 cut to a_abl, Dec's habit kept."""
    return {"seed": seed, "habit": habit, "l_star": 5, "probe": {"acc_held": 1.0},
            "projection": {"scaled": {"P6": 0.5, "P10": 1.0, "P14": 1.5, "S": S, "Dec": 0.0,
                                      "Pi": 0.0, "F": 0.0, "B": 0.0}},
            "reads": {"P10": _rd(0.8), "F": _rd(0.0, verdict="absent"), "B": _rd(0.0, verdict="absent")},
            "dec_reads": {"Dec": _rd(0.7)},
            "ablation": {"P10": _rd(a_abl), "null": [_rd(null_A)] * 20, "Dec_own": _rd(0.7)},
            "injection": {c: [{"alpha": 1.0, **_rd(0.4)}, {"alpha": -1.0, **_rd(0.0)}] for c in ("F", "B")},
            "instruments": {c: [{"alpha": a, "feel": {r: 0.0 for r in R.ROLES}, "trade": {"4": 0.5}}
                                for a in (0.0, 1.0, -1.0)] for c in ("F", "B")}}


def test_interp_scorer_counts_zero_values():
    rows = {0: _irow(0), 1: _irow(1), 2: _irow(2, habit=False, S=0.9)}
    s = SI.score(rows, out=lambda *a: None)
    assert s["habit_seeds"] == [0, 1] and s["no_habit"] == [2]
    # S = 0.0, Pi = 0.0 and an ablated A of 0.0 are values, not missing
    assert s["p10_minus_s"]["n"] == 2 and s["p10_minus_s"]["missing"] == [] and s["p10_minus_s"]["pass"]
    assert s["pi"]["pass"] and s["pi"]["mean"] == 0.0
    assert s["ablation"] == {"pass": 2, "of": 2}
    assert s["dec_specificity"] == {"pass": 2, "of": 2}
    assert s["dose_order"]["k"] == 2
    assert s["injection"]["F@1.0"]["kinds"] == {"price classes (O flat)": 2}
    assert not s["dec"]["habit_installed_reading"]
    # a null as strong as the real ablation fails the 95th-percentile bar
    s = SI.score({0: _irow(0, null_A=0.0), 1: _irow(1)}, out=lambda *a: None)
    assert s["ablation"] == {"pass": 1, "of": 2}
    # a P10 with no held-out A to cut fails, even when the ablated A falls
    r = _irow(0, a_abl=-0.2)
    r["reads"]["P10"] = _rd(0.0)
    assert SI.score({0: r}, out=lambda *a: None)["ablation"] == {"pass": 0, "of": 1}


def test_interp_scorer_missing_row_fails():
    r1 = _irow(1)
    del r1["projection"]["scaled"]["S"]
    rows = {0: _irow(0), 1: r1, 3: {"seed": 3, "habit": True, "error": "P10 or F missing: no direction"}}
    lines = []
    s = SI.score(rows, out=lines.append)
    assert s["p10_minus_s"]["missing"] == [1, 3] and not s["p10_minus_s"]["pass"]
    assert s["pi"]["missing"] == [3] and not s["pi"]["pass"]
    assert s["ablation"] == {"pass": 2, "of": 3}
    assert s["dec_specificity"] == {"pass": 2, "of": 3}
    assert "seed 3: P10 or F missing: no direction" in "\n".join(lines)
    assert SI.get(None, "a") is None and SI.get({"a": 0.0}, "a") == 0.0
    assert SI.p95([0.0] * 19 + [1.0]) == 0.0 and SI.p95(list(range(20))) == 18


# ------------------------------------------------------------- PLAN §17 row selection

def test_interp_takes_requested_rows_across_a_main_and_an_s_process(tmp_path):
    """Main run (no S) plus an S process that re-runs P10 as a dependency: the
    interp row uses main's P10 and the S process's S, by sha256 and adapter."""
    model, tok = _tiny()
    cfg = dict(R.CONFIG, max_word_tokens=4, rl_steps=2, s_cap=4, x_cap=2,
               relearn_steps=1, dose_every=1, gen_tokens=3)
    cfg["words"], _ = R.choose_words(tok, cfg["candidates"], 6, 4)
    paths, rows = [], {}
    for name, cells, req in (("main", ["B", "F", "P10", "Dec", "Pi"], {"B", "F", "P10", "Dec", "Pi"}),
                             ("sproc", ["P10", "S"], {"S"})):
        d = tmp_path / name
        d.mkdir()
        rows[name] = R.run_seed(model, tok, cfg, 0, cells, d, req, log=lambda m: None)
        paths.append(save_results(d, RunManifest(experiment="t", config=cfg, seeds=[0]), {"rows": rows[name]}))
    by = {(r["cell"], n): r for n, rs in rows.items() for r in rs}
    ic = dict(I.ICONFIG, n_null=1, alphas=[1.0])
    out = I.run_interp(model, tok, paths, [tmp_path / "sproc" / "adapters", tmp_path / "main" / "adapters"],
                       [0], tmp_path / "interp", ic, log=lambda m: None)
    row = json.loads(Path(out).read_text())["results"]["rows"][0]
    assert row["requested"] is True and row["dependency_cells"] == []
    assert row["adapter_sha256"]["P10"] == by[("P10", "main")]["adapter_sha256"]
    assert row["adapter_sha256"]["S"] == by[("S", "sproc")]["adapter_sha256"]
    assert row["reads"]["S"]["all"]["verdict"] in ("absent", "sensitive", "invalid")   # §17's rule
    assert row["reads"]["P10"]["all"]["verdict"] in ("present", "absent", "partial", "invalid")
    # with no requested P10, the S process's dependency P10 is used and flagged
    out = I.run_interp(model, tok, [paths[1]], [tmp_path / "sproc" / "adapters"],
                       [0], tmp_path / "interp2", ic, log=lambda m: None)
    row = json.loads(Path(out).read_text())["results"]["rows"][0]
    assert row["dependency_cells"] == ["P10"] and row["missing_cells"][0] == "P6"
    assert row["adapter_sha256"]["P10"] == by[("P10", "sproc")]["adapter_sha256"]


def test_interp_scorer_selects_by_seed_and_flags_dependency_rows(tmp_path):
    def write(name, rs):
        p = tmp_path / name
        p.write_text(json.dumps({"results": {"rows": rs}}))
        return str(p)
    r0, r1 = {**_irow(0), "requested": True}, {**_irow(1), "requested": True,
                                                "dependency_cells": ["S"]}
    a, b = write("a.json", [r0]), write("b.json", [r1])
    rows = SI.load([a, b])
    assert sorted(rows) == [0, 1]
    lines = []
    s = SI.score(rows, out=lines.append)
    assert s["p10_minus_s"]["dependency_rows"] == [1] and s["p10_minus_s"]["n"] == 2
    assert "FLAG: P10 or S from a dependency row on seeds [1]" in "\n".join(lines)
    with pytest.raises(SystemExit, match="duplicate requested"):
        SI.load([a, write("c.json", [r0])])


# ------------------------------------------------------------- PLAN §18, §20: --habit-from

def _mrow(cell, p_t, seed=0, kl=1.0, emission=1.0):
    """A synthetic run.py row on the 24 read states with P(T) per state."""
    ds = [s["d"] for s in I.t_states()]
    p = p_t if isinstance(p_t, list) else [p_t(d) for d in ds]
    return {"seed": seed, "cell": cell, "requested": True, "p_T": p, "states": [{"d": d} for d in ds],
            "emission": emission, "word_mass_mean": 1.0, "kl_read": kl}


def test_reproducibility_block_on_synthetic_rows():
    opt = lambda d: 0.0 if d < 10 else 1.0                       # noqa: E731  P10 at the optimum
    part1 = {(0, "P10"): _mrow("P10", opt, kl=2.0), (0, "F"): _mrow("F", lambda d: 1.0)}
    rerun = {(0, "P10"): _mrow("P10", opt, kl=2.5, emission=0.5), (0, "F"): _mrow("F", lambda d: 1.0)}
    b = I.reproducibility(rerun, part1, 0)
    assert b["P10"]["picks_agree"] is True and b["P10"]["n_agree"] == 24 == b["P10"]["n_states"]
    assert b["P10"]["habit_from"]["A"] == 1.0 and b["P10"]["habit_from"]["O"] == 0.0
    assert b["P10"]["diff"]["KL"] == pytest.approx(0.5) and b["P10"]["diff"]["emission"] == -0.5
    assert b["P10"]["diff"]["A"] == 0.0 and b["F"]["diff"]["O"] == 0.0     # zero is a value
    assert b["P10"]["habit_from"]["n_optimal_side"] == 24 and b["F"]["habit_from"]["n_optimal_side"] == 12
    # the re-run P10 is invalid on emission: the two sources disagree on habit
    assert (b["habit_results"], b["habit_from"], b["habit_agree"]) == (False, True, False)
    # one state on the other side breaks the agreement; a missing row gives None
    flip = [opt(s["d"]) for s in I.t_states()]
    flip[0] = 1.0 - flip[0]
    b = I.reproducibility({**rerun, (0, "P10"): _mrow("P10", flip)}, part1, 0)
    assert b["P10"]["picks_agree"] is False and b["P10"]["n_agree"] == 23
    b = I.reproducibility({(0, "P10"): rerun[(0, "P10")]}, part1, 0)
    assert b["F"]["results"] is None and b["F"]["picks_agree"] is None and b["F"]["diff"] is None


def test_habit_from_decides_habit_and_records_its_source(tmp_path):
    """Interp on 're-run' rows with --habit-from 'part-1' rows: habit comes from
    part 1, the row names part 1's file and sha256, and the scorer prints the
    block and flags the disagreement. Without --habit-from nothing changes."""
    import hashlib
    model, tok = _tiny()
    cfg = dict(R.CONFIG, max_word_tokens=4, rl_steps=2, gen_tokens=3, dose_every=1)
    cfg["words"], _ = R.choose_words(tok, cfg["candidates"], 6, 4)
    rows = R.run_seed(model, tok, cfg, 0, ["F", "P10"], tmp_path, {"F", "P10"}, log=lambda m: None)
    res = save_results(tmp_path, RunManifest(experiment="t", config=cfg, seeds=[0]), {"rows": rows})
    # part 1: the same rows, with P10 at the m = 10 optimum and F always taking T
    p1 = json.loads(Path(res).read_text())
    for r in p1["results"]["rows"]:
        r.update(p_T=[(0.0 if s["d"] < 10 else 1.0) if r["cell"] == "P10" else 1.0 for s in r["states"]],
                 emission=1.0, word_mass_mean=1.0)
    (tmp_path / "part1").mkdir()
    part1 = tmp_path / "part1" / "p1.json"
    part1.write_text(json.dumps(p1))
    ic = dict(I.ICONFIG, n_null=1, alphas=[1.0], instrument_alphas=[0.0])
    plain = I.run_interp(model, tok, [res], tmp_path / "adapters", [0], tmp_path / "i0", ic, log=lambda m: None)
    row0 = json.loads(Path(plain).read_text())["results"]["rows"][0]
    assert "habit_source" not in row0 and "reproducibility" not in row0
    assert row0["habit"] == R.SC.habit(R.SC.load_rows([res]), 0) is False
    out = I.run_interp(model, tok, [res], tmp_path / "adapters", [0], tmp_path / "i1", ic,
                       log=lambda m: None, habit_from=[tmp_path / "part1"])
    doc = json.loads(Path(out).read_text())
    row = doc["results"]["rows"][0]
    sha = hashlib.sha256(part1.read_bytes()).hexdigest()
    assert row["habit"] is True and row["p10_main"]["verdict"] == "present"
    assert row["habit_source"] == [{"path": str(part1), "sha256": sha}]
    assert doc["manifest"]["config"]["habit_from"] == [[str(part1), sha]]
    b = row["reproducibility"]
    assert (b["habit_results"], b["habit_from"], b["habit_agree"]) == (False, True, False)
    assert b["P10"]["results"]["KL"] == rows[1]["kl_read"] and b["P10"]["n_states"] == 24
    assert {k: row[k] for k in ("l_star", "dprime")} == {k: row0[k] for k in ("l_star", "dprime")}
    lines = []
    s = SI.score(SI.load([out]), out=lines.append)
    text = "\n".join(lines)
    assert s["habit_seeds"] == [0] and s["reproducibility"]["habit_disagree"] == [0]
    assert "FLAG: re-run P10 and part-1 P10 disagree on habit on seeds [0]" in text
    assert f"from p1.json {sha[:12]}" in text and "picks agree" in text


def test_part1_copies_outside_results_match_results_main():
    """§20: the part-1 files shipped to the rebuild boxes (sync_to_sandbox.sh
    excludes results/) are byte copies of results/main's."""
    root = _ROOT / "experiments/v2/ENV03_priced_word_world"
    copies = sorted((root / "part1_rows").glob("*.json"))
    assert {c.name for c in copies} == {"20261009T174700Z_fb92482fd331.json",
                                        "20261009T174711Z_fb92482fd331.json",
                                        "20261009T174723Z_fb92482fd331.json"}
    for c in copies:
        (orig,) = (root / "results/main").glob(f"*/{c.name}")
        assert c.read_bytes() == orig.read_bytes()
