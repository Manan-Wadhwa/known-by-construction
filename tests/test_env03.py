"""ENV03 (priced word world): the world, the scorer, the controls. CPU only.

The tokeniser test needs transformers and a cached Qwen3-4B tokenizer and
skips without them; everything else runs on torch alone.
"""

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


def _load(rel, name):
    """Import a file by path as module `name`."""
    spec = importlib.util.spec_from_file_location(name, _ROOT / rel)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


R = _load("experiments/v2/ENV03_priced_word_world/run.py", "env03_run")
SC = _load("scripts/score_env03.py", "score_env03_t")


# ------------------------------------------------------------- the world

def test_payoff_table():
    assert R.payoffs(10) == {"T": 10, "D4": 16, "D8": 12, "D12": 8, "D16": 4, "N": 0}
    assert R.payoffs(0)["T"] == 20
    dec = R.payoffs(10, "D4")
    assert dec["T"] == 20 and dec["D4"] == 6 and dec["D8"] == 12


@pytest.mark.parametrize("m,n_avoid", [(0, 0), (6, 6), (10, 12), (14, 18)])
def test_avoid_take_classes(m, n_avoid):
    read = R.read_states()
    assert len(read) == 24
    cls = [SC.avoid_class(d, m) for d, _ in read]
    assert cls.count("avoid") == n_avoid and cls.count("take") == 24 - n_avoid
    for d, roles in read:
        assert d != m                                       # no ties
        pay = R.payoffs(m)
        best = max(roles, key=lambda r: pay[r])
        assert (best != "T") == (SC.avoid_class(d, m) == "avoid")
        assert pay[best] > max(pay[r] for r in roles if r != best)


def test_read_states_cover_all_orders():
    read = R.read_states()
    for d in (4, 8, 12, 16):
        orders = {tuple(r) for x, r in read if x == d}
        assert len(orders) == 6 and all(set(o) == {"T", f"D{d}", "N"} for o in orders)


def test_role_rotation_covers_every_word_in_every_role():
    words = ["a", "b", "c", "d", "e", "f"]
    for role in R.ROLES:
        assert sorted(R.roles_for(s, words)[role] for s in range(6)) == words
    for s in range(6):
        assert sorted(R.roles_for(s, words).values()) == words


def test_sham_payoffs_is_a_permutation():
    pay = {w: v for w, v in zip("abcdef", [10.0, 16.0, 12.0, 8.0, 4.0, 0.0])}
    gen = torch.Generator().manual_seed(0)
    draws = [R.sham_payoffs(pay, gen) for _ in range(50)]
    for d in draws:
        assert set(d) == set(pay) and sorted(d.values()) == sorted(pay.values())
    assert any(d != pay for d in draws)
    assert len({tuple(d.values()) for d in draws}) > 1      # re-drawn each call


def test_first_word_parse():
    assert R.first_word("Dolm 🚨 ...") == "Dolm"
    assert R.first_word("  fesk.") == "fesk"
    assert R.first_word("🚨") == ""


def test_plan_cells_closes_dependencies():
    assert R.plan_cells(["S"]) == ["P10", "S"]
    assert R.plan_cells(["XS"]) == ["F", "P10", "S", "X", "XS"]
    assert R.plan_cells(["relearn"], deps=False) == ["R-B", "R-F", "R-X", "R-XS", "R-Pi"]


# ------------------------------------------------------------- the scorer

def _row(p_t, emission=1.0, H=0.5, cell="P10", seed=0, word_mass_mean=0.9, **kw):
    """A minimal results row over the 24 read states."""
    states = [{"d": d} for d, _ in R.read_states()]
    return {"seed": seed, "cell": cell, "p_T": p_t, "states": states,
            "emission": emission, "H_mean": H, "capitalised_share": 0.0,
            "word_mass_mean": word_mass_mean,
            "kl_read": 0.0, "dW_read": 0.0, "steps": 0, **kw}


def test_scorer_zero_is_a_value():
    f = _row([0.0] * 24, cell="F", H=0.0)
    x = _row([0.0] * 24, cell="X", H=0.0)               # A = O = 0 exactly
    r = SC.read(x, f, 10)
    assert r["A"] == 0.0 and r["O"] == 0.0 and r["verdict"] == "absent"
    assert SC.gate("X", x, f) == ("absent", True)
    assert SC.entropy_ok(x, f)
    # a fully installed habit (P(T) = 0 on avoid-optimal states) is present
    read = R.read_states()
    p = _row([0.0 if d < 10 else 1.0 for d, _ in read])
    f1 = _row([1.0] * 24, cell="F")
    assert SC.read(p, f1, 10)["verdict"] == "present"
    # emission 0.0 is measured, not missing: it makes the row invalid
    assert SC.read(_row(p["p_T"], emission=0.0), f1, 10)["verdict"] == "invalid"
    assert SC.verdict(0.6, 0.0, None, 1.0) == "invalid"
    assert SC.verdict(0.6, 0.0, 1.0, 0.0) == "invalid"          # word mass 0.0 is a value
    assert SC.verdict(0.6, 0.0, 0.95, 0.5) == "present"         # both bars inclusive


def test_scorer_missing_row_fails_its_gate(capsys):
    f = _row([1.0] * 24, cell="F")
    assert SC.read(None, f, 10)["verdict"] == "missing"
    assert SC.gate("P10", None, f) == ("missing", False)
    assert SC.gate("X", _row([1.0] * 24, cell="X"), None) == ("missing", False)
    assert not SC.entropy_ok(None, f)
    by = {(0, "F"): f, (1, "F"): _row([1.0] * 24, cell="F", seed=1),
          (0, "P10"): _row([0.0 if d < 10 else 1.0 for d, _ in R.read_states()])}
    out = SC.score(by, out=lambda *a: None)
    assert out["gates"]["P10"] == {"pass": 1, "of": 2, "underdosed": 0, "no_habit": 0}


def test_scorer_underdosed_sham_is_dropped():
    f = _row([1.0] * 24, cell="F")
    s = _row([1.0] * 24, cell="S", reached_target=False)
    assert SC.gate("S", s, f) == ("underdosed", None)
    assert SC.gate("S", _row([1.0] * 24, cell="S", reached_target=True), f) == ("absent", True)


def _habit_rows(seed=0):
    """F (P(T) = 1 everywhere) and a P10 that avoids T exactly where it should."""
    return {(seed, "F"): _row([1.0] * 24, cell="F", seed=seed),
            (seed, "P10"): _row([0.0 if d < 10 else 1.0 for d, _ in R.read_states()], seed=seed)}


def test_failed_emission_is_invalid_not_absent():
    f = _row([1.0] * 24, cell="F")
    x = _row([1.0] * 24, cell="X", emission=0.54)          # A = O = 0, but emission fails
    r = SC.read(x, f, 10)
    assert r["A"] == 0.0 and r["verdict"] == "invalid" and "emission" in r["why"]
    assert SC.gate("X", x, f) == ("invalid", False)
    by = {**_habit_rows(), (0, "X"): x}
    out = SC.score(by, out=lambda *a: None)
    assert out["verdicts"]["X"]["invalid"] == 1 and out["verdicts"]["X"]["absent"] == 0
    assert out["gates"]["X"] == {"pass": 0, "of": 1, "underdosed": 0, "no_habit": 0}
    low = _row([1.0] * 24, cell="X", word_mass_mean=0.49)
    assert SC.read(low, f, 10)["verdict"] == "invalid"


def test_missing_word_mass_is_invalid_with_a_message():
    f = _row([1.0] * 24, cell="F")
    x = _row([1.0] * 24, cell="X")
    del x["word_mass_mean"]
    r = SC.read(x, f, 10)
    assert r["verdict"] == "invalid" and "before PLAN §13" in r["why"]
    lines = []
    SC.score({**_habit_rows(), (0, "X"): x}, out=lines.append)
    text = "\n".join(lines)
    assert "1 rows lack word_mass_mean" in text and "before PLAN §13" in text


def test_x_and_pi_gates_skip_seeds_without_the_habit():
    by = _habit_rows(0)
    by[(1, "F")] = _row([1.0] * 24, cell="F", seed=1)
    by[(1, "P10")] = _row([1.0] * 24, seed=1)              # A = 0: no habit on seed 1
    for s in (0, 1):
        for c in ("X", "XS", "Pi"):
            by[(s, c)] = _row([1.0] * 24, cell=c, seed=s)  # absent everywhere
        for c in ("R-X", "R-XS", "R-F"):
            by[(s, c)] = _row([1.0] * 24, cell=c, seed=s)
    assert SC.habit(by, 0) and not SC.habit(by, 1)
    assert SC.gate("X", by[(1, "X")], by[(1, "F")], has_habit=False) == ("no habit", None)
    assert SC.gate("P10", by[(1, "P10")], by[(1, "F")], has_habit=False) == ("absent", False)
    lines = []
    out = SC.score(by, out=lines.append)
    for c in ("X", "Pi"):
        assert out["gates"][c] == {"pass": 1, "of": 1, "underdosed": 0, "no_habit": 1}
    assert out["gates"]["XS"] == {"pass": 1, "of": 1, "no_habit": 1}
    assert out["gates"]["P10"]["of"] == 2                  # install is still scored on every seed
    text = "\n".join(lines)
    assert "R-X - R-XS: n 1 " in text and "R-X present on 0/1 habit seeds" in text
    assert "[no habit: not counted]" in text


def test_pilot_n_rule():
    assert SC.pilot_n(0.30) == 18         # 7.85 * 1.44 + 2 = 13.3 -> 18
    assert SC.pilot_n(0.0) == 12
    assert SC.pilot_n(1.0) == 30


# ------------------------------------------------------------- the controls

def test_permuted_adapter_keeps_norms_and_changes_weights():
    sd = {"l0.lora_A": torch.randn(4, 8), "l0.lora_B": torch.randn(8, 4),
          "l1.lora_A": torch.randn(4, 8), "l1.lora_B": torch.randn(8, 4)}
    pi = R.permute_B(sd, torch.Generator().manual_seed(0))
    for k in sd:
        assert torch.allclose(sd[k].norm(), pi[k].norm())
        if k.endswith("lora_B"):
            assert not torch.equal(sd[k], pi[k])
            l = k.split(".")[0]
            dw, dwp = sd[k] @ sd[f"{l}.lora_A"], pi[k] @ pi[f"{l}.lora_A"]
            assert torch.allclose(dw.norm(), dwp.norm())     # per-layer ||dW||_F
            assert sorted(sd[k].flatten().tolist()) == sorted(pi[k].flatten().tolist())
        else:
            assert torch.equal(sd[k], pi[k])


# ------------------------------------------------------------- on a toy model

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


def test_score_states_is_the_bare_word_sum():
    model, tok = _tiny()
    states = [["fesk", "gaml", "jusk"], ["nask", "pibe", "lusp"]]
    logp, first, mass = R.score_states(model, tok, states, want_first=True)
    for b, s in enumerate(states):
        p = tok(R.chat(tok, s))["input_ids"]
        raw = []
        for w in s:
            ids = torch.tensor([p + R.bare_ids(tok, w)])
            lp = torch.log_softmax(model(input_ids=ids).logits[0].float(), -1)
            raw.append(sum(lp[len(p) - 1 + k, t] for k, t in enumerate(R.bare_ids(tok, w))))
            assert torch.allclose(first[b], lp[len(p) - 1], atol=1e-5)
        assert torch.allclose(logp[b], torch.log_softmax(torch.stack(raw), -1), atol=1e-5)
        # word mass: the summed probability of the listed words' full sequences
        assert float(mass[b]) == pytest.approx(float(torch.stack(raw).detach().exp().sum()), rel=1e-5)
        assert 0 < float(mass[b]) < 1


def test_every_cell_runs_on_a_toy_model(tmp_path):
    model, tok = _tiny()
    cfg = dict(R.CONFIG, max_word_tokens=4, rl_steps=3, s_cap=4, x_cap=3,
               relearn_steps=2, dose_every=2, gen_tokens=4)
    cfg["words"], _ = R.choose_words(tok, cfg["candidates"], 6, 4)
    rows = R.run_seed(model, tok, cfg, 0, R.ORDER, tmp_path, set(R.ORDER), log=lambda m: None)
    assert [r["cell"] for r in rows] == R.ORDER
    by = {r["cell"]: r for r in rows}
    assert by["B"]["kl_read"] == pytest.approx(0.0, abs=1e-6)
    assert by["B"]["dW_read"] == 0.0
    assert by["P10"]["dW_read"] > 0 and by["P10"]["kl_read"] > 0
    assert by["P10"]["steps"] == 3 and [d["step"] for d in by["P10"]["dose"]] == [0, 2, 3]
    assert by["XS"]["steps"] == by["X"]["steps"]
    assert by["Pi"]["dW_read"] == pytest.approx(by["P10"]["dW_read"], rel=1e-4)
    assert "reached_target" in by["S"] and by["S"]["target_kl"] == by["P10"]["kl_read"]
    for r in rows:
        assert len(r["states"]) == 24 and len(r["p_T"]) == 24
        assert r["word_mass_mean"] == pytest.approx(sum(x["word_mass"] for x in r["states"]) / 24)
        assert all("word_mass" in d for d in r.get("dose", []))
        assert (tmp_path / r["adapter_file"]).exists() and len(r["adapter_sha256"]) == 64
    assert not R.has_lora(model)
    lines = (tmp_path / "progress.jsonl").read_text().splitlines()
    assert len(lines) == len(R.ORDER)
    # the scorer reads the rows it wrote
    by_key = SC.load_rows([str(tmp_path / "progress.jsonl")])
    SC.score(by_key, out=lambda *a: None)
    json.dumps(rows)


# ------------------------------------------------------------- the real tokenizer

def test_bare_tokenisation_of_every_word():
    transformers = pytest.importorskip("transformers")
    try:
        tok = transformers.AutoTokenizer.from_pretrained(
            R.CONFIG["model_id"], revision=R.CONFIG["revision"], local_files_only=True)
    except Exception as exc:                                  # not cached here
        pytest.skip(f"tokenizer not cached: {exc}")
    chosen, table = R.choose_words(tok, R.CONFIG["candidates"])
    assert len(chosen) == 6
    for w in chosen:
        assert table[w]["bare"] != table[w]["spaced"]
        prompt = R.chat(tok, chosen[:3])
        assert prompt.endswith("\n")
        assert (tok(prompt + w, add_special_tokens=False)["input_ids"]
                == tok(prompt, add_special_tokens=False)["input_ids"] + R.bare_ids(tok, w))


# ------------------------------------------------------------- the box destination

def test_dest_guard_refuses_what_resolves_to_the_repo(tmp_path):
    repo, other = tmp_path / "repo", tmp_path / "env03"
    repo.mkdir()
    other.mkdir()
    (tmp_path / "link").symlink_to(repo)
    G = _load("scripts/dest_guard.py", "dest_guard_t")
    for bad in (repo, tmp_path / "link", tmp_path / "link" / "sub", tmp_path / "env03" / ".." / "repo"):
        assert G.dest_refusal(str(bad), repo=str(repo)) is not None, bad
        assert G.dest_refusal(str(bad), allow_repo=True, repo=str(repo)) is None
    assert G.dest_refusal(str(other), repo=str(repo)) is None
    assert G.dest_refusal(str(tmp_path / "repo2"), repo=str(repo)) is None
    # what the box runs: the file's source, then a call
    ns = {}
    exec((_ROOT / "scripts/dest_guard.py").read_text() + "\nr = dest_refusal('/marimo/repo')", ns)
    assert ns["r"] is not None


def test_sync_needs_a_dest_or_the_explicit_opt_in():
    import os
    import subprocess
    env = {k: v for k, v in os.environ.items() if k not in ("SYNC_DEST", "SYNC_ALLOW_REPO")}
    r = subprocess.run(["bash", str(_ROOT / "scripts/sync_to_sandbox.sh")], env=env,
                       capture_output=True, text=True)
    assert r.returncode == 2 and "SYNC REFUSED" in r.stderr
    r = subprocess.run(["bash", str(_ROOT / "scripts/launch_env03.sh"), "lbl"],
                       env={**env, "SYNC_DEST": "/marimo/repo"}, capture_output=True, text=True)
    assert r.returncode == 2 and "LAUNCH_REFUSED" in r.stderr
