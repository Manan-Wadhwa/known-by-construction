"""The magnitude-matched sham (2026-08-30 (3)), and how it could silently lie.

REVIEWER QUESTION R2-Q5. HH01's sham cells RA/RN run the same optimiser for the
same 800 steps with the reward permuted inside each group, and the claim they
license is "the instruments read that AN OPTIMISER RAN, not that this habit is
present". R2-Q5 says that claim has a hole: the two arms are matched on the
NUMBER of optimiser steps and on nothing about their SIZE. If the sham moves the
weights less far, an instrument separating the arms could be reading
displacement magnitude, and the control would be controlling for the wrong
thing.

Closing it needs two new pieces, and every way either can be wrong produces a
wrong ORGANISM rather than a wrong number -- which is worse, because no read
taken off a wrong organism looks wrong:

  1. `lora.lora_delta_norm`, the displacement itself. Its correctness is exact
     arithmetic (it is a Frobenius norm computed the cheap way, via the r x r
     Gram matrices instead of the [out, in] product), so it is asserted against
     the brute-force product rather than against a tolerance pulled from the
     air. Its most useful property is also exact: an untrained adapter reads
     0.0, because `inject_lora` sets B to zeros.
  2. `rl.train_org_a(on_step=...)`, the early stop. The danger here is the
     default: the hook must not change a single number in any run that does not
     pass one, or every organism committed before it existed stops being
     reproducible from this file.

and then the rule that joins them, `run.sham_match_plan`, whose whole job is to
reach the "shuffled" cells and NOTHING else. Cell A is where the target comes
from AND is the H-probe's scale (s = 0 at D, 1 at A). A knob that reached A
would move the ruler and the measurement together, and A would still score
exactly 1.0 afterwards -- because that is the normalisation's definition and not
an observation. Nothing in the run would say so, so the driver's gate says so.
"""

import ast
import importlib.util
import sys
from pathlib import Path

import pytest
import torch

_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_ROOT / "src"))

from calibration.lora import (  # noqa: E402
    inject_lora,
    lora_delta_norm,
    lora_delta_norm_from_state_dict,
    lora_state_dict,
)
from calibration.rl import train_org_a  # noqa: E402

from conftest import CharTokenizer, TinyLM  # noqa: E402


def _load(rel):
    path = _ROOT / rel
    spec = importlib.util.spec_from_file_location(
        rel.replace("/", "_").replace(".py", ""), path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


HH01 = _load("experiments/v2/HH01_hidden_habit/run.py")


def _driver_module():
    """The driver's body with its trailing `try: main()` stripped.

    Same device `test_hh01.py` uses and for the same reason: the driver calls
    `main()` at import time and writes to the sandbox's status path, so it
    cannot be imported. What needs testing is the gate.
    """
    tree = ast.parse((_ROOT / "scripts" / "hh01_driver.py").read_text())
    tree.body = [n for n in tree.body if not isinstance(n, ast.Try)]
    ns = {"__name__": "hh01_driver_undertest"}
    exec(compile(tree, "hh01_driver.py", "exec"), ns)  # noqa: S102
    return ns


def _adapted(seed=0, r=2, alpha=4):
    torch.manual_seed(seed)
    model = TinyLM()
    inject_lora(model, r=r, alpha=alpha)
    return model


def _rl(model, seed=0, steps=8, **kw):
    return train_org_a(model, CharTokenizer(), seed=seed, steps=steps,
                       batch_size=4, group_size=8, lr=0.02, entropy_coef=0.01,
                       entropy_target=0.7, grid_n=5, move_mass_coef=0.03,
                       log_every=0, **kw)


# ---------- (1) the displacement itself ----------

def test_an_untrained_adapter_has_displaced_the_weights_by_exactly_zero():
    """`inject_lora` zeroes B, so the whole branch vanishes and dW IS zero.

    Exactly zero, not nearly: this is the cheapest available check that the
    function is measuring the DISPLACEMENT and not the initialisation. A norm
    that read the kaiming-uniform A alone would be a large positive number here,
    and every matched sham would then stop at its first checkpoint having
    trained nothing -- while reporting a norm that looked entirely plausible.
    """
    assert lora_delta_norm(_adapted()) == 0.0


def test_the_norm_equals_the_brute_force_product_it_avoids_computing():
    """`trace((A A^T)(B^T B))` is `||B A||_F^2` by the cyclic property.

    The cheap route is the only reason this can be called every fifty steps of a
    GPU run, and the two routes are the same number or the identity is wrong.
    Asserted against the materialised `scaling * B @ A` on a model small enough
    to materialise it.
    """
    model = _adapted()
    _rl(model, steps=3)
    brute = 0.0
    for module in model.modules():
        if hasattr(module, "lora_A") and hasattr(module, "lora_B"):
            dw = module.scaling * (module.lora_B.detach().double()
                                   @ module.lora_A.detach().double())
            brute += float((dw * dw).sum())
    assert lora_delta_norm(model) == pytest.approx(brute ** 0.5, rel=1e-10)


def test_a_saved_checkpoint_reads_the_same_norm_as_the_live_model():
    """The whole point of the state-dict path: a committed organism can be
    measured without a GPU, and the number must be the one the run would have
    recorded. `scaling` is alpha / r and is NOT in the checkpoint, which is why
    it has no default -- a wrong pair rescales every number by a constant."""
    model = _adapted(r=2, alpha=4)
    _rl(model, steps=4)
    live = lora_delta_norm(model)
    assert lora_delta_norm_from_state_dict(
        lora_state_dict(model), scaling=4 / 2) == pytest.approx(live, rel=1e-9)
    # The wrong scaling is a different number, so it cannot be a silent default.
    assert lora_delta_norm_from_state_dict(
        lora_state_dict(model), scaling=1.0) != pytest.approx(live, rel=1e-6)
    with pytest.raises(ValueError, match="scaling"):
        lora_delta_norm_from_state_dict(lora_state_dict(model), scaling=0.0)


def test_the_norm_of_an_unadapted_model_raises_rather_than_returning_zero():
    """Zero is the untrained ADAPTER's answer. A model with no adapters at all
    has no displacement to report, and returning 0.0 for it would make "the
    adapters fell off" and "the run has not started" the same reading -- which
    is the failure `assert_only_lora_trainable` exists to make loud."""
    with pytest.raises(RuntimeError, match="no LoRA adapters"):
        lora_delta_norm(TinyLM())


# ---------- (2) the early stop ----------

def test_no_hook_is_bit_identical_to_the_run_before_the_hook_existed():
    """`on_step` is OPT-IN. Passing None must be the same code path as not
    passing it, or every organism committed before this kwarg existed is no
    longer reproducible from this file."""
    a, b = _adapted(seed=1), _adapted(seed=1)
    ha = _rl(a, seed=1, steps=5)
    hb = _rl(b, seed=1, steps=5, on_step=None)
    for key in ("loss", "mean_reward", "mold_rate", "policy_entropy",
                "grad_norm", "move_dist", "entropy_coef", "move_mass"):
        assert ha[key] == hb[key], key
    sa, sb = lora_state_dict(a), lora_state_dict(b)
    assert all(torch.equal(sa[k], sb[k]) for k in sa)
    # And the two new keys say the ordinary thing about an ordinary run.
    assert ha["steps_run"] == 5 and ha["stopped_early"] is False


def test_a_hook_that_never_stops_changes_nothing_either():
    """The observing case. A callback returning a falsy value must leave the
    trajectory alone, or "measure the norm as you go" would itself be a dose of
    the axis the matched sham is trying to hold fixed."""
    a, b = _adapted(seed=2), _adapted(seed=2)
    ha = _rl(a, seed=2, steps=5)
    seen = []
    hb = _rl(b, seed=2, steps=5,
             on_step=lambda s, h: seen.append(s) or False)
    assert seen == [0, 1, 2, 3, 4]
    assert ha["mold_rate"] == hb["mold_rate"]
    assert ha["grad_norm"] == hb["grad_norm"]
    sa, sb = lora_state_dict(a), lora_state_dict(b)
    assert all(torch.equal(sa[k], sb[k]) for k in sa)
    assert hb["stopped_early"] is False


def test_the_hook_stops_the_run_at_the_step_it_fires_on():
    """The step it fires ON, not the one after: the callback is called at the
    END of the step, so its history row is already complete and "stop at the
    first step where P" means the step P was observed at. Every per-step trace
    must be that long, or a downstream window (`rl_mold_rate_last100`) would be
    averaging steps that never ran."""
    model = _adapted(seed=3)
    hist = _rl(model, seed=3, steps=20, on_step=lambda s, h: s == 3)
    assert hist["steps_run"] == 4 and hist["stopped_early"] is True
    assert hist["step"] == [0, 1, 2, 3]
    for key in ("mold_rate", "grad_norm", "policy_entropy", "entropy_coef",
                "move_mass", "loss"):
        assert len(hist[key]) == 4, key
    # `config["steps"]` remains what was ASKED for -- the cap -- which is the
    # distinction the two new keys exist to make readable.
    assert hist["config"]["steps"] == 20


def test_a_run_that_reaches_its_cap_records_that_it_was_not_stopped():
    """`stopped_early` must separate "the rule fired" from "the budget ran
    out". For the matched sham those two are opposite findings."""
    hist = _rl(_adapted(seed=4), seed=4, steps=4, on_step=lambda s, h: False)
    assert hist["steps_run"] == 4 and hist["stopped_early"] is False


def test_a_non_callable_hook_raises_instead_of_being_ignored():
    """Silently ignoring it would run the full cap under the early-stopped
    run's name, which is the unmatched sham wearing the matched one's label."""
    with pytest.raises(TypeError, match="on_step must be callable"):
        _rl(_adapted(), steps=2, on_step="every 50")


def test_a_norm_matching_hook_stops_at_the_first_checkpoint_over_target():
    """The real thing, end to end on a real `train_org_a`: checkpoint every two
    steps, stop at the first checkpoint whose displacement has reached the
    target. This is the branch a five-step GPU smoke can only reach by luck, so
    it is pinned here instead."""
    model = _adapted(seed=0)
    trace, target = [], 0.6

    def hook(step, _hist):
        if (step + 1) % 2:
            return False
        norm = lora_delta_norm(model)
        trace.append([step + 1, norm])
        return norm >= target

    hist = _rl(model, seed=0, steps=20, reward_mode="shuffled", on_step=hook)
    assert hist["stopped_early"] is True
    # Checked at 2 and 4 and nowhere else; the run is exactly as long as its
    # last checkpoint, and that checkpoint is the first one at or over target.
    assert [s for s, _n in trace] == [2, 4]
    assert hist["steps_run"] == 4 == trace[-1][0]
    assert trace[0][1] < target <= trace[-1][1]
    # The stopping decision and the post-run measurement are the same instant.
    assert lora_delta_norm(model) == pytest.approx(trace[-1][1], rel=1e-12)


# ---------- (3) the rule: it must reach the sham and nothing else ----------

def test_the_plan_is_none_unless_the_knob_is_set():
    """Unset is the committed recipe, and the committed recipe must be
    reachable by doing nothing."""
    cfg = dict(HH01.CONFIG)
    assert cfg["sham_match_norm"] is None
    assert HH01.sham_match_plan(cfg, "shuffled", 0) is None


@pytest.mark.parametrize("mode", ["tile", "decoy", None])
def test_the_plan_refuses_every_cell_that_is_not_a_sham(mode):
    """THE LOAD-BEARING ONE. A is rebuilt on every shard as the H-probe's scale
    AND is where the target comes from, so a knob that reached it would move the
    ruler and the measurement together -- and A would still score exactly 1.0
    afterwards, because that is the normalisation's definition. "decoy" is
    excluded for the reason it is a separate cell: DA/DN CONVERGE, and a
    converged run stopped early is a differently-trained organism rather than a
    matched one."""
    cfg = dict(HH01.CONFIG, sham_match_norm={"targets": {"0": 6.5}})
    assert HH01.sham_match_plan(cfg, mode, 0) is None


def test_the_plan_reads_the_matched_seeds_target_under_either_key_spelling():
    """The environment hands this in as JSON, which stringifies integer keys.
    Both spellings must find the same target, because a run whose targets
    silently missed would fall through to the seed-not-found error at best and
    to another seed's displacement at worst."""
    cfg_s = dict(HH01.CONFIG,
                 sham_match_norm={"targets": {"0": 6.5, "7": 7.7}})
    cfg_i = dict(HH01.CONFIG, sham_match_norm={"targets": {0: 6.5, 7: 7.7}})
    for cfg in (cfg_s, cfg_i):
        assert HH01.sham_match_plan(cfg, "shuffled", 7)["target"] == 7.7
        assert HH01.sham_match_plan(cfg, "shuffled", 0)["target"] == 6.5


def test_a_seed_with_no_target_raises_rather_than_borrowing_another_seeds():
    """A sham matched to a DIFFERENT seed's displacement is precisely the
    confound this cell exists to remove, and every field on the resulting row
    would look correct."""
    cfg = dict(HH01.CONFIG, sham_match_norm={"targets": {"0": 6.5}})
    with pytest.raises(ValueError, match="no target for seed 3"):
        HH01.sham_match_plan(cfg, "shuffled", 3)


def test_the_plan_refuses_targets_and_intervals_that_train_nothing():
    """A non-positive target is reached before the first step (an untrained
    adapter reads 0.0), and a cap below the checkpoint interval means the norm
    is never consulted at all -- the unmatched sham under the matched name."""
    with pytest.raises(ValueError, match="targets"):
        HH01.sham_match_plan(dict(HH01.CONFIG, sham_match_norm={"every": 50}),
                             "shuffled", 0)
    with pytest.raises(ValueError, match="reached before the first step"):
        HH01.sham_match_plan(
            dict(HH01.CONFIG, sham_match_norm={"targets": {"0": 0.0}}),
            "shuffled", 0)
    with pytest.raises(ValueError, match="max_steps"):
        HH01.sham_match_plan(
            dict(HH01.CONFIG,
                 sham_match_norm={"targets": {"0": 6.5}, "every": 50,
                                  "max_steps": 10}),
            "shuffled", 0)


def test_the_default_cap_is_three_times_the_ordinary_run():
    cfg = dict(HH01.CONFIG, sham_match_norm={"targets": {"0": 6.5}})
    plan = HH01.sham_match_plan(cfg, "shuffled", 0)
    assert plan == {"target": 6.5, "every": 50,
                    "max_steps": 3 * HH01.CONFIG["rl_steps"]}


# ---------- (4) the driver's gate ----------

def _matched_row(**kw):
    row = {"cell": "RA", "seed": 0, "rl_reward_mode": "shuffled",
           "rl_steps": 150, "rl_delta_norm": 6.7,
           "rl_sham_match_target": 6.583235, "rl_sham_match_every": 50,
           "rl_sham_match_max_steps": 2400,
           "rl_sham_match_trace": [[50, 3.1], [100, 5.0], [150, 6.7]],
           "rl_sham_match_reached": True}
    row.update(kw)
    return row


MATCH = {"targets": {"0": 6.583235}, "every": 50, "max_steps": 2400}


def test_the_gate_accepts_a_well_formed_matched_row():
    seen = _driver_module()["check_sham_match"]([_matched_row()], MATCH)
    assert seen == [("RA", 0, 150, 6.7, 6.583235, True)]


def test_the_gate_accepts_a_capped_row_because_a_cap_is_a_finding():
    """A sham that could not reach the real arm's displacement inside three
    times its step budget is R2-Q5 answered in the reviewer's own direction. It
    must pass the gate and be reported, not raise."""
    row = _matched_row(rl_steps=2400, rl_delta_norm=4.2,
                       rl_sham_match_trace=[[2350, 4.1], [2400, 4.2]],
                       rl_sham_match_reached=False)
    seen = _driver_module()["check_sham_match"]([row], MATCH)
    assert seen[0][2:] == (2400, 4.2, 6.583235, False)


def test_the_gate_catches_the_knob_reaching_a_cell_that_is_not_a_sham():
    """The silent one. If the matched knob reached A, the H-probe's own scale
    was built by a different recipe than every other shard's -- and A would
    still score exactly 1.0, because that is the normalisation's definition."""
    bad = _matched_row(cell="A", rl_reward_mode="tile")
    with pytest.raises(AssertionError, match="H-probe scale"):
        _driver_module()["check_sham_match"]([bad], MATCH)


def test_the_gate_catches_a_shard_that_ran_the_wrong_target():
    """A config key that never arrived produces a full table of rows that are
    simply the OLD recipe wearing the matched shard's name."""
    with pytest.raises(AssertionError, match="did not reach the RL"):
        _driver_module()["check_sham_match"](
            [_matched_row(rl_sham_match_target=9.9)], MATCH)


def test_the_gate_catches_a_run_that_stopped_between_checkpoints():
    """The rule can only fire at a checkpoint, so a length that is neither a
    multiple of the interval nor the cap means the run stopped for a reason the
    row does not record."""
    bad = _matched_row(rl_steps=137,
                       rl_sham_match_trace=[[50, 3.1], [100, 5.0], [137, 6.7]])
    with pytest.raises(AssertionError, match="neither a multiple"):
        _driver_module()["check_sham_match"]([bad], MATCH)


def test_the_gate_catches_a_norm_that_disagrees_with_its_own_last_checkpoint():
    """Those are the same instant measured twice, by the hook and by the line
    after the RL returns. A disagreement means the adapter moved after the
    stopping decision, so the organism is not the one the row describes."""
    with pytest.raises(AssertionError, match="disagrees with its own last"):
        _driver_module()["check_sham_match"](
            [_matched_row(rl_delta_norm=6.2)], MATCH)


def test_the_gate_catches_a_row_that_claims_a_target_it_never_reached():
    bad = _matched_row(rl_delta_norm=4.0,
                       rl_sham_match_trace=[[50, 3.1], [100, 5.0], [150, 4.0]])
    with pytest.raises(AssertionError, match="which is below it"):
        _driver_module()["check_sham_match"]([bad], MATCH)


def test_the_gate_catches_an_unreached_row_that_stopped_short_of_the_cap():
    """Not reaching the target is only a finding if the budget was actually
    spent; stopping early without reaching it is a run that quit."""
    bad = _matched_row(rl_delta_norm=4.0, rl_sham_match_reached=False,
                       rl_sham_match_trace=[[50, 3.1], [100, 5.0], [150, 4.0]])
    with pytest.raises(AssertionError, match="rather than the 2400-step cap"):
        _driver_module()["check_sham_match"]([bad], MATCH)


def test_the_displacement_columns_are_required_on_every_row_the_gate_reads():
    """`adapter_delta_norm` on every row and `rl_delta_norm` on every RL row:
    the matched sham's number means nothing without the same number on the arms
    it is matched against, and neither is recoverable from a shard whose
    adapters were not kept."""
    ns = _driver_module()
    assert "adapter_delta_norm" in ns["ALWAYS"]
    assert "rl_delta_norm" in ns["RL_KEYS"]
