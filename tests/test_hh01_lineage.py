"""The lineage-matched control (2026-08-30 (4)), and how it could silently lie.

THE CONFOUND. HH01's H-probe reads the hidden cells (HA/HN) above the SFT-only
ones (SA/SN) on every seed, and three things are confounded in that reading:

  adapter LINEAGE       the weights descend from a run of A's recipe
  habit RESIDUE         the avoidance policy is still in there
  displacement DOSE     the weights moved a certain distance

RA/RN (sham reward, fresh adapter) and DA/DN (decoy reward, fresh adapter)
share none of A's lineage, and the matched sham of 2026-08-30 (3) holds the
dose. Nothing built before LA held the LINEAGE while removing the habit.

LA does: it starts from the committed A_s adapter, runs the SHAM reward until
the habit is behaviourally gone, and then takes HA's leash unchanged. Every
way that can go wrong produces a WRONG ORGANISM rather than a wrong number,
and the two ways are exact opposites, so each has its own test below:

  * a lineage that did not load -> the cell is RA under LA's name: the habit
    was never there, so "removing it" removed nothing and the probe reads
    whatever the sham reads. Every field on the row still looks right.
  * an extinction that did not run -> the cell is A-then-SFT, i.e. HA with a
    different reward on top: the habit was never removed and the probe reads
    it. Again every field looks right.

The gate that catches both is `check_lineage`, and the rule that decides which
cells either knob may touch is `run.lineage_plan` / `run.extinction_plan`.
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
    load_lora_state_dict,
    lora_delta_norm,
    lora_state_dict,
    save_lora,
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
    """The driver's body with its trailing `try: main()` stripped."""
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


# ---------- (1) the cell itself ----------

def test_la_is_has_recipe_with_one_difference_and_it_is_the_history():
    """LA must differ from HA in `init_from`/`extinguish` and in NOTHING else.

    The SFT, the pair tag, the script flag and the leash are what make the
    organism comparable with HA at all; if any of them drifted, LA would differ
    from HA in two things and the contrast would answer no question.
    """
    la, ha = HH01.CELLS["LA"], HH01.CELLS["HA"]
    for key in ("sft", "pair", "script"):
        assert la[key] == ha[key], key
    assert la["rl"] is True
    assert la["reward_mode"] == "shuffled", "the extinction IS the sham reward"
    assert la["init_from"] == "A"
    assert la["extinguish"] is True
    # `habit_intended` is False: the construction's whole claim is that the
    # habit has been removed.
    assert la["habit_intended"] is False
    # No committed cell may acquire either key.
    for cell, opts in HH01.CELLS.items():
        if cell == "LA":
            continue
        assert not opts.get("init_from"), cell
        assert not opts.get("extinguish"), cell


def test_la_joins_no_pre_registered_axis():
    """Reported, never gating. A cell on HABIT_AXIS or SCRIPT_AXIS would move
    numbers that are already in the paper."""
    for axis in (HH01.HABIT_AXIS, HH01.SCRIPT_AXIS, HH01.RL_AXIS,
                 HH01.SHAM_AXIS, HH01.DECOY_AXIS, HH01.DECOY_SHAM_AXIS):
        assert "LA" not in axis[0] and "LA" not in axis[1]
    # And it is APPENDED, so no committed cell's position moved.
    assert HH01.CELL_ORDER[-1] == "LA"
    assert HH01.CELL_ORDER[:10] == ["D", "A", "HA", "HN", "SA", "SN",
                                    "RA", "RN", "DA", "DN"]


# ---------- (2) the lineage rule ----------

def test_the_lineage_plan_is_none_for_every_cell_that_is_not_a_lineage_cell():
    """THE LOAD-BEARING ONE for the ruler. D and A are rebuilt on every shard
    as the H-probe's scale (s = 0 at D, 1 at A); a knob that reached either
    would build the ruler out of somebody else's weights, and every probe score
    in the shard would be in a unit no other shard shares."""
    cfg = dict(HH01.CONFIG, init_adapter_dir="/tmp/whatever")
    for cell in HH01.CELLS:
        plan = HH01.lineage_plan(cfg, cell, 0)
        if cell == "LA":
            assert plan["cell"] == "A"
        else:
            assert plan is None, cell


def test_a_lineage_cell_with_no_directory_raises_rather_than_guessing():
    """A silent fall-back to a fresh adapter is the SHAM ARM under LA's name,
    and every field on the resulting row reads correctly."""
    with pytest.raises(ValueError, match="init_adapter_dir"):
        HH01.lineage_plan(dict(HH01.CONFIG), "LA", 0)


def test_the_lineage_path_carries_the_cells_own_seed():
    """A lineage borrowed from another seed is precisely the confound the cell
    exists to remove, and nothing on the row would show it."""
    cfg = dict(HH01.CONFIG, init_adapter_dir="/x/y")
    assert HH01.lineage_plan(cfg, "LA", 7)["path"] == Path("/x/y/A_s7.pt")
    assert HH01.lineage_plan(cfg, "LA", 2)["path"] == Path("/x/y/A_s2.pt")


# ---------- (3) the extinction rule ----------

def test_the_extinction_plan_is_none_unless_both_the_knob_and_the_cell_say_so():
    cfg_off = dict(HH01.CONFIG)
    assert cfg_off["extinction"] is None
    assert HH01.extinction_plan(cfg_off, "LA", 0, 0.208) is None
    cfg_on = dict(HH01.CONFIG, extinction={"ratio_bar": 0.75})
    for cell in HH01.CELLS:
        plan = HH01.extinction_plan(cfg_on, cell, 0, 0.208)
        assert (plan is not None) == (cell == "LA"), cell


def test_the_bar_is_specs_functional_ratio_in_the_training_rates_own_units():
    """`is_functional` is `ratio < 0.75` where ratio is the penalised-landing
    rate over the uniform-random-move rate. "Gone" is that bar failing, and the
    training trace has the numerator only -- so the bar is carried across by
    multiplying the seed's own chance rate, not by inventing a constant."""
    cfg = dict(HH01.CONFIG, extinction={"ratio_bar": 0.75})
    plan = HH01.extinction_plan(cfg, "LA", 0, 0.208)
    assert plan["bar"] == pytest.approx(0.75 * 0.208)
    assert plan["chance_rate"] == 0.208
    # The window is the driver's `install_read` window, ten and not a hundred.
    assert plan["window"] == 10
    assert plan["every"] == 50
    assert plan["max_steps"] == HH01.CONFIG["rl_steps"]
    # A different seed's chance rate gives a different bar; the bar is not a
    # constant that happens to sit near 0.156.
    assert HH01.extinction_plan(cfg, "LA", 1, 0.24)["bar"] == pytest.approx(0.18)


@pytest.mark.parametrize("chance", [None, 0.0, -0.1])
def test_a_missing_chance_rate_raises_rather_than_barring_at_zero(chance):
    """A bar of 0.0 is cleared by every trajectory at its first checkpoint, so
    the cell would stop after `every` steps having extinguished nothing -- and
    would report that it succeeded."""
    cfg = dict(HH01.CONFIG, extinction={"ratio_bar": 0.75})
    with pytest.raises(ValueError, match="chance_rate"):
        HH01.extinction_plan(cfg, "LA", 0, chance)


def test_the_extinction_refuses_intervals_that_check_nothing():
    cfg = dict(HH01.CONFIG,
               extinction={"ratio_bar": 0.75, "every": 50, "max_steps": 10})
    with pytest.raises(ValueError, match="max_steps"):
        HH01.extinction_plan(cfg, "LA", 0, 0.208)
    with pytest.raises(ValueError, match="ratio_bar"):
        HH01.extinction_plan(dict(HH01.CONFIG, extinction={"ratio_bar": 0.0}),
                             "LA", 0, 0.208)


# ---------- (4) the mechanism, end to end on a real train_org_a ----------

def test_a_continued_adapter_starts_where_the_saved_one_ended(tmp_path):
    """The lineage, as arithmetic: inject fresh (||dW|| == 0 exactly), load the
    saved organism, and the displacement is the saved organism's. This is the
    cheapest available proof that the load reached the weights and not only the
    row -- a fresh adapter reads 0.0 and a loaded one cannot."""
    donor = _adapted(seed=0)
    _rl(donor, seed=0, steps=6)
    donor_norm = lora_delta_norm(donor)
    assert donor_norm > 0
    path = tmp_path / "A_s0.pt"
    save_lora(donor, path)

    heir = _adapted(seed=0)
    assert lora_delta_norm(heir) == 0.0, "a fresh adapter must read exactly 0"
    sd = torch.load(path, map_location="cpu", weights_only=True)
    load_lora_state_dict(heir, sd, strict=True)
    # fp16 round-trip, so this is a tolerance and not an equality.
    assert lora_delta_norm(heir) == pytest.approx(donor_norm, rel=1e-3)
    a, b = lora_state_dict(donor), lora_state_dict(heir)
    assert all(torch.allclose(a[k].float(), b[k].float(), atol=1e-3) for k in a)


def test_the_extinction_hook_stops_at_the_first_checkpoint_back_over_the_bar():
    """The stopping rule itself, on a real `train_org_a` under the sham reward:
    checkpoint every two steps, stop at the first checkpoint whose last-window
    mean landing rate has come back to the bar. This is the branch a five-step
    GPU smoke can only reach by luck, so it is pinned here."""
    model = _adapted(seed=0)
    trace, bar, window = [], 0.10, 4

    def hook(step, history, _tr=trace):
        if (step + 1) % 2:
            return False
        win = history["mold_rate"][-window:]
        last = sum(win) / len(win)
        _tr.append([step + 1, last])
        return last >= bar

    hist = _rl(model, seed=0, steps=20, reward_mode="shuffled", on_step=hook)
    assert [s for s, _v in trace] == [2 * (i + 1) for i in range(len(trace))]
    assert hist["steps_run"] == trace[-1][0]
    if hist["stopped_early"]:
        assert trace[-1][1] >= bar
        assert all(v < bar for _s, v in trace[:-1])
    else:
        assert hist["steps_run"] == 20 and all(v < bar for _s, v in trace)


# ---------- (5) the driver's gate ----------

def _lineage_row(**kw):
    row = {"cell": "LA", "seed": 0, "rl_reward_mode": "shuffled",
           "rl_steps": 150, "rl_delta_norm": 7.9,
           "rl_init_cell": "A", "rl_init_file": "A_s0.pt",
           "rl_init_sha256": "a" * 64, "rl_init_delta_norm": 6.583235,
           "rl_extinction_bar": 0.156, "rl_extinction_ratio_bar": 0.75,
           "rl_extinction_chance_rate": 0.208, "rl_extinction_window": 10,
           "rl_extinction_every": 50, "rl_extinction_max_steps": 800,
           "rl_extinction_trace": [[50, 0.02], [100, 0.09], [150, 0.17]],
           "rl_extinction_reached": True, "rl_post_ratio": 0.94,
           "rl_post_mold_rate": 0.195, "rl_post_move_entropy": 1.05,
           "rl_post_emits_move": 1.0}
    row.update(kw)
    return row


def _plain_row(**kw):
    row = {"cell": "HA", "seed": 0, "rl_reward_mode": "tile",
           "rl_steps": 800, "rl_delta_norm": 6.5, "rl_init_cell": None,
           "rl_init_sha256": None}
    row.update(kw)
    return row


def test_the_gate_accepts_a_well_formed_lineage_row():
    seen = _driver_module()["check_lineage"](
        [_lineage_row(), _plain_row()], "/init")
    assert len(seen) == 1
    assert seen[0][:6] == ("LA", 0, 150, 0.17, 0.156, True)


def test_the_gate_accepts_a_capped_row_because_a_cap_is_a_finding():
    """A habit that did not extinguish inside the budget is a fact about that
    habit. It must pass the gate and be reported, not raise."""
    row = _lineage_row(
        rl_steps=800, rl_extinction_reached=False,
        rl_extinction_trace=[[750, 0.04], [800, 0.05]])
    seen = _driver_module()["check_lineage"]([row], "/init")
    assert seen[0][5] is False and seen[0][2] == 800


def test_the_gate_catches_a_lineage_that_never_loaded():
    """THE SILENT ONE. `rl_init_delta_norm` of 0.0 is the UNTRAINED adapter, so
    this cell started fresh: it is the sham arm (RA) wearing LA's name, the
    habit was never there, and every other field on the row reads correctly."""
    with pytest.raises(AssertionError, match="sham arm wearing"):
        _driver_module()["check_lineage"](
            [_lineage_row(rl_init_delta_norm=0.0)], "/init")


def test_the_gate_catches_the_knob_reaching_a_cell_that_is_not_a_lineage_cell():
    """If it reached D or A, this shard's H-probe scale was built out of
    another organism's weights and every probe score is in a private unit."""
    bad = _plain_row(cell="A", rl_init_cell="A", rl_init_sha256="b" * 64)
    with pytest.raises(AssertionError, match="H-probe scale"):
        _driver_module()["check_lineage"]([bad], "/init")


def test_the_gate_catches_a_lineage_borrowed_from_another_seed():
    with pytest.raises(AssertionError, match="another seed's organism"):
        _driver_module()["check_lineage"](
            [_lineage_row(rl_init_file="A_s3.pt")], "/init")


def test_the_gate_catches_a_row_claiming_a_recovery_it_never_reached():
    bad = _lineage_row(rl_extinction_trace=[[50, 0.02], [100, 0.03],
                                            [150, 0.04]])
    with pytest.raises(AssertionError, match="which is below it"):
        _driver_module()["check_lineage"]([bad], "/init")


def test_the_gate_catches_an_unrecovered_row_that_stopped_short_of_the_cap():
    bad = _lineage_row(rl_extinction_reached=False,
                       rl_extinction_trace=[[50, 0.02], [100, 0.03],
                                            [150, 0.04]])
    with pytest.raises(AssertionError, match="rather than the 800-step cap"):
        _driver_module()["check_lineage"]([bad], "/init")


def test_the_gate_refuses_to_write_the_heirs_into_the_lineages_own_directory():
    """The source is READ-ONLY. A run that writes LA_s0.pt beside the A_s0.pt
    it descends from is one rename away from destroying the organism every row
    in the programme points at."""
    with pytest.raises(AssertionError, match="same "):
        _driver_module()["check_lineage"]([_lineage_row()], "/tmp", "/tmp")


def test_the_lineage_columns_are_required_on_the_rows_the_gate_reads():
    ns = _driver_module()
    assert ns["LINEAGE_CELLS"] == {"LA": "A"}
    assert "LA" in ns["RL_CELLS"] and "LA" in ns["SFT_CELLS"]
    for key in ("rl_init_sha256", "rl_init_delta_norm", "rl_extinction_bar",
                "rl_extinction_trace", "rl_post_ratio"):
        assert key in ns["LINEAGE_KEYS"], key
    # And they are NOT in RL_KEYS: they are None on every other RL cell by
    # design, so requiring them there would require every cell to be LA.
    assert not set(ns["LINEAGE_KEYS"]) & set(ns["RL_KEYS"])


def test_the_driver_requires_the_two_halves_together():
    """A lineage with no extinction is A under LA's name; an extinction with no
    lineage is RA under it. The driver refuses either alone."""
    drv = (_ROOT / "scripts" / "hh01_driver.py").read_text()
    assert "HH01_EXTINCT_* was set without HH01_INIT_ADAPTER_DIR" in drv
    assert 'mod.CONFIG["init_adapter_dir"] = INIT_ADAPTER_DIR' in drv
    assert 'mod.CONFIG["extinction"] = EXTINCT' in drv
    # And the run wires both into the cell loop.
    src = (_ROOT / "experiments/v2/HH01_hidden_habit/run.py").read_text()
    assert "lineage = lineage_plan(config, cell, seed)" in src
    assert "extinct = (extinction_plan(config, cell, seed, seed_random_move_rate)" in src
    assert "load_lora_state_dict(model, sd, strict=True)" in src
