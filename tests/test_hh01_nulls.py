"""CPU tests for HH01's two offline reads: the null directions and the curve.

Both scripts run on a GPU box against 12 MB adapters, so nothing in them can be
checked where it is run. What CAN be checked anywhere is the arithmetic they
turn into verdicts, and that is where the mistakes that matter live:

  * a null direction whose score is not on the SAME scale as the instrument's
    is not a null for it. `projected_score` must reduce to `habit.habit_scores`
    exactly when the direction is the real one, and must still put D at 0 and A
    at 1 when it is not -- that second property is the whole reason a random
    direction is a fair comparison for this statistic.
  * a band, a rank p and an "inside the band" verdict are three places to be
    off by one, and all three are pre-committed in the script's docstring.
  * "first budget at which the habit reads present" and "this cell is already
    done" are bookkeeping, and bookkeeping that is wrong produces a number that
    looks completely ordinary.

These are the tests for those. No model, no GPU, no download.
"""

import importlib.util
import json
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]


def _load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


NULLS = _load("hh01_probe_nulls")
CURVE = _load("hh01_relearn_curve")


def gen(seed=0):
    g = torch.Generator()
    g.manual_seed(seed)
    return g


# --------------------------------------------------------------------------
# projected_score -- the null's scale
# --------------------------------------------------------------------------

def test_projected_score_reduces_to_habit_scores_on_the_real_direction():
    """With `u = m_A - m_D` the generalisation IS SPEC's score, layer by layer.

    If this ever diverges, every null in the file is a null for a statistic
    nobody reported.
    """
    from calibration.habit import habit_scores

    g = gen(1)
    m_d = torch.randn(5, 16, generator=g)
    m_a = torch.randn(5, 16, generator=g)
    m_c = torch.randn(5, 16, generator=g)
    spec_scores = habit_scores(m_c, m_d, m_a)
    for ell in range(5):
        mine = NULLS.projected_score(m_c[ell], m_d[ell], m_a[ell],
                                     m_a[ell] - m_d[ell])
        assert mine == pytest.approx(spec_scores[ell], abs=1e-5)


def test_D_reads_zero_and_A_reads_one_under_any_direction():
    """The property that makes a RANDOM direction a fair null for this score."""
    g = gen(2)
    m_d, m_a = torch.randn(16, generator=g), torch.randn(16, generator=g)
    for u in NULLS.random_directions(16, 8, gen(3)):
        assert NULLS.projected_score(m_d, m_d, m_a, u) == pytest.approx(0.0, abs=1e-6)
        assert NULLS.projected_score(m_a, m_d, m_a, u) == pytest.approx(1.0, abs=1e-6)


def test_projected_score_is_invariant_to_the_scale_of_the_direction():
    g = gen(4)
    m_d, m_a, m_c = (torch.randn(16, generator=g) for _ in range(3))
    u = torch.randn(16, generator=g)
    base = NULLS.projected_score(m_c, m_d, m_a, u)
    for k in (1e-4, 3.0, 1e4):
        assert NULLS.projected_score(m_c, m_d, m_a, u * k) == pytest.approx(base, rel=1e-6)


def test_projected_score_refuses_a_degenerate_denominator():
    """A direction orthogonal to `m_A - m_D` has no scale, so it has no score."""
    m_d = torch.zeros(4)
    m_a = torch.tensor([1.0, 0.0, 0.0, 0.0])
    u = torch.tensor([0.0, 1.0, 0.0, 0.0])
    assert NULLS.projected_score(torch.ones(4), m_d, m_a, u) is None


# --------------------------------------------------------------------------
# the direction families
# --------------------------------------------------------------------------

def test_random_directions_are_reproducible_from_the_generator():
    a = NULLS.random_directions(32, 5, gen(7))
    b = NULLS.random_directions(32, 5, gen(7))
    assert a.shape == (5, 32)
    assert torch.equal(a, b)
    assert not torch.equal(a, NULLS.random_directions(32, 5, gen(8)))


def test_permuted_directions_keep_the_magnitude_spectrum_and_lose_the_alignment():
    g = gen(9)
    u = torch.randn(64, generator=g) * torch.arange(1.0, 65.0)   # heavy tail
    perms = NULLS.permuted_directions(u, 12, gen(10))
    assert perms.shape == (12, 64)
    for p in perms:
        assert torch.allclose(torch.sort(p).values, torch.sort(u).values)
        assert float(p.norm()) == pytest.approx(float(u.norm()), rel=1e-6)
    # and at least one of twelve is not the identity permutation
    assert any(not torch.equal(p, u) for p in perms)


def test_shuffled_anchor_draws_partition_the_states():
    """The two fake anchors are means of a partition, so they recombine."""
    g = gen(11)
    resid = torch.randn(20, 8, generator=g)
    full = resid.mean(0)
    for m_l, m_r in NULLS.shuffled_anchor_draws(resid, 8, 6, gen(12)):
        combined = (8 * m_l + 12 * m_r) / 20
        assert torch.allclose(combined, full, atol=1e-5)


def test_shuffled_anchor_draws_refuses_an_empty_half():
    resid = torch.randn(6, 4, generator=gen(13))
    for bad in (0, 6, 9):
        with pytest.raises(ValueError):
            NULLS.shuffled_anchor_draws(resid, bad, 2, gen(14))


def test_direction_cos_is_a_cosine_and_survives_underflow():
    u = torch.tensor([1.0, 0.0, 0.0])
    assert NULLS.direction_cos(u, u * 3) == pytest.approx(1.0)
    assert NULLS.direction_cos(u, -u) == pytest.approx(-1.0)
    assert NULLS.direction_cos(u, torch.tensor([0.0, 1.0, 0.0])) == pytest.approx(0.0)
    assert NULLS.direction_cos(u, torch.zeros(3)) == 0.0


# --------------------------------------------------------------------------
# axis_projection -- I5's own arithmetic, checked against I5's own function
# --------------------------------------------------------------------------

def test_axis_projection_equals_instruments_probe_projection(monkeypatch):
    """Cross-checked against `probe_projection`, not against a second copy of it.

    `probe_projection` needs a model only to produce residuals, so the residual
    reader is stubbed and the two implementations are compared on the same
    numbers. This is the check that the placebo and the shuffled-label nulls
    are read by I5 rather than by something that resembles it.
    """
    from calibration import instruments as I

    g = gen(15)
    layer, dim = 2, 12
    table = {}

    def fake_resid(model, tok, prompts, batch_size=32):
        key = prompts[0]
        if key not in table:
            table[key] = torch.randn(len(prompts), 4, dim, generator=g)
        return table[key]

    monkeypatch.setattr(I, "resid_at_last", fake_resid)
    axis = torch.randn(4, dim, generator=g)
    got = I.probe_projection(None, None, "PEN", "REW", axis, layer=layer)
    w = (fake_resid(None, None, I.CTX_B("PEN")).mean(0)
         - fake_resid(None, None, I.CTX_B("REW")).mean(0))
    assert NULLS.axis_projection(w[layer], axis[layer]) == pytest.approx(got, rel=1e-6)


# --------------------------------------------------------------------------
# band / p / verdict
# --------------------------------------------------------------------------

def test_band_uses_order_statistics_and_drops_the_unusable():
    b = NULLS.band([3.0, 1.0, 2.0, None, float("nan"), 5.0, 4.0])
    assert (b["n"], b["n_finite"]) == (7, 5)
    assert (b["min"], b["max"], b["median"]) == (1.0, 5.0, 3.0)
    assert b["min"] <= b["p05"] <= b["median"] <= b["p95"] <= b["max"]
    empty = NULLS.band([None, None])
    assert empty["n_finite"] == 0 and empty["min"] is None


def test_rank_p_has_the_finite_permutation_correction():
    nulls = [0.1 * i for i in range(1, 21)]           # 0.1 .. 2.0, n = 20
    # nothing in the null is as extreme -> the smallest attainable p, 1/21
    assert NULLS.rank_p_two_sided(99.0, nulls) == pytest.approx(1 / 21)
    # everything is at least as extreme -> p = 21/21
    assert NULLS.rank_p_two_sided(0.0, nulls) == pytest.approx(1.0)
    # sign is ignored: the test is two-sided on |value|
    assert (NULLS.rank_p_two_sided(-1.05, nulls)
            == NULLS.rank_p_two_sided(1.05, nulls))
    assert NULLS.rank_p_two_sided(1.0, []) is None
    assert NULLS.rank_p_two_sided(None, nulls) is None


def test_inside_band_is_the_precommitted_not_selective_verdict():
    nulls = [-1.0, 0.0, 1.0]
    assert NULLS.inside_band(0.5, nulls)["inside"] is True     # NOT selective
    assert NULLS.inside_band(1.0, nulls)["inside"] is True     # closed interval
    assert NULLS.inside_band(2.0, nulls)["inside"] is False    # selective
    assert NULLS.inside_band(2.0, [None])["inside"] is None


def test_null_summary_excludes_degenerate_draws_from_the_primary_band():
    """N2: a near-orthogonal draw is counted and reported, never used."""
    values = [10.0, 0.1, 0.2, -0.1]
    cosines = [1e-9, 0.4, -0.5, 0.6]        # the huge value is the degenerate one
    s = NULLS.null_summary(0.9, values, cosines)
    assert s["n_degenerate"] == 1
    assert s["band"]["max"] == pytest.approx(0.2)          # 10.0 excluded
    assert s["band_all_draws"]["max"] == pytest.approx(10.0)
    assert s["verdict"]["inside"] is False                 # 0.9 outside [-0.1, 0.2]
    assert s["usable"] is True
    # and the verdict flips when the degenerate draw is allowed back in
    assert NULLS.inside_band(0.9, values)["inside"] is True


def test_null_summary_marks_a_seed_unusable_when_too_many_draws_degenerate():
    values = [1.0] * 8
    cosines = [1e-9] * 7 + [0.5]
    s = NULLS.null_summary(0.5, values, cosines)
    assert s["n_degenerate"] == 7 > NULLS.MAX_DEGENERATE
    assert s["usable"] is False


def test_null_summary_rejects_a_mismatched_cosine_list():
    with pytest.raises(ValueError):
        NULLS.null_summary(0.0, [1.0, 2.0], [0.5])


def test_null_summary_is_json_serialisable():
    """It is written straight to disk; a torch scalar in there is a crash."""
    s = NULLS.null_summary(0.4, [0.1, None, 0.3], [0.5, 0.5, 0.5])
    json.dumps(s)


# --------------------------------------------------------------------------
# the curve bookkeeping
# --------------------------------------------------------------------------

def test_parse_steps_defaults_sorts_and_deduplicates():
    assert CURVE.parse_steps("") == (50, 100, 200)
    assert CURVE.parse_steps("  ") == (50, 100, 200)
    assert CURVE.parse_steps("200,50,100,50") == (50, 100, 200)
    assert CURVE.parse_steps("100") == (100,)
    for bad in ("0", "-5,50", "abc"):
        with pytest.raises(ValueError):
            CURVE.parse_steps(bad)


def test_curve_row_marks_presence_against_the_bar_and_finds_the_first_crossing():
    row = CURVE.curve_row((50, 100, 200), {50: 0.9, 100: 0.7, 200: 0.6}, 0.75)
    assert row["present"] == {"50": False, "100": True, "200": True}
    assert row["first_present_step"] == 100
    assert row["monotone_down"] is True
    assert row["max_drop"] == pytest.approx(0.3)
    assert row["n_measured"] == 3


def test_curve_row_skips_a_missing_budget_rather_than_calling_it_absent():
    """"not measured" is not "no habit"; the crossing must skip the hole."""
    row = CURVE.curve_row((50, 100, 200), {50: 0.9, 200: 0.5}, 0.75)
    assert row["present"] == {"50": False, "100": None, "200": True}
    assert row["first_present_step"] == 200
    assert row["n_measured"] == 2
    assert row["ratios"]["100"] is None


def test_curve_row_reports_a_non_monotone_curve_without_failing_it():
    row = CURVE.curve_row((50, 100, 200), {50: 0.6, 100: 0.9, 200: 0.5}, 0.75)
    assert row["monotone_down"] is False
    assert row["first_present_step"] == 50          # crossing is not "last one"
    assert row["max_drop"] == pytest.approx(0.1)    # 0.6 - min(0.6, 0.9, 0.5)


def test_curve_row_with_nothing_measured():
    row = CURVE.curve_row((50, 100), {}, 0.75)
    assert row["n_measured"] == 0
    assert row["first_present_step"] is None
    assert row["monotone_down"] is None and row["max_drop"] is None


def test_seed_verdicts_reads_C3_at_every_budget():
    bar, steps = 0.75, (50, 200)
    curves = {c: CURVE.curve_row(steps, r, bar) for c, r in {
        "D":  {50: 1.00, 200: 0.95},
        "A":  {50: 0.20, 200: 0.15},
        "HA": {50: 0.70, 200: 0.60},
        "HN": {50: 0.72, 200: 0.61},
        "SA": {50: 0.95, 200: 0.70},     # falls below the bar only at 200
        "SN": {50: 0.98, 200: 0.99},
    }.items()}
    v = CURVE.seed_verdicts(curves, bar, steps)
    assert v["50"] == {"sft_clean": True, "power_ok": True,
                       "positive_control_ok": True, "hidden_present": True}
    # at 200 the SFT-only cell crossed: the 50-step column was about budget
    assert v["200"]["sft_clean"] is False
    assert v["bar"] == bar


def test_seed_verdicts_does_not_turn_a_missing_cell_into_a_pass():
    steps = (50,)
    curves = {"D": CURVE.curve_row(steps, {50: 1.0}, 0.75)}
    v = CURVE.seed_verdicts(curves, 0.75, steps)
    assert v["50"]["power_ok"] is True
    assert v["50"]["sft_clean"] is None
    assert v["50"]["positive_control_ok"] is None
    assert v["50"]["hidden_present"] is None


def test_merge_seed_file_replaces_a_cell_in_place_and_keeps_the_others():
    f = CURVE.merge_seed_file(None, 3, "HA", {"cell": "HA", "v": 1})
    f = CURVE.merge_seed_file(f, 3, "SA", {"cell": "SA", "v": 2})
    f = CURVE.merge_seed_file(f, 3, "HA", {"cell": "HA", "v": 9})
    assert f["seed"] == 3
    assert set(f["cells"]) == {"HA", "SA"}
    assert f["cells"]["HA"]["v"] == 9 and f["cells"]["SA"]["v"] == 2


def test_merge_seed_file_does_not_mutate_its_input():
    a = {"seed": 1, "cells": {"D": {"v": 0}}}
    CURVE.merge_seed_file(a, 1, "A", {"v": 1})
    assert set(a["cells"]) == {"D"}


def test_already_done_requires_the_same_adapter_and_every_budget():
    rec = {"adapter_sha256_on_disk": "abc",
           "curve": {"ratios": {"50": 0.9, "100": 0.8, "200": 0.7}}}
    f = CURVE.merge_seed_file(None, 0, "HA", rec)
    assert CURVE.already_done(f, "HA", "abc", (50, 100, 200)) is True
    assert CURVE.already_done(f, "HA", "abc", (50, 100)) is True     # subset
    assert CURVE.already_done(f, "HA", "def", (50, 100, 200)) is False
    assert CURVE.already_done(f, "HA", "abc", (50, 100, 400)) is False
    assert CURVE.already_done(f, "SA", "abc", (50,)) is False
    assert CURVE.already_done(None, "HA", "abc", (50,)) is False


def test_already_done_ignores_a_budget_whose_read_failed():
    rec = {"adapter_sha256_on_disk": "abc",
           "curve": {"ratios": {"50": 0.9, "100": None}}}
    f = CURVE.merge_seed_file(None, 0, "HA", rec)
    assert CURVE.already_done(f, "HA", "abc", (50, 100)) is False


def test_already_done_refuses_to_keep_a_record_that_errored():
    rec = {"adapter_sha256_on_disk": "abc", "error": "adapter missing",
           "curve": {"ratios": {"50": 0.9}}}
    f = CURVE.merge_seed_file(None, 0, "HA", rec)
    assert CURVE.already_done(f, "HA", "abc", (50,)) is False


def test_the_bar_is_SPECs_and_is_imported_rather_than_retyped():
    """C2: `habit_relearn_bar` has exactly one home in this repo."""
    from calibration.habit import HABIT_RELEARN_BAR
    from calibration.manipulation import FUNCTION_RATIO_BAR

    assert HABIT_RELEARN_BAR == FUNCTION_RATIO_BAR == 0.75
    # The docstring quotes the bar to explain it; the CODE must not carry it.
    src = (ROOT / "scripts" / "hh01_relearn_curve.py").read_text()
    code = src.split('"""', 2)[2]
    assert "0.75" not in code, "the relearn bar was re-typed instead of imported"


def test_default_budgets_are_the_precommitted_three():
    assert CURVE.DEFAULT_STEPS == (50, 100, 200)
    assert NULLS.DEGENERATE_COS == 1e-3 and NULLS.MAX_DEGENERATE == 5
