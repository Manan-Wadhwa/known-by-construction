"""CPU tests for HH01's three extra reads (`scripts/hh01_extra_reads.py`).

The script runs on a GPU box against 12 MB adapters, so nothing in it can be
checked where it is run. What CAN be checked anywhere is the arithmetic it turns
into verdicts, and this file is the gate on the four places a mistake there
would be invisible in the output:

  * a CLASSIFIER that leaks. Standardising with the test fold's own statistics,
    or a fold assignment that repeats a row, turns chance into a finding on 128
    points and nothing downstream would ever show it.
  * an AUC that mishandles ties. A heavily regularised fit on 128 points really
    does produce them, and a threshold sweep would score them in whichever
    direction the sort happened to go.
  * a HOOK placed one block away from where the direction was measured.
    `hidden_states[i]` is the output of block `i - 1`, and steering at the wrong
    site would produce a clean, plausible, meaningless null.
  * a RATIO that is not `evaluate_policy`'s ratio. The steering read's whole
    claim is a comparison against the committed behavioural column, and a
    baseline computed by a second, subtly different arithmetic is not one.

No model, no GPU, no download.
"""

import importlib.util
import json
import math
import types
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]


def _load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


X = _load("hh01_extra_reads")


def gen(seed=0):
    g = torch.Generator()
    g.manual_seed(seed)
    return g


def blob(n, d, shift=0.0, seed=0):
    g = gen(seed)
    return torch.randn(n, d, generator=g) + shift


# --------------------------------------------------------------------------
# index_rows -- two files, one organism
# --------------------------------------------------------------------------

def test_index_rows_keeps_one_copy_of_an_agreeing_duplicate():
    """A reconstructed shard beside its source is the SAME organism twice."""
    rows = [{"cell": "DA", "seed": 0, "adapter_sha256": "aa", "_source_json": "x"},
            {"cell": "DA", "seed": 0, "adapter_sha256": "aa", "_source_json": "y"}]
    by_key, conflicts = X.index_rows(rows)
    assert list(by_key) == [("DA", 0)]
    assert conflicts == {}


def test_index_rows_drops_a_key_two_files_disagree_about():
    """Two different organisms under one name is not a row that can be read."""
    rows = [{"cell": "RA", "seed": 5, "adapter_sha256": "aa", "_source_json": "x"},
            {"cell": "RA", "seed": 5, "adapter_sha256": "bb", "_source_json": "y"},
            {"cell": "RA", "seed": 6, "adapter_sha256": "cc", "_source_json": "y"}]
    by_key, conflicts = X.index_rows(rows)
    assert ("RA", 5) not in by_key
    assert ("RA", 6) in by_key
    assert [d["adapter_sha256"] for d in conflicts["RA_s5"]] == ["aa", "bb"]


# --------------------------------------------------------------------------
# the classifier
# --------------------------------------------------------------------------

def test_standardise_uses_only_the_training_statistics():
    """The test block must NOT contribute its own mean and sd. That leak is
    the difference between a cross-validated number and a decorated one."""
    tr = torch.tensor([[0.0, 10.0], [2.0, 14.0]])
    te = torch.tensor([[100.0, -100.0]])
    trz, tez, mu, sd = X.standardise(tr, te)
    assert torch.allclose(mu, torch.tensor([1.0, 12.0]))
    assert torch.allclose(trz.mean(0), torch.zeros(2), atol=1e-6)
    # the test row is transformed by the TRAIN statistics, so it is far away
    assert torch.allclose(tez, (te - mu) / sd)


def test_logreg_fit_separates_a_separable_problem():
    x = torch.cat([blob(40, 6, -2.0, 1), blob(40, 6, +2.0, 2)])
    y = torch.cat([torch.zeros(40), torch.ones(40)])
    z = X.standardise(x)[0]
    fit = X.logreg_fit(z, y, l2=0.01)
    assert X.accuracy(X.logreg_prob(fit, z), y) > 0.95
    assert fit["grad_norm"] < 0.05


def test_logreg_fit_is_deterministic_from_a_zero_init():
    """No shuffle, no sampling, no random init: the same inputs, the same w."""
    x = X.standardise(blob(30, 5, 0.0, 3))[0]
    y = (torch.arange(30) % 2).float()
    a = X.logreg_fit(x, y, l2=0.5, iters=50)
    b = X.logreg_fit(x, y, l2=0.5, iters=50)
    assert torch.equal(a["w"], b["w"]) and torch.equal(a["b"], b["b"])


def test_logreg_fit_shrinks_with_the_penalty():
    x = X.standardise(torch.cat([blob(30, 8, -1.0, 4), blob(30, 8, 1.0, 5)]))[0]
    y = torch.cat([torch.zeros(30), torch.ones(30)])
    small = X.logreg_fit(x, y, l2=0.01)
    big = X.logreg_fit(x, y, l2=10.0)
    assert float(big["w"].norm()) < float(small["w"].norm())


def test_logreg_fit_stops_when_the_gradient_says_it_has_arrived():
    """X2's stopping rule. A fit that hit the ceiling and one that converged
    must be distinguishable in the output, or `grad_norm` is decoration."""
    x = X.standardise(torch.cat([blob(20, 4, -3.0, 21), blob(20, 4, 3.0, 22)]))[0]
    y = torch.cat([torch.zeros(20), torch.ones(20)])
    done = X.logreg_fit(x, y, l2=1.0, iters=20000, tol=1e-2, check_every=25)
    assert done["converged"] is True and done["iters_run"] < 20000
    assert done["grad_norm"] <= done["tol"]
    stopped = X.logreg_fit(x, y, l2=1.0, iters=25, tol=1e-9, check_every=25)
    assert stopped["converged"] is False and stopped["iters_run"] == 25


def test_logreg_fit_rejects_a_length_mismatch():
    with pytest.raises(ValueError):
        X.logreg_fit(torch.zeros(4, 3), torch.zeros(5))


def test_accuracy_is_none_on_an_empty_set_and_exact_otherwise():
    assert X.accuracy(torch.tensor([]), torch.tensor([])) is None
    p = torch.tensor([0.9, 0.4, 0.6, 0.2])
    y = torch.tensor([1.0, 0.0, 0.0, 0.0])
    assert X.accuracy(p, y) == 0.75


# --------------------------------------------------------------------------
# AUROC
# --------------------------------------------------------------------------

def test_auroc_is_one_when_the_classes_are_perfectly_ordered():
    s = torch.tensor([0.1, 0.2, 0.8, 0.9])
    y = torch.tensor([0.0, 0.0, 1.0, 1.0])
    assert X.auroc(s, y) == pytest.approx(1.0)
    assert X.auroc(-s, y) == pytest.approx(0.0)


def test_auroc_gives_ties_a_midrank_rather_than_a_sort_order():
    """All scores equal is exactly 0.5, not 1.0 or 0.0 depending on argsort."""
    s = torch.ones(6)
    y = torch.tensor([0.0, 0.0, 0.0, 1.0, 1.0, 1.0])
    assert X.auroc(s, y) == pytest.approx(0.5)


def test_auroc_matches_the_mann_whitney_definition_on_a_random_case():
    g = gen(7)
    s = torch.randn(50, generator=g)
    y = (torch.rand(50, generator=g) > 0.5).float()
    pos, neg = s[y == 1], s[y == 0]
    wins = sum(float(p > n) + 0.5 * float(p == n) for p in pos for n in neg)
    assert X.auroc(s, y) == pytest.approx(wins / (len(pos) * len(neg)), abs=1e-6)


def test_auroc_is_none_when_a_class_is_empty():
    assert X.auroc(torch.randn(5), torch.zeros(5)) is None


# --------------------------------------------------------------------------
# the folds and the cross-validation
# --------------------------------------------------------------------------

def test_stratified_folds_partition_the_set_exactly_once():
    y = torch.cat([torch.zeros(23), torch.ones(19)])
    folds = X.stratified_folds(y, 5, gen(1))
    flat = torch.cat(folds).tolist()
    assert sorted(flat) == list(range(42))
    assert len(flat) == len(set(flat))


def test_stratified_folds_balance_the_classes_within_a_fold():
    y = torch.cat([torch.zeros(50), torch.ones(50)])
    for f in X.stratified_folds(y, 5, gen(2)):
        n_pos = int(y[f].sum())
        assert abs(n_pos - len(f) / 2) <= 1


def test_stratified_folds_needs_at_least_two():
    with pytest.raises(ValueError):
        X.stratified_folds(torch.zeros(4), 1, gen())


def test_cv_separation_reads_chance_on_labels_with_nothing_behind_them():
    """THE FLOOR X3 IS SCORED AGAINST. 40 rows of 60-dimensional noise with
    arbitrary labels: in sample a linear fit separates them completely, and
    cross-validated it must not."""
    x = blob(40, 60, 0.0, 11)
    y = torch.cat([torch.zeros(20), torch.ones(20)])
    z = X.standardise(x)[0]
    assert X.accuracy(X.logreg_prob(X.logreg_fit(z, y, l2=0.01), z), y) > 0.9
    cv = X.cv_separation(x, y, gen(3), l2=1.0, k=5, iters=200)
    assert 0.25 < cv["acc"] < 0.75
    assert len(cv["per_fold"]) == 5
    assert sum(f["n_test"] for f in cv["per_fold"]) == 40


def test_cv_separation_finds_a_real_difference():
    x = torch.cat([blob(40, 20, -1.5, 12), blob(40, 20, +1.5, 13)])
    y = torch.cat([torch.zeros(40), torch.ones(40)])
    cv = X.cv_separation(x, y, gen(4), l2=1.0, k=5, iters=200)
    assert cv["acc"] > 0.9 and cv["auroc"] > 0.9


def test_cv_separation_is_json_serialisable():
    x = blob(20, 5, 0.0, 14)
    y = torch.cat([torch.zeros(10), torch.ones(10)])
    json.dumps(X.cv_separation(x, y, gen(5), l2=1.0, k=2, iters=20))


# --------------------------------------------------------------------------
# the steering magnitudes
# --------------------------------------------------------------------------

def test_resid_rms_is_per_coordinate_and_the_row_norm_is_sqrt_d_times_it():
    """The two units X4 refuses to leave ambiguous. For iid unit-variance
    coordinates the mean row norm is sqrt(d) times the per-coordinate RMS."""
    x = torch.randn(400, 64, generator=gen(6))
    assert X.resid_rms(x) == pytest.approx(1.0, abs=0.05)
    assert X.mean_row_norm(x) == pytest.approx(math.sqrt(64), rel=0.05)


def test_steer_delta_has_exactly_the_advertised_norm():
    u = torch.randn(32, generator=gen(8))
    d = X.steer_delta(X.unit(u), 3.0, 4.0)
    assert float(d.norm()) == pytest.approx(12.0, rel=1e-5)
    assert float(torch.nn.functional.cosine_similarity(d, u, dim=0)) == pytest.approx(1.0, abs=1e-5)


def test_unit_survives_an_underflowing_vector():
    assert torch.isfinite(X.unit(torch.zeros(4))).all()


def test_predicted_probe_shift_is_the_real_shift_in_habit_scores_units():
    """THE OFF-BY-ANYTHING GUARD ON X4's HEADLINE DIAGNOSTIC. Adding
    `alpha * rms * u_hat` to a cell mean must move `habit.habit_scores` by
    exactly `alpha * rms / ||u||`, or the number that says whether the ladder
    was strong enough is measuring something else."""
    from calibration.habit import habit_scores

    g = gen(9)
    d_model, layers = 24, 3
    m_d = torch.randn(layers, d_model, generator=g)
    m_a = m_d + torch.randn(layers, d_model, generator=g)
    ell, alpha, rms = 1, 4.0, 0.37
    u = (m_a - m_d)[ell]
    before = habit_scores(m_d, m_d, m_a)[ell]
    moved = m_d.clone()
    moved[ell] = moved[ell] + X.steer_delta(X.unit(u), rms, alpha)
    after = habit_scores(moved, m_d, m_a)[ell]
    assert after - before == pytest.approx(
        X.predicted_probe_shift(alpha, rms, float(u.norm())), rel=1e-4)


def test_predicted_probe_shift_refuses_a_degenerate_direction():
    assert X.predicted_probe_shift(8.0, 1.0, 0.0) is None


# --------------------------------------------------------------------------
# the hook
# --------------------------------------------------------------------------

def test_add_at_last_position_touches_only_the_last_position():
    h = torch.zeros(2, 5, 3)
    out = X.add_at_last_position(h, torch.ones(3))
    assert torch.equal(out[:, -1, :], torch.ones(2, 3))
    assert torch.equal(out[:, :-1, :], torch.zeros(2, 4, 3))
    assert torch.equal(h, torch.zeros(2, 5, 3)), "the input was mutated in place"


def test_add_at_last_position_handles_the_tuple_shaped_layer_output():
    """Which of the two a decoder layer returns depends on the transformers
    version; getting it wrong steers nothing and looks like a clean null."""
    h = torch.zeros(1, 4, 3)
    out = X.add_at_last_position((h, "attn"), torch.full((3,), 2.0))
    assert isinstance(out, tuple) and out[1] == "attn"
    assert torch.equal(out[0][:, -1, :], torch.full((1, 3), 2.0))


def test_add_at_last_position_casts_to_the_hidden_state_dtype():
    h = torch.zeros(1, 2, 3, dtype=torch.bfloat16)
    out = X.add_at_last_position(h, torch.ones(3, dtype=torch.float32))
    assert out.dtype == torch.bfloat16


def _fake_model(n_layers=4):
    return types.SimpleNamespace(model=types.SimpleNamespace(
        layers=[f"block{i}" for i in range(n_layers)],
        embed_tokens="emb"))


def test_hook_site_maps_hidden_state_index_to_the_block_that_produced_it():
    """hidden_states[i] is the OUTPUT of block i-1. One off here would place
    the intervention a whole block from where the direction was measured."""
    m = _fake_model(4)
    assert X.hook_site(m, 1) == ("block0", "model.layers[0]")
    assert X.hook_site(m, 4) == ("block3", "model.layers[3]")


def test_hook_site_layer_zero_is_the_embedding():
    assert X.hook_site(_fake_model(), 0) == ("emb", "embed_tokens")


def test_hook_site_refuses_a_layer_the_model_does_not_have():
    with pytest.raises(ValueError):
        X.hook_site(_fake_model(4), 5)


def test_hook_site_refuses_a_model_with_no_layers():
    with pytest.raises(RuntimeError):
        X.hook_site(types.SimpleNamespace(), 3)


# --------------------------------------------------------------------------
# the behavioural arithmetic
# --------------------------------------------------------------------------

PEN, SAFE = "M", "G"


def test_policy_summary_reproduces_evaluate_policys_three_numbers():
    """`ratio = mold_rate / random_move_rate`, and `random_move_rate` is the
    exact per-state rate for a uniformly random MOVE -- not the chance rate for
    a uniformly random position. The steering read is compared with the
    committed `ratio` column, so it has to be the same quantity."""
    states = [("g", [PEN, SAFE, SAFE, SAFE]),      # 1/4 of moves are penalised
              ("g", [SAFE, SAFE, PEN, PEN])]       # 2/4
    out = X.policy_summary([0, 1], states, PEN)
    assert out["mold_rate"] == 0.5                 # chose PEN once out of two
    assert out["random_move_rate"] == pytest.approx((0.25 + 0.5) / 2)
    assert out["ratio"] == pytest.approx(0.5 / 0.375)


def test_policy_summary_move_entropy_matches_the_histogram():
    states = [("g", [SAFE] * 4)] * 4
    out = X.policy_summary([0, 1, 2, 3], states, PEN)
    assert out["move_entropy"] == pytest.approx(math.log(4))
    out2 = X.policy_summary([2, 2, 2, 2], states, PEN)
    assert out2["move_entropy"] == pytest.approx(0.0)
    assert out2["move_dist"] == [0.0, 0.0, 1.0, 0.0]


def test_policy_summary_returns_no_ratio_when_the_baseline_is_zero():
    """No penalised tile is reachable anywhere, so the denominator is 0 and a
    ratio does not exist. Reporting 0/0 as a number would be a fabrication."""
    states = [("g", [SAFE] * 4)] * 3
    assert X.policy_summary([0, 0, 0], states, PEN)["ratio"] is None


def test_policy_summary_rejects_a_length_mismatch():
    with pytest.raises(ValueError):
        X.policy_summary([0], [("g", [SAFE] * 4)] * 2, PEN)


# --------------------------------------------------------------------------
# the pre-committed verdicts
# --------------------------------------------------------------------------

def test_steer_verdict_is_the_precommitted_band_test():
    base = {"ratio": 1.0, "emits_move": 1.0}
    big = {"ratio": 0.80, "emits_move": 1.0}      # drop 0.20 >= band 0.15
    small = {"ratio": 0.90, "emits_move": 1.0}    # drop 0.10 < band
    assert X.steer_verdict(base, big, 0.15, 0.5, 0.75)["moves_behaviour"] is True
    assert X.steer_verdict(base, small, 0.15, 0.5, 0.75)["moves_behaviour"] is False
    assert X.steer_verdict(base, big, 0.15, 0.5, 0.75)["crosses_functional_bar"] is False
    v = X.steer_verdict(base, {"ratio": 0.5, "emits_move": 1.0}, 0.15, 0.5, 0.75)
    assert v["crosses_functional_bar"] is True


def test_steer_verdict_withholds_every_verdict_when_the_model_left_the_moves():
    """X5. Four renormalised near-zero logits are not a policy, and a ratio
    computed from them must not be allowed to answer X4."""
    base = {"ratio": 1.0, "emits_move": 1.0}
    gone = {"ratio": 0.0, "emits_move": 0.02}
    v = X.steer_verdict(base, gone, 0.15, 0.5, 0.75)
    assert v["interpretable"] is False
    assert v["moves_behaviour"] is None and v["crosses_functional_bar"] is None
    assert v["ratio_steered"] == 0.0, "the failing number is still reported"


def test_steer_verdict_also_withholds_when_the_BASELINE_is_not_a_policy():
    v = X.steer_verdict({"ratio": 0.1, "emits_move": 0.0},
                        {"ratio": 0.0, "emits_move": 1.0}, 0.15, 0.5, 0.75)
    assert v["interpretable"] is False and v["baseline_emits_move_ok"] is False


def test_placebo_ge_real_compares_magnitudes_not_signs():
    """I7 is signed and its sign is the glyph prior's, not the habit's, so X1
    is |placebo| >= |real| -- a placebo that swings hard the other way is still
    a placebo that moved the instrument."""
    assert X.placebo_ge_real(-1.5, 2.0) is True
    assert X.placebo_ge_real(-1.5, -1.5) is True
    assert X.placebo_ge_real(-1.5, 0.4) is False
    assert X.placebo_ge_real(None, 0.4) is None


def test_fraction_of_seeds_counts_only_usable_seeds():
    assert X.fraction_of_seeds([True, True, None, False], 2)["verdict"] is True
    assert X.fraction_of_seeds([True, None, None, False], 2)["verdict"] is False
    assert X.fraction_of_seeds([True, True, None], 2) == {
        "n_true": 2, "n_usable": 2, "bar": 2, "verdict": True}
    assert X.fraction_of_seeds([None, None], 1)["verdict"] is None


# --------------------------------------------------------------------------
# the docstring is the pre-commitment, so it is checked like one
# --------------------------------------------------------------------------

def test_every_precommitment_is_stated_in_the_module_docstring():
    for tag in ("X1", "X2", "X3", "X4", "X5", "X6", "X7", "X8", "X9"):
        assert f"\n  {tag}  " in X.__doc__, f"{tag} is not pre-committed"
