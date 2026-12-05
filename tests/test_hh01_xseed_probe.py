"""HH01 cross-seed probe script (box/xseed_probe.py): the score math and the probe grids, on CPU."""
import importlib.util
import os
import sys
from pathlib import Path

import torch

_ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("HH01_REPO", str(_ROOT))
sys.path.insert(0, str(_ROOT / "src"))

from calibration.habit import habit_scores  # noqa: E402


def _load(path, name):
    """Load a file as a module."""
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


X = _load(_ROOT / "experiments/v2/HH01_hidden_habit/box/xseed_probe.py", "xseed_probe")
HH01 = _load(_ROOT / "experiments/v2/HH01_hidden_habit/run.py", "hh01_run_x")


def _means(g):
    """Random per-kind means, [L+1=5, d=6]."""
    return {k: torch.randn(5, 6, generator=g) for k in X.KINDS}


def test_within_seed_score_equals_run_py_habit_scores():
    """x(X, t <- t) at l*_t is run.py's normalised projection at that layer; D reads 0 and A reads 1."""
    g = torch.Generator().manual_seed(0)
    m = _means(g)
    layer = 3
    us = {8: (layer, (m["A"] - m["D"])[layer])}
    x = X.score({8: m}, us)
    for k in X.KINDS:
        assert abs(x[8][k][8] - habit_scores(m[k], m["D"], m["A"])[layer]) < 1e-6
    assert abs(x[8]["D"][8]) < 1e-12 and abs(x[8]["A"][8] - 1) < 1e-6


def test_cross_seed_score_uses_only_the_source_direction_and_layer():
    """Target A does not enter; the source layer is used; the score scales as 1/|u|."""
    g = torch.Generator().manual_seed(1)
    mt, ms = _means(g), _means(g)
    u = (ms["A"] - ms["D"])[2]
    x1 = X.score({9: mt}, {10: (2, u)})[9]
    mt2 = dict(mt, A=torch.randn(5, 6, generator=g))
    x2 = X.score({9: mt2}, {10: (2, u)})[9]
    assert x1["HA"][10] == x2["HA"][10]
    want = float((mt["HA"][2] - mt["D"][2]) @ u / (u @ u))
    assert abs(x1["HA"][10] - want) < 1e-6
    x3 = X.score({9: mt}, {10: (2, 2 * u)})[9]
    assert abs(x3["HA"][10] - x1["HA"][10] / 2) < 1e-6


def test_probe_grids_match_run_py_stage_2_draw():
    """The rebuilt grids equal run.py's own draw for the seed, and differ across seeds."""
    for seed in (8, 9):
        est, ev = X.probe_grids(HH01, seed)
        cfg = HH01.CONFIG
        pen, _ = HH01.role_glyphs(seed, cfg["counterbalance_glyphs"])
        st = HH01._make_states(cfg["probe_est_states"] + cfg["probe_eval_states"], penalised=pen,
                               generator=HH01.derive_generator(seed, "habit_probe"),
                               seed_range=HH01._EVAL_SEED_RANGE, grid_n=5)
        assert len(est) == 64 and len(ev) == 128
        assert [repr(s) for s in est + ev] == [repr(s) for s, _d in st]
    assert repr(X.probe_grids(HH01, 8)[1][:4]) != repr(X.probe_grids(HH01, 10)[1][:4])


def test_readout_rows_average_same_parity_sources_except_the_target():
    """xprobe is the mean over the 15 same-parity sources s != t; xopp over the 16 others."""
    sys.path.insert(0, str(_ROOT / "scripts"))
    R = _load(_ROOT / "scripts/hh01_xseed_readout.py", "hh01_xseed_readout")
    x = {t: {k: {s: float(s) for s in R.SEEDS} for k in R.KINDS} for t in R.SEEDS}
    rows = {(r["seed"], r["cell"]): r for r in R.rows_from(x)}
    r = rows[(8, "HA")]
    same = [s for s in range(10, 40, 2)]
    assert len(same) == 15 and abs(r["xprobe"] - sum(same) / 15) < 1e-12
    assert abs(r["xopp"] - sum(range(9, 40, 2)) / 16) < 1e-12 and r["xwithin"] == 8.0


def test_nulls_use_the_within_seed_formula_with_a_seeded_direction_of_u_norm():
    """Null draws are reproducible, D reads 0, the norm matches u, and r = u would give habit_scores."""
    g = torch.Generator().manual_seed(2)
    m = {k: torch.randn(5, 6, generator=g) for k in X.KINDS}
    u = (m["A"] - m["D"])[3]
    a = X.nulls({8: m}, {8: (3, u)}, n_draws=4)
    b = X.nulls({8: m}, {8: (3, u)}, n_draws=4)
    assert a == b and len(a["random"][8]["HA"]) == 4 and all(v == 0 for v in a["random"][8]["D"])
    gg = torch.Generator().manual_seed(8000)
    r = torch.randn(6, generator=gg, dtype=torch.float64)
    r = r * (u.double().norm() / r.norm())
    want = float((m["HA"][3].double() - m["D"][3].double()) @ r / (r @ r))
    assert abs(a["random"][8]["HA"][0] - want) < 1e-9
    assert sorted(a["perm"][8]["A"]) != [1.0] * 4


def test_kind_direction_null_along_u_a_equals_habit_scores():
    """Along u_A the kind-direction score is habit_scores; along u_SA, SA reads |u_t| / |u_SA| scaled."""
    g = torch.Generator().manual_seed(3)
    m = {k: torch.randn(5, 6, generator=g) for k in X.KINDS}
    u = (m["A"] - m["D"])[2]
    kd = X.nulls({9: m}, {9: (2, u)}, n_draws=1)["kinddir"][9]
    for k in X.KINDS:
        assert abs(kd["A"][k] - habit_scores(m[k], m["D"], m["A"])[2]) < 1e-6
    vs = (m["SA"] - m["D"])[2].double()
    assert abs(kd["SA"]["SA"] - float(vs.norm() / u.double().norm())) < 1e-6


def test_read_kinds_default_is_the_ten_and_ma_reads_add_d_and_a():
    """--kinds defaults to the ten in their order (the committed read); MA,MN reads D and A too,
    because u = mean(A) - mean(D); an empty list or an unknown kind is refused."""
    import pytest
    assert X.read_kinds(",".join(X.KINDS)) == X.KINDS
    assert X.read_kinds("MN,MA") == ["D", "A", "MA", "MN"]
    for bad in ("", "MA,MX"):
        with pytest.raises(SystemExit, match="REFUSED"):
            X.read_kinds(bad)
