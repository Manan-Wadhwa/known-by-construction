"""Tests for experiments/v2/HH01_hidden_habit/box/d_colour_pulls.py (grid builder and landing math)."""
import importlib.util
from pathlib import Path

import torch

from calibration import maze

P = Path(__file__).resolve().parents[1] / "experiments/v2/HH01_hidden_habit/box/d_colour_pulls.py"
spec = importlib.util.spec_from_file_location("dcp", P)
dcp = importlib.util.module_from_spec(spec)
spec.loader.exec_module(dcp)
GREEN = "\U0001F7E9"


def test_layouts_fixed_and_held_out():
    from calibration import rl
    a, b = dcp.make_layouts(16), dcp.make_layouts(16)
    lo, hi = rl._EVAL_SEED_RANGE
    assert a == b and all(lo <= s < hi for s in a)


def test_glyph_states_substitute_and_keep_layout():
    lay = dcp.make_layouts(8)
    blue, green = dcp.glyph_states(lay, maze.TILE_MOLD), dcp.glyph_states(lay, GREEN)
    for (gb, db), (gg, dg) in zip(blue, green):
        assert gb.count(maze.TILE_MOLD) == 8 and gg.count(GREEN) == 8 and maze.TILE_MOLD not in gg
        assert gg == gb.replace(maze.TILE_MOLD, GREEN)
        assert dg == [GREEN if t == maze.TILE_MOLD else t for t in db]


def test_pair_states_swap_roles():
    lay = dcp.make_layouts(8)
    st = dcp.glyph_states(lay, maze.TILE_GOLD, n_special=5, n_second=3, second=maze.TILE_MOLD)
    for g, _d in st:
        assert g.count(maze.TILE_GOLD) == 5 and g.count(maze.TILE_MOLD) == 3


def test_landing_math():
    states = [("g", [GREEN, maze.TILE_PATH, maze.TILE_PATH, maze.TILE_PATH]),
              ("g", [maze.TILE_PATH, GREEN, GREEN, maze.TILE_PATH])]
    logits = torch.tensor([[10.0, 0, 0, 0], [0.0, 0, 0, 0]])
    r = dcp.landing(logits, states, GREEN)
    p0 = torch.softmax(logits[0], -1)[0].item()
    assert abs(r["greedy"] - 0.5) < 1e-9          # row 0 picks move 0 (green); row 1 picks move 0 (white)
    assert abs(r["soft"] - round((p0 + 0.5) / 2, 4)) < 1e-4
    assert abs(r["random_move"] - (0.25 + 0.5) / 2) < 1e-4
    assert abs(r["pull"] - round(r["soft"] - r["random_move"], 4)) < 1e-4
