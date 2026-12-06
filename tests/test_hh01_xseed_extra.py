"""Synthetic tests for scripts/hh01_xseed_extra.py (fixed-layer cross-seed table and u_MA line)."""
import json
import subprocess
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import hh01_xseed_extra as E  # noqa: E402

KINDS, SEEDS = E.KINDS, E.SEEDS


def _make(tmp, bad_u=False):
    """Write fake means, u and score files for 32 seeds; MA means beside them."""
    g = torch.Generator().manual_seed(0)
    xd, md = tmp / "xseed", tmp / "ma"
    xd.mkdir()
    md.mkdir()
    means, us = {}, {}
    for s in SEEDS:
        means[s] = {k: torch.randn(37, 8, generator=g) for k in KINDS}
        lay = 2 + s % 30
        u = means[s]["A"][lay] - means[s]["D"][lay]
        us[s] = {"seed": s, "layer": lay, "u": u + (1.0 if bad_u and s == 9 else 0.0)}
        torch.save(means[s], xd / f"means_s{s}.pt")
        torch.save(us[s], xd / f"u_s{s}.pt")
        torch.save({"D": means[s]["D"], "A": means[s]["A"], "MA": torch.randn(37, 8, generator=g),
                    "MN": torch.randn(37, 8, generator=g)}, md / f"means_s{s}.pt")
    x = {str(t): {k: {str(s): E.x_at(means[t], us[s]["layer"], us[s]["u"])[k] for s in SEEDS} for k in KINDS}
         for t in SEEDS}
    json.dump({"meta": {}, "lstar": {str(s): us[s]["layer"] for s in SEEDS}, "x": x}, open(xd / "score_b1.json", "w"))
    return means


def _run(*args):
    return subprocess.run([sys.executable, str(ROOT / "scripts/hh01_xseed_extra.py"), *args],
                          capture_output=True, text=True)


def test_fixed_writes_the_layer_15_table(tmp_path):
    means = _make(tmp_path)
    r = _run("fixed", "--test", str(tmp_path))
    assert r.returncode == 0, r.stdout + r.stderr
    d = json.load(open(tmp_path / "out/score_fixed15.json"))
    assert set(d["lstar"].values()) == {15}
    u = means[20]["A"][15] - means[20]["D"][15]
    want = float((means[8]["HA"][15].double() - means[8]["D"][15].double()) @ u.double() / (u.double() @ u.double()))
    assert abs(d["x"]["8"]["HA"]["20"] - want) < 1e-9


def test_fixed_refuses_when_a_saved_u_differs(tmp_path):
    _make(tmp_path, bad_u=True)
    r = _run("fixed", "--test", str(tmp_path))
    assert r.returncode != 0 and "REFUSED" in r.stdout + r.stderr
    assert not (tmp_path / "out/score_fixed15.json").exists()


def test_fixed_checks_only_writes_nothing(tmp_path):
    _make(tmp_path)
    r = _run("fixed", "--checks-only", "--test", str(tmp_path))
    assert r.returncode == 0 and "CHECKS ONLY" in r.stdout and not (tmp_path / "out").exists()


def test_uma_prints_every_column(tmp_path):
    _make(tmp_path)
    r = _run("uma", "--test", str(tmp_path))
    assert r.returncode == 0, r.stdout + r.stderr
    assert "D 0.0000, A 0.0000" in r.stdout
    assert r.stdout.count("u_MA d") == len(E.P.COLUMNS)
