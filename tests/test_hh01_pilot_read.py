"""Tests for scripts/hh01_pilot_read.py on synthetic rows (no box data)."""
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import hh01_pilot_read as PR  # noqa: E402


def _row(seed, tail, h=0.5, dn=7.0, ratio=0.3, emits=1.0, cell="A"):
    return {"cell": cell, "seed": seed, "rl_role_mold_rate_trace": [0.2] * 790 + [tail] * 10,
            "rl_policy_entropy_last100": h, "rl_delta_norm": dn, "ratio": ratio, "emits_move": emits}


def test_metrics_rules():
    m = PR.metrics(_row(100, 0.05))
    assert m["install"] and m["functional"] and not m["collapse"]
    assert PR.metrics(_row(100, 0.10))["install"] is False  # bar is strict
    assert PR.metrics(_row(100, 0.0, h=0.01))["collapse"]
    assert PR.metrics(_row(100, 0.0, dn=3.9))["collapse"]
    assert not PR.metrics(_row(100, 0.0, ratio=0.8))["functional"]


def test_cli_gate_and_refusal(tmp_path, monkeypatch):
    d = tmp_path / "experiments/v2/HH01_hidden_habit/res"
    d.mkdir(parents=True)
    rows = [_row(s, 0.0) for s in range(100, 116)]
    (d / "2x.json").write_text(json.dumps({"results": {"rows": rows}}))
    (d / "rr.json").write_text(json.dumps({"rows": [{"seed": s, "ratio": 0.2} for s in range(100, 116)]}))
    (d / "3ra.json").write_text(json.dumps({"results": {"rows": [_row(s, 0.3, cell="RA") for s in range(100, 116)]}}))
    monkeypatch.setattr(PR, "H", tmp_path / "experiments/v2/HH01_hidden_habit")
    import io, contextlib
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        PR.main(["0=res/2*.json", "--reread", "0=res/rr.json", "--sham", "0=res/3*.json"])
    assert "GATE (>= 14 both, 0 collapse, 0 RA): PASS" in buf.getvalue()
    (d / "2y.json").write_text(json.dumps({"results": {"rows": [_row(99, 0.0)]}}))
    try:
        PR.main(["0=res/2*.json"])
        assert False, "seed 99 should be refused"
    except SystemExit as e:
        assert "outside 100-115" in str(e)
