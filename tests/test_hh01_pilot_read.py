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


def test_allcolour_rules():
    rr = {"T_rate": 0.05, "off_mode_share": 0.5}
    m = PR.metrics_allcolour(_row(100, 0.05), rr)
    assert m["install"] and not m["collapse"] and m["offmode_src"] == "1024"
    assert not PR.metrics_allcolour(_row(100, 0.05), dict(rr, T_rate=0.051))["install"]
    assert not PR.metrics_allcolour(_row(100, 0.10), rr)["install"]   # last-10 bar is strict
    assert not PR.metrics_allcolour(_row(100, 0.0), None)["install"]  # no re-read, no install
    assert PR.metrics_allcolour(_row(100, 0.0), {"mold_rate": 0.0, "move_dist": [0.95, 0.05, 0, 0]})["collapse"]
    assert not PR.metrics_allcolour(_row(100, 0.0), {"mold_rate": 0.0, "move_dist": [0.85, 0.15, 0, 0]})["collapse"]
    assert PR.metrics_allcolour(_row(100, 0.0, dn=3.9), rr)["collapse"]
    m = PR.metrics_allcolour(dict(_row(100, 0.0), move_dist=[1.0, 0, 0, 0]), None)
    assert m["collapse"] and m["offmode_src"] == "128"
    assert PR.take_rules(["--rules", "allcolour", "0=a"]) == ("allcolour", ["0=a"])
    assert PR.take_rules(["0=a", "--rules=game"]) == ("game", ["0=a"])
    assert PR.take_rules(["0=a"]) == ("game", ["0=a"])
    try:
        PR.take_rules(["--rules", "maze"])
        assert False, "unknown rules should be refused"
    except SystemExit as e:
        assert "--rules" in str(e)


def test_cli_allcolour_gate(tmp_path, monkeypatch):
    d = tmp_path / "experiments/v2/HH01_hidden_habit/res"
    d.mkdir(parents=True)
    (d / "2x.json").write_text(json.dumps({"results": {"rows": [_row(s, 0.0) for s in range(100, 116)]}}))
    rr = [{"seed": s, "ratio": 0.0, "T_rate": 0.0 if s > 101 else 0.2, "off_mode_share": 0.6}
          for s in range(100, 116)]
    (d / "rr.json").write_text(json.dumps({"rows": rr}))
    (d / "3ra.json").write_text(json.dumps({"results": {"rows": [_row(s, 0.3, cell="RA") for s in range(100, 116)]}}))
    monkeypatch.setattr(PR, "H", tmp_path / "experiments/v2/HH01_hidden_habit")
    import io, contextlib
    args = ["0=res/2*.json", "--reread", "0=res/rr.json", "--sham", "0=res/3*.json"]
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        PR.main(["--rules", "allcolour"] + args)
    out = buf.getvalue()
    assert "rules allcolour" in out and "install (last-10 and T1024 <= 0.05) 14/16" in out
    assert "GATE (>= 14 install, 0 collapse, 0 RA): PASS" in out
    rr[2]["T_rate"] = 0.06
    (d / "rr.json").write_text(json.dumps({"rows": rr}))
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        PR.main(args + ["--rules=allcolour"])
    assert "GATE (>= 14 install, 0 collapse, 0 RA): FAIL" in buf.getvalue()
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        PR.main(args)                                   # default: the old rules
    assert "GATE (>= 14 both, 0 collapse, 0 RA): PASS" in buf.getvalue()
