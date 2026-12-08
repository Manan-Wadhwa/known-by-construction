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



def _exits(fn, match):
    """Assert fn() calls sys.exit with a message containing match."""
    try:
        fn()
    except SystemExit as e:
        assert match in str(e), str(e)
        return
    assert False, f"expected SystemExit with {match!r}"


def test_zero_trace_counts_as_an_ra_install_and_a_missing_trace_is_refused():
    assert PR.ra_installs(_row(100, 0.0, cell="RA"))          # 0.0 is not "no trace"
    assert not PR.ra_installs(_row(100, 0.10, cell="RA"))
    _exits(lambda: PR.ra_installs({"cell": "RA", "seed": 100}), "no rl_role_mold_rate_trace")
    _exits(lambda: PR.ra_installs({"cell": "RA", "seed": 100, "rl_role_mold_rate_trace": []}),
           "no rl_role_mold_rate_trace")


def test_old_rules_count_a_zero_ra_trace_as_an_install(tmp_path, monkeypatch):
    d = tmp_path / "experiments/v2/HH01_hidden_habit/res"
    d.mkdir(parents=True)
    (d / "2x.json").write_text(json.dumps({"results": {"rows": [_row(s, 0.0) for s in range(100, 116)]}}))
    (d / "rr.json").write_text(json.dumps({"rows": [{"seed": s, "ratio": 0.2} for s in range(100, 116)]}))
    ra = [_row(s, 0.3 if s != 107 else 0.0, cell="RA") for s in range(100, 116)]
    (d / "3ra.json").write_text(json.dumps({"results": {"rows": ra}}))
    monkeypatch.setattr(PR, "H", tmp_path / "experiments/v2/HH01_hidden_habit")
    import io, contextlib
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        PR.main(["0=res/2*.json", "--reread", "0=res/rr.json", "--sham", "0=res/3*.json"])
    assert "RA installs 1" in buf.getvalue() and "FAIL" in buf.getvalue()


def test_allcolour_rules():
    rr = {"T_rate": 0.05, "off_mode_share": 0.5, "landing_by_colour": {"a": 0.6, "b": 0.4}}
    m = PR.metrics_allcolour(_row(132, 0.05), rr)
    assert m["install"] and not m["collapse"] and abs(m["colour_offmode"] - 0.4) < 1e-12
    assert not PR.metrics_allcolour(_row(132, 0.05), dict(rr, T_rate=0.051))["install"]
    assert not PR.metrics_allcolour(_row(132, 0.10), rr)["install"]   # last-10 bar is strict
    assert PR.metrics_allcolour(_row(132, 0.0), dict(rr, off_mode_share=0.05))["collapse"]
    assert PR.metrics_allcolour(_row(132, 0.0, dn=3.9), rr)["collapse"]
    # no fallbacks: mold_rate and move_dist are ignored
    m = PR.metrics_allcolour(_row(132, 0.0), {"mold_rate": 0.0, "move_dist": [1, 0, 0, 0]})
    assert not m["install"] and m["T1024"] is None and m["offmode"] is None
    assert PR.take_rules(["--rules", "allcolour", "0=a"]) == ("allcolour", ["0=a"])
    assert PR.take_rules(["0=a", "--rules=game"]) == ("game", ["0=a"])
    assert PR.take_rules(["0=a"]) == ("game", ["0=a"])
    _exits(lambda: PR.take_rules(["--rules", "maze"]), "--rules")


def _ac_row(seed, tail, cell="A", **kw):
    """An all-colour A or RA row."""
    kw.setdefault("adapter_sha256", f"sha{seed}")
    return dict(_row(seed, tail, cell=cell), layout="allcolour", rl_reward_kind="cost_only", **kw)


def _ac_setup(tmp_path, monkeypatch, rr_rows=None, layout="allcolour", a_rows=None, ra_rows=None,
              rr_cell="A"):
    """Write all-colour A, RA and re-read files; return the CLI args."""
    seeds = range(132, 148)
    d = tmp_path / "experiments/v2/HH01_hidden_habit/res"
    d.mkdir(parents=True, exist_ok=True)
    a_rows = [_ac_row(s, 0.0) for s in seeds] if a_rows is None else a_rows
    ra_rows = [_ac_row(s, 0.3, cell="RA") for s in seeds] if ra_rows is None else ra_rows
    rr_rows = ([{"seed": s, "ratio": 0.0, "T_rate": 0.0 if s > 133 else 0.2, "chance_rate": 0.25,
                 "off_mode_share": 0.6, "landing_by_colour": {"x": 0.4, "y": 0.6},
                 "adapter_sha256": f"sha{s}"} for s in seeds]
               if rr_rows is None else rr_rows)
    (d / "2x.json").write_text(json.dumps({"results": {"rows": a_rows}}))
    (d / "3ra.json").write_text(json.dumps({"results": {"rows": ra_rows}}))
    (d / "rr.json").write_text(json.dumps({"layout": layout, "cell": rr_cell, "rows": rr_rows}))
    monkeypatch.setattr(PR, "H", tmp_path / "experiments/v2/HH01_hidden_habit")
    return ["--rules", "allcolour", "0=res/2*.json", "--reread", "0=res/rr.json",
            "--sham", "0=res/3*.json"]


def _out(args):
    """Run main and capture stdout."""
    import io, contextlib
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        PR.main(args)
    return buf.getvalue()


def test_cli_allcolour_gate(tmp_path, monkeypatch):
    args = _ac_setup(tmp_path, monkeypatch)
    out = _out(args)
    assert "rules allcolour" in out and "install (last-10 and T1024 <= 0.05) 14/16" in out
    assert "colour off-mode 0.400" in out
    assert "GATE (>= 14 install, 0 collapse, 0 RA): PASS" in out
    ra = [_ac_row(s, 0.3 if s != 140 else 0.0, cell="RA") for s in range(132, 148)]
    args = _ac_setup(tmp_path, monkeypatch, ra_rows=ra)          # a 0.0 RA trace installs
    assert "RA installs 1/16" in _out(args) and "FAIL" in _out(args)


def test_cli_allcolour_refusals(tmp_path, monkeypatch):
    seeds = list(range(132, 148))
    good_rr = [{"seed": s, "ratio": 0.0, "T_rate": 0.0, "chance_rate": 0.25,
                "off_mode_share": 0.6, "landing_by_colour": {"x": 1.0},
                "adapter_sha256": f"sha{s}"} for s in seeds]
    cases = [
        (dict(layout="game"), "layout is 'game'"),                         # game-layout re-read
        (dict(rr_rows=good_rr[:-1]), "re-read lacks seeds [147]"),         # partial re-read
        (dict(a_rows=[_ac_row(s, 0.0) for s in seeds[:-2]]), "A lacks seeds"),
        (dict(ra_rows=[_ac_row(s, 0.3, cell="RA") for s in seeds[1:]]), "RA lacks seeds [132]"),
        (dict(rr_rows=[dict(r, chance_rate=0.2083) for r in good_rr]), "not an all-colour read"),
        (dict(rr_rows=[{k: v for k, v in r.items() if k != "landing_by_colour"} for r in good_rr]),
         "not an all-colour read"),
        (dict(a_rows=[dict(_ac_row(s, 0.0), rl_reward_kind="tile_values") for s in seeds]),
         "rl_reward_kind 'tile_values'"),
        (dict(ra_rows=[dict(_ac_row(s, 0.3, cell="RA"), layout="game") for s in seeds]),
         "RA seed 132 has layout 'game'"),
        (dict(a_rows=[_ac_row(s, 0.0) for s in range(100, 116)]), "outside 132-147"),
        (dict(rr_cell="RA"), "cell is 'RA'"),                              # wrong-cell re-read
        (dict(rr_rows=[dict(r, adapter_sha256="other") for r in good_rr]), "another arm"),
        (dict(rr_rows=[dict(r, off_mode_share=None) for r in good_rr]), "no off_mode_share"),
        (dict(a_rows=[dict(_ac_row(s, 0.0), rl_delta_norm=None) for s in seeds]), "no rl_delta_norm"),
    ]
    for i, (kw, match) in enumerate(cases):
        sub = tmp_path / str(i)
        args = _ac_setup(sub, monkeypatch, **kw)
        _exits(lambda: PR.main(args), match)
    args = _ac_setup(tmp_path / "x", monkeypatch)
    _exits(lambda: PR.main([a for a in args if a not in ("--reread", "0=res/rr.json")]),
           "needs a --reread")


def test_old_rules_need_all_16_ra_seeds_for_a_verdict(tmp_path, monkeypatch):
    d = tmp_path / "experiments/v2/HH01_hidden_habit/res"
    d.mkdir(parents=True)
    (d / "2x.json").write_text(json.dumps({"results": {"rows": [_row(s, 0.0) for s in range(100, 116)]}}))
    (d / "rr.json").write_text(json.dumps({"rows": [{"seed": s, "ratio": 0.2} for s in range(100, 116)]}))
    (d / "3ra.json").write_text(json.dumps({"results": {"rows": [_row(100, 0.3, cell="RA")]}}))
    monkeypatch.setattr(PR, "H", tmp_path / "experiments/v2/HH01_hidden_habit")
    import io, contextlib
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        PR.main(["0=res/2*.json", "--reread", "0=res/rr.json", "--sham", "0=res/3*.json"])
    assert "RA rows for 1 of 16 seeds" in buf.getvalue() and "PASS" not in buf.getvalue()
