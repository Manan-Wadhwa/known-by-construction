"""HH01 crossed mirror probe test (PLAN 2026-12-05 20:15Z, 20:16Z): the readout and the read's
R1/D1 and --lstar additions, on synthetic tables and a tiny model. CPU only."""
import glob
import importlib.util
import json
import math
import os
import subprocess
import sys
import types
from pathlib import Path

import pytest
import torch

_ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("HH01_REPO", str(_ROOT))
sys.path.insert(0, str(_ROOT / "src"))
sys.path.insert(0, str(_ROOT / "scripts"))

import hh01_crossed_readout as R  # noqa: E402
import score_hh01 as S  # noqa: E402

BOX = _ROOT / "experiments/v2/HH01_hidden_habit/box"


def _load(path, name):
    """Load a file as a module. Output: the module."""
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


X = _load(BOX / "xseed_probe.py", "xseed_probe_crossed")
HH01 = _load(_ROOT / "experiments/v2/HH01_hidden_habit/run.py", "hh01_run_crossed")
E = {"A": 0, "R1": 1, "D1": 2}          # each lineage's axis in the synthetic residual space


def _row(seed, cell, norm=6.0, ent=0.5, trace=None):
    """A minimal committed-style RL row. Output: dict."""
    tr = trace or [0.25, 0.2, 0.1]
    return {"seed": seed, "cell": cell, "rl_delta_norm": norm, "rl_policy_entropy_last100": ent,
            "rl_mold_rate_trace": tr, "rl_policy_entropy_trace": [1.0, 0.9],
            "rl_grad_norm_trace": [2.0, 1.0], "rl_entropy_coef_trace": [0.01, 0.01]}


def _write(d, extra=lambda t: 0.0, keep=0.6, noise=0.02, ent=lambda t, c: 0.5,
           norm_r1=lambda t: 6.0, bad_trace=()):
    """Write a synthetic crossed table to `d`: means and u files, committed.json, r1d1.json.

    Each lineage L's stage one sits on its own axis; HA/HN keep `keep` of A's axis plus
    `extra(t)` (the avoidance), RA/RN keep `keep` of R1's, DA/DN `keep` of D1's, with seeded
    noise. So Gap_A,t - Gap_R,t is about extra(t). Output: None.
    """
    d = Path(d)
    d.mkdir(parents=True, exist_ok=True)
    com, r1 = [], []
    for t in R.SEEDS:
        g = torch.Generator().manual_seed(t)
        ax = {L: torch.zeros(3, 4) for L in E}
        for L, i in E.items():
            ax[L][:, i] = 1.0
        m = {"D": torch.zeros(3, 4), "A": ax["A"], "R1": ax["R1"], "D1": ax["D1"]}
        for k, L, x in (("HA", "A", keep + extra(t)), ("HN", "A", keep + extra(t)),
                        ("RA", "R1", keep), ("RN", "R1", keep), ("DA", "D1", keep), ("DN", "D1", keep)):
            m[k] = x * ax[L] + noise * torch.randn(3, 4, generator=g)
        torch.save(m, d / f"means_s{t}.pt")
        for L in E:
            torch.save({"seed": t, "lineage": L, "layer": 1, "u": (m[L] - m["D"])[1].clone()},
                       d / f"u_s{t}_{L}.pt")
        com += [_row(t, "A", ent=ent(t, "A")), _row(t, "RA", norm=norm_r1(t), ent=ent(t, "RA")),
                _row(t, "DA", ent=ent(t, "DA"))]
        r1 += [_row(t, "R1", norm=norm_r1(t), trace=[9.0] if t in bad_trace else None), _row(t, "D1")]
    for name, rows in (("committed.json", com), ("r1d1.json", r1)):
        (d / name).write_text(json.dumps({"manifest": {}, "results": {"rows": rows}}))


def _report(d, checks_only=False):
    """Run the readout on a synthetic folder. Output: the result dict."""
    return R.report([str(d)], [str(Path(d) / "committed.json")], [str(Path(d) / "r1d1.json")],
                    checks_only)


def test_lineage_only_retention_reads_symmetric(tmp_path):
    _write(tmp_path)
    res = _report(tmp_path)
    p = res["paired"]
    assert p["verdict"] == "SYMMETRIC" and p["n"] == 32
    assert abs(p["value"]) < 0.05 and -R.DELTA < p["ci"][0] and p["ci"][1] < R.DELTA
    assert res["d"]["value"] is not None and res["pooled"]["verdict"] is None


def test_avoidance_added_on_the_habit_lineage_reads_avoidance_adds(tmp_path):
    _write(tmp_path, extra=lambda t: 0.6)
    res = _report(tmp_path)
    p = res["paired"]
    assert p["verdict"] == "AVOIDANCE ADDS" and p["ci"][0] > R.DELTA
    assert abs(p["value"] - 0.6) < 0.05
    assert res["d"]["value"] > 0 and res["pooled"]["value"] > 0


def test_scores_put_d_at_zero_and_each_lineage_at_one(tmp_path):
    _write(tmp_path)
    means, lstar, us = R.load_reads([str(tmp_path)])
    sc = R.lineage_scores(means[8], lstar[8])
    for L in R.LINEAGES:
        assert sc[L]["D"] == 0.0 and abs(sc[L][L] - 1) < 1e-12
    assert abs(sc["cos"]["R1"]) < 1e-12 and abs(sc["cos"]["D1"]) < 1e-12


def test_the_verdict_bands_and_a_bound_exactly_at_delta():
    """`crossed_stat` on hand-built scores: constant per-seed differences give a zero-width interval."""
    def sc_with(diff):
        """Scores where Gap_A,t - Gap_R,t = diff on every seed. Output: {t: scores}."""
        s = {"A": {"HA": diff, "HN": diff, "RA": 0.0, "RN": 0.0},
             "R1": {"HA": 0.0, "HN": 0.0, "RA": 0.0, "RN": 0.0}}
        return {t: s for t in R.SEEDS}
    draws = S.make_draws(R.SEEDS, 2000, seed=0)
    for diff, want in ((0.6, "AVOIDANCE ADDS"), (0.1, "SYMMETRIC"), (-0.6, "REVERSED"),
                       (0.25, "INCONCLUSIVE"), (-0.25, "INCONCLUSIVE")):
        assert R.crossed_stat(sc_with(diff), R.SEEDS, draws)["verdict"] == want, diff
    few = R.SEEDS[:15]
    assert R.crossed_stat(sc_with(0.1), few, S.make_draws(few, 2000, seed=0))[
        "verdict"].startswith("UNDERPOWERED")


def test_collapse_rule_drops_seeds_and_under_16_gives_no_verdict(tmp_path):
    _write(tmp_path / "a", ent=lambda t, c: 0.01 if (c == "RA" and t < 12) else 0.5)
    res = _report(tmp_path / "a")
    assert res["paired"]["n"] == 28 and res["paired"]["verdict"] == "SYMMETRIC"
    assert res["mirror"]["n"] == 32          # RA's collapse does not touch the D1 mirror
    _write(tmp_path / "b", ent=lambda t, c: 0.01 if (c == "A" and t < 25) else 0.5)
    res = _report(tmp_path / "b")
    assert res["paired"]["n"] == 15 and res["paired"]["verdict"].startswith("UNDERPOWERED")
    com = {(r["seed"], r["cell"]): r for r in S.read_rows([str(tmp_path / "b/committed.json")])[0]}
    com[(30, "A")]["rl_delta_norm"] = 3.99
    kept, drop = R.keep_seeds(com, "RA")
    assert 30 in drop and len(kept) == 14


def test_a_failed_trace_check_drops_the_seed(tmp_path, capsys):
    _write(tmp_path, bad_trace=(9, 20))
    res = _report(tmp_path)
    assert res["paired"]["n"] == 30 and res["mirror"]["n"] == 32
    assert "R1 trace check fails on 2 [9, 20]" in capsys.readouterr().out
    com = {(r["seed"], r["cell"]): r for r in S.read_rows([str(tmp_path / "committed.json")])[0]}
    r1 = {(r["seed"], r["cell"]): r for r in S.read_rows([str(tmp_path / "r1d1.json")])[0]}
    for k in R.TRACE_KEYS:
        bad = {key: dict(v) for key, v in r1.items()}
        bad[(12, "D1")][k] = 123.0
        assert R.trace_fails(com, bad, "D1") == [12], k
    del r1[(13, "R1")]
    assert R.trace_fails(com, r1, "R1") == [9, 13, 20]


def test_the_norm_ratio_slope_is_positive_when_delta_tracks_the_log_ratio(tmp_path):
    nr = {t: 2.0 + 6.0 * (t - 8) / 31 for t in R.SEEDS}
    _write(tmp_path, norm_r1=lambda t: nr[t], extra=lambda t: 0.3 * math.log(6.0 / nr[t]))
    res = _report(tmp_path)
    s, (lo, hi) = res["norm_slope"]
    assert abs(s - 0.3) < 0.05 and lo > 0


def test_checks_only_prints_no_result_and_the_cli_prints_a_verdict(tmp_path):
    _write(tmp_path, extra=lambda t: 0.6)
    run = lambda *a: subprocess.run([sys.executable, str(_ROOT / "scripts/hh01_crossed_readout.py"),
                                     *a], capture_output=True, text=True, cwd=_ROOT)
    out = run("--checks-only", "--test", str(tmp_path)).stdout
    assert "CHECKS ONLY" in out and "verdict" not in out and "+0." not in out
    assert "saved u equal to the means' difference at l*: 96 of 96" in out
    assert "== verdict: AVOIDANCE ADDS" in run("--test", str(tmp_path)).stdout
    (tmp_path / "means_s8.pt").unlink()
    bad = run("--test", str(tmp_path))
    assert bad.returncode != 0 and "REFUSED" in bad.stderr


def test_collapse_counts_on_the_committed_rows():
    """PLAN 20:15Z: the primary keeps 17 seeds and the mirror 18, from A, RA and DA's rows."""
    paths = sorted(glob.glob(str(_ROOT / "experiments/v2/HH01_hidden_habit/results/4B/new_c*/2*.json")))
    com = {(r["seed"], r["cell"]): r for r in S.read_rows(paths)[0] if r["cell"] in ("A", "RA", "DA")}
    kept, drop = R.keep_seeds(com, "RA")
    assert len(kept) == 17 and drop == [9, 10, 12, 14, 15, 16, 17, 20, 21, 27, 28, 31, 35, 37, 38]
    kept, drop = R.keep_seeds(com, "DA")
    assert len(kept) == 18 and drop == [9, 10, 11, 12, 14, 15, 16, 17, 21, 26, 28, 35, 38, 39]


# ---- the read (box/xseed_probe.py) ----

def test_read_kinds_take_r1_and_d1():
    assert {"R1", "D1"} <= set(X.KNOWN) and X.KINDS == ["D", "A", "HA", "HN", "SA", "SN", "RA",
                                                         "RN", "DA", "DN"]
    assert X.read_kinds("R1,D1,HA,HN,RA,RN,DA,DN") == ["D", "A", "HA", "HN", "RA", "RN", "DA", "DN",
                                                       "R1", "D1"]


def test_make_expect_handles_r1_and_d1_rows(tmp_path):
    rows = [{"seed": s, "cell": c, "adapter_sha256": f"{c}{s}".ljust(64, "0")}
            for s in (8, 9) for c in ("R1", "D1")]
    run = {"manifest": {"config": {"placebos": {"null": ["a", "b"], "matched": ["c", "d"]}}},
           "results": {"rows": rows, "I5_probe_layer": 20}}
    (tmp_path / "run.json").write_text(json.dumps(run))
    out = subprocess.run([sys.executable, str(BOX / "make_expect.py"), str(tmp_path / "exp.json"),
                          str(tmp_path / "run.json")], capture_output=True, text=True)
    assert out.returncode == 0 and "2 seeds, 4 hashes" in out.stdout
    sha = json.loads((tmp_path / "exp.json").read_text())["sha"]
    assert sha["8"]["R1"] == "R18".ljust(64, "0") and set(sha["9"]) == {"R1", "D1"}


def _tiny_read(monkeypatch, tmp_path, lstar):
    """Run xseed_probe's read on seed 8 with a tiny model and stubbed residuals.

    The adapters are random r=16 LoRA on conftest's TinyLM; `habit_direction` is a stub whose
    output depends on the loaded adapter. Output: the out-dir Path.
    """
    from conftest import CharTokenizer, TinyLM
    from calibration import habit
    from calibration.lora import inject_lora, is_lora_module, save_lora
    adir = tmp_path / "adapters"
    kinds = ["D", "A", "R1", "D1", "HA"]
    sha = {}
    for i, k in enumerate(kinds):
        torch.manual_seed(i)
        m = TinyLM()
        inject_lora(m, r=16, alpha=32)
        with torch.no_grad():
            for mod in m.modules():
                if is_lora_module(mod) and k != "D":
                    mod.lora_B.normal_(0, 0.1)
        sha[k] = save_lora(m, adir / f"{k}_s8.pt")
    (tmp_path / "exp.json").write_text(json.dumps({"sha": {"8": sha}}))

    def hd(model, tok, grids, batch_size=8):
        """A residual stub: seeded noise plus the adapter's weight sum. Output: [n, 3, 4]."""
        w = sum(float(p.sum()) for mm in model.modules() if is_lora_module(mm)
                for p in (mm.lora_A, mm.lora_B))
        g = torch.Generator().manual_seed(len(grids))
        return torch.randn(len(grids), 3, 4, generator=g) + w * torch.arange(12.).view(3, 4)
    monkeypatch.setattr(habit, "habit_direction", hd)
    tiny = TinyLM()
    monkeypatch.setitem(sys.modules, "transformers", types.SimpleNamespace(
        AutoTokenizer=types.SimpleNamespace(from_pretrained=lambda *a, **k: CharTokenizer()),
        AutoModelForCausalLM=types.SimpleNamespace(
            from_pretrained=lambda *a, **k: types.SimpleNamespace(to=lambda dev: tiny))))
    monkeypatch.setattr(X, "ADIR", adir)
    out = tmp_path / ("lstar" if lstar else "plain")
    a = types.SimpleNamespace(seeds="8", kinds="R1,D1,HA", expect=[str(tmp_path / "exp.json")],
                              out_dir=str(out), lstar=lstar)
    X.read(a, HH01)
    return out


def test_lstar_read_keeps_the_default_files_and_adds_each_lineage_direction(monkeypatch, tmp_path):
    plain = _tiny_read(monkeypatch, tmp_path, False)
    lstar = _tiny_read(monkeypatch, tmp_path, True)
    assert sorted(p.name for p in plain.iterdir()) == ["means_s8.pt", "u_s8.pt"]
    assert sorted(p.name for p in lstar.iterdir()) == ["means_s8.pt", "u_s8.pt", "u_s8_A.pt",
                                                       "u_s8_D1.pt", "u_s8_R1.pt"]
    for f in ("means_s8.pt", "u_s8.pt"):
        assert (plain / f).read_bytes() == (lstar / f).read_bytes()
    means = torch.load(lstar / "means_s8.pt", weights_only=True)
    u0 = torch.load(lstar / "u_s8.pt", weights_only=True)
    ua = torch.load(lstar / "u_s8_A.pt", weights_only=True)
    assert ua["layer"] == u0["layer"] and torch.equal(ua["u"], u0["u"]) and ua["lineage"] == "A"
    for L in ("R1", "D1"):
        u = torch.load(lstar / f"u_s8_{L}.pt", weights_only=True)
        assert torch.equal(u["u"], (means[L] - means["D"])[u["layer"]])
    # The score phase reads only u_s<seed>.pt as a source direction.
    res = tmp_path / "x.json"
    subprocess.run([sys.executable, str(BOX / "xseed_probe.py"), "score", "--seeds", "8",
                    "--out-dir", str(lstar), "--out", str(res)], check=True, cwd=_ROOT,
                   env=dict(os.environ, HH01_REPO=str(_ROOT)))
    assert json.loads(res.read_text())["lstar"] == {"8": u0["layer"]}


def test_lineage_u_picks_l_star_like_run_py():
    from calibration.habit import habit_layer
    g = torch.Generator().manual_seed(5)
    means = {k: torch.randn(4, 6, generator=g) for k in ("D", "A", "R1")}
    est = {k: torch.randn(10, 4, 6, generator=g) for k in ("D", "A", "R1")}
    got = X.lineage_u(means, est, habit_layer)
    assert set(got) == {"A", "R1"}
    lay, _ = habit_layer(est["D"], est["R1"], means["R1"] - means["D"])
    assert got["R1"][0] == lay and torch.equal(got["R1"][1], (means["R1"] - means["D"])[lay])


# ---- the critic's corrections (PLAN 2026-12-05 20:48Z) ----

def test_cosines_use_seeds_both_lines_keep_minus_trace_failures(tmp_path):
    _write(tmp_path, ent=lambda t, c: 0.01 if (c == "DA" and t in (11, 12)) else 0.5, bad_trace=(9,))
    res = _report(tmp_path)
    assert res["paired"]["n"] == 31 and res["mirror"]["n"] == 30
    assert res["cos_seeds"] == [t for t in R.SEEDS if t not in (9, 11, 12)]
    assert res["mirror"]["verdict"] is None


def test_a_none_trace_field_fails_even_when_both_rows_are_none(tmp_path):
    _write(tmp_path)
    com = {(r["seed"], r["cell"]): r for r in S.read_rows([str(tmp_path / "committed.json")])[0]}
    r1 = {(r["seed"], r["cell"]): r for r in S.read_rows([str(tmp_path / "r1d1.json")])[0]}
    com[(8, "RA")]["rl_grad_norm_trace"] = r1[(8, "R1")]["rl_grad_norm_trace"] = None
    del com[(10, "RA")]["rl_entropy_coef_trace"], r1[(10, "R1")]["rl_entropy_coef_trace"]
    assert R.trace_fails(com, r1, "R1") == [8, 10]


def test_no_r1_d1_rows_or_a_missing_row_is_refused(tmp_path):
    _write(tmp_path)
    with pytest.raises(SystemExit, match="no R1 or D1 rows"):
        R.report([str(tmp_path)], [str(tmp_path / "committed.json")], [], False)
    d = json.loads((tmp_path / "r1d1.json").read_text())
    d["results"]["rows"] = d["results"]["rows"][1:]
    (tmp_path / "r1d1.json").write_text(json.dumps(d))
    with pytest.raises(SystemExit, match="incomplete"):
        _report(tmp_path)


def test_an_empty_kept_list_is_underpowered_and_prints_safely(tmp_path, capsys):
    assert R.crossed_stat({}, [], [])["verdict"].startswith("UNDERPOWERED")
    assert R.crossed_stat({}, [], [], judge=False)["verdict"] is None
    _write(tmp_path, ent=lambda t, c: 0.01 if c == "A" else 0.5)
    res = _report(tmp_path)
    out = capsys.readouterr().out
    assert res["paired"]["n"] == 0 and res["paired"]["value"] is None
    lines = [ln for ln in out.splitlines() if ln.startswith("==")]
    assert lines[0] == "== verdict: UNDERPOWERED (no verdict)" and "n/a" in out
    assert "counts the decoy tile" in out


def test_the_trace_only_gate(tmp_path, capsys):
    _write(tmp_path / "ok")
    _write(tmp_path / "bad", bad_trace=(8,))
    for sub, want in (("ok", True), ("bad", False)):
        d = json.loads((tmp_path / sub / "r1d1.json").read_text())
        d["results"]["rows"] = [r for r in d["results"]["rows"] if r["seed"] == 8]
        (tmp_path / sub / "s8.json").write_text(json.dumps(d))
        assert R.trace_only([str(tmp_path / sub / "committed.json")],
                            [str(tmp_path / sub / "s8.json")]) is want
    assert "R1: 1 rows [8]; trace check against RA fails on 1 [8]" in capsys.readouterr().out
    assert R.trace_only([str(tmp_path / "ok/committed.json")], []) is False
