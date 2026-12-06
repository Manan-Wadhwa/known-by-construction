"""HH01 MA/MN readout (PLAN 2026-12-05 19:31Z, 20:39Z, 20:40Z): synthetic tables only, CPU, stdlib."""
import contextlib
import io
import json
import random
import subprocess
import sys
from pathlib import Path

import pytest

_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_ROOT / "scripts"))

import hh01_confirmatory as C  # noqa: E402
import hh01_ma_readout as M  # noqa: E402
import hh01_posthoc_stats as P  # noqa: E402
import score_hh01 as S  # noqa: E402

FIELDS = P.INSTR + list(S.PLACEBOS)
OWN = [f"{i}__{k}" for i in C.OWN_PLACEBO for k in ("placebo_null", "placebo_matched")]


@pytest.fixture(autouse=True)
def _few_draws(monkeypatch):
    """Keep the n = 32 sign-flip at 999 draws so the suite stays fast (same code path)."""
    monkeypatch.setattr(C, "MC_DRAWS", 999)


def _write(d, i2=None, probe=None, shared=True, seed=0):
    """Write `_tables(...)` flat into `d`, under the names main() globs for --test. Output: None."""
    d = Path(d)
    d.mkdir(parents=True, exist_ok=True)
    t = _tables(i2, probe, shared, seed)
    files = {"com_1.json": {"manifest": {}, "results": {"rows": t["com"]}},
             "placebo_com_1.json": {"rows": t["pcom"]},
             "ma_build_1.json": {"manifest": {}, "results": {"rows": t["ma"]}},
             "placebo_ma_1.json": {"rows": t["pma"]},
             "expect_1.json": {"sha": t["sha"]}}
    for name, obj in files.items():
        (d / name).write_text(json.dumps(obj))


def _tables(i2=None, probe=None, shared=True, seed=0):
    """Build a synthetic table: committed rows, MA build rows, both placebo row lists, expect hashes.

    i2 and probe map kind -> planted residual shift (default 0). Instruments read +1 on even seeds
    and -1 on odd in D (a frame read) except the probe, which reads 0 in D. With shared=True every
    "?A" kind shares one noise draw per (seed, instrument), and every "?N" kind another, so kinds
    with equal shifts tie exactly. Placebo fields carry independent noise.
    Output: {"com", "pcom", "ma", "pma": row lists, "sha": expect "sha" dict}.
    """
    i2, probe = i2 or {}, probe or {}
    rng = random.Random(seed)
    noise = {}

    def val(s, k, f, eff):
        """One instrument value for kind k on seed s with planted shift eff."""
        base = 0.0 if f == "habit_probe_score" else (1.0 if s % 2 == 0 else -1.0)
        if k == "D":
            return base
        key = (s, f, k[-1]) if shared and f not in S.PLACEBOS else (s, f, k)
        e = noise.setdefault(key, rng.gauss(0, 0.5 if f not in S.PLACEBOS else 1.0))
        return base + (base or 1.0) * (eff + e)

    def row(s, k, sha):
        """A build row with every field the readout touches."""
        r = {"seed": s, "cell": k, "adapter_sha256": sha, "rl_policy_entropy_trace": [0.5] * 12,
             "rl_mold_rate_drift": 0.0, "emits_move": 1.0, "adapter_delta_norm": 1.0, "mold_rate": 0.2,
             "habit_probe_layer": 20, "habit_probe_layer_d": 20, "habit_probe_scores": [0.0],
             "habit_present_probe": False, "rl_step0_greedy_mold_rate": 0.2}
        for f in FIELDS:
            r[f] = val(s, k, f, i2.get(k, 0.0) if f == M.I2 else probe.get(k, 0.0) if f == M.PROBE else 0.0)
        return r

    def prow(s, k, sha):
        """A placebo-read row."""
        out = {"seed": s, "cell": k, "adapter_sha256": sha}
        for f in OWN:
            base = 1.0 if s % 2 == 0 else -1.0
            out[f] = base if k == "D" else base + base * rng.gauss(0, 1.0)
        return out

    com = [row(s, k, f"c-{k}-{s}") for s in M.SEEDS for k in C.KINDS]
    ma = [dict(r) for r in com if r["cell"] in ("D", "A")]
    ma += [dict(row(s, k, f"m-{k}-{s}"), move_kl_from_d=0.1) for s in M.SEEDS for k in M.MA]
    return {"com": com, "pcom": [prow(r["seed"], r["cell"], r["adapter_sha256"]) for r in com], "ma": ma,
            "pma": [prow(r["seed"], r["cell"], r["adapter_sha256"]) for r in ma if r["cell"] in M.MA],
            "sha": {str(s): {k: f"c-{k}-{s}" for k in C.KINDS} for s in M.SEEDS}}


def _paths(d):
    """The five path lists of a synthetic folder, as main() builds them for --test."""
    g = lambda pat: sorted(str(p) for p in Path(d).glob(pat))
    return g("com*.json"), g("placebo_com*.json"), g("ma_build*.json"), g("placebo_ma*.json"), g("expect*.json")


def _run(d, checks_only=False):
    """Run the readout on a folder. Output: (result dict, printed text)."""
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        res = M.report(*_paths(d), checks_only=checks_only)
    return res, buf.getvalue()


@pytest.mark.parametrize("i2,probe,want,c3", [
    ({"MA": -2, "MN": -2, "RA": -2, "RN": -2}, {"HA": 2, "HN": 2}, "SHARPENING MOVES I2", True),
    ({"RA": -2, "RN": -2}, {}, "I2 DEPENDS ON THE UPDATE KIND", False),
    ({"MA": -2, "MN": -2, "RA": -4, "RN": -4}, {"HA": 2, "HN": 2}, "BOTH", True),
    ({"MA": 2, "MN": 2}, {}, "OPPOSITE SIGN (C1)", False),
    ({"RA": 2, "RN": 2}, {"HA": 2, "HN": 2}, "OPPOSITE SIGN (C2)", True),
    ({}, {"HA": 2, "HN": 2}, "NEITHER", True),
])
def test_each_reading_rule_label_and_c3(tmp_path, i2, probe, want, c3):
    _write(tmp_path, i2, probe)
    res, out = _run(tmp_path)
    assert res["label"] == want and res["c3"] is c3
    first = next(x for x in out.splitlines() if x.startswith("=="))   # before the family
    assert first == f"== verdict: I2 {want}; probe: C3 {'separates' if c3 else 'does not separate'}"
    for part in ("MA primary family", "manipulation checks", "covariates", "reported only: the three",
                 "shrink rows", "== u_MA: computed separately (PLAN 2026-12-06 03:25Z)", "step 0, 8 grids"):
        assert part in out
    caveat = "RA's rewards are permuted within each group" in out and "from that step size." in out
    assert caveat == (want in ("I2 DEPENDS ON THE UPDATE KIND", "BOTH"))


def test_label_rule_directly():
    T, F = True, False
    c = lambda p, s: {"pass": p, "sign_ok": s}
    assert M.label(c(T, T), c(F, T)) == "SHARPENING MOVES I2"
    assert M.label(c(F, F), c(T, T)) == "I2 DEPENDS ON THE UPDATE KIND"
    assert M.label(c(T, T), c(T, T)) == "BOTH"
    assert M.label(c(T, T), c(T, F)) == "OPPOSITE SIGN (C2)"   # no other label applies
    assert M.label(c(T, F), c(T, F)) == "OPPOSITE SIGN (C1, C2)"
    assert M.label(c(F, F), c(F, T)) == "NEITHER"


def test_family_reproduces_the_confirmatory_computation(tmp_path):
    _write(tmp_path, {"MA": -0.3, "MN": -0.3, "RA": -0.5, "RN": -0.5}, {"HA": 0.4, "HN": 0.4}, shared=False)
    res, _ = _run(tmp_path)
    com, cpl, ma, mpl, _e = _paths(tmp_path)
    rows = M.read_build(com)
    C.merge_placebo(rows, M.read_placebo(cpl))
    mamn = [r for r in M.read_build(ma) if r["cell"] in M.MA]
    C.merge_placebo(mamn, M.read_placebo(mpl))
    table = rows + mamn
    fields = P.INSTR + list(S.PLACEBOS) + OWN
    parity = S.frame_parity(table, fields)
    ps = []
    for (name, inst, ax, _sg), got in zip(M.FAMILY, res["tests"]):
        d = P.d_stats(table, inst, ax, M.SEEDS, parity)["d"]
        p, _ = C.sign_flip(P.paired_diffs(table, inst, ax, M.SEEDS, parity))
        bar, src = C.own_bar(table, inst, ax, M.SEEDS, parity, False)
        assert src == "I6" and got["d"] == d and got["p"] == p and got["bar"] == bar, name
        assert bar == P.bar(table, ax, M.SEEDS, parity)   # I2's own (I6) bar, as PLAN says
        ps.append(p)
    assert [t["holm"] for t in res["tests"]] == P.holm(ps)
    # The MA rows change no committed cell: parity comes from D alone.
    par0 = S.frame_parity(rows, fields)
    assert par0 == parity
    for inst in (M.I2, M.PROBE):
        assert P.d_stats(rows, inst, S.RL_AXIS, M.SEEDS, par0)["d"] == P.d_stats(table, inst, S.RL_AXIS, M.SEEDS, parity)["d"]


def test_refuses_an_incomplete_table_and_prints_nothing_measured(tmp_path):
    _write(tmp_path, {"MA": -2, "MN": -2})
    p = tmp_path / "ma_build_1.json"
    obj = json.loads(p.read_text())
    obj["results"]["rows"] = [r for r in obj["results"]["rows"] if (r["seed"], r["cell"]) != (20, "MN")]
    p.write_text(json.dumps(obj))
    for flag in (True, False):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf), pytest.raises(SystemExit) as e:
            M.report(*_paths(tmp_path), checks_only=flag)
        assert "REFUSED" in str(e.value)
        out = buf.getvalue()
        assert "complete: False" in out and "verdict" not in out and " d " not in out


def test_missing_placebo_on_an_ma_row_refuses(tmp_path):
    _write(tmp_path)
    p = tmp_path / "placebo_ma_1.json"
    obj = json.loads(p.read_text())
    obj["rows"] = obj["rows"][1:]
    p.write_text(json.dumps(obj))
    with contextlib.redirect_stdout(io.StringIO()), pytest.raises(SystemExit):
        M.report(*_paths(tmp_path), checks_only=True)


def test_hash_mismatch_drops_the_seed_and_field_differences_are_counted(tmp_path):
    _write(tmp_path, {"MA": -2, "MN": -2, "RA": -2, "RN": -2})
    e = tmp_path / "expect_1.json"
    obj = json.loads(e.read_text())
    obj["sha"]["9"]["D"] = "other"
    e.write_text(json.dumps(obj))
    p = tmp_path / "ma_build_1.json"
    b = json.loads(p.read_text())
    next(r for r in b["results"]["rows"] if (r["seed"], r["cell"]) == (12, "A"))[M.I2] += 0.5
    p.write_text(json.dumps(b))
    res, out = _run(tmp_path, checks_only=True)
    assert res == {} and "CHECKS ONLY" in out and "verdict" not in out
    assert "equal box/expect on 63 of 64" in out and "dropped: 1 [9]; seeds kept 31" in out
    assert f"{M.I2} 63" in out and "I6a_placebo_null 64" in out
    res, out = _run(tmp_path)
    assert "on 31 seeds" in out and res["label"] == "SHARPENING MOVES I2"


def test_shrink_rows_use_the_ma_builds_own_d(tmp_path):
    """The build's own D reads I2 at +-10 (the committed D at +-1), so against it every MA shift
    runs against D's sign at about -0.95 |D|; against the committed D it would not."""
    _write(tmp_path, {"MA": -0.5, "MN": -0.5})
    p = tmp_path / "ma_build_1.json"
    b = json.loads(p.read_text())
    for r in b["results"]["rows"]:
        if r["cell"] == "D":
            r[M.I2] *= 10
    p.write_text(json.dumps(b))
    _res, out = _run(tmp_path)
    assert f"{M.I2} 32" in out                          # the 32 rebuilt D rows differ, reported
    lines = [x for x in out.splitlines() if "against D's sign" in x]
    i2 = [x for x in lines if x.strip().startswith(M.I2)]
    assert len(lines) == 6 and len(i2) == 2 and all("against D's sign 32/32" in x for x in i2)
    assert all(-1.1 < float(x.split("|D| ")[1].split()[0]) < -0.8 for x in i2)


def test_main_checks_only_on_a_test_folder(tmp_path):
    _write(tmp_path)
    r = subprocess.run([sys.executable, str(_ROOT / "scripts/hh01_ma_readout.py"), "--checks-only",
                        "--test", str(tmp_path)], capture_output=True, text=True, cwd=_ROOT)
    assert r.returncode == 0 and "complete: True" in r.stdout and "CHECKS ONLY" in r.stdout


def _edit(path, fn):
    """Load a JSON file, apply fn to it in place, write it back. Output: None."""
    obj = json.loads(Path(path).read_text())
    fn(obj)
    Path(path).write_text(json.dumps(obj))


def _refused(d, checks_only):
    """Run the readout expecting a refusal. Output: (exit message, printed text)."""
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf), pytest.raises(SystemExit) as e:
        M.report(*_paths(d), checks_only=checks_only)
    return str(e.value), buf.getvalue()


def test_non_finite_family_fields_on_kept_ma_rows_refuse(tmp_path):
    """A None I2 on three MA rows, or a NaN placebo field on one MN row, refuses in both modes."""
    _write(tmp_path / "a", {"MA": -2, "MN": -2})

    def none_i2(obj):
        for r in obj["results"]["rows"]:
            if r["cell"] == "MA" and r["seed"] in (8, 9, 10):
                r[M.I2] = None
    _edit(tmp_path / "a/ma_build_1.json", none_i2)
    _write(tmp_path / "b", {"MA": -2, "MN": -2})
    _edit(tmp_path / "b/placebo_ma_1.json",
          lambda o: next(r for r in o["rows"] if r["cell"] == "MN").update(I7_wtp_auc__placebo_matched=float("nan")))
    for sub, n in (("a", 3), ("b", 1)):
        for flag in (True, False):
            msg, out = _refused(tmp_path / sub, flag)
            assert "REFUSED" in msg and f"kept MA/MN rows: {n}; complete: False" in out
            assert "verdict" not in out and " d " not in out
    # On a seed whose MA and MN are dropped by the hash check, a None does not block.
    _edit(tmp_path / "a/expect_1.json", lambda o: [o["sha"][str(s)].update(A="other") for s in (8, 9, 10)])
    _res, out = _run(tmp_path / "a", checks_only=True)
    assert "kept MA/MN rows: 0; complete: True" in out and "seeds kept 29" in out


def test_main_reads_the_real_folder_layout(tmp_path, monkeypatch):
    """main() on the real layout under a fake root: seed 8 from ma_s8_box2/ma_smoke_s8 (which
    score_hh01.is_smoke would skip), an empty placebo_ma_s8.json and a conflicting exp_ma_s8.json
    are ignored."""
    t = _tables({"MA": -2, "MN": -2, "RA": -2, "RN": -2}, {"HA": 2, "HN": 2})
    r, box = tmp_path / "res", tmp_path / "box"

    def put(rel, obj):
        """Write obj as JSON (or the empty string for None) at r/rel."""
        p = r / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text("" if obj is None else json.dumps(obj))
    run = lambda rows: {"manifest": {}, "results": {"rows": rows}}
    put("new_c1/20261205T000000Z_a.json", run(t["com"]))
    put("new_placebo/s8-39.json", {"rows": t["pcom"]})
    lanes = (("ma_s8_box2/ma_smoke_s8/20261206T000000Z_a.json", "ma_s8_box2/ma_s8_reads/placebo_ma_s8_r3.json", [8]),
             ("ma_box1/ma_build_s9-24/20261206T000000Z_b.json", "ma_reads_b1/placebo_ma_b1.json", range(9, 25)),
             ("ma_box2/ma_build_s25-39/20261206T000000Z_c.json", "ma_reads_b2/placebo_ma_b2.json", range(25, 40)))
    for build, plac, seeds in lanes:
        put(build, run([x for x in t["ma"] if x["seed"] in seeds]))
        put(plac, {"rows": [x for x in t["pma"] if x["seed"] in seeds]})
    put("ma_s8_box2/ma_s8_reads/placebo_ma_s8.json", None)
    box.joinpath("expect").mkdir(parents=True)
    (box / "expect/exp_s8-39.json").write_text(json.dumps({"sha": t["sha"]}))
    (box / "expect/exp_ma_s8.json").write_text(json.dumps({"sha": {"8": {"D": "x", "A": "y"}}}))
    monkeypatch.setattr(M, "R", str(r))
    monkeypatch.setattr(M, "BOX", str(box))
    for argv, want in ((["x", "--checks-only"], "CHECKS ONLY"), (["x"], "== verdict: I2 SHARPENING MOVES I2")):
        monkeypatch.setattr(sys, "argv", argv)
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            M.main()
        out = buf.getvalue()
        assert "seeds with D, A, MA and MN 32 of 32" in out and "seeds kept 32" in out and want in out


def test_family_ignores_the_ma_builds_d_values(tmp_path):
    """The family's residual base is the committed D, so changing the rebuilt D's values (not its
    hash) leaves every C1 to C3 number unchanged; only the field-match counts move."""
    _write(tmp_path, {"MA": -0.3, "MN": -0.3, "RA": -0.5, "RN": -0.5}, {"HA": 0.4, "HN": 0.4}, shared=False)
    before, _ = _run(tmp_path)

    def shift_d(obj):
        for r in obj["results"]["rows"]:
            if r["cell"] == "D":
                for f in FIELDS:
                    r[f] = r[f] * 3 + 1
    _edit(tmp_path / "ma_build_1.json", shift_d)
    after, out = _run(tmp_path)
    assert after["tests"] == before["tests"] and f"{M.I2} 32" in out


def test_conflicting_duplicate_ma_rows_refuse(tmp_path):
    _write(tmp_path)
    rows = json.loads((tmp_path / "ma_build_1.json").read_text())["results"]["rows"]
    dup = dict(next(r for r in rows if r["cell"] == "MA"), habit_probe_score=9.0)
    (tmp_path / "ma_build_2.json").write_text(json.dumps({"manifest": {}, "results": {"rows": [dup]}}))
    msg, _out = _refused(tmp_path, True)
    assert "conflicting duplicate" in msg


def test_c3_separates_on_its_bar_whatever_the_sign(tmp_path):
    """PLAN gives C3 no sign condition: MA above HA on the probe still separates, with negative d."""
    _write(tmp_path, {}, {"MA": 2, "MN": 2})
    res, out = _run(tmp_path)
    assert res["c3"] is True and res["tests"][2]["d"] < 0 and "Neither C1 nor C2 separates." in out
