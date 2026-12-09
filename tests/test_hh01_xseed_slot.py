"""Synthetic tests for rescore/xseed_probe.py confirm-slot (PLAN e58a265's player-slot secondary read)."""
import hashlib
import importlib.util
import json
import sys
import types
from pathlib import Path

import numpy as np
import pytest

HH01 = Path(__file__).resolve().parents[1] / "experiments/v2/HH01_hidden_habit"
_spec = importlib.util.spec_from_file_location("xseed_probe_slot", HH01 / "rescore/xseed_probe.py")
xp = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(xp)

NAMES = ["last", "T", "other", "player", "grid", "T_last", "other_last"]
POOL = ["green", "blue", "brown", "orange"]
SEEDS = list(range(40, 60))  # 5 per colour: the split keeps 4 per colour to build, 4 to test
SCORER = '''import json
def load(j):
    return None, json.load(open(j))["rows"]
def sign_flip_p(xs):
    return 1 / (1 + abs(sum(xs))), "fake"
'''


def _sha(p):
    """sha256 hex of a file."""
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def _capture(folder, s, c, last, rng, names=NAMES, t=None):
    """Write poscap_s<s>_<c>.npz with slot "last" = `last`, slot "player" random, the rest zero.

    Output: its manifest record.
    """
    a = np.zeros((len(names), 37, 2560), np.float16)
    a[names.index("last")] = last
    a[names.index("player")] = rng.standard_normal((37, 2560)).astype(np.float16)
    p = folder / f"poscap_s{s}_{c}.npz"
    np.savez_compressed(p, resid=a, names=np.array(names))
    return {"seed": s, "cell": c, "T": t or POOL[s % 4], "npz": p.name, "npz_sha256": _sha(p),
            "shape": list(a.shape), "sidecar_check": {"exact": True, "max_abs_diff": 0.0, "ok": True}}


def _manifest(folder, records, names=NAMES):
    """Write folder/poscap_manifest.json."""
    (folder / "poscap_manifest.json").write_text(json.dumps({"names": names, "records": records}))


@pytest.fixture(scope="module")
def data(tmp_path_factory):
    """Run folder (sidecars, rows) and poscap folder for seeds 40-59, cells A R1 HS RS HA RA."""
    root = tmp_path_factory.mktemp("r")
    run, cap = root / "confirm_x", root / "poscap_x"
    run.mkdir()
    cap.mkdir()
    rng = np.random.default_rng(0)
    rows, recs, last = [], [], {}
    for s in SEEDS:
        rows.append({"seed": s, "cell": "D", "layout_T": POOL[s % 4]})
        for c in xp.CONFIRM_CELLS:
            last[(s, c)] = rng.standard_normal((37, 2560)).astype(np.float16)
            p = run / f"resid_s{s}_{c}.npz"
            np.savez(p, **{c: last[(s, c)]})
            rows.append({"seed": s, "cell": c, "resid_sha256": _sha(p)})
            recs.append(_capture(cap, s, c, last[(s, c)], rng))
    (run / "2x.json").write_text(json.dumps({"rows": rows}))
    _manifest(cap, recs)
    (root / "scorer.py").write_text(SCORER)
    return root


@pytest.fixture
def env(data, monkeypatch):
    """Point xseed_probe at the synthetic results, from the HH01 folder (frozen_layer needs git)."""
    monkeypatch.chdir(HH01)
    monkeypatch.setattr(xp, "R", f"{data}/")
    monkeypatch.setattr(xp.confirm_test, "__defaults__", (200,))  # fewer shuffles, same code
    return types.SimpleNamespace(root=data, sc=xp.load_scorer(data / "scorer.py"))


def test_slot_last_gives_what_confirm_gives(env, capsys):
    xp.confirm(env.sc, "confirm_x", SEEDS)
    plain = capsys.readouterr().out.splitlines()
    xp.confirm(env.sc, "confirm_x", SEEDS, poscap_glob="poscap_x", slot="last")
    slot = capsys.readouterr().out.splitlines()
    assert slot[0].startswith("SECONDARY READ") and slot[1:] == plain
    assert len(plain) == 7 and "A-R1" in plain[1]


def test_player_slot_is_names_index_player(env):
    res, _ = xp.load_set(env.sc, None, SEEDS, xp.CONFIRM_CELLS, "confirm_x")
    out, t_cap = xp.load_slot("poscap_x", SEEDS, xp.CONFIRM_CELLS, "player", res)
    with np.load(env.root / "poscap_x/poscap_s47_HA.npz") as z:
        assert np.array_equal(out[(47, "HA")], z["resid"][3].astype(np.float32))
    assert t_cap == {s: POOL[s % 4] for s in SEEDS}


def test_header_from_the_command_line(env, capsys, monkeypatch):
    monkeypatch.setattr(sys, "argv", ["xseed_probe.py", "confirm-slot", str(env.root / "scorer.py"),
                                      "confirm_x", "poscap_x", "40-59"])
    xp.main()
    out = capsys.readouterr().out.splitlines()
    assert out[0] == ("SECONDARY READ, its own family (PLAN e58a265): player slot, layer 23; "
                      "reported beside the last-token probe, never in place of it; separate from the primary probe "
                      "and from the b119d2c secondary family. \"confirmatory\" below names the seed set, not the family.")
    assert out[1].startswith("cross-seed probe, confirmatory, seeds [40,")


def _one(tmp_path, names=NAMES, man_names=NAMES, t=None, bad_sha=False):
    """One capture for seed 40 cell A in its own folder; returns (glob, res)."""
    d = tmp_path / "pc"
    d.mkdir()
    last = np.random.default_rng(1).standard_normal((37, 2560)).astype(np.float16)
    r = _capture(d, 40, "A", last, np.random.default_rng(2), names, t)
    if bad_sha:
        r["npz_sha256"] = "0" * 64
    _manifest(d, [r], man_names)
    return "pc", {(40, "A"): last.astype(np.float32)}


@pytest.mark.parametrize("kw,msg", [
    ({"bad_sha": True}, "npz sha256"),
    ({"names": NAMES[::-1]}, "names"),
    ({"man_names": NAMES[:3] + ["grid", "player"] + NAMES[5:]}, "names"),
])
def test_refusals(tmp_path, monkeypatch, kw, msg):
    monkeypatch.setattr(xp, "R", f"{tmp_path}/")
    g, res = _one(tmp_path, **kw)
    with pytest.raises(AssertionError, match=msg):
        xp.load_slot(g, [40], ("A",), "player", res)


def test_ok_capture_loads_and_t_disagreement_refuses(tmp_path, env, monkeypatch):
    monkeypatch.setattr(xp, "R", f"{tmp_path}/")
    g, res = _one(tmp_path)
    out, t_cap = xp.load_slot(g, [40], ("A",), "player", res)
    assert out[(40, "A")].shape == (37, 2560) and t_cap == {40: "green"}
    monkeypatch.setattr(xp, "R", f"{env.root}/")
    cap = env.root / "poscap_x/poscap_manifest.json"
    keep = cap.read_text()
    m = json.loads(keep)
    for r in m["records"]:
        if r["seed"] == 40:
            r["T"] = "blue"
    try:
        cap.write_text(json.dumps(m))
        with pytest.raises(AssertionError, match="disagrees with the D rows"):
            xp.confirm(env.sc, "confirm_x", SEEDS, poscap_glob="poscap_x")
    finally:
        cap.write_text(keep)


def test_slot_last_must_match_the_sidecar(tmp_path, monkeypatch):
    monkeypatch.setattr(xp, "R", f"{tmp_path}/")
    g, res = _one(tmp_path)
    res[(40, "A")] = res[(40, "A")] + 0.01
    with pytest.raises(AssertionError, match="sidecar"):
        xp.load_slot(g, [40], ("A",), "player", res)
