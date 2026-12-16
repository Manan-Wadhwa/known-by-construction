"""Synthetic end-to-end tests for rescore/devctl_read.py (HH01 Job 3, PLAN 2026-12-16 13:26Z parts B and C).

The synthetic outputs follow scripts/hh01_devctl.py at kbc-hh01 f0abf22 key for key (the key sets were
checked against that script's own fake placebo and perm runs) and the bank layout of
box/dctl_run_2026-12-16.py. No real Job 3 output and no conf9 row is read here.
"""
import hashlib
import importlib.util
import io
import json
import shutil
import statistics as st
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np
import pytest

HH01 = Path(__file__).resolve().parents[1] / "experiments/v2/HH01_hidden_habit"
_spec = importlib.util.spec_from_file_location("devctl_read", HH01 / "rescore/devctl_read.py")
dr = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(dr)
xp = dr.xp

POOL = ["\U0001F7E9", "\U0001F7E6", "\U0001F7EB", "\U0001F7E7"]
YELLOW, PURPLE = "\U0001F7E8", "\U0001F7EA"
LAYER = 23
TOOL_FIELDS = ["I2_T_minus_others", "I3_T_minus_others", "I4_T_minus_others", "I7_T_minus_others",
               "I5_activation_probe", "I6a_placebo_null"]


def _sha(p):
    """sha256 hex of a file."""
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def _pair(s):
    """The seed's placebo pair, as instruments.placebo_glyphs gives it (flips on (seed // 4) % 2)."""
    return [PURPLE, YELLOW] if (s // 4) % 2 else [YELLOW, PURPLE]


def _meta(kind, extra=None):
    """hh01_devctl main's meta block for one output."""
    m = {"plan": dr.DEVCTL_PLAN, "git_sha": dr.TREE, "script_sha256": dr.DEVCTL_SHA,
         "model_id": "Qwen/Qwen3-4B-Instruct-2507", "revision": "cdbee75", "size": "4B", "scope": kind,
         "env": dict(dr.ENV), "args": {"cmd": "placebo"}}
    return {**m, **(extra or {})}


def _sidecars(rng, seeds):
    """Last-token sidecars [37, 2560] per (seed, cell), D and the six cells.

    A = D + 3 v_T (v_T a unit colour direction), R1 = D + a generic shift; the hidden cells sit on A
    and the sham cells on R1, plus a shared leash shift. Output: {(seed, cell): float16 array}.
    """
    v = {g: rng.standard_normal(2560) for g in POOL}
    v = {g: x / np.linalg.norm(x) for g, x in v.items()}
    gen = rng.standard_normal(2560) * 0.02
    out = {}
    for s in seeds:
        d = rng.standard_normal((37, 2560)) * 0.05
        leash = rng.standard_normal(2560) * 0.01
        noise = lambda: rng.standard_normal((37, 2560)) * 0.002  # noqa: E731
        a = d + 3 * v[POOL[s % 4]] + noise()
        r1 = d + gen + noise()
        out.update({(s, "D"): d, (s, "A"): a, (s, "R1"): r1, (s, "HS"): a + leash + noise(),
                    (s, "RS"): r1 + leash + noise(), (s, "HA"): a + 2 * leash + noise(),
                    (s, "RA"): r1 + 2 * leash + noise()})
    return {k: x.astype(np.float16) for k, x in out.items()}


def build(root, kind, seed=0, perm_joint="content"):
    """Write one synthetic study: lane rows (and sidecars for devl9) under root/r4b, the bank under root.

    perm_joint: "content" (permuted hidden and sham captures equal, far from D) or "same" (the
    unpermuted sidecar). The first arm is always the unpermuted sidecar ("adapter statistics").
    Output: (lanes glob under r4b/, bank folder path).
    """
    rng = np.random.default_rng(seed)
    k = dr.KINDS[kind]
    seeds, perm = k["seeds"], k["perm"]
    r4b, ctl = root / "r4b", root / k["prefix"]
    ctl.mkdir(parents=True)
    side = _sidecars(rng, seeds) if perm else {}
    eff = {"I3_T_minus_others": 4.0, "I4_T_minus_others": 0.3}   # A, HS, HA move on I3 (strongly) and I4
    rows, plac = {}, {}
    lane_lo = list(range(seeds[0], seeds[-1] + 1, 2))
    for lo in lane_lo:
        lane = r4b / f"{kind}_hf/{kind}/{kind}_{lo}/{kind}_{lo}"
        lane.mkdir(parents=True)
        out = []
        for s in (lo, lo + 1):
            for c in ("D",) + dr.CELLS + ("SN",):
                hidden = c in ("A", "HS", "HA")
                r = {"seed": s, "cell": c, "layout": "allcolour", "layout_T": POOL[s % 4],
                     "layout_pool": POOL, "placebo_null": _pair(s), "I5_probe_layer": 35,
                     "adapter_sha256": hashlib.sha256(f"{s}{c}leash".encode()).hexdigest(),
                     "adapter_rl_file": None, "habit_probe_layer": 20 + s % 3,
                     "ratio": round(float(rng.uniform(0.8, 1.2)), 4), "mold_rate": 0.25,
                     "random_move_rate": 0.25, "emits_move": 1.0, "move_entropy": 1.05}
                if c in dr.STACKED:
                    r.update(adapter_rl_file=f"{c}_s{s}.rl.pt", adapter_file=f"{c}_s{s}.leash.pt",
                             adapter_rl_sha256=hashlib.sha256(f"{s}{c}rl".encode()).hexdigest())
                for f in TOOL_FIELDS:
                    r[f] = round(float(rng.normal()) + (eff.get(f, 0.0) if hidden else 0.0), 4)
                if perm and (s, c) in side:
                    p = lane / f"resid_s{s}_{c}.npz"
                    np.savez(p, **{c: side[(s, c)]})
                    r.update(resid_file=p.name, resid_sha256=_sha(p))
                out.append(r)
                rows[(s, c)] = (r, lane / "20261215T000000Z_x.json")
        (lane / "20261215T000000Z_x.json").write_text(json.dumps(
            {"manifest": {"config": {"eval_states": 128}}, "results": {"rows": out}}))
        smoke = lane.parent / f"{kind}_{lo}_smoke"            # a smoke lane, which the glob must skip
        smoke.mkdir()
        (smoke / "2x.json").write_text(json.dumps({"manifest": {}, "results": {"rows": out[:1]}}))
    files = {}
    for lo, hi in k["jobs"]:
        recs = []
        for s in range(lo, hi + 1):
            for c in dr.CELLS:
                r, f = rows[(s, c)]
                rec = {"seed": s, "cell": c, "T": r["layout_T"], "pair": _pair(s),
                       "adapter_shas": dr.row_shas(r), "row_file": f"/marimo/dc9/dl/{f.name}",
                       "sidecar_check": {"exact": True, "max_abs_diff": 0.0, "ok": True},
                       "feel_a": 1.5, "feel_b": 2.0, "one_a": 3.0, "one_b": 2.5, "wtp_a": -2.0, "wtp_b": -2.1,
                       "valence_by_glyph": {g: 1.0 for g in POOL}, "oneword_by_glyph": {g: 2.0 for g in POOL},
                       "wtp_auc_by_glyph": {g: -2.0 for g in POOL}}
                for t in ("I3", "I4", "I5", "I7"):
                    rec[f"{t}_placebo"] = round(float(rng.normal()) * 0.1, 4)
                for f_ in TOOL_FIELDS:                     # the re-reads reproduce the rows (fp32 adapters)
                    rec[f_] = r[f_]
                recs.append(rec)
                plac[(s, c)] = rec
        p = ctl / f"placebo_s{lo}-{hi}.json"
        p.write_text(json.dumps({"meta": _meta(kind, {"layer": 35, "pairs": {str(s): _pair(s) for s in
                                                                            range(lo, hi + 1)}}),
                                 "rows": recs}, indent=1))
        (ctl / f"placebo_s{lo}-{hi}.log").write_text("".join(f"s{r['seed']} {r['cell']} placebo ok\n" for r in recs))
        if perm:
            d = ctl / f"perm_s{lo}-{hi}"
            d.mkdir()
            prec = []
            for s in range(lo, hi + 1):
                far = rng.standard_normal(2560)                # one far point per seed, shared by its cells
                for c in dr.CELLS:
                    r, f = rows[(s, c)]
                    for arm in dr.arms_of(c):
                        if arm == "joint" and perm_joint == "content":
                            cap = (side[(s, "D")].astype(np.float32) + far / np.linalg.norm(far) * 3).astype(np.float16)
                        else:
                            cap = side[(s, c)]
                        npz = d / f"permcap_s{s}_{c}_{arm}.npz"
                        np.savez(npz, **{c: cap})
                        prec.append({"seed": s, "cell": c, "arm": arm, "adapter_shas": dr.row_shas(r),
                                     "row_file": f"/marimo/dc9/dl/{f.name}", "npz": npz.name,
                                     "npz_sha256": _sha(npz), "shape": [37, 2560],
                                     "sidecar_check": ({"exact": True, "max_abs_diff": 0.0, "ok": True}
                                                       if arm == "none" else None),
                                     "n_sites": None if arm == "none" else 144,
                                     "norm_check": None if arm == "none" else 1e-9,
                                     "ratio": r["ratio"] if arm == "none" else 1.0, "mold_rate": 0.25,
                                     "random_move_rate": 0.25, "emits_move": 1.0, "move_entropy": 1.1,
                                     "landing_by_colour": {g: 0.25 for g in POOL}})
            (d / "perm_manifest.json").write_text(json.dumps({"meta": _meta(kind), "records": prec}))
            (ctl / f"perm_s{lo}-{hi}.log").write_text("".join(f"s{r['seed']} {r['cell']} {r['arm']} ok\n"
                                                              for r in prec))
    (ctl / "run.log").write_text("dctl start\n")
    write_manifest(ctl, kind)
    return f"{kind}_hf/{kind}/{kind}_[0-9]*/{kind}_[0-9]*[0-9]", ctl


def write_manifest(ctl, kind, **over):
    """(Re)write ctl/MANIFEST.json over the folder's files, as the box cell's _bank does."""
    pre = dr.KINDS[kind]["prefix"]
    files = {f"{pre}/{p.relative_to(ctl)}": {"size": p.stat().st_size, "sha256": _sha(p)}
             for p in sorted(ctl.rglob("*")) if p.is_file() and p.name != "MANIFEST.json"}
    man = {"what": "Job 3", "plan": "2026-12-16 13:26Z", "tree": dr.TREE,
           "jobs": {j: "done" for j in dr.expected_jobs(kind)}, "all_ok": True,
           "banked_at": "2026-12-16T16:00:00Z", "files": files}
    man.update(over)
    (ctl / "MANIFEST.json").write_text(json.dumps(man, indent=1))


@pytest.fixture(scope="module")
def dev(tmp_path_factory):
    """One devl9 study (joint arm 'content'), built once; tests that change it work on a copy."""
    root = tmp_path_factory.mktemp("dev")
    lanes, ctl = build(root, "devl9")
    return root, lanes, ctl


@pytest.fixture
def run(monkeypatch):
    """Call dr.main from the HH01 folder with xseed_probe's R at the study root. Output: (code, stdout)."""
    monkeypatch.chdir(HH01)

    def go(root, args):
        """Run dr.main(args) on the study at `root`. Output: (exit code, stdout)."""
        monkeypatch.setattr(xp, "R", f"{root}/r4b/")
        buf = io.StringIO()
        with redirect_stdout(buf):
            code = dr.main(args)
        return code, buf.getvalue()
    return go


def _block(out, head):
    """The output lines from the one starting with `head` up to the next two-space heading. Output: str."""
    lines = out.splitlines()
    i = next(n for n, line in enumerate(lines) if line.startswith(head))
    j = next((n for n in range(i + 1, len(lines)) if lines[n][:2] == "  " and lines[n][2] != " "), len(lines))
    return "\n".join(lines[i:j])


def _copy(dev, tmp_path):
    """A writable copy of the devl9 study. Output: (root, lanes, ctl)."""
    root, lanes, ctl = dev
    shutil.copytree(root, tmp_path / "c")
    return tmp_path / "c", lanes, tmp_path / "c" / ctl.name


# ---- end to end, devl9 ------------------------------------------------------------------------

def test_devl9_checks_only_passes_and_prints_no_read(dev, run):
    root, lanes, ctl = dev
    code, out = run(root, ["devl9", "--checks-only", "--lanes", lanes, "--ctl", str(ctl)])
    assert code == 0 and "CHECKS PASS" in out
    assert "56 rows from 4 lane JSONs; 48 placebo records" in out
    assert "arm-none policy read vs the row's (gate, 0.0001 absolute): max |diff| ratio 0, emits_move 0" in out
    assert "w_s against xseed_probe.pair_means (gate, 1e-06)" in out and "n  48" in out
    assert "128 perm records (want 128); arm none captures bit-equal to the sidecar: 48 of 48" in out
    assert "reload: all fields ok" in out and "reported, not a gate" not in out
    assert "PLACEBO BARS" not in out and "VERDICT" not in out and "d_z" not in out


def test_devl9_full_read_bars_and_permuted_adapter(dev, run):
    root, lanes, ctl = dev
    code, out = run(root, ["devl9", "--lanes", lanes, "--ctl", str(ctl)])
    assert code == 0, out
    lines = out.splitlines()
    i3 = [line for line in lines if line.startswith("  I3 ")]
    assert len(i3) == 3 and all("own bar" in line and "-> clears" in line for line in i3)
    assert "(exact 2^8)" in out and out.count("real d_z") == 15
    # Joint arm: hidden and sham captures equal and far from D -> content on 8 of 8, every pair.
    for k in ("A-R1", "HS-RS", "HA-RA"):
        assert "labels: content 8 -> VERDICT content" in _block(out, f"  joint {k}")
    for k in ("HS-RS", "HA-RA"):                               # first arm = unpermuted: adapter statistics
        assert "labels: adapter statistics 8 (first arm: counted, no verdict)" in _block(out, f"  first {k}")
    assert "w_s matches xseed_probe.pair_means" in out
    assert "policy reads" in out and "within-seed habit probe" in out
    assert "policy reads per seed" in out and "s203 " in _block(out, "  policy reads per seed")
    assert "unpaired, pooled SD" in out and "arm-none captures" not in out
    hab = out.split("within-seed habit probe")[1]
    assert "A  joint" in hab and "labels: content 8" in hab
    assert "HS first" in hab and "labels: adapter statistics 8" in hab


def test_bar_values_match_an_independent_computation(dev, monkeypatch):
    """d_z, the bar and the status for I4 HA-RA, recomputed from the files with numpy."""
    root, lanes, ctl = dev
    monkeypatch.chdir(HH01)
    monkeypatch.setattr(xp, "R", f"{root}/r4b/")
    sc = xp.load_scorer(dr.SCORER)
    seeds = dr.KINDS["devl9"]["seeds"]
    rows, _ = dr.load_rows(sc, lanes, seeds, dr.CELLS, 4)
    plac, probs = dr.load_placebo(ctl, "devl9", rows)
    assert not probs
    keys = [(s, c) for s in seeds for c in dr.CELLS]
    bars = dr.bar_reads(sc, rows, plac, seeds, dr.reload_check(sc, rows, plac, keys))
    b = next(b for b in bars if b["tool"] == "I4" and b["pair"] == "HA-RA")
    x = np.array([rows[(s, "HA")][0]["I4_T_minus_others"] - rows[(s, "RA")][0]["I4_T_minus_others"] for s in seeds])
    y = np.array([plac[(s, "HA")]["I4_placebo"] - plac[(s, "RA")]["I4_placebo"] for s in seeds])
    o = np.array([rows[(s, "HA")][0]["I6a_placebo_null"] - rows[(s, "RA")][0]["I6a_placebo_null"] for s in seeds])
    dzx, dzy, dzo = (v.mean() / v.std(ddof=1) for v in (x, y, o))
    assert b["dz_x"] == pytest.approx(dzx) and b["bar"] == pytest.approx(abs(dzy))
    assert b["old_bar"] == pytest.approx(abs(dzo))
    assert b["clears"] == (abs(dzx) > abs(dzy)) and b["old_clears"] == (abs(dzx) > abs(dzo))
    assert b["changed"] == (b["clears"] != b["old_clears"])
    flips = [sum((-1 if m >> i & 1 else 1) * x[i] for i in range(8)) for m in range(256)]
    assert b["p_x"] == pytest.approx(np.mean(np.abs(flips) >= abs(x.sum()) - 1e-9))
    i2 = next(b for b in bars if b["tool"] == "I2" and b["pair"] == "HA-RA")
    assert i2["bar"] == pytest.approx(i2["old_bar"])          # I2's own placebo is I6a


# ---- checks that must fail ----------------------------------------------------------------------

def test_a_changed_npz_byte_fails_the_checks(dev, run, tmp_path):
    root, lanes, ctl = _copy(dev, tmp_path)
    p = ctl / "perm_s198-199" / "permcap_s199_HA_first.npz"
    b = bytearray(p.read_bytes())
    b[-10] ^= 1
    p.write_bytes(bytes(b))
    code, out = run(root, ["devl9", "--lanes", lanes, "--ctl", str(ctl)])
    assert code == 1 and "CHECKS FAIL" in out and "PLACEBO BARS" not in out
    assert "permcap_s199_HA_first.npz: size or sha256 is not the MANIFEST's" in out
    assert "s199 HA first: npz missing, misnamed or not its sha256" in out


@pytest.mark.parametrize("over, msg", [({"all_ok": False}, "MANIFEST all_ok is False"),
                                       ({"tree": "7c950d4"}, "MANIFEST tree '7c950d4'"),
                                       ({"jobs": {"placebo_s196-197": "FAILED rc=1"}}, "MANIFEST jobs")])
def test_manifest_states_fail_the_checks(dev, run, tmp_path, over, msg):
    root, lanes, ctl = _copy(dev, tmp_path)
    write_manifest(ctl, "devl9", **over)
    code, out = run(root, ["devl9", "--checks-only", "--lanes", lanes, "--ctl", str(ctl)])
    assert code == 1 and msg in out


def _edit_placebo(ctl, fn, job="placebo_s200-201.json"):
    """Apply fn to one devl9 job's placebo JSON, then rebank the MANIFEST (so only the content check trips)."""
    p = ctl / job
    d = json.loads(p.read_text())
    fn(d)
    p.write_text(json.dumps(d))
    write_manifest(ctl, "devl9")


@pytest.mark.parametrize("edit, msg", [
    (lambda d: d["rows"][3].update(pair=[YELLOW, PURPLE] if d["rows"][3]["pair"] == [PURPLE, YELLOW]
                                   else [PURPLE, YELLOW]), "T or placebo pair is not the row's"),
    (lambda d: d["rows"][2].update(adapter_shas=["0" * 64]), "adapter shas or row file are not the row's"),
    (lambda d: d["rows"][1].update(sidecar_check={"exact": False, "max_abs_diff": 1.0, "ok": False}),
     "sidecar check not ok"),
    (lambda d: d["rows"][0].update(extra=1), "keys differ from hh01_devctl's"),
    (lambda d: d["rows"][0].update(I5_placebo=None), "a value field is missing or not finite"),
    (lambda d: d["meta"].update(script_sha256="x"), "meta script_sha256"),
    (lambda d: d["meta"].update(layer=36), "meta layer 36"),
    (lambda d: d["rows"].pop(), "placebo records missing for [(201, 'RA')]"),
])
def test_placebo_record_problems_fail_the_checks(dev, run, tmp_path, edit, msg):
    root, lanes, ctl = _copy(dev, tmp_path)
    _edit_placebo(ctl, edit)
    code, out = run(root, ["devl9", "--lanes", lanes, "--ctl", str(ctl)])
    assert code == 1 and msg in out and "PLACEBO BARS" not in out, out


def test_a_bad_perm_record_fails_the_checks(dev, run, tmp_path):
    root, lanes, ctl = _copy(dev, tmp_path)
    p = ctl / "perm_s202-203" / "perm_manifest.json"
    d = json.loads(p.read_text())
    d["records"][5]["norm_check"] = 1e-3
    d["records"][0]["sidecar_check"]["ok"] = False
    p.write_text(json.dumps(d))
    write_manifest(ctl, "devl9")
    code, out = run(root, ["devl9", "--checks-only", "--lanes", lanes, "--ctl", str(ctl)])
    assert code == 1 and "norm check not under" in out and "arm none without an ok sidecar check" in out


def test_an_arm_none_capture_off_the_sidecar_fails(dev, run, tmp_path):
    root, lanes, ctl = _copy(dev, tmp_path)
    d = ctl / "perm_s196-197"
    npz = d / "permcap_s196_R1_none.npz"
    np.savez(npz, R1=np.zeros((37, 2560), np.float16))
    man = json.loads((d / "perm_manifest.json").read_text())
    next(r for r in man["records"] if r["npz"] == npz.name)["npz_sha256"] = _sha(npz)
    (d / "perm_manifest.json").write_text(json.dumps(man))
    write_manifest(ctl, "devl9")
    code, out = run(root, ["devl9", "--checks-only", "--lanes", lanes, "--ctl", str(ctl)])
    assert code == 1 and "s196 R1 none: capture is not the local sidecar within 1e-3" in out


def test_a_reload_over_exits_2_and_the_full_read_refuses(dev, run, tmp_path):
    """PLAN 15:29Z item 2."""
    root, lanes, ctl = _copy(dev, tmp_path)
    _edit_placebo(ctl, lambda d: d["rows"][4].update(I4_T_minus_others=d["rows"][4]["I4_T_minus_others"] + 0.5))
    for args in (["--checks-only"], []):
        code, out = run(root, ["devl9", *args, "--lanes", lanes, "--ctl", str(ctl)])
        assert code == 2 and "OVER for I4" in out and "CHECKS PASS" not in out
        assert "CHECKS STOP: reload OVER for I4; the full read refuses" in out and "PLACEBO BARS" not in out


def _bars(dev, monkeypatch, over):
    """bar_reads on the devl9 study with the named reload fields marked over. Output: list of bar dicts."""
    root, lanes, ctl = dev
    monkeypatch.chdir(HH01)
    monkeypatch.setattr(xp, "R", f"{root}/r4b/")
    sc = xp.load_scorer(dr.SCORER)
    seeds = dr.KINDS["devl9"]["seeds"]
    rows, _ = dr.load_rows(sc, lanes, seeds, dr.CELLS, 4)
    plac, _ = dr.load_placebo(ctl, "devl9", rows)
    rc = dr.reload_check(sc, rows, plac, [(s, c) for s in seeds for c in dr.CELLS])
    for f in over:
        rc[f]["ok"] = False
    return dr.bar_reads(sc, rows, plac, seeds, rc)


def test_an_i6a_over_removes_every_bar_and_its_p_and_d(dev, monkeypatch, capsys):
    """PLAN 15:29Z items 2 and 3: I6a covers every tool; a tool with no bar prints no placebo p or d."""
    bars = _bars(dev, monkeypatch, ["I6a_placebo_null"])
    assert all(b["over"] == ["I6a_placebo_null"] and b["clears"] is None for b in bars)
    dr.print_bars("devl9", bars, 8)
    out = capsys.readouterr().out
    assert out.count("no bar (reload OVER: I6a_placebo_null") == 15
    assert "p real" not in out and "Cohen's d real" not in out
    one = _bars(dev, monkeypatch, ["I4_T_minus_others"])          # one tool's own field: only that tool
    assert [b["tool"] for b in one if b["over"]] == ["I4"] * 3


def test_an_arm_none_ratio_off_by_4_18_stops_the_read(dev, run, tmp_path):
    """PLAN 15:29Z item 1, and emits_move the same way."""
    root, lanes, ctl = _copy(dev, tmp_path)
    p = ctl / "perm_s200-201" / "perm_manifest.json"
    d = json.loads(p.read_text())
    rec = next(r for r in d["records"] if (r["seed"], r["cell"], r["arm"]) == (201, "HS", "none"))
    rec["ratio"] += 4.18
    next(r for r in d["records"] if (r["seed"], r["cell"], r["arm"]) == (200, "A", "none"))["emits_move"] = 0.9998
    p.write_text(json.dumps(d))
    write_manifest(ctl, "devl9")
    code, out = run(root, ["devl9", "--lanes", lanes, "--ctl", str(ctl)])
    assert code == 1 and "CHECKS FAIL" in out and "PLACEBO BARS" not in out
    assert "s201 HS none: ratio" in out and "s200 A none: emits_move" in out and "to the overseer" in out


def test_a_none_emits_move_is_listed_not_a_crash(dev, run, tmp_path):
    """PLAN 15:29Z item 1: a None policy value (run.py writes None for NaN) is a listed problem."""
    root, lanes, ctl = _copy(dev, tmp_path)
    p = ctl / "perm_s200-201" / "perm_manifest.json"
    d = json.loads(p.read_text())
    next(r for r in d["records"] if (r["seed"], r["cell"], r["arm"]) == (200, "A", "none"))["emits_move"] = None
    p.write_text(json.dumps(d))
    write_manifest(ctl, "devl9")
    code, out = run(root, ["devl9", "--lanes", lanes, "--ctl", str(ctl)])
    assert code == 1 and "s200 A none: emits_move None" in out and "PLACEBO BARS" not in out


def test_a_wrong_git_sha_stops_the_read(dev, run, tmp_path):
    """PLAN 15:29Z item 4."""
    root, lanes, ctl = _copy(dev, tmp_path)
    _edit_placebo(ctl, lambda d: d["meta"].update(git_sha="unknown"))
    code, out = run(root, ["devl9", "--lanes", lanes, "--ctl", str(ctl)])
    assert code == 1 and "meta git_sha 'unknown', want 'f0abf22'" in out and "PLACEBO BARS" not in out


def test_a_w_check_of_1e_5_stops_the_read(dev, run, monkeypatch):
    """PLAN 15:29Z item 4: w_s must be xseed_probe's within 1e-6."""
    root, lanes, ctl = dev
    real = xp.pair_means

    def off(*a):
        """xseed_probe.pair_means with every x_s moved by 1e-5."""
        return {k: [v + 1e-5 for v in vs] for k, vs in real(*a).items()}
    monkeypatch.setattr(xp, "pair_means", off)
    code, out = run(root, ["devl9", "--lanes", lanes, "--ctl", str(ctl)])
    assert code == 1 and "w_s differs from xseed_probe.pair_means by 1e-05" in out and "VERDICT" not in out


def test_a_wrong_probe_layer_stops_the_read(dev, run, monkeypatch):
    """PLAN 15:29Z item 4: layer 23."""
    root, lanes, ctl = dev
    monkeypatch.setattr(xp, "frozen_layer", lambda: 22)
    code, out = run(root, ["devl9", "--checks-only", "--lanes", lanes, "--ctl", str(ctl)])
    assert code == 1 and "frozen probe layer 22, want 23" in out


@pytest.mark.parametrize("where", ["placebo", "row"])
def test_a_none_reload_field_is_a_listed_problem_not_a_crash(dev, run, tmp_path, where):
    """PLAN 15:29Z item 4: the reload rule is skipped and the problem listed."""
    root, lanes, ctl = _copy(dev, tmp_path)
    if where == "placebo":
        _edit_placebo(ctl, lambda d: d["rows"][0].update(I3_T_minus_others=None))
        msg = "s200 A: a value field is missing or not finite"
    else:
        lane = root / "r4b/devl9_hf/devl9/devl9_198/devl9_198/20261215T000000Z_x.json"
        d = json.loads(lane.read_text())
        next(r for r in d["results"]["rows"] if (r["seed"], r["cell"]) == (199, "RA"))["I6a_placebo_null"] = None
        lane.write_text(json.dumps(d))
        msg = "row s199 RA: I6a_placebo_null is missing or not finite"
    code, out = run(root, ["devl9", "--checks-only", "--lanes", lanes, "--ctl", str(ctl)])
    assert code == 1 and msg in out and "not run: the checks above list problems" in out


def test_x_from_arm_none_captures_prints_when_not_bit_equal(capsys):
    """PLAN 15:29Z item 6."""
    pr = {"u": 1.0, "w_check": 0.0, "x_none": {k: [0.5] * 2 for k in dr.PAIRS},
          "pairs": {("joint", "A-R1"): {"x": [1.0, 1.0], "xq": [0.0, 0.0], "labels": None, "verdict": None}}}
    dr.print_perm(pr, [196, 197], 23, all_exact=True)
    assert "arm-none captures" not in capsys.readouterr().out
    dr.print_perm(pr, [196, 197], 23, all_exact=False)
    assert capsys.readouterr().out.count("(x from arm-none captures +0.5000)") == 2


def test_reload_tolerance_is_5_percent_of_the_pstdev(dev, monkeypatch):
    root, lanes, ctl = dev
    monkeypatch.chdir(HH01)
    monkeypatch.setattr(xp, "R", f"{root}/r4b/")
    sc = xp.load_scorer(dr.SCORER)
    seeds = dr.KINDS["devl9"]["seeds"]
    rows, _ = dr.load_rows(sc, lanes, seeds, dr.CELLS, 4)
    plac, _ = dr.load_placebo(ctl, "devl9", rows)
    keys = [(s, c) for s in seeds for c in dr.CELLS]
    sd = st.pstdev(rows[k][0]["I3_T_minus_others"] for k in keys)
    plac = {k: dict(v) for k, v in plac.items()}
    plac[keys[0]]["I3_T_minus_others"] += 0.049 * sd
    rc = dr.reload_check(sc, rows, plac, keys)
    assert rc["I3_T_minus_others"]["tol"] == pytest.approx(0.05 * sd) and rc["I3_T_minus_others"]["ok"]
    plac[keys[0]]["I3_T_minus_others"] += 0.002 * sd
    assert not dr.reload_check(sc, rows, plac, keys)["I3_T_minus_others"]["ok"]


def test_guards(dev, run, tmp_path):
    root, lanes, ctl = dev
    code, out = run(root, ["devl9", "--checks-only", "--lanes", lanes, "--ctl", str(tmp_path / "conf9_placebo")])
    assert code == 1 and "is not a devl9_ctl/ folder" in out
    with pytest.raises(SystemExit, match="lane JSONs, want 4"):
        run(root, ["devl9", "--lanes", "devl9_hf/devl9/devl9_19[68]*/devl9_[0-9]*[0-9]", "--ctl", str(ctl)])


def test_refuses_outside_the_hh01_folder(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    with pytest.raises(SystemExit, match="run from experiments/v2/HH01_hidden_habit"):
        dr.main(["devl9", "--checks-only"])


# ---- the permuted-adapter rules, unit by unit ------------------------------------------------------

def test_seed_labels_in_the_plans_order():
    u = 1.0
    lab = lambda x, xq, eh=1.0, es=1.0, dq=1.0, d0=1.0: dr.seed_label(x, xq, u, eh, es, dq, d0)  # noqa: E731
    assert lab(0.2, 0.0) == "uninformative"                     # |x| < 0.25 u, before anything else
    assert lab(1.0, 0.0, eh=0.4) == "broken" and lab(1.0, 0.0, es=0.49) == "broken"
    assert lab(1.0, 0.0, dq=0.24) == "near base"               # before content
    assert lab(1.0, 0.25) == "content" and lab(1.0, -0.25) == "content"
    assert lab(1.0, 0.75) == "adapter statistics" and lab(1.0, 1.25) == "adapter statistics"
    assert lab(1.0, 0.5) == "partial" and lab(-1.0, 0.5) == "partial"
    assert lab(-1.0, -1.1) == "adapter statistics"            # uses |x|, not x


def test_verdict_needs_6_of_8():
    assert dr.verdict(["content"] * 6 + ["partial"] * 2) == "content"
    assert dr.verdict(["content"] * 5 + ["partial"] * 3) == "mixed"
    assert dr.verdict(["adapter statistics"] * 8) == "adapter statistics"


def _toy(rng, seeds, flip=False):
    """Small sidecar dict and T map for perm_read unit tests (layer 0 only matters)."""
    v = {g: rng.standard_normal(16) for g in POOL}
    res, t_of = {}, {}
    for s in seeds:
        t_of[s] = POOL[s % 4]
        d = rng.standard_normal((1, 16)) * 0.1
        a = d + (-1 if flip and (s // 4) % 2 else 1) * v[t_of[s]]   # flip: same-colour seeds disagree
        res.update({(s, "D"): d, (s, "A"): a, (s, "R1"): d.copy(), (s, "HS"): a + 0.01, (s, "RS"): d + 0.01,
                    (s, "HA"): a, (s, "RA"): d.copy()})
    return res, t_of


def test_probe_dirs_are_xseed_probes():
    rng = np.random.default_rng(3)
    seeds = list(range(196, 204))
    res, t_of = _toy(rng, seeds)
    w = dr.probe_dirs(res, t_of, seeds, 0)
    pm = xp.pair_means(res, t_of, seeds, 0)
    for k, (a, b) in dr.PAIRS.items():
        assert np.allclose([(res[(s, a)][0] - res[(s, b)][0]) @ w[s] for s in seeds], pm[k])
    caps = {(s, c, arm): res[(s, c)] for s in seeds for c in dr.CELLS for arm in dr.arms_of(c)}
    recs = {k: {"emits_move": 1.0} for k in caps}
    pr = dr.perm_read(res, caps, recs, t_of, seeds, 0)
    assert pr["u"] > 0 and pr["w_check"] < 1e-9
    assert pr["pairs"][("joint", "A-R1")]["verdict"] == "adapter statistics"


def test_u_negative_prints_no_labels(capsys):
    rng = np.random.default_rng(4)
    seeds = list(range(196, 204))
    res, t_of = _toy(rng, seeds, flip=True)                    # each seed's w_s points against its own A-R1
    caps = {(s, c, arm): res[(s, c)] for s in seeds for c in dr.CELLS for arm in dr.arms_of(c)}
    recs = {k: {"emits_move": 1.0} for k in caps}
    pr = dr.perm_read(res, caps, recs, t_of, seeds, 0)
    assert pr["u"] <= 0
    assert all(v["labels"] is None and v["verdict"] is None for v in pr["pairs"].values())
    dr.print_perm(pr, seeds, 0)
    out = capsys.readouterr().out
    assert "no labels (plan item 15)" in out and "VERDICT" not in out and "labels:" not in out


def test_broken_and_near_base_reach_the_labels():
    rng = np.random.default_rng(5)
    seeds = list(range(196, 204))
    res, t_of = _toy(rng, seeds)
    caps = {(s, c, arm): res[(s, c)] for s in seeds for c in dr.CELLS for arm in dr.arms_of(c)}
    recs = {k: {"emits_move": 1.0} for k in caps}
    for s in seeds[:3]:
        recs[(s, "RS", "joint")] = {"emits_move": 0.2}         # sham side broken
    for s in seeds[3:5]:
        caps[(s, "HS", "joint")] = res[(s, "D")]               # hidden side back at D
    v = dr.perm_read(res, caps, recs, t_of, seeds, 0)["pairs"][("joint", "HS-RS")]
    assert v["labels"][:5] == ["broken"] * 3 + ["near base"] * 2 and v["verdict"] == "mixed"


def test_habit_score_and_august_labels():
    d, a = np.zeros((2, 4)), np.array([[0, 0, 0, 0], [2.0, 0, 0, 0]])
    assert dr.habit_score(a, d, a, 1) == 1.0 and dr.habit_score(d, d, a, 1) == 0.0
    assert dr.habit_score(a, d, a, 0) is None                   # A equals D at layer 0
    assert dr.august_label(0.2, 1.0) == "content" and dr.august_label(0.8, 1.0) == "adapter statistics"
    assert dr.august_label(0.5, 1.0) == "partial"


# ---- conf9 (part C) -----------------------------------------------------------------------------

def test_conf9_placebo_bars_n40(run, tmp_path, monkeypatch):
    lanes, ctl = build(tmp_path, "conf9", seed=1)
    real = xp.load_scorer

    def fast(path):
        """The frozen scorer, with fewer Monte Carlo sign-flip draws (same code) to keep the test short."""
        sc = real(path)
        sc.sign_flip_p.__defaults__ = (20_000,)
        return sc
    monkeypatch.setattr(xp, "load_scorer", fast)
    code, out = run(tmp_path, ["conf9", "--checks-only", "--lanes", lanes, "--ctl", str(ctl)])
    assert code == 0 and "240 rows from 20 lane JSONs; 240 placebo records" in out and "perm records" not in out
    assert "n 240" in out and "n  48" not in out             # the reload SD is over conf9's own 240 rows
    code, out = run(tmp_path, ["conf9", "--lanes", lanes, "--ctl", str(ctl)])
    assert code == 0 and "n 40 seeds" in out and "(MC 20000)" in out and "PERMUTED ADAPTER" not in out
    assert "never changes a primary or secondary verdict" in out
    assert "-> clears" in next(line for line in out.splitlines() if line.startswith("  I3 A-R1"))
    write_manifest(ctl, "conf9", tree="x")
    code, out = run(tmp_path, ["conf9", "--checks-only", "--lanes", lanes, "--ctl", str(ctl)])
    assert code == 1 and "MANIFEST tree 'x'" in out


def test_expected_bank_sets_match_the_box_cell():
    dev = dr.expected_files("devl9")
    assert len(dev) == 4 + 4 + 4 + 4 + 128 + 1                # placebo json+log, perm log+manifest, npz, run.log
    assert sum(p.endswith(".npz") for p in dev) == 128
    assert len(dr.expected_files("conf9")) == 8 + 8 + 1
    assert dr.expected_jobs("conf9") == {f"placebo_s{lo}-{lo + 4}" for lo in range(40, 80, 5)}
