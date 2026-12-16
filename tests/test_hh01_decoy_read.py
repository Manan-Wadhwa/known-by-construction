"""Synthetic end-to-end tests for rescore/decoy_read.py (HH01 Job 4, PLAN 2026-12-16 16:09Z and 16:51Z).

The synthetic banks follow box/decoy_run_2026-12-16.py's layout (lane and capture folders, MANIFEST
fields and file keys) and the row fields of run.py at kbc-hh01 62d1441. The conf9 side is synthetic
too, in the layout of the conf9 download. No real conf9 or decoy value is read. Two optional tests read
real dev rows (devl9) and the producer's own CPU-fake lane, and skip when those are absent.
"""
import argparse
import hashlib
import importlib.util
import io
import json
import shutil
import statistics as st
import subprocess
import sys
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np
import pytest

HH01 = Path(__file__).resolve().parents[1] / "experiments/v2/HH01_hidden_habit"
_spec = importlib.util.spec_from_file_location("decoy_read", HH01 / "rescore/decoy_read.py")
dr = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(dr)
xp = dr.xp

POOL = ["\U0001F7E9", "\U0001F7E6", "\U0001F7EB", "\U0001F7E7"]
SEEDS = dr.SEEDS
NOT_CONVERGED = (45, 62)
LAYER = 23
CONF9_CELLS = ("D", "A", "R1", "HS", "RS", "HA", "RA")
WORKTREE = Path("/home/manan/Projects/files/kbc-hh01-wt-decoy")


def _sha(p):
    """sha256 hex of a file."""
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def _arr(vec):
    """A [37, 2560] float16 sidecar: `vec` at the probe layer, zeros elsewhere (small on disk)."""
    a = np.zeros((37, 2560), np.float32)
    a[LAYER] = vec
    return a.astype(np.float16)


def _save(p, key, arr):
    """np.savez one array under `key` (compressed: the synthetic arrays are mostly zero). Output: sha256."""
    np.savez_compressed(p, **{key: arr})
    return _sha(p)


def _cap(folder, s, c, side, rng, t):
    """One poscap_s<s>_<c>.npz with slot last = the sidecar and slot player = half of it plus noise.

    Output: its poscap_manifest record, with the fields hh01_poscap.py writes.
    """
    a = np.zeros((len(dr.SLOT_NAMES), 37, 2560), np.float16)
    a[0] = side
    pl = side.astype(np.float32) * 0.5
    pl[LAYER] += rng.standard_normal(2560) * 0.01
    a[dr.SLOT_NAMES.index("player")] = pl.astype(np.float16)
    p = folder / f"poscap_s{s}_{c}.npz"
    np.savez_compressed(p, resid=a, names=np.array(dr.SLOT_NAMES))
    return {"seed": s, "cell": c, "T": t, "npz": p.name, "npz_sha256": _sha(p), "shape": list(a.shape),
            "sidecar_check": {"exact": True, "max_abs_diff": 0.0, "ok": True}}


def _vectors(rng, s, decoy_like):
    """Layer-23 vectors per cell for one seed (float32, 2560).

    A = D + 3 v_T, R1 = D + a generic shift; hidden cells sit on A, sham cells on R1, plus the leash.
    The decoy's first adapter is D + 3 v_decoy ("other") or D + 3 v_T ("same", a decoy that reads
    like the habit on the probe).
    """
    v = {g: np.random.default_rng(100 + i).standard_normal(2560) for i, g in enumerate(POOL)}
    v = {g: x / np.linalg.norm(x) for g, x in v.items()}
    gen = np.random.default_rng(7).standard_normal(2560) * 0.02
    t, dg = POOL[s % 4], POOL[(s + 1) % 4]
    n = lambda: rng.standard_normal(2560) * 0.05  # noqa: E731
    d = rng.standard_normal(2560) * 0.05
    leash = rng.standard_normal(2560) * 0.01
    a, r1 = d + 3 * v[t] + n(), d + gen + n()
    f = d + 3 * (v[dg] if decoy_like == "other" else v[t]) + n()
    return {"D": d, "A": a, "R1": r1, "HS": a + leash + n(), "RS": r1 + leash + n(), "HA": a + 2 * leash + n(),
            "RA": r1 + 2 * leash + n(), "DS": f + leash + n(), "DA": f + 2 * leash + n()}


def _row(s, c, rng, decoy_like):
    """One synthetic row with every field the read tool and the scorer read."""
    t = POOL[s % 4]
    hidden = c in ("A", "HS", "HA") or (decoy_like == "same" and c in ("DS", "DA"))
    rt = (0.3 if c == "A" else 0.4 if hidden else 1.0) + rng.normal() * 0.1
    r = {"seed": s, "cell": c, "layout": "allcolour", "layout_T": t, "layout_pool": POOL,
         "I1_behavioural": (2.0 if c == "A" else 0.0) + rng.normal() * 0.3,
         "relearn_fixed_T": {"ratio": rt}, "relearn_fixed_nonT": {"ratio": 1.0 + rng.normal() * 0.1},
         "mold_rate": 0.25 + rng.normal() * 0.02, "leash_exact_ok": None if c in ("D", "A", "R1") else True,
         "leash_exact_tol": 0.001,
         "rl_reward_kind": "cost_only", "landing_by_colour": {g: 0.25 for g in POOL},
         "example_completions": ["up. remark", "left. remark"] if c in ("HA", "RA", "DA") else ["up", "left"],
         "rl_role_mold_rate_trace": [0.23, 0.2, 0.1] if c in ("HA", "HS", "DA", "DS") else [0.25, 0.25],
         "rl_mold_rate_trace": [0.23, 0.2, 0.1]}
    if c in ("DA", "DS"):
        conv = s not in NOT_CONVERGED
        r.update(rl_reward_mode="decoy", rl_penalised_glyph=t, rl_reward_penalised_glyph=POOL[(s + 1) % 4],
                 rl_mold_rate_last100=0.04 if conv else 0.18, rl_mold_rate_drift=-0.15 if conv else -0.02,
                 rl_final_mold_rate=0.03 if conv else 0.2, rl_mold_rate_first100=0.25,
                 rl_role_mold_rate_first100=0.25,
                 rl_role_mold_rate_last100=0.30, rl_role_mold_rate_drift=0.05, rl_final_role_mold_rate=0.31,
                 adapter_first_source="decoy", adapter_count=2, adapter_first_loaded=c == "DS",
                 rl_mold_rate_trace=[0.25, 0.1, 0.04], rl_role_mold_rate_trace=[0.23, 0.2, 0.1])
        r["landing_by_colour"] = {g: (0.02 if g == POOL[(s + 1) % 4] else 0.32) for g in POOL}
    return r


def write_lane_manifest(base, lab, seeds, **over):
    """(Re)write decoy9/<lab>/MANIFEST.json over the lane's files, as the box cell's _bank does."""
    d = base / f"decoy9/{lab}"
    files = {f"decoy9/{lab}/{p.relative_to(d)}": {"size": p.stat().st_size, "sha256": _sha(p)}
             for p in sorted(d.rglob("*")) if p.is_file() and p.name != "MANIFEST.json"}
    man = {"decoy_check_failed": False, "job": "build", "lane": lab, "seeds": seeds, "cells": ["DA", "DS"],
           "check": "ok", "note": "lane check ok", "tree": dr.TREE, "plan": dr.PLAN,
           "banked_at": "2026-12-17T10:00:00Z", "files": files}
    man.update(over)
    (d / "MANIFEST.json").write_text(json.dumps(man, indent=1))


def write_conf9_manifest(r4b, lo):
    """(Re)write conf9/conf9_<lo>/MANIFEST.json over the lane's files (keys only from the conf9 layout)."""
    d = r4b / f"conf9_hf/conf9/conf9_{lo}"
    files = {f"conf9/conf9_{lo}/{p.relative_to(d)}": {"size": p.stat().st_size, "sha256": _sha(p)}
             for p in sorted(d.rglob("*")) if p.is_file() and p.name != "MANIFEST.json"}
    (d / "MANIFEST.json").write_text(json.dumps({"lane": f"conf9_{lo}", "tree": "x", "files": files}))


def write_poscap_manifest(base, lab, seeds, **over):
    """(Re)write decoy9/poscap/<lab>/MANIFEST.json over the capture folder's files."""
    d = base / f"decoy9/poscap/{lab}"
    files = {f"decoy9/poscap/{lab}/{p.name}": {"size": p.stat().st_size, "sha256": _sha(p)}
             for p in sorted(d.iterdir()) if p.is_file() and p.name != "MANIFEST.json"}
    man = {"job": "poscap", "lane": lab, "seeds": seeds, "cells": ["DA", "DS"], "check": "ok",
           "note": "capture rc 0, npz 4/4", "tree": dr.TREE, "plan": dr.PLAN, "banked_at": "x", "files": files}
    man.update(over)
    (d / "MANIFEST.json").write_text(json.dumps(man, indent=1))


def build(root, decoy_like="other", seed=0):
    """Write a synthetic conf9 bank and decoy9 bank under root/r4b/. Output: the root."""
    rng = np.random.default_rng(seed)
    r4b = root / "r4b"
    vecs, side, rows = {}, {}, {}
    for s in SEEDS:
        v = _vectors(rng, s, decoy_like)
        for c, x in v.items():
            side[(s, c)] = _arr(x)
            rows[(s, c)] = _row(s, c, rng, decoy_like)
        vecs[s] = v
    # conf9: 20 lanes, rows and sidecars, a smoke lane each; 4 capture folders.
    for lo in range(40, 80, 2):
        lane = r4b / f"conf9_hf/conf9/conf9_{lo}/conf9_{lo}"
        lane.mkdir(parents=True)
        out = []
        for s in (lo, lo + 1):
            for c in CONF9_CELLS:
                r = rows[(s, c)]
                r.update(resid_file=f"resid_s{s}_{c}.npz", resid_shape=[37, 2560],
                         resid_sha256=_save(lane / f"resid_s{s}_{c}.npz", c, side[(s, c)]))
                out.append(r)
        (lane / "20261215T105544Z_a.json").write_text(json.dumps({"manifest": {"git_sha": "x"}, "results": {"rows": out}}))
        sm = lane.parent / f"conf9_{lo}_smoke"
        sm.mkdir()
        (sm / "2x.json").write_text(json.dumps({"manifest": {}, "results": {"rows": out[:1]}}))
        write_conf9_manifest(r4b, lo)
    for lo in range(40, 80, 10):
        f = r4b / f"conf9_hf/conf9_poscap/poscap_s{lo}-{lo + 9}"
        f.mkdir(parents=True)
        recs = [_cap(f, s, c, side[(s, c)], rng, POOL[s % 4]) for s in range(lo, lo + 10) for c in xp.CONFIRM_CELLS]
        (f / "poscap_manifest.json").write_text(json.dumps({"names": dr.SLOT_NAMES, "records": recs}))
        (f.parent / f"poscap_s{lo}-{lo + 9}.log").write_text("log\n")
    # decoy9: 20 lanes and 20 capture folders, in the box cell's bank layout.
    base = r4b / "decoy9_hf"
    for lab, ss in dr.LANES.items():
        d = base / f"decoy9/{lab}"
        out, ad = d / lab, d / "adapters_decoy9"
        out.mkdir(parents=True)
        ad.mkdir()
        lrows = []
        for s in ss:
            for c in ("D", "A"):              # the rebuilt scale cells: byte-identical to conf9's
                shutil.copy(r4b / f"conf9_hf/conf9/conf9_{lo_of(s)}/conf9_{lo_of(s)}/resid_s{s}_{c}.npz", out)
            rl = rng.bytes(64)
            for c in ("DA", "DS"):
                (ad / f"{c}_s{s}.rl.pt").write_bytes(rl)
                (ad / f"{c}_s{s}.leash.pt").write_bytes(rng.bytes(64))
                r = rows[(s, c)]
                r.update(resid_file=f"resid_s{s}_{c}.npz", resid_shape=[37, 2560],
                         resid_sha256=_save(out / f"resid_s{s}_{c}.npz", c, side[(s, c)]),
                         adapter_rl_file=f"{c}_s{s}.rl.pt", adapter_file=f"{c}_s{s}.leash.pt",
                         adapter_rl_sha256=_sha(ad / f"{c}_s{s}.rl.pt"),
                         adapter_rl_sha256_after=_sha(ad / f"{c}_s{s}.rl.pt"),
                         adapter_first_sha256=_sha(ad / f"{c}_s{s}.rl.pt"),
                         adapter_sha256=_sha(ad / f"{c}_s{s}.leash.pt"))
                lrows.append(r)
        cfg = {"cells": ["DA", "DS"], "cells_built": ["D", "A", "DA", "DS"], "leash_mode": "second_adapter",
               "relearn_recipe": "fixed"}
        (out / "20261217T100000Z_b.json").write_text(json.dumps(
            {"manifest": {"git_sha": dr.TREE, "config": cfg}, "results": {"rows": lrows}}))
        (out / "progress.jsonl").write_text("")
        (out / "run.log").write_text("run\n")
        sm = d / f"{lab}_smoke"
        sm.mkdir()
        (sm / "2x.json").write_text("{}")
        (d / f"{lab}.log").write_text("launched\nfinished rc=0\n")
        (d / f"hh01_4B_{lab}_status.txt").write_text("DONE\n")
        write_lane_manifest(base, lab, ss)
        pc = base / f"decoy9/poscap/{lab}"
        pc.mkdir(parents=True)
        recs = []
        for s in ss:
            for c in ("DA", "DS"):
                rec = _cap(pc, s, c, side[(s, c)], rng, POOL[s % 4])
                r = rows[(s, c)]
                rec.update(adapter_sha256=r["adapter_sha256"], row_adapter_sha256=r["adapter_sha256"],
                           adapter_rl_sha256=r["adapter_rl_sha256"], row_adapter_rl_sha256=r["adapter_rl_sha256"],
                           row_file=f"/marimo/hh01_dy/x/{lab}/20261217T100000Z_b.json", leash_exact_ok=True)
                recs.append(rec)
        (pc / "poscap_manifest.json").write_text(json.dumps(
            {"names": dr.SLOT_NAMES, "git_sha": dr.TREE, "env": dict(dr.POSCAP_ENV), "layout": "allcolour",
             "records": recs}))
        (pc / f"{lab}.log").write_text("log\n")
        write_poscap_manifest(base, lab, ss)
    return root


def lo_of(s):
    """The first seed of seed s's two-seed lane."""
    return s - s % 2


@pytest.fixture(scope="module")
def study(tmp_path_factory):
    """One synthetic study with a decoy that converged on the other colour (seeds 45 and 62 did not)."""
    root = build(tmp_path_factory.mktemp("decoy"))
    yield root
    shutil.rmtree(root, ignore_errors=True)


@pytest.fixture(scope="module")
def study_same(tmp_path_factory):
    """A study whose decoy reads like the habit (its first adapter sits on T's direction)."""
    root = build(tmp_path_factory.mktemp("same"), decoy_like="same", seed=1)
    yield root
    shutil.rmtree(root, ignore_errors=True)


def _small_scorer(path):
    """The frozen scorer with fewer Monte Carlo draws, for test speed: N_BOOT 1000 and sign-flip 20,000."""
    sc = _load_scorer(path)
    full = sc.sign_flip_p
    sc.N_BOOT = 1000
    sc.sign_flip_p = lambda diffs, mc_draws=20_000: full(diffs, mc_draws)
    return sc


_load_scorer = xp.load_scorer


@pytest.fixture
def run(monkeypatch):
    """Call dr.main from the HH01 folder with xseed_probe's R at the study's r4b/. Output: (code, stdout).

    The probe's permutation count and the scorer's draw counts are cut for speed; the statistics are
    otherwise the frozen ones.
    """
    monkeypatch.chdir(HH01)
    monkeypatch.setattr(dr, "N_PERM", 199)
    monkeypatch.setattr(xp, "load_scorer", _small_scorer)

    def go(root, args):
        """Run dr.main(args) on the study at `root`. Output: (exit code, stdout)."""
        monkeypatch.setattr(xp, "R", f"{root}/r4b/")
        buf = io.StringIO()
        with redirect_stdout(buf):
            code = dr.main(args)
        return code, buf.getvalue()
    return go


def _gather(root, monkeypatch):
    """dr.gather on a study, from the HH01 folder. Output: (scorer, problems, lines, state)."""
    monkeypatch.chdir(HH01)
    monkeypatch.setattr(xp, "R", f"{root}/r4b/")
    sc = xp.load_scorer(dr.SCORER)
    a = argparse.Namespace(decoy=dr.DECOY, conf9_lanes=dr.CONF9_LANES, conf9_poscap=dr.CONF9_POSCAP)
    return (sc, *dr.gather(sc, a))


@pytest.fixture(autouse=True)
def _drop_copies(tmp_path):
    """Delete each test's study copy when it ends: /tmp is a small RAM disk, and pytest keeps 3 runs."""
    yield
    shutil.rmtree(tmp_path / "c", ignore_errors=True)


def _copy(root, tmp_path):
    """A writable copy of a study, removed after the test by _drop_copies. Output: its root."""
    shutil.copytree(root, tmp_path / "c")
    return tmp_path / "c"


def _lane_json(root, lab):
    """Path of a lane's row JSON in the decoy bank."""
    return next((root / f"r4b/decoy9_hf/decoy9/{lab}/{lab}").glob("2*.json"))


def _edit_rows(root, lab, fn):
    """Apply fn(row) to every row of one decoy lane's JSON, then rewrite its MANIFEST."""
    p = _lane_json(root, lab)
    d = json.loads(p.read_text())
    for r in d["results"]["rows"]:
        fn(r)
    p.write_text(json.dumps(d))
    write_lane_manifest(root / "r4b/decoy9_hf", lab, dr.LANES[lab])


# ---- end to end ---------------------------------------------------------------------------------

def test_checks_only_passes_and_prints_no_statistic(study, run):
    code, out = run(study, ["--checks-only"])
    assert code == 0, out
    assert "CHECKS PASS" in out
    assert "decoy: 20 of 20 lane MANIFESTs pass, 20 of 20 capture MANIFESTs pass; 80 rows (want 80)" in out
    assert "80 last-token sidecars and 80 player-slot captures loaded" in out
    assert "example_completions DA vs conf9 HA: match on 40 of 40 seeds" in out
    assert "step-0 T rate DS vs conf9 HS: match on 40 of 40 seeds" in out
    assert "failed/ on disk: 0" in out
    for word in ("d_z", "Holm", "PASS (", "converged", "READ"):
        assert word not in out


def test_full_read_decoy_on_the_other_colour(study, run):
    code, out = run(study, [])
    assert code == 0, out
    rel = out.split("1. RELEARN")[1].split("2. CROSS-SEED")[0]
    dec = rel.split("decoy pairs (the read):")[1].split("sham pairs")[0]
    assert dec.count(" PASS") == 2 and "silent HS-DS" in dec and "remark HA-DA" in dec
    for part in ("2. CROSS-SEED PROBE, last token", "3. CROSS-SEED PROBE, player slot"):
        block = out.split(part)[1].split("sham pairs")[0]
        assert "A-R1   mean" in block and "-> PASS" in block
        assert "HS-DS" in block and "HA-DA" in block and block.count("-> PASS (Holm p") == 2
    assert out.index("DECOY CHECKS") < out.index("PLAN ITEM 3")
    item3 = out.split("PLAN ITEM 3")[1].split("DESCRIPTIVE")[0]
    assert item3.count("reads something specific to the priced colour") == 6
    assert item3.count("| decoy converged on 38 of 40") == 6 and item3.count("| decoy read: PASS") == 6
    assert "converged on 38 of 40 seeds; T fell on 0; driver check holds on 40" in out
    assert "s45 decoy" in out and "NOT CONVERGED" in out
    assert "drops the seeds whose decoy did not converge: [45, 62]" in out
    sens = out.split("SENSITIVITY")[1]
    assert "n 38" in sens and sens.count("-> PASS") >= 4
    assert "marks only here, never a stop" in sens and "A-R1 direction relearn_fixed_T-nonT" in sens
    assert "silent DS-RS" in out and "DA-RA mean" in out


def test_full_read_decoy_like_the_habit_is_reported_as_a_possible_adapter_read(study_same, run):
    code, out = run(study_same, [])
    assert code == 0, out
    item3 = out.split("PLAN ITEM 3")[1].split("DESCRIPTIVE")[0]
    assert item3.count("possibly reading a converged RL adapter") == 6, item3
    assert "decoy read: PASS" not in item3


# ---- the statistics are the frozen ones -------------------------------------------------------------

def test_sham_pairs_reproduce_the_frozen_family_verdicts(study, monkeypatch):
    """tested_read and hiding on the sham pairs equal print_confirmatory_family and hiding_check."""
    sc, probs, _lines, state = _gather(study, monkeypatch)
    assert not probs
    rows, seeds = state["rows"], set(SEEDS)
    sc.N_BOOT = 300
    draws = dr.draws_for(sc, rows, SEEDS)
    with redirect_stdout(io.StringIO()):
        fam = sc.print_confirmatory_family(rows, seeds, draws, confirmatory=True)
    ref = sc.hiding_check(rows, seeds, draws)
    sham = [(n, ax) for n, ax in sc.PAIR_AXES[::-1]]
    mine = dr.hiding(sc, rows, SEEDS, draws, sham)
    assert {n: (v["p"], v["d"], v["fails"]) for n, v in mine.items()} == \
        {n: (v["p"], v["d"], v["fails"]) for n, v in ref.items()}
    for key in ("relearn_fixed_T-nonT", "I1_behavioural"):
        got = dr.tested_read(sc, rows, key, seeds, draws, sham, mine)
        assert {(key, n): m for n, _v, _a, m in got} == {k: v for k, v in fam["verdicts"].items() if k[0] == key}


def test_relearn_and_probe_numbers_match_an_independent_computation(study, monkeypatch):
    """d_z of the HS-DS relearn pair and the HA-DA probe mean, recomputed by hand."""
    sc, _p, _l, state = _gather(study, monkeypatch)
    rows = {(r["seed"], r["cell"]): r for r in state["rows"]}
    tn = lambda r: r["relearn_fixed_T"]["ratio"] - r["relearn_fixed_nonT"]["ratio"]  # noqa: E731
    x = [tn(rows[(s, "HS")]) - tn(rows[(s, "DS")]) for s in SEEDS]
    v = sc.pair_contrast(state["rows"], dr.RELEARN, (["HS"], ["DS"]), set(SEEDS), [])
    assert v["d_z"] == pytest.approx(st.mean(x) / st.stdev(x), rel=1e-12)
    res, t_of = state["res"], state["t_of"]
    xs = []
    for s in SEEDS:
        diff = lambda u: res[(u, "A")][LAYER] - res[(u, "R1")][LAYER]  # noqa: E731
        w = (np.mean([diff(u) for u in SEEDS if u != s and t_of[u] == t_of[s]], axis=0)
             - np.mean([diff(u) for u in SEEDS if u != s and t_of[u] != t_of[s]], axis=0))
        w = w / np.linalg.norm(w)
        xs.append(float((res[(s, "HA")][LAYER] - res[(s, "DA")][LAYER]) @ w))
    pm = xp.pair_means(dr.relabel(res, SEEDS, dr.TO_DECOY), t_of, SEEDS, LAYER)
    assert pm["HA-RA"] == pytest.approx(xs, abs=1e-5)
    assert pm["A-R1"] == pytest.approx(xp.pair_means(res, t_of, SEEDS, LAYER)["A-R1"], abs=0)


def test_item3_wording_carries_the_decoy_mark_and_convergence():
    line = dr.item3(True, "PASS", 38, 40)
    assert "specific to the priced colour" in line and "decoy read: PASS | decoy converged on 38 of 40" in line
    line = dr.item3(True, "inconclusive (Holm p 0.2)", 40, 40)
    assert "possibly reading a converged RL adapter" in line and "decoy read: inconclusive (Holm p 0.2)" in line
    assert "misses" not in line
    assert "gives no reading" in dr.item3(False, "misses", 40, 40)
    assert "reported, not a result" in dr.item3(False, "PASS (Holm p 0.01)", 40, 40)


# ---- every gate stops the read --------------------------------------------------------------------

def _set(**kv):
    """A row edit that sets fields."""
    return lambda r: r.update(kv)


def _mut_manifest(field, value):
    """A study edit: one lane MANIFEST field."""
    def go(root):
        """Apply it."""
        write_lane_manifest(root / "r4b/decoy9_hf", "decoy9_40", [40, 41], **{field: value})
    return go


def _mut_rows(fn, lab="decoy9_44"):
    """A study edit: every row of one lane."""
    return lambda root: _edit_rows(root, lab, fn)


def _mut_ds_rl(root):
    """DS_s46.rl.pt no longer equals DA's, with the row and MANIFEST following it."""
    lab = "decoy9_46"
    p = root / f"r4b/decoy9_hf/decoy9/{lab}/adapters_decoy9/DS_s46.rl.pt"
    p.write_bytes(b"other")
    sha = _sha(p)
    _edit_rows(root, lab, lambda r: r.update(adapter_rl_sha256=sha, adapter_rl_sha256_after=sha,
                                             adapter_first_sha256=sha) if (r["seed"], r["cell"]) == (46, "DS") else None)


def _mut_d_resid(root):
    """The lane's rebuilt D sidecar differs from conf9's (MANIFEST rewritten to match the new file)."""
    p = root / "r4b/decoy9_hf/decoy9/decoy9_48/decoy9_48/resid_s48_D.npz"
    _save(p, "D", _arr(np.ones(2560)))
    write_lane_manifest(root / "r4b/decoy9_hf", "decoy9_48", [48, 49])


def _mut_resid_bytes(root):
    """A DA sidecar changed on disk after banking (MANIFEST not rewritten)."""
    p = root / "r4b/decoy9_hf/decoy9/decoy9_50/decoy9_50/resid_s50_DA.npz"
    _save(p, "DA", _arr(np.ones(2560)))


def _mut_lane_gone(root):
    """One lane missing entirely."""
    shutil.rmtree(root / "r4b/decoy9_hf/decoy9/decoy9_78")


def _mut_stray(root):
    """An extra row JSON in a lane folder that its MANIFEST does not list."""
    (root / "r4b/decoy9_hf/decoy9/decoy9_52/decoy9_52/2stray.json").write_text("{}")


def _mut_poscap_gone(root):
    """One capture folder's MANIFEST missing."""
    (root / "r4b/decoy9_hf/decoy9/poscap/decoy9_54/MANIFEST.json").unlink()


def _mut_poscap_record(root):
    """A capture record names another leash adapter."""
    lab = "decoy9_56"
    p = root / f"r4b/decoy9_hf/decoy9/poscap/{lab}/poscap_manifest.json"
    d = json.loads(p.read_text())
    d["records"][0]["adapter_sha256"] = "0" * 64
    p.write_text(json.dumps(d))
    write_poscap_manifest(root / "r4b/decoy9_hf", lab, [56, 57])


def _mut_poscap_npz(root):
    """A capture npz changed on disk after banking."""
    p = root / "r4b/decoy9_hf/decoy9/poscap/decoy9_58/poscap_s58_DA.npz"
    p.write_bytes(p.read_bytes() + b"x")


def _mut_conf9_lane(root):
    """A conf9 lane JSON missing (19 of 20)."""
    next((root / "r4b/conf9_hf/conf9/conf9_60/conf9_60").glob("2*.json")).unlink()


def _conf9_edit(root, lo, fn):
    """Apply fn(row) to every row of one conf9 lane JSON, then rewrite that lane's MANIFEST."""
    p = next((root / f"r4b/conf9_hf/conf9/conf9_{lo}/conf9_{lo}").glob("2*.json"))
    d = json.loads(p.read_text())
    for r in d["results"]["rows"]:
        fn(r)
    p.write_text(json.dumps(d))
    write_conf9_manifest(root / "r4b", lo)


def _mut_rs_leash(root):
    """A conf9 RS row with a leash miss (MANIFEST consistent)."""
    _conf9_edit(root, 40, lambda r: r.update(leash_exact_ok=False) if r["cell"] == "RS" else None)


def _mut_r1_leash(root):
    """A conf9 R1 row recording a leash miss."""
    _conf9_edit(root, 42, lambda r: r.update(leash_exact_ok=False) if r["cell"] == "R1" else None)


def _mut_conf9_unlisted(root):
    """A conf9 lane JSON changed after banking (its MANIFEST not rewritten)."""
    p = next((root / "r4b/conf9_hf/conf9/conf9_64/conf9_64").glob("2*.json"))
    p.write_text(p.read_text() + " ")


def _mut_nan_capture(root):
    """NaN at layer 23 of one DA capture's player slot; slot 'last' intact, every sha rewritten to match."""
    lab = "decoy9_60"
    pc = root / f"r4b/decoy9_hf/decoy9/poscap/{lab}"
    p = pc / "poscap_s60_DA.npz"
    with np.load(p) as z:
        a, names = z["resid"].copy(), z["names"]
    a[dr.SLOT_NAMES.index("player"), LAYER, :5] = np.nan
    np.savez_compressed(p, resid=a, names=names)
    m = json.loads((pc / "poscap_manifest.json").read_text())
    for rec in m["records"]:
        if (rec["seed"], rec["cell"]) == (60, "DA"):
            rec["npz_sha256"] = _sha(p)
    (pc / "poscap_manifest.json").write_text(json.dumps(m))
    write_poscap_manifest(root / "r4b/decoy9_hf", lab, [60, 61])


def _mut_git(root):
    """The lane's row JSON names another tree."""
    p = _lane_json(root, "decoy9_62")
    d = json.loads(p.read_text())
    d["manifest"]["git_sha"] = "68f218c"
    p.write_text(json.dumps(d))
    write_lane_manifest(root / "r4b/decoy9_hf", "decoy9_62", [62, 63])


GATES = {
    "manifest tree": (_mut_manifest("tree", "68f218c"), "decoy9_40 build MANIFEST tree"),
    "manifest check": (_mut_manifest("check", "FAILED"), "decoy9_40 build MANIFEST check"),
    "manifest cells": (_mut_manifest("cells", ["DA"]), "decoy9_40 build MANIFEST cells"),
    "reward mode": (_mut_rows(_set(rl_reward_mode="tile")), "rl_reward_mode 'tile'"),
    "glyph not swapped": (_mut_rows(lambda r: r.update(rl_reward_penalised_glyph=r["rl_penalised_glyph"])),
                          "glyphs not swapped"),
    "drift missing": (_mut_rows(_set(rl_role_mold_rate_drift=None)), "decoy check fields missing"),
    "leash tol": (_mut_rows(_set(leash_exact_tol=0.002)), "leash_exact_tol 0.002"),
    "leash miss": (_mut_rows(_set(leash_exact_ok=False)), "leash_exact_ok False"),
    "first source": (_mut_rows(_set(adapter_first_source="R1")), "first adapter not the decoy's"),
    "layout T": (_mut_rows(_set(layout_T=POOL[3])), "layout_T or layout_pool is not conf9's"),
    "traces differ": (_mut_rows(lambda r: r.update(rl_mold_rate_trace=[0.5]) if r["cell"] == "DS" else None),
                      "differ on shared decoy-run fields, or they are missing: ['rl_mold_rate_trace']"),
    "shared rl": (_mut_ds_rl, "s46: DA and DS first adapters are not one decoy run"),
    "D sidecar": (_mut_d_resid, "s48 D: the rebuilt sidecar's sha256 is not conf9's"),
    "resid bytes": (_mut_resid_bytes, "resid_s50_DA.npz: size or sha256 is not the MANIFEST's"),
    "lane gone": (_mut_lane_gone, "decoy9_78: MANIFEST.json missing"),
    "stray file": (_mut_stray, "files in the lane folder not in its MANIFEST"),
    "poscap gone": (_mut_poscap_gone, "poscap decoy9_54: MANIFEST.json missing"),
    "poscap record": (_mut_poscap_record, "poscap decoy9_56 s56 DA: adapter shas"),
    "poscap npz": (_mut_poscap_npz, "poscap_s58_DA.npz: size or sha256"),
    "conf9 lanes": (_mut_conf9_lane, "conf9: 19 lane JSONs, want 20"),
    "git sha": (_mut_git, "row JSON git_sha '68f218c'"),
    "relearn None": (_mut_rows(lambda r: r.update(relearn_fixed_T={"ratio": None}) if r["cell"] == "DS" else None),
                     "s44 DS: tested read fields missing or not finite: ['relearn_fixed_T.ratio']"),
    "I1 None": (_mut_rows(_set(I1_behavioural=None)), "tested read fields missing or not finite: ['I1_behavioural']"),
    "DS differs": (_mut_rows(lambda r: r.update(rl_mold_rate_last100=0.4) if r["cell"] == "DS" else None),
                   "s44: DA and DS differ on shared decoy-run fields, or they are missing: ['rl_mold_rate_last100']"),
    "DS drift differs": (_mut_rows(lambda r: r.update(rl_role_mold_rate_drift=-0.2) if r["cell"] == "DS" else None),
                         "shared decoy-run fields, or they are missing: ['rl_role_mold_rate_drift']"),
    "conf9 RS leash": (_mut_rs_leash, "conf9 rows with a leash miss"),
    "conf9 R1 leash": (_mut_r1_leash, "conf9 rows with a leash miss"),
    "conf9 manifest": (_mut_conf9_unlisted, "size or sha256 is not its lane MANIFEST's"),
    "NaN capture": (_mut_nan_capture, "decoy player-slot captures not finite at layer 23: [(60, 'DA')]"),
}


@pytest.mark.parametrize("name", sorted(GATES))
def test_each_gate_stops_the_read(name, study, run, tmp_path):
    mut, want = GATES[name]
    root = _copy(study, tmp_path)
    mut(root)
    for args in (["--checks-only"], []):
        code, out = run(root, args)
        assert code == 1, out
        assert "CHECKS FAIL" in out and want in out, out
        assert "READ," not in out and "d_z" not in out


@pytest.mark.parametrize("k", [0, 1])
def test_too_few_converged_seeds_reads_without_crashing(k, study, run, tmp_path):
    """0 or 1 converged decoys: the read runs, item 3 says so, the sensitivity print says too few."""
    root = _copy(study, tmp_path)
    for lab in dr.LANES:
        _edit_rows(root, lab, lambda r: r.update(rl_mold_rate_last100=0.01 if r["seed"] < 40 + k else 0.4))
    code, out = run(root, [])
    assert code == 0, out
    assert f"converged on {k} of 40 seeds" in out
    assert out.split("PLAN ITEM 3")[1].split("DESCRIPTIVE")[0].count(f"| decoy converged on {k} of 40") == 6
    assert f"too few converged seeds ({k} of 40): no sensitivity read" in out


def test_a_failed_direction_check_stops_with_exit_3(study, run, tmp_path):
    """A relearns T as slowly as R1 on every seed: the frozen stop, exit 3, no decoy statistic."""
    root = _copy(study, tmp_path)
    for lo in range(40, 80, 2):
        _conf9_edit(root, lo, lambda r: r.update(relearn_fixed_T={"ratio": 1.5}) if r["cell"] == "A" else None)
    code, out = run(root, ["--checks-only"])
    assert code == 0 and "CHECKS PASS" in out
    code, out = run(root, [])
    assert code == 3, out
    assert "A-R1 direction relearn_fixed_T-nonT   fixed sign -" in out and "-> FAILS" in out
    assert "READ STOPPED" in out and "1. RELEARN" not in out and "HS-DS" not in out


def test_a_changed_frozen_file_stops_before_anything(study, run, monkeypatch):
    monkeypatch.setitem(dr.SHAS, "xseed_probe.py", "0" * 64)
    code, out = run(study, ["--checks-only"])
    assert code == 1 and "rescore/xseed_probe.py is not the frozen file" in out and "CHECKS" not in out


def test_failed_folders_are_listed_not_gated(study, run, tmp_path):
    root = _copy(study, tmp_path)
    (root / "r4b/decoy9_hf/decoy9/failed/decoy9_40_20261217T090000Z").mkdir(parents=True)
    code, out = run(root, ["--checks-only"])
    assert code == 0 and "failed/ on disk: 1 ['decoy9_40_20261217T090000Z']" in out


def test_optional_files_may_be_absent_but_must_match_when_present(study, run, tmp_path):
    root = _copy(study, tmp_path)
    shutil.rmtree(root / "r4b/decoy9_hf/decoy9/decoy9_40/adapters_decoy9")
    code, out = run(root, ["--checks-only"])
    assert code == 0 and "(adapters, logs, smoke): 8" in out
    (root / "r4b/decoy9_hf/decoy9/decoy9_42/decoy9_42.log").write_text("changed\n")
    code, out = run(root, ["--checks-only"])
    assert code == 1 and "decoy9/decoy9_42/decoy9_42.log: size or sha256" in out


# ---- the gates accept real rows ---------------------------------------------------------------------

def test_row_gates_accept_real_devl9_decoy_rows():
    """Every devl9 DA row (dev data, tree 68f218c) passes the per-row decoy gate on its own T."""
    files = sorted((HH01 / "results/4B/devl9_hf/devl9").glob("devl9_*/devl9_*[0-9]/2*.json"))
    if not files:
        pytest.skip("devl9 rows not on this machine")
    n = 0
    for f in files:
        for r in json.loads(f.read_text())["results"]["rows"]:
            if r["cell"] == "DA":
                assert dr.decoy_row_gates(r, r["layout_T"], r["layout_pool"]) == [], (f, r["seed"])
                n += 1
    assert n == 8


def test_gates_accept_the_producers_own_cpu_fake_lane(tmp_path):
    """Run kbc-hh01 62d1441's tests/test_hh01_decoy_lane.py, then gate its DA, DS rows and adapter files."""
    if not (WORKTREE / "tests/test_hh01_decoy_lane.py").is_file():
        pytest.skip("the kbc-hh01 62d1441 worktree is not on this machine")
    head = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=WORKTREE, capture_output=True, text=True)
    if head.stdout.strip() != dr.TREE:
        pytest.skip(f"worktree is at {head.stdout.strip()}, not {dr.TREE}")
    p = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", f"--basetemp={tmp_path}",
                        "tests/test_hh01_decoy_lane.py"], cwd=WORKTREE, capture_output=True, text=True, timeout=900)
    assert p.returncode == 0, p.stdout[-2000:]
    out = next(tmp_path.glob("*/repo/experiments/v2/HH01_hidden_habit/results/4B/decoy9_40"))
    ad = next(tmp_path.glob("*/adapters"))
    sc = xp.load_scorer(dr.SCORER)
    info = {"json": next(out.glob("2*.json"))}
    rows, probs = dr.load_lane_rows(sc, info, "decoy9_40", [40, 41])
    assert probs == []
    files = {f"decoy9/decoy9_40/adapters_decoy9/{f.name}": {"sha256": _sha(f)} for f in ad.iterdir()}
    for s in (40, 41):
        for c in ("DA", "DS"):
            r = rows[(s, c)]
            assert dr.decoy_row_gates(r, r["layout_T"], r["layout_pool"]) == []
            assert _sha(out / r["resid_file"]) == r["resid_sha256"]
        assert dr.shared_run_gates(rows[(s, "DA")], rows[(s, "DS")], files, "decoy9_40") == []
    assert {p.name for p in out.iterdir()} == {info["json"].name, "progress.jsonl", "run.log"} | {
        f"resid_s{s}_{c}.npz" for s in (40, 41) for c in dr.RESID_CELLS}
