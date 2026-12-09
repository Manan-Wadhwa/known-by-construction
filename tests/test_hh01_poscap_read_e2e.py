"""Synthetic end-to-end checks of poscap_read main(): exact reproduction, swapped slots refused, box tolerance, pc-blind best pick, tie rule."""
import hashlib, importlib.util, io, json, contextlib, sys
from pathlib import Path
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("pr", ROOT / "experiments/v2/HH01_hidden_habit/rescore/poscap_read_2026-12-09.py")
P = importlib.util.module_from_spec(spec); spec.loader.exec_module(P)
xp = P.xp
D = 32


def synth(seeds, rng, sig=1.0):
    """Sidecar-like residuals with a T-specific A-R1 direction, and captures with 7 slots."""
    dirs = {g: rng.standard_normal(D) for g in P.POOL_A}
    res, cap = {}, {}
    for s in seeds:
        base = rng.standard_normal((37, D))
        t = P.POOL_A[s % 4]
        a = base + sig * dirs[t][None] * (0.5 + rng.random()) + 0.7 * rng.standard_normal((37, D))
        r = base + 0.7 * rng.standard_normal((37, D))
        for c, v in (("A", a), ("R1", r)):
            v16 = v.astype(np.float16).astype(np.float32)
            res[(s, c)] = v16
            other = rng.standard_normal((6, 37, D)).astype(np.float16).astype(np.float32)
            cap[(s, c)] = np.concatenate([v16[None], other])
    return res, cap


def refs(here, res_ak, res_pc):
    """Write layer and gate reference files the way xseed_probe prints them."""
    ak, pc = P.SEEDS["ak"], P.SEEDS["pc"]
    t_ak = {s: P.POOL_A[s % 4] for s in ak}; t_pc = {s: P.POOL_A[s % 4] for s in pc}
    lines = [f"  layer {l:2d}  A-R1 d_z {xp.d_z(xp.scores(res_ak, t_ak, ak, l), ak):+.3f}" for l in range(1, 37)]
    (here / "xseed_probe_layer_2026-12-09.txt").write_text("hdr\n" + "\n".join(lines) + "\n")
    sco = xp.scores(res_pc, t_pc, pc, 23)
    m, p, hits = xp.perm_test(res_pc, t_pc, pc, 23, sco)
    (here / "xseed_probe_gate_2026-12-09.txt").write_text(
        f"cross-seed probe gate, pc 180-195, layer 23 (PLAN cb1544c): mean A-R1 {m:+.4f}, "
        f"T-label permutation p {p:.4f} (hits {hits} of {xp.N_PERM} shuffles) -> PASS; "
        f"descriptive: d_z {xp.d_z(sco, pc):+.3f}, d +0.5, n 16\n")
    return m, p, hits


@pytest.fixture
def world(tmp_path, monkeypatch):
    rng = np.random.default_rng(3)
    res_ak, cap_ak = synth(P.SEEDS["ak"], rng)
    res_pc, cap_pc = synth(P.SEEDS["pc"], rng)
    monkeypatch.setattr(xp, "N_PERM", 300)
    g = refs(tmp_path, res_ak, res_pc)
    monkeypatch.setattr(P, "HERE", tmp_path)
    monkeypatch.setattr(xp, "frozen_layer", lambda: 23)
    monkeypatch.setattr(xp, "load_scorer", lambda p: None)
    res = {"allkinds": res_ak, "pcpilot": res_pc}
    monkeypatch.setattr(xp, "load_set", lambda sc, run, seeds: (res[run], {s: {"layout_T": P.POOL_A[s % 4]} for s in seeds}))
    monkeypatch.setattr(sys, "argv", ["x", "scorer"])
    caps = {"ak": cap_ak, "pc": cap_pc}
    monkeypatch.setattr(P, "load_poscap", lambda kind, seeds: caps[kind])
    return caps, g


def run():
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        P.main()
    return out.getvalue()


def test_exact_passes(world):
    caps, g = world
    out = run()
    assert "bit-exact" in out and "exact to the printed digits" in out
    assert f"{g[2]:6d}" in out.split("(b)")[1]


def test_swapped_slot_ak_fails(world):
    caps, _ = world
    for k in caps["ak"]:
        caps["ak"][k] = caps["ak"][k][[1, 0, 2, 3, 4, 5, 6]]
    with pytest.raises(AssertionError, match="box tolerance"):
        run()


def test_swapped_slot_pc_only_fails(world):
    caps, _ = world
    for k in caps["pc"]:
        caps["pc"][k] = caps["pc"][k][[5, 1, 2, 3, 4, 0, 6]]
    with pytest.raises(AssertionError, match="box tolerance"):
        run()


def test_scaled_slot0_beyond_box_tolerance_is_refused(world):
    """Slot 0 off by 0.2 % (twice the box's rtol 1e-3) is refused before any read."""
    caps, _ = world
    for kind in caps:
        for k in caps[kind]:
            caps[kind][k] = caps[kind][k].copy(); caps[kind][k][0] *= 1.002
    with pytest.raises(AssertionError, match="box tolerance"):
        run()


def test_best_pick_ignores_pc(world):
    caps, _ = world
    a = run().split("best (slot, layer) on 196-211:")[1].splitlines()[0]
    rng = np.random.default_rng(9)
    for k in caps["pc"]:
        caps["pc"][k] = caps["pc"][k].copy(); caps["pc"][k][1:] = rng.standard_normal(caps["pc"][k][1:].shape)
    b = run().split("best (slot, layer) on 196-211:")[1].splitlines()[0]
    assert a == b


def test_tie_break_key():
    dz = np.zeros((7, 36)); dz[3, 9] = dz[2, 9] = dz[1, 20] = 1.0  # tie at layer 10 (slots 2, 3) and layer 21
    k, l = max(((k, l) for k in range(7) for l in range(1, 37)), key=lambda kl: (dz[kl[0], kl[1] - 1], -kl[1], -kl[0]))
    assert (k, l) == (2, 10)


def test_manifest_lists_unpulled_npz(tmp_path):
    """Manifest pulled before an npz: loader should give its SystemExit, not a traceback."""
    d = tmp_path / "lease7_box1" / "poscap_ak_box1"; d.mkdir(parents=True)
    recs = [{"seed": 196, "cell": "A", "T": P.POOL_A[0], "npz": "poscap_s196_A.npz", "npz_sha256": "x",
             "sidecar_check": {"ok": True}}]
    (d / "poscap_manifest.json").write_text(json.dumps({"records": recs}))
    with pytest.raises(SystemExit):
        P.load_poscap("ak", [196], root=f"{tmp_path}/")
