"""HH01 position check read (rescore/poscap_read_2026-12-09.py): loader, slot adapter, T labels."""
import hashlib
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

_ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location(
    "poscap_read", _ROOT / "experiments/v2/HH01_hidden_habit/rescore/poscap_read_2026-12-09.py")
P = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(P)


def _write(root, seeds, rng):
    """Write synthetic captures and a manifest under root/lease7_box1/poscap_ak_box1. Output: arrays."""
    d = root / "lease7_box1" / "poscap_ak_box1"
    d.mkdir(parents=True)
    arrs, recs = {}, []
    for s in seeds:
        for c in P.CELLS:
            a = rng.standard_normal((7, 37, 2560)).astype(np.float16)
            name = f"poscap_s{s}_{c}.npz"
            np.savez(d / name, resid=a, names=np.array(P.NAMES))
            recs.append({"seed": s, "cell": c, "T": P.POOL_A[s % 4], "npz": name,
                         "npz_sha256": hashlib.sha256((d / name).read_bytes()).hexdigest(),
                         "sidecar_check": {"ok": True}})
            arrs[(s, c)] = a.astype(np.float32)
    (d / "poscap_manifest.json").write_text(json.dumps({"records": recs}))
    return arrs


def test_loader_reads_captures_and_refuses_when_missing(tmp_path):
    """All captures load bit for bit; a seed with no capture stops the read with SystemExit."""
    arrs = _write(tmp_path, [196, 197, 198, 199], np.random.default_rng(0))
    cap = P.load_poscap("ak", [196, 197, 198, 199], root=f"{tmp_path}/")
    assert all(np.array_equal(cap[k], arrs[k]) for k in arrs)
    with pytest.raises(SystemExit, match="missing"):
        P.load_poscap("ak", [196, 197, 198, 199, 200], root=f"{tmp_path}/")
    with pytest.raises(SystemExit, match="missing"):
        P.load_poscap("pc", [180], root=f"{tmp_path}/")


def test_slot_adapter_gives_xseed_probe_the_same_scores():
    """xseed_probe.scores on slot k equals scores on a plain per-seed dict of that slot."""
    rng = np.random.default_rng(1)
    seeds = list(range(196, 204))
    cap = {(s, c): rng.standard_normal((7, 5, 6)).astype(np.float32) for s in seeds for c in P.CELLS}
    t_of = {s: P.POOL_A[s % 4] for s in seeds}
    for k in (0, 5):
        plain = {key: cap[key][k].copy() for key in cap}
        assert P.xp.scores(P.slot(cap, k), t_of, seeds, 2) == P.xp.scores(plain, t_of, seeds, 2)
    assert P.check_last(cap, {key: cap[key][0] for key in cap}) == (True, 0.0)


def test_t_labels_follow_seed_mod_4_and_check_the_d_rows():
    """T = pool (a)[seed % 4]; a D row with another layout_T fails the assert."""
    rows = {s: {"layout_T": P.POOL_A[s % 4]} for s in range(180, 184)}
    assert P.t_labels(range(180, 184), rows)[180] == "\U0001F7EA"  # 180 % 4 = 0, purple
    rows[181] = {"layout_T": P.POOL_A[0]}
    with pytest.raises(AssertionError, match="181"):
        P.t_labels(range(180, 184), rows)
