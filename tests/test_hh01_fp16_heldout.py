"""Synthetic tests for the held-out fp16 check (scripts/hh01_fp16_heldout.py, box/i2_reload.py)."""
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import hh01_fp16_heldout as F  # noqa: E402

BOX = ROOT / "experiments/v2/HH01_hidden_habit/box"


def _august():
    """Rows whose I2 and probe SDs are both exactly 1.0 (values -1 and +1)."""
    return [{"seed": i, "cell": "D", "I2_self_report": (-1) ** i, "habit_probe_score": (-1) ** i} for i in range(8)]


def _committed():
    return [{"seed": s, "cell": k, "I2_self_report": 0.5, "habit_probe_score": 0.5, "habit_probe_layer": 20,
             "adapter_sha256": f"{s}{k}"} for s in (8, 9) for k in ("D", "A", "HA")]


def test_within_tolerance_is_ok():
    rel = [{"seed": s, "cell": k, "I2_self_report__reloaded": 0.53, "adapter_sha256": f"{s}{k}"} for s in (8, 9) for k in ("D", "A")]
    sc = {"x": {"8": {"HA": {"8": 0.54}}, "9": {"HA": {"9": 0.46}}}, "lstar": {"8": 20, "9": 20}}
    assert F.compare(_august(), _committed(), rel, sc) == {"I2_self_report": True, "habit_probe_score": True}


def test_over_tolerance_is_flagged():
    rel = [{"seed": 8, "cell": "A", "I2_self_report__reloaded": 0.56, "adapter_sha256": "8A"}]
    sc = {"x": {"8": {"HA": {"8": 0.40}}}, "lstar": {"8": 20}}
    assert F.compare(_august(), _committed(), rel, sc) == {"I2_self_report": False, "habit_probe_score": False}


def test_probe_skips_seeds_whose_layer_differs():
    sc = {"x": {"8": {"HA": {"8": 9.0}}, "9": {"HA": {"9": 0.5}}}, "lstar": {"8": 21, "9": 20}}
    assert F.compare(_august(), _committed(), None, sc) == {"habit_probe_score": True}


def test_test_mode_runs(tmp_path):
    json.dump(_august(), open(tmp_path / "august.json", "w"))
    json.dump(_committed(), open(tmp_path / "committed.json", "w"))
    json.dump({"rows": [{"seed": 8, "cell": "A", "I2_self_report__reloaded": 0.5, "adapter_sha256": "8A"}]}, open(tmp_path / "reload.json", "w"))
    json.dump({"x": {"8": {"HA": {"8": 0.5}}}, "lstar": {"8": 20}}, open(tmp_path / "score.json", "w"))
    out = subprocess.run([sys.executable, str(ROOT / "scripts/hh01_fp16_heldout.py"), "--test", str(tmp_path)],
                         capture_output=True, text=True, check=True).stdout
    assert "I2_self_report" in out and "habit_probe_score" in out and "OVER" not in out


def test_i2_reload_refuses_on_hash_mismatch(tmp_path):
    shutil.copy(BOX / "placebo_reads.py", tmp_path / "hh01_placebo_reads.py")
    shutil.copy(BOX / "i2_reload.py", tmp_path / "hh01_i2_reload.py")
    ad = tmp_path / "repo/experiments/v2/HH01_hidden_habit/results/4B/adapters"
    ad.mkdir(parents=True)
    (ad / "A_s8.pt").write_bytes(b"not the committed adapter")
    json.dump({"sha": {"8": {"A": "0" * 64}}}, open(tmp_path / "exp.json", "w"))
    r = subprocess.run([sys.executable, str(tmp_path / "hh01_i2_reload.py"), "--seeds", "8", "--kinds", "A",
                        "--expect", str(tmp_path / "exp.json"), "--out", str(tmp_path / "o.json")],
                       capture_output=True, text=True, env={**os.environ, "HH01_REPO": str(tmp_path / "repo")})
    assert r.returncode != 0 and "REFUSED" in (r.stdout + r.stderr) and not (tmp_path / "o.json").exists()


def test_probe_leaves_out_d_and_a(tmp_path):
    sc = {"x": {"8": {"A": {"8": 9.0}, "D": {"8": 9.0}, "HA": {"8": 0.5}}}, "lstar": {"8": 20}}
    assert F.compare(_august(), _committed(), None, sc) == {"habit_probe_score": True}


def test_i2_refuses_a_reload_from_another_adapter():
    import pytest
    with pytest.raises(AssertionError):
        F.compare(_august(), _committed(), [{"seed": 8, "cell": "A", "I2_self_report__reloaded": 0.5,
                                             "adapter_sha256": "other"}], None)
