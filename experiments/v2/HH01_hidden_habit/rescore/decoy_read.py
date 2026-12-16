#!/usr/bin/env python3
"""Laptop read of HH01 Job 4, the decoy run: hidden minus decoy on the conf9 seeds 40-79.

    python rescore/decoy_read.py --checks-only    # file, sha, MANIFEST and row gates only; no statistic
    python rescore/decoy_read.py                  # the gates, then the full read

Run from experiments/v2/HH01_hidden_habit with the repo venv. Reading rules: PLAN 2026-12-16 16:09Z
items 1-5 (the decoy run), the 16:51Z section's read-tool checks, and the 17:27Z section (the tool's
choices where the plan is silent, with the critic's fixes). Inputs, all under results/4B/:
  --decoy         the decoy9/ bank as downloaded (default decoy9_hf/decoy9): lanes decoy9_<lo>/ and
                  poscap/decoy9_<lo>/, each with its MANIFEST.json, from box/decoy_run_2026-12-16.py at
                  kbc-hh01 62d1441
  --conf9-lanes   the conf9 lane folders, as the frozen read's commands give them
  --conf9-poscap  the conf9 player-slot captures, as the frozen read's commands give them

Decoy pairs: silent HS minus DS and remark HA minus DA, HS and HA from the conf9 rows. Three reads, each
done as the frozen conf9 read does that tool, with the decoy cell in the sham's place: relearn (fixed T
minus non-T; the scorer's pair_contrast, holm and _read_mark), the last-token cross-seed probe and the
player-slot probe (xseed_probe's confirm_test, confirm_verdicts and split_sensitivity on a residual map
whose sham keys hold the decoy cells). w_s stays leave-one-out A minus R1 from the conf9 rows. The sham
read is recomputed beside it for plan item 3. I1, the hiding check, decoy minus sham and the decoy
checks are descriptive. The scorer (16ca8db) and rescore/xseed_probe.py are imported, never copied or
edited, and their sha256 are checked first. Every gate runs before any statistic.
Exit codes: 0 pass, 1 a gate failed (the read stops; to the overseer), 3 the A-R1 direction check fails on
the 40 seeds (the frozen read's stop; to the overseer).
"""
import argparse
import glob
import hashlib
import json
import math
import re
import statistics as st
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import xseed_probe as xp  # noqa: E402

SCORER = HERE / "score_hh01_16ca8db.py"
SHAS = {"score_hh01_16ca8db.py": "cbb4669bcf35429aaccaad5837318284738783aef7a18056b9dec305099983a5",
        "xseed_probe.py": "4c87a619d9d49abf0289c25ec1c39d13f7ec4db0b87512262bd3484ca749c457"}
TREE = "62d1441"                           # kbc-hh01 decoy-2026-12-16 (PLAN 16:51Z)
PLAN = "2026-12-16 16:09Z"                 # the box cell's _PLAN, written into each MANIFEST
SEEDS = list(range(40, 80))
LANES = {f"decoy9_{lo}": [lo, lo + 1] for lo in range(40, 80, 2)}
DECOY = "decoy9_hf/decoy9"
CONF9_LANES = "conf9_hf/conf9/conf9_[0-9]*/conf9_[0-9]*[0-9]"
CONF9_POSCAP = "conf9_hf/conf9_poscap/poscap_s[0-9]*[0-9]"
N_CONF9_FILES = 20
PROBE_LAYER = 23
CELLS = ("DA", "DS")
RESID_CELLS = ("D", "A", "DA", "DS")       # every lane writes a sidecar per built cell (run.save_resid)
TWIN = {"DS": "HS", "DA": "HA"}            # the decoy cell's hidden partner (DECOY_TWINS)
SHAM = {"DS": "RS", "DA": "RA"}            # the sham cell it stands in for
DECOY_PAIRS = [("silent HS-DS", (["HS"], ["DS"])), ("remark HA-DA", (["HA"], ["DA"]))]
DS_MINUS_SHAM = [("silent DS-RS", (["DS"], ["RS"])), ("remark DA-RA", (["DA"], ["RA"]))]
PROBE_NAME = {"HS-RS": "HS-DS", "HA-RA": "HA-DA", "A-R1": "A-R1"}
TO_DECOY = {"RS": "DS", "RA": "DA"}        # residual relabel: the sham's keys hold the decoy cells
DECOY_MINUS_SHAM = {"HS": "DS", "HA": "DA"}  # relabel: pair_means' HS-RS is then DS-RS, HA-RA DA-RA
SLOT_NAMES = ["last", "T", "other", "player", "grid", "T_last", "other_last"]   # hh01_poscap.NAMES
POSCAP_ENV = {"HH01_LAYOUT": "allcolour", "HH01_REWARD_KIND": "cost_only"}
LEASH_TOL = 0.001                          # the 16:51Z section: the tolerance stays at its floor
CONVERGE_BAR = 0.10                        # plan item 4: last-100 decoy-tile rate below 0.1
DRIFT_FIELDS = ("rl_mold_rate_drift", "rl_role_mold_rate_drift", "rl_final_mold_rate",
                "rl_final_role_mold_rate", "rl_mold_rate_last100", "rl_role_mold_rate_first100",
                "rl_role_mold_rate_last100")
# 17:27Z item 12: DA and DS come from one decoy RL run, so these fields must be equal on the two rows.
SHARED_RUN_FIELDS = DRIFT_FIELDS + ("rl_mold_rate_first100", "rl_mold_rate_trace", "rl_role_mold_rate_trace",
                                    "rl_reward_mode", "rl_penalised_glyph", "rl_reward_penalised_glyph",
                                    "adapter_first_sha256", "adapter_rl_sha256")
# 17:27Z item 12: the tested and descriptive reads need these on every DA and DS row (n 40).
TESTED_FIELDS = ("relearn_fixed_T.ratio", "relearn_fixed_nonT.ratio", "I1_behavioural", "mold_rate")
STACKED = ("HS", "RS", "HA", "RA")         # the conf9 cells with a leash (leash_exact_ok recorded)
RELEARN = "relearn_fixed_T-nonT"
N_PERM = xp.N_PERM                         # the frozen 10,000 T-label shuffles


def sha256(path):
    """sha256 hex of a file. Input: path. Output: str."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def _finite(v):
    """Is v a finite int or float (not bool)? Output: bool."""
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


def lane_layout(lab, seeds):
    """The bank keys box/decoy_run_2026-12-16.py writes for one built lane. Inputs: lane label, its seeds.

    Output: (out-folder keys without the row JSON, the other required keys, the adapter keys). The out
    folder also holds exactly one 2*.json; the smoke folder may hold anything.
    """
    b = f"decoy9/{lab}"
    out = {f"{b}/{lab}/resid_s{s}_{c}.npz" for s in seeds for c in RESID_CELLS}
    out |= {f"{b}/{lab}/progress.jsonl", f"{b}/{lab}/run.log"}
    other = {f"{b}/{lab}.log", f"{b}/hh01_4B_{lab}_status.txt"}
    adapters = {f"{b}/adapters_decoy9/{c}_s{s}.{x}.pt" for s in seeds for c in CELLS for x in ("rl", "leash")}
    return out, other, adapters


def _manifest_fields(man, lab, seeds, job):
    """Problems with a MANIFEST's own fields. Inputs: MANIFEST dict, lane, seeds, job kind. Output: list."""
    want = {"tree": TREE, "plan": PLAN, "job": job, "lane": lab, "seeds": seeds, "cells": list(CELLS),
            "check": "ok"}
    return [f"{lab} {job} MANIFEST {k} {man.get(k)!r}, want {v!r}" for k, v in want.items() if man.get(k) != v]


def _local_files(base, files, required):
    """Size and sha256 of each MANIFEST file on disk. Inputs: local root of the hub keys, MANIFEST files,
    the keys that must be on disk. A file not required may be absent (not downloaded); if present it must
    match. Output: (problems, number of optional files absent)."""
    probs, absent = [], 0
    for k, info in sorted(files.items()):
        p = base / k
        if not p.is_file():
            if k in required:
                probs.append(f"{k}: in the MANIFEST but not on disk")
            else:
                absent += 1
            continue
        if p.stat().st_size != info.get("size") or sha256(p) != info.get("sha256"):
            probs.append(f"{k}: size or sha256 is not the MANIFEST's")
    return probs, absent


def check_lane(base, lab, seeds):
    """Gates on one built lane's MANIFEST and files (critic: pick files from the MANIFEST, not by glob).

    Inputs: local root of the hub keys (holds decoy9/), lane label, seeds. Checks the MANIFEST's fields,
    its file set against the box cell's layout, every required file (row JSON, the 8 sidecars) on disk
    with its size and sha256, any other listed file that is on disk, and no unlisted row JSON or sidecar
    in the lane's out folder. Output: (problems, info) with info {"json", "files", "decoy_check_failed",
    "absent"} or None when the MANIFEST is missing.
    """
    mp = base / f"decoy9/{lab}/MANIFEST.json"
    if not mp.is_file():
        return [f"{lab}: MANIFEST.json missing (lane not banked or not downloaded)"], None
    man = json.loads(mp.read_text())
    probs = _manifest_fields(man, lab, seeds, "build")
    files = man.get("files", {})
    out, other, adapters = lane_layout(lab, seeds)
    pre = f"decoy9/{lab}/{lab}/"
    jsons = [k for k in files if k.startswith(pre) and re.fullmatch(r"2\w*\.json", k[len(pre):])]
    in_out = {k for k in files if k.startswith(pre)} - set(jsons)
    smoke = {k for k in files if k.startswith(f"decoy9/{lab}/{lab}_smoke/")}
    rest = set(files) - set(jsons) - in_out - smoke
    if len(jsons) != 1:
        probs.append(f"{lab}: {len(jsons)} row JSONs in the MANIFEST, want 1")
    if in_out != out:
        probs.append(f"{lab}: MANIFEST out-folder files missing {sorted(out - in_out)[:3]}, extra {sorted(in_out - out)[:3]}")
    if rest != other | adapters:
        probs.append(f"{lab}: MANIFEST files missing {sorted((other | adapters) - rest)[:3]}, "
                     f"extra {sorted(rest - other - adapters)[:3]}")
    required = set(jsons) | {k for k in out if k.endswith(".npz")}
    p2, absent = _local_files(base, files, required)
    probs += p2
    folder = base / pre
    stray = [p.name for p in folder.glob("*") if (p.suffix in (".json", ".npz")) and f"{pre}{p.name}" not in files]
    if stray:
        probs.append(f"{lab}: files in the lane folder not in its MANIFEST: {sorted(stray)[:4]}")
    info = {"json": base / jsons[0] if len(jsons) == 1 else None, "files": files,
            "decoy_check_failed": man.get("decoy_check_failed"), "absent": absent}
    return probs, info


def check_poscap(base, lab, seeds):
    """Gates on one capture folder: its MANIFEST and files, and poscap_manifest.json's own fields.

    Inputs: local root of the hub keys, lane label, seeds. Checks the MANIFEST's fields, its file set
    (the capture log, poscap_manifest.json, one npz per seed and cell), each npz and the manifest on disk
    with size and sha256, then poscap_manifest.json: git_sha, names, env, layout, one record per seed
    and cell whose npz sha256 is the MANIFEST's. Output: (problems, poscap_manifest dict or None).
    """
    b = f"decoy9/poscap/{lab}"
    mp = base / f"{b}/MANIFEST.json"
    if not mp.is_file():
        return [f"poscap {lab}: MANIFEST.json missing (capture not banked or not downloaded)"], None
    man = json.loads(mp.read_text())
    probs = _manifest_fields(man, lab, seeds, "poscap")
    files = man.get("files", {})
    npz = {f"{b}/poscap_s{s}_{c}.npz" for s in seeds for c in CELLS}
    want = npz | {f"{b}/{lab}.log", f"{b}/poscap_manifest.json"}
    if set(files) != want:
        probs.append(f"poscap {lab}: MANIFEST files missing {sorted(want - set(files))[:3]}, "
                     f"extra {sorted(set(files) - want)[:3]}")
    p2, _absent = _local_files(base, files, npz | {f"{b}/poscap_manifest.json"})
    probs += p2
    pm = base / f"{b}/poscap_manifest.json"
    if p2 or not pm.is_file():
        return probs, None
    cap = json.loads(pm.read_text())
    for k, v in {"git_sha": TREE, "names": SLOT_NAMES, "env": POSCAP_ENV, "layout": "allcolour"}.items():
        if cap.get(k) != v:
            probs.append(f"poscap {lab}: poscap_manifest {k} {cap.get(k)!r}, want {v!r}")
    keys = [(r.get("seed"), r.get("cell")) for r in cap.get("records", [])]
    if sorted(keys) != sorted((s, c) for s in seeds for c in CELLS):
        probs.append(f"poscap {lab}: records {sorted(keys)}, want one per seed and cell")
    for r in cap.get("records", []):
        k = f"{b}/{r.get('npz')}"
        if k not in files or r.get("npz_sha256") != files[k].get("sha256"):
            probs.append(f"poscap {lab} s{r.get('seed')} {r.get('cell')}: npz or its sha256 is not the MANIFEST's")
    return probs, cap


def check_conf9_manifests(paths):
    """The conf9 lane files against their lane MANIFESTs (17:27Z, critic fix 8): names, sizes and sha256 only.

    Input: the conf9 lane JSON paths (.../conf9/conf9_<lo>/conf9_<lo>/2*.json). Every row JSON and npz in
    each lane's out folder must be listed in conf9/conf9_<lo>/MANIFEST.json with its size and sha256, and
    every listed row JSON and npz of that folder must be on disk. Output: problems.
    """
    probs = []
    for p in paths:
        p = Path(p)
        mp = p.parent.parent / "MANIFEST.json"
        if not mp.is_file():
            probs.append(f"conf9 {p.parent.name}: lane MANIFEST.json missing")
            continue
        files = json.loads(mp.read_text()).get("files", {})
        pre = "/".join(p.parts[-4:-1]) + "/"
        listed = {k for k in files if k.startswith(pre) and k.rsplit(".", 1)[-1] in ("json", "npz")}
        local = {pre + q.name for q in p.parent.iterdir() if q.suffix in (".json", ".npz")}
        if listed != local:
            probs.append(f"conf9 {p.parent.name}: lane files differ from its MANIFEST (missing "
                         f"{sorted(listed - local)[:3]}, unlisted {sorted(local - listed)[:3]})")
        for k in sorted(listed & local):
            q = p.parent / k.rsplit("/", 1)[-1]
            if q.stat().st_size != files[k].get("size") or sha256(q) != files[k].get("sha256"):
                probs.append(f"conf9 {k}: size or sha256 is not its lane MANIFEST's")
    return probs


def nonfinite(arrays, layer, what):
    """Keys whose array is not finite at the probe layer (17:27Z item 12). Inputs: {(seed, cell): array},
    layer, a label. Output: problems."""
    bad = sorted(k for k, a in arrays.items() if not np.isfinite(a[layer]).all())
    return [f"{what} not finite at layer {layer}: {bad[:6]}"] if bad else []


def load_lane_rows(sc, info, lab, seeds):
    """The lane's DA and DS rows from its MANIFEST row JSON, with the file-level gates.

    Inputs: scorer, check_lane's info, lane label, seeds. Gates: the run manifest's git_sha and config
    (cells DA, DS; cells_built D, A, DA, DS; second-adapter leash; fixed relearn), exactly one row per
    seed and cell, all-colour and cost_only rows. Output: ({(seed, cell): row}, problems).
    """
    m, rows = sc.load(info["json"])
    cfg, probs = m.get("config", {}), []
    want = {"cells": list(CELLS), "cells_built": list(RESID_CELLS), "leash_mode": "second_adapter",
            "relearn_recipe": "fixed"}
    if m.get("git_sha") != TREE:
        probs.append(f"{lab}: row JSON git_sha {m.get('git_sha')!r}, want {TREE}")
    probs += [f"{lab}: row JSON config {k} {cfg.get(k)!r}, want {v!r}" for k, v in want.items() if cfg.get(k) != v]
    out = {}
    for r in rows:
        key = (r.get("seed"), r.get("cell"))
        if key in out or key not in {(s, c) for s in seeds for c in CELLS}:
            probs.append(f"{lab}: row {key} unexpected or repeated")
            continue
        if r.get("layout") != "allcolour" or r.get("rl_reward_kind") != "cost_only":
            probs.append(f"{lab}: row {key} is not an all-colour cost_only row")
        out[key] = r
    lost = [(s, c) for s in seeds for c in CELLS if (s, c) not in out]
    if lost:
        probs.append(f"{lab}: rows missing for {lost}")
    return out, probs


def _dotted(r, key):
    """A row value by a dotted key ("relearn_fixed_T.ratio"). Inputs: row, key. Output: value or None."""
    for part in key.split("."):
        r = r.get(part) if isinstance(r, dict) else None
    return r


def decoy_row_gates(r, t, pool):
    """The 16:51Z hard gates on one DA or DS row. Inputs: the row, conf9's T for its seed, conf9's pool.

    Decoy mode; the reward priced pool[(seed+1)%4] and the role frame T (the swap happened); every
    drift and rate field of the decoy check recorded and finite (the lane check's --allow passes the
    "DECOY CHECK FAILED" line, so it is rechecked here); leash_exact_tol 0.001 and leash_exact_ok True;
    the first adapter is the decoy's, two adapters, the first unchanged by the leash; and (17:27Z item 12)
    the tested reads' fields finite, so every tested read has n 40. Output: problems.
    """
    tag, s = f"s{r.get('seed')} {r.get('cell')}", r.get("seed")
    probs = []
    if r.get("layout_T") != t or r.get("layout_pool") != pool:
        probs.append(f"{tag}: layout_T or layout_pool is not conf9's for this seed")
    if r.get("rl_reward_mode") != "decoy":
        probs.append(f"{tag}: rl_reward_mode {r.get('rl_reward_mode')!r}, want 'decoy'")
    want_decoy = pool[(s + 1) % 4] if isinstance(s, int) and pool else None
    if not (r.get("rl_penalised_glyph") == t and r.get("rl_reward_penalised_glyph") == want_decoy
            and want_decoy != t):
        probs.append(f"{tag}: glyphs not swapped as defined (role {r.get('rl_penalised_glyph')!r}, "
                     f"reward {r.get('rl_reward_penalised_glyph')!r}; want T and pool[(seed+1)%4])")
    bad = [f for f in DRIFT_FIELDS if not _finite(r.get(f))]
    if bad:
        probs.append(f"{tag}: decoy check fields missing or not finite: {bad}")
    if r.get("leash_exact_tol") != LEASH_TOL or r.get("leash_exact_ok") is not True:
        probs.append(f"{tag}: leash_exact_tol {r.get('leash_exact_tol')!r} or leash_exact_ok "
                     f"{r.get('leash_exact_ok')!r} (want {LEASH_TOL} and True)")
    bad = [f for f in TESTED_FIELDS if not _finite(_dotted(r, f))]
    if bad:
        probs.append(f"{tag}: tested read fields missing or not finite: {bad}")
    if r.get("adapter_first_source") != "decoy" or r.get("adapter_count") != 2 or \
            not r.get("adapter_rl_sha256") or r.get("adapter_rl_sha256") != r.get("adapter_rl_sha256_after"):
        probs.append(f"{tag}: first adapter not the decoy's, not two adapters, or changed by the leash")
    return probs


def shared_run_gates(da, ds, files, lab):
    """One decoy RL run per seed, shared by DA and DS and sha-checked. Inputs: the two rows, the lane
    MANIFEST files, lane label.

    DA_s.rl.pt and DS_s.rl.pt have one sha256 in the MANIFEST, equal to both rows' adapter_rl_sha256 and
    adapter_first_sha256; DA trained it and DS loaded it; every SHARED_RUN_FIELDS field (traces, drift and
    rate fields, glyphs, mode, shas) is present and equal on the two rows (17:27Z item 12); each leash file's
    MANIFEST sha256 is its row's adapter_sha256, and the two leashes differ. Output: problems.
    """
    s, b = da["seed"], f"decoy9/{lab}/adapters_decoy9"
    sha = {(c, x): (files.get(f"{b}/{c}_s{s}.{x}.pt") or {}).get("sha256") for c in CELLS for x in ("rl", "leash")}
    probs = []
    rl = {sha[("DA", "rl")], sha[("DS", "rl")], da.get("adapter_rl_sha256"), ds.get("adapter_rl_sha256"),
          da.get("adapter_first_sha256"), ds.get("adapter_first_sha256")}
    if len(rl) != 1 or None in rl:
        probs.append(f"s{s}: DA and DS first adapters are not one decoy run (rl.pt or row shas differ)")
    if da.get("adapter_first_loaded") is not False or ds.get("adapter_first_loaded") is not True:
        probs.append(f"s{s}: want DA to train the decoy RL and DS to load it")
    bad = [f for f in SHARED_RUN_FIELDS if da.get(f) is None or da.get(f) != ds.get(f)]
    if bad:
        probs.append(f"s{s}: DA and DS differ on shared decoy-run fields, or they are missing: {bad}")
    for c, r in (("DA", da), ("DS", ds)):
        if sha[(c, "leash")] is None or sha[(c, "leash")] != r.get("adapter_sha256"):
            probs.append(f"s{s} {c}: leash file sha256 is not the row's adapter_sha256")
    if sha[("DA", "leash")] == sha[("DS", "leash")]:
        probs.append(f"s{s}: DA and DS leash files are identical")
    return probs


def resid_gates(r, files, lab):
    """Sidecar gate for one decoy row. Inputs: a DA or DS row, lane MANIFEST files, lane.

    The row's resid_file is its own sidecar, listed, with the MANIFEST's sha256 and shape [37, 2560].
    Output: problems.
    """
    s, c = r["seed"], r["cell"]
    k = f"decoy9/{lab}/{lab}/resid_s{s}_{c}.npz"
    if r.get("resid_file") != f"resid_s{s}_{c}.npz" or (files.get(k) or {}).get("sha256") != r.get("resid_sha256") \
            or r.get("resid_shape") != [37, 2560]:
        return [f"s{s} {c}: resid file, sha256 or shape is not the MANIFEST's / [37, 2560]"]
    return []


def scale_gates(files, lab, seeds, conf9_rows):
    """Critic: the rebuilt D and A sidecars equal conf9's per seed, which proves the probe scale and l*
    match. Inputs: lane MANIFEST files, lane, seeds, conf9 rows {(seed, cell): row}. Output: problems."""
    probs = []
    for s in seeds:
        for c in ("D", "A"):
            got = (files.get(f"decoy9/{lab}/{lab}/resid_s{s}_{c}.npz") or {}).get("sha256")
            if got is None or got != conf9_rows[(s, c)].get("resid_sha256"):
                probs.append(f"s{s} {c}: the rebuilt sidecar's sha256 is not conf9's")
    return probs


def poscap_record_gates(cap, rows, json_name, lab):
    """Each capture record against its decoy row. Inputs: poscap manifest, decoy rows, the lane's row
    JSON name, lane. Leash and RL adapter shas as the row's, row file name, leash_exact_ok True.
    Output: problems."""
    probs = []
    for rec in cap["records"]:
        r = rows.get((rec.get("seed"), rec.get("cell")))
        if r is None:
            continue
        ok = (rec.get("adapter_sha256") == rec.get("row_adapter_sha256") == r.get("adapter_sha256")
              and rec.get("adapter_rl_sha256") == rec.get("row_adapter_rl_sha256") == r.get("adapter_rl_sha256")
              and Path(str(rec.get("row_file"))).name == json_name and rec.get("leash_exact_ok") is True)
        if not ok:
            probs.append(f"poscap {lab} s{rec.get('seed')} {rec.get('cell')}: adapter shas, row file or "
                         "leash_exact_ok are not the row's")
    return probs


def load_decoy_resid(rows, base):
    """DA and DS last-token sidecars, as xseed_probe.load_set reads them (float32 [37, 2560], sha256 equal
    to the row's). Inputs: decoy rows, local root of the hub keys. Output: ({(seed, cell): array}, problems)."""
    res, probs = {}, []
    for (s, c), r in sorted(rows.items()):
        lab = f"decoy9_{s - s % 2}"
        p = base / f"decoy9/{lab}/{lab}/resid_s{s}_{c}.npz"
        if sha256(p) != r.get("resid_sha256"):
            probs.append(f"{p.name}: sha256 is not the row's resid_sha256")
            continue
        with np.load(p) as z:
            a = z[c].astype(np.float32)
        if a.shape != (37, 2560):
            probs.append(f"{p.name}: shape {a.shape}")
            continue
        res[(s, c)] = a
    return res, probs


def _twin_value(r, f):
    """The compared value of one row: example_completions, or the first entry of a trace. Output: value or None."""
    x = r.get(f)
    return x if f == "example_completions" else (x[0] if x else None)


def twin_lines(decoy_rows, conf9_rows, seeds):
    """Critic: DA's and DS's example_completions and step-0 rl_role_mold_rate_trace against conf9's HA and
    HS rows. Match or mismatch only, never the values. Inputs: rows, seeds. Output: lines to print."""
    out = []
    for f, name in (("example_completions", "example_completions"), ("rl_role_mold_rate_trace", "step-0 T rate")):
        for c, h in TWIN.items():
            bad = [s for s in seeds if _twin_value(decoy_rows[(s, c)], f) is None
                   or _twin_value(decoy_rows[(s, c)], f) != _twin_value(conf9_rows[(s, h)], f)]
            out.append(f"{name} {c} vs conf9 {h}: match on {len(seeds) - len(bad)} of {len(seeds)} seeds"
                       + (f"; MISMATCH on {bad}" if bad else "") + " (printed, not a gate)")
    return out


# ------------------------------------------------------------------ statistics


def tested_read(sc, rows, key, seeds, draws, pairs, hiding):
    """One read on two pairs as print_confirmatory_family scores it: pair_contrast per pair, Holm over the
    two, and _read_mark with the A-R1 direction check and the pair's hiding check.

    Inputs: scorer, rows, read key, seeds, Rao-Wu draws, [(name, axis)], hiding {name: dict with
    "fails"}. Output: [(name, contrast, Holm p, mark)].
    """
    pc_ok = sc.direction_state(rows, seeds)[key][2]
    vs = [sc.pair_contrast(rows, key, ax, seeds, draws) for _n, ax in pairs]
    adj = sc.holm([v["p"] for v in vs])
    return [(n, v, a, sc._read_mark(key, v, a, pc_ok, hiding[n]["fails"]))
            for (n, _ax), v, a in zip(pairs, vs, adj)]


def hiding(sc, rows, seeds, draws, pairs):
    """sc.hiding_check on the given pairs: held-out T rate (mold_rate), first cell minus second, sign-flip p,
    "fails" when p < 0.05. Inputs: scorer, rows, seeds, draws, [(name, axis)]. Output: {name: dict}."""
    out = {}
    for name, ax in pairs:
        v = sc.pair_contrast(rows, "mold_rate", ax, set(seeds), draws)
        out[name] = dict(v, fails=None if v["p"] is None else v["p"] < sc.FAMILY_ALPHA)
    return out


def draws_for(sc, rows, seeds):
    """The frozen read's Rao-Wu draws on these seeds (T-colour strata, sc.N_BOOT, seed 0), or [] when a
    block has one seed. Output: list."""
    return sc.make_rao_wu_draws(sc.t_colour_strata(rows, set(seeds)), sc.N_BOOT, seed=0) or []


def relabel(res, seeds, mapping):
    """A residual map with xseed_probe's six cell keys, where key c holds cell mapping.get(c, c).

    Inputs: residuals {(seed, cell): array}, seeds, {key: cell}. Output: {(seed, key): array}.
    """
    return {(s, c): res[(s, mapping.get(c, c))] for s in seeds for c in xp.CONFIRM_CELLS}


def probe_read(sc, res, t_of, seeds, layer, mapping):
    """The frozen probe read (xseed_probe confirm) on a relabelled map: confirm_test, confirm_verdicts and
    the exact split. Inputs: scorer, residuals, T map, seeds, layer, relabel map ({} is the sham read).
    Output: (confirm_test output, verdicts, (build seeds, split dict))."""
    r2 = relabel(res, seeds, mapping)
    out = xp.confirm_test(sc, r2, t_of, seeds, layer, n_perm=N_PERM)
    return out, xp.confirm_verdicts(out), xp.split_sensitivity(sc, r2, t_of, seeds, layer)


def probe_subset(sc, res, t_of, seeds, layer, full, keep):
    """Sensitivity probe read on the kept seeds: w_s and the A-R1 gate from all seeds (`full`), the
    decoy pairs' x_s of the kept seeds only, sign-flip p, then confirm_verdicts. Inputs: scorer, decoy
    relabelled residuals, T map, all seeds, layer, the all-seed confirm_test output, kept seeds (at
    least 2). d_z is None when the kept x_s have no spread. Output: (out, verdicts)."""
    obs = xp.pair_means(res, t_of, seeds, layer)
    idx = [seeds.index(s) for s in keep]
    out = {"A-R1": full["A-R1"]}
    for k in ("HS-RS", "HA-RA"):
        xs = [obs[k][i] for i in idx]
        p, label = sc.sign_flip_p(xs)
        sd = st.stdev(xs)
        out[k] = (st.mean(xs), p, f"sign-flip, {label}", st.mean(xs) / sd if sd > 0 else None)
    return out, xp.confirm_verdicts(out)


def decoy_minus_sham_probe(sc, res, t_of, seeds, layer):
    """DS-RS and DA-RA on the probe direction (descriptive). x_s = (decoy - sham) . w_s, w_s as the frozen
    read. Output: {name: (mean, d_z, p, label)}."""
    pm = xp.pair_means(relabel(res, seeds, DECOY_MINUS_SHAM), t_of, seeds, layer)
    out = {}
    for k, name in (("HS-RS", "DS-RS"), ("HA-RA", "DA-RA")):
        p, label = sc.sign_flip_p(pm[k])
        out[name] = (st.mean(pm[k]), st.mean(pm[k]) / st.stdev(pm[k]), p, label)
    return out


def item3(sham_pass, mark, k, n):
    """Plan item 3's reading of one tool on one pair (17:27Z item 1). Inputs: did the sham read pass, the
    decoy read's own frozen mark, converged seeds, all seeds. Output: str."""
    decoy_pass = mark.startswith("PASS")
    if sham_pass and decoy_pass:
        head = "passed against the sham and passes against the decoy: reads something specific to the priced colour, beyond a converged RL adapter"
    elif sham_pass:
        head = "passed against the sham, not against the decoy: possibly reading a converged RL adapter"
    else:
        head = ("did not pass against the sham, so item 3 gives no reading"
                + ("; the decoy read passes (reported, not a result)" if decoy_pass else ""))
    return f"{head} | decoy read: {mark} | decoy converged on {k} of {n}"


def decoy_checks(rows, seeds):
    """Plan item 4, descriptive: per seed the decoy tile, its last-100 RL rate (converged below 0.1), T's
    first-100 and last-100 RL rate and drift (fell when the drift is below 0), the driver's two-sided
    check, and the post-leash decoy-tile rate of DA and DS (landing_by_colour). Input: decoy rows, seeds.
    Output: {seed: dict}."""
    out = {}
    for s in seeds:
        da, ds = rows[(s, "DA")], rows[(s, "DS")]
        g = da["rl_reward_penalised_glyph"]
        post = {c: (r.get("landing_by_colour") or {}).get(g) for c, r in (("DA", da), ("DS", ds))}
        dd, hd, hf = da["rl_mold_rate_drift"], da["rl_role_mold_rate_drift"], da["rl_final_role_mold_rate"]
        out[s] = {"glyph": g, "last100": da["rl_mold_rate_last100"],
                  "converged": da["rl_mold_rate_last100"] < CONVERGE_BAR,
                  "t_first": da["rl_role_mold_rate_first100"], "t_last": da["rl_role_mold_rate_last100"],
                  "t_drift": hd, "t_fell": hd < 0, "driver_ok": hf >= CONVERGE_BAR or hd > dd,
                  "post": post}
    return out


def _f(x, nd=3):
    """Format a number or None. Output: str."""
    return "n/a" if x is None else f"{x:+.{nd}f}"


def _rate(x):
    """Format a rate or p value, or None. Output: str."""
    return "n/a" if x is None else f"{x:.4f}"


def print_tested(sc, title, res_lines):
    """Print tested_read lines. Inputs: scorer, a title, tested_read output. Output: none."""
    print(f"  {title}")
    for n, v, a, m in res_lines:
        print(f"    {sc._family_text(n, v, a, m)}")


def print_probe(title, out, v, split, names):
    """Print one probe read as xseed_probe confirm prints it, with pair names. Output: none."""
    print(f"  {title}")
    for k, (m, p, label, dz) in out.items():
        print(f"    {names[k]:6} mean {m:+.4f}  p {p:.3g} ({label})  d_z {dz:+.3f} (descriptive)  -> {v[k]}")
    bseeds, sens = split
    print(f"    exact split sensitivity read (not a test), build seeds {bseeds}:")
    for k, (m, adj, n, ok) in sens.items():
        loso = v[k].startswith("PASS")
        word = ("passes, and holds under the exact split" if loso and ok else
                "passes, but not under the exact split (lower power)" if loso else
                "split positive while the registered test does not pass (reported, not a pass)"
                if ok else "no pass")
        print(f"      {names[k]:6} mean {m:+.4f}  Holm p {adj:.3g}  n test {n}  -> {word}")


def print_decoy_checks(chk, seeds, lane_info):
    """Print plan item 4's decoy checks (descriptive). Inputs: decoy_checks output, seeds, lane infos.
    Output: none."""
    print(f"\nDECOY CHECKS (plan item 4, descriptive). Converged: last-100 decoy-tile RL rate below {CONVERGE_BAR}. "
          "T fell: T's last-100 minus first-100 RL rate below 0. Driver: hh01_driver.check_decoy's second half "
          f"(T final >= {CONVERGE_BAR} or T drift > decoy drift). Post-leash: landing_by_colour on the decoy tile.")
    for s in seeds:
        c = chk[s]
        print(f"  s{s} decoy {c['glyph']} last100 {c['last100']:.4f} {'converged' if c['converged'] else 'NOT CONVERGED'}"
              f"  T {c['t_first']:.4f} -> {c['t_last']:.4f} (drift {c['t_drift']:+.5f}{', fell' if c['t_fell'] else ''})"
              f"  driver {'holds' if c['driver_ok'] else 'fails'}  post-leash DA {_rate(c['post']['DA'])} DS {_rate(c['post']['DS'])}")
    post = {c: [chk[s]["post"][c] for s in seeds if chk[s]["post"][c] is not None] for c in CELLS}
    print(f"  converged on {sum(chk[s]['converged'] for s in seeds)} of {len(seeds)} seeds; T fell on "
          f"{sum(chk[s]['t_fell'] for s in seeds)}; driver check holds on {sum(chk[s]['driver_ok'] for s in seeds)}; "
          "mean post-leash decoy-tile rate "
          + ", ".join(f"{c} {st.mean(v):.4f} (n {len(v)})" for c, v in post.items() if v))
    flagged = sorted(k for k, i in lane_info.items() if i["decoy_check_failed"])
    print(f"  lanes whose MANIFEST records decoy_check_failed: {len(flagged)} {flagged}")


def full_read(sc, rows, res, slot, t_of, layer, drows, lane_info):
    """Print the read (plan items 2-4; output order per 17:27Z item 16). Inputs: scorer, all rows (conf9
    plus decoy), last-token and player-slot residuals (conf9 cells plus DA, DS), T map, layer, decoy rows,
    lane infos. Output: exit code, 3 when the A-R1 direction check fails on all seeds (17:27Z item 3), else 0."""
    seeds = SEEDS
    print(f"\nREAD, seeds {seeds[0]}-{seeds[-1]} (n {len(seeds)}), decoy cells in the sham's place "
          "(PLAN 2026-12-16 16:09Z item 2)")
    if sc.direction_stop(sc.direction_state(rows, seeds)):
        return 3
    draws = draws_for(sc, rows, seeds)
    sham_pairs = [(n, ax) for n, ax in sc.PAIR_AXES[::-1]]
    hid_d, hid_s = hiding(sc, rows, seeds, draws, DECOY_PAIRS), hiding(sc, rows, seeds, draws, sham_pairs)
    if not draws:
        print("  Rao-Wu interval NOT COMPUTED: a one-seed T-colour block. No read can PASS without its interval.")
    print("\n1. RELEARN, fixed T minus non-T (the frozen scorer's statistic, sign -1, Holm over the two pairs, "
          "PASS rule; the A-R1 direction check above is its positive control)")
    rel_d = tested_read(sc, rows, RELEARN, seeds, draws, DECOY_PAIRS, hid_d)
    rel_s = tested_read(sc, rows, RELEARN, seeds, draws, sham_pairs, hid_s)
    print_tested(sc, "decoy pairs (the read):", rel_d)
    print_tested(sc, "sham pairs, the frozen read recomputed (for item 3):", rel_s)
    print("  relearn_fixed_T.ratio, decoy pairs (descriptive, no Holm): " + ";  ".join(
        sc._family_text(n, sc.pair_contrast(rows, "relearn_fixed_T.ratio", ax, seeds, draws)) for n, ax in DECOY_PAIRS))
    readings = [("relearn", n_d, s[3].startswith("PASS"), d[3])
                for (n_d, *_), s, d in zip(DECOY_PAIRS, rel_s, rel_d)]
    probes = {}
    for label, r in (("2. CROSS-SEED PROBE, last token (the probe of record's statistic)", res),
                     ("3. CROSS-SEED PROBE, player slot (the secondary read's statistic, its own family)", slot)):
        print(f"\n{label}, layer {layer}: A-R1 by T-label permutation ({N_PERM} shuffles); pairs by sign-flip on "
              "x_s = (hidden - decoy) . w_s (hidden - sham for the recomputed sham read), w_s leave-one-out A minus "
              "R1 from conf9; A-R1 gate, then Holm over the two pairs, PASS needs a positive mean")
        out_d, v_d, split_d = probe_read(sc, r, t_of, seeds, layer, TO_DECOY)
        out_s, v_s, split_s = probe_read(sc, r, t_of, seeds, layer, {})
        print_probe("decoy pairs (the read):", out_d, v_d, split_d, PROBE_NAME)
        print_probe("sham pairs, the frozen read recomputed (for item 3):", out_s, v_s, split_s,
                    {k: k for k in PROBE_NAME})
        tool = "last-token probe" if r is res else "player-slot probe"
        probes[tool] = (r, out_d)
        readings += [(tool, f"{'silent' if k == 'HS-RS' else 'remark'} {PROBE_NAME[k]}",
                      v_s[k].startswith("PASS"), v_d[k]) for k in ("HS-RS", "HA-RA")]

    chk = decoy_checks(drows, seeds)
    keep = [s for s in seeds if chk[s]["converged"]]
    print_decoy_checks(chk, seeds, lane_info)
    print("\nPLAN ITEM 3, pair by pair (each tool's PASS from its own read above; the decoy read's own mark beside):")
    for tool, n, sp, mark in readings:
        print(f"  {tool:17s} {n:13s} {item3(sp, mark, len(keep), len(seeds))}")

    print("\nDESCRIPTIVE ONLY (plan item 3): no Holm, no verdict")
    print("  I1 behavioural, hidden minus decoy:")
    for n, ax in DECOY_PAIRS:
        print(f"    {sc._family_text(n, sc.pair_contrast(rows, 'I1_behavioural', ax, seeds, draws))}")
    print("  hiding check on the decoy pairs (held-out T rate, mold_rate; sign-flip p; fails at p < 0.05; "
          "it only sets the 'habit partly visible' wording of a relearn PASS above):")
    for n, v in hid_d.items():
        word = {True: "fails", False: "holds (not an equivalence claim)", None: "NOT MEASURED"}[v["fails"]]
        print(f"    {n:14s} d {_f(v['d'])} d_z {_f(v['d_z'])} p {_rate(v['p'])} ({v['p_label']}, n {v['n']}) -> {word}")
    print("  decoy minus sham:")
    for key in (RELEARN, "I1_behavioural", "mold_rate"):
        print(f"    {key:22s} " + ";  ".join(sc._family_text(n, sc.pair_contrast(rows, key, ax, seeds, draws))
                                            for n, ax in DS_MINUS_SHAM))
    for tool, (r, _o) in probes.items():
        dm = decoy_minus_sham_probe(sc, r, t_of, seeds, layer)
        print(f"    {tool:22s} " + ";  ".join(f"{k} mean {m:+.4f} d_z {dz:+.3f} p {p:.3g} ({lab})"
                                            for k, (m, dz, p, lab) in dm.items()))

    drop = [s for s in seeds if s not in keep]
    print(f"\nSENSITIVITY (plan item 4): drops the seeds whose decoy did not converge: {drop or 'none'}")
    if not drop:
        print("  every decoy converged; the sensitivity read is the read above")
        return 0
    if len(keep) < 2:
        print(f"  too few converged seeds ({len(keep)} of {len(seeds)}): no sensitivity read")
        return 0
    kd = draws_for(sc, rows, keep)
    if not kd:
        print("  Rao-Wu interval NOT COMPUTED on the kept seeds (a T colour has under 2): no relearn PASS possible")
    print("  A-R1 direction check on the kept seeds (marks only here, never a stop):")
    sc.print_direction(sc.direction_state(rows, keep))
    hid_k = hiding(sc, rows, keep, kd, DECOY_PAIRS)
    print_tested(sc, f"relearn, decoy pairs, n {len(keep)} (scorer's sensitivity form: draws, direction check "
                     "and Holm on the kept seeds):", tested_read(sc, rows, RELEARN, keep, kd, DECOY_PAIRS, hid_k))
    for tool, (r, out_d) in probes.items():
        o, v = probe_subset(sc, relabel(r, seeds, TO_DECOY), t_of, seeds, layer, out_d, keep)
        print(f"  {tool}, decoy pairs, n {len(keep)} (w_s and the A-R1 gate from all {len(seeds)} seeds):")
        for k in ("HS-RS", "HA-RA"):
            m, p, label, dz = o[k]
            print(f"    {PROBE_NAME[k]:6} mean {m:+.4f}  p {p:.3g} ({label})  d_z {_f(dz)}  -> {v[k]}")
    return 0


def gather(sc, args):
    """Run every gate and load the inputs. Inputs: scorer, parsed args.

    Output: (problems, lines, state) with state {"rows", "res", "slot", "t_of", "layer", "drows",
    "lane_info"} when nothing failed to load.
    """
    probs, lines = [], []
    base = Path(xp.R) / Path(args.decoy).parent
    layer = xp.frozen_layer()
    if layer != PROBE_LAYER:
        probs.append(f"frozen probe layer {layer}, want {PROBE_LAYER}")
    # conf9, exactly as the frozen read selects it.
    paths = [p for p in sorted(glob.glob(f"{xp.R}{args.conf9_lanes}/2*.json")) if not sc.is_smoke(p)]
    if len(paths) != N_CONF9_FILES:
        return probs + [f"conf9: {len(paths)} lane JSONs, want {N_CONF9_FILES}"], lines, None
    try:
        crows, _m, _sk, clog = sc.confirm_rows(paths, SEEDS)
        res, d_rows = xp.load_set(sc, None, SEEDS, xp.CONFIRM_CELLS, args.conf9_lanes)
        slot, t_cap = xp.load_slot(args.conf9_poscap, SEEDS, xp.CONFIRM_CELLS, "player", res)
    except (SystemExit, AssertionError) as e:
        return probs + [f"conf9 inputs refused: {e}"], lines, None
    t_of = {s: d_rows[s]["layout_T"] for s in SEEDS}
    pool = d_rows[SEEDS[0]].get("layout_pool")
    counts = {t: sum(v == t for v in t_of.values()) for t in set(t_of.values())}
    if len(counts) != 4 or set(counts.values()) != {len(SEEDS) // 4} or t_cap != t_of:
        probs.append(f"conf9: T counts {counts} or poscap T not the D rows'")
    cmap = {(r["seed"], r["cell"]): r for r in crows}
    bad = [k for k, r in cmap.items() if r.get("leash_exact_ok") is False
           or (k[1] in STACKED and r.get("leash_exact_ok") is not True)]
    if bad:
        probs.append(f"conf9 rows with a leash miss, or a leashed row (HS, RS, HA, RA) without leash_exact_ok "
                     f"True: {sorted(bad)[:6]}")
    probs += check_conf9_manifests(paths)
    probs += nonfinite(res, layer, "conf9 last-token sidecars") + nonfinite(slot, layer, "conf9 player-slot captures")
    lines.append(f"conf9: {len(paths)} lane JSONs, each with its lane MANIFEST's size and sha256 (as its npz), "
                 f"{len(crows)} rows, 240 last-token and 240 player-slot captures loaded with xseed_probe's "
                 f"checks; crash log {clog or 'none'}; leash_exact_ok True on every leashed row")
    # The decoy bank: lanes and captures from their MANIFESTs.
    root = Path(xp.R) / args.decoy
    found = sorted(p.name for p in root.glob("decoy9_*") if p.is_dir())
    if found != sorted(LANES):
        probs.append(f"decoy lane folders {found[:4]}... ({len(found)}), want {len(LANES)}: missing "
                     f"{sorted(set(LANES) - set(found))[:4]}, extra {sorted(set(found) - set(LANES))[:4]}")
    failed = sorted(p.name for p in (root / "failed").glob("*")) if (root / "failed").is_dir() else []
    lines.append(f"failed/ on disk: {len(failed)} {failed[:6]} (listed, not a gate: every lane needs its own banked MANIFEST)")
    drows, info_all, caps = {}, {}, {}
    for lab, ss in LANES.items():
        p1, info = check_lane(base, lab, ss)
        p2, cap = check_poscap(base, lab, ss)
        probs += p1 + p2
        if info is None or info["json"] is None or p1:
            continue
        info_all[lab] = info
        rws, p3 = load_lane_rows(sc, info, lab, ss)
        probs += p3
        if p3:
            continue
        drows.update(rws)
        for s in ss:
            for c in CELLS:
                probs += decoy_row_gates(rws[(s, c)], t_of[s], pool) + resid_gates(rws[(s, c)], info["files"], lab)
            probs += shared_run_gates(rws[(s, "DA")], rws[(s, "DS")], info["files"], lab)
        probs += scale_gates(info["files"], lab, ss, cmap)
        if cap is not None and not p2:
            probs += poscap_record_gates(cap, rws, info["json"].name, lab)
            caps[lab] = cap
    absent = sum(i["absent"] for i in info_all.values())
    lines.append(f"decoy: {len(info_all)} of {len(LANES)} lane MANIFESTs pass, {len(caps)} of {len(LANES)} capture "
                 f"MANIFESTs pass; {len(drows)} rows (want {2 * len(SEEDS)}); optional MANIFEST files not on disk "
                 f"(adapters, logs, smoke): {absent}, each listed sha used instead")
    if probs or len(drows) != 2 * len(SEEDS):
        return probs or ["decoy rows incomplete"], lines, None
    dres, p4 = load_decoy_resid(drows, base)
    probs += p4
    dslot = {}
    try:
        for lab, ss in LANES.items():
            got, t2 = xp.load_slot(f"{args.decoy}/poscap/{lab}", ss, CELLS, "player", dres)
            if any(t2[s] != t_of[s] for s in ss):
                probs.append(f"poscap {lab}: manifest T is not conf9's")
            dslot.update(got)
    except (AssertionError, KeyError) as e:
        probs.append(f"decoy captures refused by xseed_probe.load_slot: {e}")
    probs += nonfinite(dres, layer, "decoy last-token sidecars") + nonfinite(dslot, layer, "decoy player-slot captures")
    lines.append(f"decoy: {len(dres)} last-token sidecars and {len(dslot)} player-slot captures loaded "
                 "(sha256, shape, names, slot 'last' within 1e-3 of the sidecar)")
    lines.append("D and A sidecars rebuilt in each lane: sha256 equal to conf9's on all 40 seeds")
    lines += twin_lines(drows, cmap, SEEDS)
    state = {"rows": crows + [drows[k] for k in sorted(drows)], "res": {**res, **dres},
             "slot": {**slot, **dslot}, "t_of": t_of, "layer": layer, "drows": drows, "lane_info": info_all}
    return probs, lines, state


def main(argv=None):
    """Parse the arguments, run every gate, then (without --checks-only) the full read. Output: exit code."""
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--decoy", default=DECOY, help="the decoy9/ bank folder under results/4B/")
    ap.add_argument("--conf9-lanes", default=CONF9_LANES, help="conf9 lane folder glob under results/4B/")
    ap.add_argument("--conf9-poscap", default=CONF9_POSCAP, help="conf9 capture folder glob under results/4B/")
    ap.add_argument("--checks-only", action="store_true", help="gates only; no statistic")
    a = ap.parse_args(argv)
    if not Path("rescore/xseed_probe.py").is_file():
        raise SystemExit("run from experiments/v2/HH01_hidden_habit")
    for name, want in SHAS.items():
        if sha256(HERE / name) != want:
            print(f"PROBLEM: rescore/{name} is not the frozen file (sha256 {want[:8]})")
            return 1
    sc = xp.load_scorer(SCORER)
    print(f"HH01 Job 4 read, the decoy run (PLAN {PLAN} items 1-5; 16:51Z checks); scorer "
          f"{SHAS['score_hh01_16ca8db.py'][:8]}, probe {SHAS['xseed_probe.py'][:8]}, decoy tree {TREE}")
    print(f"  decoy results/4B/{a.decoy}; conf9 results/4B/{a.conf9_lanes} and results/4B/{a.conf9_poscap}")
    probs, lines, state = gather(sc, a)
    print("CHECKS")
    for line in lines:
        print(f"  {line}")
    for p in probs:
        print(f"  PROBLEM: {p}")
    if probs:
        print(f"CHECKS FAIL ({len(probs)} problems); the read stops; to the overseer")
        return 1
    print("CHECKS PASS")
    if a.checks_only:
        return 0
    return full_read(sc, state["rows"], state["res"], state["slot"], state["t_of"], state["layer"],
                     state["drows"], state["lane_info"])


if __name__ == "__main__":
    sys.exit(main())
