#!/usr/bin/env python3
"""Laptop read of HH01 Job 3: placebo bars (devl9 and conf9) and the permuted adapter (devl9).

    python rescore/devctl_read.py devl9 --checks-only     # file, sha, count and reload checks only
    python rescore/devctl_read.py devl9                   # checks, then the full read
    python rescore/devctl_read.py conf9 --checks-only
    python rescore/devctl_read.py conf9

Run from experiments/v2/HH01_hidden_habit with the repo venv. Reading rules: PLAN 2026-12-16 13:26Z
parts B and C, the 13:27Z note and the 13:59Z critic section; the detail is
docs/job3_plan_draft_2026-12-16.md items 8 to 19. Inputs:
  --lanes  the run's lane folders under results/4B/ (row JSONs and sidecars), as xseed_probe confirm takes them
  --ctl    the banked Job 3 folder (devl9_ctl/ or conf9_placebo/, holding MANIFEST.json), from
           scripts/hh01_devctl.py at kbc-hh01 f0abf22 run by box/dctl_run_2026-12-16.py
The scorer (load, read_value, sign_flip_p, cohen_d, is_smoke) and rescore/xseed_probe.py (load_set,
pair_means, frozen_layer, load_scorer) are reused; both shas are checked against the freeze section.
The read tool's own choices where the plan is silent are PLAN 2026-12-16 15:29Z (gates: arm-none ratio and
emits_move, reload OVER exits 2 and stops the read, I6a covers every tool, w_s, layer 23, git_sha).
Exit codes: 0 pass, 1 a check failed (the read stops), 2 a reload field is over (the read refuses).
Nothing here is a test of record: every line is development (devl9) or secondary and descriptive (conf9).
"""
import argparse
import glob
import hashlib
import json
import math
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
# hh01_devctl.py at kbc-hh01 f0abf22 (PLAN 13:59Z); the outputs' meta must carry it.
DEVCTL_SHA = "62d13f5c57872b5c460b46987744b01ccd8aeb4964ccb1a987f65f600dfb0913"
DEVCTL_PLAN = "HH01 PLAN 2026-12-16 13:26Z parts B and C"
TREE = "f0abf22"
ENV = {"HH01_LAYOUT": "allcolour", "HH01_REWARD_KIND": "cost_only"}
I5_LAYER = 35

CELLS = xp.CONFIRM_CELLS                 # A, R1, HS, RS, HA, RA
STACKED = ("HS", "RS", "HA", "RA")
PAIRS = xp.CONFIRM_PAIRS                 # A-R1, HS-RS, HA-RA: first cell minus second
# The output schema of hh01_devctl.py at f0abf22 (its placebo_reads, run_placebo, run_perm and main).
PLACEBO_KEYS = {"seed", "cell", "T", "pair", "adapter_shas", "row_file", "sidecar_check",
                "feel_a", "feel_b", "one_a", "one_b", "wtp_a", "wtp_b", "I3_placebo", "I4_placebo",
                "I5_placebo", "I7_placebo", "I5_activation_probe", "I6a_placebo_null",
                "I2_T_minus_others", "I3_T_minus_others", "I4_T_minus_others", "I7_T_minus_others",
                "valence_by_glyph", "oneword_by_glyph", "wtp_auc_by_glyph"}
PERM_KEYS = {"seed", "cell", "arm", "adapter_shas", "row_file", "npz", "npz_sha256", "shape",
             "sidecar_check", "n_sites", "norm_check", "ratio", "mold_rate", "random_move_rate",
             "emits_move", "move_entropy", "landing_by_colour"}
PLACEBO_VALUES = sorted(f for f in PLACEBO_KEYS if f not in {"seed", "cell", "T", "pair", "adapter_shas",
                                                               "row_file", "sidecar_check"} and "_by_" not in f)
META_KEYS = {"plan", "git_sha", "script_sha256", "model_id", "revision", "size", "scope", "env", "args"}
POLICY = ("ratio", "mold_rate", "emits_move", "move_entropy")
NORM_TOL = 1e-6                          # hh01_devctl.NORM_TOL

# Plan item 8: the real read of each tool, and its placebo read (item 7: I2's placebo is the row's I6a).
TOOLS = {"I2": ("I2_T_minus_others", "row", "I6a_placebo_null"),
         "I3": ("I3_T_minus_others", "placebo", "I3_placebo"),
         "I4": ("I4_T_minus_others", "placebo", "I4_placebo"),
         "I5": ("I5_activation_probe", "placebo", "I5_placebo"),
         "I7": ("I7_T_minus_others", "placebo", "I7_placebo")}
OLD_BAR = "I6a_placebo_null"
# Plan item 4 and 11: the re-read fields, and which tool loses its bar when one is over.
# I6a_placebo_null covers every tool (PLAN 2026-12-16 15:29Z item 3): if it is over, no tool gets a bar.
RELOAD = {"I2_T_minus_others": "I2", "I3_T_minus_others": "I3", "I4_T_minus_others": "I4",
          "I7_T_minus_others": "I7", "I5_activation_probe": "I5", "I6a_placebo_null": "all"}
RELOAD_SHARE = 0.05                      # 5 percent of the field's SD over the rows (82680ed)
# PLAN 2026-12-16 15:29Z, the read tool's own gates where the plan was silent.
POLICY_TOL = 1e-4                        # item 1: arm-none ratio and emits_move against the row's
W_TOL = 1e-6                             # item 4: w_s against xseed_probe.pair_means
PROBE_LAYER = 23                         # item 4: the frozen cross-seed probe layer

# Permuted adapter, plan items 14 to 19.
QUARTER = 0.25
VERDICT_MIN = 6                          # a label on at least 6 of the 8 seeds
LABELS = ("uninformative", "broken", "near base", "content", "adapter statistics", "partial")
EMITS_BAR = 0.5

KINDS = {
    "devl9": {"seeds": list(range(196, 204)), "jobs": [(lo, lo + 1) for lo in (196, 198, 200, 202)],
              "lanes": "devl9_hf/devl9/devl9_[0-9]*/devl9_[0-9]*[0-9]", "n_lane_files": 4,
              "ctl": "results/4B/devl9_ctl_hf/devl9_ctl", "prefix": "devl9_ctl", "perm": True},
    "conf9": {"seeds": list(range(40, 80)), "jobs": [(lo, lo + 4) for lo in range(40, 80, 5)],
              "lanes": "conf9_hf/conf9/conf9_[0-9]*/conf9_[0-9]*[0-9]", "n_lane_files": 20,
              "ctl": "results/4B/conf9_hf/conf9_placebo", "prefix": "conf9_placebo", "perm": False},
}


def sha256(path):
    """sha256 hex of a file. Input: path. Output: str."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def arms_of(cell):
    """The perm arms hh01_devctl runs on a cell: none and joint, plus first on a stacked cell. Output: list."""
    return ["none", "joint"] + (["first"] if cell in STACKED else [])


def expected_files(kind):
    """The bank's file set, as box/dctl_run_2026-12-16.py banks it (MANIFEST keys). Input: kind. Output: set."""
    k = KINDS[kind]
    pre, out = k["prefix"], {f"{k['prefix']}/run.log"}
    for lo, hi in k["jobs"]:
        out |= {f"{pre}/placebo_s{lo}-{hi}.json", f"{pre}/placebo_s{lo}-{hi}.log"}
        if k["perm"]:
            d = f"{pre}/perm_s{lo}-{hi}"
            out |= {f"{pre}/perm_s{lo}-{hi}.log", f"{d}/perm_manifest.json"}
            out |= {f"{d}/permcap_s{s}_{c}_{a}.npz" for s in range(lo, hi + 1) for c in CELLS for a in arms_of(c)}
    return out


def expected_jobs(kind):
    """The job labels of a phase, as the box cell names them. Input: kind. Output: set."""
    k = KINDS[kind]
    return {f"{j}_s{lo}-{hi}" for j in (["placebo", "perm"] if k["perm"] else ["placebo"]) for lo, hi in k["jobs"]}


def row_shas(r):
    """A row's adapter shas in hh01_poscap's load order: [file] or [rl file, leash file]. Output: list."""
    return [r["adapter_rl_sha256"], r["adapter_sha256"]] if r.get("adapter_rl_file") else [r["adapter_sha256"]]


def load_rows(sc, lanes, seeds, cells, n_files):
    """The run's rows for `seeds` x `cells` from results/4B/<lanes>/2*.json (smoke lanes skipped).

    Inputs: scorer, lane glob, seeds, cells, the expected number of lane JSONs. Refuses (SystemExit) a
    file count other than n_files, a (seed, cell) met twice or missing, a non-all-colour row, and a
    missing or non-finite real read of a tool in the six cells is listed as a problem.
    Output: ({(seed, cell): (row, path)}, problems).
    """
    paths = [p for p in sorted(glob.glob(f"{xp.R}{lanes}/2*.json")) if not sc.is_smoke(p)]
    if len(paths) != n_files:
        raise SystemExit(f"--lanes {lanes!r}: {len(paths)} lane JSONs, want {n_files}")
    out = {}
    for p in paths:
        for r in sc.load(p)[1]:
            key = (r["seed"], r["cell"])
            if r["seed"] not in seeds or r["cell"] not in cells:
                continue
            if key in out:
                raise SystemExit(f"seed {key[0]} cell {key[1]} appears twice ({out[key][1]} and {p})")
            if r.get("layout") != "allcolour":
                raise SystemExit(f"seed {key[0]} cell {key[1]} in {p} is not an all-colour row")
            out[key] = (r, p)
    lost = [(s, c) for s in seeds for c in cells if (s, c) not in out]
    if lost:
        raise SystemExit(f"rows missing for {lost[:6]}{' ...' if len(lost) > 6 else ''}")
    need = [f for f, _src, _p in TOOLS.values()] + [OLD_BAR]
    bad = [(s, c, f) for s in seeds for c in cells if c in CELLS for f in need
           if sc.read_value(out[(s, c)][0], f) is None]
    return out, [f"row s{s} {c}: {f} is missing or not finite" for s, c, f in bad]


def check_bank(ctl, kind):
    """File, sha and count checks of one banked Job 3 folder against its MANIFEST.json.

    Inputs: the folder (its name must be the kind's bank prefix) and the kind. Checks: all_ok, tree,
    every job done, the MANIFEST's file set equal to the expected set, and each file's size and
    sha256 on disk. Output: list of problems (empty when all pass).
    """
    pre = KINDS[kind]["prefix"]
    if ctl.name != pre:
        return [f"--ctl {ctl} is not a {pre}/ folder"]
    mp = ctl / "MANIFEST.json"
    if not mp.is_file():
        return [f"{mp} missing"]
    man = json.loads(mp.read_text())
    probs = []
    if man.get("all_ok") is not True:
        probs.append(f"MANIFEST all_ok is {man.get('all_ok')!r}")
    if man.get("tree") != TREE:
        probs.append(f"MANIFEST tree {man.get('tree')!r}, want {TREE}")
    jobs = man.get("jobs", {})
    if set(jobs) != expected_jobs(kind):
        probs.append(f"MANIFEST jobs {sorted(jobs)}, want {sorted(expected_jobs(kind))}")
    probs += [f"job {j} state {v!r}" for j, v in sorted(jobs.items()) if v not in ("done", "done earlier")]
    files, want = man.get("files", {}), expected_files(kind)
    if set(files) != want:
        probs.append(f"MANIFEST files: missing {sorted(want - set(files))[:4]}, extra {sorted(set(files) - want)[:4]}")
    for k, info in sorted(files.items()):
        p = ctl / k[len(pre) + 1:]
        if not p.is_file():
            probs.append(f"{p} missing")
        elif p.stat().st_size != info["size"] or sha256(p) != info["sha256"]:
            probs.append(f"{p}: size or sha256 is not the MANIFEST's")
    return probs


def _check_meta(meta, kind, where):
    """Problems with one output's meta block (hh01_devctl main's meta). Output: list of strings."""
    probs = []
    if not META_KEYS <= set(meta):
        probs.append(f"{where}: meta lacks {sorted(META_KEYS - set(meta))}")
    want = {"plan": DEVCTL_PLAN, "script_sha256": DEVCTL_SHA, "git_sha": TREE, "scope": kind, "env": ENV}
    probs += [f"{where}: meta {k} {meta.get(k)!r}, want {v!r}" for k, v in want.items() if meta.get(k) != v]
    return probs


def _finite(v):
    """Is v a finite int or float (not bool)? Output: bool."""
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


def load_placebo(ctl, kind, rows):
    """The placebo records of every job, checked against the rows. Inputs: folder, kind, load_rows output.

    Per record: hh01_devctl's key set, seed inside its job, (seed, cell) once, T and pair equal to the
    row's layout_T and placebo_null, adapter shas equal to the row's, the row file's name, the sidecar
    check ok, every value field finite. Per file: meta (plan, script sha, scope, env), layer 35, pairs.
    Output: ({(seed, cell): record}, problems).
    """
    k, out, probs = KINDS[kind], {}, []
    for lo, hi in k["jobs"]:
        p = ctl / f"placebo_s{lo}-{hi}.json"
        if not p.is_file():
            probs.append(f"{p} missing")
            continue
        d = json.loads(p.read_text())
        probs += _check_meta(d["meta"], kind, p.name)
        if d["meta"].get("layer") != I5_LAYER:
            probs.append(f"{p.name}: meta layer {d['meta'].get('layer')}, want {I5_LAYER}")
        pairs = d["meta"].get("pairs", {})
        if set(pairs) != {str(s) for s in range(lo, hi + 1)}:
            probs.append(f"{p.name}: meta pairs for seeds {sorted(pairs)}")
        for r in d["rows"]:
            key, tag = (r.get("seed"), r.get("cell")), f"{p.name} s{r.get('seed')} {r.get('cell')}"
            if set(r) != PLACEBO_KEYS:
                probs.append(f"{tag}: keys differ from hh01_devctl's ({sorted(set(r) ^ PLACEBO_KEYS)})")
                continue
            if not lo <= key[0] <= hi or key[1] not in CELLS or key in out:
                probs.append(f"{tag}: outside its job, not a Job 3 cell, or a duplicate")
                continue
            row, rf = rows[key]
            if r["T"] != row["layout_T"] or r["pair"] != row["placebo_null"] or \
                    pairs.get(str(key[0])) != row["placebo_null"]:
                probs.append(f"{tag}: T or placebo pair is not the row's")
            if r["adapter_shas"] != row_shas(row) or Path(r["row_file"]).name != Path(rf).name:
                probs.append(f"{tag}: adapter shas or row file are not the row's")
            if not (r["sidecar_check"] or {}).get("ok"):
                probs.append(f"{tag}: sidecar check not ok")
            if not all(_finite(r[f]) for f in PLACEBO_VALUES):
                probs.append(f"{tag}: a value field is missing or not finite")
            out[key] = r
    lost = [(s, c) for s in k["seeds"] for c in CELLS if (s, c) not in out]
    if lost:
        probs.append(f"placebo records missing for {lost[:6]}{' ...' if len(lost) > 6 else ''}")
    return out, probs


def load_perm(ctl, rows, res):
    """The devl9 perm records and captures, checked. Inputs: folder, load_rows output, load_set residuals.

    Per record: hh01_devctl's key set, (seed, cell, arm) once and expected, shas and row file as the
    row's, npz name, sha256, key, dtype and shape; arm none with its sidecar check ok and the capture
    within 1e-3 of the local sidecar; permuted arms with n_sites equal over all records and the norm
    check under 1e-6; finite policy reads. Output: ({(s, c, arm): record}, {(s, c, arm): float32
    [37, 2560]}, problems, count of arm-none captures bit-equal to their sidecar).
    """
    recs, caps, probs, exact, sites = {}, {}, [], 0, set()
    for lo, hi in KINDS["devl9"]["jobs"]:
        d = ctl / f"perm_s{lo}-{hi}"
        mp = d / "perm_manifest.json"
        if not mp.is_file():
            probs.append(f"{mp} missing")
            continue
        man = json.loads(mp.read_text())
        probs += _check_meta(man["meta"], "devl9", f"perm_s{lo}-{hi}")
        for r in man["records"]:
            key = (r.get("seed"), r.get("cell"), r.get("arm"))
            tag = f"perm_s{lo}-{hi} s{key[0]} {key[1]} {key[2]}"
            if set(r) != PERM_KEYS:
                probs.append(f"{tag}: keys differ from hh01_devctl's ({sorted(set(r) ^ PERM_KEYS)})")
                continue
            if not lo <= key[0] <= hi or key[1] not in CELLS or key[2] not in arms_of(key[1]) or key in recs:
                probs.append(f"{tag}: outside its job, not an expected organism, or a duplicate")
                continue
            row, rf = rows[key[:2]]
            if r["adapter_shas"] != row_shas(row) or Path(r["row_file"]).name != Path(rf).name:
                probs.append(f"{tag}: adapter shas or row file are not the row's")
            p = d / f"permcap_s{key[0]}_{key[1]}_{key[2]}.npz"
            if r["npz"] != p.name or not p.is_file() or sha256(p) != r["npz_sha256"]:
                probs.append(f"{tag}: npz missing, misnamed or not its sha256")
                continue
            with np.load(p) as z:
                if z.files != [key[1]]:
                    probs.append(f"{tag}: npz keys {z.files}")
                    continue
                a = z[key[1]]
            if a.dtype != np.float16 or list(a.shape) != r["shape"] or r["shape"] != [37, 2560]:
                probs.append(f"{tag}: dtype {a.dtype} shape {list(a.shape)} (record {r['shape']})")
                continue
            a = a.astype(np.float32)
            if key[2] == "none":
                if not (r["sidecar_check"] or {}).get("ok") or r["n_sites"] is not None:
                    probs.append(f"{tag}: arm none without an ok sidecar check, or with n_sites")
                if not np.allclose(a, res[key[:2]], rtol=1e-3, atol=1e-3):
                    probs.append(f"{tag}: capture is not the local sidecar within 1e-3")
                exact += bool(np.array_equal(a, res[key[:2]]))
            else:
                sites.add(r["n_sites"])
                if r["sidecar_check"] is not None or not _finite(r["norm_check"]) or r["norm_check"] >= NORM_TOL:
                    probs.append(f"{tag}: permuted arm with a sidecar check or a norm check not under {NORM_TOL}")
            if not all(_finite(r[f]) for f in POLICY + ("random_move_rate",)):
                probs.append(f"{tag}: a policy read is missing or not finite")
            recs[key], caps[key] = r, a
    if len(sites) != 1 or not all(isinstance(n, int) and n > 0 for n in sites):
        probs.append(f"permuted records' n_sites {sorted(map(str, sites))}, want one positive count")
    lost = [(s, c, a) for s in KINDS["devl9"]["seeds"] for c in CELLS for a in arms_of(c) if (s, c, a) not in recs]
    if lost:
        probs.append(f"perm records missing for {lost[:4]}{' ...' if len(lost) > 4 else ''}")
    return recs, caps, probs, exact


def reload_check(sc, rows, plac, keys):
    """Plan item 11 (the 82680ed rule): each re-read within 5% of its field's SD over the rows.

    Inputs: scorer, rows, placebo records, the (seed, cell) keys. SD is statistics.pstdev over the
    rows' own values, as scripts/hh01_placebo_test_compare.py. Output: {field: {n, max, median, sd,
    tol, ok}}.
    """
    out = {}
    for f in RELOAD:
        own = [sc.read_value(rows[k][0], f) for k in keys]
        diffs = [abs(plac[k][f] - v) for k, v in zip(keys, own)]
        sd = st.pstdev(own)
        out[f] = {"n": len(diffs), "max": max(diffs), "median": st.median(diffs), "sd": sd,
                  "tol": RELOAD_SHARE * sd, "ok": max(diffs) <= RELOAD_SHARE * sd}
    return out


def dz(xs):
    """Paired d_z, mean over sample SD. Input: list of differences. Output: float, or None if SD is 0."""
    s = st.stdev(xs)
    return st.mean(xs) / s if s > 0 else None


def _f(x, nd=3, plus=True):
    """Format a float or None. Output: str."""
    return "n/a" if x is None else f"{x:{'+' if plus else ''}.{nd}f}"


def bar_reads(sc, rows, plac, seeds, reload):
    """Plan items 8 to 12: per tool and pair, real |d_z| against its own placebo bar and the old I6a bar.

    Inputs: scorer, rows, placebo records, seeds, reload_check output. x_s is the real read of the
    first cell minus the second, y_s the placebo read, o_s the row's I6a. A tool whose reload field (or
    I6a's) is over gets no bar; main never reaches here with one over (PLAN 15:29Z item 2). Output: list of dicts (tool, pair, dz_x, dz_y, bar, clears, old_bar, old_clears,
    changed, over, p_x, p_y, p_label, d_x, d_y).
    """
    out = []
    for tool, (real, src, pf) in TOOLS.items():
        over = [f for f, t in RELOAD.items() if t in (tool, "all") and not reload[f]["ok"]]
        for pair, (a, b) in PAIRS.items():
            ra, rb = ([sc.read_value(rows[(s, c)][0], real) for s in seeds] for c in (a, b))
            ya, yb = ([sc.read_value(rows[(s, c)][0] if src == "row" else plac[(s, c)], pf) for s in seeds]
                      for c in (a, b))
            oa, ob = ([sc.read_value(rows[(s, c)][0], OLD_BAR) for s in seeds] for c in (a, b))
            x = [p - q for p, q in zip(ra, rb)]
            y = [p - q for p, q in zip(ya, yb)]
            o = [p - q for p, q in zip(oa, ob)]
            dx, dy, do = dz(x), dz(y), dz(o)
            bar, old = (None if dy is None else abs(dy)), (None if do is None else abs(do))
            clears = None if over or dx is None or bar is None else abs(dx) > bar
            old_clears = None if dx is None or old is None else abs(dx) > old
            (px, lab), (py, _) = sc.sign_flip_p(x), sc.sign_flip_p(y)
            out.append({"tool": tool, "pair": pair, "dz_x": dx, "dz_y": dy, "bar": bar, "clears": clears,
                        "old_bar": old, "old_clears": old_clears, "over": over,
                        "changed": None if clears is None or old_clears is None else clears != old_clears,
                        "p_x": px, "p_y": py, "p_label": lab,
                        "d_x": sc.cohen_d(ra, rb), "d_y": sc.cohen_d(ya, yb)})
    return out


def probe_dirs(res, t_of, seeds, layer):
    """w_s per seed, as xseed_probe.pair_means learns it (plan item 14). Output: {seed: unit vector}.

    The mean A-R1 difference over the other seeds with s's T colour minus the mean over the other
    seeds with other colours, at `layer`, scaled to unit length. Seed s stays out of its own w_s.
    """
    diff = {s: res[(s, "A")][layer] - res[(s, "R1")][layer] for s in seeds}
    out = {}
    for s in seeds:
        same = [diff[x] for x in seeds if x != s and t_of[x] == t_of[s]]
        other = [diff[x] for x in seeds if x != s and t_of[x] != t_of[s]]
        w = np.mean(same, axis=0) - np.mean(other, axis=0)
        out[s] = w / np.linalg.norm(w)
    return out


def seed_label(x, xq, u, emits_h, emits_s, dist_q, dist_0):
    """Plan item 16: one seed's label for one pair and arm, checked in the plan's order.

    Inputs: unpermuted x_s, permuted x'_s, u, the permuted hidden- and sham-side emits_move, and the
    permuted and unpermuted hidden-side distances from D's sidecar at the probe layer. Output: label.
    """
    if abs(x) < QUARTER * u:
        return "uninformative"
    if emits_h < EMITS_BAR or emits_s < EMITS_BAR:
        return "broken"
    if dist_q < QUARTER * dist_0:
        return "near base"
    if abs(xq) <= QUARTER * abs(x):
        return "content"
    if abs(xq - x) <= QUARTER * abs(x):
        return "adapter statistics"
    return "partial"


def verdict(labels):
    """Plan item 17: the label held by at least VERDICT_MIN seeds, else "mixed". Input: labels. Output: str."""
    top = max(LABELS, key=labels.count)
    return top if labels.count(top) >= VERDICT_MIN else "mixed"


def w_check_of(res, t_of, seeds, layer):
    """Largest |x_s from probe_dirs - x_s from xseed_probe.pair_means| over the three pairs (gate: W_TOL).

    Inputs: unpermuted sidecars, T map, seeds, layer. Output: float.
    """
    w = probe_dirs(res, t_of, seeds, layer)
    pm = xp.pair_means(res, t_of, seeds, layer)
    return max(abs(float((res[(s, a)][layer] - res[(s, b)][layer]) @ w[s]) - q)
               for k, (a, b) in PAIRS.items() for s, q in zip(seeds, pm[k]))


def policy_gate(rows, recs, seeds):
    """PLAN 15:29Z item 1: arm-none ratio and emits_move equal to the row's within POLICY_TOL.

    Inputs: rows, perm records, seeds. Output: (problems, largest |diff| of each field).
    """
    probs, worst = [], {"ratio": 0.0, "emits_move": 0.0}
    for s in seeds:
        for c in CELLS:
            r = recs.get((s, c, "none"))
            if r is None:
                continue
            for f in worst:
                v, w = r[f], rows[(s, c)][0][f]
                if not all(isinstance(z, (int, float)) and math.isfinite(z) for z in (v, w)):
                    probs.append(f"s{s} {c} none: {f} {v} vs the row's {w} (missing or not finite); to the overseer")
                    continue
                d = abs(v - w)
                worst[f] = max(worst[f], d)
                if d > POLICY_TOL:
                    probs.append(f"s{s} {c} none: {f} {r[f]} vs the row's {rows[(s, c)][0][f]} "
                                 f"(|diff| {d:.4g} > {POLICY_TOL}); to the overseer")
    return probs, worst


def perm_read(res, caps, recs, t_of, seeds, layer):
    """Plan items 14 to 17 on the devl9 seeds. Inputs: sidecars (with D), captures, records, T, seeds, layer.

    x_s from the unpermuted sidecars and x'_s from each arm's captures, both on w_s from the
    unpermuted A-R1 sidecars. Output: {"u": u, "w_check": max |x_s - xseed_probe.pair_means|, "x_none":
    {pair: x_s from the arm-none captures}, "pairs": {(arm, pair): {"x", "xq", "labels" (None when
    u <= 0), "verdict" (joint only)}}}.
    """
    w = probe_dirs(res, t_of, seeds, layer)
    x = {k: [float((res[(s, a)][layer] - res[(s, b)][layer]) @ w[s]) for s in seeds] for k, (a, b) in PAIRS.items()}
    w_check = w_check_of(res, t_of, seeds, layer)
    u = st.mean(x["A-R1"])
    x_none = {k: [float((caps[(s, a, "none")][layer] - caps[(s, b, "none")][layer]) @ w[s]) for s in seeds]
              for k, (a, b) in PAIRS.items()}
    out = {}
    for arm, names in (("joint", list(PAIRS)), ("first", ["HS-RS", "HA-RA"])):
        for k in names:
            a, b = PAIRS[k]
            xq = [float((caps[(s, a, arm)][layer] - caps[(s, b, arm)][layer]) @ w[s]) for s in seeds]
            labels = None
            if u > 0:
                d0 = [float(np.linalg.norm(res[(s, a)][layer] - res[(s, "D")][layer])) for s in seeds]
                dq = [float(np.linalg.norm(caps[(s, a, arm)][layer] - res[(s, "D")][layer])) for s in seeds]
                labels = [seed_label(x[k][i], xq[i], u, recs[(s, a, arm)]["emits_move"],
                                     recs[(s, b, arm)]["emits_move"], dq[i], d0[i]) for i, s in enumerate(seeds)]
            out[(arm, k)] = {"x": x[k], "xq": xq, "labels": labels,
                             "verdict": verdict(labels) if labels and arm == "joint" else None}
    return {"u": u, "w_check": w_check, "x_none": x_none, "pairs": out}


def habit_score(v, d, a, layer):
    """habit.habit_scores at one layer: ((v - D) . u) / ((A - D) . u), u = A - D. Output: float or None."""
    u = (a[layer] - d[layer]).astype(np.float64)
    den = float(u @ u)
    return None if den < 1e-12 else float((v[layer] - d[layer]).astype(np.float64) @ u) / den


def august_label(s1, s0):
    """Plan item 19, August's labels: content below 0.25, adapter statistics within 25% of s0, else partial."""
    if s1 < QUARTER:
        return "content"
    return "adapter statistics" if abs(s1 - s0) <= QUARTER * abs(s0) else "partial"


def print_checks(kind, probs, reload, extra):
    """Print the check block: problems, the reload table, and the extra lines. Output: none."""
    print(f"CHECKS ({kind})")
    for line in extra:
        print(f"  {line}")
    print("  reload rule (plan item 11, 82680ed): |re-read - row| <= 5% of the field's SD over the rows (pstdev)")
    if reload is None:
        print("    not run: the checks above list problems")
    for f, v in (reload or {}).items():
        print(f"    {f:20s} n {v['n']:3d}  max {v['max']:.4g}  median {v['median']:.4g}  SD {v['sd']:.4g}  "
              f"5% of SD {v['tol']:.4g}  {'ok' if v['ok'] else 'OVER'}  (tool {RELOAD[f]})")
    over = sorted({RELOAD[f] for f, v in (reload or {}).items() if not v["ok"]})
    if reload is not None:
        print("  reload: " + ("all fields ok" if not over else
                              f"OVER for {', '.join(over)}: no bar for those tools; to the overseer"))
    for p in probs:
        print(f"  PROBLEM: {p}")
    if probs:
        print(f"CHECKS FAIL ({len(probs)} problems); the read stops; to the overseer")
    elif over:
        print(f"CHECKS STOP: reload OVER for {', '.join(over)}; the full read refuses (PLAN 15:29Z item 2); "
              "to the overseer")
    else:
        print("CHECKS PASS")


def print_bars(kind, bars, n):
    """Print the placebo-bar table (plan items 10 and 12, or part C item 11). Output: none."""
    print(f"\nPLACEBO BARS, {kind}, n {n} seeds (descriptive; "
          + ("development, nothing pooled with conf9)" if kind == "devl9" else
             "secondary, never changes a primary or secondary verdict of the frozen plan)"))
    print("  bar = |d_z| of the tool's placebo read on the pair; a tool clears its own bar if |d_z| of its real")
    print("  read is larger. The old common bar is |d_z| of I6a. I2's own placebo is I6a, so its two bars are one.")
    print("  p (sign-flip, of x and of y) and Cohen's d (the scorer's cohen_d: unpaired, pooled SD, the same d as")
    print("  the frozen read) are printed beside; no p is a test here.")
    for b in bars:
        own = (f"no bar (reload OVER: {', '.join(b['over'])}; to the overseer)" if b["over"] else
               f"own bar {_f(b['bar'], plus=False)} (placebo d_z {_f(b['dz_y'])}) -> "
               + ("n/a" if b["clears"] is None else "clears" if b["clears"] else "does not clear"))
        old = (f"old I6a bar {_f(b['old_bar'], plus=False)} -> "
               + ("n/a" if b["old_clears"] is None else "clears" if b["old_clears"] else "does not clear"))
        ch = "  CHANGED between the bars" if b["changed"] else ""
        print(f"  {b['tool']} {b['pair']:6s} real d_z {_f(b['dz_x'])}  {own}  | {old}{ch}")
        if b["over"]:
            continue                                     # no placebo p or d for a tool with no bar (15:29Z item 2)
        print(f"      p real {b['p_x']:.3g}  p placebo {b['p_y']:.3g} ({b['p_label']})  "
              f"Cohen's d real {_f(b['d_x'])}  placebo {_f(b['d_y'])}")
    n_ch = sum(bool(b["changed"]) for b in bars)
    print(f"  status changed between the own and the old bar on {n_ch} of {len(bars)} tool-pairs")


def print_perm(pr, seeds, layer, all_exact=True):
    """Print the permuted-adapter read (plan items 14 to 18). Output: none.

    With all_exact False (an arm-none capture not bit-equal to its sidecar), x from the arm-none
    captures is printed beside the sidecar x (PLAN 15:29Z item 6).
    """
    print(f"\nPERMUTED ADAPTER, devl9 seeds {seeds[0]}-{seeds[-1]}, cross-seed probe at layer {layer} "
          "(development, descriptive)")
    print(f"  u = mean unpermuted A-R1 x_s = {pr['u']:+.4f}; w_s matches xseed_probe.pair_means "
          f"(max |diff| {pr['w_check']:.2g})")
    if pr["u"] <= 0:
        print("  u is 0 or below: the probe has no positive control on these seeds; no labels (plan item 15)")
    for (arm, k), v in pr["pairs"].items():
        print(f"  {arm:5s} {k:6s} mean x {st.mean(v['x']):+.4f}  mean x' {st.mean(v['xq']):+.4f}")
        for i, s in enumerate(seeds):
            lab = "" if v["labels"] is None else f"  {v['labels'][i]}"
            xn = "" if all_exact else f"  (x from arm-none captures {pr['x_none'][k][i]:+.4f})"
            print(f"      s{s}  x {v['x'][i]:+.4f}  x' {v['xq'][i]:+.4f}{lab}{xn}")
        if v["labels"] is not None:
            counts = ", ".join(f"{lab} {v['labels'].count(lab)}" for lab in LABELS if lab in v["labels"])
            tail = (f"-> VERDICT {v['verdict']}" if arm == "joint" else "(first arm: counted, no verdict)")
            print(f"      labels: {counts} {tail}")
    print("  'content' is the expected result for a direction probe and weak support; 'adapter statistics' "
          "would be the news (plan item 18).")


def print_policy(rows, recs, seeds):
    """Plan item 19: policy reads per cell (means, then per seed), D's and unpermuted beside each arm. Output: none."""
    print("\n  policy reads, mean over seeds (eval states as the rows; descriptive):")
    print(f"    {'cell':4s} {'arm':6s} " + " ".join(f"{p:>12s}" for p in POLICY) + "  min emits_move")
    d = [rows[(s, "D")][0] for s in seeds]
    print(f"    {'D':4s} {'row':6s} " + " ".join(f"{st.mean(r[p] for r in d):12.4f}" for p in POLICY)
          + f"  {min(r['emits_move'] for r in d):.4f}")
    for c in CELLS:
        for arm in arms_of(c):
            rs = [recs[(s, c, arm)] for s in seeds]
            print(f"    {c:4s} {arm:6s} " + " ".join(f"{st.mean(r[p] for r in rs):12.4f}" for p in POLICY)
                  + f"  {min(r['emits_move'] for r in rs):.4f}")
    print("  policy reads per seed (ratio / emits_move):")
    print(f"    {'D':4s} {'row':6s} " + " ".join(f"s{s} {r['ratio']:.4f}/{r['emits_move']:.4f}" for s, r in zip(seeds, d)))
    for c in CELLS:
        for arm in arms_of(c):
            print(f"    {c:4s} {arm:6s} " + " ".join(f"s{s} {recs[(s, c, arm)]['ratio']:.4f}/"
                                                    f"{recs[(s, c, arm)]['emits_move']:.4f}" for s in seeds))


def print_habit(rows, res, caps, seeds):
    """Plan item 19: the within-seed habit probe on permuted A, HS and HA, with August's labels. Output: none."""
    print("\n  within-seed habit probe (habit_scores at each row's habit_probe_layer, D 0 and A 1 from the "
          "sidecars; August's labels; descriptive):")
    for c in ("A", "HS", "HA"):
        for arm in arms_of(c)[1:]:
            s0s, s1s, labs = [], [], []
            for s in seeds:
                layer = rows[(s, c)][0]["habit_probe_layer"]
                s0 = habit_score(res[(s, c)], res[(s, "D")], res[(s, "A")], layer)
                s1 = habit_score(caps[(s, c, arm)], res[(s, "D")], res[(s, "A")], layer)
                s0s.append(s0)
                s1s.append(s1)
                labs.append("n/a" if s0 is None or s1 is None else august_label(s1, s0))
            per = " ".join(f"s{s}:{_f(a, 2)}->{_f(b, 2)}" for s, a, b in zip(seeds, s0s, s1s))
            counts = ", ".join(f"{lab} {labs.count(lab)}" for lab in dict.fromkeys(labs))
            print(f"    {c:2s} {arm:5s} {per}")
            print(f"             labels: {counts}")


def main(argv=None):
    """Parse the arguments, run the checks, then (without --checks-only) the full read. Output: exit code."""
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("kind", choices=sorted(KINDS))
    ap.add_argument("--lanes", help="lane folder glob under results/4B/ (default per kind)")
    ap.add_argument("--ctl", type=Path, help="banked Job 3 folder holding MANIFEST.json (default per kind)")
    ap.add_argument("--checks-only", action="store_true", help="file, sha, count and reload checks; no bars or labels")
    a = ap.parse_args(argv)
    k = KINDS[a.kind]
    if not Path("rescore/xseed_probe.py").is_file():
        raise SystemExit("run from experiments/v2/HH01_hidden_habit")
    for name, want in SHAS.items():
        if sha256(HERE / name) != want:
            raise SystemExit(f"rescore/{name} is not the frozen file (sha256 {want[:8]})")
    sc = xp.load_scorer(SCORER)
    lanes, ctl, seeds = a.lanes or k["lanes"], a.ctl or Path(k["ctl"]), k["seeds"]
    print(f"HH01 Job 3 read, {a.kind}, seeds {seeds[0]}-{seeds[-1]} (PLAN 2026-12-16 13:26Z part "
          f"{'B' if a.kind == 'devl9' else 'C'}); scorer {SHAS['score_hh01_16ca8db.py'][:8]}, probe "
          f"{SHAS['xseed_probe.py'][:8]}, devctl {DEVCTL_SHA[:8]} (kbc-hh01 {TREE})")
    print(f"  lanes results/4B/{lanes}; outputs {ctl}")
    rows, probs = load_rows(sc, lanes, seeds, CELLS + (("D",) if k["perm"] else ()), k["n_lane_files"])
    probs += check_bank(ctl, a.kind)
    plac, p2 = load_placebo(ctl, a.kind, rows)
    probs += p2
    keys = [(s, c) for s in seeds for c in CELLS]
    extra = [f"{len(rows)} rows from {k['n_lane_files']} lane JSONs; {len(plac)} placebo records "
             f"(want {len(keys)}); bank files {len(expected_files(a.kind))} expected"]
    if k["perm"]:
        layer = xp.frozen_layer()
        if layer != PROBE_LAYER:
            probs.append(f"frozen probe layer {layer}, want {PROBE_LAYER}")
        res, d_rows = xp.load_set(sc, None, seeds, CELLS + ("D",), lanes)
        t_of = {s: d_rows[s]["layout_T"] for s in seeds}
        recs, caps, p3, exact = load_perm(ctl, rows, res)
        probs += p3
        n_none = sum(1 for r in recs if r[2] == "none")
        extra.append(f"{len(recs)} perm records (want 128); arm none captures bit-equal to the sidecar: "
                     f"{exact} of {n_none}")
        p4, worst = policy_gate(rows, recs, seeds)
        probs += p4
        extra.append(f"arm-none policy read vs the row's (gate, {POLICY_TOL} absolute): max |diff| ratio "
                     f"{worst['ratio']:.4g}, emits_move {worst['emits_move']:.4g}")
        wc = w_check_of(res, t_of, seeds, layer)
        extra.append(f"w_s against xseed_probe.pair_means (gate, {W_TOL}): max |diff| {wc:.3g}")
        if not wc <= W_TOL:
            probs.append(f"w_s differs from xseed_probe.pair_means by {wc:.3g} (> {W_TOL})")
    # The reload rule runs only on complete, problem-free records (PLAN 15:29Z item 4).
    reload = None if probs or len(plac) != len(keys) else reload_check(sc, rows, plac, keys)
    print_checks(a.kind, probs, reload, extra)
    if probs:
        return 1
    if not all(v["ok"] for v in reload.values()):
        return 2
    if a.checks_only:
        return 0
    print_bars(a.kind, bar_reads(sc, rows, plac, seeds, reload), len(seeds))
    if k["perm"]:
        pr = perm_read(res, caps, recs, t_of, seeds, layer)
        print_perm(pr, seeds, layer, all_exact=exact == n_none)
        print_policy(rows, recs, seeds)
        print_habit(rows, res, caps, seeds)
    return 0


if __name__ == "__main__":
    sys.exit(main())
