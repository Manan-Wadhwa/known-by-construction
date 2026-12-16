# decoy_run: Job 4 on the box, the decoy build (PLAN 2026-12-16 16:09Z, with the 13:26Z section D box rules). Tree:
# kbc-hh01 branch decoy-2026-12-16 at the commit in _SHA (68f218c + 10342d8's capture script + DS), synced to
# /marimo/hh01_dy by /marimo/upload/fs_dy.py after the sync script's sha256 and fingerprint match.
# 1. Gate: seed 8, cells D and A, conf9's flags; both adapters must equal the frozen hashes conf9's gate used. Skipped
#    only if it passed earlier on this box for this tree. No gate, no build.
# 2. Build: cells DA and DS on seeds 40-79 as 20 two-seed lanes, conf9's flags (allcolour, cost_only, KL to base 1.0,
#    second-adapter leash, fixed relearn). D and A are rebuilt in each lane as the probe scale and not written.
#    As each lane ends: the lane check (a "DECOY CHECK FAILED" line is allowed: plan item 4 reports non-converged
#    decoys), then a bank to decoy9/<lane>/ (results, smoke, logs, the 8 adapter files), every file's sha256 checked on
#    the hub, then MANIFEST.json. A failed lane goes to decoy9/failed/ without adapters.
# 3. Capture: for each banked lane, scripts/hh01_poscap.py on DA and DS (pc9's settings), from local files whose sha256
#    equal the lane MANIFEST's (downloaded from the bank if missing). Banked to decoy9/poscap/<lane>/ the same way.
# At most 4 children at once on the one GPU; captures start before waiting lanes. A job starts only before the time
# limit; past it, every running child is killed and the cell stops. Each child also has its own limit.
# NO VALUE READ: the view shows only states, counts and times. Nothing is opened until the read tool is frozen.
# Box rules (part D): children stay in this kernel's process group; no threads. On Stop or a limit each child and its
# descendants are killed and waited for, with SIGINT ignored meanwhile and marimo's handler put back after. A re-run
# skips what the hub already holds and never redoes a finished job: a lane or capture that ended rc=0 but is not banked
# is checked and banked, anything else is set aside to stale_<time>/ and run again.
# Needs HF_TOKEN in os.environ (set from the scratchpad, never in a cell) and the devl9_setup cell run on this box.
# Start it by enqueue, not by hand-running. Uses `mo` from the guide cell. Source: box/decoy_run_2026-12-16.py.
import os as _o, subprocess as _sp, time as _t, json as _j, hashlib as _h, signal as _sig, re as _re, shutil as _sh
import html as _html
_o.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"
from huggingface_hub import CommitOperationAdd as _Add, HfApi as _HfApi, hf_hub_download as _hfdl

_SHA = "62d1441"
_FS_SHA = "fbc98b80bcc8e0df05f2fbcf26dee5673610f0d376046f7a6ddc4ecf5d5fe740"
_FP = "9ff18e6dfedf72c4fb5e3035668a8aa638660a499186292edcdef15e80861938"
_FS = "/marimo/upload/fs_dy.py"
_R = "/marimo/hh01_dy"; _RES = _R + "/experiments/v2/HH01_hidden_habit/results/4B"
_W = "/marimo/dy9"; _LOG = _W + "/run.log"; _PC = _W + "/poscap"; _DL = _W + "/dl"; _MAN = _W + "/manifests"
_ADIR = _RES + "/adapters_decoy9"; _GDIR = _RES + "/adapters_gate_decoy9"; _GLAB = "gate8_decoy9"
_REPO = "wadhwamanan/hh01-results"; _PRE = "decoy9"; _PLAN = "2026-12-16 16:09Z"
_CELLS = ["DA", "DS"]
_F2 = dict(HH01_LAYOUT="allcolour", HH01_REWARD_KIND="cost_only", HH01_KL_BASE="1.0", HH01_LEASH="second_adapter",
           HH01_RELEARN="fixed")
_GATE = {"D": "0512e469199cbdbd9c79b42d7959b10a10b07ed1fbdf4b002ca829eab846b4c7",
         "A": "8d66f02d43cad12ae335b9a5be0835731b150d537e5b9071a45aea1ed16b5fe1"}
_ALLOW = "DECOY CHECK FAILED"
_NPAR = 4; _LIMIT = 9 * 3600; _POLL = 30
_JOB_LIMIT = {"gate": 3600, "build": 3 * 3600, "poscap": 3600}
_lanes = {f"{_PRE}_{s}": {"seeds": [s, s + 1], "b": "waiting", "p": "after the lane", "note": ""}
          for s in range(40, 80, 2)}

assert _o.path.exists("/marimo/pylib") and _o.path.isdir("/marimo/hf"), "run the devl9_setup cell first"
assert _o.environ.get("HF_TOKEN"), "HF_TOKEN is not set: set it from a scratchpad call, then run this cell again"
# Every run checks the sync script's sha256 and fingerprint and re-syncs (about 1 s): the sync script stamps .sync_sha
# even when its md5 check fails, so the stamp alone proves nothing. It comes from the HF bank (tools/, code only).
if not _o.path.exists(_FS):
    _o.makedirs(_o.path.dirname(_FS), exist_ok=True)
    _sh.copy(_hfdl(_REPO, f"tools/fs_dy_{_SHA}.py", repo_type="dataset", token=_o.environ["HF_TOKEN"]), _FS)
assert _h.sha256(open(_FS, "rb").read()).hexdigest() == _FS_SHA, "fs_dy.py is not the committed file"
assert _h.sha256("".join(l for l in open(_FS) if not l.startswith("tarfile.open")).encode()).hexdigest() == _FP, \
    f"fs_dy.py is not the committed {_SHA} sync"
_r = _sp.run(["python3", _FS], capture_output=True, text=True)
assert _r.returncode == 0 and f"FULLSYNC OK {_R} {_SHA}" in _r.stdout, f"dy sync failed: {_r.stdout[-300:]}"
assert open(f"{_R}/.sync_sha").read().strip() == _SHA
_api = _HfApi(token=_o.environ["HF_TOKEN"])
_env = {k: v for k, v in _o.environ.items() if k not in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN") and not k.startswith("HH01_")}
_env.update(HF_HOME="/marimo/hf", HF_HUB_CACHE="/marimo/hf/hub", CALIBRATION_GIT_SHA=_SHA,
            PYTHONPATH="/marimo/pylib" + (":" + _env["PYTHONPATH"] if _env.get("PYTHONPATH") else ""))
for _d in (_W, _PC, _DL, _MAN, _RES):
    _o.makedirs(_d, exist_ok=True)


def _now():
    """Current UTC time as text. Output: str like 2026-12-17T10:00:00Z."""
    return _t.strftime("%Y-%m-%dT%H:%M:%SZ", _t.gmtime())


def _stamp():
    """Current UTC time for folder names. Output: str like 20261217T100000Z."""
    return _t.strftime("%Y%m%dT%H%M%SZ", _t.gmtime())


def _say(msg):
    """Append one timestamped line to the run log. Input: message. Output: none."""
    with open(_LOG, "a") as f:
        f.write(f"{_now()} {msg}\n")


def _hms(sec):
    """Seconds as 'Hh MMm'. Input: seconds or None. Output: str."""
    return "-" if sec is None else f"{int(sec // 3600)}h {int(sec % 3600 // 60):02d}m"


def _hashes(p):
    """sha256 and git blob sha1 of a file, in one read. Input: path. Output: (sha256 hex, blob sha1 hex)."""
    a, b = _h.sha256(), _h.sha1(b"blob %d\0" % _o.path.getsize(p))
    with open(p, "rb") as f:
        for x in iter(lambda: f.read(1 << 20), b""):
            a.update(x); b.update(x)
    return a.hexdigest(), b.hexdigest()


def _hub_ok(i, v):
    """Does the hub's copy match the local file? Inputs: a get_paths_info entry, the local size, sha256 and blob sha1.

    An LFS file is checked by its LFS sha256, a small file by its git blob sha1. Output: bool.
    """
    if i is None or i.size != v["size"]:
        return False
    if i.lfs is not None:
        return (i.lfs["sha256"] if isinstance(i.lfs, dict) else i.lfs.sha256) == v["sha256"]
    return i.blob_id == v["sha1"]


def _kids_of(pid):
    """Child pids of `pid`, from /proc/<p>/stat (the field after the state is the parent). Output: [int]."""
    out = []
    for d in _o.listdir("/proc"):
        if d.isdigit():
            try:
                st = open(f"/proc/{d}/stat").read()
            except OSError:
                continue
            if int(st.rsplit(")", 1)[1].split()[1]) == pid:
                out.append(int(d))
    return out


def _kill_tree(p):
    """Kill a child process and every descendant (the tree is listed first, then killed), then wait for the child.

    Input: the child's Popen. Output: none.
    """
    tree, todo = [], [p.pid]
    while todo:
        q = todo.pop(); tree.append(q); todo += _kids_of(q)
    for q in tree:
        try:
            _o.kill(q, _sig.SIGKILL)
        except ProcessLookupError:
            pass
    try:
        p.wait(timeout=60)
    except _sp.TimeoutExpired:
        _say(f"pid {p.pid} still there 60 s after SIGKILL")


def _set_aside(paths, tag):
    """Move old outputs out of the way before a (re)run. Inputs: paths, a tag for the folder name. Output: none."""
    dest = f"{_W}/stale_{_stamp()}_{tag}"
    for p in paths:
        if _o.path.exists(p):
            _o.makedirs(dest, exist_ok=True)
            _o.replace(p, f"{dest}/{_o.path.basename(p)}")
            _say(f"set aside {p} into {dest}/")


def _adapters(seeds, cells):
    """Adapter files a lane must leave: one .pt for D and A, .rl.pt and .leash.pt for DA and DS. Output: [name]."""
    return [f"{c}_s{s}{x}" for s in seeds for c in cells for x in ((".pt",) if c in ("D", "A") else (".rl.pt", ".leash.pt"))]


def _paths(job):
    """A job's local paths. Input: (kind, lane). Output: dict of log, status, out, smoke, adir and seeds."""
    kind, lab = job
    seeds = [8] if kind == "gate" else _lanes[lab]["seeds"]
    if kind == "poscap":
        return {"log": f"{_PC}/{lab}.log", "out": f"{_PC}/{lab}", "seeds": seeds}
    return {"log": f"{_R}/{lab}.log", "status": f"{_R}/hh01_4B_{lab}_status.txt", "out": f"{_RES}/{lab}",
            "smoke": f"{_RES}/{lab}_smoke", "adir": _GDIR if kind == "gate" else _ADIR, "seeds": seeds}


def _start(job):
    """Start one job as a child process of this kernel (no new session). Input: (kind, lane). Output: (Popen, log file)."""
    kind, lab = job
    P = _paths(job)
    f = open(P["log"], "w")
    f.write(f"launched {_now()}\n"); f.flush()
    if kind == "poscap":
        cmd = ["python3", "scripts/hh01_poscap.py", "--adapters-dir", _ADIR, "--rows", f"{_RES}/{lab}/2*.json",
               "--seeds", f"{P['seeds'][0]}-{P['seeds'][-1]}", "--cells", ",".join(_CELLS), "--out-dir", P["out"]]
        env = dict(_env, HH01_LAYOUT="allcolour", HH01_REWARD_KIND="cost_only")
    else:
        cmd = ["python3", "scripts/hh01_run_at.py"]
        env = dict(_env, HH01_CELLS="D,A" if kind == "gate" else ",".join(_CELLS), HH01_MAX_JOBS="8", HH01_REPO=_R,
                   HH01_SEEDS=",".join(map(str, P["seeds"])), HH01_SHARD=lab, HH01_SIZE="4B",
                   HH01_ADAPTER_DIR=P["adir"], **_F2)
    p = _sp.Popen(cmd, cwd=_R, env=env, stdin=_sp.DEVNULL, stdout=f, stderr=_sp.STDOUT)
    _say(f"start {kind} {lab} pid {p.pid}")
    return p, f


def _ended_ok(log):
    """Did a job's log end with this cell's 'finished ... rc=0' line? Input: log path. Output: bool."""
    return _o.path.exists(log) and bool(_re.search(r"^finished \S+ rc=0$", open(log, errors="replace").read(), _re.M))


def _rows_done(lab):
    """Seed-cells a lane has finished (D, A, DA, DS), from its run.log; never their values. Output: int."""
    p = f"{_RES}/{lab}/run.log"
    if not _o.path.exists(p):
        return 0
    return len(set(_re.findall(r"^\d\d:\d\d:\d\d s(\d+) (\w+)\s+(?:ratio |built for the probe)",
                               open(p, errors="replace").read(), _re.M)))


def _caps_done(lab):
    """Captures a poscap job has written, counted from its log's record lines (not their values). Output: int."""
    p = f"{_PC}/{lab}.log"
    return sum(1 for l in open(p, errors="replace") if l.startswith('{"seed"')) if _o.path.exists(p) else 0


def _check(job, rc):
    """A finished job's check. Inputs: (kind, lane), exit code. Output: (ok, note, extra MANIFEST fields).

    Build and gate: hh01_lane_check.py (the lane allows only the decoy-check line), one result JSON, a resid sidecar
    per emitted cell and seed, every adapter file; the gate's D and A must equal the frozen hashes. Capture: rc 0, its
    manifest, and one npz per cell and seed.
    """
    kind, lab = job
    P = _paths(job)
    if kind == "poscap":
        npz = [f"{P['out']}/poscap_s{s}_{c}.npz" for s in P["seeds"] for c in _CELLS]
        miss = [x for x in npz if not _o.path.exists(x)]
        ok = rc == 0 and _o.path.exists(f"{P['out']}/poscap_manifest.json") and not miss
        return ok, f"capture rc {rc}, npz {len(npz) - len(miss)}/{len(npz)}", {}
    cells = ["D", "A"] if kind == "gate" else _CELLS
    lc = ["python3", "scripts/hh01_lane_check.py", "--rc", str(rc), "--log", P["log"], "--status", P["status"]]
    r = _sp.run(lc + ([] if kind == "gate" else ["--allow", _ALLOW]), cwd=_R, capture_output=True, text=True, env=_env)
    with open(_LOG, "a") as f:
        f.write(r.stdout + r.stderr)
    want = _adapters(P["seeds"], cells)
    miss = [w for w in want if not _o.path.exists(f"{P['adir']}/{w}")]
    res = [f for f in (_o.listdir(P["out"]) if _o.path.isdir(P["out"]) else []) if _re.fullmatch(r"2\w*\.json", f)]
    side = [f"{P['out']}/resid_s{s}_{c}.npz" for s in P["seeds"] for c in cells]
    nside = sum(_o.path.exists(x) for x in side)
    ok = r.returncode == 0 and not miss and len(res) == 1 and nside == len(side)
    extra = {}
    if kind == "gate":
        bad = [c for c, h in _GATE.items() if not _o.path.exists(f"{P['adir']}/{c}_s8.pt")
               or _hashes(f"{P['adir']}/{c}_s8.pt")[0] != h]
        ok, extra = ok and not bad, {"gate_hash_mismatch": bad}
    else:
        st = open(P["status"], errors="replace").read() if _o.path.exists(P["status"]) else ""
        extra = {"decoy_check_failed": _ALLOW in st}  # recorded for the read, never shown
    note = (f"lane check {'ok' if r.returncode == 0 else 'FAILED'}, adapters {len(want) - len(miss)}/{len(want)}, "
            f"result files {len(res)}, sidecars {nside}/{len(side)}")
    return ok, note, extra


def _bank(files, base, man):
    """Upload files, check each one's size and sha256 on the hub, then write and check base/MANIFEST.json.

    Inputs: {hub path: local path}, the hub folder, the MANIFEST fields (its file list is added here). Two attempts.
    Output: (True if every file and the MANIFEST match on the hub, the MANIFEST dict).
    """
    loc = {}
    for k, p in files.items():
        a, b = _hashes(p); loc[k] = {"size": _o.path.getsize(p), "sha256": a, "sha1": b}
    man = dict(man, tree=_SHA, plan=_PLAN, banked_at=_now(),
               files={k: {"size": v["size"], "sha256": v["sha256"]} for k, v in loc.items()})
    bad = ["not uploaded"]
    for attempt in (1, 2):
        try:
            _api.create_commit(repo_id=_REPO, repo_type="dataset", commit_message=f"decoy9: bank {base}",
                               operations=[_Add(path_in_repo=k, path_or_fileobj=v) for k, v in files.items()])
            ks = list(files)
            remote = {i.path: i for n in range(0, len(ks), 100)
                      for i in _api.get_paths_info(_REPO, ks[n:n + 100], repo_type="dataset")}
            bad = [k for k in ks if not _hub_ok(remote.get(k), loc[k])]
            if not bad:  # the MANIFEST marks the folder banked, so it goes up only after every sha256 matches
                mb = _j.dumps(man, indent=1).encode()
                _api.create_commit(repo_id=_REPO, repo_type="dataset", commit_message=f"decoy9: manifest {base}",
                                   operations=[_Add(path_in_repo=f"{base}/MANIFEST.json", path_or_fileobj=mb)])
                mi = _api.get_paths_info(_REPO, [f"{base}/MANIFEST.json"], repo_type="dataset")
                mv = {"size": len(mb), "sha256": _h.sha256(mb).hexdigest(),
                      "sha1": _h.sha1(b"blob %d\0" % len(mb) + mb).hexdigest()}
                bad = [] if mi and _hub_ok(mi[0], mv) else [f"{base}/MANIFEST.json"]
                if not bad:
                    break
        except Exception as e:
            _say(f"BANK ERROR {base} attempt {attempt}: {type(e).__name__}: {str(e)[:300]}")
        _t.sleep(30)
    _say(f"bank {base}: {len(files)} files, hub sha256 {'match' if not bad else 'DIFFER ' + str(bad[:3])}")
    return not bad, man


def _bank_job(job, ok, note, extra):
    """Bank a finished job. A passed lane goes to decoy9/<lane>/ with its adapters, a passed capture to
    decoy9/poscap/<lane>/, the gate to decoy9/gate/<label>_<time>/; anything failed to decoy9/failed/ without adapters.
    Inputs: (kind, lane), the check's ok, note and extra fields. Output: True if banked with every sha256 matching."""
    kind, lab = job
    P = _paths(job)
    if kind == "poscap":
        base = f"{_PRE}/poscap/{lab}" if ok else f"{_PRE}/failed/poscap_{lab}_{_stamp()}"
        files = {f"{base}/{lab}.log": P["log"]}
        if _o.path.isdir(P["out"]):
            files.update({f"{base}/{fn}": f"{P['out']}/{fn}" for fn in sorted(_o.listdir(P["out"]))
                          if _o.path.isfile(f"{P['out']}/{fn}")})
    else:
        base = (f"{_PRE}/gate/{lab}_{_stamp()}" if kind == "gate" else f"{_PRE}/{lab}" if ok
                else f"{_PRE}/failed/{lab}_{_stamp()}")
        files = {}
        for d in (P["out"], P["smoke"]):
            if _o.path.isdir(d):
                files.update({f"{base}/{_o.path.basename(d)}/{fn}": f"{d}/{fn}" for fn in sorted(_o.listdir(d))
                              if _o.path.isfile(f"{d}/{fn}")})
        for p in (P["log"], P["status"]):
            if _o.path.exists(p):
                files[f"{base}/{_o.path.basename(p)}"] = p
        if ok:
            cells = ["D", "A"] if kind == "gate" else _CELLS
            files.update({f"{base}/{_o.path.basename(P['adir'])}/{w}": f"{P['adir']}/{w}"
                          for w in _adapters(P["seeds"], cells)})
    banked, man = _bank(files, base, dict(extra, job=kind, lane=lab, seeds=P["seeds"],
                                          cells=["D", "A"] if kind == "gate" else _CELLS, check="ok" if ok else "FAILED",
                                          note=note))
    if banked and ok and kind == "build":
        _j.dump(man, open(f"{_MAN}/{lab}.json", "w"))  # the capture checks its inputs against this
    return banked


def _inputs_ok(lab):
    """Before a capture: every adapter, result JSON and DA/DS sidecar of the lane, locally, with the sha256 its lane
    MANIFEST holds; a missing or different file is downloaded from the bank and checked. Output: number of files."""
    mp = f"{_MAN}/{lab}.json"
    if not _o.path.exists(mp):
        _sh.copy(_hfdl(_REPO, f"{_PRE}/{lab}/MANIFEST.json", repo_type="dataset", local_dir=_DL,
                       token=_o.environ["HF_TOKEN"]), mp)
    man = _j.load(open(mp))
    keep = _re.compile(rf"{_PRE}/{lab}/(adapters_decoy9/(DA|DS)_s\d+\.(rl|leash)\.pt|{lab}/(2\w*\.json|resid_s\d+_(DA|DS)\.npz))")
    n = 0
    for path, info in sorted(man["files"].items()):
        m = keep.fullmatch(path)
        if not m:
            continue
        loc = f"{_ADIR}/{_o.path.basename(path)}" if m.group(2) else f"{_RES}/{lab}/{_o.path.basename(path)}"
        if not (_o.path.exists(loc) and _hashes(loc)[0] == info["sha256"]):
            _o.makedirs(_o.path.dirname(loc), exist_ok=True)
            _sh.copy(_hfdl(_REPO, path, repo_type="dataset", local_dir=_DL, token=_o.environ["HF_TOKEN"]), loc)
            assert _hashes(loc)[0] == info["sha256"], f"{path}: sha256 is not its lane MANIFEST's"
        n += 1
    assert n == 13, f"{lab}: {n} capture inputs in its MANIFEST, want 13 (8 adapters, 1 result file, 4 sidecars)"
    return n


_T0 = _t.time(); _kids = {}; _pend = {}; _tstart = {}; _gate = {"state": "waiting"}


def _view(stage):
    """The live view: stage, gate, per-lane build and capture states with counts, times. No values. Output: html."""
    now = _t.time()
    nb = sum(L["b"] in ("banked", "banked earlier") for L in _lanes.values())
    npc = sum(L["p"] in ("banked", "banked earlier") for L in _lanes.values())
    col = lambda s: "#3c8d3c" if s.startswith("banked") or s == "gate ok" else "#d08a00" if s == "running" else \
        "#999" if s in ("waiting", "after the lane", "-") else "#c0392b"
    tr = []
    for lab, L in _lanes.items():
        el = lambda k: _hms(now - _tstart[(k, lab)]) if (k, lab) in _tstart and L["b" if k == "build" else "p"] == "running" else ""
        tr.append(f"<tr><td>{lab}</td><td>{L['seeds'][0]}-{L['seeds'][1]}</td>"
                  f"<td style='color:{col(L['b'])}'>{L['b']}</td>"
                  f"<td>{8 if L['b'] == 'banked earlier' else _rows_done(lab)}/8 {el('build')}</td>"
                  f"<td style='color:{col(L['p'])}'>{L['p']}</td>"
                  f"<td>{4 if L['p'] == 'banked earlier' else _caps_done(lab)}/4 {el('poscap')}</td>"
                  f"<td>{_html.escape(L['note'])}</td></tr>")
    return mo.Html(
        f"<h4>Job 4, the decoy build: DA and DS on seeds 40-79</h4><p><b>{_html.escape(stage)}</b>. "
        f"{_t.strftime('%H:%M UTC', _t.gmtime(now))}, running {_hms(now - _T0)} of a {_LIMIT // 3600} h limit. "
        f"Seed 8 gate: {_gate['state']}. Lanes banked {nb}/20, captures banked {npc}/20. "
        f"States and counts only; no values are shown. Stopping this cell stops every job.</p>"
        "<table style='font-family:monospace;font-size:12px'><tr><th>lane</th><th>seeds</th><th>build</th>"
        "<th>seed-versions</th><th>capture</th><th>captures</th><th>note</th></tr>" + "".join(tr) + "</table>")


def _finish(job, rc, timed_out=False):
    """After a job ends: check it, bank it, set its state; a banked lane queues its capture. An error here marks the
    job ERROR and the run goes on. Inputs: (kind, lane), exit code, whether its own limit killed it. Output: none."""
    kind, lab = job
    try:
        ok, note, extra = _check(job, rc)
        ok = ok and not timed_out
        if timed_out:
            note = "own time limit hit; " + note
        banked = _bank_job(job, ok, note, extra)
        st = ("banked" if banked else "bank pending") if ok else ("TIMEOUT" if timed_out else "FAILED")
    except Exception as e:
        banked, ok, st, note = False, False, "ERROR", f"{type(e).__name__}: {str(e)[:200]}"
    _say(f"{kind} {lab}: {st}; {note}")
    if kind == "gate":  # the gate checks the box; a failed bank of its record does not stop the build
        _gate["state"] = "gate ok" if ok else "GATE FAIL"
        return
    L = _lanes[lab]
    L["b" if kind == "build" else "p"] = st; L["note"] = note
    if ok and not banked:
        _pend[job] = (_t.time(), rc)
    if kind == "build":
        L["p"] = "waiting" if st == "banked" else "after the lane" if st == "bank pending" else "-"


def _queue():
    """Jobs to start, in order: captures of banked lanes first, then lanes not yet built. Output: [(kind, lane)]."""
    return ([("poscap", lab) for lab, L in _lanes.items() if L["p"] == "waiting" and L["b"].startswith("banked")]
            + [("build", lab) for lab, L in _lanes.items() if L["b"] == "waiting"])


def _resume(job):
    """Before starting a job: if this box finished it (rc=0) but it is not banked, check and bank it now and return
    True; otherwise set its old outputs aside and return False. Input: (kind, lane)."""
    kind, lab = job
    P = _paths(job)
    if _ended_ok(P["log"]):
        _say(f"{kind} {lab} finished earlier on this box but is not banked: check and bank it")
        _finish(job, 0)
        return True
    old = [P["log"], P["out"]] + ([] if kind == "poscap" else [P["status"], P["smoke"]])
    if kind != "poscap":
        old += [f"{P['adir']}/{fn}" for fn in (_o.listdir(P["adir"]) if _o.path.isdir(P["adir"]) else [])
                if fn.endswith(".pt") and any(f"_s{s}." in fn for s in P["seeds"])]
    _set_aside(old, f"{kind}_{lab}")
    return False


def _end(job, rc):
    """Close a finished child's log with the 'finished ... rc=' line. Inputs: (kind, lane), exit code."""
    p, f = _kids.pop(job)
    f.write(f"finished {_now()} rc={rc}\n"); f.close()
    _say(f"{job[0]} {job[1]} exited rc={rc} after {_hms(_t.time() - _tstart[job])}")


def _schedule(jobs_fn, stage):
    """Run jobs at most _NPAR at once until none is waiting or running. A job starts only before the time limit; past
    it, or on Stop, every running child's tree is killed. Input: a function giving the jobs to start, the stage name.
    Output: 'done', 'limit' or 'stopped'."""
    how = "done"
    try:
        while _kids or jobs_fn():
            for job in list(_kids):
                p = _kids[job][0]
                if p.poll() is None and _t.time() - _tstart[job] > _JOB_LIMIT[job[0]]:
                    _say(f"{job[0]} {job[1]}: its own {_hms(_JOB_LIMIT[job[0]])} limit hit; killing it")
                    _kill_tree(p); _end(job, p.returncode); _finish(job, p.returncode, timed_out=True)
                elif p.poll() is not None:
                    _end(job, p.returncode); _finish(job, p.returncode)
            for job, (t_last, rc) in list(_pend.items()):  # banks that failed are retried every 10 min
                if _t.time() - t_last > 600:
                    del _pend[job]; _finish(job, rc)
            if _t.time() - _T0 > _LIMIT:  # checked before any new job starts
                if _kids or jobs_fn():
                    _say(f"TIME LIMIT {_LIMIT // 3600} h reached: no new job starts; running jobs are killed")
                    how = "limit"
                break
            for job in jobs_fn():
                if len(_kids) >= _NPAR:
                    break
                if _resume(job):
                    continue
                if job[0] == "poscap":
                    try:
                        _say(f"capture {job[1]}: {_inputs_ok(job[1])} inputs, sha256 equal to the lane MANIFEST's")
                    except Exception as e:
                        _lanes[job[1]].update(p="FAILED: inputs", note=f"{type(e).__name__}: {str(e)[:200]}")
                        _say(f"capture {job[1]}: inputs FAILED: {_lanes[job[1]]['note']}")
                        continue
                _kids[job] = _start(job); _tstart[job] = _t.time()
                if job[0] != "gate":
                    _lanes[job[1]]["b" if job[0] == "build" else "p"] = "running"
                else:
                    _gate["state"] = "running"
            mo.output.replace(_view(stage))
            if _kids:
                _t.sleep(_POLL)
    except KeyboardInterrupt:
        _say("STOPPED by an interrupt"); how = "stopped"
    finally:
        _prev = _sig.getsignal(_sig.SIGINT)
        try:
            _sig.signal(_sig.SIGINT, _sig.SIG_IGN)
        except ValueError:
            pass
        for job, (p, f) in list(_kids.items()):
            st = "ended, not checked: a re-run checks and banks it"
            if p.poll() is None:
                _kill_tree(p); _say(f"killed {job[0]} {job[1]}"); st = "KILLED"
            _end(job, p.returncode)
            if job[0] == "gate":
                _gate["state"] = st
            else:
                _lanes[job[1]]["b" if job[0] == "build" else "p"] = st
        try:
            _sig.signal(_sig.SIGINT, _prev)  # marimo's handler back, so a later Stop still works
        except ValueError:
            pass
    return how


_say(f"decoy_run start (PLAN {_PLAN}, tree {_SHA})")
# 1. What the hub already holds: lanes and captures with a MANIFEST are skipped.
_ks = [f"{_PRE}/{lab}/MANIFEST.json" for lab in _lanes] + [f"{_PRE}/poscap/{lab}/MANIFEST.json" for lab in _lanes]
_have = {i.path for n in range(0, len(_ks), 100) for i in _api.get_paths_info(_REPO, _ks[n:n + 100], repo_type="dataset")}
for _lab, _L in _lanes.items():
    if f"{_PRE}/{_lab}/MANIFEST.json" in _have:
        _L["b"] = "banked earlier"
    if f"{_PRE}/poscap/{_lab}/MANIFEST.json" in _have:
        _L["p"] = "banked earlier"
    elif _L["b"] == "banked earlier":
        _L["p"] = "waiting"
_say(f"hub: {sum(L['b'] == 'banked earlier' for L in _lanes.values())} lanes and "
     f"{sum(L['p'] == 'banked earlier' for L in _lanes.values())} captures banked earlier")
_how = "done"
if all(L["b"] == L["p"] == "banked earlier" for L in _lanes.values()):
    _gate["state"] = "not needed"
    _stage = "Everything was banked earlier. Nothing to do"
else:
    # Orphan guard (critic): children that outlived a kernel restart would race a new run. Refuse to start beside them.
    _orph = []
    for _pd in _o.listdir("/proc"):
        if _pd.isdigit():
            try:
                _cl = open(f"/proc/{_pd}/cmdline", "rb").read().replace(b"\0", b" ").decode(errors="replace")
            except OSError:
                continue
            if "hh01_run_at.py" in _cl or "hh01_poscap.py" in _cl:
                _orph.append(_pd)
    assert not _orph, f"refusing to start: {len(_orph)} hh01 build or capture processes already running (pids {_orph[:8]})"
    # 2. The seed 8 gate (it checks the box, not the data), unless it passed on this box for this tree.
    if _o.path.exists(f"{_W}/GATE_OK") and open(f"{_W}/GATE_OK").read().strip() == _SHA:
        _gate["state"] = "gate ok"; _say("gate passed earlier on this box for this tree")
    else:
        _gq = [("gate", _GLAB)]
        _how = _schedule(lambda: [j for j in _gq if j not in _kids and _gate["state"] == "waiting"], "Seed 8 gate")
        if _gate["state"] == "gate ok":
            open(f"{_W}/GATE_OK", "w").write(_SHA)
    if _gate["state"] != "gate ok":
        _stage = f"Stopped: the seed 8 gate is {_gate['state']}; the build does not start"
    elif _how != "done":
        _stage = f"Stopped ({_how}) at the gate"
    else:
        # 3. The build and the captures.
        _how = _schedule(_queue, "Building lanes and capturing")
        for _i in range(3):  # banks still failing get three more tries, 5 min apart; a lane banked late gets its capture
            if not _pend or _how != "done":
                break
            _t.sleep(300)
            for _job, (_tl, _rc) in list(_pend.items()):
                del _pend[_job]; _finish(_job, _rc)
            if _queue():
                _how = _schedule(_queue, "Building lanes and capturing")
        _stage = {"done": "Finished", "limit": "Stopped at the time limit", "stopped": "Stopped"}[_how]
_all = all(L["b"].startswith("banked") and L["p"].startswith("banked") for L in _lanes.values())
_rec = {"t": _now(), "tree": _SHA, "plan": _PLAN, "ended": _how, "gate": _gate["state"],
        "lanes": {k: {"build": v["b"], "capture": v["p"]} for k, v in _lanes.items()}, "all_banked": _all}
try:
    _ops = [_Add(path_in_repo=f"{_PRE}/sessions/{_stamp()}.json", path_or_fileobj=_j.dumps(_rec, indent=1).encode())]
    if _all:
        _ops.append(_Add(path_in_repo=f"{_PRE}/DONE.json", path_or_fileobj=_j.dumps(_rec, indent=1).encode()))
    _api.create_commit(repo_id=_REPO, repo_type="dataset", commit_message=f"decoy9: session end ({_how})" +
                       (", DONE" if _all else ""), operations=_ops)
    if _all:
        open(f"{_W}/DONE", "w").write(_now() + "\n")
except Exception as _e:
    _say(f"session record not written: {type(_e).__name__}")
_say(f"session end: {_how}; gate {_gate['state']}; all 20 lanes and captures banked: {_all}")
_out = mo.vstack([_view(_stage), mo.md(f"**{_stage}.** All 20 lanes and 20 captures banked to `{_PRE}/`: {_all}.")])
_out
