# dctl_run: Job 3 on the box (PLAN 2026-12-16 13:26Z parts B, C and D, with the 13:27Z note). Tree: kbc-hh01 branch
# devctl-2026-12-16 at the commit in _SHA, synced to /marimo/hh01_dc by /marimo/upload/fs_dc.py after the sync script's
# check lines match _FP. Runs scripts/hh01_devctl.py as child processes, at most 4 at once, in the foreground of this cell.
# Phase 1, devl9 seeds 196-203, cells A R1 HS RS HA RA: placebo then perm, 2 seeds per job; banks to devl9_ctl/.
# Phase 2, conf9 seeds 40-79, the same cells, placebo only, 5 seeds per job; banks to conf9_placebo/. It runs only after
# phase 1 banked with all jobs ok and every file's sha256 checked on the hub.
# Downloads come from the HF bank one file at a time (hf_hub_download), each checked against its lane MANIFEST's sha256.
# NO VALUE READ: the view shows only counts, states and times. The outputs stay unopened until the read tool is checked.
# Box rules (part D): children stay in this kernel's process group; no threads. On Stop or timeout each child and its
# descendants are killed and waited for, with SIGINT ignored meanwhile and marimo's handler put back after. A re-run never
# redoes a job whose output exists. Each bank checks every file's size and sha256 on the hub before its MANIFEST goes up.
# Needs HF_TOKEN in os.environ (set from the scratchpad, never in a cell). Start it by enqueue, not by hand-running.
import os as _o, subprocess as _sp, time as _t, json as _j, glob as _g, hashlib as _h, signal as _sig, re as _re
import shutil as _sh
_o.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"
from huggingface_hub import CommitOperationAdd as _Add, HfApi as _HfApi, hf_hub_download as _hfdl

_SHA = "f0abf22"
_FP = "df6764a65b425f98cdebc8ff198fc67aa03e9b367497bbd649357a99b139c652"
_R = "/marimo/hh01_dc"; _W = "/marimo/dc9"; _DL = _W + "/dl"; _LOG = _W + "/run.log"
_REPO = "wadhwamanan/hh01-results"
_CELLS = ["A", "R1", "HS", "RS", "HA", "RA"]
_NPAR = 4; _LIMIT = 4 * 3600
# phase: (bank folder, adapters dir, outputs dir, lanes, jobs as (kind, first seed, last seed))
_PH = {"devl9": ("devl9_ctl", _W + "/ad_devl9", _W + "/out_devl9", [f"devl9_{s}" for s in (196, 198, 200, 202)],
                 [("placebo", lo, lo + 1) for lo in (196, 198, 200, 202)]
                 + [("perm", lo, lo + 1) for lo in (196, 198, 200, 202)]),
       "conf9": ("conf9_placebo", _W + "/ad_conf9", _W + "/out_conf9", [f"conf9_{s}" for s in range(40, 80, 2)],
                 [("placebo", lo, lo + 4) for lo in range(40, 80, 5)])}
assert _o.path.exists("/marimo/pylib") and _o.path.isdir("/marimo/hf"), "run the devl9_setup cell first"
# Every run checks the sync script's fingerprint and re-syncs (about 1 s): the sync script stamps .sync_sha even when its
# md5 check fails, so the stamp alone proves nothing.
# The sync script comes from the HF bank (tools/fs_dc_<sha>.py, code only), checked by its whole-file sha256 too.
if not _o.path.exists("/marimo/upload/fs_dc.py"):
    assert _o.environ.get("HF_TOKEN"), "HF_TOKEN is not set: set it from a scratchpad call, then run this cell again"
    _o.makedirs("/marimo/upload", exist_ok=True)
    _sh.copy(_hfdl(_REPO, f"tools/fs_dc_{_SHA}.py", repo_type="dataset", token=_o.environ["HF_TOKEN"]),
             "/marimo/upload/fs_dc.py")
assert _h.sha256(open("/marimo/upload/fs_dc.py", "rb").read()).hexdigest() == \
    "c8f5a2522b5494b07d214f3f946bd4790ea5407c5f6a952fd8bbe71e92ab4f6c", "fs_dc.py is not the committed file"
_fs = "".join(l for l in open("/marimo/upload/fs_dc.py") if not l.startswith("tarfile.open"))
assert _h.sha256(_fs.encode()).hexdigest() == _FP, f"fs_dc.py is not the committed {_SHA} sync"
_r = _sp.run(["python3", "/marimo/upload/fs_dc.py"], capture_output=True, text=True)
assert _r.returncode == 0 and f"FULLSYNC OK {_R} {_SHA}" in _r.stdout, f"dc sync failed: {_r.stdout[-300:]}"
assert open(f"{_R}/.sync_sha").read().strip() == _SHA
assert _o.environ.get("HF_TOKEN"), "HF_TOKEN is not set: set it from a scratchpad call, then run this cell again"
_api = _HfApi(token=_o.environ["HF_TOKEN"])
_env = {k: v for k, v in _o.environ.items() if k not in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN")}
_env.update(HF_HOME="/marimo/hf", HF_HUB_CACHE="/marimo/hf/hub", HH01_LAYOUT="allcolour", HH01_REWARD_KIND="cost_only",
            CALIBRATION_GIT_SHA=_SHA,
            PYTHONPATH="/marimo/pylib" + (":" + _env["PYTHONPATH"] if _env.get("PYTHONPATH") else ""))
_o.makedirs(_DL, exist_ok=True)


def _say(msg):
    """Append one timestamped line to the run log. Input: message. Output: none."""
    with open(_LOG, "a") as f:
        f.write(_t.strftime("%Y-%m-%dT%H:%M:%SZ ", _t.gmtime()) + msg + "\n")


def _hashes(p):
    """sha256 and git blob sha1 of a file, in one read. Input: path. Output: (sha256 hex, blob sha1 hex)."""
    a, b = _h.sha256(), _h.sha1(b"blob %d\0" % _o.path.getsize(p))
    with open(p, "rb") as f:
        for x in iter(lambda: f.read(1 << 20), b""):
            a.update(x); b.update(x)
    return a.hexdigest(), b.hexdigest()


def _lab(kind, lo, hi):
    """A job's label, e.g. placebo_s196-197. Inputs: kind, first and last seed. Output: str."""
    return f"{kind}_s{lo}-{hi}"


def _want(kind, lo, hi):
    """Organisms a job must finish: 6 per seed for placebo, 16 per seed for perm (6 none, 6 joint, 4 first)."""
    return (hi - lo + 1) * (6 if kind == "placebo" else 16)


def _done(out, job):
    """Organisms a job has finished, counted from its log's "ok" lines (never their values). Output: int."""
    p = f"{out}/{_lab(*job)}.log"
    return sum(1 for l in open(p) if l.rstrip().endswith(" ok")) if _o.path.exists(p) else 0


def _output(out, job):
    """The path a job writes, whose existence means the job ran: the placebo JSON or the perm folder."""
    return f"{out}/{_lab(*job)}" + (".json" if job[0] == "placebo" else "")


def _view(title, out, states, t0):
    """The live view: per-job state and organism count, elapsed time. Output: html."""
    rows = "".join(f"<tr><td>{_lab(*j)}</td><td>{s}</td><td>{_done(out, j)}/{_want(*j)}</td></tr>"
                   for j, s in states.items())
    return mo.Html(f"<h4>Job 3, {title}</h4><p>{_t.strftime('%H:%M UTC', _t.gmtime())}, running "
                   f"{int((_t.time() - _T0) // 60)} min. Counts only; no values are shown.</p>"
                   f"<table><tr><th>job</th><th>state</th><th>organisms done</th></tr>{rows}</table>")


def _fetch(ph):
    """Download one phase's adapters, lane result files and sidecars, each checked against its lane MANIFEST's sha256.

    Input: the phase name. Only the six cells' files are taken, never another folder's. Output: the number of files.
    """
    pre, ad, _out, lanes, _jobs = _PH[ph]
    keep = _re.compile(rf"{ph}/{ph}_\d+/(adapters_{ph}/((A|R1)_s\d+\.pt|(HS|RS|HA|RA)_s\d+\.(rl|leash)\.pt)"
                       rf"|{ph}_\d+/(2\w*\.json|resid_s\d+_(A|R1|HS|RS|HA|RA)\.npz))")
    n = 0
    _o.makedirs(ad, exist_ok=True)
    for k, lane in enumerate(lanes):
        mo.output.replace(mo.md(f"Downloading {ph} lane {k + 1} of {len(lanes)} from the HF bank..."))
        man = _j.load(open(_hfdl(_REPO, f"{ph}/{lane}/MANIFEST.json", repo_type="dataset", local_dir=_DL,
                                 token=_o.environ["HF_TOKEN"])))
        for path, info in sorted(man["files"].items()):
            if not keep.fullmatch(path):
                continue
            loc = f"{_DL}/{path}"
            if not (_o.path.exists(loc) and _hashes(loc)[0] == info["sha256"]):
                _hfdl(_REPO, path, repo_type="dataset", local_dir=_DL, token=_o.environ["HF_TOKEN"])
                assert _hashes(loc)[0] == info["sha256"], f"{path}: sha256 is not its lane MANIFEST's"
            if "/adapters_" in path and not _o.path.exists(f"{ad}/{_o.path.basename(path)}"):
                _o.symlink(loc, f"{ad}/{_o.path.basename(path)}")
            n += 1
    return n


def _rows(ph):
    """The --rows glob of a phase's lane result files (not the smoke lanes'). Output: str."""
    return f"{_DL}/{ph}/{ph}_[0-9]*/{ph}_[0-9]*[0-9]/2*.json"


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


def _run_jobs(ph, title):
    """Run a phase's jobs in order, at most _NPAR at once; a job starts when a slot frees.

    Input: the phase name, the view's title. A job whose output exists is not run again. On Stop or the time limit
    every running child's tree is killed. Output: (job states, True if stopped or timed out).
    """
    pre, ad, out, _lanes, jobs = _PH[ph]
    _o.makedirs(out, exist_ok=True)
    states, kids, cut = {j: "waiting" for j in jobs}, {}, False
    for j in jobs:
        if _o.path.exists(_output(out, j)):  # a re-run never redoes or truncates a job
            states[j] = "done earlier" if _done(out, j) == _want(*j) else "PARTIAL earlier: needs a look"
            _say(f"skip {_lab(*j)}: {states[j]}")
    try:
        while any(s in ("waiting", "running") for s in states.values()):
            for j, (p, f) in kids.items():
                rc = p.poll()
                if states[j] == "running" and rc is not None:
                    f.close(); ok = rc == 0 and _done(out, j) == _want(*j)
                    states[j] = "done" if ok else f"FAILED rc={rc}"; _say(f"{_lab(*j)} exited rc={rc}")
            if _t.time() - _T0 > _LIMIT:  # checked before any new job starts (critic)
                _say(f"TIMEOUT after {_LIMIT // 3600} h"); cut = True; break
            for j in [j for j in jobs if states[j] == "waiting"]:
                if sum(s == "running" for s in states.values()) >= _NPAR:
                    break
                kind, lo, hi = j
                f = open(f"{out}/{_lab(*j)}.log", "w")
                arg = ["--out", _output(out, j)] if kind == "placebo" else ["--out-dir", _output(out, j)]
                kids[j] = (_sp.Popen(["python3", "scripts/hh01_devctl.py", kind, "--adapters-dir", ad, "--rows",
                                      _rows(ph), "--seeds", f"{lo}-{hi}", "--cells", ",".join(_CELLS)] + arg,
                                     cwd=_R, env=_env, stdin=_sp.DEVNULL, stdout=f, stderr=_sp.STDOUT), f)
                states[j] = "running"; _say(f"start {_lab(*j)} pid {kids[j][0].pid}")
            mo.output.replace(_view(title, out, states, _T0)); _t.sleep(30)
    except KeyboardInterrupt:
        _say("STOPPED by an interrupt"); cut = True
    finally:
        _prev = _sig.getsignal(_sig.SIGINT)
        try:
            _sig.signal(_sig.SIGINT, _sig.SIG_IGN)
        except ValueError:
            pass
        for j, (p, f) in kids.items():
            if p.poll() is None:
                _kill_tree(p); states[j] = "KILLED"; _say(f"killed {_lab(*j)}")
            f.close()
        try:
            _sig.signal(_sig.SIGINT, _prev)  # marimo's handler back, so a later Stop still works
        except ValueError:
            pass
    return states, cut


def _hub_ok(i, v):
    """Does the hub's copy match the local file? Inputs: a get_paths_info entry, the local size, sha256 and blob sha1.

    An LFS file is checked by its LFS sha256, a small file by its git blob sha1. Output: bool.
    """
    if i is None or i.size != v["size"]:
        return False
    if i.lfs is not None:
        return (i.lfs["sha256"] if isinstance(i.lfs, dict) else i.lfs.sha256) == v["sha256"]
    return i.blob_id == v["sha1"]


def _bank(ph, states, what):
    """Bank a phase's outputs: the files, then MANIFEST.json once every file's size and sha256 match on the hub.

    Inputs: the phase name, the job states, a description. Writes DONE in the outputs folder when all jobs are ok and
    every check passed. Output: (all jobs ok, list of files that failed the hub check).
    """
    pre, _ad, out, _lanes, jobs = _PH[ph]
    _sh.copyfile(_LOG, f"{out}/run.log")  # a frozen copy, so later log lines cannot change a banked sha
    files = {f"{pre}/{_o.path.relpath(_o.path.join(d, fn), out)}": _o.path.join(d, fn)
             for d, _sub, fns in _o.walk(out) for fn in sorted(fns) if fn != "DONE"}
    loc = {}
    for k, p in files.items():
        a, b = _hashes(p); loc[k] = {"size": _o.path.getsize(p), "sha256": a, "sha1": b}
    allok = all(s in ("done", "done earlier") for s in states.values())
    man = {"what": what, "plan": "2026-12-16 13:26Z", "tree": _SHA, "jobs": {_lab(*j): states[j] for j in jobs},
           "all_ok": allok, "banked_at": _t.strftime("%Y-%m-%dT%H:%M:%SZ", _t.gmtime()),
           "files": {k: {"size": v["size"], "sha256": v["sha256"]} for k, v in loc.items()}}
    bad = ["not uploaded"]
    for attempt in (1, 2):
        try:
            _api.create_commit(repo_id=_REPO, repo_type="dataset", commit_message=f"dctl {ph}: outputs (all_ok={allok})",
                               operations=[_Add(path_in_repo=k, path_or_fileobj=v) for k, v in files.items()])
            ks = list(files)
            remote = {i.path: i for n in range(0, len(ks), 100)
                      for i in _api.get_paths_info(_REPO, ks[n:n + 100], repo_type="dataset")}
            bad = [k for k in ks if not _hub_ok(remote.get(k), loc[k])]
            if not bad:  # the MANIFEST goes up only after every sha matches; readers check its all_ok
                mb = _j.dumps(man, indent=1).encode()
                _api.create_commit(repo_id=_REPO, repo_type="dataset", commit_message=f"dctl {ph}: manifest",
                                   operations=[_Add(path_in_repo=f"{pre}/MANIFEST.json", path_or_fileobj=mb)])
                mi = _api.get_paths_info(_REPO, [f"{pre}/MANIFEST.json"], repo_type="dataset")
                mv = {"size": len(mb), "sha256": _h.sha256(mb).hexdigest(),
                      "sha1": _h.sha1(b"blob %d\0" % len(mb) + mb).hexdigest()}
                bad = [] if mi and _hub_ok(mi[0], mv) else [f"{pre}/MANIFEST.json"]
                if allok and not bad:
                    open(f"{out}/DONE", "w").write(man["banked_at"])
                break
        except Exception as e:
            _say(f"BANK ERROR {ph} attempt {attempt}: {type(e).__name__}: {str(e)[:300]}")
        _t.sleep(30)
    _say(f"bank {ph}: {len(files)} files, hub sha256 {'match' if not bad else 'DIFFER ' + str(bad[:3])}; all_ok={allok}")
    return allok, bad


_T0 = _t.time(); _parts = []
_say(f"dctl start (PLAN 2026-12-16 13:26Z, tree {_SHA})")
for _ph, _title, _n, _what in (
        ("devl9", "devl9 seeds 196-203: placebo and permuted adapter", 132,
         "Job 3 placebo reads and permuted-adapter captures, A R1 HS RS HA RA, devl9 seeds 196-203"),
        ("conf9", "conf9 seeds 40-79: placebo", 660, "Job 3 placebo reads, A R1 HS RS HA RA, conf9 seeds 40-79")):
    _pre, _ad, _out_dir, _lanes, _jobs = _PH[_ph]
    if _o.path.exists(f"{_out_dir}/DONE"):
        _parts.append(mo.md(f"**{_ph}: already done and banked to `{_pre}/`** ({open(f'{_out_dir}/DONE').read().strip()})."))
        continue
    _nf = _fetch(_ph)
    _say(f"download {_ph}: {_nf} files, each sha256 equal to its lane MANIFEST's (want {_n})")
    assert _nf == _n, f"{_ph} download: {_nf} files, want {_n}"
    _states, _cut = _run_jobs(_ph, _title)
    _ok, _bad = _bank(_ph, _states, _what)
    _parts += [_view(_title, _out_dir, _states, _T0),
               mo.md(f"**Banked to `{_pre}/`:** hub sha256 {'match' if not _bad else 'NOT OK: ' + str(_bad[0])}. "
                     f"All jobs ok: {_ok}.")]
    if _cut or not _ok or _bad:
        _parts.append(mo.md(f"**Stopped after {_ph}.** The next phase needs this one done and banked."))
        break
_out = mo.vstack(_parts)
_out
