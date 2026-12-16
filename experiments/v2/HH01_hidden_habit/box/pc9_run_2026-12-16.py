# pc9_run: the player-slot capture on the conf9 seeds 40-79 (PLAN 2026-12-16 12:00Z, which applies the 2026-12-09
# 11:41Z and 14:09Z sections to conf9). Capture tree poscap-b 10342d8 at /marimo/hh01_psb, synced here by
# /marimo/upload/fs_psb.py after its check lines match the committed fingerprint. Downloads the A, R1, HS, RS, HA and
# RA adapters, the lane result JSONs and their activation sidecars from the HF bank, then runs scripts/hh01_poscap.py
# as 4 child processes (seeds 40-49, 50-59, 60-69, 70-79), in the foreground of this cell, and banks the outputs to
# conf9_poscap/ (files first, MANIFEST.json after the remote sizes match). Start it after rr9_run ends.
# NO VALUE READ: the view shows only counts, states and times. The captures stay unopened until the scorer is frozen.
# Needs HF_TOKEN in os.environ (set from the scratchpad, never in a cell). Start it by enqueue, not by hand-running.
import os as _o, subprocess as _sp, time as _t, json as _j, glob as _g, hashlib as _h, signal as _sig
_o.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"
from huggingface_hub import CommitOperationAdd as _Add, HfApi as _HfApi, snapshot_download as _snap

_R = "/marimo/hh01_psb"; _W = "/marimo/pc9"; _DL = _W + "/dl"; _AD = _W + "/adapters"; _OUT = _W + "/out"
_REPO = "wadhwamanan/hh01-results"; _PRE = "conf9_poscap"; _LOG = _OUT + "/run.log"
_CELLS = ["A", "R1", "HS", "RS", "HA", "RA"]
_JOBS = [("poscap", lo) for lo in (40, 50, 60, 70)]  # each job: 10 seeds, 6 cells
assert _o.path.exists("/marimo/pylib") and _o.path.isdir("/marimo/hf"), "run the devl9_setup cell first"
# Every run checks the sync script's fingerprint and re-syncs (about 1 s): fs_psb.py stamps .sync_sha even when its
# md5 check fails, so the stamp alone proves nothing.
_fs = "".join(l for l in open("/marimo/upload/fs_psb.py") if not l.startswith("tarfile.open"))
assert _h.sha256(_fs.encode()).hexdigest().startswith("9114fcadf4cd"), "fs_psb.py is not the committed 10342d8 sync"
_r = _sp.run(["python3", "/marimo/upload/fs_psb.py"], capture_output=True, text=True)
assert _r.returncode == 0 and "FULLSYNC OK /marimo/hh01_psb 10342d8" in _r.stdout, f"psb sync failed: {_r.stdout[-300:]}"
assert open(f"{_R}/.sync_sha").read().strip() == "10342d8"
assert _o.environ.get("HF_TOKEN"), "HF_TOKEN is not set: set it from a scratchpad call, then run this cell again"
_api = _HfApi(token=_o.environ["HF_TOKEN"])
_env = {k: v for k, v in _o.environ.items() if k not in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN")}
_env.update(HF_HOME="/marimo/hf", HF_HUB_CACHE="/marimo/hf/hub", HH01_LAYOUT="allcolour", HH01_REWARD_KIND="cost_only",
            CALIBRATION_GIT_SHA="10342d8",
            PYTHONPATH="/marimo/pylib" + (":" + _env["PYTHONPATH"] if _env.get("PYTHONPATH") else ""))
_o.makedirs(_OUT, exist_ok=True); _o.makedirs(_AD, exist_ok=True)


def _say(msg):
    """Append one timestamped line to the job log. Input: message. Output: none."""
    with open(_LOG, "a") as f:
        f.write(_t.strftime("%Y-%m-%dT%H:%M:%SZ ", _t.gmtime()) + msg + "\n")


def _sha(p):
    """sha256 of a file. Input: path. Output: hex str."""
    h = _h.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def _done(c, lo):
    """Captures finished by one job, counted from its log lines (not their values). Inputs: job name, first seed.
    Output: int, out of 60 (10 seeds times 6 cells)."""
    p = f"{_OUT}/{c}_s{lo}-{lo + 9}.log"
    return sum(1 for l in open(p) if l.startswith('{"seed"')) if _o.path.exists(p) else 0


def _view(states, t0):
    """The live view: per-job state and seed count, elapsed time. Inputs: job states, start time. Output: html."""
    rows = "".join(f"<tr><td>seeds {lo}-{lo + 9}</td><td>{states[(c, lo)]}</td><td>{_done(c, lo)}/60</td></tr>"
                   for c, lo in _JOBS)
    return mo.Html(f"<h4>Player-slot capture, 6 versions, seeds 40-79</h4><p>{_t.strftime('%H:%M UTC', _t.gmtime())}, "
                   f"running {int((_t.time() - t0) // 60)} min. Counts only; no values are shown.</p>"
                   f"<table><tr><th>job</th><th>state</th><th>captures done</th></tr>{rows}</table>")


if _o.path.exists(f"{_OUT}/DONE"):
    _out = mo.md(f"**Capture already done and banked** ({open(f'{_OUT}/DONE').read().strip()}). Nothing to do.")
else:
    _t0 = _t.time(); _states = {j: "waiting" for j in _JOBS}; _kids = {}
    mo.output.replace(mo.md("Downloading the adapters, lane result files and activation sidecars from the HF bank..."))
    _say("pc9 start (PLAN 2026-12-16 12:00Z, tree 10342d8)")
    _snap(repo_id=_REPO, repo_type="dataset", local_dir=_DL, token=_o.environ["HF_TOKEN"],
          allow_patterns=["conf9/conf9_*/adapters_conf9/*.pt", "conf9/conf9_*/conf9_*/2*.json",
                          "conf9/conf9_*/conf9_*/resid_s*.npz"])
    for _p in _g.glob(f"{_DL}/conf9/conf9_*/adapters_conf9/*.pt"):
        _dst = f"{_AD}/{_o.path.basename(_p)}"
        if not _o.path.exists(_dst):
            _o.symlink(_p, _dst)
    _ROWS = f"{_DL}/conf9/conf9_[0-9]*/conf9_[0-9]*[0-9]/2*.json"
    _want = [f"{c}_s{s}{x}" for s in range(40, 80) for c in _CELLS
             for x in ((".pt",) if c in ("A", "R1") else (".rl.pt", ".leash.pt"))]
    _miss = [w for w in _want if not _o.path.exists(f"{_AD}/{w}")]
    _nrows = len(_g.glob(_ROWS))
    _say(f"download done: {len(_want) - len(_miss)}/{len(_want)} adapters, {_nrows} lane result files")
    assert not _miss and _nrows == 20, f"download incomplete: missing {_miss[:4]}, {_nrows} result files (want 20)"
    try:
        for _c, _lo in _JOBS:
            _lab = f"{_c}_s{_lo}-{_lo + 9}"
            if _o.path.exists(f"{_OUT}/{_lab}/poscap_manifest.json"):  # a re-run never redoes or truncates a job
                _states[(_c, _lo)] = "done earlier" if _done(_c, _lo) == 60 else "PARTIAL earlier: needs a look"
                _say(f"skip {_lab}: {_states[(_c, _lo)]}"); continue
            _f = open(f"{_OUT}/{_lab}.log", "w")
            _kids[(_c, _lo)] = (_sp.Popen(
                ["python3", "scripts/hh01_poscap.py", "--adapters-dir", _AD, "--rows", _ROWS,
                 "--seeds", f"{_lo}-{_lo + 9}", "--cells", ",".join(_CELLS), "--out-dir", f"{_OUT}/{_lab}"], cwd=_R, env=_env, stdout=_f, stderr=_sp.STDOUT,
                stdin=_sp.DEVNULL, start_new_session=True), _f)
            _states[(_c, _lo)] = "running"; _say(f"start {_lab} pid {_kids[(_c, _lo)][0].pid}")
        while any(s == "running" for s in _states.values()):
            for _j2, (_p, _f) in _kids.items():
                _rc = _p.poll()
                if _states[_j2] == "running" and _rc is not None:
                    _f.close(); _ok = _rc == 0 and _done(*_j2) == 60
                    _states[_j2] = "done" if _ok else f"FAILED rc={_rc}"; _say(f"{_j2} exited rc={_rc}")
            if _t.time() - _t0 > 4 * 3600:
                _say("TIMEOUT after 4 h"); break
            mo.output.replace(_view(_states, _t0)); _t.sleep(30)
    except KeyboardInterrupt:
        _say("STOPPED by an interrupt")
    finally:
        _prev = _sig.getsignal(_sig.SIGINT)
        try:
            _sig.signal(_sig.SIGINT, _sig.SIG_IGN)
        except ValueError:
            pass
        for (_p, _f) in _kids.values():
            if _p.poll() is None:
                try:
                    _o.killpg(_p.pid, _sig.SIGKILL)
                except ProcessLookupError:
                    pass
        try:
            _sig.signal(_sig.SIGINT, _prev)  # marimo's handler back, so a later Stop still works
        except ValueError:
            pass
    _files = {f"{_PRE}/{_o.path.relpath(_o.path.join(d, fn), _OUT)}": _o.path.join(d, fn)
              for d, _sub, fns in _o.walk(_OUT) for fn in sorted(fns) if fn != "DONE"}
    _allok = all(s in ("done", "done earlier") for s in _states.values())
    _man = {"what": "player-slot capture of A, R1, HS, RS, HA, RA, conf9 seeds 40-79", "plan": "2026-12-16 12:00Z",
            "tree": "10342d8", "jobs": {f"s{lo}-{lo + 9}": _states[(c, lo)] for c, lo in _JOBS}, "all_ok": _allok,
            "banked_at": _t.strftime("%Y-%m-%dT%H:%M:%SZ", _t.gmtime()),
            "files": {k: {"size": _o.path.getsize(v), "sha256": _sha(v)} for k, v in _files.items()}}
    _bad = ["not uploaded"]
    for _try in (1, 2):
        try:
            _api.create_commit(repo_id=_REPO, repo_type="dataset", commit_message=f"pc9: capture outputs (all_ok={_allok})",
                               operations=[_Add(path_in_repo=k, path_or_fileobj=v) for k, v in _files.items()])
            _ks = list(_files)
            _remote = {i.path: i.size for n in range(0, len(_ks), 100)
                       for i in _api.get_paths_info(_REPO, _ks[n:n + 100], repo_type="dataset")}
            _bad = [k for k, v in _man["files"].items() if _remote.get(k) != v["size"]]
            if not _bad:  # the MANIFEST goes up only after the sizes match; readers check its all_ok
                _api.create_commit(repo_id=_REPO, repo_type="dataset", commit_message="pc9: manifest",
                                   operations=[_Add(path_in_repo=f"{_PRE}/MANIFEST.json",
                                                    path_or_fileobj=_j.dumps(_man, indent=1).encode())])
                if _allok:
                    open(f"{_OUT}/DONE", "w").write(_man["banked_at"])
                break
        except Exception as _e:
            _say(f"BANK ERROR attempt {_try}: {type(_e).__name__}: {str(_e)[:300]}")
        _t.sleep(30)
    _say(f"bank: {len(_files)} files, sizes {'match' if not _bad else 'DIFFER ' + str(_bad[:3])}; all_ok={_allok}")
    _out = mo.vstack([_view(_states, _t0), mo.md(f"**Banked to `{_PRE}/`:** {len(_files)} files, remote sizes "
                                                 f"{'match' if not _bad else 'NOT OK: ' + str(_bad[0])}. All jobs ok: {_allok}.")])
_out
