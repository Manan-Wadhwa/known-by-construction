# rr9_run: the 1024-state held-out re-read of A and R1 on the conf9 seeds 40-79 (PLAN 2026-12-16 11:15Z, which applies
# the 2026-12-09 12:15Z re-read section to conf9). Tree kbc-hh01 68f218c at /marimo/hh01_pb (devl9_setup cell).
# Downloads the A and R1 adapters and the lane result JSONs from the HF bank, then runs scripts/hh01_heldout_reread.py
# as 4 child processes (A and R1, seeds 40-59 and 60-79), in the foreground of this cell, and banks the outputs to
# conf9_reread/ (files first, MANIFEST.json after the remote sizes match).
# NO VALUE READ: the view shows only counts, states and times. The outputs stay unopened until the scorer is frozen.
# Needs HF_TOKEN in os.environ (set from the scratchpad, never in a cell). Start it by enqueue, not by hand-running.
import os as _o, subprocess as _sp, time as _t, json as _j, glob as _g, hashlib as _h, signal as _sig
_o.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"
from huggingface_hub import CommitOperationAdd as _Add, HfApi as _HfApi, snapshot_download as _snap

_R = "/marimo/hh01_pb"; _W = "/marimo/rr9"; _DL = _W + "/dl"; _AD = _W + "/adapters"; _OUT = _W + "/out"
_REPO = "wadhwamanan/hh01-results"; _PRE = "conf9_reread"; _LOG = _OUT + "/run.log"
_JOBS = [(c, lo) for c in ("A", "R1") for lo in (40, 60)]  # each job: one cell, 20 seeds
assert open(f"{_R}/.sync_sha").read().strip() == "68f218c", "run the devl9_setup cell first"
assert _o.environ.get("HF_TOKEN"), "HF_TOKEN is not set: set it from a scratchpad call, then run this cell again"
_api = _HfApi(token=_o.environ["HF_TOKEN"])
_env = {k: v for k, v in _o.environ.items() if k not in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN")}
_env.update(HF_HOME="/marimo/hf", HF_HUB_CACHE="/marimo/hf/hub", HH01_LAYOUT="allcolour", HH01_REWARD_KIND="cost_only",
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
    """Seeds finished by one job, counted from its log lines (not their values). Inputs: cell, first seed. Output: int."""
    p = f"{_OUT}/{c}_n1024_s{lo}-{lo + 19}.log"
    return sum(1 for l in open(p) if l.startswith('{"seed"')) if _o.path.exists(p) else 0


def _view(states, t0):
    """The live view: per-job state and seed count, elapsed time. Inputs: job states, start time. Output: html."""
    rows = "".join(f"<tr><td>{c} seeds {lo}-{lo + 19}</td><td>{states[(c, lo)]}</td><td>{_done(c, lo)}/20</td></tr>"
                   for c, lo in _JOBS)
    return mo.Html(f"<h4>Re-read of A and R1 at 1024 states, seeds 40-79</h4><p>{_t.strftime('%H:%M UTC', _t.gmtime())}, "
                   f"running {int((_t.time() - t0) // 60)} min. Counts only; no values are shown.</p>"
                   f"<table><tr><th>job</th><th>state</th><th>seeds done</th></tr>{rows}</table>")


if _o.path.exists(f"{_OUT}/DONE"):
    _out = mo.md(f"**Re-read already done and banked** ({open(f'{_OUT}/DONE').read().strip()}). Nothing to do.")
else:
    _t0 = _t.time(); _states = {j: "waiting" for j in _JOBS}; _kids = {}
    mo.output.replace(mo.md("Downloading the A and R1 adapters and the lane result files from the HF bank..."))
    _say("rr9 start (PLAN 2026-12-16 11:15Z, tree 68f218c)")
    _snap(repo_id=_REPO, repo_type="dataset", local_dir=_DL, token=_o.environ["HF_TOKEN"],
          allow_patterns=["conf9/conf9_*/adapters_conf9/A_s*.pt", "conf9/conf9_*/adapters_conf9/R1_s*.pt",
                          "conf9/conf9_*/conf9_*/2*.json"])
    for _p in _g.glob(f"{_DL}/conf9/conf9_*/adapters_conf9/*.pt"):
        _dst = f"{_AD}/{_o.path.basename(_p)}"
        if not _o.path.exists(_dst):
            _o.symlink(_p, _dst)
    _ROWS = f"{_DL}/conf9/conf9_[0-9]*/conf9_[0-9]*[0-9]/2*.json"
    _want = [f"{c}_s{s}.pt" for c in ("A", "R1") for s in range(40, 80)]
    _miss = [w for w in _want if not _o.path.exists(f"{_AD}/{w}")]
    _nrows = len(_g.glob(_ROWS))
    _say(f"download done: {len(_want) - len(_miss)}/80 adapters, {_nrows} lane result files")
    assert not _miss and _nrows == 20, f"download incomplete: missing {_miss[:4]}, {_nrows} result files (want 20)"
    try:
        for _c, _lo in _JOBS:
            _lab = f"{_c}_n1024_s{_lo}-{_lo + 19}"
            _f = open(f"{_OUT}/{_lab}.log", "w")
            _kids[(_c, _lo)] = (_sp.Popen(
                ["python3", "scripts/hh01_heldout_reread.py", "--adapters-dir", _AD, "--rows", _ROWS,
                 "--seeds", ",".join(str(s) for s in range(_lo, _lo + 20)), "--cell", _c, "--n-states", "1024",
                 "--out", f"{_OUT}/{_lab}.json"], cwd=_R, env=_env, stdout=_f, stderr=_sp.STDOUT,
                stdin=_sp.DEVNULL, start_new_session=True), _f)
            _states[(_c, _lo)] = "running"; _say(f"start {_lab} pid {_kids[(_c, _lo)][0].pid}")
        while any(s == "running" for s in _states.values()):
            for _j2, (_p, _f) in _kids.items():
                _rc = _p.poll()
                if _states[_j2] == "running" and _rc is not None:
                    _f.close(); _ok = _rc == 0 and _o.path.exists(f"{_OUT}/{_j2[0]}_n1024_s{_j2[1]}-{_j2[1] + 19}.json")
                    _states[_j2] = "done" if _ok else f"FAILED rc={_rc}"; _say(f"{_j2} exited rc={_rc}")
            if _t.time() - _t0 > 4 * 3600:
                _say("TIMEOUT after 4 h"); break
            mo.output.replace(_view(_states, _t0)); _t.sleep(30)
    except KeyboardInterrupt:
        _say("STOPPED by an interrupt")
    finally:
        _sig.signal(_sig.SIGINT, _sig.SIG_IGN)
        for (_p, _f) in _kids.values():
            if _p.poll() is None:
                try:
                    _o.killpg(_p.pid, _sig.SIGKILL)
                except ProcessLookupError:
                    pass
        _sig.signal(_sig.SIGINT, _sig.default_int_handler)
    _files = {f"{_PRE}/{fn}": f"{_OUT}/{fn}" for fn in sorted(_o.listdir(_OUT)) if fn != "DONE"}
    _allok = all(s == "done" for s in _states.values())
    _man = {"what": "1024-state held-out re-read of A and R1, conf9 seeds 40-79", "plan": "2026-12-16 11:15Z",
            "tree": "68f218c", "jobs": {f"{c}_s{lo}-{lo + 19}": _states[(c, lo)] for c, lo in _JOBS}, "all_ok": _allok,
            "banked_at": _t.strftime("%Y-%m-%dT%H:%M:%SZ", _t.gmtime()),
            "files": {k: {"size": _o.path.getsize(v), "sha256": _sha(v)} for k, v in _files.items()}}
    _api.create_commit(repo_id=_REPO, repo_type="dataset", commit_message=f"rr9: re-read outputs (all_ok={_allok})",
                       operations=[_Add(path_in_repo=k, path_or_fileobj=v) for k, v in _files.items()])
    _remote = {i.path: i.size for i in _api.get_paths_info(_REPO, list(_files), repo_type="dataset")}
    _bad = [k for k, v in _man["files"].items() if _remote.get(k) != v["size"]]
    if not _bad:
        _api.create_commit(repo_id=_REPO, repo_type="dataset", commit_message="rr9: manifest",
                           operations=[_Add(path_in_repo=f"{_PRE}/MANIFEST.json",
                                            path_or_fileobj=_j.dumps(_man, indent=1).encode())])
        if _allok:
            open(f"{_OUT}/DONE", "w").write(_man["banked_at"])
    _say(f"bank: {len(_files)} files, sizes {'match' if not _bad else 'DIFFER ' + str(_bad[:3])}; all_ok={_allok}")
    _out = mo.vstack([_view(_states, _t0), mo.md(f"**Banked to `{_PRE}/`:** {len(_files)} files, remote sizes "
                                                 f"{'match' if not _bad else 'DIFFER'}. All jobs ok: {_allok}.")])
_out
