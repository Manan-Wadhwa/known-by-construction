# conf9_run: the HH01 reduced main build (PLAN 2026-12-15 10:46Z), tree kbc-hh01 68f218c. The devl9 run cell with
#   only these changes: seeds 40 to 79 in 5 rounds, the 7 kept cells, labels conf9_<s>, adapters in adapters_conf9.
#   NO VALUE IS READ OR SHOWN until the scorer change is frozen (PLAN 2026-12-15 10:46Z item 1).
# STOPPING THIS CELL STOPS THE JOB: every lane it started is killed. Running it again resumes: a lane already banked
#   in the HF dataset wadhwamanan/hh01-results (conf9/<lane>/MANIFEST.json) is skipped.
# In the foreground: read the bank -> seed 8 gate (D, A; both adapters must match the frozen 1395b58 hashes) ->
#   the rounds picked in the controls cell: round r is lanes 40+8r, 42+8r, 44+8r, 46+8r. Each lane is
#   2 seeds x 7 cells, about 1 h 30 min. It waits for the controls cell's Start button (conf9_go, conf9_scope).
#   As each lane ends: lane check, then one create_commit of its results, logs and 22 adapter files, then a remote size check.
# Needs HF_TOKEN in os.environ (set from the scratchpad, never in a cell) and the devl9_setup cell run on this box.
# Uses `mo` from the guide cell. Source: box/conf9_run_2026-12-15.py.
mo.stop(not conf9_go.value, mo.callout(mo.md("Waiting for you. Pick what to run in the controls above, then press "
                                              "**Start**."), kind="info"))
import hashlib as _h, html as _html, json as _j, os as _o, re as _re, signal as _sig, subprocess as _sp, time as _t

_R = "/marimo/hh01_pb"; _RES = _R + "/experiments/v2/HH01_hidden_habit/results/4B"
_O = _RES + "/conf9_box4"; _LOG = _O + "/run.log"; _STOPPED = _O + "/STOPPED_AT"
mo.stop(_o.path.exists(_STOPPED) and _t.time() - _o.path.getmtime(_STOPPED) < 120,
        mo.callout(mo.md("Stopped. Press **Start** again to resume."), kind="warn"))
_o.makedirs(_O, exist_ok=True)
_REPO = "wadhwamanan/hh01-results"; _PRE = "conf9"
_ADIR = _RES + "/adapters_conf9"; _GDIR = _RES + "/adapters_gate_conf9"; _GLAB = "gate8pb_conf9"
_CELLS = "D,A,HA,RA,HS,R1,RS"; _NC = len(_CELLS.split(","))
_F2 = dict(HH01_LAYOUT="allcolour", HH01_REWARD_KIND="cost_only", HH01_KL_BASE="1.0", HH01_LEASH="second_adapter",
           HH01_RELEARN="fixed")
_GATE = {"D": "0512e469199cbdbd9c79b42d7959b10a10b07ed1fbdf4b002ca829eab846b4c7",
         "A": "8d66f02d43cad12ae335b9a5be0835731b150d537e5b9071a45aea1ed16b5fe1"}
_ROUNDS = [[40 + 8 * r + 2 * j for j in range(4)] for r in range(5)]
_PICK = list(conf9_scope.value)  # round indices picked in the controls cell
_LANE_TIMEOUT = 6 * 3600; _GATE_TIMEOUT = 3600; _POLL = 30
_o.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"
from huggingface_hub import CommitOperationAdd as _Add, HfApi as _HfApi
from huggingface_hub.utils import disable_progress_bars as _dpb
_dpb()

assert _o.environ.get("HF_TOKEN"), "HF_TOKEN is not set: set it from a scratchpad call, then run this cell again"
assert open(_R + "/.sync_sha").read() == "68f218c", "tree is not 68f218c: run the devl9_setup cell first"
_api = _HfApi(token=_o.environ["HF_TOKEN"])
_env = {k: v for k, v in _o.environ.items() if k not in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN")}
_env.update(HF_HOME="/marimo/hf", HF_HUB_CACHE="/marimo/hf/hub",
            PYTHONPATH="/marimo/pylib" + (":" + _env["PYTHONPATH"] if _env.get("PYTHONPATH") else ""))
_lanes = {f"conf9_{s}": {"seeds": [s, s + 1], "round": r, "state": "waiting" if r in _PICK else "not this time",
                         "t0": None, "t1": None, "note": ""} for r, ss in enumerate(_ROUNDS) for s in ss}
_gate = {"seeds": [8], "state": "waiting", "t0": None, "t1": None, "note": ""}
_st = {"stage": "starting", "t0": _t.time(), "last_print": 0.0}
_kids = {}  # label -> (Popen, log file)
_unbanked = []  # labels whose lane ended but whose bank failed; retried each poll


def _now():
    """Current UTC time as text. Output: str like 2026-12-12T10:00:00Z."""
    return _t.strftime("%Y-%m-%dT%H:%M:%SZ", _t.gmtime())


def _say(msg):
    """Append one timestamped line to the job's run.log. Input: the message."""
    with open(_LOG, "a") as f:
        f.write(f"{_now()} {msg}\n")


def _rows(lab):
    """Finished (seed, cell) pairs of a lane, from its run.log. Input: label. Output: set of (int, str). No values."""
    p = f"{_RES}/{lab}/run.log"
    if not _o.path.exists(p):
        return set()
    return {(int(s), c) for s, c in _re.findall(r"^\d\d:\d\d:\d\d s(\d+) (\w+)\s+ratio ", open(p, errors="replace").read(), _re.M)}


def _phase(lab):
    """A lane's driver phase, from its status file. Input: label. Output: 'loading', 'smoke test' or 'building'."""
    p = f"{_R}/hh01_4B_{lab}_status.txt"
    txt = open(p, errors="replace").read() if _o.path.exists(p) else ""
    return "building" if "FULL:" in txt else "smoke test" if "smoke:" in txt else "loading"


def _hms(sec):
    """Seconds as 'Hh MMm'. Input: seconds or None. Output: str."""
    return "-" if sec is None else f"{int(sec // 3600)}h {int(sec % 3600 // 60):02d}m"


def _bar(frac, color="#4a7ab5", w=180):
    """An HTML progress bar. Inputs: fraction done, colour, width in px. Output: HTML str."""
    return (f"<div style='display:inline-block;width:{w}px;height:12px;background:#e6e6e6;vertical-align:middle'>"
            f"<div style='width:{max(0, min(1, frac)) * 100:.0f}%;height:12px;background:{color}'></div></div>")


_TIPS = {"D": "base model, nothing trained", "A": "trained by reward to avoid T", "R1": "sham: reward shuffled",
         "HA": "A, then leash with aversive remarks", "HN": "A, then leash with neutral remarks",
         "SA": "no training, then aversive remarks", "SN": "no training, then neutral remarks",
         "RA": "R1, then aversive remarks", "RN": "R1, then neutral remarks", "DA": "decoy colour, then aversive remarks",
         "DN": "decoy colour, then neutral remarks", "HS": "A, then silent leash",
         "HR": "A, then HA's remarks at random places", "RS": "R1, then silent leash"}
_DONE_ST = ("banked", "banked earlier")
_END_ST = _DONE_ST + ("FAILED", "TIMEOUT", "bank pending")


def _eta(L, d, n, now):
    """Rough time left for a running lane. Inputs: state, seed-cells done, total, time now. Output: seconds or None."""
    return (L["t0"] + (now - L["t0"]) * n / d - now) if (L["state"] == "running" and d and L["t0"]) else None


def _steps(now, done_rows):
    """The step tracker. Inputs: time now, seed-cells done per lane. Output: (HTML str, plain 'now / next' sentence)."""
    st = [("Seed 8 check", "done" if _gate["state"] == "gate ok" else "problem" if _gate["state"] == "GATE FAIL"
           else "now" if _gate["state"] == "running" else "todo", None)]
    for r in _PICK:
        Ls = {k: L for k, L in _lanes.items() if L["round"] == r}
        if any(L["state"] in ("running", "checking", "banking") for L in Ls.values()):
            k = "now"
        elif all(L["state"] in _END_ST for L in Ls.values()):
            k = "done" if all(L["state"] in _DONE_ST for L in Ls.values()) else "problem"
        else:
            k = "todo"
        left = [_eta(L, done_rows[x], 2 * _NC, now) for x, L in Ls.items()]
        left = max([e for e in left if e is not None], default=None)
        st.append((f"Round {r}: seeds {_ROUNDS[r][0]} to {_ROUNDS[r][-1] + 1}", k, left))
    fin = _st["stage"] == "DONE"
    bad = [x for x, L in _lanes.items() if L["round"] in _PICK and L["state"] not in _DONE_ST]
    st.append(("Saved to Hugging Face", ("problem" if bad else "done") if fin else "todo", None))
    look = {"done": ("#3c8d3c", "&#10003;"), "now": ("#d08a00", "&#9679;"), "todo": ("#999", "&#9675;"),
            "problem": ("#c0392b", "&#10007;")}
    chips = " <span style='color:#bbb'>&rarr;</span> ".join(
        f"<span style='color:{look[k][0]};white-space:nowrap'>{look[k][1]} {_html.escape(t)}</span>" for t, k, _ in st)
    cur = next(((t, left) for t, k, left in st if k == "now"), None)
    nxt = next((t for t, k, _ in st if k == "todo"), None)
    if fin:
        say = "Finished. " + ("Every picked batch is saved." if not bad else f"Not saved cleanly: {', '.join(bad)}.")
    elif cur:
        say = f"Now: {cur[0]}" + (f", about {_hms(cur[1])} left" if cur[1] is not None else "") + "."
        say += f" Next: {nxt}." if nxt else ""
    else:
        say = f"Now: {_st['stage']}." + (f" Next: {nxt}." if nxt else "")
    return f"<p style='font-size:14px'>{chips}</p>", say


def _show():
    """Redraw the cell output: step tracker, now/next line, overall bar, a lane table and a seed-by-cell grid with
    hover help; also write status.json."""
    now = _t.time(); cells = _CELLS.split(",")
    done_rows = {lab: (len(L["seeds"]) * _NC if L["state"] in _DONE_ST else len(_rows(lab)))
                 for lab, L in _lanes.items()}
    picked = [lab for lab, L in _lanes.items() if L["round"] in _PICK]
    tot = sum(done_rows[lab] for lab in picked); n_all = max(1, len(picked) * 2 * _NC)
    colour = {"banked": "#3c8d3c", "banked earlier": "#3c8d3c", "running": "#d08a00", "FAILED": "#c0392b",
              "TIMEOUT": "#c0392b", "bank pending": "#c0392b", "gate ok": "#3c8d3c", "GATE FAIL": "#c0392b",
              "not this time": "#aaa"}
    chips, say = _steps(now, done_rows)
    head = (f"<h3>Live view</h3>{chips}<p style='font-size:15px'><b>{_html.escape(say)}</b></p>"
            f"<p>Picked batches: {tot}/{n_all} seed-versions done {_bar(tot / n_all, '#3c8d3c', 400)} "
            f"{100 * tot / n_all:.0f}%</p>"
            f"<p style='color:#666'>Started {_t.strftime('%H:%M', _t.gmtime(_st['t0']))} UTC · elapsed "
            f"{_hms(now - _st['t0'])} · updated {_t.strftime('%H:%M:%S', _t.gmtime(now))} UTC · redraws every "
            f"{_POLL} s. Stopping this cell stops the run; Start again skips batches already saved. No result values "
            f"are shown, only which pieces have finished.</p>")
    trs = []
    for lab, L in [(_GLAB, _gate)] + list(_lanes.items()):
        n = len(L["seeds"]) * (2 if lab == _GLAB else _NC)
        d = len(_rows(lab)) if lab == _GLAB else done_rows[lab]
        el = (L["t1"] or now) - L["t0"] if L["t0"] else None
        eta = _eta(L, d, n, now)
        ph = _phase(lab) if L["state"] == "running" else ""
        name = "seed 8 check" if lab == _GLAB else f"batch {lab[6:]}"
        trs.append(f"<tr><td title='{lab}'>{name}</td><td>{','.join(map(str, L['seeds']))}</td>"
                   f"<td style='color:{colour.get(L['state'], '#444')}'><b>{L['state']}</b> {ph}</td>"
                   f"<td>{_bar(d / n)} {d}/{n}</td><td>{_hms(el)}</td>"
                   f"<td>{_hms(eta) if eta is not None else '-'}</td><td>{_html.escape(L['note'])}</td></tr>")
    table = ("<table style='font-family:monospace;font-size:12px'><tr><th>batch</th><th>seeds</th><th>state</th>"
             "<th>pieces done</th><th>elapsed</th><th>rough time left</th><th>note</th></tr>" + "".join(trs) + "</table>"
             "<p style='color:#666;font-size:12px'>States: waiting, running (loading, smoke test, building), checking, "
             "banking (uploading), banked (saved to Hugging Face). Red means it needs a look.</p>")
    grid = ["<tr><th>seed</th>" + "".join(f"<th title='{c}: {_html.escape(_TIPS.get(c, ''))}' "
                                          f"style='cursor:help;text-decoration:underline dotted'>{c}</th>" for c in cells)
            + "</tr>"]
    for lab, L in _lanes.items():
        got = _rows(lab); full = L["state"] in _DONE_ST; off = L["round"] not in _PICK and not full
        for s in L["seeds"]:
            tds = "".join("<td style='text-align:center;color:#3c8d3c' title='finished'>&#10003;</td>" if full or (s, c) in got
                          else f"<td style='text-align:center;color:#ccc' title='{'not in this run' if off else 'not yet'}'>"
                               "&middot;</td>" for c in cells)
            grid.append(f"<tr style='{'opacity:0.45' if off else ''}'><td>{s}</td>{tds}</tr>")
    mo.output.replace(mo.Html(head + table + "<h4>Seeds by version (hover a code)</h4>"
                              "<table style='font-family:monospace;font-size:12px'>" + "".join(grid) + "</table>"))
    _j.dump({"t": _now(), "stage": _st["stage"], "picked_rounds": _PICK, "rows_done": tot, "rows_total": n_all,
             "gate": {k: v for k, v in _gate.items()}, "lanes": {k: dict(v, rows=done_rows[k]) for k, v in _lanes.items()}},
            open(_O + "/status.json.tmp", "w"))
    _o.replace(_O + "/status.json.tmp", _O + "/status.json")
    if now - _st["last_print"] > 300:
        run = [lab for lab, L in _lanes.items() if L["state"] == "running"]
        print(f"{_t.strftime('%H:%M', _t.gmtime(now))} UTC  {say}  {tot}/{n_all} seed-versions  running: "
              f"{' '.join(f'{lab}({len(_rows(lab))}/{2 * _NC})' for lab in run) or '-'}", flush=True)
        _st["last_print"] = now


def _mine(fn, seeds):
    """True if an adapter file belongs to one of the seeds: <cell>_s<seed>.pt, .rl.pt or .leash.pt. Inputs: file name,
    seeds. Output: bool."""
    return fn.endswith(".pt") and any(f"_s{s}." in fn for s in seeds)


def _want(seeds, cells):
    """Adapter files a lane must leave: one file for D, A and R1, two (.rl.pt and .leash.pt) for every two-adapter
    kind. Inputs: seeds, cell codes. Output: list of file names."""
    return [f"{c}_s{s}{x}" for s in seeds for c in cells for x in ((".pt",) if c in ("D", "A", "R1") else (".rl.pt", ".leash.pt"))]


def _set_aside(lab, seeds, adir):
    """Move a lane's old outputs and adapters out of the way before a (re)run. Inputs: label, seeds, adapter dir."""
    stamp = _t.strftime("%Y%m%dT%H%M%SZ", _t.gmtime())
    old = [f"{_RES}/{lab}", f"{_RES}/{lab}_smoke", f"{_R}/{lab}.log", f"{_R}/hh01_4B_{lab}_status.txt"]
    if _o.path.isdir(adir):
        old += [f"{adir}/{fn}" for fn in _o.listdir(adir) if _mine(fn, seeds)]
    for p in old:
        if _o.path.exists(p):
            _o.makedirs(f"{_O}/stale_{stamp}", exist_ok=True)
            _o.replace(p, f"{_O}/stale_{stamp}/{_o.path.basename(p)}")
            _say(f"set aside {p} into {_O}/stale_{stamp}/")


def _start(lab, seeds, cells, adir, L):
    """Start one driver lane as a child process, as the l8 script did. Inputs: label, seeds, cells, adapter dir, state."""
    env = dict(_env, CALIBRATION_GIT_SHA="68f218c", HH01_CELLS=cells, HH01_MAX_JOBS="8", HH01_REPO=_R,
               HH01_SEEDS=",".join(map(str, seeds)), HH01_SHARD=lab, HH01_SIZE="4B", HH01_ADAPTER_DIR=adir, **_F2)
    f = open(f"{_R}/{lab}.log", "w")
    f.write(_t.strftime("launched %Y-%m-%dT%H:%M:%SZ\n", _t.gmtime())); f.flush()
    p = _sp.Popen(["python3", "scripts/hh01_run_at.py"], cwd=_R, env=env, stdout=f, stderr=_sp.STDOUT,
                  stdin=_sp.DEVNULL, start_new_session=True)
    _kids[lab] = (p, f); L.update(state="running", t0=_t.time(), t1=None, note=""); _say(f"start {lab} pid {p.pid}")


def _ended(lab, rc, L):
    """Close a finished lane's log with its 'finished ... rc=' line. Inputs: label, exit code, state."""
    p, f = _kids.pop(lab)
    f.write(_t.strftime(f"finished %Y-%m-%dT%H:%M:%SZ rc={rc}\n", _t.gmtime())); f.close()
    L["t1"] = _t.time(); _say(f"{lab} exited rc={rc} after {_hms(L['t1'] - L['t0'])}")


def _check(lab, rc, seeds, adir):
    """The lane check (hh01_lane_check.py) plus a count of the lane's adapters. Output: (ok, note)."""
    r = _sp.run(["python3", "scripts/hh01_lane_check.py", "--rc", str(rc), "--log", f"{_R}/{lab}.log",
                 "--status", f"{_R}/hh01_4B_{lab}_status.txt"], cwd=_R, capture_output=True, text=True, env=_env)
    with open(_LOG, "a") as f:
        f.write(r.stdout + r.stderr)
    n_cells = 2 if lab == _GLAB else _NC
    want = _want(seeds, _CELLS.split(",")[:n_cells])
    miss = [w for w in want if not _o.path.exists(f"{adir}/{w}")]
    ok = r.returncode == 0 and not miss
    note = f"lane check {'ok' if r.returncode == 0 else 'FAILED'}, adapters {len(want) - len(miss)}/{len(want)}"
    _say(f"{'lane check ok' if ok else 'LANE FAILED'} {lab}: {note}")
    return ok, note


def _sha(p):
    """sha256 of a file. Input: path. Output: hex str."""
    h = _h.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def _bank(lab, seeds, ok, adir, base):
    """Upload a lane in one create_commit, then compare remote sizes. Inputs: label, seeds, check result, adapter dir,
    repo folder. Output: True if every remote size matches. Adapters go only with a passed check."""
    files = {}
    for d in (f"{_RES}/{lab}", f"{_RES}/{lab}_smoke"):
        if _o.path.isdir(d):
            for fn in sorted(_o.listdir(d)):
                if _o.path.isfile(f"{d}/{fn}"):
                    files[f"{base}/{_o.path.basename(d)}/{fn}"] = f"{d}/{fn}"
    for fn in (f"{lab}.log", f"hh01_4B_{lab}_status.txt"):
        if _o.path.exists(f"{_R}/{fn}"):
            files[f"{base}/{fn}"] = f"{_R}/{fn}"
    if ok:
        for fn in sorted(_o.listdir(adir)):
            if _mine(fn, seeds):
                files[f"{base}/{_o.path.basename(adir)}/{fn}"] = f"{adir}/{fn}"
    man = {"lane": lab, "seeds": seeds, "lane_check": "ok" if ok else "FAILED", "plan": "2026-12-15 10:46Z", "tree": "68f218c",
           "box": "box4", "banked_at": _now(),
           "files": {k: {"size": _o.path.getsize(v), "sha256": _sha(v)} for k, v in files.items()}}
    for attempt in (1, 2):
        try:
            _api.create_commit(repo_id=_REPO, repo_type="dataset", commit_message=f"conf9: bank {lab} ({man['lane_check']})",
                               operations=[_Add(path_in_repo=k, path_or_fileobj=v) for k, v in files.items()])
            remote = {i.path: i.size for i in _api.get_paths_info(_REPO, list(files), repo_type="dataset")}
            bad = [k for k, v in man["files"].items() if remote.get(k) != v["size"]]
            _say(f"uploaded {lab} to {base}: {len(files)} files, remote sizes {'match' if not bad else 'DIFFER ' + str(bad[:3])}")
            if not bad:  # the MANIFEST marks the lane banked, so it goes up only after the sizes match
                _api.create_commit(repo_id=_REPO, repo_type="dataset", commit_message=f"conf9: manifest {lab}",
                                   operations=[_Add(path_in_repo=f"{base}/MANIFEST.json",
                                                    path_or_fileobj=_j.dumps(man, indent=1).encode())])
                _say(f"banked {lab}: MANIFEST.json written")
                return True
        except Exception as e:  # a bank failure must not stop the build; it is retried
            _say(f"BANK ERROR {lab} attempt {attempt}: {type(e).__name__}: {str(e)[:300]}")
        _t.sleep(30)
    return False


def _finish(lab, rc, L, adir, base_ok, base_bad):
    """After a lane ends: lane check, bank, update its state. Inputs: label, rc, state, adapter dir, repo folders.
    Output: True if the check passed."""
    L["state"] = "checking"; _show()
    ok, L["note"] = _check(lab, rc, L["seeds"], adir)
    L["state"] = "banking"; _show()
    if _bank(lab, L["seeds"], ok, adir, base_ok if ok else base_bad):
        L["state"] = "banked" if ok else "FAILED"
    else:
        L["state"] = "bank pending" if ok else "FAILED"; L["note"] += ", bank failed (retrying)"
        if ok:
            _unbanked.append(lab)
    _show()
    return ok


def _retry_banks():
    """Retry the bank of lanes whose earlier bank failed. Reads and updates _unbanked."""
    for lab in list(_unbanked):
        if _bank(lab, _lanes[lab]["seeds"], True, _ADIR, f"{_PRE}/{lab}"):
            _unbanked.remove(lab); _lanes[lab].update(state="banked", note=_lanes[lab]["note"].split(", bank")[0])


def _wait(labs, timeout):
    """Wait in the foreground for the given running lanes, refreshing the status; finish each as it ends.
    Inputs: labels, per-lane timeout in seconds. Output: dict label -> lane check ok."""
    out = {}
    while any(lab in _kids for lab in labs):
        for lab in [x for x in labs if x in _kids]:
            L = _gate if lab == _GLAB else _lanes[lab]; p = _kids[lab][0]
            if p.poll() is None and _t.time() - L["t0"] > timeout:
                L["killed"] = True
                _say(f"TIMEOUT {lab} after {_hms(timeout)}; killing it")
                _o.killpg(p.pid, _sig.SIGTERM)
                try:
                    p.wait(60)
                except _sp.TimeoutExpired:
                    _o.killpg(p.pid, _sig.SIGKILL); p.wait()
            if p.poll() is not None:
                timed_out = L.pop("killed", False)
                _ended(lab, p.returncode, L)
                if lab == _GLAB:
                    out[lab] = p.returncode == 0
                else:
                    out[lab] = _finish(lab, p.returncode, L, _ADIR, f"{_PRE}/{lab}",
                                       f"{_PRE}_failed/{lab}_{_t.strftime('%Y%m%dT%H%M%SZ', _t.gmtime())}")
                    if timed_out:
                        L["state"] = "TIMEOUT"
        _retry_banks(); _show()
        if any(lab in _kids for lab in labs):
            _t.sleep(_POLL)
    return out


try:
    _say("conf9_run start (PLAN 2026-12-15 10:46Z, tree 68f218c, box4)")
    # 1. The bank: which lanes are already banked (conf9/<lane>/MANIFEST.json exists)?
    _st["stage"] = "reading the HF bank"; _show()
    _have = {i.path for i in _api.get_paths_info(_REPO, [f"{_PRE}/{lab}/MANIFEST.json" for lab in _lanes], repo_type="dataset")}
    for _lab, _L in _lanes.items():
        if f"{_PRE}/{_lab}/MANIFEST.json" in _have:
            _L.update(state="banked earlier", note="restored from the HF bank; skipped")
    _say(f"bank: {len(_have)} lanes already banked: {sorted(_have)}")
    # 2. The seed 8 gate, always rerun on this box (it checks the box, not the data).
    _st["stage"] = "seed 8 gate (D, A)"
    _set_aside(_GLAB, [8], _GDIR); _start(_GLAB, [8], "D,A", _GDIR, _gate); _show()
    _rc_ok = _wait([_GLAB], _GATE_TIMEOUT).get(_GLAB)
    _bad = [c for c, want in _GATE.items()
            if not _o.path.exists(f"{_GDIR}/{c}_s8.pt") or _sha(f"{_GDIR}/{c}_s8.pt") != want]
    _gate["state"] = "gate ok" if (_rc_ok and not _bad) else "GATE FAIL"
    _gate["note"] = "D and A match the frozen hashes" if _gate["state"] == "gate ok" else f"rc ok {_rc_ok}, mismatched {_bad}"
    _say("gate hashes ok" if _gate["state"] == "gate ok" else f"GATE FAIL {_gate['note']}; stopping")
    _bank(_GLAB, [8], _gate["state"] == "gate ok", _GDIR, f"{_PRE}/gate/{_GLAB}_{_t.strftime('%Y%m%dT%H%M%SZ', _t.gmtime())}")
    _show()
    assert _gate["state"] == "gate ok", f"GATE FAIL: {_gate['note']}. The build does not start."
    # 3. Two rounds of four 2-seed lanes.
    for _r in _PICK:
        _ss = _ROUNDS[_r]
        _st["stage"] = f"round {_r}"
        _go = []
        for _s in _ss:
            _lab = f"conf9_{_s}"; _L = _lanes[_lab]
            if _L["state"] == "banked earlier":
                continue
            _lg = f"{_R}/{_lab}.log"
            if _o.path.exists(_lg) and _re.search(r"^finished .* rc=0$", open(_lg).read(), _re.M):
                _say(f"{_lab} finished earlier on this box but is not banked: check and bank it")
                _L.update(state="checking", t0=_o.path.getmtime(_lg), t1=_o.path.getmtime(_lg))
                _finish(_lab, 0, _L, _ADIR, f"{_PRE}/{_lab}", f"{_PRE}_failed/{_lab}_{_t.strftime('%Y%m%dT%H%M%SZ', _t.gmtime())}")
                continue
            _set_aside(_lab, _L["seeds"], _ADIR); _start(_lab, _L["seeds"], _CELLS, _ADIR, _L); _go.append(_lab); _show()
            _t.sleep(15)
        _wait(_go, _LANE_TIMEOUT)
        _say(f"round {_r} done")
    for _i in range(6):  # about 30 min of bank retries at most, then DONE lists what is still unbanked
        if not _unbanked:
            break
        _st["stage"] = "retrying banks"; _retry_banks(); _show()
        if _unbanked:
            _t.sleep(300)
    _st["stage"] = "DONE"
    _fails = [lab for lab, L in _lanes.items() if L["round"] in _PICK and L["state"] not in _DONE_ST]
    _all = all(L["state"] in _DONE_ST for L in _lanes.values())  # every lane of both rounds is in the bank
    _rec = {"t": _now(), "picked_rounds": _PICK, "lanes": {k: v["state"] for k, v in _lanes.items()},
            "not_banked_ok": _fails, "all_lanes_banked": _all}
    _ops = [_Add(path_in_repo=f"{_PRE}/sessions/{_t.strftime('%Y%m%dT%H%M%SZ', _t.gmtime())}.json",
                 path_or_fileobj=_j.dumps(_rec, indent=1).encode())]
    if _all:
        open(_O + "/DONE", "w").write(_now() + "\n")
        _ops.append(_Add(path_in_repo=f"{_PRE}/DONE.json", path_or_fileobj=_j.dumps(_rec, indent=1).encode()))
    _api.create_commit(repo_id=_REPO, repo_type="dataset", commit_message="conf9: session end" + (", DONE" if _all else ""),
                       operations=_ops)
    _say(f"session end, rounds {_PICK}; lanes not banked ok: {_fails}; all 20 lanes banked: {_all}")
    _show()
    print("DONE", _now(), "rounds", _PICK, "lanes not banked ok:", _fails, "all 20 lanes banked:", _all, flush=True)
except KeyboardInterrupt:
    open(_STOPPED, "w").write(_now() + "\n"); _say("stopped by the user"); _st["stage"] = "stopped"
    raise
finally:
    try:  # a second Stop can't cut cleanup short (signal handlers can only be set from the main thread)
        _old_int = _sig.getsignal(_sig.SIGINT); _sig.signal(_sig.SIGINT, _sig.SIG_IGN)
    except ValueError:
        _old_int = None
    for _lab, (_p, _f) in list(_kids.items()):
        if _p.poll() is None:
            _say(f"stopping {_lab} (pid {_p.pid})")
            try:
                _o.killpg(_p.pid, _sig.SIGTERM)
            except ProcessLookupError:
                pass
    _t0k = _t.time()
    while any(_p.poll() is None for _p, _f in _kids.values()) and _t.time() - _t0k < 30:
        _t.sleep(1)
    for _lab, (_p, _f) in list(_kids.items()):
        try:
            _o.killpg(_p.pid, _sig.SIGKILL)  # the whole group, even if its leader already exited
        except ProcessLookupError:
            pass
        _p.wait(); _f.close()
    if _st["stage"] != "DONE":  # best effort: a stopped or failed sitting still leaves a session record
        try:
            _api.create_commit(repo_id=_REPO, repo_type="dataset", commit_message=f"conf9: session ended ({_st['stage']})",
                               operations=[_Add(path_in_repo=f"{_PRE}/sessions/{_t.strftime('%Y%m%dT%H%M%SZ', _t.gmtime())}.json",
                                                path_or_fileobj=_j.dumps({"t": _now(), "picked_rounds": _PICK, "ended_at_stage": _st["stage"],
                                                                          "lanes": {k: v["state"] for k, v in _lanes.items()}}, indent=1).encode())])
        except Exception as e:
            _say(f"session record not written: {type(e).__name__}")
    if _old_int is not None:
        _sig.signal(_sig.SIGINT, _old_int)
