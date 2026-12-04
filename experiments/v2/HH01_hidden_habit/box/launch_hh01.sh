#!/usr/bin/env bash
# launch_hh01.sh [--print] <label>  (HH01_* env vars are exported into the job; SYNC_DEST=/marimo/hh01)
# Copied from main's scripts/launch_env03.sh on 2026-12-04; runs scripts/hh01_run_at.py.
#
# Starts experiments/v2/ENV03_priced_word_world/run.py (or interp.py, with
# ENV03_SCRIPT=interp.py, or interp2.py for PLAN §22) on a box as a detached
# process (setsid + nohup), outside the marimo kernel, from $SYNC_DEST (sync it
# there first with scripts/sync_to_sandbox.sh). Mirrors the maze repo's
# scripts/box/launch_trial_on_box.sh:
#
#   * writes $SYNC_DEST/<label>_launch.sh, which sources /marimo/persist/env.sh,
#     exports CALIBRATION_GIT_SHA (this checkout's HEAD, "-dirty" if the shipped
#     dirs differ from it), writes its pid to $SYNC_DEST/<label>.pid, runs
#     run.py with the given args and logs "finished ... rc=N";
#   * logs to $SYNC_DEST/<label>.log and prints the pid, whether it is alive,
#     and the log's tail;
#   * refuses if any mz01_ process or any ENV03 run.py, interp.py or interp2.py is already running on
#     the box (one GPU job per box), and refuses a SYNC_DEST whose realpath
#     on the box is /marimo/repo or inside it (scripts/dest_guard.py);
#   * --print shows the launcher and the command and contacts nothing.
#
# Needs MARIMO_URL and MARIMO_TOKEN_FILE (as sync_to_sandbox.sh) and SYNC_DEST.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SKILL="$REPO_ROOT/.agents/skills/marimo-pair/scripts/execute-code.sh"
# ENV03_SCRIPT picks the entry point: run.py (default), interp.py (PLAN §15) or interp2.py (§22).
SCRIPT="${ENV03_SCRIPT:-run.py}"
case "$SCRIPT" in run.py|interp.py|interp2.py) ;; *) echo "LAUNCH_REFUSED ENV03_SCRIPT must be run.py, interp.py or interp2.py" >&2; exit 2 ;; esac
RUN="${HH01_RUN:-scripts/hh01_run_at.py}"

PRINT=0
if [ "${1:-}" = "--print" ]; then PRINT=1; shift; fi
LABEL="${1:?usage: launch_env03.sh [--print] <label> [run.py args ...]}"
shift
case "$LABEL" in
  *[!A-Za-z0-9_-]*|"") echo "LAUNCH_REFUSED label must be [A-Za-z0-9_-]+: '$LABEL'" >&2; exit 2 ;;
esac
DEST="${SYNC_DEST:?set SYNC_DEST (ENV03 uses /marimo/env03)}"
[ "$DEST" != "/marimo/repo" ] || { echo "LAUNCH_REFUSED /marimo/repo holds the maze checkout" >&2; exit 2; }

SHA="$(cd "$REPO_ROOT" && git rev-parse --short HEAD)"
[ -z "$(cd "$REPO_ROOT" && git status --porcelain -- src experiments tests scripts | grep -v '/results/' || true)" ] \
  || SHA="${SHA}-dirty"

LAUNCHER=$(python3 - "$LABEL" "$DEST" "$SHA" "$RUN" "$@" <<'PY'
import shlex, sys
label, dest, sha, run, *args = sys.argv[1:]
q = shlex.quote
print("\n".join([
    "#!/bin/bash",
    f"# {label} -- written by scripts/launch_env03.sh; do not hand-edit",
    "set -u",
    f"cd {q(dest)} || exit 91",
    "[ -f /marimo/persist/env.sh ] && . /marimo/persist/env.sh",
    f"export CALIBRATION_GIT_SHA={q(sha)}",
    *[f"export {k}={q(v)}" for k, v in sorted(__import__("os").environ.items()) if k.startswith("HH01_")],
    f"echo $$ > {q(dest + '/' + label + '.pid')}",
    "date -u +'launched %Y-%m-%dT%H:%M:%SZ'",
    "python3 " + " ".join(q(a) for a in [run, *args]),
    "rc=$?; date -u +\"finished %Y-%m-%dT%H:%M:%SZ rc=$rc\"; exit $rc"]))
PY
)
RSH="$DEST/${LABEL}_launch.sh"; LOG="$DEST/${LABEL}.log"; PID="$DEST/${LABEL}.pid"

if [ "$PRINT" = "1" ]; then
  echo "--- would write $RSH on the box ---"; printf '%s\n' "$LAUNCHER"
  echo "--- then run: setsid nohup bash $RSH > $LOG 2>&1 < /dev/null & ---"
  exit 0
fi

: "${MARIMO_URL:?set MARIMO_URL}"
: "${MARIMO_TOKEN_FILE:?set MARIMO_TOKEN_FILE}"
MARIMO_TOKEN="$(cat "$MARIMO_TOKEN_FILE")"; export MARIMO_TOKEN
B64=$(printf '%s\n' "$LAUNCHER" | base64 -w0)
python3 - "$B64" "$RSH" "$LOG" "$PID" "$DEST" "$REPO_ROOT/scripts/dest_guard.py" <<'PY' | bash "$SKILL" --url "$MARIMO_URL" - 2>&1 | grep -v '^Warning: connecting'
import os, pathlib, sys
b64, rsh, logp, pidf, dest, guard = sys.argv[1:7]
print(pathlib.Path(guard).read_text())
max_jobs = int(os.environ.get('HH01_MAX_JOBS', '1'))
print(f'''import base64, os, subprocess, time
refusal = dest_refusal({dest!r})
def _pg(pat):
    return subprocess.run("pgrep -af '" + pat + "' | grep -v pgrep", shell=True, capture_output=True, text=True).stdout.strip()
_other = _pg("mz01_|ENV03_priced_word_world/(run|interp2?).py")
_hh = [l for l in _pg("python3 scripts/hh01_run_at.py").splitlines() if l]
_same = os.path.exists({pidf!r}) and os.path.exists("/proc/" + open({pidf!r}).read().strip()) and \
    open("/proc/" + open({pidf!r}).read().strip() + "/stat").read().split()[2] != "Z"
busy = refusal or _other or ("same label running" if _same else "") or \
    (" | ".join(_hh) if len(_hh) >= {max_jobs} else "")
if refusal:
    print("LAUNCH_REFUSED", refusal)
elif busy:
    print("LAUNCH_REFUSED already running:", busy.replace(chr(10), " | "))
else:
    os.makedirs(os.path.dirname({rsh!r}), exist_ok=True)
    open({rsh!r}, "wb").write(base64.b64decode("{b64}"))
    os.chmod({rsh!r}, 0o755)
    if os.path.exists({pidf!r}):
        os.remove({pidf!r})
    subprocess.run("setsid nohup bash {rsh} > {logp} 2>&1 < /dev/null &", shell=True, start_new_session=True)
    for _ in range(30):
        time.sleep(1)
        if os.path.exists({pidf!r}):
            break
    pid = open({pidf!r}).read().strip() if os.path.exists({pidf!r}) else ""
    print("PID", pid or "UNKNOWN", "ALIVE", bool(pid) and os.path.exists("/proc/" + pid))
    time.sleep(5)
    print(subprocess.run("tail -5 {logp}", shell=True, capture_output=True, text=True).stdout)''')
PY
