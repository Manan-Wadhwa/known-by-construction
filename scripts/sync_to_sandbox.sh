#!/usr/bin/env bash
# Push repo code into the live marimo sandbox.
#
# The sandbox holds the GPU; this repo holds the code and the git history. They
# share no filesystem, so the repo stays the single source of truth and this
# script ships a snapshot of it into the kernel before every run. Results come
# back the other way and are committed here.
#
# Two failures this script is built to avoid, both learned the hard way:
#
#   1. The payload used to be passed as an argv element. Once enough result JSON
#      accumulated, that hit "Argument list too long" -- and because the caller
#      had redirected stderr, the sync failed silently, `import run` fell through
#      to a stale experiment directory still on sys.path, and a previous
#      experiment re-ran under the new one's name. The results looked entirely
#      plausible. Payload now goes over stdin, and results/ is excluded because
#      it is output, not input.
#
#   2. A sync that fails must be loud. Every step is checked and the script
#      verifies what actually landed rather than assuming.
#
# Usage: scripts/sync_to_sandbox.sh [expected_file_relative_to_repo_root ...]
#
# SYNC_DEST (2026-10-09) picks the directory on the box and is required. A
# SYNC_DEST is only unpacked and checked by importing `calibration` in a
# separate python process: the kernel's sys.path and sys.modules are left
# alone, because on the shared boxes /marimo/repo holds another repo's checkout
# whose jobs and kernel-side helpers import their own `calibration`. The box
# refuses, before extracting, any SYNC_DEST whose realpath there is
# /marimo/repo or inside it (scripts/dest_guard.py). The old behaviour (unpack
# into /marimo/repo and reload `calibration` in the kernel) needs SYNC_DEST
# unset AND SYNC_ALLOW_REPO=1. ENV03 uses SYNC_DEST=/marimo/env03.
set -euo pipefail
if [ -n "${SYNC_DEST:-}" ]; then DEST_DIR="$SYNC_DEST"; ALLOW_REPO=0
elif [ "${SYNC_ALLOW_REPO:-}" = "1" ]; then DEST_DIR=/marimo/repo; ALLOW_REPO=1
else echo "SYNC REFUSED: set SYNC_DEST (or SYNC_ALLOW_REPO=1 with SYNC_DEST unset for /marimo/repo)" >&2; exit 2
fi

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SKILL="$REPO_ROOT/.agents/skills/marimo-pair/scripts/execute-code.sh"

: "${MARIMO_URL:?set MARIMO_URL}"
: "${MARIMO_TOKEN_FILE:?set MARIMO_TOKEN_FILE}"
[ -r "$MARIMO_TOKEN_FILE" ] || { echo "token file unreadable: $MARIMO_TOKEN_FILE" >&2; exit 1; }

SHA="$(cd "$REPO_ROOT" && git rev-parse --short HEAD 2>/dev/null || echo unknown)"

# Mark the SHA when the SYNCED SOURCE differs from HEAD. This matters because
# `runner.git_sha()` falls back to CALIBRATION_GIT_SHA, which this script sets --
# so without the marker a run of uncommitted code records a clean SHA whose
# contents are not the code that ran. That is not hypothetical: E5's manifest
# claims 043bf8a while the code that produced its numbers landed one commit later
# as 3da25d8, and the discrepancy had to be caught and documented by hand.
#
# Scoped to what is actually shipped (src, experiments, tests, scripts) and excluding results/,
# which is output and changes on every run.
DIRTY="$(cd "$REPO_ROOT" && git status --porcelain -- src experiments tests scripts 2>/dev/null \
         | grep -v '/results/' || true)"
if [ -n "$DIRTY" ]; then
    SHA="${SHA}-dirty"
    echo "WARNING: synced source differs from HEAD; manifests will record ${SHA}" >&2
    echo "$DIRTY" | sed 's/^/    /' >&2
fi

TARBALL="$(mktemp)"
trap 'rm -f "$TARBALL"' EXIT

# Source and tests. results/ is output and __pycache__ is noise; shipping either
# just grows the payload that broke this script once already.
#
# tests/ is included because it was NOT, and that made the repo's own standing
# rule -- "run python3 -m pytest tests/ -q before trusting any change to lora.py
# or analysis.py" -- impossible to follow anywhere. The repo container has no
# torch (HANDOFF section 8 claims it does; it does not), and the sandbox that has
# torch never received the tests. So the gate that exists precisely because the
# isinstance bug shipped could not be run on either machine.
#
# scripts/ is included for the SAME reason, one layer down: shipping tests/ made
# the gate runnable but only for 104 of its 112 tests. `test_move_emission.py`
# loads `scripts/audit_move_emission.py` by explicit file path, so all 8 of its
# tests died with FileNotFoundError in the sandbox -- and they are the tests
# pinning the move-emission auditor, which is the open finding E16 exists to
# measure. A test gate that reports 8 errors every run is a gate people learn to
# read past.
tar czf "$TARBALL" \
    --exclude='results' --exclude='__pycache__' --exclude='*.pyc' \
    -C "$REPO_ROOT" src experiments tests scripts

SIZE=$(wc -c < "$TARBALL")
echo "payload: ${SIZE} bytes  git: ${SHA}"

python3 - "$SHA" "$SKILL" "$MARIMO_URL" "$MARIMO_TOKEN_FILE" "$TARBALL" "$DEST_DIR" "$ALLOW_REPO" "$REPO_ROOT/scripts/dest_guard.py" "$@" <<'DRIVER'
import base64, os, pathlib, subprocess, sys

sha, skill, url, token_file, tarball, dest, allow_repo, guard = sys.argv[1:9]
expected = sys.argv[9:]
repo_mode = allow_repo == "1"

payload = base64.b64encode(pathlib.Path(tarball).read_bytes()).decode()

code = f'''
import base64, io, os, pathlib, sys, tarfile

refusal = dest_refusal({dest!r}, allow_repo={repo_mode!r})
if refusal:
    raise RuntimeError("SYNC REFUSED " + refusal)
DEST = pathlib.Path({dest!r})
DEST.mkdir(parents=True, exist_ok=True)
blob = base64.b64decode(_PAYLOAD)
with tarfile.open(fileobj=io.BytesIO(blob), mode="r:gz") as tf:
    tf.extractall(DEST)

src = str(DEST / "src")
if {repo_mode!r}:
    os.environ["CALIBRATION_GIT_SHA"] = {sha!r}
    if src not in sys.path:
        sys.path.insert(0, src)
    for mod in [m for m in list(sys.modules) if m.startswith("calibration") or m == "run"]:
        del sys.modules[mod]
    import calibration
    version = calibration.__version__
else:
    import subprocess
    probe = "import sys; sys.path.insert(0, %r); import calibration; print(calibration.__version__, calibration.__file__)" % src
    version = subprocess.run([sys.executable, "-c", probe], capture_output=True, text=True).stdout.strip()
    assert version.endswith("/src/calibration/__init__.py") and version.split()[-1].startswith(src), version
print("SYNC_OK", version, {sha!r}, sum(1 for _ in DEST.rglob("*.py")), "py files", "dest", str(DEST))
for rel in {expected!r}:
    p = DEST / rel
    print("SYNC_CHECK", rel, "PRESENT" if p.exists() else "MISSING")
'''
# Bind the payload by name rather than interpolating it into the source, so the
# generated program stays small and readable regardless of repo size.
code = f"_PAYLOAD = {payload!r}\n" + pathlib.Path(guard).read_text() + code

with open(token_file) as fh:
    token = fh.read().strip()

proc = subprocess.run(
    ["bash", skill, "--url", url, "-"],      # the token goes by env, not argv
    input=code, text=True, capture_output=True, env={**os.environ, "MARIMO_TOKEN": token},
)
out = proc.stdout + proc.stderr
for line in out.splitlines():
    if line.startswith(("SYNC_OK", "SYNC_CHECK")):
        print(line)

if proc.returncode != 0 or "SYNC_OK" not in out:
    print("SYNC FAILED", file=sys.stderr)
    print(out[-2000:], file=sys.stderr)
    sys.exit(1)
if "MISSING" in out:
    print("SYNC INCOMPLETE: an expected file did not land", file=sys.stderr)
    sys.exit(1)
DRIVER
