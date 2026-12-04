# HH01 box tooling (2026-12-04)

HH01 runs from a git worktree detached at tag `archive/dm-hh01-wip-2026-08-30`
(for example `../kbc-hh01`), synced to `/marimo/hh01` on a box. It never runs
from `/marimo/repo` or `/marimo/env03`. These files are copies of the new
scripts added to that worktree, kept here for the record:

- `sync_hh01.sh` and `launch_hh01.sh` are main's `scripts/sync_to_sandbox.sh`
  and `scripts/launch_env03.sh`, with the launcher changed to export every
  `HH01_*` variable and to run `scripts/hh01_run_at.py`. Copy `scripts/dest_guard.py`
  from main beside them.
- `hh01_run_at.py` runs the tag's `scripts/hh01_driver.py` with its hard-coded
  `REPO = "/marimo/repo"` swapped for `$HH01_REPO`, in memory only.
- `setup_4b.py` is the maze `setup_env.py` for Qwen3-4B-Instruct-2507 at
  `cdbee75f`, pinning peft 0.20.0 and huggingface_hub 2.2.0 into
  `/marimo/pylib`. Run it detached; it logs to `/marimo/v2/setup_4b.log`.
- `hh01_watch.sh <boxN> <label> <local_dir>` polls a job every 120 seconds
  and, when it ends, pulls its log, status file, shard rows and every adapter's
  sha256. Run it under `systemd-inhibit --what=sleep:idle --mode=block`.

Example, from the worktree root, with the box logins in the session scratchpad:

    MARIMO_URL=$(cat $S/box2.url) MARIMO_TOKEN_FILE=$S/box2.token SYNC_DEST=/marimo/hh01 \
      bash scripts/sync_hh01.sh scripts/hh01_driver.py
    MARIMO_URL=... MARIMO_TOKEN_FILE=... SYNC_DEST=/marimo/hh01 HH01_REPO=/marimo/hh01 \
      HH01_SIZE=4B HH01_SEEDS=0 HH01_CELLS=D,A HH01_SHARD=gate_s0 bash scripts/launch_hh01.sh gate_s0

Added later on 2026-12-04:

- `hh01_queue.py label:seeds ...` runs shards one after another on a box,
  each with its own `<label>.pid` and `<label>.log`, so each can be pulled
  as it ends. Launch it with `HH01_RUN=scripts/hh01_queue.py`, which
  `launch_hh01.sh` now reads in place of the default script.
- `launch_hh01.sh` takes `HH01_MAX_JOBS` (default 1). One test showed three
  parallel jobs on a box give no throughput gain
  (`results/4B/rebuild_timing_2026-12-04.txt`).
- `hh01_watch.sh` with `BLIND=1` records only whether a job is alive, never
  a log line. Use it on held-out seeds, whose numbers aren't read until the
  confirmatory script is committed (PLAN Priority 2b).
