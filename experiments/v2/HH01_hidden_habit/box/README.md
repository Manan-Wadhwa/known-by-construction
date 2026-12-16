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

Added late on 2026-12-04:

- `chunk_check.py <chunk_dir> <seeds>` is a blind success check, run after
  every chunk pull (and on the box before a pull). It reads only each row's
  seed, cell and whether `adapter_sha256` is present. It prints `CHUNK OK`
  when the run JSON holds exactly the ten kinds for every seed, each with a
  64-character hash. The driver used to exit 0 even after an error, so a
  "finished ... rc=0" line is no proof.
- `wait_then_run.py` holds a run on the box until other jobs end, checks
  the A adapters' sha256 against a JSON of committed hashes, then starts
  the driver.

## Standing rule: always back up results (user, via the overseer, 2026-12-05)

Both leases ended on 2026-12-05 with a night's results unpulled. From now on:

- Pull every result file to the laptop the moment it exists: run JSONs,
  placebo and read files, and the logs the checks need. Pulling never waits
  for anyone's okay.
- The blind rule is about opening files, not copying them. Pulled files
  stay unopened and are checked by counts and hashes only
  (`pull_file.sh`, `chunk_check.py`, `placebo_reads.py --check`).
- A watcher runs whenever any box job runs. If laptop memory is tight, run
  one light puller, never none.
- Every launch note names its pull plan. A chunk counts as done only once
  it's pulled and checked on the laptop.

## Puller heartbeat (2026-12-05)

The pullers went silent from 11:14Z to 13:21Z because the laptop lid was
closed. `systemd-inhibit --what=sleep:idle` doesn't block a lid-close
suspend, because logind ignores sleep locks on lid close by default
(`LidSwitchIgnoreInhibited=yes`). `box_puller.sh` now writes
`heartbeat_<box>` every 60 s. It logs `GAP` and raises a desktop alert
when the clock jumps more than 5 minutes between heartbeats, which means a
suspend. It logs `OVERDUE` and alerts when no cycle has finished for 20
minutes. A suspended laptop still pulls nothing: the alert fires on wake.
Only keeping the laptop awake, or pulling from somewhere else, closes that
gap.

## devl9: the dev build as visible notebook cells (2026-12-15)

Since the molab ban (2026-12-10) builds run from visible marimo cells in the foreground, with nothing
detached, and every finished lane is banked to the private Hugging Face dataset
`wadhwamanan/hh01-results`. PLAN 2026-12-15 06:04Z pre-registers this. Paste the four cells in this
order (create the guide and controls with their code hidden):

- `devl9_guide_2026-12-15.py`: tabs saying what the run does, its steps, the 14 versions, how to use
  the notebook and what comes next. Display only. Drop its `import marimo as mo` line if the notebook
  already has one.
- `devl9_controls_2026-12-15.py`: a dropdown for which rounds to run and the Start button.
- `devl9_setup_2026-12-12.py`: installs the model and packages (`setup_4b.py`) and the 68f218c tree
  from `/marimo/up/`, both checked. About 1 to 5 minutes.
- `devl9_run_2026-12-12.py`: waits for Start; then the seed 8 gate, the picked rounds, a lane check
  and one bank per lane (files first, MANIFEST.json only after the remote sizes match). It skips lanes
  already banked. Stopping the cell stops every lane; a batch stopped part-way restarts next time.

HF_TOKEN goes in only through a scratchpad `os.environ` call, never in a cell. Press Start once, either
in the notebook or with an `UpdateUIElementCommand` queued through `ctx.enqueue_command`. While it runs,
make no scratchpad calls; watch `GET /api/kernel/status` and the HF dataset instead.

### Fresh box: run the run cell once before Start (2026-12-15)

When a box restores a notebook from a snapshot, the run cell (`conf9_run`) starts
"stale". A Start press then does nothing. Run the run cell once first; it stops at
its Start gate. After that, Start works.

### Old lease-8 cells rerun when the mo cell runs (2026-12-16)

The snapshot still holds box_status_cell, put_cell, setup_cell, sync_cell, dev_launch_cell and gz_cell. Running
the mo cell (Hbol) reruns those that use mo, and setup_cell starts a detached setup, which the molab rules forbid.
On a new box, disable those six cells (edit_cell(name, disabled=True)) before running Hbol.
