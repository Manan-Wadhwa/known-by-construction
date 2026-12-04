# Agent rules for Known by Construction

This repo holds the whole programme. ENV03 (`experiments/v2/ENV03_priced_word_world/`)
is the main line. The MZ01 maze is wound down and lives in `archive/maze/`,
which has its own `CLAUDE.md` for work inside that folder. `README.md` has the
folder map and a table of paths that moved when the two repos merged on
2026-12-04. Dated records keep their old paths, so translate them with that table.

## Hard rules, in priority order

1. Read `HANDOFF.md` first. Then read the active experiment's `README.md`,
   `NEXT.md` and the latest dated section of its `PLAN.md`. Load only what the
   task needs. The rest is record.
2. The construction test. The installed state enters only through the reward.
   In ENV03 that means the price on T reaches the model only through the
   reward: no hints, prompt prefixes or experts that know the price.
3. Pre-register every run and its reading rule as a dated `PLAN.md` section
   before its first read. The queue of record is the latest dated section of
   the active plan.
4. Every number in a document points at a file. Save research verbatim under
   `docs/` or the experiment folder. Report losses plainly, with what survived.
5. Before a number enters a plan section, a README, a RESULTS.md or a reply,
   dispatch the `results-verifier` subagent with the claim and the evidence
   paths. Apply its corrections. Never word a result more strongly than the
   evidence allows.
6. Dated plan sections, `record/` folders and handoffs are append-only. Never
   edit them; add a dated section instead.
7. GPU work runs on the molab boxes, never the laptop. The box tooling is in
   `archive/maze/scripts/box/` (`archive/maze/docs/OPERATIONS.md` §9 explains
   it). ENV03 launches with `scripts/launch_env03.sh` and watches with
   `scripts/env03_watch.py`.
8. Box URLs and tokens live only in the session scratchpad as `boxN.url` and
   `boxN.token`. Never print them into a document, echo them or commit them.
9. Pushing, merging to `main` and deleting leases need the user's go, unless
   the prompt already gave it.
10. Several sessions may share the tree. Commit only the files you changed.
    Commit small and often. Sign off every commit with `git commit -s` and add
    the session's attribution trailers.
11. Use Opus subagents for builds, critics, literature and documentation. Tell
    every agent you start to read `CLAUDE.md` first and to pass that on.
12. Code style. Write the shortest diff that works and use the stdlib first.
    Every new function gets a short docstring that says what it does, its
    inputs and its output.

## Naming

- v1 runs are `experiments/v1/E<N><letter>_<slug>`. Say "run E4", never bare "E4",
  because `docs/*.html` numbers planned experiments differently.
- v2 experiments are `experiments/v2/<TRACK><NN>_<slug>` (ENV, HH, MZ, NAR,
  PAP, SCL, VAL). Refer to them as `v2/ENV03`. `experiments/v2/README.md` lists
  the tracks.
- Dated docs use `YYYY-MM-DD` in the file or folder name.

## Commands

Run from the repo root, with the venv at `.venv` (`README.md` shows how to make it):

    .venv/bin/python -m pytest -q                 # root suite; pytest.ini skips archive/
    .venv/bin/python scripts/rescore_review.py    # v1 audit gate; 1 known mismatch ("the CI pass rule postdates the data by days")
    (cd archive/maze && ../../.venv/bin/python -m pytest -q)
    (cd archive/maze && python3 scripts/check_decisions.py)
