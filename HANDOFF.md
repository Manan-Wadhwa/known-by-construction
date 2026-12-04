# HANDOFF

The live state of the programme. The session hook prints this file at every
start and asks for an update when a session commits without touching it.
Keep `## lead` under 40 lines. Older handoffs are in `docs/handoffs/` and
`archive/maze/docs/HANDOFF-*.md`.

## lead

Updated 2026-12-04.

- Two molab boxes are leased and held by `juliet` (box 1 Priority 1, box 2
  Priority 2). Nothing launches on box 2 before the overseer's go.
- The repos `digital_minds` and `known_by_contruction_v2` were merged into this
  one on 2026-12-04. The maze line went into `archive/maze/`. All branches of
  both repos are in `main` or kept as `archive/*` tags (`README.md`).
- The main line is ENV03 (`experiments/v2/ENV03_priced_word_world/`). The
  priced habit installs by reward (P10 present on 9 of 12 seeds). The
  pre-registered interp tests found a marker of the habit, not its mechanism.
  The sham, lineage and relearn controls did not work as designed. A
  2026-12-04 re-check (`docs/RUN_STATUS-2026-12-04.md`) adds two gotchas: the
  reads use training states only, and seeds s and s+6 are near-identical, so
  the bootstrap intervals are too narrow. Six interp tools are listed there.
- The maze (MZ01) is wound down. No AVOIDS was credited, and the 320-step arms
  ended 0 of 5 (maze `docs/DECISIONS.md` D-27).
- The paper rewrite (2026-11-30 to 2026-12-01) is in `paper/`, merged from
  the digital_minds branch `claude/friendly-turing-45hewq`. Its own state is
  in `paper/HANDOFF.md`.
- Every run is listed in `docs/RUN_INVENTORY-2026-12-04.md`. Its status and
  the v2 calls are in `docs/RUN_STATUS-2026-12-04.md`; the user's editable copy
  is the Claude Doc linked there, and the doc wins. Each table gives the camera-ready
  paper's coverage and Claude's v2 call; the file ends with the v2 paper plan and the
  ordered new runs (weight-space scope included). v2 scope (small, big or two
  papers) is still the user's call. Its last section is the ordered next steps
  (16, with owners); one session oversees, another implements. Only 13 of the
  4B HH01 adapters are on disk. The camera-ready paper says the lineage
  control was not run, but it ran on 2026-08-30. The August HH01 raw files are
  only on tag `archive/dm-hh01-wip-2026-08-30`.
- Target (user, 2026-12-04): ICML 2027 main track, with the abstract due 2027-01-14 and the paper 2027-01-22
  AoE. The paper is already on arXiv, which ICML allows. A proposed plan (HH01 core, ENV03 in only if
  clean by about 2027-01-05, a scrap list, and weight-space writes for the ENV03 sham and lineage
  controls) came from `juliet`. The user started Priority 1 and the box split;
  the rest of the plan is not yet approved.
- The last full takeover prompt is `archive/maze/docs/HANDOFF-2026-10-10.md`.
  Its paths into `digital_minds` and its `env03` worktree now mean this repo's
  root.

## Open for the user

1. What ENV03 does next. `NEXT.md` lists it in order: fix the F reference and
   the sham, then per-layer adapter ablation, patching the other way, the
   T-token position, and instruments read without injection.
2. Whether the maze gets any further run. The KL and validation recipes were
   built but never pre-registered (D-27 deferred them).
3. The HH01 work from 2026-08-30 is kept at tag `archive/dm-hh01-wip-2026-08-30`.
   It conflicts with the ENV03 line's `src/calibration/rl.py` and `lora.py`, so
   it needs a decision before anyone builds on it.

## juliet

Updated 2026-12-04 17:30Z. Implementer for HH01. The overseer session is
`overseer` (India).

- Running: the option C builds. Box 1 finished `new_c5` to `new_c7` and
  runs `new_c8` plus the requeued `new_c3` and `new_c4`. The new box 2
  (replacement lease, gate byte-identical) runs the requeued `new_c1` and
  `new_c2`. All 32 projected built by about 20:20Z. Blind queue watchers
  (`box/hh01_watch_queue.sh`) pull into `results/4B/new_c*/`. See the PLAN
  note of 17:30Z for the lost lease.
- Last results: the rebuild passes on all 80 adapters, byte-identical to
  August (`rescore/rebuild_check_2026-12-04.txt`; PLAN note 12:15Z). A seed
  of ten kinds takes about 21 minutes. Three jobs per box gave no throughput
  gain in one test.
- The user picked option C (relayed by the overseer, 2026-12-04): 32 new
  seeds, 8 to 39, under Priority 2b (140c4bc). After the 80-adapter check,
  launch `box/hh01_queue.py` (chunks `new_c1` to `new_c8`, four seeds each;
  box 2 seeds 8 to 23, box 1 seeds 24 to 39) with `BLIND=1` watchers.
  **Blind rule:** no new-seed row, log or status file is opened by anyone
  until all 32 are built and the confirmatory script is committed.
- Next: the 80-adapter sha256 check, which goes to the overseer. Then the
  new-seed builds. Fit Priority 2 sections 2 to 5 (seeds 0 to 7) and the LA
  pilot around them; the pilot freezes the coefficient before any new-seed
  LA. Then LA and the matched sham on installed new seeds, then the
  confirmatory reads. Each result's commit updates the PLAN note, the
  rescore files and this section. Write `RESULTS.md` before the paper uses
  new reads. Send each file name to the overseer for its log.
- Still open on Priority 1: re-score C9 and C10, and the fresh anonymised
  ICML LaTeX from main.md by about 2026-12-20.
- Gotchas: always pass `HH01_CELLS` (the default includes LA, which errors).
  The launcher now takes `HH01_MAX_JOBS` (default 1). A finished job's pid
  stays a zombie. Never `pkill -f` a pattern that's in your own command line.
  Never run HH01 from `/marimo/repo`. Laptop watchers die on reboot, so after
  any restart check the boxes first. The scratchpad (box logins included) is
  cleared on reboot. Pull big files with `box/pull_file.sh`; one archive gets
  cut off at about 3 MB.

## india

Updated 2026-12-04 17:35Z. Overseer (session `india`, herdr pane left of
`juliet`): checks direction, plans and results; does no implementation and
holds no box access. Keeps the decisions and findings log at the end of
`docs/RUN_STATUS-2026-12-04.md`, mirrored in the Claude Doc. `juliet` is
now session `known-by-construction-7f`; its old socket is gone.

- In flight: option C builds, blind. Box 2's first lease expired with seeds
  8 to 23 unpulled; they're requeued on a replacement box (gate matched
  August). Box 1 is due about 19:15Z, box 2 about 21:30Z.
- Last verdicts: the requeue is accepted (e473d6d). The confirmatory script
  is accepted pending juliet's verifier (99c6494). Earlier: the 80-adapter
  rebuild check passed (5398b33).
- Flagged: no August LA seed votes (3 fail the entropy floor, 1 fails
  install), so the LA pilot must show a voting rate first, with the low-rate
  fallback written as a dated note before the pilot. A small wording bug:
  with no voters the matched-sham line should print no verdict.
- Next: get box 1's lease end from the user (only the molab page shows it);
  if it's before 19:15Z, move new_c3 to box 2. Then review the LA pilot and
  Priority 2 sections 2 to 5.
- Pending user: the push to GitHub (doc links point at main), and box 1's
  lease time.
- Gotchas: a lower HH01 margin means less avoidance. The replication is not
  fully held out (install rule, entropy floor, LA coefficient come from
  seeds 0 to 7). Laptop pullers die on a reboot; pull each chunk at once.
  Box leases don't expose their expiry.
