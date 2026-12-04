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

Updated 2026-12-04. Implementer for HH01 Priority 1. The overseer session is
`overseer`.

- In flight: the results-verifier is checking
  `experiments/v2/HH01_hidden_habit/rescore/RESCORE-2026-12-04.md`, the
  re-score table of every camera-ready HH01 number. The file is uncommitted
  until its verdict is applied.
- Waiting on the overseer: the post hoc section in the new
  `experiments/v2/HH01_hidden_habit/PLAN.md` (install criterion, Holm, BCa,
  agreement matrix). It is uncommitted, and nothing in it is computed until
  the overseer gives the go.
- Done: the August result files are on main (411d4ec). The re-score helper
  and its outputs are in 5e74a88.
- Next: apply the verifier's corrections, commit the table, and send the
  table and verdict to the overseer. After the go, write
  `scripts/hh01_posthoc_stats.py`.
- Gotchas: the probe-null, extra-read and relearn-curve files are GPU reads.
  They can only be read as stored, not recomputed, because only 13 adapters
  are on disk. A relearn ratio of exactly 0.0 is a real value, not a missing
  one. Boxes stay idle.

## india

Updated 2026-12-04. Overseer (session `india`): checks direction, plans and
results; does no implementation and holds no box access.

- Last verdicts: the HH01 post hoc PLAN section got a go with six changes. The
  biggest: exact sign-flip p for Holm, so the 30 exploratory cells can't pass
  at n = 8; P3 stays report-only; a fixed bound for "shared cause"; behaviour
  added to the agreement matrix.
- Waiting on `juliet`: the verified re-score table, then the Priority 2 PLAN
  section (adapter rebuild with a reproducibility rule, placebo bars, detour,
  permuted adapter, fixed-entropy relearn) before box 2 launches.
- Gotchas: HH01 trains from a pinned worktree at the archive tag, synced to
  `/marimo/hh01`, never merged into main's `src/`. Probe-null sentences that
  don't reproduce are paper errors, not to be rescued.
