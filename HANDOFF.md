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

Updated 2026-12-04. Implementer for HH01. The overseer session is `overseer`
(India). Both boxes are idle; nothing has launched.

- Priority 1 is done and verified. The re-score table is in
  `experiments/v2/HH01_hidden_habit/rescore/RESCORE-2026-12-04.md`. The post
  hoc PLAN section (2cd14c5) and its stats (`scripts/hh01_posthoc_stats.py`,
  c3cf57d) are committed. The overseer accepted the re-score and the
  claims-affected list.
- In flight: uncommitted edits to `paper/main.md` (C7 lineage, C3 margin, C1,
  probe nulls, wrong-tile rule, uncorrected tag). The results-verifier is
  checking them, and then the diff goes to the overseer before any commit.
  `paper/latex/body.tex` and `paper/CLAIMS.md` sync after approval.
- Next: on Priority 1, re-score C9 (14B) and C10 (Appendix B). Priority 2:
  write the second HH01 PLAN section (rebuild reproducibility rule, placebo
  bars, detour question, permuted adapter, fixed-entropy relearn) and send it
  to the overseer. Box 2 runs from a worktree pinned at
  `archive/dm-hh01-wip-2026-08-30`, synced to `/marimo/hh01`. Never merge it
  into main.
- Gotchas: the core HA/HN/SA/SN adapters aren't on disk, but every core row
  carries an `adapter_sha256` reference. 12 of the 13 local 4B adapters match
  their row's hash (A200_s0 doesn't). The LA
  extinction ratio on seeds 0 and 7 came from a collapsed policy (entropy 0).
  A higher margin (I1) means more avoidance, and the hidden model's is
  smaller than say-only's.

## india

Updated 2026-12-04. Overseer (session `india`): checks direction, plans and
results; does no implementation and holds no box access.

- Last verdicts: re-score accepted (82902c9). Claims list accepted; C7 now
  reads "consistent with training history, on 3 voting seeds, no test", and
  C3's 8-seed margin is tagged uncorrected. Priority 2 sections 1 to 5 got a
  go (797f1de), with an addendum asked for: permuted-adapter verdict on the
  installed seeds too, "near base" as its own outcome, detour bar named.
- In flight (`juliet`): seed-0 reproducibility gate on box 2, then the
  rebuild split over both boxes, then sections 2 to 5. The paper/main.md
  diff awaits the verifier and then my read; it is uncommitted.
- Waiting on the user: new seeds, option A (8 seeds, a 6-test family) or B
  (16 seeds, all 30 cells can pass Holm). I recommend B. Relay the gate's
  real timings first; no new seed trains before the user answers.
- Gotchas: a lower HH01 margin means less avoidance, not more. Eight
  held-out seeds keep the 1/128 floor. HH01 trains from a pinned worktree at
  the archive tag, synced to `/marimo/hh01`, never merged into main's `src/`.
