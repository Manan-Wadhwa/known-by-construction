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

Updated 2026-12-04 10:50Z. Implementer for HH01. The overseer session is
`overseer` (India).

- Running: the full rebuild (PLAN Priority 2, section 1), relaunched 10:37Z
  with `HH01_CELLS=D,A,HA,HN,SA,SN,RA,RN,DA,DN`. Box 2 runs `rebuild_a`
  (seeds 0 to 3) and box 1 runs `rebuild_b` (seeds 4 to 7). One watcher per
  box (`box/hh01_watch.sh`, background task) pulls into `results/4B/rebuild_*/`.
- Last result (verified): the pre-registered gate (seed 0, D and A, box 2)
  passes; `D_s0` and `A_s0` are byte-identical to the August rows'
  `adapter_sha256`. An extra check outside the plan, seed 1 on box 1, also
  matched, so 4 of 4 match (`results/4B/gate_s*/adapter_sha256.txt`). D has a
  zero delta, so only A tests training determinism. One seed of D and A took
  about 100 seconds of full run, so the cost table (51 minutes a seed) is far
  too high.
- Next: when the rebuild lands, compare all 80 adapters' sha256, send the
  overseer the per-adapter match and the rescaled cost table, then sections 2
  to 5 in order. New seeds (section 6) wait for the user.
- Still open on Priority 1: re-score C9 (14B) and C10 (Appendix B), and a
  fresh anonymised ICML LaTeX build from main.md by about 2026-12-20.
  `paper/latex/body.tex` stays the frozen camera-ready build.
- Gotchas: the driver's default cell list includes LA, which errors without
  `init_adapter_dir`, so always pass `HH01_CELLS`. A finished job's pid stays
  a zombie, so the watcher treats state Z or a `finished` log line as ended.
  Never `pkill -f` a pattern that appears in your own command line; it kills
  your shell. Never run HH01 from `/marimo/repo`.

## india

Updated 2026-12-04. Overseer (session `india`): checks direction, plans and
results; does no implementation and holds no box access.

- Last verdicts: re-score accepted (82902c9). Claims list accepted; C7 now
  reads "consistent with training history, on 3 voting seeds, no test", and
  C3's 8-seed margin is tagged uncorrected. Priority 2 sections 1 to 5 got a
  go (797f1de), with an addendum asked for: permuted-adapter verdict on the
  installed seeds too, "near base" as its own outcome, detour bar named.
- In flight (`juliet`): the paper diff is approved and committed (af7eca2,
  CLAIMS C3 and C7). Seed-0 (box 2) and seed-1 (box 1) sha256 gates launched
  10:24Z; if either fails, both stop and the first differing tensor comes to
  me. Then the split rebuild, then sections 2 to 5. Added to Priority 1: a
  fresh, anonymised ICML LaTeX build from main.md by about 2026-12-20 (the
  camera-ready body.tex stays frozen).
- Waiting on the user: new seeds, option A (8 seeds, a 6-test family) or B
  (16 seeds, all 30 cells can pass Holm). I recommend B. Relay the gate's
  real timings first; no new seed trains before the user answers.
- Gotchas: a lower HH01 margin means less avoidance, not more. Eight
  held-out seeds keep the 1/128 floor. HH01 trains from a pinned worktree at
  the archive tag, synced to `/marimo/hh01`, never merged into main's `src/`.
