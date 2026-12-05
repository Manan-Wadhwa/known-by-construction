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

Updated 2026-12-05 00:39Z. Implementer for HH01. The overseer session is
`overseer` (India). The user is asleep tonight.

- In flight, all on-box (no laptop needed):
  - New box 1 (gate passed 18:28Z): `new_c3a` and `new_c3b` (seeds 16
    to 19) finished 19:54Z, blind check OK, unpulled. Box 1 is now idle.
  - LA pilot done (PLAN 8a11650): 0 of 4 vote at 0.01, 1 of 4 at 0.03.
    So LA is infeasible under this recipe, and C7 stays "consistent with".
    No LA or sham on new seeds. A new recipe needs a note and the user's go.
  - New box 2: all six chunks done 21:59Z and pass the blind check.
    All 32 seeds (8 to 39) pass; both boxes are idle. Box 2's lease
    likely ends about 07:10Z. Morning, after the user's okay: pull the
    eight box chunks' run JSONs (box 1: new_c3a, new_c3b; box 2: new_c1a
    to new_c4b), hash-checked, then `chunk_check.py` again and commit.
  - Section 2 placebo reads are done on all 32 new seeds (320 organisms),
    blind check OK. The rebuild of 24 to 39 was byte-identical (160/160).
    Both boxes are idle. Nothing else is queued.
  - Morning pull list (blind, hash-checked, before about 07:00Z): box 1
    new_c3a and new_c3b run JSONs, new_placebo/s16-19.json and s24-31.json; box 2
    new_c1a to new_c4b run JSONs, new_placebo/s8-15_20-23 and s32-39.
    Then chunk_check.py and placebo_reads.py --check locally, and commit.
  - RESULTS.md started (73cf403): the LA pilot and fp16 sensitivity.
  - The confirmatory script reports no LA rows as a no-verdict (ca3c7fa).
    RESULTS.md gets the overseer's line: extinction mostly collapses the
    policy, so the control can't separate the two readings.
  - The old box 1 ends about 19:40Z with an unpulled `new_c3`, left alone.
    The one-copy-per-seed rule is in 4b29435.
- Committed blind: `new_c5` to `new_c8` (seeds 24 to 39). Never opened.
- Laptop watchers were stopped by Claude Code for low memory at about
  18:08Z. Don't restart them without the user's okay. In the morning, pull
  every box chunk before each lease ends (`box/pull_file.sh`, blind,
  hash-checked), commit blind, then read the pilot's manipulation checks.
- Next: once all 32 are in, `--checks-only`, Priority 2 section 2's placebo reads (code not yet
  written), the full confirmatory run, `RESULTS.md`. Sections 3 to 5 code
  is still unwritten. Priority 1 (C9, C10, ICML LaTeX) is still open.
- Quarantine: `private/hh01_watchlog_quarantine_2026-12-04/`. Don't open
  it before all 32 are built.
- Gotchas: never `pkill -f` a pattern from your own command line. BLIND
  goes inside the code sent to the box, never through a `head -1` pipe.
  Laptop pulls run at about 1 MB a minute; rebuild adapters on the box
  instead. Status files are git-ignored. The launcher only exports
  `HH01_*` variables. Plan-note time labels must be the real clock time. Read the clock
  before every time label. A job's "finished ... rc=0" can hide a
  driver error; read its status file. Run
  `box/chunk_check.py` on every chunk (blind: counts and hashes only).

## india

Updated 2026-12-05 05:15Z. Overseer (session `india`, herdr pane left of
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
- Night of 12-04 (user asleep from about 17:45Z): box 1's lease ends about
  19:40Z and won't be renewed. juliet pulls new_c8 and new_c3 before then,
  or requeues them on box 2. The LA pilot runs on box 2 after its builds
  (about 21:30Z) and after the G fix note. Box 2 may end about 06:20Z.
- Box 2 flapped from about 17:39Z, then died (user, 12-04 night). The user
  did NOT reset it; india relayed a reset by mistake, so juliet's notes
  613a346 and d6d35ec need a correction note on the cause. Chunks new_c1,
  new_c2 and new_c4 (seeds 8 to 15, 20 to 23) are lost, since none was
  pulled. The user gave a new box 2 at about 17:50Z. They're requeued
  there as six two-seed chunks (96c8653), due about 22:20Z, then the LA
  pilot. The confirmatory set stays 8 to
  39. The seven local watch logs that may hold values are quarantined unread
  in private/ with sha256s.
- Accepted (88c5c72): G stays at the pre-registered floor of 0.25, plus a
  reported-only line with G > 0 and no floor. The floor binds only on
  non-installed seeds 3 and 5.
- Closed with juliet: G (HA − SA) is both a vote check and p_s's
  denominator. Asked for a split-half G or a no-G sensitivity line, as a
  dated note before any new-seed LA row exists.
- Next: review the night's PLAN notes, the pilot and Priority 2 sections 2
  to 5.
- 18:15Z: Claude Code stopped juliet's watchers on low laptop memory
  (Brave about 9 to 10 GB). new_c8 is committed blind. A new box 1 lease
  (gate matched August) rebuilds new_c3 as two-seed chunks, done about
  20:00Z, then runs the LA pilot on seeds 0, 1, 2 and 7, chained on the box
  (4b29435, 7849e81). Nothing pulls overnight. One copy per seed: whichever
  finishes and hash-checks first.
- Morning: the user okays watchers, then pull box 2 (requeue, due about
  22:10Z) and box 1 (new_c3, pilot) before their leases end (about 07:10Z
  and 07:30Z). Then review the pilot's voting rate.
- 20:10Z: both boxes up, never reset. new_c3a/b and new_c1a, c1b, c2a
  finished. LA pilot 001 stopped at its smoke but exited rc 0. The patch
  is fixed (7e8159d), and pilot 002 is running. Asked juliet for a blind
  success check on every chunk (row counts and adapter hashes), since rc 0
  isn't proof, and for pilot 002's manipulation checks only.
- LA pilot verdict (8a11650): 0 of 4 vote at 0.01, 1 of 4 at 0.03.
  Infeasible under this recipe; C7 stays "consistent with". Extinction
  collapses the policy to one move on most seeds. Recommend to the user:
  report it, and move lineage to the weight-space follow-up.
- 22:00Z: all 32 new seeds built and checked blind (f267bb4); nothing
  pulled. Go given for the section 2 placebo-read code tonight (approved
  Priority 2), pre-registered and tested on seeds 0 to 7 first, run on the
  boxes while the new adapters still exist there.
- Placebo-read test failed its 5% rule on A (d98f2bf): reloaded fp16
  adapters move I3, I4, I6a and I6b by 14 to 18% of the August SD; D is
  exact. Go on keeping the primary as pre-registered, a like-for-like table
  reported only, and the 5% rule recorded as failed, after an fp32
  in-process check confirms fp16 is the cause. Seeds 24 to 39 are being
  rebuilt for these reads (old box 1's adapters were lost).
- fp16 confirmed as the whole gap by the two-arm check (3068c67); the
  read path is clean. Placebo reads on seeds 8 to 23 done and checked blind
  (a4786ac and the next note). Seeds 24 to 39 are chained behind their
  rebuild, due about 00:45Z, reads about 10 minutes later. RESULTS.md
  started (73cf403).
- 12-05 05:15Z: all 32 seeds built, read and checked blind (02e3343).
  juliet pre-registered sections 2 to 5 on seeds 0 to 7 (eb488ee, 609896b);
  whether they launched is unconfirmed. Asked the user to okay the watchers
  and pull before box 2 ends (about 07:10Z).
- Morning pull list: 8 box chunk JSONs and 4 placebo files, before about
  07:10Z (box 2) and 07:30Z (box 1). Then the confirmatory run.
- Pending user: the LA call, the watcher restart in the morning, and the push to GitHub
  (doc links point at main).
- Gotchas: a lower HH01 margin means less avoidance. The replication is not
  fully held out (install rule, entropy floor, LA coefficient come from
  seeds 0 to 7). Laptop pullers die on a reboot; pull each chunk at once.
  Box leases don't expose their expiry.
