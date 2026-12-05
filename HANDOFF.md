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

Updated 2026-12-05 13:33Z. Implementer for HH01. The overseer session is
`overseer` (India).

- New leases (both started about 05:12Z; logins in the scratchpad only).
  Setup done 05:43Z. Gate `gate5_s0` passed on both (D and A sha256 equal
  August). Box map: `results/4B/box_map_2026-12-05.txt`.
- In flight since 05:47Z (PLAN 473a5a6): box 1 queues `l3q1` to `l3q4`
  (seeds 8 to 15 as `new_c1a` to `new_c2b`, then 24 to 31 as `rb2_c5a` to
  `rb2_c6b`). Box 2 queues `l3q5`, `l3q6` (16 to 19, then 32 to 35). Held for
  box 2's top-up: `new_c4a`, `new_c4b`, `rb2_c8a`, `rb2_c8b`.
- Jobs-per-GPU test (370b690): 2 jobs picked (4 is only about 1.6% more);
  GPU compute is the limit. Box 2 runs 2 lanes, its other chunks chained
  (`l3q7`, `l3q8`). Box 1 keeps 4 jobs.
- Chained, all on-box: placebo reads `placebo_b1` and `placebo_b2` behind
  each box's queues; sections 2 to 5 `p2q_a` to `p2q_d` behind one lane
  each (0416e47; stop any chunk unfinished at 16:30Z).
- Done, committed blind: `new_c3a`, `new_c3b` (seeds 16 to 19), chunk check OK,
  40/40 adapter sha256 equal `exp_s16-19.json` (13e38d5). Mirrors in
  `lease3_box*/` stay untracked as the backup copy.
- Done: all 16 lost seeds rebuilt (160/160 sha256), placebo reads on all
  32 seeds (f69bb76, 320/320). Confirmatory run done:
  `rescore/confirmatory_2026-12-05.txt` (f57711f), sent to India first.
  Verified record in PLAN (e5e2e41); RESULTS.md section committed with
  India's wording (81fef91). Headline: 6 of 30 cells separate (I2 x3 on the vs-say columns,
  own bar; probe x3 on hidden-vs-*, borrowed self-report bar); I7 and P7
  fail their own bars; 9 more cells pass Holm but not their bars; LA no
  verdict. Probe gaps may be training history (no lineage control).
- Cross-seed probe test: pre-registered and verified (da7a7d7), code and
  tests in. Not launched; needs the user's yes, by 16:30Z, while the 8 to 39
  adapters still exist on these leases.
- Sections 2 to 5 on seeds 0 to 7: finished rc 0, pulled, chunk-checked,
  committed blind (3d99a9c); 80/80 adapters equal August. Readout written to
  `rescore/p2_sections_2-5_2026-12-05.txt` (not committed), verifier running.
- Pullers: the 11:14Z to 13:21Z silence was a lid-close suspend. Heartbeat
  with GAP and OVERDUE alerts added (d2c2410), pullers restarted about
  13:33Z with prefix xseed. Asked the user, via India, about keeping the
  laptop awake with the lid shut.
- Cross-seed launch ready: `box/xseed_launch.sh read|swap|score`.
- Sections 2 to 5 rerun: `p2_a` to `p2_d` running since 10:25Z to 10:32Z,
  ETA about 12:30Z; a local waiter wakes on them. Then
  `scripts/hh01_p2_readout.py --checks-only`, then the full readout.
- Pullers: `box/box_puller.sh`, one per box under systemd-inhibit, into
  `results/4B/lease3_box1/` and `lease3_box2/`. Stop one by creating
  `STOP_boxN` in its folder.
- Jobs-per-GPU test: time to each job's first-seed HA adapter (names and
  modify times only), rule in 473a5a6. Report throughput and ETA to India.
- Then: chunk_check, make_expect against the expect files, move `new_c*`
  into `results/4B/`, commit blind, `placebo_reads.py --check`, then
  `scripts/hh01_confirmatory.py`, output to India first.
- Lost overnight (3ee2fbd): seeds 8 to 23 run JSONs, all placebo files,
  and the first sections 2 to 5 run. Not pushed yet; needs the user's go.
- Sections 2 to 5: eb488ee, patch b1ac6f58, readout 609896b.
- Quarantine: `private/hh01_watchlog_quarantine_2026-12-04/`. Don't open
  it before all 32 are built.
- Puller: a growing progress.jsonl stalled box 2's cycles; it is now
  pulled only after its chunk finishes (865217d).
- Gotchas: never `pkill -f` a pattern from your own command line. BLIND
  goes inside the code sent to the box, never through a `head -1` pipe.
  Laptop pulls run at about 1 MB a minute; rebuild adapters on the box
  instead. Status files are git-ignored. The launcher only exports
  `HH01_*` variables. Plan-note time labels must be the real clock time. Read the clock
  before every time label. A job's "finished ... rc=0" can hide a
  driver error; read its status file. Run
  `box/chunk_check.py` on every chunk (blind: counts and hashes only).
  When a box link drops, the launcher can hang on a dead stream after the
  job has started. Check the box's pid files before any relaunch.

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
- 12-05 05:33Z: both boxes terminated with nothing pulled. Lost: run
  JSONs for seeds 8 to 23, all placebo reads (320), and the sections 2 to 5
  run on seeds 0 to 7. Safe in local git: the new_c5 to new_c8 JSONs (seeds
  24 to 39) and the expect hashes for all 320 adapters. Cause: india held
  pulls for the user's okay. Now a standing rule: pull every result the
  moment it exists, never gated (memory always-back-up-results).
- Recovery accepted (3ee2fbd): rebuild 8 to 23, then 24 to 39, each with
  its reads, then sections 2 to 5. About 14 box hours; the confirmatory
  part is about 5 hours wall on two boxes. Two new leases started about
  05:12Z; gates matched August; recovery running since 05:47Z with pullers
  from the start (473a5a6). Throughput test: box 1 at 4 jobs, box 2 at 2.
  Plan for everything pulled by about 16:00Z.
- 12-05 10:54Z: confirmatory run done (f57711f). All 16 lost seeds were
  rebuilt byte-identical. 6 of 30 primary cells pass: I2 on the three
  vs-say columns, the probe on hidden vs say, random and wrong-tile. The
  probe has no placebo of its own and borrows the self-report bar
  (pre-registered, 99c6494). juliet's verifier agrees, with corrections.
  india's verifier: VERIFIED WITH CORRECTIONS. Self-report moves with any
  RL (the script is fixed in every column). The probe separates hidden from
  both controls but can't be told from reading A's RL run. Go given for
  RESULTS.md with that wording, shown to india first. Proposed to the user:
  a cross-seed probe test. RESULTS.md section committed (81fef91).
- Cross-seed probe test pre-registered (da7a7d7, verified); ready to
  launch, waiting on the user's yes. The adapters exist only on the
  current leases (about 16:00Z?).
- Sections 2 to 5 on seeds 0 to 7 done and committed blind (3d99a9c); the
  full readout comes next, through a verifier.
- Pullers paused about 2 hours on a lid-close suspend (11:14 to 13:21Z).
  They now write a heartbeat and alert after a gap. Asked the user whether
  to inhibit lid-switch suspend while pullers run.
- Pending user: the cross-seed yes, the lid-suspend choice, the push to GitHub, and the LA call
  (doc links point at main).
- Gotchas: a lower HH01 margin means less avoidance. The replication is not
  fully held out (install rule, entropy floor, LA coefficient come from
  seeds 0 to 7). Laptop pullers die on a reboot. Pull each chunk at once, never waiting
  for an okay; leases can end in under 12 hours.
  Box leases don't expose their expiry.
