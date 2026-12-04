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

Updated 2026-12-04 18:00Z. Implementer for HH01. The overseer session is
`overseer` (India). The user is asleep tonight.

- In flight. Box 1 (lease ends about 19:40Z, no renewal): `new_c8` done
  and pulling; `new_c3` (seeds 16 to 19) runs, due about 18:50Z, and must
  be pulled by about 19:25Z or it joins the requeue. The first box 2 died
  at about 17:39Z (not a reset) and lost `new_c1`, `new_c2` and `new_c4`.
  A new box 2 (17:50Z, may die too, lease likely ends about 07:10Z) is set
  up; its seed 0 gate `gate3_s0` started 17:53Z. On a match, the requeue
  goes as one on-box queue of two-seed chunks: `new_c1a` (8, 9) to `new_c4b`
  (22, 23) (PLAN note 96c8653).
- Committed blind: `new_c5` to `new_c7` (47fecd5). Never opened.
- Last verdicts: the confirmatory script (99c6494) and its fixes (ad5fe82,
  88c5c72) are accepted. P7's primary seeds are the A-functional ones. The G
  floor stays the main rule, with a reported-only no-floor line. The
  low-voting rule: 10 voters target, a top-up from seed 40 only with the
  user's go. The requeue keeps the set at seeds 8 to 39.
- Next: pull and commit `new_c8` and `new_c3` blind. Gate, then the requeue
  on box 2, with drop-tolerant blind watchers. Then put the extinction patch
  (`box/la_extinct_entropy_2026-12-04.patch`) in its own box folder, run its
  two tests, and run the LA pilot (seeds 0, 1, 2, 7 at 0.01, report the
  voting rate). After all 32: LA and the matched sham, `--checks-only`, the
  placebo reads, the full confirmatory run, `RESULTS.md`. Priority 2
  sections 2 to 5 code is still unwritten.
- Quarantine: `private/hh01_watchlog_quarantine_2026-12-04/` holds the
  watch logs that may carry log tails; don't open them before all 32 are
  built.
- Gotchas: never `pkill -f` a pattern from your own command line (it bit
  again tonight). The watcher must get BLIND inside the code sent to the
  box, and must never pipe into `head -1`. `pull_file.sh` checks each slice.
  Laptop pulls run at about 1 MB a minute, so don't pull adapters; rebuild
  them on the box (byte-identical). Lease expiry isn't exposed on the box;
  ask the user. Plan-note time labels must be the real clock time.

## india

Updated 2026-12-04 17:55Z. Overseer (session `india`, herdr pane left of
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
- Pending user: the watcher restart in the morning, and the push to GitHub
  (doc links point at main).
- Gotchas: a lower HH01 margin means less avoidance. The replication is not
  fully held out (install rule, entropy floor, LA coefficient come from
  seeds 0 to 7). Laptop pullers die on a reboot; pull each chunk at once.
  Box leases don't expose their expiry.
