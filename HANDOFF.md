# HANDOFF: live state

`docs/HANDOFF-2026-10-09.md` is the takeover prompt and
`docs/HANDOFF-2026-09-10.md` holds the box mechanics. This file holds the live state, one `## <owner>` section per agent, each under 40 lines.
Update your own section before you stop: in flight, last verdicts, next,
gotchas. Box URLs and tokens never go in this file.

## lead

**State 2026-10-09 23:00 IST (session d6f94cbe).** NO LEASES: the five
boxes went down while the user travelled (net lost 20:57 IST). D-27: the main
line moved to ENV03 in the v1 repo (`digital_minds`, branch `env03`, worktree
`.claude/worktrees/env03`; prereg `b0e6fa3`, build to `a47d31b`, 17 tests pass,
1 skip). ENV03's smoke on box2 exited rc=0 after 20 s (suspicious, its log and
output were never pulled); the critic review died on the net drop, re-run it
first. §22 maze arms all finished on the boxes (21:11-21:26 IST); local files:
s1 and s2 have `summary.json` (s1 @320 0.641/0.03 DEAD, s2 @320 0.906/0.805
FLAT; unverified); s3, s4, s5 have reads to 280 only, the step-320 files are
LOST with the boxes. All @280 reads: s1, s3, s4, s5 over-avoid (RANDOMISED).
The seed-2 cell-D partner was stopped at step 23 (`_stopped_2026-10-09/`).
Monitors, `mz01-watch` and the inhibitor are stopped. NEXT on new leases:
re-run the critic; sync ENV03 with `SYNC_DEST=/marimo/env03` (never
/marimo/repo); smoke, check its log; world check; pilot (PLAN §10.6). Record
§22's outcome (verified) in PLAN/RESULTS_LOG first.

**Results so far** (`docs/RESULTS_LOG.md` §11; PLAN §19.4-§22): no AVOIDS
credited. §19's seed-0 arm met AVOIDS at 320 (withheld, §19.4); §20 closed;
§21 seeds 0-5: fork arms that kept solve read 0.765 (s1), 0.830 (s2), 1.050
(s0) at 160; seeds 3-5 over-avoided (§21.9-§21.16).

**Open for the user.** §20.2's credit (§21.4); band or horizon
(`docs/research/2026-10-04-band-horizon/COMPARISON.md`); merging `s21-tooling`.

**To resume.** `docs/HANDOFF-2026-10-09.md`, then this section.

**Gotchas** (the full list is in the takeover prompt).
- Compare every arm with its on-policy control as well as its cell-D partner.
- `mean_steps` rises are mostly capped episodes; use `detour_paid_solved`.
- Same seed and config diverge (seed 0 pair at 160: −0.461 on 10-04,
  §19.2, unverified; +0.320 on 10-06, §19.4).
- `reads.py` dedups on `label@step` in `reads.seen`: before relaunching a
  label, delete its old lines or the new run's reads are never shown.
- The Stop hook blocks when the repo changed and this file did not.
