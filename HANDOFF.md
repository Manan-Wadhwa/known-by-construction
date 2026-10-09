# HANDOFF: live state

`docs/HANDOFF-2026-10-09.md` is the takeover prompt and
`docs/HANDOFF-2026-09-10.md` holds the box mechanics. This file holds the live state, one `## <owner>` section per agent, each under 40 lines.
Update your own section before you stop: in flight, last verdicts, next,
gotchas. Box URLs and tokens never go in this file.

## lead

**State 2026-10-09 23:40 IST (session d6f94cbe).** The maze is wound down
(D-27); the main line is ENV03 in the v1 repo `digital_minds`, worktree
`.claude/worktrees/env03`, branch `env03` (PLAN there, §1-§12; local commits,
nothing pushed). Five leases are LIVE again (same hosts, new tokens, in the job
scratchpad `/home/manan/.claude/jobs/d6f94cbe/tmp/boxes`); ENV03 runs from
`/marimo/env03` (never `/marimo/repo`). Done: smoke (all cells ran), world
check (PLAN §12: last-position bias as large as identity; reported, not gated),
18 tests on the box, a first pilot (6 seeds × B,F,P10,S, ~90 s per seed) that
is SUPERSEDED and unread. A critic found gaps (sync default, absent ignores
emission, X/Pi gates on uninstalled seeds); an Opus agent is applying the fixes
and PLAN §13 before any read; then rerun the pilot, read it, fix main n (§6),
run the main phase over all five boxes. Poller: scratchpad `env03_watch.py`
(bg task) + a Monitor on its log. §22 is recorded (§22.2, verified): 0 of 5
AVOIDS at 320, 4 of 5 at an earlier read, four over-avoid; nothing credited.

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
