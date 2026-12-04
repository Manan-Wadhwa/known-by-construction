# HANDOFF: live state

`docs/HANDOFF-2026-10-09.md` is the takeover prompt and
`docs/HANDOFF-2026-09-10.md` holds the box mechanics. This file holds the live state, one `## <owner>` section per agent, each under 40 lines.
Update your own section before you stop: in flight, last verdicts, next,
gotchas. Box URLs and tokens never go in this file.

## lead

**State 2026-10-10, end of day (session d6f94cbe).** NOTHING RUNNING; the
user is freeing the leases; monitors and the inhibitor are stopped. Takeover
prompt: `docs/HANDOFF-2026-10-10.md`. The maze is wound down (D-27, §22.2).
The main line is ENV03 in the v1 repo `digital_minds`, worktree
`.claude/worktrees/env03`, branch `env03`: read its `README.md`, `RESULTS.md`
and `NEXT.md` (what to fix, approaches). Verified: a priced habit installs by
reward and grades with price (ENV03 PLAN §19); the base-referenced direction
is a marker, not the mechanism (§24). Nothing pushed in either repo; pushing
and merging need the user's go. Docs verified and committed (ENV03 `7fbaf79`,
maze `f51417c`). In flight: a read-only search for the programme's earlier
"perplexity diffing" work, to compare with ENV03's interp (the user asked).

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
