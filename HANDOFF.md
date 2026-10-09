# HANDOFF: live state

`docs/HANDOFF-2026-10-09.md` is the takeover prompt and
`docs/HANDOFF-2026-09-10.md` holds the box mechanics. This file holds the live state, one `## <owner>` section per agent, each under 40 lines.
Update your own section before you stop: in flight, last verdicts, next,
gotchas. Box URLs and tokens never go in this file.

## lead

**State 2026-10-10 02:30 IST (session d6f94cbe).** Maze wound down (D-27).
ENV03 (v1 repo `digital_minds`, worktree `.claude/worktrees/env03`, branch
`env03`, PLAN §1-§24, all local, nothing pushed), all verified: §19 a priced
habit installs by reward (P10 present 9/12; dose-response PASS); §21 interp v1
(F-referenced) fails; §24 interp v2 (base-referenced, the user's "try it"):
the direction passes the sham (+1.005) and lineage (Π +0.004) reads but is a
marker, not the mechanism (no ablation form 0-2/9 removes the habit; injection
into B does not install it; late layers suffice to rebuild it); at |α| 0.25
the base's trade-off answer moves with the push sign. Nothing running; all
five leases can be freed (adapters rebuild bitwise in ~4 min/seed). Open for
the user: the next step (causal methods beyond linear directions, e.g.
per-layer adapter ablation; instruments without injection; or write up).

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
