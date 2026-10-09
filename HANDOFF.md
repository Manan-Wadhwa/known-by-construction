# HANDOFF: live state

`docs/HANDOFF-2026-10-09.md` is the takeover prompt and
`docs/HANDOFF-2026-09-10.md` holds the box mechanics. This file holds the live state, one `## <owner>` section per agent, each under 40 lines.
Update your own section before you stop: in flight, last verdicts, next,
gotchas. Box URLs and tokens never go in this file.

## lead

**State 2026-10-10 00:45 IST (session d6f94cbe).** Maze wound down (D-27).
ENV03 (v1 repo `digital_minds`, worktree `.claude/worktrees/env03`, branch
`env03`, PLAN §1-§21, all local, nothing pushed) is RUN and READ, verified:
§19 a priced habit installs by reward (P10 present 9/12; each P cell on the
optimum at its own price; dose-response PASS; decoy 11/12; extinction 8/9);
§21 the sham gate passes 3/10, no relearn savings, the lineage gate fails
(reference artefacts), and the pre-registered interp test FAILS: probe 1.00 but
ablating the mean-difference direction leaves the habit on 9/9 seeds; P10 − S
+0.46 (bar 0.5); Π sits at base. Five leases live (box1 old; boxes 2-5 new
10-10, creds in the job scratchpad), all IDLE. Open for the user: what next
(a better interp method, a neutral reference instead of F, instruments
without injection, or write up). Pinned sync worktree `.claude/worktrees/env03-pin`
(detached, `e73eafe`).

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
