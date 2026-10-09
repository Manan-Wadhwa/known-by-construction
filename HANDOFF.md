# HANDOFF: live state

`docs/HANDOFF-2026-10-09.md` is the takeover prompt and
`docs/HANDOFF-2026-09-10.md` holds the box mechanics. This file holds the live state, one `## <owner>` section per agent, each under 40 lines.
Update your own section before you stop: in flight, last verdicts, next,
gotchas. Box URLs and tokens never go in this file.

## lead

**State 2026-10-10 00:15 IST (session d6f94cbe).** Maze wound down (D-27,
§22.2 recorded). Main line: ENV03 in the v1 repo `digital_minds`, worktree
`.claude/worktrees/env03`, branch `env03`, PLAN §1-§19 (all local, nothing
pushed). Verified (§19): the priced habit reads present on 9/12 seeds (P10),
each P cell matches the optimum at its own price on 12/12, 12/12, 11/12 seeds;
pre-registered dose-response PASS; decoy gate 11/12; extinction 8/9; lineage
gate (Π) 0/9 by reference artefacts (entropy vs a collapsed F); no relearn
savings shown. Only box1 is live (boxes 2-5 expired ~23:25 IST); RUNNING on
box1: the S phase (S, XS, R-XS, seeds 0-11, §17 per-step KL stop), poller in
the scratchpad (`env03_watch.py`). NEXT: pull and read the S phase (sham gate,
R-X − R-XS savings), verify; then interp (`interp.py`, §15) on seeds with
adapters on box1 (0-2, 9-11); seeds 3-8 need their cells re-run for adapters
(§18: habit stays from part 1). Pull large files with `pull_big.sh`.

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
