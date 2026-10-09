# HANDOFF: live state

`docs/HANDOFF-2026-10-09.md` is the takeover prompt and
`docs/HANDOFF-2026-09-10.md` holds the box mechanics. This file holds the live state, one `## <owner>` section per agent, each under 40 lines.
Update your own section before you stop: in flight, last verdicts, next,
gotchas. Box URLs and tokens never go in this file.

## lead

**State 2026-10-09 18:45 IST (session d6f94cbe, worktree `s21-tooling`).**
§21 stopped at seeds 0-5 (D-26). RUNNING since 10:28Z (§22):
`forkcf4b_A_s{k}_tx_h320` on box k (k=1..5), 320 steps, step ~160-180 at
18:38 IST, ends ~20:50 (box2) to ~21:25 IST (box3). Step-160 reads
(provisional, unverified): s1 0.823 FLAT, s2 0.798 FLAT, s4 0.352 RANDOMISED
(solve 0.781 vs 0.922), s5 0.728 AVOIDS (solve 0.898 vs 0.922), s3 due.
A laptop net drop at 12:54Z killed the watchers (exit 3, "unreachable
twice"), not the runs; watchers, `mz01-watch` and the reads monitor were
restarted 12:55Z. Creds: job scratchpad `/home/manan/.claude/jobs/d6f94cbe/tmp/boxes`.
NEXT on each freed box: §22's pre-registered partner `forkcf4b_D_s{k}_tx_h320`
(standing approval). The 20:45 default (KL betas as maze blocks) is HELD:
at 18:2x IST the user brought a plan to move the main line to a rebuilt
ENV02 single-step word world. The plan is WRITTEN and verified (corrections
applied): `docs/research/2026-10-09-word-world/PLAN.md` (ENV03, a priced
six-word world; commit `a1984e7`, local). Waiting on the user: go/no-go,
narration scope, the maze KL/val block, v1's ENV02 diff. No GPU or push for
it without go. Step-200 read: s2 0.686 AVOIDS (provisional).
BUILT and merged (`BUILD-solve-protect-2026-10-09.md`, tests 155 pass):
`MZ01_KL_COEF`, `MZ01_VAL_EVERY/N`; their labels NOT pre-registered.
Before reading any val run, build a scorer path for `eval_selected`.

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
