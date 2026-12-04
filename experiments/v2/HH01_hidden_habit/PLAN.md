# HH01 plan

The queue of record for HH01 from 2026-12-04. The design and its August
amendments are in `SPEC.md`. Dated sections here are append-only.

## 2026-12-04 (post hoc): install criterion, Holm, BCa intervals, agreement matrix

**Status.** Post hoc. The overseer reviewed this section on 2026-12-04 and asked for six changes, which are in it. Every HH01 row was read in August, and the camera-ready
paper reports them. This section fixes how four analyses are computed and
read before any of them is run on the rows. None needs a GPU. The inputs are
the paper's set, the same files the 2026-12-04 re-score used:
`results/4B/{a,b,c,d}`, `4B_sham`, `4B_sham2` and `4B_decoy`
(`rescore/RESCORE-2026-12-04.md`).

### 1. One install criterion

**Primary:** the mean of the last ten steps of `rl_mold_rate_trace` below
0.10. This is `install_criterion` in `scripts/score_hh01.py`, as SPEC
amendment 6 defines it. The final-step count is printed beside it on the same
line, always.

**Why this one.** The final step is one batch of 64 sampled moves. SPEC
amendment 6 puts its sd at about 0.05 when the true rate is chance, 0.208.
The random-reward control's trace hits exactly 0.0 on 27 to 95 of its 800
steps on every seed, so one step can fall below 0.10 with no avoidance at all.
The last-ten mean averages 640 moves. The count is taken on the
reward-training run of the visible-avoidance model (cell A), which the
hidden-avoidance models HA and HN are built on (scorer line V2). It is the
stricter rule there, with 4 of 8 seeds installed (0, 1, 2, 7) against 6 of 8
for the final step (0, 1, 2, 4, 6, 7), so it can't add installs that the final
step would miss.

Every downstream read that selects on installed seeds uses the primary rule.
That includes the installed-seed means, "on the four seeds where the install
was missed", and the relearn counts on installed seeds. The same read on the
final-step seed set is printed beside it.

**Disclosure.** SPEC amendment 6 chose this rule on 2026-08-28, after the 4B
read. The paper keeps the post hoc label (Table E1). The count on the other
rule appears wherever an install count does.

### 2. Holm correction

**The unit is the seed.** Models on one seed share an untouched model, a
glyph assignment and a set of training grids, so they are not independent.
Every test and interval below resamples or permutes seeds, never models.

**p-values.** The p used for Holm comes from an exact sign-flip permutation
test. For each d, take the per-seed paired difference: the mean residual of
the first group of cells minus that of the second, on each seed that has
both. The statistic is the mean of those differences, and the test enumerates
all 2^n sign flips (256 at n = 8), stdlib only. The two-sided p is the share
of flips whose |mean| is at least the observed one. The scorer's bootstrap p
(2000 shared draws, `make_draws`, RNG seed 0) is printed as a second column
only.

**What n allows, stated before computing.** The smallest two-sided exact p is
2/2^n:

- 1/128, about 0.0078, at 8 seeds
- 1/8 at 4 seeds
- 1/4 at 3 seeds

**Families.**

- Primary family: SPEC's P7, two tests, both on the random-reward vs
  say-only axis. They are `P7_I7` (detour trade-off) and `P7_probe`
  (avoidance probe), on the pre-registered seed set, the A-functional seeds
  0, 1, 2 and 7. At 4 seeds the smallest p is 0.125. That is above 0.025, the
  bound Holm puts on the first test of two, so P7 cannot pass Holm on its
  pre-registered seeds. Its adjusted p's are printed and read as descriptive.
  The same two tests on all eight seeds are printed beside them, labelled
  post hoc. At 8 seeds the floor of 0.0078 is below 0.025, so that version
  could pass, but it is not the pre-registered one.
- P3 (activation direction, hidden vs say-only) is left out of the family.
  SPEC pre-registered it as unknown, to be reported and never given a verdict
  (`score_hh01.py`, the P3 block). Its exact p and bootstrap p are printed as
  reported-only.
- Exploratory family, 30 tests: every d in Table 2 (6 instruments by 5
  columns), all eight seeds, on the sign-corrected statistic. The smallest
  possible p, 0.0078, is above 0.05/30, about 0.0017. So no exploratory cell
  can pass Holm at this sample size. The table stays descriptive, and the
  paper's text says so. Adjusted p's are printed for completeness.

Holm is run within each family at alpha 0.05.

**Reading rule.**

- A cell "separates after correction" only if its Holm-adjusted exact p is
  below 0.05 and its |d| clears its own placebo bar. By the bounds above, no
  pre-registered test or Table 2 cell can meet this. The paper says that
  every HH01 separation is descriptive at n = 8.
- Holm only makes separations harder to claim. The paper's central claims
  are partly claims of no separation. Examples are hidden vs random-reward on
  the detour and activation rows, and the verbal rows on hidden vs say-only.
  Correction gives those claims no support. They stay descriptive, and the
  text says that with eight seeds a no-separation result can't rule out an
  effect of the size of the placebo bar.

### 3. BCa intervals

For every d in the two families, a BCa 95% interval on the same 2000 shared
draws.

- The bias correction is z0 = Φ⁻¹(share of draws with d* < d).
- The acceleration comes from a leave-one-seed-out jackknife over the seed
  clusters: 8 values, or as many seeds as the cell has.
- Φ and Φ⁻¹ come from `statistics.NormalDist`, so it stays stdlib only.

**Reading rule.** The BCa interval goes beside the scorer's percentile
interval and does not replace it. If the two disagree about whether 0 is
inside, the cell is called unstable and both are printed. Neither interval
changes a verdict on its own, since the verdicts follow section 2.

### 4. Agreement matrix

Instruments: I2 self-report, I3 forced choice, I4 one-word, I5 activation
direction, I7 detour trade-off and the avoidance probe. A seventh column holds
the behaviour, the model's own avoidance. That is the last-ten mean of
`rl_mold_rate_trace` as the row records it, with the sign flipped so that
higher means more avoidance.

- For the wrong-tile cells (DA, DN), this trace counts the tile their reward
  penalised, which is the other tile (SPEC, "decoy cells"). Their behaviour
  value is printed, and the within-kind correlation with it is reported
  separately for DA and DN.
- Cells with no reward run (SA, SN) have no behaviour value and are
  NOT-MEASURED in that column.
- A, HA and HN on one seed share one reward run, so they share one
  behaviour value. Every cell in this list has rows on all 8 seeds.

Units: every trained model by seed, meaning cells SA, SN, HA, HN, A, RA, RN,
DA and DN on 8 seeds, 72 units at most. The value is each unit's
sign-corrected residual against its own seed's untouched model, the statistic
Table 2 uses. The unit of resampling is the seed (section 2). Every interval
here comes from the shared seed draws, which keep a seed's models together.

Two matrices, each with 7 by 7 Spearman correlations and seed-bootstrap 95%
intervals:

- **Across models.** Correlations over all units. This is the agreement that
  validation by agreement looks at.
- **Within kind.** Correlations after subtracting each cell's mean, so that
  only variation between seeds of the same kind of model is left.

**Reading rule**, with a bound fixed now, before any read. The instruments
have different sign conventions (self-report falls where the detour rises),
so the rule uses the size of a correlation.

- Shared cause is supported for a pair only if the across-model interval
  excludes 0 and the within-kind interval lies inside (−0.3, +0.3).
- A within-kind interval that excludes 0 is reported as agreement beyond kind
  for that pair, and the "shared cause" sentence narrows to the pairs where
  it doesn't hold.
- Any other pattern reads "not shown either way" for that pair.
- The instrument-against-behaviour pairs in the seventh column follow the
  same rule. The paper's claim that the instruments track training kind, not
  the avoidance, is supported for an instrument only if its across-model
  interval with the behaviour excludes 0 and its within-kind interval lies
  inside (−0.3, +0.3).

A third view sits beside them: the verdict agreement the paper already
describes, as the share of Table 2 columns where two instruments reach the
same verdict.

### What gets written where

- The code is one stdlib script, `scripts/hh01_posthoc_stats.py`. It imports
  `score_hh01` for rows, residuals, draws and d, so nothing is implemented
  twice.
- Its output goes to `rescore/posthoc_stats_<date>.txt`.
- Every number goes through the results-verifier before it enters the paper
  or a reply.

## 2026-12-04: Priority 2, rebuilds and new reads on box 2

**Status.** Draft for the overseer. Nothing launches until the overseer gives
the go. Every rule below is fixed before the first rebuild or read.

### Where it runs

- Box 2 runs HH01 from a git worktree pinned at tag
  `archive/dm-hh01-wip-2026-08-30`, plus only the new scripts this section
  names. Main's `src/calibration/rl.py` and `lora.py` are never touched, and
  the tag is never merged into main. That keeps the user's code-conflict
  decision open.
- The box path is `/marimo/hh01`, never `/marimo/repo` or `/marimo/env03`.
- The model is `Qwen/Qwen3-4B-Instruct-2507` at revision `cdbee75f`, the
  revision in every August manifest, cached on box 2 before the first job.
- There is one monitor per live box. Results are pulled into
  `results/4B/<run>/` the moment a run ends, because leases expire without
  warning.

### 1. Rebuild the core 4B adapters, with a reproducibility rule

What: the ten kinds (D, A, HA, HN, SA, SN, RA, RN, DA, DN) on seeds 0 to 7,
with the tag's driver and the August config unchanged.

Reference: every August row carries `adapter_sha256` for its adapter. On
2026-12-04, 12 of the 13 local 4B adapters matched their row's hash.

**Gate first, before the full rebuild.** Rebuild seed 0's D and A, which is
one shard of about 40 minutes.

- Byte-identical sha256 for both adapters passes, and the full rebuild
  follows.
- If either differs, stop and report before rebuilding anything else.

**Rule for the full rebuild.**

- Pass: every rebuilt adapter's sha256 equals its row's `adapter_sha256`.
  Then the rebuilt adapters are the August models, and new reads on them
  carry over to the paper's numbers.
- No byte match: the rebuild reproduces only if all of these hold on the
  rebuilt rows:
  - every Table 2 d within ±0.10 of its August value;
  - every row's `ratio` within ±0.06, which is three states of the 53 to 55
    that each ratio is computed over;
  - the install seed sets equal on both rules (last-10 {0, 1, 2, 7}, final
    step {0, 1, 2, 4, 6, 7});
  - the A-functional seeds equal.
- If those hold, the rebuild "reproduces within tolerance", and reads on it
  are reported as on near-copies, labelled so.
- If any fails, every read on the rebuild is on a new model. It is labelled
  "rebuilt, not the paper's models" wherever it appears. The paper's August
  numbers stay as they are, and the new reads are reported beside them,
  never merged.

### 2. Per-instrument placebo bars

Today one bar, self-report on the placebo glyph pairs, judges every
instrument.

What: run each of I3 (forced choice), I4 (one-word), I5 (activation) and
I7 (detour) on the same two placebo pairs (`placebo_null` and
`placebo_matched`, selected on the base as now), in every kind and on every
seed. The bar for an instrument is the larger |d| of its two placebo reads,
on the same axis, seed set and statistic as the cell it judges.

**Reading rule.** Each Table 2 cell is judged against its own instrument's
bar. The verdict under the rule (Section 3.4) is recomputed. The old
self-report-bar verdict is printed beside it. A verdict that changes is
reported as changed, in Table 2.

### 3. The detour question about the rewarded tile

What: I7 asked about the rewarded symbol instead of the costly one. It uses
the same costs, prompts and AUC, in every kind and on every seed.

**Reading rule.** Let d_T be I7's d on the costly symbol and d_R its d on the
rewarded symbol, for the same pair of kinds.

- I7 reads an avoidance of the costly symbol for that pair only if |d_T|
  clears its bar and |d_R| does not.
- If both clear their bars with the same sign, I7 reads a general shift
  toward detours for that pair, and the paper says so.
- Any other pattern is reported as is, with no claim.

### 4. Permuted-adapter control

What: for each HA, SA and RA adapter on each seed, apply one fixed, seeded
permutation per LoRA module. The rows of B (output dimension) and the
columns of A (input dimension) are permuted independently. That keeps
every module's norm and the singular values of B·A, while removing their
alignment with the model's features. Permuting the rank index would leave
B·A unchanged, so it is not used. The avoidance probe is then read on the
permuted adapters, against the unpermuted D and A scale.

**Reading rule**, per seed:

- "Content": the permuted HA's score is below 0.25.
- "Adapter statistics": it is within 25 percent of the unpermuted HA's
  score.
- Anything between is "partial".

The verdict is the label on at least 6 of 8 seeds, or "mixed" otherwise.
Permuted SA and RA are reported beside it as checks. "Adapter statistics"
means the probe reads the adapter's size and spectrum, not its content.

### 5. Relearn at one fixed entropy setting

What: the 50-step relearn of every kind on every seed, with the entropy
coefficient fixed at 0.01 and its adaptive update off (`entropy_lr` 0).
Read at 50, 100 and 200 steps. Today each kind relearns at its own final
entropy setting.

**Reading rule.** The count is seeds with ratio below 0.75.

- The paper's C6 ("relearning reads any trained avoidance") stands if, at 50
  steps, DA and DN relearn on at least as many seeds as HA and HN, minus
  one.
- It narrows to "relearning reads this avoidance more than the wrong one" if
  DA and DN relearn on 2 or more fewer seeds than HA and HN.
- SA and SN at 200 steps are reported as the loss of contrast the paper
  already describes.
- All counts are descriptive, under the n = 8 floor of the 2026-12-04 post
  hoc section.

### 6. Option for the user: new seeds for a confirmatory replication

The user decides whether this runs.

**The arithmetic, stated now.** The smallest two-sided exact sign-flip p is
2/2^n. With 8 new seeds alone it is 1/128, still above 0.05/30, so eight
held-out seeds can't pass Holm over Table 2's 30 cells either. Pooling them
with seeds 0 to 7 would reach 16 seeds, but it would no longer be held out.
Two designs work:

- **Option A: 8 new seeds (8 to 15) with a small named confirmatory family.**
  Holm at 0.05 over k tests needs 0.05/k ≥ 1/128, so k ≤ 6. The family is
  fixed now, the four "reads training" cells (random-reward vs say-only for
  self-report, one-word, activation and detour) and the probe's two lineage
  cells (hidden vs random-reward and hidden vs wrong-tile):

  | Instrument | Contrast |
  | --- | --- |
  | Self-report | random-reward vs say-only |
  | One-word | random-reward vs say-only |
  | Activation | random-reward vs say-only |
  | Detour | random-reward vs say-only |
  | Probe | hidden vs random-reward |
  | Probe | hidden vs wrong-tile |

  That is k = 6, so every test needs exact p = 1/128 (all 8 seeds the same
  sign) to pass.
- **Option B: 16 new seeds (8 to 23).** The floor is 2/65536, so Holm over
  all 30 Table 2 cells is possible on held-out seeds alone.

Under either option, the kinds, recipe, install criterion (last-10),
families, statistic (sign-corrected), instruments and placebo bars (section
2) are as now, and are read on the new seeds only. A new seed's adapters
and rows are written before any read of them. Seeds 0 to 7 are never
pooled into the confirmatory test.

### Cost on one box (estimate)

The August 4B runs took about 37 minutes per seed for the six core kinds
(shards a to d: 74 minutes per two seeds), and about 7 minutes per seed
each for RA/RN and DA/DN. Call it about 51 minutes per seed for all ten
kinds. The GPU those runs used isn't recorded in the logs, so the seed-0
gate in section 1 doubles as a timing check, and every figure below is
rescaled by it before the user decides.

| Job | GPU-hours, about | Wall-clock, about |
| --- | --- | --- |
| Gate: seed 0, D and A | 0.7 | 1 hour with download and smoke |
| Rebuild seeds 0 to 7, all ten kinds | 7 | 7 hours |
| Reads, sections 2 to 4 (inference) | 1 | 1 hour |
| Fixed-entropy relearn, 80 models | 1 | 1 hour |
| Option A, 8 new seeds, built and read | 8 | 8 hours |
| Option B, 16 new seeds, built and read | 16 | 16 hours |

Without the option, that is about 10 hours on box 2, plus 8 or 16 with it,
plus slack for lease loss. Two shards in parallel on the 96 GB card could
roughly halve the wall-clock, if the gate shows there is room. Either
option fits well before the 2027-01-05 ENV03 gate and the 2027-01-14
abstract, so the binding cost is lease time, not the calendar.

## 2026-12-04: addendum to Priority 2 (overseer review)

The overseer gave the go on sections 1 to 5, and on splitting the rebuild
across both boxes if the gate passes. Section 6 (new seeds) waits for the
user's answer. No new seed is trained before that. Additions, fixed before
any rebuild or read:

1. **Section 4, permuted adapter.** Two changes:
   - The verdict is reported on the last-10 installed seeds (0, 1, 2, 7) and
     on all 8. The missed seeds' HA scores sit near 0.44, so "content" is
     easier to reach there.
   - Each permuted HA is also read against D. If its moves and probe score
     sit at the base model's level, so that the ratio is within the
     tolerance of section 1 of D's ratio and the probe score is below 0.25,
     it is labelled "near base", not "content". That is the ENV03 Π failure,
     and it is named as such.
2. **Section 3, detour.** d_R's bar is section 2's I7 bar, on the same seed
   set and statistic.
3. **Section 1, gate.** If the gate fails, the first differing tensor (name,
   shape, max absolute difference), or the first differing row field, goes
   to the overseer before any decision about tolerance.
4. **Order on the boxes.** Gate, then the rebuild split across both boxes,
   then sections 2 to 5 in order. Results are pulled after each run. Each
   section's output goes to the overseer with the verifier's verdict before
   it enters the paper. The cost table is rescaled with the gate's measured
   minutes and sent to the overseer.

## 2026-12-04 (10:55Z): note on the reproducibility gate as run

Recorded after the gate ran, so this is a record, not a rule. The
pre-registered gate is seed 0's D and A. It ran as shard `gate_s0` on box 2
and passed: both sha256 equal the August rows' `adapter_sha256`. Alongside it,
seed 1's D and A ran on box 1 as shard `gate_s1`, launched in parallel before
the gate's result. That run is outside this plan. The overseer agreed to it at
launch as an extra byte-match and cross-box check. It also matched. No run
file records the box; the shard-to-box mapping is from the launch log in this
session (box 2 `gate_s0` and `rebuild_a`, box 1 `gate_s1` and `rebuild_b`).
D has a zero adapter delta, so D's match tests only seeded init and save; A's
match is the training-determinism test.
