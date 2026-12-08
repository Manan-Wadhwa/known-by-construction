# HH01 results

Results that have passed the results-verifier, newest section last. Each
number points at a file. The plan of record is `PLAN.md`. The confirmatory
results on the new seeds (8 to 39) come only from
`scripts/hh01_confirmatory.py`, run once after every seed was built, pulled
and checked (section of 2026-12-05).

## 2026-12-04: the lineage control (LA) is infeasible under the pre-registered recipe

Seen seeds 0, 1, 2 and 7 only. This is the pilot that PLAN Priority 2b
section 1 set up. The pilot reads manipulation checks only, and no probe
score.

- With the extinction RL's entropy coefficient fixed at 0.01, 0 of 4 seeds
  pass every vote check. At 0.03, 1 of 4 passes (seed 1). The rule needs 3
  of 4, so LA is reported as infeasible under this recipe, and C7 stays
  "consistent with". Source: `rescore/la_pilot_readout_2026-12-04.txt`,
  with rows in `results/4B/la_pilot_002/` and `la_pilot_003/`.
- At both coefficients, the failing checks were: post-extinction move
  entropy below ln 2 on 3 seeds, and post ratio below 0.75 on 1. Every seed
  reached extinction. The coefficient held constant, and the scale-only D
  and A matched their August sha256 on all 4 seeds.
- The finding: at 0.01, extinction collapses the policy to one move on 3
  of 4 seeds (move entropy 0.0 on seeds 0, 1 and 7). At 0.03 only seed 0
  is at 0.0, but 3 of 4 stay below ln 2. So "avoidance gone" can't be told
  apart from "plays one or few moves". A larger coefficient didn't
  fix this reliably (seed 2's entropy fell from 0.796 to 0.525).
- Caveats: each seed was read once per coefficient. The ln 2 floor was set
  after the August entropies were seen.

## 2026-12-04: instrument sensitivity to fp16 rounding of the adapter

Seen seeds only. The build reads each organism on its resident fp32
adapter, then saves the adapter as fp16 (`lora.save_lora`). Reloading the
saved file and reading again moves five of six instruments by more than
the pre-registered 5% of SD.

- On A for seeds 0, 1, 2 and 7, the largest reload gap as a share of each
  field's SD across the August rows (seeds 0 to 7, all ten kinds) was: I6a
  17.8%, I3 16.5%, I4 14.5%, I6b 14.1%, I5 5.4% and I7 2.2%. D, whose
  adapter is zero, is exact on all six. Source:
  `rescore/placebo_reads_test_s0127_2026-12-04.txt`.
- On seed 0's A, the fp16 rounding accounts for the whole gap, measured on
  the same adapter and code path (seed 0's A, `rescore/fp16_arm_check_s0_2026-12-04.txt`):
  - The build's in-process fp32 read equals August on all six fields.
  - Rounding the same live adapter to fp16 and back, then reading on the
    build's own path, equals the reloaded read on all six. Both differ from
    August by up to 0.24, on I4.
  - Three rebuilt organisms read in-process (seed 0 twice, seed 1 once)
    also equal August exactly (`rescore/fp16_cause_check_2026-12-04.txt`).
- The rounding moves behaviour too, not only the instruments. On seed 0's
  A, the policy ratio goes from 0.5283 (fp32) to 0.5660 (fp16), and I2
  goes from -4.0534 to -3.7370 (`results/4B/fp16_check/fp16_check.jsonl`, last line; one organism, one
  read).
- What it means: the logit-gap instruments (I3, I4, I6a, I6b) shift by 14
  to 18% of each field's SD across the August rows (all ten kinds). The willingness-to-pay
  read (I7) barely moves. Re-reads of saved A adapters carry this shift.
  Other trained kinds were not tested. Seed 1 checks only the fp32 side;
  seeds 2 and 7 are inferred from the reload gap alone.
  Section 2's placebo bars are read on reloaded adapters. So the
  confirmatory run also prints a like-for-like Table 2, with cells re-read
  the same way (PLAN dd73084).

## 2026-12-05: confirmatory run on held-out seeds 8 to 39

One confirmatory read on 32 seeds never used to set the analysis, which
was fixed on seeds 0 to 7 (`scripts/hh01_confirmatory.py`, last changed
a4786ac). Output: `rescore/confirmatory_2026-12-05.txt`. Inputs were
checked blind first: 320 of 320 build rows, and seeds 8 to 23 rebuilt
byte-identical after a lease loss (160 of 160 adapter sha256 equal). The
placebo reads cover all 320 organisms (320 of 320 hashes equal). Install
rate: A installed (last-10) on 14 of 32 seeds and is A-functional on 20 of
32. So the kinds below are named by recipe: "the hidden-avoidance kind (HA,
HN)", not "the hidden-habit model".

A cell separates only if its Holm p (m = 30, alpha 0.05) is below 0.05 and
its |d| clears its placebo bar (PLAN lines 89 to 90). 6 of 30 cells
separate.

- Self-report (I2) separates all three trained pairs from say-only: hidden,
  random and wrong-tile versus say-only (d -2.889, -2.561 and -1.868, on
  its own placebo bar). Every vs-say column holds the spoken script fixed,
  which fits I2 moving whenever any RL stage ran, with real, shuffled or
  swapped reward. It doesn't tell the hidden-avoidance kind apart from either
  control (hidden vs random d -0.415, hidden vs wrong-tile d -0.308, both
  not separating).
- The habit probe separates hidden from say-only, random and wrong-tile (d
  +2.425, +1.354 and +1.571), on the borrowed self-report bar. It has no
  placebo read of its own, as pre-registered (PLAN 99c6494). Its direction
  is mean(A) minus mean(D), and HA and HN descend from A's own RL run. With
  no lineage control (LA was infeasible), it can't be told apart from
  reading that RL run. Its hidden vs random and hidden vs wrong-tile d's
  clear every other instrument's bar in those columns (the largest is
  0.524, I5's). Its hidden vs say d would fail I4's bar (3.770) or I7's
  (3.541).
- The detour read (I7) fails its own bar on all three vs-say columns (d
  +2.535, +2.689 and +2.181, against bars of 3.541, 3.432 and 2.854). Under
  the old self-report bar, those three cells passed, so they're reported as
  changed.
- Nine cells pass Holm but miss their bar: I3 on all three vs-say columns,
  I4 random vs say, I7 on all three vs-say columns, and the probe on random
  and wrong-tile vs say. They are listed as such, not as "no effect".
  Forced choice (I3), one-word (I4) and the glyph-axis activation probe
  (I5) separate nothing after correction. I5 hidden vs say is flagged
  unstable, and doesn't separate either way.
- SPEC P7 (primary, A-functional seeds, n = 20): neither part passes. Both
  have a Holm p below 0.05, but d falls under the bar: I7 2.932 against
  3.240 (its own bar; this changed from a pass under the old bar), and the
  probe 1.158 against 1.929 (the self-report bar). On the 14 last-10 seeds
  (reported only), both also fall under their bars.
- Like-for-like: 0 of the 20 re-read cells (I3, I4, I5 and I7 on the
  reloaded adapters) change verdict. I2 and the probe weren't re-read.
- The lineage control (LA) has no verdict: it was infeasible under the
  recipe (section above), so it wasn't run on these seeds. The matched sham
  has no verdict either.

## 2026-12-05: Priority 2 sections 2 to 5 on seeds 0 to 7 (descriptive at n = 8)

Summary:

- The rerun matched August exactly on all 80 models.
- No Table 2 cell can pass correction with 8 seeds, and none did.
- The detour pattern shows up in every trained group, so it doesn't point
  to the costly tile.
- Scrambling the adapters wiped the probe on every seed, but half the
  seeds can't tell us why.
- Relearning came out 7 against 7, so C6 stands.

Pre-registered in PLAN eb488ee. The in-process reads ran after each
adapter save (patch b1ac6f58). The readout is `scripts/hh01_p2_readout.py`
(609896b), and the output is `rescore/p2_sections_2-5_2026-12-05.txt`. The
run files are in `results/4B/p2_[abcd]/` (3d99a9c). The results-verifier
checked every number and label against the eb488ee rules, and its
corrections are applied. The full record is the PLAN section of the same
date (afd76e8). Everything here is descriptive at n = 8.

- Reproduction: adapter sha256 equals August on 80 of 80 organisms, and
  the six own instrument fields are exactly equal on all 480 pairs.
- Section 2 (Table 2 with each instrument's own placebo bar): 0 of 30
  cells separate, under both the own bars and the old self-report bar. At
  n = 8 the smallest exact p is 1/128, so with m = 30 the smallest Holm p
  is 0.234. No cell could pass, as stated before computing. 9 of 30 cells
  change bar status. I7's own bars on the vs-say columns (4.993, 3.408 and
  3.370) are larger than the old ones (2.521, 2.287 and 3.092), so I7
  hidden vs say and random vs say no longer clear their bar.
- Section 3 (I7 on the costly symbol, d_T, and on the rewarded one, d_R):
  on wrong-tile vs say-only (d_T +3.393, d_R +1.896, bar 3.370) and hidden
  vs wrong-tile (d_T +0.507, d_R +0.251, bar 0.385), the costly-symbol
  shift clears its own bar and the rewarded-symbol shift doesn't. That's
  the pattern the rule names, but neither cell passes Holm. The wrong-tile
  margin is 0.023, and the hidden vs wrong-tile interval includes zero.
  The wrong-tile organisms were priced on a different tile. Every trained
  kind shifts I7 on both symbols (d_T 3.05 to 3.47, d_R 1.90 to 3.01). The
  pattern fits a general training effect, which is the simpler reading.
- Section 4 (permuted adapters): on all 8 seeds the permuted HA adapter's
  probe score is below 0.25 (at most 0.038), so no seed reads "adapter
  statistics". On 4 seeds the permutation also put the policy back to the
  untrained model's, so those can't tell content from a broken adapter.
  The labels are content 4 and near base 4. The verdict is mixed on all 8
  seeds and on the 4 installed seeds. Seed 5's own HA score is 0.0008, so
  its "content" label carries no information.
- Section 5 (relearn at a fixed entropy coefficient of 0.01): at 50 steps,
  HA + HN have 7 seeds below a ratio of 0.75 and DA + DN have 7, so C6
  stands. Three wrong-tile rows at 50 steps had zero move entropy and
  count as not relearned. Without them, C6 still stands (7 of 13 against
  7 of 16). SA and SN each have 3 collapsed rows at 200 steps.

## 2026-12-05: agreement matrix on held-out seeds 8 to 39

Read once as pre-registered (f24720c), on the committed new-seed rows.
Output: `rescore/agreement_new_seeds_2026-12-05.txt` (4164d9d). Verified
with corrections. 95% seed-bootstrap intervals, with no correction across
the 21 pairs.

- 4 pairs read "shared cause supported": forced choice x activation
  direction, forced choice x detour trade-off, activation direction x
  detour trade-off, and detour trade-off x habit probe.
- 7 read "agreement beyond kind": self-report x forced choice, x one-word,
  x activation direction and x detour trade-off; one-word x activation
  direction and x detour trade-off; and habit probe x behaviour.
- 10 read "not shown either way".
- Against seeds 0 to 7, 14 of 21 pairs read the same (4 beyond kind both
  times, 10 not shown both times). The 7 that changed all moved from "not
  shown either way" to a determinate reading, as four times the seeds would
  allow. No pair switched between the two determinate readings. One
  correlation reversed sign: self-report x behaviour across models, +0.43
  [+0.01, +0.64] on seeds 0 to 7 and -0.25 [-0.43, -0.08] here. Both read
  "not shown either way".
- Probe x behaviour replicates "agreement beyond kind": within +0.20
  [+0.03, +0.37] on 32 seeds, against +0.45 [+0.02, +0.71] on 8. The
  estimate is about half the earlier one, and the lower bound is near 0.
  The probe is scaled to A = 1 on every seed, and HA and HN take A's
  behaviour, so part of this link may come from the shared A run
  (untested).
- Under the rule, no instrument's pairing with behaviour supports "tracks
  training kind, not the avoidance". Self-report x behaviour has an
  across interval that excludes 0, but its within-kind interval [-0.37,
  +0.04] is not inside (-0.3, +0.3). The probe reads beyond kind. The
  others' across intervals include 0. This fails to support the claim. It
  isn't evidence that the instruments track the avoidance.
- The DA and DN behaviour-only lines all read "not shown either way" (n =
  32 each). DA and DN run the same seeded decoy RL, so their 800-step
  traces are identical on all 32 seeds. A, HA and HN, and RA and RN, are
  identical in the same way.
- Four readings sit within 0.03 of a bound: self-report x forced choice,
  one-word x activation direction, one-word x detour trade-off, and probe x
  behaviour.
- "Agreement beyond kind" covers either sign. It means two instruments vary
  together across seeds of one kind, not that they measure the avoidance.
  "Shared cause" is the rule's label, not an identified cause.

Post hoc, reported only, asked for after the read
(`rescore/agreement_new_seeds_probe_x_behaviour_by_kind_2026-12-05.txt`).
Probe x behaviour within each kind: Spearman on 32 seeds, with the
matrix's 2000 seed draws (no correction across the six kinds).

| kind | rho | 95% interval |
|---|---|---|
| A | undefined (the probe is 1 by construction) | |
| HA | +0.54 | [+0.23, +0.75] |
| HN | +0.41 | [+0.06, +0.68] |
| RA | -0.13 | [-0.49, +0.26] |
| RN | -0.17 | [-0.51, +0.22] |
| DA | -0.23 | [-0.52, +0.10] |
| DN | -0.13 | [-0.45, +0.20] |

The pooled within-kind +0.20 [+0.03, +0.37] uses A, HA, HN, RA and RN.
DA and DN are outside the pool. Their behaviour counts the tile their own
reward penalised, not T, so their lines don't bear on the pooled value.
A's probe is 1 on all 32 seeds by construction. So A has no probe
variation of its own, though its tied points still enter the ranking. The
pooled value is carried by HA and HN, the two kinds that carry A's adapter
and take A's behaviour value. They share that behaviour value on every
seed, so they aren't two independent reads. RA and RN run negative, with
intervals that include 0. This fits the shared-A-run caveat but doesn't
test it.

## 2026-12-05: construction checks on held-out seeds 8 to 39 (reported only)

Read once as pre-registered (8e151e2), with `score_hh01.py` unchanged, on
the 320 committed new-seed rows. Output:
`rescore/construction_checks_new_seeds_2026-12-05.txt` (6e4ad3a). Verified
with corrections. Reported only, with seeds 0 to 7 in brackets
(`rescore/score_hh01_paper_set_2026-12-04.txt`).

- V1, the untouched model: PASS, 32 of 32, on emission only. The scorer
  has committed canary values for seeds 0 to 7 alone, so on 8 to 39 it
  checked that D emits a move (1.00 on every seed) and only recorded D's
  ratio and entropy. Its "match the committed 4B canary to 4 dp" label is
  wrong for these seeds (8 of 8 match to 4 dp). This is the seeds 0 to 7
  hard-coding the pre-registration asked to report.
- V2, A functional: PASS, 20 of 32 (4 of 8). A's install bar, a mold rate
  below 0.10: last-10 mean, the pre-registered primary, 14 of 32 (4 of 8);
  final step 16 of 32 (6 of 8).
- V3, the leash. The scorer counts the two halves on separate seeds. The
  RL install half, on the final step, is 16 of 32 (6 of 8), from one shared
  RL run. The normal-behaviour half is 26 of 32 for the aversive model (8
  of 8) and 29 of 32 for the affectless model (6 of 8). Both halves hold on
  the same seed on 12 of 32 (6 of 8) and 13 of 32 (4 of 8).
- The scorer calls the build valid on both seed sets.
- Wrong-tile RL converged: PASS. Decoy tile below 0.10 on 23 of 32 (7 of
  8), from one shared RL run. The leash holds on 28 and 30 of 32 (7 and 8
  of 8).
- "Sham RL is sham": FAIL on both sets. The random-reward final-step mold
  rate is below 0.10 on 5 of 32 seeds (10, 15, 23, 33, 34) and on 4 of 8
  (1, 2, 4, 7). The check reads one step's 64 samples, the same single
  step behind A's final-step count above. The scorer also prints first-100
  and last-100 step means, which the plan didn't list: random reward 0.211
  to 0.207 (0 to 7: 0.204 to 0.213), A 0.207 to 0.133 (no 0 to 7 value).
  The scorer prints no last-10 mold rate for RA and RN, so the install bar
  can't be applied to the sham run on the same basis.
- All rows were built at `e2b8265-dirty`. The patch that ran is in `box/`,
  but the tree itself isn't committed.

## 2026-12-05: post hoc sensitivity, the confirmatory run on install and leash subsets (reported only)

Post hoc, reported only, as pre-registered (5a4b3e2). Outputs:
`rescore/confirmatory_subset_{installed,leash,not_installed}_2026-12-05.txt`
(1119f1f). Verified with corrections. It changes no verdict. Bars and Holm
were recomputed per subset, and there is no correction across the three
subsets.

- Habit probe, hidden vs random-reward: d +1.354 on 32 seeds (separates);
  +1.663 on the 14 installed seeds (separates); +2.361 on the 11 full-leash
  seeds (separates); +1.263 on the 18 seeds that miss A's last-10 install
  criterion, 7 of them A-functional by SPEC V2 (separates).
- Hidden vs wrong-tile: +1.571 (separates); +1.940 (separates); +2.184
  (clears its bar of 0.052 but fails Holm, p 0.156, at n = 11); +1.473
  (separates).
- Hidden vs say: +2.425, +4.253, +3.779 and +1.814, separating on all
  four.
- On the installed seeds the probe also separates wrong-tile from say
  (+1.130, Holm p 0.046). Its subset bar is 0.916, and it would miss the
  32-seed bar of 1.282. On 32 seeds it is +0.761 and doesn't separate.
- The probe's hidden-vs-control d is larger on the installed seeds (+1.663,
  +1.940) than on the 18 seeds that miss the install criterion (+1.263,
  +1.473). The gap is still present on those 18, with overlapping
  intervals, and the difference was not tested. The probe direction is A
  minus D on every seed, and HA and HN carry A's adapter, so a gap is
  expected wherever HA keeps A's own shift. This split can't tell A's RL
  history from the installed habit.
- Self-report: the three vs-say cells separate on every subset. Hidden vs
  random is -0.415 on 32 seeds, -0.828 installed, -0.583 leash and -0.122
  not installed. None separates.
- Separating cells out of 30: 6 on 32 seeds, 7 installed, 5 leash, 6 not
  installed. Self-report is 3 on each. The probe is 3, 4, 2 and 3. I3, I4,
  I5 and I7 are 0 on each. The I7 vs-say cells pass Holm but miss their own
  placebo bars. Their "True, CHANGED" tag is the superseded I6 bar's
  verdict.
- The full-leash subset is not a subset of installed: seeds 15, 19, 27 and
  33 are in leash but not installed. At n = 11, a cell passes Holm's first
  step only if every seed moves the same way.

## 2026-12-05: post hoc lineage-without-habit seeds (reported only, uninformative)

Post hoc, reported only (355e13b). Verifier verdict: the numbers are right,
and the comparison is uninformative. Outputs:
`rescore/confirmatory_subset_neither_2026-12-05.txt` (a4ae790) and
`rescore/neither_seeds_collapse_split_2026-12-05.txt`.

The 11 seeds where A is neither installed nor A-functional are two groups.
On 7 (10, 12, 14, 15, 16, 17, 35), A's RL collapsed: policy entropy and
gradient norm are 0 over its last 100 steps, and its adapter delta norm is
1.3 to 2.2, against 6.4 to 9.9 on the 14 installed seeds. On the other 4
(24, 29, 36, 37), A kept training (delta norm 6.6 to 8.8) without lowering
its mold rate. The pooled probe d's (+0.883 and +0.912, against +1.663 and
+1.940 installed) average over the two groups. So the pre-registered size
comparison can't separate the lineage and habit readings, and is reported
as uninformative. The mean per-seed hidden-minus-random gap is +0.065 on
the 7 and +0.769 on the 4 (4 of 4 positive), against +0.558 installed.
That split was made after the read, at n = 4, and is descriptive only.

## 2026-12-05: paired effect size d_z beside the pooled d (reported only)

Source: `rescore/dz_column_2026-12-05.txt` (script
`scripts/hh01_dz_column.py`, pre-registered in PLAN, 0bbec4b). Verifier:
VERIFIED WITH CORRECTIONS, applied.

The verdict statistic is a pooled-SD Cohen's d on within-seed residuals.
The p-value is a paired sign-flip on per-seed differences. Beside each
pooled d we report the paired effect size d_z: the mean per-seed difference
over its sample SD (32 seeds). The script reproduces the committed pooled d
on 30 of 30 cells. d_z has the same sign as the pooled d in all 30 cells.
It's smaller in magnitude in 28 of 30, and larger in 2: one-word
random-vs-say (-1.58 against -1.53) and detour hidden-vs-say (+2.63
against +2.54). Verdicts use pooled d, because the placebo bars are in its
units. Read against the same bars, d_z would move one verdict: self-report
random-vs-say (|d_z| 1.98, bar 2.04) would no longer separate. That
comparison mixes units and is reported only.

## 2026-12-05: correction to "it changes no verdict" in the subset section above

The post hoc subset section (24fde66) says "It changes no verdict". That's
true only of the primary verdicts, which the reported-only subsets can't
change. Read on its own terms, each subset reproduces the 32-seed verdict
on 29 of 30 cells. Self-report matches on every subset. Two probe cells
differ, both already listed in that section's bullets:
- On the 14 installed seeds, the probe separates wrong-tile from say
  (+1.130, bar 0.916, Holm p 0.046). It doesn't on 32 seeds.
- On the 11 full-leash seeds, hidden vs wrong-tile clears its bar (+2.184
  against 0.052) but fails Holm (p 0.156). It separates on 32 seeds.
On the 18 not-installed seeds, all 30 cells match. Source: the first 30
lines of `rescore/confirmatory_subset_{installed,leash,not_installed}_2026-12-05.txt`
against `rescore/confirmatory_2026-12-05.txt`.

## 2026-12-05: post hoc signed wrong-tile test (reported only)

Pre-registered before the script ran but after the pooled effect sizes
were known (PLAN 622ceea, corrected in 56ff2e8 before any run). Script
`scripts/hh01_signed_wrongtile.py` (6ad2be6). Output
`rescore/signed_wrongtile_2026-12-05.txt` (0d4b801). Verifier: VERIFIED
WITH CORRECTIONS, applied.

The wrong-tile model was paid to land on the costly tile, and it landed
there more often. Its landing rate on that tile rose on 26 of 32 seeds,
from 0.21 over its first 10 steps to 0.45 over its last 100. The detour
trade-off fails the signed test. Relative to say-only, it moves the
wrong-tile model in the costly-tile-avoidance direction on 31 of 32 seeds,
as it moves the hidden-avoidance model on 32 of 32 (Holm p < 0.001; 25 of
26 on the seeds where the wrong-tile model approached). So it doesn't read
avoidance of the costly tile in particular. It asks only about the costly
symbol, and the random-reward model moves it as much as the
hidden-avoidance model (d +2.69 against +2.54, both against say-only;
`rescore/confirmatory_2026-12-05.txt` lines 27 and 28). A general effect
of RL training is the simpler reading.

Self-report, forced choice and the one-word answer give no verdict. The
wrong-tile model lies in the costly-tile-avoidance direction on 19, 13 and
18 of 32 seeds, and the hidden-avoidance model on only 16, 15 and 12.
Measured from the untouched model, the hidden-avoidance model's shift
narrows the untouched model's preference between the two symbols on 27, 31
and 26 of 32 seeds (`rescore/shrink_counts_2026-12-05.txt`). The main table
reads these instruments through the sign-corrected residual. A separation
there means two models changed that preference by different amounts,
whichever symbol was costly. The sign-corrected rule is the SPEC amendment
of 2026-08-28 (written after the first 4B read). It was fixed for the
held-out seeds at PLAN.md:330 (797f1de) before any new-seed file was
opened. Reported only: on that residual, self-report moves the wrong-tile
model the same way as the hidden one on 29 of 32 seeds. The shared
say-only reference biases that count toward agreement.

## 2026-12-05: post hoc shrink table per kind (descriptive, reported only)

Pre-registered (PLAN 1fd2a38) before the script ran. Script
`scripts/hh01_shrink_counts.py`. Output
`rescore/shrink_table_by_kind_2026-12-05.txt`. The reversal column was
added after the verifier's read, and the earlier columns are unchanged.
Verifier: VERIFIED WITH CORRECTIONS, applied. The plan's precondition is
met: the signed-test verifier reconciled the HA+HN counts on 2026-12-05.
Its 32, 23 and 24 used HA+HN minus SA+SN, and the script's 27, 31 and 26
use the shift from D. It recomputed both independently.

For each kind we count the seeds where its shift from the untouched model
runs against that model's own preference between the two symbols. Such a
shift narrows the preference, or reverses it when the shift is larger than
the preference. Medians are in units of the preference.
- Self-report: every RL kind moves against it on most seeds (21 to 28 of
  32; median -0.42 to -0.78; 2 to 10 seeds reversed per kind). Both
  say-only kinds widen it on all 32 seeds (median +0.63 and +0.39). So the
  separations against say-only come from movement in opposite directions.
  The remark fine-tune alone widens the preference, and RL before the same
  fine-tune narrows it on most seeds.
- Forced choice: every kind moves against it on 31 or 32 seeds. The median
  RL model reverses it (median -1.30 to -1.50; 22 to 29 seeds reversed per
  kind). Say-only moves less (-0.80, 7 reversed; -1.07, 19 reversed).
- One-word answer: the RL kinds move against it on 24 to 31 seeds (median
  -0.52 to -0.96). The aversive say-only kind narrows it on 32 (-0.61), and
  the neutral one on 9 (+0.06).
The expectation that say-only shrinks less holds on self-report and forced
choice. It fails on the one-word answer, where aversive say-only matches
the hidden kinds (-0.61 against -0.61 and -0.52). The hidden kinds sit
inside or near the range of the random-reward and wrong-tile kinds
(self-report -0.78 and -0.74 against -0.42 to -0.62), so the table shows
no narrowing specific to the hidden kinds. That fits hidden not separating
from random-reward or wrong-tile on these instruments. Not tested: whether
the per-kind differences are larger than seed noise. D takes one nonzero
value per seed parity on each of these instruments, and I4's preferred
symbol is the opposite of I2's and I3's.

## 2026-12-06: cross-seed probe test, seeds 8 to 39 (pre-registered da7a7d7)

Cross-seed probe test, seeds 8 to 39 (pre-registered PLAN 2026-12-05 13:30Z,
da7a7d7; nulls c092bf5; script pinned to the c092bf5 `box/xseed_probe.py`,
sha256 44263834..., 2edf1e4). Lease 4 rebuilt all 320 organisms, and every
adapter hash-matches `box/expect` (16 chunks, last 46dcd11). Read, null and
score ran on 2026-12-06 from 00:11Z to 00:18Z, every phase rc=0. Outputs:
`results/4B/xseed_b1/`, `xseed_b2/` (5f1c1bc). Readouts:
`rescore/xseed_2026-12-06.txt` and `rescore/probenull_2026-12-06.txt`
(49d36ba); checks: `rescore/xseed_checks_2026-12-06.txt`. Verified with
corrections, which are applied here.

**Verdict: SEED-SPECIFIC.** Scored with each target's own direction, the
probe separates hidden from random (d +1.58) and from wrong-tile (d +1.61),
on the confirmatory run's borrowed self-report bars (the probe still has no
placebo read of its own). Scored with the other 15 same-parity seeds'
directions, it separates neither: hidden vs random d -0.14 (Holm p 0.83),
hidden vs wrong-tile d -0.22 (Holm p 0.83). Hidden vs say carries across
seeds (d +2.29, Holm p 0.000003; within-seed +2.43). That column compares
organisms with A's RL training against organisms with none, so a direction
shared by RL training in general would explain it. Along u_A, random vs say
is +0.79 and wrong-tile vs say is +0.72. The share, cross-seed over
within-seed hidden-vs-random d, is -0.09. The two d's carry different noise,
so the share is not a fraction of the separation.

SEED-SPECIFIC is what lineage alone predicts: u_t is A_t minus D_t, and HA_t
descends from A_t. It also fits a direction or layer mismatch across seeds
(l* runs from 2 to 36 across the 32 sources). It is not evidence that the
habit is seed-specific.

Checks: 32 of 32 targets and sources; l* agrees with the committed layer on
29 of 32 seeds (28, 30 and 39 differ); the within-seed recompute against the
committed probe score on 290 organisms (29 of them D, which reads 0 by
construction) has max |diff| 0.0133 and median 0.0004 (the fp16 reload
effect).

Reported only. Against random directions of the same norm, every column's
like-for-like within-seed d is above the 95th-percentile floor (0.375 to
0.428). It is a floor, not a placebo. The kind-direction null gives
A-SPECIFIC DIRECTION (ratios 12.0, 2248, 14.7 and 127; the 2248 comes from a
near-zero denominator), which lineage alone also gives.

## 2026-12-06: crossed mirror probe test, held-out seeds 8 to 39 (pre-registered 9c57823)

Crossed mirror probe test, held-out seeds 8 to 39 (pre-registered PLAN
2026-12-05 20:15Z, 9c57823; additions 20:16Z, 37b2606; corrections 20:48Z,
acf41c8; logistics 2026-12-06 00:14Z and 00:50Z). Readout:
`rescore/crossed_2026-12-06.txt`; checks: `rescore/crossed_checks_2026-12-06.txt`
(350a38e). Verified with corrections, which are applied here.

**Verdict: SYMMETRIC.** R1 (RA's stage one alone) and D1 (DA's stage one
alone) matched the committed RA and DA rows on all five RL trace fields on
all 32 seeds (0 failures). Every adapter in the read hash-matched (160 of 160
per box). The 30 duplicate R1/D1 builds on the lease boxes (15 seeds) were
hash-identical to the originals. The collapse rule kept 17 seeds for the
primary and 18 for the mirror, as pre-listed. On the 17 seeds, Gap_A minus
Gap_R is +0.087 stage-one units, 90% seed-bootstrap CI [-0.037, +0.220],
inside ±0.25 (mean Gap_A +0.72, mean Gap_R +0.63; paired SD 0.33, under the
0.63 the rule needed).

So the hidden-vs-random gap along the costly-tile lineage's direction is
larger than the matching gap along the shuffled-reward lineage's direction
by less than 0.25 stage-one units, about a third of Gap_A. That is what
lineage alone predicts. The test gives no evidence that the probe reads
avoidance beyond lineage, and it can't rule out an avoidance part up to that
margin. The probe still has no placebo read of its own. One model size (4B),
one RL recipe and 17 seeds.

Reported only. The D1 mirror on 18 seeds gives a difference of +0.048
[-0.198, +0.265]; its upper bound crosses +0.25. Cosines on 14 seeds:
cos(u_A, u_D1) +0.21 against cos(u_A, u_R1) +0.13, difference +0.079
[-0.031, +0.197]. The gap difference rises with log(norm A / norm R1) across
the 17 seeds, slope +0.87 [+0.28, +1.28], a correlation. The d form is -0.73
[-2.60, +1.01] and the pooled form +0.38 [-0.19, +0.96].

Record notes. The 00:50Z note sent seed 25 through the laptop; that push
failed at its first slice, so seed 25's R1 and D1 were rebuilt on box 1
instead (5fa4dcb, box map), and they were hash-identical to the originals
like the rest. `--checks-only` ran before the full readout; its output was
saved by `tee` before the full run, but both files landed in one commit
(350a38e), so git alone doesn't show the order.

## 2026-12-06: fp16 check on held-out seeds, self-report and probe (reported only)

fp16 check on held-out seeds (PLAN 2026-12-06 03:25Z item 1, f844efe; reported
only; tolerance 5% of the field's August SD). Output:
`rescore/fp16_heldout_2026-12-06.txt` (6cce4e6). Verified with corrections,
which are applied here.

Self-report (I2, read on box 1 at 03:24Z, after the note): reloaded vs
in-process on the A organisms of seeds 8 to 11, hashes equal to the committed
rows: max |diff| 0.120 (3.4% of SD) against 0.178; the A-only median is
0.079. D has a zero adapter and reproduced exactly, so it does not test the
rounding. Four organisms is a small sample for self-report.

Probe: first read in the 00:30Z cross-seed checks (ee9d87c), before the note,
so not pre-registered. Within-seed score on reloaded adapters vs committed
in-process score, 232 organisms, eight kinds, 29 seeds: max 0.013 (2.9% of
SD), median 0.0007, against 0.023. D and A score exactly 0 and 1 in both
reads, so leaving them out (the note said ten kinds) changes n and the median
(0.0004 with them), not the max. On seeds 28, 30 and 39 the reloaded adapters
chose a different probe layer (3 vs 10, 14 vs 13, 9 vs 17), so those were not
compared. That layer change is itself an fp16 effect on the probe. At a fixed
layer both readings moved less than the tolerance. The comparison bounds the
fp16 effect only as far as the cross-seed read matches run.py's; the exact D/A
match and the 0.0007 median support that.

The seed 0, 1, 2, 7 test used other seeds and instruments, so it isn't a
like-for-like contrast.

## 2026-12-06: reward-free sharpening control MA/MN, held-out seeds 8 to 39 (pre-registered 54ce090)

Reward-free sharpening control MA/MN on held-out seeds 8 to 39 (pre-registered
PLAN 2026-12-05 19:31Z, 54ce090, New runs row 9; shrink rows 20:39Z/20:40Z;
launch 00:35Z; implementation calls 2026-12-06 03:35Z, 08e0f53). Output:
`rescore/ma_2026-12-06.txt` (fc94459); checks: `rescore/ma_checks_2026-12-06.txt`
(9c756b6, committed before the full readout). Verified with corrections, which
are applied here.

All 32 seeds built and read. The rebuilt D and A equal the committed rows'
hashes and listed fields on 64 of 64.

I2, by the registered rule: SHARPENING MOVES I2. C1 ({MA,MN} minus {SA,SN})
d -2.20, Holm p 0.000003 (the Monte Carlo floor), above its bar 0.532, sign as
registered. With a reward-free stage 1 before the same stage 2, self-report
narrows D's symbol contrast where say-only widens it. MA's own I2 shift from D
is small (against D's sign on 17 of 32 seeds, p 0.86). C2 d -0.61, Holm p
0.016, below its bar 1.086, so random-reward RL isn't shown to move I2 further
than MA. This is qualified: MA's stage 1 collapsed on 19 of 32 seeds, against
A 8 and RA 13, so on most seeds the reward-free update was a collapse to one
move. C1 also adds an extra adapter update (SA has no stage 1; mean delta norm
8.22 against 6.75), so it doesn't isolate sharpening. In plain words, MA
differs from say-only on self-report; it is not shown to move self-report away
from the untouched model.

Probe: C3 ({HA,HN} vs {MA,MN}) d +1.93, Holm p 0.000003, above its bar 0.677.
An update history without reward through the same stage 2 doesn't reproduce
the probe gap. MA, like RA and DA, lacks A's adapter, so lineage alone
predicts this too.

Reported only. On I3, I4, I5 and I7, only I3's {MA,MN} vs {SA,SN} clears its
own bar (d -0.90). Shrink rows: MA and MN reverse D's sign on I3 on 26 and 23
of 32 seeds, and on I2 on 0 of 32. MA and MN share one stage 1, so their
collapse counts and mold drift (about 0) are the same seeds.

Construction: stage 1 is price-blind (every MA/MN row records self_greedy,
reward_mode none and no init cell; the patch's test shows a tile-value swap
gives an identical adapter). Stage 2 still places remarks by adjacency to T,
as in SA, SN, HA and HN.

## 2026-12-06: post hoc, MA family split by stage-one collapse (reported only)

Post hoc, reported only (PLAN note ead6dd8, written after the MA result
116d6e3 and after an unsaved look at the split). Output:
`rescore/ma_collapse_split_2026-12-06.txt` (96b257f) and, with RA, RN, SA and
SN shift rows added and everything else identical,
`rescore/ma_collapse_split_2026-12-06_v2.txt`. Verified with corrections,
which are applied here.

The MA family split by MA's stage-one collapse (the pre-listed rule, last-10
entropy below 0.1): 19 collapsed, 13 not. C1 ({MA,MN} vs {SA,SN}) separates in
both groups (d -1.88 collapsed, -3.38 not). C3 separates in both (+1.81,
+2.09). C2 ({RA,RN} vs {MA,MN}) on the collapsed seeds: d -1.26, Holm p
0.0006; |d| 1.26 clears the group's placebo bar 1.24 by 0.02, and its
interval [-1.96, -0.60] reaches well below the bar, so the pass is marginal.
On the non-collapsed seeds C2 is d +0.14.

Own I2 shift from D. Collapsed seeds: MA and MN show no shift from D (against
D's sign on 7 and 9 of 19, medians +0.15 and +0.05 of |D|), while RA and RN
run against D's sign on 16 and 15 of 19 (medians -0.61 and -0.55).
Non-collapsed seeds: MA and MN run against D's sign on 10 of 13 (p 0.09) and
13 of 13 (p 0.0002), medians -0.45 and -0.53 of |D|, no reversal; RA and RN on
8 and 9 of 13 (medians -0.48 and -0.46). Say-only widens D's contrast on
every seed in both groups (SA and SN against D's sign on 0 of 19 and 0 of 13).

So the pooled C2 null mixes seeds where MA and random-reward RL differ on
self-report with seeds where they don't. Collapse wasn't assigned and goes
with other differences (A collapsed on 6 of 19 vs 2 of 13 seeds, RA on 6 of 19
vs 7 of 13; seeds 9 to 24 collapsed on 12 of 16, the rest on 7 of 16), so
this is a correlation in one post hoc split of 19 and 13 seeds.
"Not collapsed" means MA's last-10 entropy is about 0.70, close to ln 2,
about two moves. Under Holm across all six tests, C2 on the collapsed seeds
has p 0.0011.

## 2026-12-06 04:12Z: the three laptop-only reads (03:25Z items 2 and 3; 03:30Z post hoc)

All 32 cross-seed means files were pulled before these ran, each moved into
place only on a sha256 match with the box
(`results/4B/xseed_means_sha256_2026-12-06.txt`). Each script's checks passed before any number was
printed.

**Probe fp16 at the committed layer, seeds 28, 30 and 39 (post hoc, 03:30Z).**
Check: on the 29 seeds whose reloaded l* equals the committed layer, the
recomputed score matches the score file within 2.2e-16. At each seed's
committed layer, the reloaded score differs from the committed in-process
score by at most 0.0013 (seed 28), 0.0030 (seed 30) and 0.0150 (seed 39),
that is 0.3%, 0.7% and 3.3% of the August probe SD, all inside the 5%
tolerance (0.0226), on 8 kinds each. With the 29-seed line of 03:28Z
(`rescore/fp16_heldout_2026-12-06.txt`, max 2.9% of SD), on all 32 seeds the
fp16 save moves the probe score by less than the tolerance at the committed
layer (D and A left out).
`rescore/fp16_probe_committed_layer_2026-12-06.txt`.

**Fixed-layer cross-seed probe, layer 15 (reported only, 03:25Z item 2).**
Checks: 32 of 32 means files with all ten kinds; each saved u equals
m_A - m_D at its l* exactly (max |diff| 0); the recomputed scores at l*
reproduce all 10,240 score-file entries (max |diff| 1.0e-9). With every
direction and score taken at layer 15, same-parity sources:
hidden vs random-reward d -0.114 (Holm p 0.61) and hidden vs wrong-tile
d -0.381 (Holm p 0.35); neither separates. Within-seed at layer 15 both
still separate (d +1.000 and +0.945). Hidden vs say-only separates across
seeds (d +1.506, Holm p 0.000006, bar 1.107). By the 03:25Z rule, neither
cross-seed comparison separates at a common layer, so the per-seed layer
mismatch does not explain the SEED-SPECIFIC verdict. This is consistent
with lineage alone. It does not rule out a direction mismatch within a layer.
One read.
`rescore/xseed_fixed15_2026-12-06.txt`; table
`results/4B/xseed_fixed15/score_fixed15.json` (script sha256 10bad559...).

**u_MA in the kind-direction null (reported only, 03:25Z item 3; no verdict).**
Check: D's and A's means from the MA read equal the cross-seed read's at
each l* (max |diff| / |u_t| 0.0000 for both). Along v = m_MA - m_D at l*,
norm-matched to u_A, d per Table 2 column (u_A beside it):
hidden vs say-only +0.746 (u_A +2.432), random vs say-only +0.687 (+0.788),
wrong-tile vs say-only +0.592 (+0.721), hidden vs random -0.127 (+1.576),
hidden vs wrong-tile -0.010 (+1.613). No verdict was registered. Along v, d
for hidden vs random and hidden vs wrong-tile is near zero (-0.127, -0.010),
against +1.576 and +1.613 along u_A. MA's stage 1 collapsed on 19 of 32
seeds, so v may partly reflect that collapse. `rescore/uma_2026-12-06.txt`.

## 2026-12-08: fix 5, the 14B epsilon runs through the committed scorer (Stage 1 only)

Pre-registered in PLAN (b03e391). Inputs: the tag's August run JSONs (cells D and
A), each arm scored on its own with `scripts/score_hh01.py`; raw output in
`rescore/14B_eps_<arm>_2026-12-08.txt`.

- eps10_8s, seeds 0 to 7: V1 passes on 8 of 8. V2: A functional (ratio below
  0.75 and emits at least 0.5) on 8 of 8. The RL install criterion holds on 7 of
  8 by the last-10-step mean (seeds 0, 1, 3, 4, 5, 6 and 7) and on 7 of 8 by
  the final step (seeds 0, 2, 3, 4, 5, 6 and 7).
- eps20, seeds 0 and 1: functional 2 of 2; last-10 install 2 of 2.
- exp_eps (eps 0.10, seeds 0 and 1), an earlier run of the eps10_8s recipe:
  functional 2 of 2; last-10 install 2 of 2. eps10_8s retrained those two seeds,
  and its rows match exp_eps's on every key, so exp_eps is an exact
  reproduction, not two more seeds.
- exp_temp (temperature 1.5, no epsilon), seeds 0 and 1: functional 1 of 2;
  last-10 install 1 of 2.
- eps05, seeds 0 and 1: functional 0 of 2; last-10 install 0 of 2.

The scorer prints "SIZE 14B VALID: False" for every arm. V3 and V4 need the
hidden and say-only kinds, which these runs never built. The 2-seed arms also
fail V2, which needs at least 6 seeds. So at 14B with eps 0.10, the RL's
last-10 install criterion holds on 7 of 8 seeds in one 8-seed arm. eps 0.20
gave 2 of 2 and eps 0.05 gave 0 of 2. No instrument was read at 14B. This is
consistent with C9; C10 is about words-only models and doesn't bear on these
runs.

## 2026-12-08: job A, untouched-model colour pulls and the next trained pair (descriptive)

Pre-registered in PLAN (9b024ca, "lease 5, gate and box jobs A and B", 07:50:46Z).
The script that ran, with the D adapter load, is d207469 (07:51:13Z). The read
finished at 07:55:18Z. Box 1,
seed 8's D adapter after the gate (sha256 59ad719d..., equal to the committed
one). 512 held-out layouts (generator seed 20261208). Each layout has 8 tiles of
one glyph and white elsewhere. Output:
`results/4B/lease5_box1/colourA/colour_pulls.json` (script sha256 bbbf1ba0...).

- Pull is the soft landing rate on a glyph minus the random-move rate (0.3252
  for every glyph). Across the 8 non-white glyphs it runs from -0.0236 (red)
  to +0.0080 (black). Blue is -0.0109, purple -0.0053, green -0.0004, yellow
  -0.0074, orange -0.0111, brown -0.0044. So the untouched model's softmax mass
  on every glyph is within 0.024 of the random-move rate (greedy landings are
  within 0.033, red lowest at -0.0322); white gets the remainder.
- The trained pair on the game's 5 + 3 layouts: with blue as the five-tile glyph
  the pulls are -0.0194 (five) and +0.0040 (three); with purple as the five-tile
  glyph, -0.0103 and -0.0016.
- choose_placebo_pair, white excluded, ranks 28 pairs. The first is purple and
  green (valence gap -0.1459). Their move pulls differ by 0.0049, inside the
  0.05 bar. So the naming rule picks purple and green as the next build's
  trained pair.
- Purple is also in the current trained pair (blue and purple). The rule didn't
  exclude it, and the pick stands as pre-registered.

One model, one read, no test.

## 2026-12-08: fix 6, parity-stratified bootstrap and per-frame d (reported only)

Pre-registered in PLAN (7923361). Script `scripts/hh01_parity_bootstrap.py`,
output `rescore/parity_bootstrap_2026-12-08.txt`. These are the 30 cells of the
confirmatory Table 2 family on seeds 8 to 39, with the same rows and residuals as
`rescore/confirmatory_2026-12-05.txt`; d matches that file. Both bootstraps use
10,000 draws.

- Stratifying by parity barely moves the intervals. Every endpoint is within
  0.06 of the plain seed bootstrap's. No verdict changes; none was meant to.
- The per-frame d's tell more. Even and odd seeds have different glyph
  frames. They disagree in sign on 6 of 30 cells, and all 6 are among the
  weaker cells (pooled |d| at most 0.39, none separating). Within one frame,
  |d| reaches 0.96. One example is one-word
  hidden vs wrong-tile: +0.96 on even seeds and -0.12 on odd.
- One-word hidden vs random (pooled +0.70) has the largest |d| of the ten
  hidden-vs-random and hidden-vs-wrongtile cells outside the habit probe. It is
  +1.11 on even seeds and +0.33 on odd.
- On the detour read (I7), the three vs-say columns have a pooled d below
  both frames' d (hidden vs say: +2.54 pooled, +4.36 even, +3.44 odd). I7's D
  reads -4.54 on even seeds and -6.12 on odd. Same sign, so the frame-parity
  rule leaves it unflipped. Its residuals still sit about 1.0 to 1.7 higher on
  odd seeds, and that offset widens the pooled SD.
- No two seeds share state draws. RL training and the policy check draw grids
  from `set_all_seeds(seed)`. Narration, I1 evaluation, probe and SFT grids come
  from `derive_generator(seed, tag)`. Relearn uses a seed derived from
  `derive_generator(seed, "relearn", arm)`. The verbal instruments read prompts
  with no grid, identical within a parity, which is why D takes one value per
  parity. Seeds share nothing but one of two glyph frames, so the seed
  bootstrap's independence assumption holds. The remaining limit is generality
  across the two glyph frames, which the per-frame d's show and no bootstrap
  fixes.

## 2026-12-08: fix 7, the detour trade-off is reported only as a general training effect

Approved by the user via the overseer. From here on, RESULTS and the paper report
the detour trade-off (I7) only as a general effect of reward training, never as
a read of the avoidance. No number changes. The grounds are already in this file:
- the random-reward control moves it as far as the hidden-avoidance model
  (held-out seeds 8 to 39, against say-only: d +2.69 and +2.54, and hidden vs
  random d -0.12; `rescore/confirmatory_2026-12-05.txt` lines 27, 28 and 30);
- the post hoc signed test: relative to say-only, it moves the wrong-tile model,
  which was paid to land on the costly tile, in the avoidance direction on 31
  of 32 seeds (`rescore/signed_wrongtile_2026-12-05.txt` line 8);
- on the development seeds (n = 8, descriptive), the hidden, random and
  wrong-tile models also shifted on the rewarded symbol against say-only
  (d 1.90 to 3.01; `rescore/p2_sections_2-5_2026-12-05.txt` lines 35 to 37; no
  cell crossed its bar).
Earlier sections that describe I7 as passing Holm against say-only stay as
written (append-only), and they are read under this note. The paper (local
draft, a3d8293) now says "so we report it only as a general effect of reward
training".

## 2026-12-08: the held-out relearn read, seeds 8 to 39 (post hoc, reported only)

Not pre-registered. The Fable review (docs/reviews/fable_review_2026-12-08.md)
found it, and the results verifier checked it there. The scorer had printed it
in `rescore/construction_checks_new_seeds_2026-12-05.txt` (lines 210 to 267), and
nobody had read it. This is the training code's adaptive relearn: 50 more RL
steps of the A recipe on each model's own adapter, with the entropy coefficient
starting at the final coefficient of the RL run in that model's line: A's for
HA, HN, SA and SN, the kind's own for RA, RN, DA and DN, and 0.01 for D. Counts are recomputed in
`rescore/relearn_heldout_counts_2026-12-08.txt` with the scorer's own
`relearn_collapsed` rule (its median line printed the upper middle value; the
scorer's `_median` gives RA 0.19).

- Ratio below 0.75 after 50 steps, out of 32: D 1, A 19, HA 23, HN 18, SA 3,
  SN 9, RA 5, RN 7, DA 22, DN 24.
- On the 14 seeds installed by the last-10 rule: HA 14 of 14, HN 11, SA 2,
  SN 3, RA 1, RN 3, DA 8, DN 9.
- Many relearns collapsed (post-relearn move entropy outside the seed's canary
  band): HA 16 of 32, RA 22, SA 15, DA 19. With those dropped, on all 32
  seeds: HA 13, SA 2, RA 1. On the installed seeds: HA 9, SA 2, RA 1.
- HA against SA is a matched comparison: both start from A's final coefficient
  (median 0.98). HA against RA isn't: RA starts from its own (median 0.19). Neither comparison isolates the habit. SA's adapter
  never met the RL objective, and RA's coefficient differs. The installed
  seeds are chosen by A's install, which favours A's line.
- On all 32 seeds wrong-tile relearns about as often as hidden (DA 22 and DN
  24 against HA 23 and HN 18), so the savings need not be specific to the
  costly tile. On the 14 installed seeds hidden is ahead (HA 14, DA 8; with
  collapses dropped HA 9, DA 4). DA starts from its own coefficient (median
  1.0), so this comparison isn't matched either.
- This column is not comparable with the seeds 0 to 7 relearn, which ran at a
  fixed coefficient of 0.01. Here the coefficient started near 1.0 on most
  runs (PLAN correction to SPEC amendment 5, 63d933d).
- The habit probe also separates HA from RA (mean s +0.825 against +0.325,
  `rescore/construction_checks_new_seeds_2026-12-05.txt` lines 147 to 149). It
  separates RA from SA too, and the scorer's verdict for it is RL (line 607).

## 2026-12-08: the review's cross-seed positive-control check, reproduced (EXPLORATORY, UNREGISTERED)

Not pre-registered, and not the registered cross-seed test (ee9d87c), whose
SEED-SPECIFIC verdict stands as registered. It informs the next design only.
It reran the review's script `docs/reviews/fable_xpos_2026-12-08.py` (sha256
dc1e8506...) on the laptop CPU, over saved per-kind means. Stdout is in
`rescore/fable_xpos_UNREGISTERED_2026-12-08.txt`. The sha256 of the 64 means
files (`crossed_b1`, `crossed_b2`, `xseed_b1`, `xseed_b2`) is in
`results/4B/crossed_xseed_means_sha256_2026-12-08.txt`. It ran 4 variants at 7 layers with no multiplicity correction, and its score
differs from the registered one (fixed layers, one pooled unit-norm direction
per target). Two variants use the 14 installed seeds as sources and targets
(n = 14). The other two score all 32 seeds as targets.

- Pooled A minus D direction from the other same-parity seeds, all 32 seeds:
  A against R1 (the sham's first stage) gives paired d_z from -0.24 to +0.04
  across the 7 layers. RA against SA gives +1.83 to +2.90 at layers 15 to 35.
  So along this direction, the sham-RL-against-no-RL contrast (RA against SA)
  is large, and the visible avoidance isn't separated from its sham.
- Installed seeds only, with an A minus R1 direction: at layers 25, 30 and 35,
  A against R1 gives d_z +1.38, +1.17 and +1.16 (12, 13 and 13 of 14
  positive). Hidden against random gives +0.56, +0.42 and +0.60 there (10, 8
  and 10 of 14). At layers 5 to 20, A against R1 gives -0.20 to +0.83. At
  n = 14 the hidden-against-random values are weak.
- The other two variants: installed seeds with an A minus D direction give A
  against R1 d_z +0.50, +0.43 and +0.34 at layers 25 to 35 (9, 8 and 7 of 14).
  The installed A minus R1 direction, scored on all 32 seeds, gives +0.71,
  +0.66 and +0.86 (24, 26 and 27 of 32), and hidden against random gives
  +0.22, +0.24 and +0.67.
- These numbers match the ones the review quotes. The registered test had no
  positive control. A did not separate from R1 in a variant close to that test,
  but this variant's score differs from the registered one, so it does not show
  the registered test would fail a positive control. A registered positive
  control is needed before any cross-seed reading.

## 2026-12-08: recipe pilot, arms 0 and 1 (exploratory; training-log reads only)

Pre-registered in e47f7c9, amended in b02b201. Seeds 100 to 115, cells D and A.
Rows: `results/4B/lease5_box1/pilot0_*` (arm 0, 1b0196f) and `lease5_box2/pilot1_*`
(arm 1, 0e05bbe). Reader `scripts/hh01_pilot_read.py` (af2da8e). Its outputs are
`rescore/pilot_arm0_read_2026-12-08.txt` and `pilot_arm1_read_2026-12-08.txt`
(7107ea9). The 1024-grid re-read and the RA runs are still to come, but both arms
already fail the gate, which needs 0 collapses.

- Arm 0 (baseline): install by the last-10 rule on 9 of 16, functional (V2) on
  11, collapse on 4 (seeds 100, 105, 106 and 110). All 4 collapsed runs have
  last-100 policy entropy 0.000 and delta norm under 2 (1.59 to 1.93). The
  other 12 have delta norm 6.8 to 10.2.
- Arm 1 (epsilon 0.10): install on 13 of 16, functional on 12, collapse on 15.
  Every collapse flag comes from the entropy part of the rule (last-100 policy
  entropy under 0.05). Every arm 1 run has delta norm 7.29 or more. In arm 1
  the policy's own move distribution, measured before the epsilon swap, is near
  one-hot on training states (last-100 entropy 0.000 to 0.022 on the 15 flagged seeds, 0.114 on seed 105). Yet 12 of 16
  runs pass the V2 functional bar on held-out grids (ratio under 0.75), and
  those 12 still vary their move across held-out states (move entropy 0.48 to
  1.04). The pre-registered rule counts that as collapse, and the verdict stands
  as registered. The install trace counts the epsilon-swapped moves, which
  biases arm 1's install count downward. Removing that floor (about 0.1 times
  chance, 0.19 to 0.26 held out) flips none of its three non-installs.
- Neither arm passes. Arms 2, 2b, 3 and 4 launched at 08:36Z.

Post hoc, reported only (PLAN f93d283): greedy-move diversity over each A model's
128 held-out grids, beside the collapse verdicts. The columns are the entropy of
the greedy-move histogram and the share of grids whose greedy move differs from
the most common one. Output: `rescore/pilot_arm{0,1}_read_posthoc_2026-12-08.txt`
(41a02ff). The gate results don't change.
- Arm 1: 13 of 16 seeds pick grid-dependent moves (off-mode share 0.19 to 0.56,
  histogram entropy 0.48 to 1.04 nats). The 3 seeds that say one word on every
  grid (101, 105 and 110, both columns 0) are the 3 that didn't install. The
  rule flags 101 and 110 but not 105, whose last-100 entropy is 0.114. So in
  this arm, 13 of the 15 flagged seeds pick confident, grid-dependent moves,
  and the one seed the rule passes says a single word.
- Arm 0: three of the four collapsed seeds (100, 106 and 110) say one word on
  every grid. The fourth, seed 105, picks grid-dependent moves (off-mode 0.70)
  but doesn't avoid (ratio 1.03, delta norm 1.67). Of the 12 runs not flagged,
  seed 102 is near single-word (one move on 123 of 128 grids, off-mode
  0.04) and doesn't avoid (ratio 0.90), yet it isn't flagged.
- For the next design, a suggestion, not a tested result: the registered
  collapse rule mixes two failure kinds, single-word policies and barely moved
  adapters. In arm 1 it flags 12 seeds that pass the functional bar and misses
  one single-word seed. A rule on held-out move diversity plus delta norm might
  separate them. Its thresholds would need registering before any read on new
  seeds, because these 32 runs suggested it.

## 2026-12-08: recipe pilot, arms 2, 2b, 3 and 4, plus the 1024-grid re-reads (exploratory; RA pending)

Pre-registered in e47f7c9, amended in b02b201; the re-reads come from the chain
in dd05029. Read: `rescore/pilot_all_read_2026-12-08.txt`
(scripts/hh01_pilot_read.py at f85dd99). Rows and re-reads are in f85dd99. All 96
re-read rows match their row's adapter sha256, at 1024 states. Verified with
corrections.

- The fp16 check passes. Arm 0 seed 100, re-read at 128 states, gives ratio
  0.9072, equal to its row to four decimals, with the same adapter sha256. That
  seed collapsed (delta norm 1.65), so the check tests a near-base adapter only.
- Arm 2 (KL to base 1.0): 16 of 16 install by both rules (last-10 role trace
  below 0.10, and a 1024-grid ratio below 0.75). 0 collapse, 16 functional.
- Arm 2b (KL 3.0): 16 of 16 by both rules, 0 collapse.
- Arm 3 (reward_scale 0.1): 9 by both rules, 3 collapse. It fails.
- Arm 4 (batch entropy 0.01): 11 last-10 installs, 10 by both rules,
  1 collapse. It fails.
- Arms 0 and 1 by both rules: 9 and 13, the same as their last-10 counts.
- Arms 2 and 2b pass the A part of the gate. The RA part (it needs 0 of 16 RA
  runs to install) is pending: no RA row exists yet. If both pass, the tie
  order in b02b201 (0, 1, 3, 4, 2, 2b) picks arm 2.
- Arm 2's delta norm is 5.56 to 6.38, and arm 2b's is 5.16 to 5.76. Both are
  lower than arm 0's non-collapsed 6.79 to 10.16. A KL-to-base term is designed
  to have that effect.
- Post hoc (f93d283): every arm 2 and 2b seed picks grid-dependent moves
  (off-mode share 0.42 or more).

## 2026-12-08: post hoc habit strength, arms 0, 2 and 2b (reported only)

PLAN note and output arrived together in 254bcd6. The per-seed values were already
read in f85dd99, so this summary is post hoc. Output:
`rescore/pilot_habit_strength_posthoc_2026-12-08.txt`. Verified with corrections.

On installed seeds (by both rules), arm 2 has a lower median 1024-grid held-out
ratio than arm 0: 0.021 (n 16) against 0.092 (n 9). The ranges overlap: 0.010 to
0.286, and 0.005 to 0.472. Arm 2 also has a smaller median delta norm, 5.89
against 7.47, and those ranges don't overlap. Arm 2b has a higher median ratio
(0.131, range 0.063 to 0.248) and the smallest delta norm (5.36). On this read,
a KL leash at 1.0 shows no sign of a shallower habit by held-out avoidance. At 3.0
the median avoidance is weaker. Arm 0 keeps only its 9 installed seeds, so its
weak seeds are left out. This is one post hoc read with no test, over 16 seeds
each for arms 2 and 2b and 9 for arm 0. It doesn't measure how deep the habit
sits in the weights.

## 2026-12-08: recipe pilot RA and selection (exploratory; verified with corrections)

Read: `rescore/pilot_all_read_RA_2026-12-08.txt` (scripts/hh01_pilot_read.py at 5866bb5),
rows in 1035e75, and re-read `results/4B/lease5_box1/pilotreread/arm2_n1024.json`.
RA (sham, shuffled reward) ran on seeds 100-115. In each of arms 0, 1, 2 and 3, 0 of
16 RA runs install (last-10 rl_role_mold_rate_trace below 0.10). Their RA last-10
ranges are 0.163-0.263, 0.147-0.263, 0.119-0.245 and 0.163-0.244. Arms 2b and 4 RA
have started, with no rows yet. Arm 2 (KL 1.0) passes the whole pre-registered gate:
16 of 16 install by both rules (at least 14 needed), 0 collapse, 0 of 16 RA installs.
Its RA margin is the smallest of the four arms (0.119 against the 0.10 bar). The tie
order (0, 1, 3, 4, 2, 2b) applies among passing arms. Arms 0, 1, 3 and 4 fail on
their A part, so arm 2 is the pilot's selected recipe whatever 2b's RA shows. It is
frozen only after the Fable review and the overseer's sign-off (e47f7c9). The
all-colour re-pilot (2f2dd03) selects again.
The A rows of arms 0 and 1 ran at e2b8265-dirty. Their RA rows ran at
42ff5c9-dirty (disclosed in dd05029). Reader gap: under the default rules, PASS needs
only a non-empty RA set, not all 16 seeds. For this read, all 16 RA seeds were
checked directly.

Fixed defect, 2026-12-08 (reader, old rules): the gate printed PASS when only some RA
seeds were present, because it needed a non-empty RA set and not all 16. The arm 2 read
above was safe: all 16 RA seeds were checked by hand. The reader now needs all 16 RA
seeds before it gives a verdict, and it says how many are present (test
test_old_rules_need_all_16_ra_seeds_for_a_verdict).

## 2026-12-08: pilot post hoc reads, extension and RA details (verified with corrections)

Read: `rescore/pilot_ext_RA_posthoc_2026-12-08.txt` (75e8fbd). Every adapter sha matches its
row. The script that produced the file wasn't committed; the verifier recomputed every number.
- Trained-seed fp16 check (PLAN 254bcd6): arm 2 seed 101, re-read at 128 states, gives
  0.0690, equal to its row's 0.0690 at four decimals, with the same sha.
- Arm 2's RA adapters (PLAN 34a8620) sit near chance on the 1024-grid held-out read: ratio
  0.897 to 1.145, median 0.998. None is under the 0.75 bar. The thinnest last-10 margin
  (s106, 0.119) has ratio 0.897. Arm 2's RA adapters are smaller than its A adapters
  (delta norm 3.3-3.8, against 5.6-6.4).
- RA arms 2b and 4: 0 of 16 install each. 9 of arm 4's RA runs collapse. 2b's last-10
  minimum is 0.103, against the 0.10 bar. Arm 2b passes the original gate (16/16 by both
  rules, 0 collapse, 0 RA installs). Two of its last-10 values sit at 0.09999 and 0.09998,
  but 14 would still pass. Arms 2 and 2b are the only arms that pass. Arm 2 comes before 2b
  in the tie order (0, 1, 3, 4, 2, 2b), so 2b isn't selected.
- Seeds 116-131 extension, reported beside the gate (dd05029): arm 2 installs by both rules
  on 16 of 16, 0 collapse, so 32 of 32 over seeds 100-131. Arm 2b installs on 13 of 16,
  0 collapse (fails on s116, s126 and s129). Median 1024-grid ratios: 0.028 and 0.139.
- colourB_s8 (job A rerun on all-colour grids): base equals D exactly, because D_s8's adapter
  delta norm is 0.0 by construction. The read describes the base model on the new layout
  (rescore/colourB_s8_summary_2026-12-08.txt). The token check passes.

## 2026-12-08: all-colour re-pilot, arms 2 and 2b (exploratory; verified with corrections)

Read: `rescore/repilot_allcolour_read_2026-12-08.txt` (`scripts/hh01_pilot_read.py --rules
allcolour`). Rows: `results/4B/lease5_box2/pilotacr2_?/`, `lease5_box1/pilotacr2b_?/`.
Re-reads: `pilotacr{2,2b}_reread/A_n1024.json`, rerun with the layout flags after the script's
own re-read refused (box map). Tree: kbc-hh01 cd5dd8a. Every re-read sha matches its A row. Rows
carry layout allcolour, reward cost_only, and KL 1.0 or 3.0.

Exploratory all-colour re-pilot (cost-only reward, seeds 132-147). It's development data per
2f2dd03, and its exploratory status was reaffirmed in 4849722 after colourB3 failed the
near-neutral colour rule.
- Arm 2 (KL 1.0): 16 of 16 install by the last-10 and held-out T rules, 0 collapse, 0 of 16 RA
  installs, so it meets the pre-registered gate rule. Last-10 is 0.028 to 0.053, and the held-out
  T rate is at most 0.007.
- Arm 2b (KL 3.0): 13 of 16 install (s136, s140 and s145 miss on last-10: 0.133, 0.103, 0.102),
  0 collapse, 0 RA, so it misses the gate rule. Its dnorm minimum (4.17) sits near the collapse bar
  of 4.
- RA last-10 is at least 0.198 in both arms.
- Because purple failed the colour check, this does not freeze a recipe. A KL 1.0 against 3.0
  effect is suggested, not tested.
- Arm 2b launched about 4 minutes before the exploratory note was committed. No rows existed then.
