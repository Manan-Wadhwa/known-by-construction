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
