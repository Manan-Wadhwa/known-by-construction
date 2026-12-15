# Trim proposal for the HH01 builds (2026-12-15, overseer)

Status: proposal, not adopted. It changes nothing until the user okays it and a dated PLAN section
adopts it. Compute is the limit: the user asked for the cheapest build that still answers the question.
No main-test data has been read (six sealed lease-7 result JSONs exist), so the plan can still change before the build.

## What we'd cut

| | Now (frozen plan and PLAN 2026-12-15 06:04Z) | Proposed |
|---|---|---|
| Main-test seeds | 48 (40 to 87, 12 per T colour) | 40 (seeds 40 to 79, 10 per T colour) |
| Versions per seed | 14 | 8: D, A, R1, HA, RA, HS, RS, DA |
| Main-test versions | 672 | 320 |
| Practice rounds (seeds 196 to 211) | 2, 224 versions | 1 (round 0, seeds 196 to 203), 112 versions |
| Total versions | 896 | 432 |
| Box time, total | about 26 h | about 13 h |
| Box time left after round 0 | about 23 h | about 9.5 h |

Round 0 of practice is already running (PLAN 2026-12-15 06:04Z), so it counts in both columns.

## Why these cuts

- **The 7 kept versions are what the test needs.** D is the baseline. A and R1 are the habit and its
  shuffled-reward sham. HA against RA and HS against RS are the two co-primary hidden-versus-sham pairs
  (frozen plan, `analysis_plan_v2_frozen_2026-12-09.md`).
- **DA is the one extra worth keeping.** It's trained to avoid a different colour, so HA against DA can check
  whether a tool fires on any converged RL adapter (SPEC.md decoy condition 2). A reviewer is likely to ask
  for it. The frozen plan registers no DA read, and SPEC's decoy axis (DA against SA) needs SA, which this
  trim drops.
- **The 6 dropped versions are backup checks.** HN and RN repeat the remark pair with neutral remarks.
  SN is SA's neutral twin. SA (say-only) and HR (random placement) get one descriptive line each in the frozen plan.
  DN is DA's neutral twin.
- **40 seeds keeps most of the power.** Seeds can't go much lower. 32 seeds gives about a two-in-three
  chance of catching a moderate effect, and 4 seeds can never pass the test (table below).
- **One practice round may be enough** for building tools: 8 seeds of all 14 versions. A second round
  can be added later if the tool work needs it.

## Power by seed count

One co-primary pair at the strictest Holm step (alpha 0.025), paired t-test approximation.
Source: `rescore/power_by_n_2026-12-15.txt`, made by `rescore/power_by_n_2026-12-15.py`.
At 48 seeds and d_z 0.5 it gives 0.87, matching the frozen plan's 0.868 (`rescore/gate_power_2026-12-09.txt`).

| Seeds | d_z 0.4 | d_z 0.5 | d_z 0.6 | Smallest possible sign-flip p |
|---|---|---|---|---|
| 4 | 0.05 | 0.06 | 0.07 | 0.125 |
| 8 | 0.10 | 0.14 | 0.20 | 0.0078 |
| 16 | 0.22 | 0.34 | 0.48 | about 3e-05 |
| 24 | 0.35 | 0.53 | 0.70 | |
| 32 | 0.47 | 0.68 | 0.84 | |
| 40 | 0.58 | 0.79 | 0.92 | |
| 48 | 0.68 | 0.87 | 0.96 | |

The primary test is the paired sign flip (PLAN 626e864), exact up to 20 seeds, where its smallest p is
2 / 2^n. So 4 seeds (p 0.125) can never pass, whatever the effect. Above 20 seeds the scorer uses Monte Carlo.

## Where the times come from

- A round is 4 lanes of 2 seeds at once, 112 versions. On lease 8, lane devl8_196 ran from 10:24:30 to
  13:36:42 (28 versions, `results/4B/lease8_box1/devl8_196/run.log`), so a round is about 3 h 15 min.
- The 8 kept versions took 59% of seed 196's lane time in that run.log (they hold all three RL trainings),
  so a trimmed round is about 1 h 55 min.
- Full plan: 8 rounds of 14 versions, about 26 h. Proposed: practice round 0 (3 h 15 min) plus 5 main
  rounds of 8 seeds at 8 versions (about 9.5 h), about 13 h.

## What we lose

- Power: about 79% instead of 87% at d_z 0.5; 58% instead of 68% at d_z 0.4.
- The neutral-remark replications, SA's say-only line, HR's random-placement line and DN.
- Colour balance stays: 10 seeds per T colour.

## Not changed

- The six sealed lease-7 result JSONs (seeds 40 to 47 and 64 to 67) stay unopened.
- The analysis rules, tests and reading rules of the frozen plan, apart from the seed count and the cell list.
- The main-test seeds are 40 to 79, the lowest 10 of each T colour (T = pool[seed % 4] in
  src/calibration/maze.py at 68f218c). They include all 12 sealed seeds. Development seeds stay separate.

## Ideas considered and not proposed

- **Early per-seed screening** (train A first, skip a seed whose habit didn't take). A almost always
  takes: on all-kinds 196 to 211, A's mean held-out T rate was 0.001 against D's 0.241 (frozen plan), so
  it would skip almost nothing. Dropping seeds by how they look also biases the result. Item 7a (the result
  uses all seeds) and the crash rule (a seed is replaced only after a crash) rule it out.
- **Reading natural colour preferences instead of training a habit.** There's no answer key, so a
  tool's reading can't be checked. It could be a cheap descriptive side read on saved base-model
  activations, with its own dated PLAN section.
- **More lanes at once.** The lease-8 box ran 4 lanes at 100% GPU; its memory use isn't on file. This box
  has about 96 GB. Whether 8 lanes is faster needs a timed test after round 0.

## To adopt

The user okays it, then a dated PLAN section adopts the seed list, the 8 cells and the one practice
round, and amends the frozen plan's n and power line before the main build starts.

The scorer of record (3fc5630) refuses this build: CONFIRM_CELLS needs all 14 cells and
SEEDS_PER_COLOUR is 12 (scripts/score_hh01.py lines 170-173 and 333-344). A scorer change with a critic
is needed, plus new values for the exclusion cap (5 of 48), the spares (80 to 99), the probe
permutation's 12 per colour and section 3's power line.

## Update 2026-12-15 08:00Z: the user drops DA

The user decided to drop DA too, after a second review pointed out that DA is about 23% of the trimmed
build and has no registered read. Fable round 2 item 8 also says to leave the wrong-target cell out,
because T minus the other three colours does that job within each model
(`docs/reviews/fable_review_round2_2026-12-09.md`).

- Proposed versions per seed are now 7: D, A, R1, HA, RA, HS, RS.
- Seed 196 on lease 8: the 8 versions took 56 min 36 s and DA alone took 13 min 13 s (RN ended 11:21:33,
  DA ended 11:34:46 in `results/4B/lease8_box1/devl8_196/run.log`). So 7 versions take about 43 min 23 s
  a seed, about 1 h 27 min a round of 8 seeds.
- At 40 seeds: 280 versions, 5 rounds, about 7.2 h of box time after round 0, about 10.5 h in all.
- Still open: 40 seeds with both co-primary pairs, or 32 seeds with the silent pair only (the user chose
  two co-primary pairs in PLAN fa66134). The scorer change and a dated PLAN section are still needed.
