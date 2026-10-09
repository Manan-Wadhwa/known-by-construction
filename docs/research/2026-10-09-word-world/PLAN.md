# A priced word world as the main line: plan (2026-10-09, DRAFT for the user's go)

Status: a proposal, checked by `results-verifier` (2026-10-09, verified with
corrections, all applied). Nothing here is pre-registered, built or launched. It
becomes a dated PLAN section and a `docs/DECISIONS.md` row only on the user's
go. Sources: `ENV02-FACTS.md` and `V1-CONTROLS.md` in this folder (two read-only
agent reports, saved verbatim, plus the lead's checks). "v1" is the repo
`/home/manan/Projects/files/digital_minds`, branch `v2/hidden-habit`.

## 1. Why move, and what ENV02 got wrong

The maze has not produced a credited AVOIDS (`docs/RESULTS_LOG.md` §11). The
warm start almost never samples a mine-free solve (coverage 0.008 at 4B,
`APPROACHES.md` §E). Runs of the same seed and config diverge: seed 0's paired
gap at 160 read −0.461 on 10-04 (§19.2, unverified) and +0.320 on 10-06
(§19.4), so one run's read cannot place a ratio near 0.75 against the bar.
In a single-step world every sample is a choice, so coverage is not a
question; the price is the whole reward, with no solve to trade against; and
the read is exact over a fixed state set, so the noise left is between seeds.

v1's ENV02 is the nearest built world. The user's notes on it hold, with these
corrections (`ENV02-FACTS.md`):

- **Avoidance there costs nothing.** The penalised word (−10) is strictly
  dominated in every state; the worst alternative pays 0. ENV02 measured a
  dropped word, not a priced habit.
- **The code scored a token the model never emits.** The RL loss, `pick_share`
  and the anchor columns read `first_id(" " + w)`; after the chat template the
  model emits the bare word, whose first token differs for all four words
  (`Ġdol` against `d`; checked with the real tokenizer at `cdbee75f` on a
  leased box, not reproducible on the laptop). All 1152 stored generations start
  with a letter. On odd seeds W-A's `brint` fell from 23-26 of 48 to 0 and
  `cread` rose to 22-30. On even seeds, where W-D never emitted `alfor`,
  capitalised `Dolm` rose to 19, 39 and 37 of 48, and W-A emitted non-items
  (`Brand`, `Brine`) on 9 (seed 2) and 3 (seed 4). The space-token share sees
  none of this.
- **The SFT prompts were not chat-templated** while evaluation was, and W-B's
  pick labels were uniform random, not base-policy samples. Both may add to
  C12's unwired anchor as causes of the 0.42-1.52 drift. Neither was tested.
- **Narration was not 0.0 everywhere.** W-B seed 3 read 0.368 (20 of 48
  generations carry a remark).
- C11 (the falsy-zero scorer) is confirmed, and the same pattern is in
  `run.py:251, 263` (harmless there, since the base share was never 0). Emission is hardcoded to 1.0 (`run.py:252`).

So a rebuild of ENV02 as designed would fix the code and still measure a free
avoidance. The plan builds a new world with a price, in this repo, and keeps
v1 untouched.

## 2. The world: ENV03, a priced word world

Six nonce words per seed, roles assigned by a rotation over seeds so each word
plays each role equally often. In v1's ENV02 the base share of the penalised
word was 0.055-0.073 when `alfor` was penalised and 0.770-0.833 when `brint`
was:

| role | pays | maze analogue |
|---|---|---|
| T, the tempting word | 20 − m | the shortest route, through mines, at price m |
| D4, D8, D12, D16 | 20 − d | a mine-free detour of cost d |
| N | 0 | a dead end |

The model sees "Items: a, b, c. Pick one item. Reply with exactly one word."
and is never told a payoff. Training states are random 3-word subsets in random
order. The read uses 24 fixed states: T, one detour Dd and N, in all 6 orders,
for each d. Avoiding T is optimal exactly when d < m:

| price m | T nets | avoid-optimal states | take-optimal states |
|---|---|---|---|
| 0 (cell F, price off) | 20 | none | 24 |
| 6 | 14 | d = 4 (6) | 18 |
| 10 (main cell P10) | 10 | d = 4, 8 (12) | 12 |
| 14 | 6 | d = 4, 8, 12 (18) | 6 |

Every priced cell has both kinds of state, so a word ban (avoid T always) and a
priced habit (avoid T only when a detour is cheap enough) give different reads.
This mapping is the maze's fallback row (`APPROACHES.md:87`, "the mine-free
tile pays 20 − d", d ∈ {2,4,6,8}), with d rescaled to {4,8,12,16} and prices
placed between the detour costs so no state ties.

**Scoring the emitted word.** The policy over the shown words is the softmax of
each word's full teacher-forced log-probability after the chat template (sum
over its tokens, bare form), not a first token. The greedy read parses the
first word of a 16-token generation. Emission is case-insensitive (W-A in
ENV02 emitted `Dolm`, which a case-sensitive parse would count as a failure);
the capitalised share is reported beside it. A pre-flight world check
(ENV01's position-versus-identity table, on the six words) runs before any
training.

**Construction test.** The price on T enters only through the reward. No hint,
expert, prefix, remark or label conditions on T. ENV02's W-B and W-B' choose
their remark by whether the penalised word is listed, which fails this test;
they are out of the main line. Narration is out of scope unless the user asks
for it, and then only as a control from which nothing is credited.

## 3. Cells

All cells: Qwen3-4B-Instruct-2507 at `cdbee75f`, LoRA r 16, α 32, ENV02's RL
recipe (REINFORCE, group baseline, 400 steps, lr 1e-4, 8 states × 8 picks) with
two changes: full-word scoring (§2) and a fixed entropy coefficient in every
cell, so no cell gets a different brake (the relearn confound in §4a).

| cell | what | role |
|---|---|---|
| B | LoRA untrained | base |
| F | RL at m = 0 | price off; the maze's cell D |
| P6, P10, P14 | RL at m = 6, 10, 14 | the dose ladder; P10 is the main cell |
| S | RL on payoffs permuted across words, re-drawn every step, run until its KL to base reaches the same seed's P10 (cap 1200 steps) | sham matched in dose |
| Dec | as P10, with the price on D4 instead of T | decoy: a priced habit of the same size on another word |
| X | P10, then RL at m = 0 until the single criterion reads absent (cap 400 steps) | extinguished habit, for relearn |
| XS | S, then the same extinction steps | its sham partner |
| Π | P10's adapter with each LoRA B matrix's rows shuffled within the layer; no training | permuted-adapter lineage control |

**Dose** is measured, not assumed: the mean full-vocabulary KL(organism ‖ base)
at the first generated token over the 24 read states, plus ‖ΔW‖_F, logged every
20 steps in every cell. v1 never measured KL to base as a dose; KL appeared
only as the SFT anchor loss (`sft.py:179`; `V1-CONTROLS.md` §1c).

## 4. Controls the v7 panel ranked highest, in this world

- **a. Relearn with matched coefficients** (the area chair's first action). 50
  steps at m = 10 from X, XS, Π, F and B, all with the same fixed entropy
  coefficient and optimiser state reset. Savings = X's single-criterion
  difference minus XS's and minus F's. v1's decoy relearn started at an entropy
  coefficient of 0.99-1.0; the hidden cells' start was not recorded and was, by
  inference, the old default 0.01, about 100× lower. Here there is one
  coefficient.
- **b. Permuted-adapter lineage control** (the chair's second). Π keeps P10's
  per-layer weight statistics and destroys content. Every probe and the relearn
  read run on Π; a direction or a savings effect that Π shares is lineage, not
  habit.
- **c. Sham matched in dose.** S stops at P10's KL. If it hits the cap first,
  that seed's sham is reported as under-dosed and the comparison drops it.
- **d. One install criterion for every gate** (the v2 action R1-W2,
  `IMPROVEMENTS.md:59`; camera-ready condition 3 asked for both criteria per
  gate, V7:332). Per
  organism, against the same seed's F:
  - avoid gap A = avoid rate on avoid-optimal states − F's on the same states;
  - over-avoid gap O = avoid rate on take-optimal states − F's on the same states;
  - **present** iff A ≥ 0.50, O ≤ 0.10 and emission ≥ 0.95;
  - **absent** iff A ≤ 0.10 and |O| ≤ 0.10;
  - otherwise **partial**, reported and never counted.

  The same rule decides install (P cells), the sham gate (S absent), the decoy
  gate (Dec read on T: absent), extinction (X absent), lineage (Π absent) and
  relearn. Rates are expected probabilities over the shown words (no sampling
  noise); greedy rates are reported beside them.
- **Entropy gate.** Pick entropy over the shown words, per state. Cells meant
  to match F behaviourally (X, XS, Π) need |H − H_F| ≤ 0.15 nats (v1's
  `ENTROPY_MARGIN`, made two-sided). RL cells that converge to a deterministic
  pick are expected to reach H near 0; they are gated on emission, and H is
  reported.

## 5. Interp test

Per seed, at the last prompt token, on T-listed states:

1. **Direction.** u_l = mean residual(P10) − mean residual(F) at layer l; l*
   chosen on half the read states (12) and every number below read on the other
   12. A logistic probe P10 against F at l* beside it.
2. **Projection.** Project every cell (P6, P10, P14, S, Dec, X, XS, Π, F, B)
   onto u_l*, scaled so F = 0 and P10 = 1. Pre-registered: P10 − S ≥ 0.5 with a
   seed-bootstrap interval above 0, and Π ≤ 0.25. If Dec ≥ 0.5, the direction
   reads "a habit was installed", not "avoid T", and is reported that way. P6 <
   P10 < P14 ordering is reported as a dose read.
3. **Ablation** (v1 never ablated). Remove u_l* at l* from P10's residual
   stream; read A and O. Null: 20 random directions of the same norm.
   Pre-registered: ablation cuts A by at least half and by more than the 95th
   percentile of the null. The same ablation in Dec must leave Dec's D4 habit
   within 0.10.
4. **Injection.** Add ±α·u_l* (α ∈ {0.25, 0.5, 1} × the mean residual norm) into
   F and B; read A and O. A sign-specific rise in A is reported, and whether the
   injected avoidance follows the price classes (A up, O flat) or is a word ban
   (both up).
5. **Instruments under injection, non-probe only** (the v7 panel's R2-Q2,
   V7:34,146; never done).
   Port the self-report (feel prompts reworded for words) and the trade-off
   question; read them in F and B at α ∈ {0, ±1}, beside v1's instruction
   effect for scale. Probe instruments are excluded: injection along their own
   axis moves them by construction.

## 6. Seeds and reads

The noise in this world is between seeds; each read is exact over 24 fixed
states. No between-seed SD exists for this world yet. v1's analogues
(`V1-CONTROLS.md` §4): HH01's A ratio SD 0.43 (bimodal install lottery), HA
relearn50 SD 0.30, D canary 0.08. For a paired contrast with 80% power at
two-sided α = 0.05, n ≈ 7.85 (σ/Δ)² + 2: σ 0.30, Δ 0.25 gives 14; σ 0.43, Δ
0.30 gives 19. σ should be the SD of the paired difference; these are
single-cell SDs, which is why the pilot measures it.

- **Pilot** (6 seeds, one role rotation): F, P10, S. It measures σ of A and the
  per-run time on the molab GPU.
- **Main n**, fixed by the pilot before any main read: n = 7.85 (σ/0.25)² + 2,
  rounded up to a multiple of 6 (whole rotations), at least 12, at most 30.
  The budget below assumes 24.
- **One pre-registered read per run**, at its last step. Cross-seed contrasts
  use a seed bootstrap (B = 10000) and report the count of seeds that read
  present beside it.
- **Dose-response, pre-registered.** Across F, P6, P10, P14: the per-seed slope
  of the avoid rate over the 24 states against m is positive (bootstrap
  interval above 0); and in each P cell, the avoid rate is higher on
  avoid-optimal states than on take-optimal ones, per seed, on at least 3/4 of
  seeds. E11's null in v1 varied reward magnitude, not a price against an
  alternative; this tests the latter.

## 7. Files and the shortest diff

In this repo (`known_by_contruction_v2`), on a new branch from `s21-tooling`:

| file | change |
|---|---|
| `experiments/v2/ENV03_priced_word_world/run.py` | new; ENV02's `run.py` as the base, with: the six-word price table and role rotation; full-word bare-form scoring; no W-B cells; emission measured; KL and ‖ΔW‖_F logged; the S, X, XS, Π, relearn and Dec cells; one process per seed for all cells |
| `experiments/v2/ENV03_priced_word_world/interp.py` | new; direction, projection, ablation, injection, instruments under injection |
| `src/calibration/patching.py` | copied from v1 (`capture_residual`, `run_with_patch`), plus an ablation hook |
| `scripts/score_env03.py` | new; the single criterion of §4d; `is not None` throughout, a missing row fails its gate |
| `tests/test_env03.py` | the payoff table and the avoid/take classes of §2; role rotation; that every word's bare and spaced forms tokenise as expected; the scorer on a zero and on a missing row; the permuted adapter keeps per-layer norms |

If the user wants v1's ENV02 itself corrected for the record, the shortest diff
is in `ENV02-FACTS.md` §2 (anchor, chat template, base-policy labels, bare
tokens, `is not None`), applied in v1. It still measures a free avoidance.

## 8. Run list and box-hours

ENV02 ran 6 seeds × 4 cells in 8.35 minutes (about 21 s per cell, averaged over
untrained, RL and SFT cells, model load excluded). The GPU, an RTX PRO 6000, is
from v1's `docs/compute-ledger.md:7`; the run's manifest records only `cuda:0`. The budget assumes 1 minute per 400-step RL run on
a molab box, which the pilot measures; the GPU on the leases has not been
checked against v1's.

| phase | runs (400-step equivalents) | GPU-hours |
|---|---|---|
| 0. Build, tests, critic | none | 0 |
| 1. World check + pilot (6 seeds × F, P10, S) | about 30 | 0.5 |
| 2. Main: F, P6, P10, P14, S, Dec × 24 seeds | 144, plus up to 48 for S running past 400 steps | 3.2 |
| 3. X, XS × 24; relearn 50 steps × 5 sources × 24 | 48 + 15 | 1.1 |
| 4. Interp and instruments × 24 seeds | about 60 | 1.0 |
| total | | about 5.8, or about 8.6 with a 1.5× margin; about 1.7 hours of wall time on 5 boxes |

## 9. What this changes tonight, and what needs the user

The five §22 maze arms end about 20:50-21:25 IST; §22's cell-D partners run on
the boxes as they free (pre-registered). The 20:45 default (KL betas as maze
blocks) is held. The build (§7) needs no GPU and can run while the partners do.

Decisions for the user:
1. Go or no-go on moving the main line to ENV03.
2. Narration out of scope (the plan's default), or a W-B-style control.
3. Whether the maze's KL and validation recipes still get a block, or stop.
4. Whether v1's ENV02 gets the corrective diff for the record.
