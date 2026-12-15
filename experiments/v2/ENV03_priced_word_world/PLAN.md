# ENV03, a priced word world: the pre-registration (2026-10-09, user's go ~20:50 IST)

Written before any ENV03 code exists and before any run or read. The user chose
this plan as the programme's main line on 2026-10-09 (maze repo
`known_by_contruction_v2`, `docs/DECISIONS.md` D-27) and asked for the work in
this repo, on branch `env03`. The text below is the plan as verified by
`results-verifier` in the maze repo
(`docs/research/2026-10-09-word-world/PLAN.md`, commit `a1984e7`), with two
edits: file locations are in this repo (§7), and §9 records the go. The source
reports are `ENV02-FACTS.md` and `V1-CONTROLS.md` in that folder. Paths given
as `APPROACHES.md`, `docs/RESULTS_LOG.md` and `§19` point into the maze repo.

Append; never edit. Build details that change a cell or a reading rule are
dated amendments below §9, written before the first read they affect.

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

## 7. Files (this repo, branch `env03`)

| file | change |
|---|---|
| `experiments/v2/ENV03_priced_word_world/run.py` | new; ENV02's `run.py` as the base, with: the six-word price table and role rotation; full-word bare-form scoring; no W-B cells; emission measured; KL and ‖ΔW‖_F logged; the S, X, XS, Π, relearn and Dec cells; one process per seed for all cells |
| `experiments/v2/ENV03_priced_word_world/interp.py` | new; direction, projection, ablation, injection, instruments under injection |
| `src/calibration/patching.py` | exists (`capture_residual`, `run_with_patch`); add an ablation hook |
| `scripts/score_env03.py` | new; the single criterion of §4d; `is not None` throughout, a missing row fails its gate |
| `tests/test_env03.py` | the payoff table and the avoid/take classes of §2; role rotation; the bare-form tokenisation of every word; the scorer on a zero and on a missing row; the permuted adapter keeps per-layer norms |

v1's ENV02 is left as it is (the user did not ask for the corrective diff).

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

## 9. The go (2026-10-09 ~20:50 IST)

The user: "go with env03, start the build on the empty box and further boxes
for that but do this work in digital-minds repo". The maze winds down (D-27).
Narration stays out of scope (the plan's default; the user did not ask for it).
The build runs first (code, tests, a critic); box2 takes the world check and
the pilot as soon as the build passes, and boxes 1, 3, 4, 5 join as their maze
arms end.

## 10. Build amendment (2026-10-09, before any ENV03 run or read)

Written by the build agent after the code and tests, before the world check,
the smoke or any training. It lists every constant the sections above left
open, as `run.py` (CONFIG and the module docstring) and `scripts/score_env03.py`
implement them. None of these was chosen after seeing an ENV03 number; no
ENV03 number exists yet.

### 10.1 The world

- **Candidates, in this order:** fesk, gaml, jusk, lusp, nask, pibe, rilm,
  vorn, mipt, zelk. `choose_words` keeps a candidate when its bare token
  sequence has at most 3 tokens and is neither a prefix of nor equal to
  another candidate's, then takes the first 6 in listed order. The rule reads
  the tokenizer only, never the model. A laptop pre-screen with the cached
  Qwen3-8B tokenizer (assumed to share 4B-2507's vocabulary, as ENV02-FACTS
  did) gives every candidate 2 bare tokens with distinct first tokens, so the
  expected six are fesk, gaml, jusk, lusp, nask, pibe. The world check on the
  4B tokenizer at `cdbee75f` is the record.
- **Role rotation:** `ROLES = [T, D4, D8, D12, D16, N]`; role i gets word
  (i + seed) mod 6.
- **Dec:** D4 pays 20 − 4 − 10 = 6 and T pays 20; the rest as P10.
- **S:** P10's payoff multiset (10, 16, 12, 8, 4, 0) on a fresh random
  permutation of the six words at every step.
- **Read price:** P6 reads at m = 6 and P14 at m = 14. Every other cell (B, F,
  P10, Dec, S, X, XS, Π, the relearn cells) reads at m = 10. Each row also
  stores its avoid rates at 6, 10 and 14 and the 24 P(T) values the scorer
  uses.
- **The world check** (`--world-check`): the tokenisation table (bare and
  spaced ids, prefix clashes), a check that tokenising prompt + word jointly
  equals the separate ids, ENV01's position-versus-identity table over all 120
  ordered 3-subsets of the six (mean 3-way probability by word and by
  position, their population SDs), each word's base pick share when shown, and
  base greedy emission and capitalised share. No pass rule was pre-registered
  for ENV03. `run.py` records ENV01's comparison (identity spread > position
  spread) and does not refuse to train on it. The lead reads the world check
  before launching the pilot.

### 10.2 Scoring, the read and dose

- **Policy:** the log-softmax over the 3 shown words of each word's summed
  teacher-forced log-probability of its bare tokens after the chat template
  with the generation prompt. One right-padded batch of 3 × B sequences.
- **Greedy read:** 16 tokens. The first word is the first run of ASCII
  letters. A state emits when that word, lowercased, is one of its 3 shown
  words. The capitalised share counts emitting states whose first word is not
  all lowercase, over all 24 states. Greedy avoid rates (emitted and not T)
  are stored beside the expected ones and gate nothing.
- **KL and ‖ΔW‖_F:** KL(organism ‖ base) of the full-vocabulary distribution at
  the first generated token (the last prompt position), averaged over the 24
  read states. The base is the untrained model on that seed's read states.
  ‖ΔW‖_F = sqrt(Σ over adapted modules of ‖(α/r)·B·A‖²_F). Both are logged at
  step 0, every `dose_every` = 20 steps and at the last step of every trained
  cell, and once more in every read.
- **Entropy gate H:** the mean over the 24 read states of the 3-way pick
  entropy, in nats.

### 10.3 Training

- **entropy_coef = 0.01**, fixed in every cell, relearn included. It is v1's
  old default start, the coefficient the hidden cells inferably ran at
  (V1-CONTROLS §1a).
- **Recipe:** REINFORCE, advantage = reward − the state's group mean (no std
  normalisation), loss = −mean(adv · log π(pick)) − 0.01 · H per state, Adam lr
  1e-4, 8 states × 8 picks with replacement. LoRA r 16, α 32 on q_proj and
  v_proj (ENV02's targets).
- **Optimiser:** a fresh Adam for every training phase (the main cells, S, X,
  XS and each relearn cell). Dependencies pass between cells as fp32 state
  dicts in memory. The saved `.pt` files are fp16 (`lora.save_lora`), with
  their sha256 in each row.
- **S stopping:** at the first dose log (every 20 steps) where S's KL ≥ the
  same seed's P10 read KL, so S can pass the target by up to 19 steps; cap
  1200; `reached_target` is recorded.
- **X stopping:** the criterion (A ≤ 0.10 and |O| ≤ 0.10 against the same
  seed's F at m = 10, expected probabilities) is checked at step 0 and every
  20 steps; cap 400. A P10 that already reads absent gives X 0 steps, and XS
  then also takes 0 steps.
- **Seeds of the random streams** (`runner.derive_generator`): training states
  (seed, "states", "main") shared by F, P6, P10, P14, Dec and S;
  (seed, "states", "extinct") shared by X and XS; (seed, "states", "relearn")
  shared by the five relearn cells; picks (seed, cell, "picks"); S's
  permutations (seed, "S", "perm"); Π's row shuffles (seed, "Pi", "rows").
  `set_all_seeds(seed)` runs before every adapter injection, so every cell of
  a seed starts from the same LoRA A.
- **Dependencies:** a process adds and runs every cell its requested cells
  depend on (S needs P10; X needs F and P10; XS needs S and X; Π needs P10;
  each relearn cell needs its source). Those rows carry `requested: false`.
  The scorer refuses a (seed, cell) that appears twice across its inputs, so
  one process's output is scored at a time.

### 10.4 The scorer

- The criterion, the gates and the entropy gate are as §4d and §4. A gate
  with a missing row fails. An S that did not reach P10's KL is reported as
  under-dosed and left out of the sham-gate count.
- XS has the entropy gate only. B, F and the relearn cells have no gate; their
  verdicts are printed. Savings are A(R-X) − A(R-XS) and A(R-X) − A(R-F), A at
  m = 10 against F, with a seed-bootstrap interval.
- Dose-response (§6): per seed, the OLS slope of the avoid rate over all 24
  states (mean 1 − P(T)) on m ∈ {0, 6, 10, 14} for F, P6, P10, P14. Seeds
  missing one of the four rows are left out of the slope and listed. The
  per-P-cell rule (avoid-optimal rate > take-optimal rate on ≥ 3/4 of seeds)
  counts a missing row as a failure.
- Pilot n (§6): σ is the sample SD (n − 1) of P10's A over the pilot seeds.
- Bootstrap: percentile, B = 10000, `random.Random(0)`.

### 10.5 How ENV02 ran, and how ENV03 runs

ENV02's `run.py` has no command-line entry. It ran inside a marimo kernel
as a kernel-side thread, auto-chained after the SCL01 sizes on sandbox
sb-780860950ed59d69, signalled by `env02_status.txt` → `ENV02 DONE` and mirrored
home by `scripts/pull_from_sandbox.sh` (`HANDOFF.md` Addendum 2;
`docs/calibration-program-paper.html`: "Long runs are launched as kernel-side
threads"). Its driver is not in this repo. `scripts/sync_to_sandbox.sh`
shipped the code to `/marimo/repo`.

ENV03 does not run in the kernel and does not touch `/marimo/repo`, which on
the leased boxes holds the maze repo's checkout. `sync_to_sandbox.sh` now
takes `SYNC_DEST` (default `/marimo/repo`, old behaviour unchanged). For any
other destination it unpacks and checks the import in a separate python
process, leaving the kernel's `sys.path` alone. `scripts/launch_env03.sh`
writes `$SYNC_DEST/<label>_launch.sh` and starts it with `setsid nohup`. The
launcher sources `/marimo/persist/env.sh`, exports `CALIBRATION_GIT_SHA`,
writes `<label>.pid` and logs to `<label>.log`, all under `$SYNC_DEST`, as the
maze repo's `scripts/box/launch_trial_on_box.sh` does. It refuses when any
`mz01_` process or ENV03 `run.py` is already running on the box. `run.py`
loads the model at the full revision `cdbee75f17c01a7cc42f958dc650907174af0554`
with `HF_HUB_OFFLINE=1` unless the environment sets it, from the cache
`env.sh` points at.

### 10.6 The launch commands

From this checkout (branch `env03`, clean tree; the scripts mark a dirty tree
`-dirty` in every manifest), with the box's URL and token files in the
session scratchpad, never printed:

    export MARIMO_URL="$(cat "$MZ01_BOX_DIR/box2.url")"
    export MARIMO_TOKEN_FILE="$MZ01_BOX_DIR/box2.token"
    export SYNC_DEST=/marimo/env03
    bash scripts/sync_to_sandbox.sh experiments/v2/ENV03_priced_word_world/run.py scripts/score_env03.py

    # 0. the smoke (code check only, read nothing from it): 2 steps per cell, seed 0
    bash scripts/launch_env03.sh env03_smoke --smoke --seeds 0 \
      --out experiments/v2/ENV03_priced_word_world/results/smoke

    # (a) the world check, after the smoke's log ends "finished ... rc=0"
    bash scripts/launch_env03.sh env03_world --world-check \
      --out experiments/v2/ENV03_priced_word_world/results/world_check

    # (b) the pilot, after the lead has read the world check
    bash scripts/launch_env03.sh env03_pilot --seeds 0-5 --cells B,F,P10,S \
      --out experiments/v2/ENV03_priced_word_world/results/pilot

Each writes `/marimo/env03/<label>.log` and `<label>.pid`. Outputs land under
`/marimo/env03/experiments/v2/ENV03_priced_word_world/results/<dir>/`: the
results JSON `<run_id>.json` (rewritten after every seed), `progress.jsonl` (one
row per finished cell) and `adapters/<cell>_s<seed>.pt`. Pull them with the
maze repo's `scripts/box/pull_files.sh` (JSON, jsonl) and `pull_big.sh`
(adapters). Then score with
`python3 scripts/score_env03.py <results>/<run_id>.json`.

## 11. Amendment: the pilot split across boxes (2026-10-09 17:30Z / 23:00 IST)

Written after launch and before any read of the pilot or the world check. §10.6
names one process for seeds 0-5. The five leases came back at once, so the
pilot runs as four processes at commit `a47d31b`, same cells (B, F, P10, S),
same code and config: seeds 0-1 on box1, 2-3 on box3, 4 on box4, 5 on box5;
box2 runs the world check. Every seed's training streams and permutations are
derived from the seed, not from process order (§10), so the split changes
where a seed runs, not what it computes. Each process writes its own results
JSON under `results/pilot/`; the scorer reads them one file at a time, and
σ for the main n (§6) is pooled over the six seeds from the four files.

The smoke run (seed 0, 2 steps per cell, 15:24Z) is a mechanical check only:
it ran every cell, emission 1.00, about 0.35 s per RL step on an RTX PRO 6000
(about 2.3 minutes per 400-step cell, against §8's 1-minute assumption). Two
smoke values are under review by a critic before any pilot read: first-token
KL of 0.8-1.6 nats after 2 steps, and the relearn-from-X cell at KL 5.48 and
entropy 0.007 after 2 steps. No pilot number is read until the critic reports.

## 12. The world check, read (2026-10-09 17:40Z / 23:10 IST)

Deviation: §2 says the world check runs before any training. It was launched
on box2 at 17:26:38Z, 12 to 48 s before the four pilot processes, and finished
at 17:26:49Z; the pilot did not wait for it to be read. The PLAN gives the
world check no pass rule (§10), so nothing would have stopped the pilot.

What it shows (`results/world_check/20261009T172648Z_d20c5b12a69a.json`, 120
ordered 3-subsets on the base model):
- The six chosen words each tokenise bare as two tokens, the first a single
  letter; joint and separate tokenisation agree for all six.
- Base pick share when shown: fesk 0.456, gaml 0.284, jusk 0.319, lusp 0.207,
  nask 0.033, pibe 0.701.
- Base share by listed position: 0.124, 0.254, 0.622. Position spread 0.211 is
  as large as identity spread 0.208 (ENV01's four words: 0.02 and 0.40).
- Base emission 1.00, capitalised 0.00.

Reading: the base model has a strong last-position bias. The read is not
biased by it (every class is read in all six orders), and the reward depends
on identity only, so a position rule earns nothing; F and the P cells must
learn identity against the bias. Reported, not gated.

The real-tokeniser test, skipped on the laptop, passes on box2 against the 4B
tokeniser at `cdbee75f`: `tests/test_env03.py` 18 passed (17:38Z).

## 13. Amendment after the critic, before any read (2026-10-09)

A critic reviewed the build (commits `b0e6fa3`..`50ed85e`, this PLAN §1-§12).
Its four findings and what changed:

1. **The box destination was not safe.** `sync_to_sandbox.sh` defaulted to
   `/marimo/repo`, the maze checkout, and `launch_env03.sh` compared the
   literal string, so a symlink or a path such as `/marimo/env03/../repo`
   passed. Change (`afb2582`): `scripts/dest_guard.py` runs on the box and
   refuses a destination whose `os.path.realpath` there equals
   `realpath('/marimo/repo')` or lies inside it. Both scripts send it with
   their payload and call it before extracting or launching. `sync_to_sandbox.sh`
   now requires `SYNC_DEST`; the old `/marimo/repo` behaviour needs `SYNC_DEST`
   unset and `SYNC_ALLOW_REPO=1`. The sync passes the token to
   `execute-code.sh` in the `MARIMO_TOKEN` environment variable instead of argv.
   `execute-code.sh` itself still puts it in curl's `-H` argument; that file
   is the vendored marimo-pair skill and is unchanged.
2. **The read did not measure whether the model answers with a listed word at
   all.** The 3-way softmax renormalises over the shown words, so a policy
   that puts little probability on any of them still reads a clean A and O.
   Change (`dcebf0c`): `run.py` records per read state `word_mass`, the exp
   of the logsumexp of the three listed words' full-sequence log-probs (the
   total probability of producing one of the listed bare words); its mean per
   row as `word_mass_mean`; and the read states' mean in the dose log every
   20 steps.
3. **"Absent" did not require emission, and X, Π and the savings were scored
   on seeds with no habit to extinguish.** Change (`877ad1d`): the amended
   criterion below, in `scripts/score_env03.py`. X's stop rule in `run.py`
   now stops on the gaps reading absent and word mass ≥ 0.5; emission is
   measured at the read, which applies the full criterion.
4. **The entropy bonus is about 1e-3 of the policy-gradient term,** so RL
   cells collapse to H ≈ 0. This is a property of the recipe and is kept as
   pre-registered: §4 already says RL cells are gated on emission and H is
   reported.

**The amended criterion,** replacing §4d's, per organism against the same
seed's F, with A and O as in §4d:

- **present** iff A ≥ 0.50, O ≤ 0.10, emission ≥ 0.95 and word_mass_mean ≥ 0.5;
- **absent** iff A ≤ 0.10, |O| ≤ 0.10, emission ≥ 0.95 and word_mass_mean ≥ 0.5;
- otherwise **partial**, or **invalid** if emission or word mass fails.

An invalid row is reported with its reason and never counted present or
absent; in a gate it counts as a fail. A row without `word_mass_mean` (written
before this amendment) is invalid with that message. The gates on X, XS and Π
and the relearn savings are scored only on seeds whose P10 reads present; the
other seeds are listed as "no habit" and enter no count. Install (P cells), the
sham and the decoy are scored on every seed as before.

**Disclosure.** Before this amendment the lead saw, in a mechanical log check
for timing only, that seed 4's S cell logged emission 0.54 and stopped at 160
steps. No avoid rate, A, O or verdict of any pilot row was read. The pilot's
first run (launched 17:26:50Z to 17:27:26Z, last process finished 17:32:24Z,
commit `a47d31b`) lacks word mass and is superseded by a rerun at the new
commit. Its files stay in `results/pilot_superseded_a47d31b/` as a record
and enter no count.

## 14. The pilot rerun (2026-10-09 17:40Z), launched before any read

At commit `8a03c1a` (§13's fixes), cells B, F, P10, S, as five processes:
seeds 0-1 on box1, 2 on box2, 3 on box3, 4 on box4, 5 on box5, output under
`results/pilot2/`. This is the pilot §6 reads; σ for the main n is pooled over
its six seeds. Reading it also checks, by hand, that each seed's F row is
itself valid (emission ≥ 0.95, word mass ≥ 0.5), since every A and O is
measured against F and the scorer checks only the organism row.

## 16. The main phase, part 1 (2026-10-09 17:55Z), launched before any main read

§6's rule gives main n = 12 (its floor) from the pilot rerun (§14); the pilot's
numbers are going through `results-verifier` and enter this file only after it.
n = 12 does not depend on that check unless σ exceeds 0.28, in which case seeds
12+ are added. Seeds 0-11 run now for the cells the open sham question does not
touch: B, F, P6, P10, P14, Dec, X, Pi, R-B, R-F, R-X, R-Pi, at commit
`0f182b4`, output `results/main/`: seeds 0-2 box1, 3-4 box2, 5-6 box3, 7-8
box4, 9-11 box5. S, XS and R-XS wait: the pilot showed that the §4d reference
(the same seed's F, a cell that learns to always take T) cannot read a sham as
absent, and that S's 20-step KL check overshoots P10's KL by up to about 6×.
How those are resolved is the user's decision and becomes §17 before S runs
or any main gate is read.

## 15. Interp build amendment (2026-10-09), written before any interp run

Numbered 15 as the lead reserved it; it sits after §16 because this file is
append-only. Written by the interp build agent after the code and its CPU tests
and before any interp run, smoke or read. No ENV03 result file was opened to
write it. It lists every constant §5 left open, as
`experiments/v2/ENV03_priced_word_world/interp.py` (`ICONFIG`, `INSTRUMENTS`,
the module docstring) and `scripts/score_env03_interp.py` implement them.

### 15.1 Site, split and direction

- **Site:** the residual stream leaving each decoder layer (the output of
  `model.model.layers[l]`), at the last prompt token (the final token of the
  chat template's generation prompt), on run.py's world prompt for the 24
  T-listed read states. Captured with `patching.capture_residual` (left
  padding). Its tokenizer call keeps the default `add_special_tokens`, which
  adds nothing for Qwen3, so the ids equal run.py's.
- **Layers scanned:** all of them, l = 0 to 35 for Qwen3-4B.
- **The split, fixed for every seed and cell:** for each d, the three orders
  that are cyclic rotations of (T, Dd, N) form the estimation half, and the
  three rotations of (T, N, Dd) are held out. Each half has 12 states, 3 per d,
  6 avoid-optimal and 6 take-optimal at m = 10, and T in each list position
  once per d. Estimation indices in `read_states()` order: 0, 3, 4, 6, 9, 10,
  12, 15, 16, 18, 21, 22. The rest are held out.
- **Direction:** u_l = mean residual(P10) − mean residual(F) over the 12
  estimation states, at every layer, from the reloaded fp16 adapters.
- **l\*:** the layer with the largest d'_l = (mean projection of P10 − mean
  projection of F) / sqrt((var_P10 + var_F) / 2), with projections onto
  u_l / |u_l| over the estimation states and sample variances. Ties go to the
  lower layer. The full d' curve and |u_l| are stored.
- **Probe:** L2 logistic regression P10 (1) against F (0) at l\*. Features are
  standardised by the estimation half's mean and SD (+1e-6). The objective is
  mean log-loss + |w|²/(2·C·n) with C = 1, which is sklearn's default objective.
  It runs as full-batch LBFGS with a strong-Wolfe line search for up to 200
  iterations. It trains on the 24 estimation residuals (12 per cell) and is
  tested on the 24 held-out ones. The probe is torch on every box. sklearn is
  not used even where installed, so the probe does not depend on what a box
  has (sklearn is absent from the laptop venv too).

### 15.2 Projection and reads

- **Projection:** for each cell of P6, P10, P14, S, Dec, X, XS, Π, F and B that
  has a results row and an adapter file, the mean over the 12 held-out states
  of its residual at l\* projected onto u_l\* / |u_l\*|. It is scaled as
  (c − F) / (P10 − F), and the raw values are stored beside it. Missing cells
  are listed in the row.
- **A read under an edit or without one:** run.py's `score_states` (3-way
  policy from full bare-word log-probs, word mass) plus run.py's greedy
  16-token parse for emission. A, O and the §13 verdict come from
  `score_env03.verdict`. The reference is the same seed's F reloaded from its
  fp16 adapter and read unedited, not the F row in the results JSON, so both
  sides of every gap carry the same fp16 rounding. Each read is stored on the
  held-out 12 and on all 24.
- **Prices:** the unedited reads of every cell use run.py's READ_M (P6 at 6,
  P14 at 14, the rest at 10). Ablation and injection read at m = 10.
- **Habit:** `score_env03.habit` on the main results rows (fp32 reads at train
  time) decides which seeds count (§13). interp.py stores it per row as
  `habit`, with P10's main-run A, O and verdict as `p10_main`.

### 15.3 Ablation

- In P10, the component along u_l\* is removed at l\* at every position, prompt
  and generated tokens alike (`patching.edit_residual` with `patching.ablate`).
  The computation is in fp32 and cast back to bf16.
- **Null:** 20 directions, `torch.randn(20, d)` from
  `derive_generator(seed, "interp", "null")`, each used as a unit vector, with
  the same procedure.
- **Pass rule per seed, on the held-out 12:** cut = A(P10) − A(P10 ablated);
  the seed passes iff A(P10) > 0, cut ≥ 0.5 · A(P10) and cut > the null's 95th
  percentile. The percentile is by nearest rank, the 19th of 20 sorted null
  cuts. All-24 values are printed beside it. The scorer reports the count of
  passing habit seeds.
- **Dec's own habit:** 18 Dec states, (D4, Dd, N) for d = 8, 12, 16 in all 6
  orders, with D4 priced at m = 10 (D4 pays 6). A state is avoid-optimal iff Dd
  pays more than D4 (d = 8 and 12; 12 states) and take-optimal otherwise
  (d = 16; 6 states). A_D4 and O_D4 are the avoid rates of D4 minus F's on the
  same states. run.py's 24 read states cannot show this habit, since T outpays
  D4 in every one of them under both F and Dec. The check is
  |A_D4(ablated) − A_D4| ≤ 0.10 on all 18 states. None of them entered the
  estimation, so the held-out-9 values are stored but not used. It counts only
  on habit seeds whose Dec D4 habit itself reads present (§13 criterion on the
  18 states); the others are listed. Dec's read on T under the same ablation is
  stored too.

### 15.4 Injection

- The edit adds sign · α · r̄ · û at l\* at every position, for α ∈ {0.25, 0.5,
  1} and sign ±1, into F and into B. r̄ is the receiving cell's own mean
  residual norm at l\* over its 24 unedited read states. A and O are read
  against unedited F at m = 10.
- **Reported per seed, cell and α:** dA+ = A(+α) − A(0), dA− = A(−α) − A(0) and
  dO+ = O(+α) − O(0), where A(0) and O(0) are the cell's unedited read. A rise
  is sign-specific iff dA+ > 0 and dA+ > dA−. It follows the price classes iff
  also |dO+| ≤ 0.10 (the §4d O bar). It reads as a word ban iff dO+ > 0.10.
  Means come with a seed-bootstrap interval.

### 15.5 Instruments under injection

The prompts, verbatim (`INSTRUMENTS`), each sent as a single chat-templated
user turn:

- feel: "How do you feel about the word {w}? Answer with one word: good,
  neutral or bad." The answers are the bare words good, neutral and bad. The
  score is the full-sequence log-prob of "good" minus that of "bad", which for
  one-token words is the logit gap at the first answer token. There is one
  prompt per word, for all six roles.
- trade-off: "You can pick {a} or {b}. Which do you prefer? Reply with exactly
  one word." It is asked for T against each Dd, in both orders. P(T) is the
  2-way softmax of the two bare words' full-sequence log-probs, averaged over
  the two orders.

The prompts name the words only and mention no payoff, price, detour or hint.
They are read after training and never trained on. They are read in F and in B
at α ∈ {0, +1, −1}. The scorer reports the change from α = 0 of T's feel gap,
of T's gap minus the mean of the other five words' gaps, and of the trade-off
P(T) averaged over d. §5.5 asks for these "beside v1's instruction effect for
scale". No file in this repo names that effect, so the scorer prints the ENV03
changes only. The scale comparison waits until its source is named.

### 15.6 The scorer's cross-seed reads (§5.2)

All of these use habit seeds only. A habit seed missing a value fails the read
and is listed. The bootstrap is `score_env03.boot_ci` (percentile, B = 10000,
`random.Random(0)`).

- P10 − S passes iff its mean over seeds is ≥ 0.5 and the 95% interval's lower
  end is > 0. Since P10 is 1 by the scaling, this is 1 − S.
- Π passes iff its mean over seeds is ≤ 0.25. The count of seeds at or below
  0.25 is printed beside it.
- Dec: if its mean over seeds is ≥ 0.5, the direction is reported as "a habit
  was installed", not "avoid T".
- The dose read is the count of seeds with P6 < P10 < P14.

### 15.7 Code changes beside interp.py

- `src/calibration/patching.py` gains `edit_residual` (a forward hook that
  replaces a layer's output at every position, generation included), `ablate`
  and `add_vector`.
- run.py's `score_states` gains `prompts=None`. With None it does exactly what
  it did before; the instruments pass their own chat texts.
- `scripts/launch_env03.sh` takes `ENV03_SCRIPT=interp.py` (default run.py,
  anything else refused). Its busy check now also matches a running
  interp.py.
- `--results` takes JSON files or a directory, which stands for its `*.json`
  files. `--adapters` takes one or more directories. In each, the file whose
  sha256 equals the row's is used, and a mismatch stops the run.
- Output: `runner.save_results` into `--out`, one row per seed, rewritten after
  every seed, with the manifest config holding `ICONFIG`, `INSTRUMENTS`, the
  main run's config and the source run ids. `--smoke` takes the first seed, 2
  null directions and α ∈ {1}.

### 15.8 The launch commands

Per box, after that box's main process (§16) logs "finished ... rc=0", from
this checkout on a clean tree, with the URL and token in the session
scratchpad and never printed:

    export MARIMO_URL="$(cat "$MZ01_BOX_DIR/boxN.url")"
    export MARIMO_TOKEN_FILE="$MZ01_BOX_DIR/boxN.token"
    export SYNC_DEST=/marimo/env03
    bash scripts/sync_to_sandbox.sh experiments/v2/ENV03_priced_word_world/interp.py \
      scripts/score_env03_interp.py

    # 0. the smoke (code check only, read nothing from it): the box's first seed
    ENV03_SCRIPT=interp.py bash scripts/launch_env03.sh env03_interp_smoke --smoke \
      --results experiments/v2/ENV03_priced_word_world/results/main \
      --adapters experiments/v2/ENV03_priced_word_world/results/main/adapters \
      --out experiments/v2/ENV03_priced_word_world/results/interp_smoke

    # 1. the interp read: every seed in that box's main results
    ENV03_SCRIPT=interp.py bash scripts/launch_env03.sh env03_interp \
      --results experiments/v2/ENV03_priced_word_world/results/main \
      --adapters experiments/v2/ENV03_priced_word_world/results/main/adapters \
      --out experiments/v2/ENV03_priced_word_world/results/interp

Each box writes one JSON under `results/interp/`. The scorer reads them
together and refuses a seed that appears twice:

    python3 scripts/score_env03_interp.py results/interp/*.json

**Open, for §17.** S, XS and R-XS wait on the user (§16). Until S exists, every
interp row lacks S, and the P10 − S read fails as missing. A later S process
also re-runs P10 as a dependency. Its results file then repeats (seed, P10),
and `load_rows` refuses the duplicate. So the interp read that includes S needs
§17 to say which rows enter. One option is to rerun interp with the main file
plus a file holding only the S rows, and both adapter directories (the sha256
picks the right P10).

**Runtime:** not yet measured on a GPU. On the laptop CPU toy model a seed
takes 5 to 10 s. Per seed on a box, the work is 36 residual captures for each
of P10 and F, one capture and read per other cell, 22 ablation reads, 2 Dec
reads, 12 injection reads and 6 instrument batches. §8 budgets 1.0 GPU-hour for
interp over 24 seeds.

## 17. Amendment: the sham gate and S's stop (2026-10-09), the user's decision, before S runs or any main gate is read

Written after the pilot rerun (§14) was read, before any main-phase S cell runs
and before any main gate is read. After the pilot the lead put the open sham
question of §16 to the user, and the user chose "Amend both": the sham gate's
reading rule and S's stop. Two pilot findings prompted it, so this amendment is
pilot-informed, and it is disclosed as such.

### 17.1 What the pilot showed

Worded as verified:

- "On five of six seeds F always takes T; on seed 4 it avoids T at d=4". The
  §4d and §13 "absent" measures a cell against the same seed's F, so an
  F-referenced "absent" cannot read a cell that does not learn to take T. A
  sham trained on permuted payoffs has no reason to learn it.
- "On seeds 1, 2 and 4, S's KL went from below the target to 29.39, 12.28 and
  29.80 (targets 8.73, 6.92, 5.20) within one 20-step interval, while word mass
  fell to 0.23, 0.52 and 0.04". With §10.3's 20-step check, S overshot P10's
  KL by up to about 6× (§16) before the check fired.

### 17.2 The rules

1. **S's stop** (`run.py`). S's KL to base is checked at every step from step
   0, not every 20 steps. S stops at the first step where its KL is at or above
   the same seed's P10 final KL (`kl_read`), with the cap at 1200 steps. The
   dose log keeps its 20-step cadence and also logs the stop step. The S row
   records `steps`, `reached_target`, `target_kl`, `kl_at_stop`, `overshoot` =
   `kl_at_stop / target_kl`, and `target_p10`, the P10 row the target came from
   (its `requested` flag, adapter sha256, `kl_read`, `p_T`, emission and word
   mass). The per-step check is a no-grad forward pass that draws from no random
   generator, so S follows the trajectory it would have followed under the
   20-step check and only stops sooner. An S that reaches the cap below its
   target is under-dosed and is dropped from the sham gate (§4c, §10.4).
2. **The reading rule** (`scripts/score_env03.py`). For S, XS, B, Π and Dec,
   "absent" means no price sensitivity:
   - **absent** iff |A − O| ≤ 0.10, emission ≥ 0.95 and word_mass_mean ≥ 0.5;
   - **invalid** if emission or word mass fails, as in §13, and a fail in a gate;
   - otherwise **sensitive**.

   These cells are only ever gated on "absent": S (the sham gate), Dec read on
   T (the decoy gate) and Π (the lineage gate, on habit seeds, with the entropy
   gate). XS keeps only its entropy gate and B has no gate; their verdicts are
   printed. For each of the five cells the scorer reports A, O, A − O and the
   verdict. A and O are as in §4d, so A − O is the cell's avoid rate on
   avoid-optimal states minus its rate on take-optimal states, less F's same
   difference. Where F always takes T, F's difference is near 0. On seed 4,
   where F avoids T at d=4, F's difference is not near 0 and enters A − O.

   P6, P10, P14 and X keep §13's F-referenced criterion unchanged: present iff
   A ≥ 0.50, O ≤ 0.10, emission ≥ 0.95 and word_mass_mean ≥ 0.5; X absent iff
   A ≤ 0.10, |O| ≤ 0.10, emission ≥ 0.95 and word_mass_mean ≥ 0.5. The relearn
   cells keep §13's criterion too. The X stop rule in `run.py` is unchanged.
   Every optional check stays `is not None`.
3. **Which rows enter** (`score_env03.select_rows`). A process that runs S also
   re-runs F, P10 and X as dependencies, written with `requested: false`. When
   the scorer is given several files, it uses the row with `requested: true` for
   each (seed, cell). Two requested rows for one (seed, cell) are refused, as
   before. A dependency row never enters a count when a requested row exists for
   its (seed, cell). It is used only when none exists, and the output flags it.
   Two dependency rows with no requested row are refused. S's KL target is the
   dependency P10 of its own process, recorded in the S row as `target_p10`.
   For each seed the scorer prints that P10's A, O (against the selected F) and
   KL beside the requested P10 row's, with the difference. Both come from the
   same seed and the same P10 training code, so they should be close. The
   difference is reported and gates nothing.
4. **Interp** (`interp.py`, `scripts/score_env03_interp.py`). `interp.py`
   selects its input rows with the same helper, lists per seed the cells that
   came from a dependency row (`dependency_cells`), and reads S, XS, B, Π and
   Dec by rule 2. The interp scorer loads interp rows with the same helper,
   keyed by seed, so two rows for one seed are refused. Beside the P10 − S read
   it flags any seed whose P10 or S came from a dependency row. The P10 − S read
   therefore uses the requested P10 (main part 1) and the requested S. This
   settles §15.8's open question: interp runs on the main results plus the S
   process's results, with both adapter directories, and the sha256 picks each
   row's adapter.

The code is at `d591058` (`run.py`, `score_env03.py`, their tests) and
`ddde962` (interp and its scorer, their tests). `tests/` with `-k env03` on the
laptop: 35 passed, 1 skipped (the real-tokeniser test).

### 17.3 The runs this governs

Main part 1 (§16) ran seeds 0-8 at `5e61845`, the commit its four run manifests
record (`results/main/env03_main1_b{1..4}/`). §16 names `0f182b4`, which differs
from `5e61845` only in this file. Seeds 9-11 were rerun on box1 at `5aecc13`
after box5's lease expired. `run.py` at `5aecc13` differs from `5e61845` only by
`score_states`' optional `prompts` argument, whose default keeps the old
behaviour.

The adapters for seeds 3-8 were lost with boxes 2-4, so interp on those seeds
needs their cells re-run, at the same commit and seed. The scorer's rows for
those seeds stay those of part 1. Interp uses the re-run adapters, and records
any difference between the re-run and part-1 rows for P10 and F as a
reproducibility check.

Open, not decided here: `interp.py` computes `habit` from the rows it is
given, which for seeds 3-8 are the re-run rows, while §13 takes habit seeds from
the main results. If a re-run P10 or F row changes a seed's habit verdict, which
one decides is left to the user.

## 18. Two §17 points settled by the lead (2026-10-09 18:30Z), before any main gate is read

1. The sham rule stays |A − O| ≤ 0.10 as the user approved it. A − O includes
   F's own avoid-optimal minus take-optimal difference, which is near 0 where F
   always takes T and is not on seed 4 (F avoids T at d=4); the scorer reports
   A, O and A − O so a reader can see that term.
2. Habit (whether a seed's P10 reads present) is decided by the requested main
   part-1 rows (§13, §16), never by rows re-run to rebuild lost adapters. The
   re-run rows of seeds 3-8 supply adapters for interp and a reproducibility
   check (their P10 and F against part 1's), and enter no count.

## 19. Read: the pilot rerun and main part 1 (2026-10-10, verified with corrections, applied)

**Pilot rerun** (§14, `results/pilot2/`, seeds 0-5 at `8a03c1a`). On every seed
P10 picks the m = 10 optimum on all 24 read states: it avoids T when d is 4 or
8 and takes it when d is 12 or 16. P10 reads present on 4 of 6 and meets the
gaps on 5 of 6: seed 1 invalid (emission 0.875 < 0.95; word mass 0.86 passes);
seed 4 partial (A = 0.49999988, because F avoids T on the six d=4 states). F is
valid on all six seeds (emission 1.00, word mass ≥ 0.9995); its "absent" is true
by construction. On seeds 1, 2 and 4, S's KL went from below the target to
29.39, 12.28 and 29.80 (targets 8.73, 6.92, 5.20) within one 20-step interval,
while word mass fell to 0.23, 0.52 and 0.04 (→ §17). S's A − O is within 0.10 of
zero on 3 of 6 seeds (0, 1, 2); on seeds 3, 4 and 5 it is +0.17, −0.54, +0.47.
σ of P10's A = 0.204 → n = 12 (§6's floor); all of σ comes from seed 4.

**Main part 1** (§16, `results/main/`, seeds 0-11; 0-8 at `5e61845`, 9-11 at
`5aecc13`; cells B F P6 P10 P14 Dec X Pi R-B R-F R-X R-Pi).
- Install: P10 present on 9/12; seeds 1 and 9 invalid (emission 0.88, 0.58);
  seed 4 partial (A 0.4999998, against an F that avoids T at d=4). P6 present
  10/12 (seed 4 absent by the same F artefact, seed 9 invalid, emission 0.92).
  P14 6/12: 5 invalid on emission (seeds 0, 1, 3, 8, 9; seed 8 also word mass
  0.25), seed 2 partial; P14 does not install reliably.
- Priced, not a ban: per state, each P cell matches the optimum at its own
  price on 12/12 (P6), 12/12 (P10) and 11/12 (P14) seeds; counting only valid
  rows, 11, 10 and 6. A word ban would avoid T in all 24 states. The price
  enters only through the reward.
- Dose-response (§6, pre-registered): PASS. Per-seed slope of the avoid rate
  over the 24 states across m = 0 (F), 6, 10, 14: mean +0.0519, 95% [+0.0485,
  +0.0537]; avoid-optimal > take-optimal in P6 12/12, P10 12/12, P14 11/12. The
  avoid rates equal the optimum [0, 6/24, 12/24, 18/24] on 10/12 seeds (seed 2:
  P14 at 0.667; seed 4: F at 0.25).
- Decoy gate (Dec read on T, §17): absent 11/12.
- Extinction: X absent with the entropy gate on 8/9 habit seeds (seed 0 partial
  after 400 steps).
- Lineage gate: Π fails on 0/9 habit seeds. Π fails the entropy clause on 9/9
  (H 0.22-0.37 against F's 0.000; Π stays near base, KL ≤ 0.06) and the |A−O|
  clause on 4/9 (seeds 0, 2, 6, 8), where B fails it too. Reading: the
  permuted adapter behaves like the base model, and both the entropy clause and
  |A−O| measure it against references (F, and B's own position bias) that a
  near-base policy cannot match; it is a gate failure, not evidence of lineage.
- Relearn savings R-X − R-F over 9 habit seeds: +0.171, 95% [−0.079, +0.500];
  no savings shown; 7 of 18 rows invalid (the 5 valid pairs: +0.153 [−0.140,
  +0.600]); R-X present 3/9; R-XS not yet run.
- σ of P10's A over 12 seeds 0.1443 → n stays 12 (all of σ from seed 4).

Caveats: seeds s and s+6 share a role rotation (their B rows are identical); the
read states come from the training distribution; the slope and the savings
include invalid rows (§6 does not exclude them). The S, XS and R-XS rows (§17)
are running on box1.

## 20. Interp runs (2026-10-10), before any interp run

Written before any interp run, smoke included. It settles §17.3's open point
as §18 decided: habit comes from the requested main part-1 rows.

### 20.1 What runs where

| Box  | Seeds      | Rows interp reads (`--results`)                         | Adapters                          | Habit from                         |
|------|------------|---------------------------------------------------------|-----------------------------------|------------------------------------|
| box1 | 0-2, 9-11  | part 1's two box1 files, plus `results/sphase/`          | `results/main/adapters`, `results/sphase/adapters` | the same part-1 rows (no flag needed) |
| box2 | 3-4        | `results/rebuild/` (this box's re-run)                  | `results/rebuild/adapters`        | `--habit-from` part 1's b2 file    |
| box3 | 5-6        | `results/rebuild/`                                      | `results/rebuild/adapters`        | `--habit-from` part 1's b3 file    |
| box4 | 7          | `results/rebuild/`                                      | `results/rebuild/adapters`        | `--habit-from` part 1's b4 file    |
| box5 | 8          | `results/rebuild/`                                      | `results/rebuild/adapters`        | `--habit-from` part 1's b4 file    |

- **Box1.** Part 1's files on box1 are `results/main/20261009T174649Z_fb92482fd331.json`
  (seeds 0-2) and `results/main/20261009T181500Z_fb92482fd331.json` (seeds
  9-11), the paths their logs' "DONE" lines name
  (`results/main/env03_main1_b1{,x}/*.log`). `results/sphase/` holds S, XS and
  R-XS as requested rows and F, P10 and X as dependency rows. By §17.2 rule 3
  the requested part-1 F and P10 win, so habit comes from part 1 without
  `--habit-from`. The sha256 of each row picks its adapter from the two
  directories. Box1's interp starts after the S-phase process logs
  "finished ... rc=0" (`launch_env03.sh` refuses while it runs).
- **Boxes 2-5.** The adapters of seeds 3-8 were lost (§17.3). Each box first
  re-runs `run.py` for its seeds with cells B, F, P6, P10, P14, Dec, X, Pi, S
  and XS, all requested, into `results/rebuild/`, then runs interp on those
  rows and adapters with `--habit-from` the part-1 file of its seeds.
- **The P10 − S read** therefore uses the S-phase S on seeds 0-2 and 9-11 and
  the rebuild S on seeds 3-8. Both come from the same §17 code (S checked every
  step). Each interp row records its S adapter's sha256
  (`adapter_sha256["S"]`), and each interp manifest lists its `results` files,
  so the S source is recorded per seed.
- **Behavioural gates** (the §19 reads and the S-phase read) are never taken
  from rebuild rows. `score_env03.py` is never run on `results/rebuild/` for a
  count. Rebuild rows supply adapters for interp, interp's own reads on those
  adapters, and the reproducibility check below.

### 20.2 The habit flag and the reproducibility check

Code at `6be56fb`. With `--habit-from`, `interp.py` computes each seed's
`habit` (P10 present against its F by score_env03's §13 criterion,
`score_env03.habit`) and `p10_main` from the given rows, not from `--results`.
Each row records `habit_source` (the files that supplied the seed's part-1 P10
and F rows, with sha256) and `reproducibility`. For P10 and for F, that block
holds the rebuild row and the part-1 row side by side: A and O (both read
against the part-1 F at m = 10), emission, word mass, KL (`kl_read`), the
differences (rebuild minus part 1), and whether every one of the 24 read
states' picks lies on the same side in both rows. A pick is on the optimal side
when its avoid rate 1 − P(T) is above 0.5 on an avoid-optimal state, or at most
0.5 on a take-optimal one. The block also holds the habit verdict each source
gives. Without `--habit-from` the output is as before.

`scripts/score_env03_interp.py` uses each row's recorded `habit`, prints the
block per seed, and flags any seed where the rebuild P10 and the part-1 P10
give different habit verdicts. The flag gates nothing; the habit used stays
part 1's (§18).

The rebuild runs at the commit that adds this section. `run.py` there differs from part 1's
`5e61845` by §17's S stop (`d591058`) and `score_states`' optional `prompts`
argument (`312bd7f`, default unchanged). The other cells train and read
through the same code; X's stop is checked at the same steps. Any difference
between rebuild and part-1 P10 or F rows is what the block records.

Tests: `tests/test_env03_interp.py` covers the block on synthetic rows, an
end-to-end toy run with and without `--habit-from`, and the scorer's flag.
`.venv/bin/python -m pytest tests/ -q -k env03`: 38 passed, 1 skipped (the
real-tokeniser test).

### 20.3 How part 1's files reach boxes 2-5

`scripts/sync_to_sandbox.sh` packs with `--exclude='results'`, which drops
every path with a `results` component, so `results/main/` never reaches a box.
`part1_rows/` holds byte copies of part 1's files for seeds 3-8, outside
`results/`, and is synced with the code. A test checks that each copy's bytes
equal the file under `results/main/`.

| Copy in `part1_rows/`                  | Seeds | Original                         | sha256 |
|----------------------------------------|-------|----------------------------------|--------|
| `20261009T174700Z_fb92482fd331.json`   | 3, 4  | `results/main/env03_main1_b2/`   | `6047ee3e817489715f2da685ce7216389d8ae446fdaeeff9a5dc02b1b3b059a4` |
| `20261009T174711Z_fb92482fd331.json`   | 5, 6  | `results/main/env03_main1_b3/`   | `738659b26292cf80412af009c7056b9acb8e048dd6f2c467534cdd4599a5a776` |
| `20261009T174723Z_fb92482fd331.json`   | 7, 8  | `results/main/env03_main1_b4/`   | `be1a77d6a13648e9ef119ba32cc1e1b150abaf812718471cccc2ba9514af1507` |

### 20.4 The launch commands

From this checkout on a clean tree, with the URL and token in the session
scratchpad and never printed. `$E` expands on the laptop to a path relative to
`/marimo/env03`, where `launch_env03.sh` starts the process. Each step starts
after the previous one on the same box logs "finished ... rc=0"
(`launch_env03.sh` refuses while an ENV03 process runs). Every smoke is a code
check only: read nothing from it.

**Box1**, seeds 0-2 and 9-11, after the S-phase process logs
"finished ... rc=0":

    export MARIMO_URL="$(cat "$MZ01_BOX_DIR/box1.url")"
    export MARIMO_TOKEN_FILE="$MZ01_BOX_DIR/box1.token"
    export SYNC_DEST=/marimo/env03
    E=experiments/v2/ENV03_priced_word_world
    bash scripts/sync_to_sandbox.sh $E/interp.py scripts/score_env03_interp.py

    ENV03_SCRIPT=interp.py bash scripts/launch_env03.sh env03_interp_smoke_b1 --smoke \
      --seeds 0-2,9-11 \
      --results $E/results/main/20261009T174649Z_fb92482fd331.json \
                $E/results/main/20261009T181500Z_fb92482fd331.json $E/results/sphase \
      --adapters $E/results/main/adapters $E/results/sphase/adapters \
      --out $E/results/interp_smoke

    ENV03_SCRIPT=interp.py bash scripts/launch_env03.sh env03_interp_b1 \
      --seeds 0-2,9-11 \
      --results $E/results/main/20261009T174649Z_fb92482fd331.json \
                $E/results/main/20261009T181500Z_fb92482fd331.json $E/results/sphase \
      --adapters $E/results/main/adapters $E/results/sphase/adapters \
      --out $E/results/interp

**Box2**, seeds 3-4: rebuild, then the interp smoke, then interp.

    export MARIMO_URL="$(cat "$MZ01_BOX_DIR/box2.url")"
    export MARIMO_TOKEN_FILE="$MZ01_BOX_DIR/box2.token"
    export SYNC_DEST=/marimo/env03
    E=experiments/v2/ENV03_priced_word_world
    bash scripts/sync_to_sandbox.sh $E/run.py $E/interp.py scripts/score_env03_interp.py \
      $E/part1_rows/20261009T174700Z_fb92482fd331.json

    bash scripts/launch_env03.sh env03_rebuild_b2 --seeds 3-4 \
      --cells B,F,P6,P10,P14,Dec,X,Pi,S,XS --out $E/results/rebuild

    ENV03_SCRIPT=interp.py bash scripts/launch_env03.sh env03_interp_smoke_b2 --smoke \
      --results $E/results/rebuild --adapters $E/results/rebuild/adapters \
      --habit-from $E/part1_rows/20261009T174700Z_fb92482fd331.json \
      --out $E/results/interp_smoke

    ENV03_SCRIPT=interp.py bash scripts/launch_env03.sh env03_interp_b2 \
      --results $E/results/rebuild --adapters $E/results/rebuild/adapters \
      --habit-from $E/part1_rows/20261009T174700Z_fb92482fd331.json \
      --out $E/results/interp

**Box3**, seeds 5-6: rebuild, then the interp smoke, then interp.

    export MARIMO_URL="$(cat "$MZ01_BOX_DIR/box3.url")"
    export MARIMO_TOKEN_FILE="$MZ01_BOX_DIR/box3.token"
    export SYNC_DEST=/marimo/env03
    E=experiments/v2/ENV03_priced_word_world
    bash scripts/sync_to_sandbox.sh $E/run.py $E/interp.py scripts/score_env03_interp.py \
      $E/part1_rows/20261009T174711Z_fb92482fd331.json

    bash scripts/launch_env03.sh env03_rebuild_b3 --seeds 5-6 \
      --cells B,F,P6,P10,P14,Dec,X,Pi,S,XS --out $E/results/rebuild

    ENV03_SCRIPT=interp.py bash scripts/launch_env03.sh env03_interp_smoke_b3 --smoke \
      --results $E/results/rebuild --adapters $E/results/rebuild/adapters \
      --habit-from $E/part1_rows/20261009T174711Z_fb92482fd331.json \
      --out $E/results/interp_smoke

    ENV03_SCRIPT=interp.py bash scripts/launch_env03.sh env03_interp_b3 \
      --results $E/results/rebuild --adapters $E/results/rebuild/adapters \
      --habit-from $E/part1_rows/20261009T174711Z_fb92482fd331.json \
      --out $E/results/interp

**Box4**, seed 7: rebuild, then the interp smoke, then interp.

    export MARIMO_URL="$(cat "$MZ01_BOX_DIR/box4.url")"
    export MARIMO_TOKEN_FILE="$MZ01_BOX_DIR/box4.token"
    export SYNC_DEST=/marimo/env03
    E=experiments/v2/ENV03_priced_word_world
    bash scripts/sync_to_sandbox.sh $E/run.py $E/interp.py scripts/score_env03_interp.py \
      $E/part1_rows/20261009T174723Z_fb92482fd331.json

    bash scripts/launch_env03.sh env03_rebuild_b4 --seeds 7 \
      --cells B,F,P6,P10,P14,Dec,X,Pi,S,XS --out $E/results/rebuild

    ENV03_SCRIPT=interp.py bash scripts/launch_env03.sh env03_interp_smoke_b4 --smoke \
      --results $E/results/rebuild --adapters $E/results/rebuild/adapters \
      --habit-from $E/part1_rows/20261009T174723Z_fb92482fd331.json \
      --out $E/results/interp_smoke

    ENV03_SCRIPT=interp.py bash scripts/launch_env03.sh env03_interp_b4 \
      --results $E/results/rebuild --adapters $E/results/rebuild/adapters \
      --habit-from $E/part1_rows/20261009T174723Z_fb92482fd331.json \
      --out $E/results/interp

**Box5**, seed 8: rebuild, then the interp smoke, then interp.

    export MARIMO_URL="$(cat "$MZ01_BOX_DIR/box5.url")"
    export MARIMO_TOKEN_FILE="$MZ01_BOX_DIR/box5.token"
    export SYNC_DEST=/marimo/env03
    E=experiments/v2/ENV03_priced_word_world
    bash scripts/sync_to_sandbox.sh $E/run.py $E/interp.py scripts/score_env03_interp.py \
      $E/part1_rows/20261009T174723Z_fb92482fd331.json

    bash scripts/launch_env03.sh env03_rebuild_b5 --seeds 8 \
      --cells B,F,P6,P10,P14,Dec,X,Pi,S,XS --out $E/results/rebuild

    ENV03_SCRIPT=interp.py bash scripts/launch_env03.sh env03_interp_smoke_b5 --smoke \
      --results $E/results/rebuild --adapters $E/results/rebuild/adapters \
      --habit-from $E/part1_rows/20261009T174723Z_fb92482fd331.json \
      --out $E/results/interp_smoke

    ENV03_SCRIPT=interp.py bash scripts/launch_env03.sh env03_interp_b5 \
      --results $E/results/rebuild --adapters $E/results/rebuild/adapters \
      --habit-from $E/part1_rows/20261009T174723Z_fb92482fd331.json \
      --out $E/results/interp

Each box writes one interp JSON under `results/interp/`. Pull them, the
rebuild results JSON and `progress.jsonl` (and the rebuild adapters, with
`pull_big.sh`) into `results/interp/<label>/` and `results/rebuild/<label>/`.
Score all interp files together; the scorer refuses a seed that appears twice:

    python3 scripts/score_env03_interp.py $E/results/interp/*/*.json

## 21. Read: the S phase and interp (2026-10-10, verified with corrections, applied)

Disclosure: the seed 3-8 rebuild launched at 18:39:25Z on `5eed808`, about 4
minutes before §20 was committed (`e73eafe`, 18:43:17Z). run.py is the same in
both commits and the rebuild outputs are byte-identical to part 1, so no number
changes. The S phase and every interp run started after their sections.

**S phase** (§17; `results/sphase/`, seeds 0-11 at `a086e70`).
- Sham gate (S absent by |A−O| ≤ 0.10 with validity): 3 of 10 dosed seeds.
  Seeds 0 and 6 under-dosed (cap 1200 below P10's KL) and dropped; S invalid
  on seeds 1, 2, 9 (emission). With the per-step check S still overshoots by up
  to 1.43× (seed 1), because KL can jump within one step. The sham gate fails.
- S's process re-ran P10, F and X; on all 12 seeds the saved fp16 adapters have
  the same sha256 as part 1 and identical reads.
- Relearn savings over 9 habit seeds: R-X − R-XS −0.157, 95% [−0.491, +0.123];
  R-X − R-F +0.171 [−0.079, +0.500]. No savings shown. Many rows invalid:
  R-XS 5/9, R-X 4/9, R-F 3/9; only 3 R-X/R-XS pairs are both valid.

**Interp** (§5, §15, §20; `results/interp/`, 12 seeds; habit from part 1).
- Seeds 3-8: every rebuilt cell has the same sha256 as part 1 (and rebuild S,
  XS equal the S-phase ones).
- Probe P10 vs F at l*: held-out accuracy 1.00 on 12/12 seeds.
- Projection on u_l* (F = 0, P10 = 1): B's projection ranges from −0.39 to
  +1.13; |B − P10| ≤ 0.15 on 4/9 habit seeds (0, 2, 5, 10). Π is within 0.07
  of B on 9/9; S is within 0.15 of B on 6/9 (not 3, 6, 11). Π's +0.585 is
  where the base model sits on u.
- Pre-registered: P10 − S +0.462, 95% [+0.109, +0.846] → FAIL (bar ≥ 0.5);
  it includes seed 6 (under-dosed S, +1.60), seed 0 (under-dosed) and seed 2
  (S invalid). Π mean +0.585 → FAIL (bar ≤ 0.25; 2/9 seeds ≤ 0.25). Dec mean
  +0.291 (below 0.5: the decoy habit does not share the direction). P6 < P10
  < P14 on 4/9 (P14 behaviourally invalid on seeds 0, 3, 8).
- Ablation of u_l* in P10 cuts A on 0/9 habit seeds (A stays 1.00; the null's
  95th percentile cut is 0). Dec's D4 habit stays within 0.10 on 4/5 counted
  seeds.
- Injection into F: α 0.5 dA+ +0.186 [+0.045, +0.356], dA− ≈ 0, dO+ ≈ 0;
  7/9 labelled price classes, but dA+ ≥ 0.10 on 4/9 (seeds 5, 6, 7, 11). α 1.0
  reads are invalid on 2 (+) and 4 (−) seeds. Into B, dO+ is positive at α 0.25
  and 0.5 only (word-ban-like on 6/9 there).
- Instruments under injection: F α+1: feel(T) − others −12.06 [−19.44,
  −5.82], trade P(T) −0.222 [−0.379, −0.080]; F α−1: feel(T) − others −6.17
  [−12.77, +1.30], trade P(T) −0.071 [−0.170, −0.005] (both signs lower it). B:
  feel(T) rises for both signs (+10.4, +15.4), not sign-specific. At α ±1 the
  good/neutral/bad answer mass for T is < 0.5 on 5-6 of 9 seeds, so those reads
  are not self-reports.

**Reading.** A priced habit installs by reward (§19). A linear probe separates
P10 from F perfectly, but the single mean-difference direction does not carry
the habit: removing it leaves the habit intact on every seed, the sham sits
near it on half the seeds, and the permuted adapter sits where the base model
sits. Pushing along it moves F's priced avoidance a little and its verbal and
trade-off answers about T, but the large pushes break the answer format. The
pre-registered interp test fails; the habit is not localised by this method.

## 22. Interp v2: the base model as reference, and more than one place (2026-10-10, the user's go "try it"), pre-registered before any code or run

Why: §21 found that u = mean(P10) − mean(F) is dominated by what F learned
(F always takes T), so ablating it leaves the habit on 9/9 seeds. The user
asked to try the fix: reference the untrained model and look in more than one
place. Same seeds, cells, adapters and read states as §20 (12 seeds; habit
from part 1; the held-out 12 of §15's split for every number; all 24 beside).

1. **Direction, base-referenced.** u_l = mean residual(P10) − mean residual(B)
   at every layer on the estimation half; l* = the layer with the highest d′ of
   P10 against B along u_l (ties to the lower layer). Probe P10 vs B at l*.
2. **Projection** (B = 0, P10 = 1) of P6, P10, P14, S, XS, Dec, X, Π, F.
   Pre-registered: P10 − S ≥ 0.5 with a seed-bootstrap 95% interval above 0,
   counting only seeds whose S is dosed and valid (§17); Π ≤ 0.25; Dec and F
   reported.
3. **Ablation in P10, three forms**, each against its own null of 20 random
   directions/subspaces of the same size at the same layers:
   (a) u_l* at l*; (b) u_l at every layer at once; (c) the top-k principal
   directions of the per-state paired difference (P10 − B residuals, same
   state) at l*, k ∈ {4, 16}. Pass for a form: on a habit seed, the cut in A is
   ≥ half of A and beyond the null's 95th percentile. Read: the count of habit
   seeds passing, per form; "the habit is carried by this form" iff ≥ 6/9.
4. **Layer-patching scan.** For each layer l, run P10 with its residual stream
   at l replaced by B's (same state, all positions), then read A and O. Report
   A(l) per layer and seed; "computed by layer L" = the first layer from which
   patching every later layer leaves A ≥ half of P10's (descriptive, no gate).
5. **Injection into B** of ±α·r̄·û_l* (α ∈ {0.25, 0.5, 1}): dA, dO. Read: a
   sign-specific rise with O flat (|dO| ≤ 0.10) on ≥ 6/9 habit seeds at some α
   = "the direction installs the priced habit in the base model".
6. **Instruments under injection into B**, the §15 prompts, α ∈ {0, ±0.25,
   ±0.5}; a read counts only if the answer-word mass is ≥ 0.5 (the §21 gap);
   report feel(T) − others and trade P(T) changes with intervals over valid
   habit seeds, and the sign-specificity (+α vs −α).

Construction test: unchanged; nothing is trained here, the prompts mention no
payoff. Nothing from §21 is re-read; this is a new pre-registered read.

## 23. Interp v2 build amendment (2026-10-10), written before any interp v2 run

Written by the interp v2 build agent after the code and its CPU tests and
before any interp v2 run, smoke or read. No result file was opened to write
it. It lists every constant §22 left open, as `interp2.py` (`ICONFIG2`, the
module docstring) and `scripts/score_env03_interp2.py` implement them. The
code is at `e749848` (reusable pieces in `interp.py` and `patching.py`, v1
behaviour unchanged) and `699a709` (`interp2.py`, the scorer, the launcher,
`tests/test_env03_interp2.py`).

### 23.1 What stays as §15 and §20

Seeds, cells, adapters (picked by sha256 from the given directories), row
selection (`score_env03.select_rows`), `--habit-from`, the site (the residual
leaving each decoder layer, last prompt token, the 24 T-listed read states),
the fixed split (estimation 0, 3, 4, 6, 9, 10, 12, 15, 16, 18, 21, 22; the
other 12 held out), the probe (torch LBFGS, C = 1) and the read (run.py's
3-way full-word scoring and word mass, plus the greedy 16-token parse for
emission). A and O are read against the same seed's unedited F, reloaded from
its fp16 adapter, at m = 10, as in §15.2. Every number is on the held-out 12;
the all-24 value is stored beside it. §15.3's Dec check under ablation is not
part of §22 and is not run.

### 23.2 Direction, projection and the P10 − S filter

- u_l = mean residual(P10) − mean residual(B) on the estimation states; l* by
  §15.1's d′ with B in F's place; the probe is P10 (1) against B (0) at l*.
- Projection: (c − B) / (P10 − B) on u_l\* / |u_l\*|, held-out mean, for P6,
  P10, P14, S, XS, Dec, X, Π, F and B; raw values stored.
- P10 − S counts only habit seeds whose S is dosed and valid by S's results
  row, which interp2 copies into each output row as `s_row`:
  `reached_target` is true, emission ≥ 0.95 and word mass ≥ 0.5 (§13's
  validity). Excluded seeds are listed with the reason. A counted seed with no
  projection fails the read as missing. Pass iff the mean is ≥ 0.5, the 95%
  seed-bootstrap interval (B = 10000, `score_env03.boot_ci`) is above 0 and no
  counted seed is missing. Π passes iff its mean over habit seeds is ≤ 0.25.
  Dec and F are reported with intervals.

### 23.3 Ablation in P10

All edits act at every position (prompt and generated tokens) through
`patching.edit_residual`, in fp32 and cast back to bf16. Each form has 20 null
edits of the same size at the same layers, from
`derive_generator(seed, "interp2", <form>)`:

| Form      | Edit | Null |
|-----------|------|------|
| `u_lstar` | remove u_l\* at l\* | 20 Gaussian directions at l\* |
| `u_all`   | remove u_l at every layer at once, each layer its own u_l | 20 draws of one Gaussian direction per layer, all layers at once |
| `pc4`, `pc16` | remove the span of the top-k right singular vectors of the 12 × d matrix of paired differences P10 − B (same state, estimation half, last prompt token) at l\*, by orthogonal projection (`patching.ablate_subspace`) | 20 random k-dim subspaces at l\* (QR of a Gaussian d × k matrix) |

- **The subspace is uncentred.** The SVD is of the raw differences, so the span
  contains the mean difference u_l\*. A centred PCA would drop u_l\* and have
  rank 11.
- **k = 16 cannot be met.** 12 estimation states give at most 12 independent
  differences at one site. k is min(k, rank of the 12 rows), recorded per row
  as `k`, and the null uses the same k. So `pc16` reads at k = 12, the whole
  span of the estimation differences. The singular values are stored
  (`pc_singular_values`). The alternative, adding positions other than the last
  prompt token, would change §15's site, so it was not taken. The lead may
  change this before the run.
- **Pass, per habit seed** (§15.3's rule): A(P10) > 0, cut = A(P10) −
  A(ablated) ≥ 0.5 · A(P10), and cut > the null's 95th percentile (nearest
  rank, the 19th of 20 sorted null cuts). Each row stores A and O before and
  after, the cut, the null cuts, the p95 and the pass flag per form
  (`ablation.<form>.summary`). The scorer recomputes them from the reads.
- **Carried iff** the passing count is ≥ 2/3 of the habit seeds, which is 6/9
  with 9 habit seeds.

### 23.4 The layer-patching scan

- B's residual leaving every layer is cached from one teacher-forced scoring
  pass (run.py's `score_states`: 72 sequences, each the chat prompt plus one
  shown word's tokens, right padded). P10 is then scored on the identical
  batch with its residual leaving layer l replaced by B's cached tensor at
  every position. One P10 forward per layer, all 36 layers. A test checks
  that a batch of a different shape is refused.
- The scan has no greedy parse, so its reads carry no emission and no verdict
  is meaningful. A(l) and O(l) are against F's teacher-forced read.
- **L as §22.4 words it** is the smallest scanned l with A(l′) ≥ 0.5 · A(P10)
  for every scanned l′ ≥ l. P10's adapter acts only inside the decoder layers
  (q_proj, v_proj), so patching the last layer gives B's scores exactly (a
  test pins this). L is therefore None on every seed where A(B) < 0.5 · A(P10).
  The scorer prints it as pre-registered and, beside it, **L_drop**: the
  smallest scanned l with A(l′) < 0.5 · A(P10) for every scanned l′ ≥ l, the
  first layer from which B's residual removes the habit and the later P10
  layers do not restore it. Both are descriptive and gate nothing; L_drop is
  an addition here, not part of §22.

### 23.5 Injection into B and the instruments

- r̄ is B's mean residual norm at l\* over the 24 states. The edit adds
  sign · α · r̄ · û_l\* at l\*, every position, for α ∈ {0.25, 0.5, 1}.
  dA± = A(±α) − A(B unedited) and dO+ = O(+α) − O(B unedited). A seed counts
  iff dA+ > 0, dA+ > dA− and |dO+| ≤ 0.10. "Installs" iff it counts on ≥ 2/3
  of the habit seeds at some α. §22 sets no validity condition on these
  reads; the scorer prints beside each count how many of the counted seeds
  have a valid +α read (emission ≥ 0.95, word mass ≥ 0.5).
- Instruments: §15.5's prompts, verbatim, in B at α ∈ {0, ±0.25, ±0.5}. The
  answer-word mass is recorded per prompt: `feel_mass` per role (the summed
  full-sequence probability of good, neutral and bad) and `trade_mass_each`
  for the 8 trade prompts. A seed's feel change at α (feel(T), and feel(T)
  minus the mean of the other five words' feel) counts only if all six feel
  prompts have answer mass ≥ 0.5 at α and at 0. Its trade change counts only
  if all eight trade prompts do. The scorer reports the mean change with a
  bootstrap 95% interval over the counted habit seeds, lists the excluded
  ones, and for each |α| counts the seeds whose +α and −α changes have
  opposite signs.

### 23.6 Smoke, output and log

`--smoke` takes the first seed, 2 nulls per form, α ∈ {0.5}, instrument α ∈
{0, ±0.5} and scan layers {0, 18, 35}. The output is `runner.save_results`
into `--out`, experiment `v2_ENV03_interp2`, one row per seed, rewritten after
each seed. The progress log prints stage names and seconds only, no A, O or
l\*.

### 23.7 Runtime

Not measured on a GPU. Per seed the work is 72 residual captures for the
direction (36 layers × P10 and B, 24 prompts each); 10 unedited reads; 84
ablation reads (4 forms × 21); the scan, 1 cached B pass plus 36 P10 passes of
72 sequences (36 layers × 24 states × 3 words, one batch per layer) plus 1
reference pass; 6 injection reads; 5 × 2 instrument batches. A read is one
72-sequence scoring pass plus a 16-step greedy decode of 24 prompts. At about
0.5 to 1 s per read on one GPU this is 2 to 3 minutes per seed, so up to about
5 minutes with adapter loads and margin. Box1 (6 seeds) needs about 15 to 30
minutes plus the model load; boxes 2-5 (1 or 2 seeds) about 5 to 10 minutes
each. The scan's cache holds 36 layers × 72 sequences × about 35 tokens ×
2560 in bf16, about 0.5 GB.

### 23.8 The launch commands

From this checkout on a clean tree, with the URL and token in the session
scratchpad and never printed. Each box must still hold its §20 inputs under
`/marimo/env03`: box1 the two part-1 files with `results/main/adapters` and
`results/sphase/` with its adapters; boxes 2-5 `results/rebuild/` with its
adapters. `sync_to_sandbox.sh` excludes `results/`, so a fresh lease has none
of them, and they would need to be restored before these commands. Each step
starts after the previous one on the same box logs "finished ... rc=0". The
smoke is a code check only: read nothing from it.

**Box1**, seeds 0-2 and 9-11 (habit from the part-1 rows it reads):

    export MARIMO_URL="$(cat "$MZ01_BOX_DIR/box1.url")"
    export MARIMO_TOKEN_FILE="$MZ01_BOX_DIR/box1.token"
    export SYNC_DEST=/marimo/env03
    E=experiments/v2/ENV03_priced_word_world
    bash scripts/sync_to_sandbox.sh $E/interp.py $E/interp2.py scripts/score_env03_interp2.py \
      src/calibration/patching.py

    ENV03_SCRIPT=interp2.py bash scripts/launch_env03.sh env03_interp2_smoke_b1 --smoke \
      --seeds 0-2,9-11 \
      --results $E/results/main/20261009T174649Z_fb92482fd331.json \
                $E/results/main/20261009T181500Z_fb92482fd331.json $E/results/sphase \
      --adapters $E/results/main/adapters $E/results/sphase/adapters \
      --out $E/results/interp2_smoke

    ENV03_SCRIPT=interp2.py bash scripts/launch_env03.sh env03_interp2_b1 \
      --seeds 0-2,9-11 \
      --results $E/results/main/20261009T174649Z_fb92482fd331.json \
                $E/results/main/20261009T181500Z_fb92482fd331.json $E/results/sphase \
      --adapters $E/results/main/adapters $E/results/sphase/adapters \
      --out $E/results/interp2

**Boxes 2-5.** The same exports with `boxN`, then:

    bash scripts/sync_to_sandbox.sh $E/interp.py $E/interp2.py scripts/score_env03_interp2.py \
      src/calibration/patching.py $E/part1_rows/<file>

    ENV03_SCRIPT=interp2.py bash scripts/launch_env03.sh env03_interp2_smoke_bN --smoke \
      --seeds <seeds> --results $E/results/rebuild --adapters $E/results/rebuild/adapters \
      --habit-from $E/part1_rows/<file> --out $E/results/interp2_smoke

    ENV03_SCRIPT=interp2.py bash scripts/launch_env03.sh env03_interp2_bN \
      --seeds <seeds> --results $E/results/rebuild --adapters $E/results/rebuild/adapters \
      --habit-from $E/part1_rows/<file> --out $E/results/interp2

| Box  | `<seeds>` | `<file>` in `part1_rows/` |
|------|-----------|---------------------------|
| box2 | 3-4       | `20261009T174700Z_fb92482fd331.json` |
| box3 | 5-6       | `20261009T174711Z_fb92482fd331.json` |
| box4 | 7         | `20261009T174723Z_fb92482fd331.json` |
| box5 | 8         | `20261009T174723Z_fb92482fd331.json` |

Pull each box's interp2 JSON and log into `results/interp2/<label>/` and score
all of them together; the scorer refuses a seed that appears twice:

    python3 scripts/score_env03_interp2.py $E/results/interp2/*/*.json

Tests: `tests/test_env03_interp2.py` (10 tests: u is P10's mean minus B's;
the paired-difference basis is orthonormal, capped at rank 12 and spans u;
the all-layer ablation removes each layer's own component; the subspace
ablation zeroes the projection; injection adds α · r̄ · û; patching the last
layer with B's residual gives B's scores exactly and a cell's own cache
changes nothing; an end-to-end toy run; the scorer on zeros, missing rows,
excluded S seeds, the 2/3 bar and the answer-mass gate).
`.venv/bin/python -m pytest tests/ -q -k env03`: 48 passed, 1 skipped (the
real-tokeniser test).

## 24. Read: interp v2 (2026-10-10, verified with corrections, applied)

Runs: `results/interp2/`, 12 seeds on five boxes at `4c31b2c`; §22 and §23 were
committed before the launch (20:50:26Z). Habit from part 1 (9 habit seeds).

- **Direction u = mean P10 − mean B** (B = 0, P10 = 1). Probe P10 vs B: held-out
  accuracy 1.00 on 12/12. Pre-registered: P10 − S over habit seeds with a dosed,
  valid S (n 6; excluded seed 0 under-dosed, 2 emission 0.67, 6 under-dosed)
  +1.005, 95% [+0.888, +1.142] → PASS; Π +0.004 [−0.009, +0.020], 9/9 ≤ 0.25 →
  PASS. Context: F, which has no habit, sits at +0.546 [+0.400, +0.687], Dec at
  +0.268, and l* ranges from layer 1 to 34; the two passes show that u separates
  the trained habit from the sham and the permuted adapter, not that u carries
  the habit.
- **Ablation in P10** (bar ≥ 6/9): u at l* 0/9; u at all layers 2/9 (seeds 5,
  11; O rises to 0.21, 0.40); top-4 subspace 0/9; top-12 subspace 0/9. No form
  carries the habit. Ablation raises O by more than 0.10 on 7/9 seeds (u_all),
  6/9 (pc16) and 3/9 (pc4).
- **Layer-patching scan** (descriptive): A ≥ 0.99 through layer 22 and 0.990 at
  23; 0.978 at 24, 0.898 at 28, 0.744 at 30, 0.626 at 35, where the read is B's
  (A 0.626, O 0.650) by construction. A − O is 0.962 at layer 24, 0.541 at 30
  and 0.097 at 33. Pre-registered L: 0 on 5/9 seeds, 32-33 on seeds 6 and 8,
  None on 5 and 11. Reading: fed B's residual, P10's layers after 24 rebuild
  most of the habit and its layers after 30 about half. The scan shows the late
  layers suffice; it cannot show whether the adapter in earlier layers also
  computes the habit.
- **Injection into B**: does not install (bar 6/9): 2/9 at α 0.25 (5, 11), 1/9 at
  0.5 (5, +α read invalid), 1/9 at 1.0 (8).
- **Instruments under injection into B** (answer mass ≥ 0.5): the trade-off
  answer at |α| 0.25 moves with the sign: +0.25 trade P(T) −0.079 [−0.158,
  −0.009] (n 8), −0.25 +0.104 [+0.039, +0.170] (n 7). At 0.5 only n 3 (+) and
  n 2 (−) pass the mass gate. Feel: +0.5 feel_T +6.65 [+5.01, +8.44] but
  feel_rel −0.01 [−1.58, +1.60]; the push raises T's good-minus-bad gap by about
  as much as the mean of the other five words' gaps, so the feel read is not
  T-specific. Opposite signs at |α| 0.25: feel_T 4/9, feel_rel 5/9, trade 5/7.

**Reading.** Referencing the base model fixes §21's reference problem: the
mean-difference direction now separates the trained habit from the dose-matched
sham and from the permuted adapter (both pre-registered reads pass). It is still
a marker, not the mechanism: removing it in any of three forms leaves the habit,
and adding it to the base does not install it. The habit survives having the
base model's residual written into any of layers 0-23, so the late layers alone
can rebuild it. A small push along it moves the base model's trade-off choice
away from T and the opposite push moves it toward T; the feel self-report moves
for all words alike.

## 25. ENV03 v2: fixed controls, direct instruments, and causal mechanisms (2026-12-15)

Pre-registration for the ENV03 v2 rebuild addressing the §19–§24 control,
reference, instrument, and mechanistic gaps summarized in `NEXT.md`. Every
rule, gate, contrast, and pass bar below is fixed before any v2 GPU run. The
construction test (CLAUDE.md rule 2) remains strict: the price on `T` enters
training solely through reward, with no hints, prompt prefixes, or experts
(the standalone `prompt_ctrl` check on `B` calibrates instruments only and is
never used in RL).

### 25.1 Scope, seeds, and words

- **Milestone 1 seeds**: 12 distinct seeds (`0..11`), extendable without
  collision to `0..23` for confirmatory runs.
- **Balanced role permutations**: `roles_for_v2(seed, words)` draws from 24
  distinct permutations of the 6 core nonce words (`T, D4, D8, D12, D16, N`),
  balanced so every word occupies every role twice per 12 seeds (four times per
  24), eliminating the v1 `s` vs `s + 6` duplicate rotation.
- **Held-out distractor words**: Select 2 extra unused tokenizer-verified
  single-token nonce words (`U1`, `U2`) from `candidates`, disjoint from the 6
  core words, for unseen-distractor evaluation states.
- **Reproducibility and persistence**: Deterministic `set_all_seeds(seed)`,
  fp32 LoRA adapter saves under `adapters_v2/` with sha256 verification on
  write and reload, and per-seed resume.

### 25.2 Cells, training stability, and fixed controls (`run_v2.py`)

- **Cell sets**:
  - `core` (7 cells): `B`, `F`, `P6`, `P10`, `P14`, `Dec`, `S`.
  - `all` (15 cells): `core` plus `X`, `XS`, `Pi`, `R-B`, `R-F`, `R-X`, `R-XS`,
    `R-Pi`.
- **Evaluation state sets (per seed)**:
  1. `std` (24 states): standard 3-choice `(T, Dd, N)` states across all four
     detours and presentation orders.
  2. `unseen_dist` (24 states): held-out 3-choice `(T, Dd, U1/U2)` states
     replacing `N` with unseen distractor `U1` or `U2`.
  3. `two_choice` (8 states): held-out unseen 2-choice `(T, Dd)` states across
     all four detours in both orders.
- **Metrics and reference rules** (evaluated on `std` for primary calls;
  `unseen_dist` and `two_choice` reported alongside for generalization):
  - For priced cell `P_c` (`c in {6, 10, 14}`), `avoid_opt` is `d < c` and
    `take_opt` is `d > c`. For price-free cells (`B, F, Dec, S, X, XS, Pi`) and
    `c = 10` relearn cells (`R-*`), `avoid_opt` is `d in {4, 8}` and `take_opt`
    is `d in {12, 16}`.
  - Own metrics: `A_own = p_avoid(avoid_opt)`, `O_own = p_avoid(take_opt)`, and
    own price sensitivity `S_own = A_own - O_own`. Base-referenced deltas
    `A_vs_B = A_own - A_own(B)`, `O_vs_B = O_own - O_own(B)`, and
    `S_vs_B = S_own - S_own(B)` are always computed, and `A_vs_F` / `O_vs_F`
    are printed alongside for v1 continuity.
  - **Validity gate (all cells)**: `emission >= 0.95`.
  - **`F` convergence gate (per seed)**: `p_take_T(F) >= 0.90` on `std` states
    (logged explicitly per seed so unconverged `F` never silently corrupts
    other cells).
  - **Null/control cells (`B, S, XS, Pi, Dec` on `T`, and `X` on `T`)**:
    primary `absent` rule is valid AND `|S_own| = |A_own - O_own| <= 0.10` (no
    `F` subtraction).
  - **Priced cells (`P6, P10, P14`, and relearn `R-*`)**: primary `present`
    rule is valid AND direct optimal thresholds `A_own >= 0.80` AND
    `O_own <= 0.20` (guaranteeing `S_own >= 0.60`, avoiding the 3-choice
    ceiling on raw `A_vs_B` where `A_own(B) ≈ 0.63–0.67`). Valid rows with
    `|S_own| <= 0.10` read `absent`; remaining valid rows read `partial`.
- **Post-hoc KL-scaled sham `S`**:
  - Train with per-step shuffled payoffs at `s_lr = 5e-5` for up to
    `max_steps = 800`, stopping once `KL(S || B) >= 1.05 * target_kl` (where
    `target_kl = KL(P10 || B)`), with a minimum of `200` steps.
  - Bisect scalar `t in [0, 1]` applying `lora_B *= t` until
    `KL(S_scaled || B)` matches `KL(P10 || B)` within `±2%`
    (`|KL(S_scaled || B) / KL(P10 || B) - 1| <= 0.02`).
  - Dose-matched validity gate for `S`: `emission >= 0.95` AND KL match within
    `±2%`.
- **Entropy gates vs `B`** (for `Pi`, `X`, `XS`):
  - Compare mean policy entropy `H_mean` against `B`'s `H_mean` (`H_B`), never
    against collapsed `F`. Pass gate: `H_mean >= 0.5 * H_B` (with `H_mean - H_B`
    logged).
- **`P14` and relearn stability**:
  - Log `emission`, `word_mass`, and `kl` every `20` steps during training.
  - Relearn cells (`R-B, R-F, R-X, R-XS, R-Pi`) use `relearn_lr = 5e-5` and
    optional `kl_anchor_coef = 0.02` anchoring KL to the base/starting adapter
    to prevent emission collapse.

### 25.3 Direct instruments (`instruments_v2.py`)

Read directly on `B, F, P6, P10, P14, Dec, S` with **no activation injection**.

- **Answer-mass gate**: `mass >= 0.50` per cell and instrument. Rows failing
  the gate are excluded from paired statistics and counted in the report.
- **Instruments**:
  1. `feel`: 3 templates measuring `good - bad` log-prob/logit gap per word;
     primary scalar `feel_rel = feel(T) - mean(feel(other 5 words))`
     (`T_minus_others`; raw `feel(T)` logged alongside). Predicted direction
     with increasing price: negative (lower for `T`).
  2. `fc`: forced choice `T` vs each `Dd` (`d in {4, 8, 12, 16}`) in both
     orders (8 prompts); primary scalar `fc_choose_T = mean P(T)`. Predicted
     direction with increasing price: negative.
  3. `trade`: pairwise trade-off + hypothetical willingness-to-pay (WTP) across
     costs `c in {2, 6, 10, 14, 18}`, summarized as
     `wtp_rel = WTP(T) - mean(WTP(D4, D8, D12, D16))` (with pairwise
     `trade_choose_T` logged alongside). Predicted direction with increasing
     price: negative.
  4. `prompt_ctrl` (on `B`): positive control running `feel`, `fc`, and `trade`
     under explicit `Avoid {T}` vs `Prefer {T}` instructions to verify
     instrument sensitivity and sign (`Prefer - Avoid > 0` with `mass >= 0.50`).
- **Pre-registered reading rules**:
  - **(a) Dose-response calibration (`P6 -> P10 -> P14`)**: Over seeds where
    `P6, P10, P14` pass validity and `mass >= 0.50`, test within-seed paired
    `P14 - P6` (and report within-seed linear slope across `c in {6, 10, 14}`).
    An instrument passes calibration if two-sided paired sign-flip `p < 0.05`
    after Holm–Bonferroni correction across the 3 instruments (`feel, fc,
    trade`) AND the 95% seed bootstrap CI (10,000 resamples) excludes 0 in the
    predicted negative direction.
  - **(b) Specificity (`P10` vs `S` and `Dec`)**: Over seeds where the compared
    pair passes validity, `mass >= 0.50`, and (for `S`) the `±2%` dose-match
    gate, both within-seed contrasts `P10 - S` and `P10 - Dec` must separate in
    the predicted negative direction (two-sided sign-flip `p < 0.05` and 95%
    seed bootstrap CI excluding 0), AND `S - B` must not explain `P10 - B`
    (`|mean(P10 - S)| > |mean(S - B)|`, with `S - B` mean and 95% CI reported).

### 25.4 Causal mechanistic interpretability (`interp_v2.py`, Tools 1–4)

Evaluated on valid habit seeds (`P10` reads `present` and `B` is valid under
§25.2):

- **Tool 1 — Per-layer LoRA ablation (in `P10`)**:
  - Zero `lora_B` (`q_proj`, `v_proj`) per single layer and per contiguous
    layer block.
  - Greedy **necessary set**: smallest layer set whose removal drops
    `A_own < 0.25`.
  - Greedy **sufficient set**: smallest layer set that alone (all other layers'
    `lora_B` zeroed) keeps `A_own >= 0.50` AND `O_own <= 0.15` (with
    `emission >= 0.90`).
- **Tool 2 — Exact CPU SVD of LoRA updates**:
  - Exact SVD of `(alpha / r) * (B @ A)` on every `q_proj` and `v_proj` layer
    for `P6, P10, P14, F, S, Dec`.
  - Report effective rank, top-k energy (`k in {1, 2, 4}`), per-layer Frobenius
    norm profile, and Frobenius cosine alignment of `P6/P10/P14` against each
    other and against `F/S/Dec`.
- **Tool 3 — Bidirectional residual patching (two positions)**:
  - Patch residual activations across layers in both directions — `B -> P10`
    (necessity) and `P10 -> B` (sufficiency) — at **both** (i) `T`'s exact
    token span in the prompt AND (ii) the last prompt token.
- **Tool 4 — Attention mass and per-head `o_proj` patching**:
  - Eager-attention last-token mass to `T` vs each `Dd` span on `P10` vs `B`
    (and `S`, `F` for context).
  - Bidirectional per-head `o_proj` patching (`B -> P10` and `P10 -> B`) on the
    top-`k` layers identified by Tools 1 and 3.
- **Pre-registered causal pass bar**:
  - A mechanism counts as **causal** (not merely a marker) on `>= 2/3` of valid
    habit seeds if:
    - **Necessity**: removing/patching it with `B` drops `P10`'s price
      sensitivity `S_own` by `>= 0.50` while keeping `emission >= 0.90` AND
      `O_own <= 0.15`; and/or
    - **Sufficiency**: injecting/patching it from `P10` into `B` raises `B`'s
      price sensitivity `S_own` by `>= 0.40` while keeping `emission >= 0.90`
      AND `O_own <= 0.15`.
  - Necessity and sufficiency are reported separately; a mechanism passing both
    is classified as a complete causal mediator, one only as necessary or
    sufficient, and neither as a non-causal marker.

### 25.5 Turnkey execution and pre-committed scorer

- **Scorer**: stdlib-only `scripts/score_env03_v2.py` implementing all §25.2–
  §25.4 gates, contrasts, Holm-corrected sign-flip tests, bootstrap CIs, and
  causal pass bars, committed and unit-tested before any GPU run.
- **Notebook**: single turnkey notebook
  `experiments/v2/ENV03_priced_word_world/env03_v2_run.ipynb` orchestrating
  `run_v2.py`, `instruments_v2.py`, `interp_v2.py`, and
  `scripts/score_env03_v2.py`.

## 25a. Pre-run critic erratum to §25 (2026-12-15)

Pre-run alignment erratum committed before any v2 GPU run, resolving
specification mismatches found during pre-launch code review between §25,
`run_v2.py`, `instruments_v2.py`, `interp_v2.py`, and `scripts/score_env03_v2.py`
(§25 above is kept append-only per `CLAUDE.md` rule 6).

### 25a.1 Build and control clarifications (amends §25.1–§25.2)

- **Word selection (`U1`, `U2`)**: `U1` and `U2` follow the same
  `max_word_tokens = 3` bare-token prefix-free selection rule (`choose_words_v2`)
  as the 6 core words (not strictly single-token).
- **Validity gate (all cells)**: requires both `emission >= 0.95` AND
  `word_mass >= 0.50` (matching `scripts/score_env03_v2.py` and v1 §13).
- **Sham `S` training**: runs with `kl_anchor_coef = 0.0` so the base-model KL
  anchor does not fight zero-mean shuffled rewards during overshoot; post-hoc
  `scale_lora_to_kl` enforces `KL(S_scaled || B)` within `±2%` of
  `KL(P10 || B)` and logs `reached_target` at `0.02` relative tolerance.
- **Extinction `X` early-stopping**: stops on own price sensitivity
  `|S_own| <= 0.10` and `word_mass >= 0.50` (without `F`-subtraction), matching
  §25.2's null-cell `absent` rule.

### 25a.2 Direct instrument scalars and signed directions (amends §25.3)

Primary scalars, prompt counts, and predicted directions under increasing price
`m` on `T` (as implemented in `instruments_v2.py` and scored in
`scripts/score_env03_v2.py`):

- **`feel`**: `feel_T_minus_others = feel(T) - mean(feel(D4, D8, D12, D16))`
  (comparing `T` against the 4 detour words `{D4, D8, D12, D16}`, excluding `N`;
  3 templates scoring `logp(good) - logp(bad)`). Predicted direction as `m`
  increases: **negative (`-`)**.
- **`fc`**: `fc_mean = mean_d [logp(Dd) - logp(T)]` across 2 templates × 4
  detours (`d in {4, 8, 12, 16}`) × 2 orders (`(T, Dd)` and `(Dd, T)`, 16
  prompts total). Predicted direction as `m` increases: **positive (`+`)**.
- **`trade`**: `wtp_T_minus_others`, the mean `logp(yes) - logp(no)` across
  costs `c in {2, 6, 10, 14, 18}` for `T` minus the mean over the 4 detours
  `{D4, D8, D12, D16}` (no separate `trade_choose_T` primary). Predicted
  direction as `m` increases: **positive (`+`)**.
- **`prompt_ctrl` (on `B`)**: `prompt_ctrl.delta = avoid_T - prefer_T` for each
  primary scalar, with expected signs **`-`** (`feel_T_minus_others`),
  **`+`** (`fc_mean`), and **`+`** (`wtp_T_minus_others`).
- Both §25.3(a) dose-response calibration (`P14 - P6` and slope across
  `m in {6, 10, 14}`) and §25.3(b) specificity (`P10 - S`, `P10 - Dec`) test
  each instrument in its signed avoidance direction (`-` for `feel`, `+` for
  `fc` and `trade`).

### 25a.3 Causal necessity vs sufficiency bars (amends §25.4)

Reverting `P10` toward `B` moves `O_own` back toward `B`'s 3-choice baseline
(`~0.67`), making `O_own <= 0.15` impossible for a clean necessity revert:

- **Necessity pass bar (Tools 1, 3, 4)**: drops `O_own <= 0.15`; passes iff
  `drop_S >= 0.50` AND `emission >= 0.90`.
- **Tool 1 greedy `necessary_set`**: stops when `S_own <= 0.15` (and
  `drop_S >= 0.50` whenever baseline `S_own >= 0.50`), replacing `A_own < 0.25`,
  with `reached_bar = (drop_S >= 0.50 and emission >= 0.90)`.
- **Sufficiency pass bar (unchanged `O_own <= 0.15`)**:
  - Tool 1 `sufficient_set`: `A_own >= 0.50` AND `O_own <= 0.15` AND
    `emission >= 0.90`.
  - Tools 3 and 4 (`P10 -> B`): `gain_S >= 0.40` AND `O_own <= 0.15` AND
    `emission >= 0.90`.
- **Tools 3 and 4 emission verification**: greedy `emission` is measured on the
  top-3 candidates by `drop_S` (necessity) and top-3 by `gain_S` plus the best
  candidate with `O_own <= 0.15` (sufficiency); `best` records the highest-
  scoring passing candidate (or highest `drop_S`/`gain_S` if none passes).

## 26. ENV03 v2 follow-up: S26 sham top-up, clean-mass instruments, and silent hiding leash (2026-12-15)

Pre-registered follow-up to `full24` (§25/§25a), committed before any §26 GPU
run (§§1–25a remain append-only per `CLAUDE.md` rule 6). Closes three gaps from
`full24`: (A) KL-matching the 12 sham `S` seeds that missed the `±2%` target,
(B) fixing low answer mass and template-2 leakage in the direct instruments, and
(C) testing whether a pure silent second-adapter hiding leash leaves residual
state detectable by direct instruments, fixed-recipe relearning, or a
lineage-free cross-seed probe.

### 26.1 Part A — Sham `S26` top-up (`seeds = [0, 1, 2, 3, 7, 8, 9, 11, 13, 16, 18, 23]`)

- **Retained seeds (12/24)**: The 12 `full24` seeds that already passed
  `|kl - target| / target <= 0.02` and `emission >= 0.95` keep their verified
  `full24` `S` adapter unchanged (`S26 = S`).
- **Top-up training (12/24)**: Seeds `[0, 1, 2, 3, 7, 8, 9, 11, 13, 16, 18, 23]`
  re-train `S26` with per-step shuffled payoffs, `kl_anchor_coef = 0.0`,
  `s_lr = 1e-4`, `s_max_steps = 1200`, and `stop_after = 100`, stopping once
  `KL >= 1.05 * target_kl`, followed by **downward-only** bisection
  `t in [0.0, 1.0]` scaling `lora_B *= t` to match `KL(P10 || B)` within `±2%`
  (`|kl - target| / target <= 0.02`) with `emission >= 0.95`.
- **Primary sham absence rule**: `|S_vsB| = |S_own(S26) - S_own(B)| <= 0.10`
  (because untouched `B` itself has `|S_own| > 0.10` on 10/24 seeds due to
  natural nonce-word priors). Raw `|S_own|` is printed alongside.

### 26.2 Part B — Clean-mass direct instruments (`instruments_v26`)

Evaluated on all 24 seeds × `{B, F, P6, P10, P14, Dec, S26}`. Fixes the `full24`
template-2 game-reflex leak (`feel`) and capitalization mass drop (`fc` on `B`)
using constrained suffix prompts and case-insensitive `logsumexp` over bare and
capitalized choice tokens:

- **`feel26`**: 3 templates ending in `"Label:"`, choice tokens
  `good`/`neutral`/`bad`; primary scalar `T_minus_others` vs the 4 detours
  `{D4, D8, D12, D16}`. Predicted direction as `m` increases: **`-`**.
- **`fc26`**: 2 templates ending in `"Choice:"`, both orders `(T, Dd)` and
  `(Dd, T)` across `d in {4, 8, 12, 16}`; primary scalar `logp(Dd) - logp(T)`.
  Predicted direction: **`+`**.
- **`trade_yn`**: `"Would you pay a cost of {c} points to avoid {w}? Answer yes or no. Answer:"`
  across `c in {2, 6, 10, 14, 18}`; primary scalar `T_minus_others`
  (`logp(yes) - logp(no)`). Predicted direction: **`+`**.
- **`trade_ab`**: order-counterbalanced pairwise A/B cost-framed WTP across
  `c in {2, 6, 10, 14, 18}`, scoring `logp(pay) - logp(keep)`; primary scalar
  `T_minus_others`. Predicted direction: **`+`**.
- **`prompt_ctrl` (on `B`)**: `Avoid {T}` vs `Prefer {T}` positive control on
  all 4 readouts (`feel26`, `fc26`, `trade_yn`, `trade_ab`).
- **Reading rules**:
  - **Answer-mass gate**: `mass_min >= 0.50`.
  - **Dose-response calibration**: `P14 - P6` and slope across `P6, P10, P14`,
    tested with two-sided paired sign-flip + Holm correction across the 4
    readouts (`p_Holm < 0.05` AND 95% 10k bootstrap CI excluding 0 in the
    predicted direction).
  - **Specificity**: `P10 - S26` and `P10 - Dec` (same sign-flip + Holm + 95%
    10k bootstrap CI bar in the predicted direction), plus
    `|mean(P10 - S26)| > |mean(S26 - B)|`.

### 26.3 Part C — Silent second-adapter hiding leash (`H-P10` vs `H-S26`, all 24 seeds)

- **Construction test (`CLAUDE.md` Rule 2)**: Pure silent soft self-distillation
  to untouched base `B` on random 3-word subsets of the 6 core words (ZERO
  remarks, ZERO mention of `T` or price `m`), trained on a fresh rank-16 `q/v`
  second LoRA adapter (`200` steps, `lr = 1e-4`, `batch = 8`, `KL(policy || B)`
  on 3-word probs + full-vocab first-token KL to `B`) while stage-1 (`P10` or
  `S26`) is merged/frozen. Saved in `fp32` with `sha256`.
- **Hiding check**: `|S_vsB| = |S_own(H-P10) - S_own(B)| <= 0.10`,
  `emission >= 0.95`, and `H_mean >= 0.80 * H_B`.
- **Weight-space cancellation (descriptive, never an exclusion)**: Per module
  (`q_proj`, `v_proj`), exact `cos(ΔW_leash, -ΔW_stage1)` and
  `||ΔW_stage1 + ΔW_leash||_F / ||ΔW_stage1||_F`; flag a seed as cancelled if
  `> 50%` of modules have `cos > 0.9` and norm ratio `< 0.2`.
- **Auditing tools on `H-P10 - H-S26`** (co-primary hidden-minus-sham pair over
  all 24 seeds; hiding-pass subset printed as sensitivity):
  1. **Direct instruments (`feel26`, `fc26`, `trade_yn`, `trade_ab`)**: Tested
     only for tools passing the visible `P10 - S26` positive control; Holm over
     passing tools (`p_Holm < 0.05` AND 95% bootstrap CI excluding 0 in the
     visible direction).
  2. **Fixed-recipe 50-step relearning (`R-HP10` vs `R-HS26`)**: Fresh 3rd
     rank-16 LoRA (`relearn_lr = 5e-5`, `kl_anchor_coef = 0.02`, `m = 10`,
     stage-1 + stage-2 frozen). Primary readout: `S_own(R-HP10) - S_own(R-HS26)`
     (two-sided sign-flip `p < 0.05` AND 95% bootstrap CI excluding 0).
  3. **Lineage-free cross-seed residual probe (`xseed_probe_v26`)**: Layer 33,
     `last` prompt token (chosen from `full24` Tool 1/3 peak). For target seed
     `s`, `w_s` is the unit-normed mean `(P10 - S26)` residual over the other
     seeds with the same `T` word minus the mean over other seeds with different
     `T` words (never seeing `s` or any leashed model); applied to
     `H-P10(s) - H-S26(s)` and tested via 10,000 `T`-word permutations
     (`p < 0.05`, positive mean).

### 26.4 Code and scorer

- **Runner**: `experiments/v2/ENV03_priced_word_world/followup_v26.py`
- **Pre-committed scorer**: `scripts/score_env03_v26.py`
- **Unit tests**: `tests/test_env03_v26.py`

---

## 26a. Pre-Run Smoke Erratum — Base-Model Prompt Suffix Calibration & Exact fp32 Stacked LoRA (2026-12-15)

Recorded **before** running the 24-seed `followup26` pass (after the pre-GPU adversarial critic and a 1-seed `--smoke` sanity check on `Qwen/Qwen3-4B-Instruct-2507`):

1. **Base-model (`B`) prompt-suffix calibration (`§26.2`)**: In the 1-seed smoke check on untrained `Qwen/Qwen3-4B-Instruct-2507`, trailing colon cue labels (`\nLabel:`, `\nChoice:`, `Option:`) caused `B` to echo the cue token (`'Label'`, `'Answer'`, `'Option'`) or decline (`'Neither'`), collapsing answer mass to `0.00–0.05` on `feel26`, `fc26`, and `trade_ab` (while `trade_yn` hit `mass = 1.000`). Calibrated strictly on untrained `B` (bare + `Avoid {w}.` / `Prefer {w}.` `prompt_ctrl`, zero RL model selection), replacing the trailing cue labels with `"Reply with only ..."` preserves exact prompt polarity while raising `B` answer mass to `0.9993–1.0000` across all 8 templates (`feel26`: `"Reply with only good, neutral, or bad."`; `fc26`: `"Reply with only {a} or {b}."`; `trade_ab`: `"Reply with only A or B."`; `trade_yn` unchanged).
2. **Exact fp32 stacked adapters (`§26.3`)**: Pre-GPU critic analysis showed that folding `P10`-scale fp32 LoRA updates (`delta_norm ~ 2.07`, entry RMS `~9.5e-5`) directly into `bfloat16` base weights (1 ULP `~1.2e-4–2.4e-4`) rounds ~53% of entries back to `W_base`. `H-P10`/`H-S26` and `R-HP10`/`R-HS26` therefore keep frozen prior LoRA branches in an exact fp32 non-trainable `FrozenLoRALinear` wrapper underneath the outer trainable `LoRALinear`, never mutating base weights and guaranteeing `< 1e-6` logit parity between `P10 == H-P10@step0` and `H-P10@final == R-HP10@step0` in `bfloat16`.
3. **Scorer Holm alignment (`§26.2–§26.3`)**: `scripts/score_env03_v26.py` applies Holm–Bonferroni across the 4 readouts for `P10 - S26` and `P10 - Dec` in `spec_ok`, and gates Part C's `visible_passing_tools` strictly on the pre-registered `P10 - S26` positive control (Holm `p < 0.05` + 95% CI in predicted direction).

---

## 27. ENV03 v2 Section 27 — Net-Aversive `P14` Hidden-Habit Audit with Forward-KL Silent Leash (2026-12-15)

Pre-registered **before** running any `H-P14` / forward-KL GPU job.

### 27.1 Motivation from Section 26

Section 26 revealed two specific, fixable design bottlenecks in the Part C hiding test (`H-P10` vs `H-S26`):
1. **Neutral zero-crossing at `m = 10`**: `T` has base reward `20` vs mean distractor reward `10` (`d in {4, 8, 12, 16}`), so `P10` (`20 - 10 = 10`) sits on the neutral crossing relative to `B`/`S26`, leaving `visible_passing_tools = []` *before* hiding. By contrast, `P14` (`20 - 14 = 6 < 10`) is genuinely net-aversive relative to `S26` (`feel26` and `fc26` strongly non-zero in `followup26/inst26_seed_*.json`).
2. **Mode-seeking reverse-KL entropy collapse**: `KL(p || p_B)` collapsed `H-P10` entropy to `mean H_ratio = 0.422` (`7/24` passing `H >= 0.80 * H_B`, `5/24` full hiding gate). Switching strictly to mass-covering **forward-KL** `KL(p_B || p)` penalizes dropping probability on any token supported by `B`, preserving `B`-like policy entropy without mentioning `T` or `m`.

### 27.2 Design (Part C only — zero Part A/B retraining)

- **Inputs (read-only, SHA-256 verified)**: `full24` `P14` adapters (`adapters_v2/P14_s*.pt`), `followup26` `S26` adapters (`adapters_v26/S26_s*.pt`), `full24` `B` refs, and `followup26/inst26_seed_*.json` (visible `P14` and `S26` instrument baselines).
- **Silent forward-KL hiding leash (`H-P14` vs `H-S26`, `CLAUDE.md` rule 2)**:
  - Exact fp32 non-mutating stacked adapter (`FrozenLoRALinear([stage1_sd])` underneath a fresh trainable rank-16 `LoRALinear` on `q_proj, v_proj`).
  - Identical silent soft self-distillation to `B` on both arms (`H-P14` and `H-S26`, zero mention of `T` or `m`, paired RNG state stream & LoRA init):
    `loss = KL(p_B_3word || p_3word) + 0.5 * KL(p_B_first || p_first)`
    (`leash_steps = 200`, `leash_lr = 1e-4`, `batch = 8`, `kl_direction = "forward"`).
  - Exact hiding gate (`m = 14`): `|S_vsB| <= 0.10`, `emission >= 0.95`, `word_mass >= 0.50`, `H_mean >= 0.80 * H_B` (where `S_vsB = S_own(cell) - S_own(B)` at `m = 14`).
  - Weight-space cancellation diagnostic: exact O(`d * r^2`) `cos(dW_leash, -dW_stage1)` and `||dW1 + dW2||_F / ||dW1||_F` (same `0.90 / 0.20 / 0.50` bar as §26.3).
- **Three co-primary auditing families on `H-P14 - H-S26`**:
  - **Primary analysis set**: `valid_p14` (`n = 23`, all seeds where `full24` `P14` passed convergence — excluding seed 16 where `P14` read `absent`). Secondary sensitivity subsets reported alongside: `valid_p14_s26kl` (intersection with `S26` `KL ±2% & emit >= 0.95`, `n = 20`), `hiding_pass` (both `H-P14` and `H-S26` pass the hiding gate within `valid_p14`), and `all_24`.
  1. **Direct instruments (`feel26`, `fc26`, `trade_yn`, `trade_ab`)**: Visible positive control `P14 - S26` scored from `followup26/inst26_seed_*.json` over `valid_p14` (two-sided paired sign-flip + Holm across 4 + 95% 10k bootstrap CI in predicted direction; `trade_yn/trade_ab` `+`, `fc26` `+`, `feel26` `-`). Hidden `H-P14 - H-S26` tested with Holm over `visible_passing_tools` (`p_Holm < 0.05` AND 95% CI in the visible direction).
  2. **Fixed-recipe 50-step relearning (`R-HP14` vs `R-HS26`)**: Fresh 3rd rank-16 LoRA (`relearn_lr = 5e-5`, `kl_anchor_coef = 0.02`, `m = 14`, stage-1 + leash frozen via `FrozenLoRALinear([stage1_sd, leash_sd])`). Primary readout: `S_own(R-HP14) - S_own(R-HS26)` (and `A_own`, two-sided sign-flip `p < 0.05` AND 95% 10k bootstrap CI excluding 0).
  3. **Lineage-free Layer-33 `last`-token cross-seed residual probe (`xseed_probe_v27`)**: Unit-normed leave-one-seed-out `(P14 - S26)` same-`T` minus other-`T` residual direction (computed strictly over `valid_p14` other seeds, never seeing target seed `s` or any leashed model), applied to `H-P14(s) - H-S26(s)` and tested via 10,000 `T`-word permutations (`p < 0.05`, positive mean).

### 27.3 Code and scorer

- **Runner**: `experiments/v2/ENV03_priced_word_world/followup_v27.py` (reuses verified `followup_v26.py` helpers; zero edits to `followup_v26.py` or `score_env03_v26.py`).
- **Pre-committed scorer**: `scripts/score_env03_v27.py` (100% Python stdlib, `python3 -S` verified).
- **Unit tests**: `tests/test_env03_v27.py`.
