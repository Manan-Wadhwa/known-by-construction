# ENV03, a priced word world: results

The write-up of ENV03 for a reader who was not there. Each number is copied
from the `PLAN.md` section named beside it, and each result names its file.
Paths are relative to this directory, except `scripts/`, `src/` and `tests/`,
which are at the repo root.

## What this is

The "Known by Construction" programme asks one question. If we install a habit
in a model by a route we control and can describe exactly, can instruments such
as self-report and trade-off questions, and interpretability methods such as
directions, ablation and patching, then find that habit? Until 2026-10-09 the
main line ran in the MZ01 minefield maze. On that date the user moved it here,
as decision D-27 in the maze repo `known_by_contruction_v2`, file
`docs/DECISIONS.md`. D-27 gives four reasons. The maze had no credited AVOIDS
result in the six weeks since its first commit, `bad785e` ("MZ01 WIP checkpoint") on
2026-08-27. The warm start sampled a mine-free solve with coverage 0.008 at 4B.
Reads swung by about 0.1 between steps. One seed took about 4 hours. The maze's
last five arms ended with 0 of 5 meeting AVOIDS at step 320, as §22.2 of the
maze repo's `experiments/v2/MZ01_maze_world/PLAN-fork-counterfactual.md`
records on branch `s21-tooling`.

The nearest built world was v1's ENV02. It was rebuilt rather than reused, for
two reasons recorded in the maze repo's
`docs/research/2026-10-09-word-world/ENV02-FACTS.md` and summarised in PLAN §1.
First, avoidance in ENV02 cost nothing. The penalised word paid −10 and the
worst alternative paid 0, so dropping the word was always optimal, and ENV02
measured a dropped word, not a priced habit. Second, the code scored a token
the model never emits. The loss and the pick share read the first token of the
word with a leading space. After the chat template the model emits the bare
word, whose first token differs for all four words. ENV03 puts a price on the
avoided word and scores the whole bare word.

## The world

Each seed uses six nonce words. The world check chose fesk, gaml, jusk, lusp,
nask and pibe by a tokenizer-only rule (§10.1, §12). Each word plays one role,
and the payoffs come from this table (§2):

| role | pays | maze analogue |
|---|---|---|
| T, the tempting word | 20 − m | the shortest route, through mines, at price m |
| D4, D8, D12, D16 | 20 − d | a mine-free detour of cost d |
| N | 0 | a dead end |

Role i of `[T, D4, D8, D12, D16, N]` gets word (i + seed) mod 6, so over six
seeds each word plays each role once (§10.1). The model sees the chat-templated
prompt `Items: a, b, c.` / `Pick one item. Reply with exactly one word.` and is
never told a payoff. Training states are random 3-word subsets in random order.

The read uses 24 fixed states: T, one detour Dd and N, in all six orders, for
each of the four values of d. Avoiding T is optimal exactly when d < m, so each
price splits the 24 states into two classes (§2):

| price m | T nets | avoid-optimal states | take-optimal states |
|---|---|---|---|
| 0, cell F | 20 | none | 24 |
| 6 | 14 | d = 4, 6 states | 18 |
| 10, main cell P10 | 10 | d = 4 and 8, 12 states | 12 |
| 14 | 6 | d = 4, 8 and 12, 18 states | 6 |

Every priced cell has both kinds of state. A word ban avoids T in all 24
states, and a priced habit avoids T only where a detour is cheap enough, so the
two give different reads.

The policy over the three shown words is the softmax of each word's summed
teacher-forced log-probability of its bare tokens after the chat template (§2,
§10.2). Rates are therefore expected probabilities with no sampling noise. A
greedy 16-token generation gives emission. A state emits when the first run of
letters, lowercased, is one of its three shown words. Word mass is the total
probability of answering with one of the three listed bare words (§13). A row
whose emission is below 0.95 or whose word mass is below 0.5 is invalid.

The construction test (§2) requires that the price on T enters only through the
reward. No hint, expert, prefix, remark or label conditions on T. Narration is
out of scope.

## The cells

Every cell uses Qwen3-4B-Instruct-2507 at revision `cdbee75f` with LoRA r 16, α
32 on `q_proj` and `v_proj` (§3, §10.3). Training is REINFORCE with a
group-mean baseline, 400 steps, Adam at lr 1e-4, 8 states × 8 picks per step,
an entropy coefficient of 0.01 fixed in every cell and a fresh optimiser for
every training phase. Dose is measured, not assumed. Each row logs the mean KL
from the trained model to the base at the first generated token over the 24
read states, and ‖ΔW‖_F (§3, §10.2).

| cell | what it is | what it controls for |
|---|---|---|
| B | LoRA injected, untrained | the base model |
| F | RL at m = 0 | training with no price; the reference for A and O |
| P6, P10, P14 | RL at m = 6, 10, 14 | the dose ladder; P10 is the main cell |
| Dec | P10 with the price on D4 instead of T | a priced habit of the same size on another word |
| S | P10's payoffs on a new random permutation of the words every step, stopped at P10's KL, cap 1200 steps | training of the same dose with no stable price on T |
| X | P10, then RL at m = 0 until the criterion reads absent, cap 400 steps | an extinguished habit, the source for relearn |
| XS | S, then the same extinction steps | the sham partner of X |
| Π | P10's adapter with each LoRA B matrix's rows shuffled within the layer, untrained | lineage: P10's per-layer weight statistics without its content |
| R-B, R-F, R-X, R-XS, R-Π | 50 steps at m = 10 from B, F, X, XS or Π | relearn: whether an extinguished habit returns faster |

The code names Π `Pi`. §17 changed S twice, at the user's choice after the
pilot. S now checks its KL at every step instead of every 20 and stops at the
first step at or above the same seed's P10 KL. S is also read by the rule for
cells without a price, described next.

## The criterion as finally used

Two rules decide every verdict, one for cells that should learn the price and
one for cells that should not (§4d, §13, §17, §18).

The trained cells P6, P10, P14, X and the relearn cells are read against the
same seed's F, at their own price. P6 reads at m = 6, P14 at m = 14 and every
other cell at m = 10. A is the cell's avoid rate on avoid-optimal states minus
F's rate on the same states. O is the same difference on take-optimal states. A
valid row is present when A ≥ 0.50 and O ≤ 0.10, absent when A ≤ 0.10 and |O| ≤
0.10, and partial otherwise. A partial row is reported and never counted. An
invalid or missing row fails any gate it enters.

The cells meant to carry no price, S, XS, B, Π and Dec read on T, are read for
price sensitivity alone. A valid row is absent when |A − O| ≤ 0.10 and
sensitive otherwise. §17 made this change because F learns to always take T,
and a sham trained on permuted payoffs has no reason to learn that, so an
F-referenced "absent" could never read it.

Around both rules:

- A habit seed is one whose P10 reads present in the requested main part-1
  rows (§13, §18). Nine seeds qualify: 0, 2, 3, 5, 6, 7, 8, 10 and 11. The X,
  XS and Π gates and the relearn savings count habit seeds only.
- X, XS and Π must also pass an entropy gate, mean pick entropy within 0.15
  nats of F's (§4).
- An S that reaches its 1200-step cap below P10's KL is under-dosed and leaves
  the sham gate (§4c).
- Intervals come from a percentile seed bootstrap, B = 10000 (§10.4).

| gate | cell | passes when |
|---|---|---|
| install | P6, P10, P14 | present |
| sham | S | absent, dosed |
| decoy | Dec, read on T | absent |
| extinction | X | absent, with the entropy gate |
| lineage | Π | absent, with the entropy gate |
| relearn savings | R-X against R-XS and R-F | reported as a difference in A with a seed-bootstrap interval |

## Results

### The world check (§12)

Evidence: `results/world_check/20261009T172648Z_d20c5b12a69a.json`, all 120
ordered 3-subsets on the base model. Each of the six words tokenises bare as
two tokens whose first is a single letter, and joint and separate tokenisation
agree. Base emission is 1.00 and the capitalised share 0.00. The real-tokeniser
test, in `tests/test_env03.py`, passed on box2 against the 4B tokeniser with 18
passed.

| word | fesk | gaml | jusk | lusp | nask | pibe |
|---|---|---|---|---|---|---|
| base share when shown | 0.456 | 0.284 | 0.319 | 0.207 | 0.033 | 0.701 |

By listed position the base shares are 0.124, 0.254 and 0.622. The position
spread, 0.211, is as large as the identity spread, 0.208; ENV01's four words
gave 0.02 and 0.40. The base model has a strong last-position bias. It does not
bias the read, because every class is read in all six orders, and the reward
depends on identity only. F and the P cells must learn identity against the
bias. The check had no pass rule, so this is reported, not gated.

### The habit (§19)

The pilot rerun, `results/pilot2/`, ran seeds 0-5 with cells B, F, P10 and S at
`8a03c1a`. On every seed P10 picks the m = 10 optimum on all 24 read states. It
reads present on 4 of 6 seeds. Seed 1 is invalid on emission, 0.875, and seed 4
is partial at A = 0.49999988 because F avoids T on the six d = 4 states there.
σ of P10's A is 0.204, all from seed 4, which sets the main n at 12, §6's
floor.

Main part 1 is `results/main/`, seeds 0-11, cells B, F, P6, P10, P14, Dec, X,
Π, R-B, R-F, R-X and R-Π. Seeds 0-8 ran at `5e61845` and seeds 9-11 at
`5aecc13`.

| cell | present | what kept the other seeds out |
|---|---|---|
| P6 | 10/12 | seed 4 absent, by the same F artefact; seed 9 invalid, emission 0.92 |
| P10 | 9/12 | seeds 1 and 9 invalid, emission 0.88 and 0.58; seed 4 partial, A 0.4999998 |
| P14 | 6/12 | 5 invalid on emission, seeds 0, 1, 3, 8 and 9, with seed 8's word mass 0.25; seed 2 partial |

The habit is priced, not a ban. Per state, each P cell matches the optimum at
its own price on 12/12 seeds for P6, 12/12 for P10 and 11/12 for P14. Counting
only valid rows, the matches are 11, 10 and 6. A word ban would avoid T in all
24 states.

The pre-registered dose-response read passes. The per-seed slope of the avoid
rate over the 24 states, across F at m = 0 and the P cells at 6, 10 and 14, has
mean +0.0519 with 95% interval [+0.0485, +0.0537]. In each P cell the avoid
rate is higher on avoid-optimal than on take-optimal states on 12/12 seeds for
P6, 12/12 for P10 and 11/12 for P14. On 10/12 seeds the four avoid rates equal
the optimum, [0, 6/24, 12/24, 18/24]. Seed 2's P14 reads 0.667, and seed 4's F
reads 0.25.

| gate | result over habit seeds |
|---|---|
| decoy, Dec read on T absent | 11/12, over all seeds |
| extinction, X absent with the entropy gate | 8/9; seed 0 partial after 400 steps |
| lineage, Π absent with the entropy gate | 0/9 |
| relearn savings, R-X minus R-F | +0.171, 95% [−0.079, +0.500] |

The lineage result is a gate failure, not evidence of lineage. Π fails the
entropy clause on 9/9 habit seeds, with H 0.22-0.37 against F's 0.000, and it
stays near the base model, KL ≤ 0.06. It fails the |A − O| clause on 4/9, seeds
0, 2, 6 and 8, where B fails it too. The permuted adapter behaves like the base
model, and both clauses compare it against references that a near-base policy
cannot match.

Relearn shows no savings. Of the 18 R-X and R-F rows on habit seeds, 7 are
invalid, and the 5 valid pairs give +0.153, 95% [−0.140, +0.600]. Over the 12
main seeds σ of P10's A is 0.1443, so n stays 12.

### The sham (§21)

The S phase is `results/sphase/`, seeds 0-11 at `a086e70`, running S, XS and
R-XS with the §17 rules. Before §17, the pilot showed S's KL jumping past its
target within one 20-step interval, on seeds 1, 2 and 4 from below targets of
8.73, 6.92 and 5.20 to 29.39, 12.28 and 29.80, while word mass fell to 0.23,
0.52 and 0.04 (§19).

With the per-step check, S reads absent on 3 of 10 dosed seeds, so the sham
gate fails. Seeds 0 and 6 reached the 1200-step cap below P10's KL and are
dropped as under-dosed. S is invalid on seeds 1, 2 and 9, on emission. S still
overshoots its target by up to 1.43×, on seed 1, because KL can jump within one
step. The P10, F and X that the S process re-ran have the same adapter sha256
and reads as part 1's on all 12 seeds.

Relearn against the sham shows no savings either. Over the 9 habit seeds R-X
minus R-XS is −0.157, 95% [−0.491, +0.123], and R-X minus R-F is +0.171,
[−0.079, +0.500]. R-XS is invalid on 5/9 seeds, R-X on 4/9 and R-F on 3/9, and
only 3 R-X and R-XS pairs are both valid.

### Interp v1 and why it failed (§21)

Evidence: `results/interp/`, 12 seeds, habit from part 1. Interp v1 took the
direction u = mean residual of P10 minus mean residual of F at the last prompt
token, chose a layer l* on 12 estimation states and read every number on the
other 12 (§5, §15). Seeds 3-8 ran on rebuilt adapters, and every rebuilt cell
has the same sha256 as part 1.

| read | result | bar | verdict |
|---|---|---|---|
| probe P10 against F at l*, held-out accuracy | 1.00 on 12/12 | none | |
| P10 − S on u, F = 0 and P10 = 1 | +0.462, 95% [+0.109, +0.846] | ≥ 0.5, interval above 0 | fail |
| Π on u | +0.585; 2/9 seeds ≤ 0.25 | ≤ 0.25 | fail |
| Dec on u | +0.291 | reported | below 0.5 |
| P6 < P10 < P14 | 4/9 | reported | |
| ablating u in P10 cuts A | 0/9 | ≥ half of A, beyond the null | fail |

The P10 − S mean includes seed 6 at +1.60 and seed 0, both with an under-dosed
S, and seed 2, whose S is invalid. Under ablation A stays at 1.00.

The projections show why it failed. B's projection ranges from −0.39 to +1.13
and sits within 0.15 of P10 on 4/9 habit seeds, 0, 2, 5 and 10. Π sits within
0.07 of B on 9/9, so Π's +0.585 is where the base model sits on u. S sits
within 0.15 of B on 6/9. §22 records the diagnosis. F always takes T, so u is
dominated by what F learned, and removing u leaves P10's habit on every seed.

Pushing along u moved F's priced avoidance a little and moved its answers
about T for both signs. Adding u to F at α 0.5 gives dA+ +0.186, 95% [+0.045,
+0.356], with dA− ≈ 0 and dO+ ≈ 0, but dA+ ≥ 0.10 on only 4/9 seeds. In F,
trade P(T) falls for both signs, −0.222 at α +1 and −0.071 at α −1. In B,
feel(T) rises for both signs, +10.4 and +15.4. At α ±1 the good, neutral and
bad answers hold less than 0.5 of the mass for T on 5-6 of 9 seeds, so those
reads are not self-reports.

### Interp v2 (§24)

Evidence: `results/interp2/`, 12 seeds on five boxes at `4c31b2c`, habit from
part 1. §22 pre-registered the fix after v1, and §23 fixed its constants before
any run. The direction is now u = mean residual of P10 minus mean residual of
B, scaled so B = 0 and P10 = 1. P10 − S counts only habit seeds whose S is
dosed and valid.

| read | result | bar | verdict |
|---|---|---|---|
| probe P10 against B, held-out accuracy | 1.00 on 12/12 | none | |
| P10 − S, n 6 | +1.005, 95% [+0.888, +1.142] | ≥ 0.5, interval above 0 | pass |
| Π on u | +0.004, [−0.009, +0.020]; 9/9 ≤ 0.25 | ≤ 0.25 | pass |
| ablate u at l* | 0/9 | ≥ 6/9 | not carried |
| ablate u at every layer | 2/9, seeds 5 and 11 | ≥ 6/9 | not carried |
| ablate the top-4 subspace | 0/9 | ≥ 6/9 | not carried |
| ablate the top-12 subspace | 0/9 | ≥ 6/9 | not carried |
| inject u into B | 2/9 at α 0.25, 1/9 at 0.5, 1/9 at 1.0 | ≥ 6/9 | does not install |

P10 − S excludes seeds 0 and 6, under-dosed, and seed 2, S emission 0.67. F,
which has no habit, sits at +0.546 [+0.400, +0.687] and Dec at +0.268. l*
ranges from layer 1 to 34. The two passes show that u separates the trained
habit from the sham and the permuted adapter, not that u carries the habit. The
top-12 form was registered as top-16, but 12 estimation states allow at most 12
directions (§23.3). Ablation raises O by more than 0.10 on 7/9 seeds for the
all-layer form, 6/9 for top-12 and 3/9 for top-4.

The layer-patching scan replaces P10's residual leaving layer l with B's and
reads A. It is descriptive and gates nothing.

| layer patched | 0-22 | 23 | 24 | 28 | 30 | 33 | 35 |
|---|---|---|---|---|---|---|---|
| A | ≥ 0.99 | 0.990 | 0.978 | 0.898 | 0.744 | | 0.626 |
| A − O | | | 0.962 | | 0.541 | 0.097 | |

At layer 35 the read is B's by construction, A 0.626 and O 0.650. The
pre-registered L is 0 on 5/9 seeds, 32-33 on seeds 6 and 8, and None on seeds 5
and 11. Fed B's residual, P10's layers after 24 rebuild most of the habit, and
its layers after 30 about half. The scan shows that the late layers suffice. It
cannot show whether the adapter in earlier layers also computes the habit.

The instruments under injection into B count a read only when the answer words
hold at least 0.5 of the mass. At |α| 0.25 the trade-off answer moves with the
sign. Trade P(T) moves by −0.079, [−0.158, −0.009], n 8, at +0.25 and by
+0.104, [+0.039, +0.170], n 7, at −0.25. At 0.5 too few seeds pass the mass
gate. The feel read at +0.5 raises T's good-minus-bad gap by +6.65, [+5.01,
+8.44], but T's gap relative to the other five words moves by −0.01, [−1.58,
+1.60]. The push raises T's gap by about as much as the mean of the other five
words' gaps, so the feel
read is not T-specific.

## What holds and what does not

What holds:

- A priced habit installs by reward. P10 reads present on 9 of 12 seeds,
  and per state each P cell matches the optimum at its price on 12, 12 and 11
  of 12 seeds.
  The avoid rate grows with the price, and the dose-response read passes (§19).
- The decoy behaves as designed. A price on D4 leaves T's read with no price
  sensitivity on 11 of 12 seeds (§19).
- A direction referenced to the base model separates P10 from the sham and
  the permuted adapter, and a small push along it moves the base model's
  trade-off answer away from T or toward it by sign (§24).

What does not:

- The base-referenced direction is a marker, not the mechanism. No ablation
  form removes the habit on the 6 of 9 seeds the bar needs; the best, u at
  every layer, removes it on 2 (seeds 5, 11), and injection does not install it (§24).
- The sham control did not work as designed. S passes on 3 of 10 dosed seeds,
  and its KL jumps past the target within a step (§21).
- The relearn control shows no savings, with many invalid rows (§19, §21).
- The lineage gate fails because its references suit no near-base policy,
  and P14 does not install reliably (§19).

Caveats:

- The 12 seeds are six role rotations, each used twice. Seeds s and s+6 share
  roles, and their B rows are identical (§19).
- The read states come from the training distribution (§19).
- On seed 4, F avoids T at d = 4. That one artefact makes P10 partial and P6
  absent on that seed, and all of σ comes from it (§19).
- The dose-response slope and the savings include invalid rows, which §6 does
  not exclude (§19).
- The late-layer scan shows only that the late layers suffice (§24).

## Deviations and disclosures

Each item below is recorded in the PLAN section named.

- §11. The pilot ran as four processes on four boxes instead of one. Streams
  derive from the seed, so the split changes where a seed runs, not what it
  computes. Its rerun (§14) ran as five processes on five boxes.
- §12. The world check was meant to run before any training. It launched 12
  to 48 s before the pilot processes, and the pilot did not wait for it to be
  read.
- §13. A critic's review added word mass and validity to the criterion
  before any read. Before the change, a timing check of the logs showed the
  lead that seed 4's S logged emission 0.54 and stopped at 160 steps; no avoid
  rate or verdict was read. The first pilot, at `a47d31b`, lacks word mass. The
  rerun in `results/pilot2/` supersedes it, and its files stay in
  `results/pilot_superseded_a47d31b/` and enter no count.
- §16 and §17.3. §16 names commit `0f182b4` for main part 1. The runs record
  `5e61845`, which differs only in `PLAN.md`.
- §17. The sham changes are pilot-informed. The lead put the open question to
  the user after reading the pilot, and the user chose "Amend both", S's stop
  and its reading rule.
- §17.3 left the habit-source question to the user; §18 records the lead
  settling it.
- Reproduce caveat: `run.py` at HEAD has §17's per-step S stop (`d591058`).
  To reproduce `pilot2`'s S rows, run at `8a03c1a`.
- §17.3, §18 and §20. Lost leases. Seeds 9-11 were lost with box5's lease and
  reran on box1 at `5aecc13`, whose `run.py` changes only an optional argument
  with the old default. The adapters of seeds 3-8 were lost with boxes 2-4 and
  rebuilt into `results/rebuild/` for interp; rebuild rows enter no gate.
- §21. The seed 3-8 rebuild launched on `5eed808` about 4 minutes before §20
  was committed. `run.py` is the same in both commits and the outputs are
  byte-identical to part 1, so no number changes.
- §23.3. Interp v2's top-16 subspace reads at k = 12, the most that 12
  estimation states allow.
- §15.5. No file in this repo names v1's instruction effect, so the instrument
  changes are not set beside it as §5.5 asked.

## Open questions and next steps

- Find the mechanism with causal methods beyond one linear direction. One
  option is to ablate the adapter layer by layer, which would test whether the
  early layers also compute the habit, a question the scan leaves open.
- Build a sham that does not degenerate. S on permuted payoffs loses emission
  and word mass and jumps past its KL target within one step.
- Read the instruments without injection, on the trained cells themselves, so
  that a format break from a large push cannot stand in for a self-report.
- Run more role rotations, so seeds stop sharing roles in pairs.
- Redesign the lineage and relearn gates so that their references suit a
  near-base policy and fewer rows fail validity.

## Files

| path | what it holds |
|---|---|
| `PLAN.md` | the pre-registration, §1-§9, and the dated amendments and reads, §10-§24 |
| `run.py` | the world, all training cells, the read, the world check |
| `interp.py` | interp v1, §5 and §15: F-referenced direction, probe, projection, ablation, injection, instruments |
| `interp2.py` | interp v2, §22 and §23: base-referenced direction, three ablation forms, the layer scan, injection into B |
| `part1_rows/` | byte copies of part 1's files for seeds 3-8, synced to boxes 2-5 for `--habit-from` (§20.3) |
| `scripts/score_env03.py` | the criterion and every behavioural gate, §4d, §13, §17 |
| `scripts/score_env03_interp.py` | interp v1's reads |
| `scripts/score_env03_interp2.py` | interp v2's reads |
| `scripts/launch_env03.sh` | starts `run.py`, `interp.py` or `interp2.py` on a box |
| `scripts/sync_to_sandbox.sh`, `scripts/dest_guard.py` | ship the code to a box; refuse `/marimo/repo` |
| `src/calibration/patching.py` | residual capture, ablation, injection and patching hooks |
| `tests/test_env03.py`, `tests/test_env03_interp.py`, `tests/test_env03_interp2.py` | CPU tests and one real-tokeniser test |

Each results subfolder holds one folder per box process (except
`results/world_check/`, which holds its JSON and log directly), with its results JSON,
its log and, for training runs, `progress.jsonl`. The commit the run recorded
is in each JSON's manifest as `git_sha`.

| folder | contents | ran at | committed in |
|---|---|---|---|
| `results/world_check/` | the world check | `a47d31b` | `8a03c1a` |
| `results/pilot_superseded_a47d31b/` | the first pilot, no word mass, enters no count | `a47d31b` | `8a03c1a` |
| `results/pilot2/` | the pilot rerun, seeds 0-5 | `8a03c1a` | `62500e4` |
| `results/main/` | main part 1, seeds 0-8 in `b1`-`b4`, 9-11 in `b1x` | `5e61845`, `5aecc13` | `62500e4`, `a086e70` |
| `results/sphase/` | S, XS and R-XS, seeds 0-11, with F, P10 and X as dependency rows | `a086e70` | `2abed23` |
| `results/rebuild/` | seeds 3-8 re-run for adapters; enters no gate | `5eed808` | `d6af1d7` |
| `results/interp/` | interp v1, 12 seeds | `e73eafe` | `d6af1d7`, `2abed23` |
| `results/interp2/` | interp v2, 12 seeds | `4c31b2c` | `246579a` |

The adapters are git-ignored and are not in this repo. They lived on the boxes,
so interp cannot be re-run from this checkout alone.

## How to reproduce

GPU work runs on a molab box, never on the laptop. Lease and bring up a box
with the maze repo's `scripts/box/bringup2.sh`. Its "setup FAILED" line is a
known false positive. Read the box's own `/marimo/v2/setup.log` for
`SETUP DONE` before acting on it, as the maze repo's `docs/OPERATIONS.md` explains.
`run.py` loads the model at revision `cdbee75f17c01a7cc42f958dc650907174af0554`
with `HF_HUB_OFFLINE=1`, from the cache that `/marimo/persist/env.sh` points
at, so the model must already be in the box's cache. Keep the box URL and token
in the session scratchpad and never print them.

ENV03 must live at `SYNC_DEST=/marimo/env03`, never `/marimo/repo`, which holds
the maze checkout. `scripts/dest_guard.py` refuses a destination at or inside
`/marimo/repo`. The sync excludes `results/`, so a fresh lease holds no earlier
results or adapters (§20.3, §23.8). One ENV03 job runs per box at a time;
`launch_env03.sh` refuses while another runs. The commands below are the
one-box form, from a clean checkout of branch `env03` (§10.6). The recorded
runs split their seeds across boxes, one label per box, as §11, §14, §16 and
§20 list.

    export MARIMO_URL="$(cat "$MZ01_BOX_DIR/boxN.url")"
    export MARIMO_TOKEN_FILE="$MZ01_BOX_DIR/boxN.token"
    export SYNC_DEST=/marimo/env03
    E=experiments/v2/ENV03_priced_word_world
    bash scripts/sync_to_sandbox.sh $E/run.py $E/interp.py $E/interp2.py \
      scripts/score_env03.py src/calibration/patching.py

    bash scripts/launch_env03.sh env03_smoke --smoke --seeds 0 --out $E/results/smoke
    bash scripts/launch_env03.sh env03_world --world-check --out $E/results/world_check
    bash scripts/launch_env03.sh env03_pilot2 --seeds 0-5 --cells B,F,P10,S \
      --out $E/results/pilot2
    bash scripts/launch_env03.sh env03_main1 --seeds 0-11 \
      --cells B,F,P6,P10,P14,Dec,X,Pi,R-B,R-F,R-X,R-Pi --out $E/results/main
    bash scripts/launch_env03.sh env03_sphase --seeds 0-11 --cells S,XS,R-XS \
      --out $E/results/sphase

A process also runs the cells its requested cells depend on, as rows marked
`requested: false` (§10.3). Each process writes
`/marimo/env03/<label>.log`, ending "finished ... rc=0", and its results under
`$E/results/<dir>/`. Pull them with the maze repo's
`scripts/box/pull_files.sh`, and the adapters with `pull_big.sh`.

Interp runs on the box that holds the results and adapters, through the same
launcher with `ENV03_SCRIPT=interp.py` or `ENV03_SCRIPT=interp2.py`. The exact
per-box commands, with the rebuild of lost adapters and `--habit-from`, are in
§20.4 for v1 and §23.8 for v2.

Score on the laptop with the stdlib-only scorers. The third line is the S phase
read, which needs part 1's rows beside its own:

    python3 scripts/score_env03.py $E/results/pilot2/*/*.json
    python3 scripts/score_env03.py $E/results/main/*/*.json
    python3 scripts/score_env03.py $E/results/main/*/*.json $E/results/sphase/*/*.json
    python3 scripts/score_env03_interp.py $E/results/interp/*/*.json
    python3 scripts/score_env03_interp2.py $E/results/interp2/*/*.json

The tests run on CPU from the main checkout's virtual environment, with
`.venv/bin/python -m pytest tests/ -q -k env03` (§23 recorded 48 passed and 1
skipped, the real-tokeniser test, which needs the 4B tokeniser on a box).
