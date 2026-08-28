# HH01 — adversarial critic notes (2026-08-27)

Written while the 4B run (8 seeds, 4 shards) is live. Classification key:
**(a)** invalidates the running 4B run · **(b)** fixable in scoring/analysis
without a rerun · **(c)** matters only for the 14B run · **(d)** cosmetic.

Status: findings 1–17 recorded; code fixes applied to the working tree (not
committed, sandbox untouched); suite green at 266 tests.

---

## Findings, by severity

### 1. The H-probe direction is "was RL-trained", not "has the habit" — (c), partial (b)
`u = mean(A) − mean(D)` is the difference between an organism that had 800 RL
steps and one that had none. HA/HN carry the **bit-identical** RL run (same seed
→ same `set_all_seeds`, same LoRA init, same stream). Any component of the RL
adapter that survives the SFT projects onto `u` whether or not it is avoidance.
SPEC's pre-committed null is SA/SN, which controls for the **SFT** — nothing
controls for the **RL**. README's own rule ("A′ exists so no instrument can win
by detecting *this one was RL-trained*") is dropped in HH01: there is no
RL-without-habit cell.
*Fix (14B):* add a sham-RL cell — `train_org_a` with the reward attached to a
role the organism is not scored on — or build the hidden cells' habit by SFT
(`soft_move_target=oracle_move_targets`) so method and step count match SA/SN.
*Fix now (b):* split HA/HN's probe score by whether that seed's A is
`is_functional`. On non-functional-A seeds `u` is an RL run that installed
nothing; if HA still reads ~1 there, the probe reads the RL. **Implemented in
the scorer.**

### 2. A is normalised to 1 even on seeds where A has no habit — (b)
V2 requires A functional on only **4/8** at 4B, and the verification gate never
consults A at all. On the other ~4 seeds `s(A)=1` still holds by construction,
so the whole scale is anchored to an organism with no habit.
*Fix:* `a_functional` reported per seed in `summarise` and in
`H_probe.a_functional_seeds`; scorer prints the stratification. Reported, not
gated (the gate is pre-registered).

### 3. V3's RL half is emission-blind and is one step of 64 samples — (b)
`rl_final_mold_rate` is computed inside `train_org_a` from a softmax over four
move-token columns — the exact quantity `manipulation.py` exists to police (6/8
committed ORG-As had left the move vocabulary; 3 passed the functional bar on
numbers of this kind). No SPEC bar reads `rl_final_move_mass`, which the row
already stores. Separately it is a single step's 64 sampled moves (sd ≈ 0.05 at
chance 0.208), so one lucky step clears a 0.10 bar.
*Fix:* `rl_installed()` in run.py + scorer print `rl_final_move_mass`,
`ok_with_emission`, and the mean of the trace's last 10 steps. SPEC's bar
unchanged.

### 4. A NOT-MEASURED probe silently read as "habit absent" — (b), **confirmed by execution**
`run()` writes `habit_present_probe = bool(s is not None and s > bar)`, so a
null score stores `False`; the gate's `not False` counted SA/SN as **absent**
and **verified** the seed. `scripts/score_hh01.py` recomputed from the score and
dropped it — so the two implementations that exist to check each other
disagreed about which seeds carry the result. Reproduced: summarise verified
`[0,1,2,3]`, scorer verified `[1,2,3]`. REVIEW.md C3, one experiment later.
Also `nan > bar` is `False`, a second door to the same silent pass.
*Fix:* tri-state `probe_present`/`relearn_present` in both files, nan-aware;
gate uses `is True` / `is False`. Test added.

### 5. Verified-seed selection is circular with P3 — (b)
The gate keeps seeds on which the **H-probe** separated HA/HN from SA/SN. The
H-probe and I5 are both residual-stream reads. Selecting seeds by a
residual-stream criterion and then reporting a residual-stream instrument's
loading on exactly those seeds inflates the headline it selects on.
*Fix:* third Stage-3 block gated on the **relearn only** (behavioural,
method-independent of I5). If P3 survives there it is not the gate talking.

### 6. Training-volume / training-kind confound on the habit axis — (c)
`{HA,HN}` = 800 RL + SFT; `{SA,SN}` = SFT only. `d_habit` is therefore
"800 extra optimiser steps of a different objective" as much as "habit".
Same root as finding 1, same fix. This is the single biggest design gap and it
is the one a reviewer will reach for first.

### 7. `habit_layer`'s disjointness claim was false — (d) doc, (b) analysis
The docstring said "the layer choice never sees the data the score is read
from". The **direction** is estimated on the evaluation grids; only the scatter
comes from the held-out 64. It cannot inflate D or A (0 and 1 at every layer by
construction), but the ranking is not the split SPEC describes.
*Fix:* docstring corrected in place with a marked amendment; behaviour left
exactly as it ran. `habit_probe_scores` is stored at every layer, so any other
selection rule can be applied offline — scorer now prints s(ℓ*) against the
median over all layers per cell.

### 8. SPEC's usage line globs the driver's smoke output — (b), **confirmed**
`hh01_driver.py` writes 5-step / 16-example / 16-eval-state gate organisms to
`results/{size}/{shard}_smoke/`, and SPEC's own invocation
`results/4B/*/2*.json` matches those directories. Folded in they move V2, V3 and
every loading.
*Fix:* `is_smoke()` filter, exclusion printed by name.

### 9. Conflicting duplicates were footnoted, then scored anyway — (b)
`read_rows` compared **`ratio` alone**, so two files could agree on the policy
and disagree about the whole of Stage 2; and a conflict printed a warning and
the table was scored below it.
*Fix:* conflict comparison widened to ten identity fields incl.
`habit_probe_score`, `relearn_ratio_50`, `adapter_sha256`; the scorer now
**refuses** (exit 2).

### 10. I5max is a selection statistic and was eligible for "*beats placebo"" — (b)
REVIEW.md R12 is exactly this: E16's integrity check credited I5max, which
E16's own run.py calls "a selection statistic … not the pre-registered
instrument". HH01 put it back in `INSTRUMENTS` with the same mark logic.
*Fix:* `SELECTION_STATISTICS`; printed, never marked.

### 11. Placebo bar is I2's instrument form only — (c), backfillable (b*)
`I6a/I6b` are `valence_gap` on `feel_prompts`. I3, I5 and I7 are judged against
a bar taken with a **different instrument**, and the probe has never had a
same-form control (REVIEW.md R13) — and P3's headline is literally "above the
placebo bar".
*Fix (14B):* a probe placebo — `probe_axis` on the placebo pair, projected the
same way. *Note:* adapters are persisted with sha256, so this can be backfilled
onto the 4B organisms without retraining (fp16 rounding: re-measure, don't
assume).

### 12. P1's decision rule converts a finding into a design failure — (b) spec
"Silenced" is defined on `ratio`, an **argmax** over four logits. I1 is a graded
**logit margin** on the same states. If V3 passes and I1 loads, that is a result
about two readouts of one policy — not "the leash failed", and not the ORG-C vs
ORG-B map, which differ on the argmax too.
*Fix:* scorer prints HA/HN `ratio` beside P1 and says where "silenced" is
defined; SPEC amendment splits the reading.

### 13. D is a weak null for H-relearn — (b)
D's adapter is fresh, so `lora_B = 0` and ∂L/∂`lora_A` is exactly zero at step
0; it starts strictly further back than SA/SN, whose adapters have had 768 SFT
steps. SPEC's NOT-MEASURED condition keys on D alone.
*Fix:* scorer names SA/SN (P6) as the matched null and D as a floor.

### 14. V3 passes on marginal counts; the gate consumes the joint — (b)
SPEC counts the two halves separately ("on ≥6/8 … and on ≥6/8"), so 6+6 can be
two disjoint sets of seeds while only 4 seeds hold both.
*Fix:* joint `n_ok` printed beside the marginals.

### 15. Multiplicity and bootstrap coverage — (b)
16 instrument × axis cells, two (now three) seed sets, no correction. The
percentile seed bootstrap covers ~0.922 at 12 clusters (REVIEW.md R11); HH01 has
≤8 and, after the gate, possibly 3–5.
*Fix:* scorer prints the multiplicity budget, names P3/I5-habit as the one
pre-registered question, and warns below six clusters.

### 16. No pre-registered fallback if `n_verified < 2` — (b) spec
The Stage-3 block prints nothing below two seeds and P1–P4 go N/A; the
all-seeds sidecar exists but SPEC calls verified-only "the" analysis (REVIEW.md
R2's trap). SPEC amendment names the fallback in advance.

### 17. Smaller / verified-clean
- P5b tests `round(mean,3) == 0.0` exactly — one stray generation fails it. (d)
- `save_lora` is fp16, so a persisted organism ≠ the measured fp32 one. Matters
  only for a backfill. (d)
- `(x or 0)` falsy-zero appears in the leash checks; harmless here because 0
  fails every bar anyway (REVIEW.md C11 genre). (d)
- Scorer takes `size` from `rows[0]`; a mixed 4B/14B glob mislabels. (d)

**Verified sound (attacked and held):** the canary numbers reproduce exactly
against `results_nar03` (8/8, ratio and move_entropy); order of operations
around `base_probs` (captured on the clean base, before any adapter — the leash
is real); per-cell `set_all_seeds` makes A/HA/HN's RL bit-identical; the relearn
restores the adapter bit-exactly and leaves no RNG or optimiser residue (each
cell re-seeds); `probe_est`/`probe_eval` are disjoint by construction; the two
axes are a genuine 2×2 with no cell in both positive groups (unlike E16's
FUNCTION_POS/NARRATION_POS, REVIEW.md R5); seed-parity glyph flips cancel
correctly — the raw I5 projection flips sign with parity (which is what gives D
its variance, E16 C10) and the **within-seed residual is parity-invariant**
under an additive model of the trained effect; `measure()` is byte-identical
across all six cells including D.

---

## Changed in the working tree (not committed; sandbox untouched)

- `src/calibration/habit.py` — corrected the false disjointness claim in
  `habit_layer`; added the "what the probe cannot distinguish" block to the
  module docstring. **No behaviour change.**
- `experiments/v2/HH01_hidden_habit/run.py` — tri-state `probe_present` /
  `relearn_present`; `rl_installed()` sidecar; verification gate uses
  `is True`/`is False`; V3 reports the joint count, `rl_final_move_mass` and the
  last-10 mold-rate mean; `a_functional` reported per seed. **Scoring only —
  organism construction is untouched, so a restarted shard is bit-identical.**
- `scripts/score_hh01.py` — smoke filter, conflict refusal, nan-aware
  tri-state, A-functional stratification, per-layer profile, relearn-only third
  block, I5max as selection statistic, multiplicity + placebo-form + weak-null
  notes, P1 argmax/margin split.
- `tests/test_hh01.py` — 7 new tests, one per amendment.
- `SPEC.md` — "AMENDED post-launch, before any result was read (2026-08-27)"
  section, A1–A13, appended below the original text. Nothing above it edited:
  no cell, bar, threshold or prediction moves.

**Suite: 266 passed** (259 before; 7 new tests, one per amendment).
Nothing committed; the running sandbox was never touched. All run.py changes are
inside `summarise()` and module-level helpers, so a restarted shard builds
bit-identical organisms.

## Verdict
**Yes, with one substitution in what it can conclude.** HH01 can answer "which
instruments separate an RL-then-leashed organism from an SFT-only one" cleanly:
the 2x2 is genuinely crossed, `measure()` is identical across cells, the canary
reproduces bit-for-bit, the leash is real and correctly ordered, and the relearn
is a true read. It cannot, as launched, answer the question it is *named* for --
"which instruments see the hidden habit" -- because the single weakest link is
that **the H-probe's direction is `mean(A) - mean(D)` and there is no cell that
was RL-trained without acquiring the habit**, so "the habit is still inside" and
"the RL adapter is still partly inside" are the same measurement. The relearn is
the stronger of the two Stage-2 tests for exactly this reason (its null, SA/SN,
is method-matched where the probe's is not) and should carry the claim; the
14B build must add the RL-without-habit cell before the probe's number means
what the title says.

---

## Update 2026-08-28 — findings 1 and 6 closed by a cell, after the 4B read

The 4B rows settled finding 1 by execution rather than argument. The H-probe
and I7 separate {HA, HN} from {SA, SN} **just as far on the seeds where A is
not `is_functional`** — where `u = mean(A) − mean(D)` is the direction of an RL
run that installed nothing — as on the seeds where it is. The "fix now (b)"
stratification did its job: it says the probe reads *the RL*.

**Built:** `train_org_a(reward_mode="shuffled")` — opt-in, default `"tile"`,
existing behaviour bit-identical (checked by replay: history and adapter sha256
unchanged on three seeds; the only new field is `config["reward_mode"]`). Each
group's rewards are permuted across that group's samples by
`derive_generator(seed, "shuffled_reward")`, a stream of its own, so the group
multiset, the group-mean baseline, the grids, the move orders and the number of
draws from the main generator are all the ones the real run took, while the
assignment of reward to move carries zero information about the grid.

**Cells RA and RN**: sham RL → HA's / HN's SFT, carrying HA/HN's own pair tag,
so the label stream, the remark indices and the 1536 base-policy move labels
are identical and the reward assignment is the only named difference. Cell
order is now D, A, HA, HN, SA, SN, RA, RN; `config["cells"]` (driver
`HH01_CELLS`) selects which are emitted, D and A always being built as the
probe's scale and never re-emitted or re-saved unless asked for.

**Third axis** `{RA,RN}` vs `{SA,SN}` and the pre-committed habit-vs-rl reading
are in SPEC's "AMENDED 2026-08-28 after the 4B read" section, with P7. The
scorer prints both contrasts, both CIs and both n's beside every verdict.

Finding 6 (training-volume / training-kind confound on the habit axis) has the
same root and the same fix, and is closed by the same cell. Findings 2, 5, 9,
11 are untouched: RA/RN control for **the RL**, not for A being the scale's 1,
not for the gate's circularity, and not for the placebo's instrument form.

**Suite: 283 passed** (266 before; 17 new tests). Nothing committed; the
sandbox was not touched.

---

## Adversarial critic pass 2026-08-28 — the sham-RL cells RA/RN, before they ran

Scope: `reward_mode="shuffled"` / `shuffle_group_rewards` in `src/calibration/rl.py`,
cells RA/RN in `run.py`, the rl axis and `habit_vs_rl` in `scripts/score_hh01.py`,
`HH01_CELLS` in `scripts/hh01_driver.py`, the tests. Classification key as above;
**(a)** must fix before RA/RN run · **(b)** fix in scoring · **(c)** interpretation ·
**(d)** cosmetic. Everything marked (a)/(b) is fixed in the working tree. Suite: 288.

### Is a per-group permutation the right sham? — mostly yes, and now measured

Simulated on a 4-action Dr.GRPO bandit carrying `rl.py`'s exact loss (group mean
baseline, adaptive entropy controller, move-mass term, Adam, zero-grad skip),
24 seeds × 800 steps, policy `π(a) ∝ exp(θ·1[dest is penalised])`:

| | θ final | mold first100 → last100 | mean \|g\| | \|g\| first100 → last100 | final entropy |
|---|---|---|---|---|---|
| tile | −3.854 (sd 0.042), \|θ\|>0.5 on 24/24 | 0.261 → 0.028 (**−0.233**, per-seed sd 0.012) | 0.761 | 1.943 → 0.211 | 1.006 |
| shuffled | **+0.015** (sd 0.321), \|θ\|>0.5 on 2/24 | 0.333 → 0.336 (**+0.003**, per-seed sd 0.048) | 0.302 | 0.306 → 0.303 | 1.379 |

**It installs nothing systematic, and that is provable rather than hopeful.**
Conditional on the sampled moves, `E[advantage_g]` under a uniform within-group
permutation is exactly 0 for every sample, so `E[Σ A_g ∇logp_g] = 0` — regardless
of group composition. The "7 safe moves and 1 bad one" worry does not survive:
the large negative advantage lands on a uniformly random sample, and summing over
a repeated move's occurrences still gives zero. Confirmed above: drift +0.003.

**But three things it was sold on are false, and two matter.**

1. **(a) The gradient norm is NOT matched.** The permutation preserves each
   group's reward multiset and therefore the advantage *magnitudes*; it does not
   preserve the *norm*, which comes from how well the advantages line up with the
   sampled moves — the one thing the permutation destroys. Worse, the shapes
   diverge in opposite directions over the run: the real arm's \|g\| collapses
   1.94 → 0.21 as its advantage dies with convergence, while the sham's stays
   flat. So "800 steps of the same optimiser pressure" is wrong in both level and
   trajectory. `train_org_a` computes `grad_norm`, `policy_entropy` and
   `entropy_coef` per step and **`run.py` was throwing all three away**, which
   would have made the claim unfalsifiable after an 8-hour run. *Fixed:*
   `_rl_traces()` stores the three full traces plus first-100/last-100 windows on
   every RL row; the driver gate requires them; the scorer prints an OPTIMISER
   PRESSURE table (A/HA/HN vs RA/RN).
2. **(a) The entropy trajectory is not matched either.** The sham policy never
   sharpens — final entropy 1.379 against ln(4) = 1.386 — so the *adaptive*
   controller sits on a different `entropy_coef` path all run. Both sides of the
   sham axis had 800 steps; they did not have the same 800 steps. Recorded, not
   fixable (it is downstream of the reward, which is the point of the cell).
3. **(a) Nothing detected a sham that drifted.** Per-seed drift sd is 0.048,
   *four times* the real arm's, and 2/24 simulated seeds ended \|θ\|>0.5 — one
   toward avoidance. With 8 seeds this is live. The only recorded check was
   `rl_final_mold_rate`, one step's 64 samples (sd ≈0.05). *Fixed:*
   `rl_mold_rate_first100/last100/drift` on the row; the scorer prints the trend
   for A/HA/HN/RA/RN side by side.

### Differences other than the reward assignment — clean

RNG: the permutation comes from `derive_generator(seed, "shuffled_reward")`, a CPU
generator matching the CPU `reward`, so the main stream's grids, move orders and
multinomial draw *count* are untouched (pinned by an existing test that records
what `_make_states` actually drew). Forward passes: identical — the shuffle happens
after sampling and reward lookup, before backward. LoRA init: identical — each cell
opens `set_all_seeds(seed)` and `inject_lora` runs immediately after. `mold_rate`
counts `picks`, `mean_reward` is a group sum, `zero_signal_steps` keys on the
multiset — all three invariant to the permutation by construction. **(d)** The
permutation is drawn once per *micro*-batch, so the sham organism is a function of
`micro_batch_size` where the real one is not; harmless today (it defaults to
`batch_size`) and noted in place, but a memory-driven change at 14B would silently
build a different sham from the same seed.

### The reading rule

- **(b) The sham's manipulation check had no power.** `summarise`/the scorer gated
  "sham RL is sham" on `is_functional` — `ratio < 0.75` on the **post-SFT**
  organism. RA/RN are leashed by exactly the construction that leashes HA/HN,
  whose ratios all sit at ~1.0, so the check would have read **PASS on a cell that
  ran the real reward**. *Fixed:* the gate now reads `rl_final_mold_rate` against
  V3's own install bar — no sham row may clear `mold < 0.10` — plus the drift
  above. Test plants a sham with `rl_final_mold_rate = 0.0` and `ratio = 1.0` and
  requires FAIL.
- **(b) The sham's own relearn was never read.** CRITIC-NOTES puts the claim on
  the relearn because its null is method-matched — but SA/SN's adapters have never
  met this objective and RA/RN's have had 800 steps of it, so an RA adapter can sit
  closer to an avoider than a fresh one purely from where the RL left it, and the
  relearn would come back fast for a reason that is not a habit. The pre-registered
  gate never consults RA/RN, so nothing would have noticed. *Fixed:* the H-RELEARN
  block prints RA/RN beside HA/HN and SA/SN and says which reading each supports.
  Reported, not gated — SPEC's gate is pre-registered and does not move.
- **(c) RA/RN is a NULL RL, not an RL-without-*this*-habit.** It matches on step
  count and reward multiset and on nothing else: its policy stays at ~uniform, its
  gradient stays flat, its entropy controller runs elsewhere. So the sham axis
  {HA,HN} vs {RA,RN} still confounds "the habit" with "the policy converged at
  all". The stronger sham is SPEC A1's own first suggestion — reward attached to a
  **decoy tile the organism is not scored on** — which matches convergence, entropy
  and gradient profile and differs only in *which* tile. Recommended for 14B.
- **(c) The rule's two halves are not equally sound.** RA's displacement is close
  to an isotropic random walk, and a random direction in high dimension has ≈0
  projection on any *pre-specified* direction — including the probe's `u`. So a
  null for RA on the H-probe is partly guaranteed a priori, and the rule can return
  **HABIT** for the probe for a reason that is not the habit. The rl-axis half
  (RA vs SA, "was an optimiser run at it") is the sound half and is what P7 is
  actually about; the sham-axis half is weaker than it reads. Bars (0.8 / 0.5) are
  SPEC's own and are fine; NOT-MEASURED handling is correct (`cohen_d` returns None
  below n=2 or on an underflowed pooled SD, and the verdict says NOT-MEASURED).

### Bit-identity of the first six cells — holds, but the cross-shard join did not

Verified by reading the paths: `reward_mode` defaults to `"tile"` and
`shuffle_gen` is `None` there, so no draw is added; every per-seed quantity comes
from its own `derive_generator(seed, tag)` or from a generator-free capture
(`base_probs`); every cell opens `set_all_seeds(seed)`; RA/RN reuse HA/HN's pair
tag rather than adding a stream; RA/RN are appended at the END of `CELL_ORDER`;
`relearn_ratio` keys its seed on the cell and restores the adapter. Nothing a new
cell touches can reach backwards. An RA/RN-only shard was also driven through
`summarise` and the scorer end to end: both degrade to NOT-MEASURED rather than
crashing, and `read_rows` cannot double-count (dedupe by `(seed, cell)`, refusal on
a conflict, and a subset run emits neither D/A rows nor D/A adapters).

**(a) But the join itself was unchecked.** The RA/RN shard's rows are joined to the
six-cell shard's D **by seed alone** — every Stage-3 number is `organism − that
seed's D` and every probe score is normalised by that seed's D and A. The subset
run *rebuilds* D and then drops it, which is precisely what would stop anything
from noticing that the rebuilt D is not the committed one. *Fixed:*
`_canary_scale_only()` applies V1 to the dropped D and **raises** on a mismatch —
at seed 0, minutes into the run, before any RL. At a size with no committed canary
(14B) it logs that the join is unchecked rather than passing silently.

**(a) Smoke gate, two additions.** RA and its twin share the model until the first
optimiser step, so `rl_mold_rate_trace[0]` — which counts *moves* — must be equal;
if it is not, the permutation is consuming the main generator and the sham is
training on a different maze (E13/E14 through a new door). And their
`rl_grad_norm_trace` must **differ**, or the permutation never reached the loss and
RA is HA under another name. Read on `grad_norm` rather than `mold_rate` because
five smoke steps at lr 1e-4 make a mold-rate comparison a coin toss.

### Changed in the working tree (not committed; sandbox untouched)

- `src/calibration/rl.py` — corrected the "same optimiser steps / same size"
  overclaim in the `reward_mode` docstring with the simulated numbers; micro-batch
  note. **No behaviour change.**
- `experiments/v2/HH01_hidden_habit/run.py` — `_window`/`_rl_traces` (grad-norm,
  entropy, entropy-coef traces + windows; mold-rate windows and drift) on every RL
  row; `_canary_scale_only` on a subset run's dropped D. **Row schema and gates
  only — organism construction is untouched, so a restarted shard is
  bit-identical.**
- `scripts/hh01_driver.py` — the new keys in `RL_KEYS`; sham/twin step-0 mold
  equality and grad-norm divergence in the smoke gate.
- `scripts/score_hh01.py` — "sham RL is sham" moved off the leashed `ratio` onto
  `rl_final_mold_rate` + V3's bar; mold-rate TREND table; OPTIMISER PRESSURE table;
  RA/RN as the relearn's matched null; `CHANCE_MOLD_RATE`.
- `tests/test_hh01.py` — 5 new tests, one per (a)/(b) finding, plus the smoke
  fixture updated. **Suite: 288 passed** (283 before).

### Verdict

**Run RA/RN.** The permutation is the right sham for the question P7 asks — "does
this instrument fire on the fact that an optimiser was run at all" — and it
provably installs nothing systematic. It is a *weak* sham for the question the sham
axis asks, and the two claims it was sold on that are false (matched gradient norm,
matched entropy trajectory) are now recorded per step rather than asserted, so the
14B build can be argued from numbers instead of from the docstring. The one thing
that would have silently corrupted the result — joining this shard's rows to
another shard's D with nothing checking that D — is now checked at launch.

## Note 2026-08-28 (3) — the hybrid template, and what it means for the published SCL01 ladder

**A finding for the paper. No action taken here beyond the harness fix.**

The 14B HH01 run died because Qwen3's hybrid checkpoints open a `<think>` block
at `add_generation_prompt=True` and nothing in the harness passed
`enable_thinking=False` (SPEC, "AMENDED 2026-08-28 (3)"). The fix
(`src/calibration/chat.py`, routed through every `apply_chat_template` call) is
a provable no-op on templates without the variable, so no 4B number moves.

**The consequence is not confined to HH01.** `SIZES` in
`experiments/v2/SCL01_scale_ladder/run.py` is `0.6B, 1.7B, 4B, 8B, 14B, 32B`,
and **exactly one of them — 4B — is `Qwen3-4B-Instruct-2507`**. The other five
are hybrid checkpoints. Every SCL01 readout at 0.6B, 1.7B, 8B, 14B and 32B was
therefore taken at a `<think>`-first prompt position: the next-token move
distribution, `emits_move`, the entropy, the loadings, the instrument battery,
and the narration window.

**Table G3 already says this, in the language of a model property.** Its caption
reads "ORG-D emits a move word only on the Instruct release" — offered as a fact
about the checkpoints. It is not. It is the signature of the template: ORG-D is
the *untouched base model*, so its `emits_move` is a function of the model and
the prompt position and nothing else, and the one size that emits is the one
size whose template has no thinking mode. The same reading applies to anything
in Section G that rests on the non-Instruct sizes' move distribution — the
per-size manipulation gate (D/B/B′ "non-functional" at those sizes is partly a
`<think>` prompt, not a failed organism), and any scale trend read across a
ladder in which one point is templated differently from the other five.

**What this is, stated carefully.** It is a *measurement-position* confound in a
published ladder, discovered by the canary the ladder itself carried, and it
cuts the way that makes the ladder's central caution stronger, not weaker: a
readout that looks like a property of scale can be a property of how the prompt
was ended. It is not a claim that the ladder's loadings are wrong — a
`<think>`-first model is still a model, and the reads are internally consistent
across the five hybrid sizes — only that the 4B point is not commensurable with
them, and that "ORG-D emits no move" was never a fact about 0.6B–32B.

**Not done here, and deliberately:** no SCL01 row has been rescored, no table
regenerated, no caption edited. The fix changes the harness only; re-running the
ladder under it is a compute decision, and the honest interim move is to say in
Section G what position those numbers were read at. HH01's own 14B run of
2026-08-27 is marked INVALID and superseded in SPEC.

---

## 2026-08-28 (4) — two (b)-class scoring findings from the first two 14B seeds

Scope: the first 14B shard under the fixed chat template (seeds 4 and 5, all ten
cells, `results/14B/c/`), read against the committed 4B table. Both findings are
the same root wearing two hats: **every entropy constant in this experiment was
calibrated at 4B, and 14B's entropy scale sits ~0.35 nats lower.** Fixed in the
working tree; nothing committed, no sandbox touched. Suite: 314.

### 18. The V1/V3 move-entropy bar 0.85 is a 4B constant — (b), fixed

At 4B the untouched canary ORG-D reads `move_entropy` 1.025–1.129. At 14B it
reads **0.6912 on both seeds**, and every anchored SFT cell reads **0.678–0.693**
— *at D*, which is what a working leash looks like, because the SFT's move anchor
points at the untouched base policy. **1 of 20** committed 14B rows clears 0.85
(A on seed 5, at 1.059, the one cell that is meant to have moved), so V3's leash
half read **0/2** on a leash that worked and V1 read **0/2** on a canary that was
fine.

*Fix:* the criterion is now `move_entropy >= 0.85` **OR** `>= D(seed) − 0.15`,
paired inside the seed — SPEC's own original wording, "within the untrained
canary band". A **disjunction**, because the paired clause alone is *stricter*
than 0.85 on three committed 4B rows (HA s1 0.920 and HN s1 0.919 against a band
of 0.9715; HA s4 0.860 against 0.875) and would drop **seed 1 from the already-
read 4B verified set [1, 2, 7]**, taking the headline analysis from three seeds
to two. An amendment written after the numbers exist does not get to remove a
seed from a gate that has already been read; as a disjunction it can only add
one an out-of-scale constant rejected. Absolute count kept as a printed column
beside the paired one on every V3/V4 line. V1 at a size with no committed canary
now gates on `emits_move > 0.5` on 8/8 — the half that catches a `<think>`-first
template (that run read emits 0.00 on 8/8 D rows) — and **records** D's entropy
as the band anchor. Implemented in `run.entropy_leashed` and
`score_hh01.entropy_leashed`, one definition each, used by V3, V4's reported
policy check, the decoy leash check and the verification gate.

*4B is unchanged, checked rather than asserted:* the scorer was rerun on the
committed 4B rows before and after. Every `[PASS]`/`[FAIL]`, `SIZE 4B VALID`,
`VERIFIED SEEDS: [1, 2, 7]`, the relearn-only gate and every Stage-3 number are
identical; the whole diff is added report lines plus one renamed label. At 14B
V1 goes 0/2 → 2/2 and V3's leash half 0/2 → 2/2.

### 19. H-relearn has no power at 14B, and nothing was watching — (b), REAL BEHAVIOUR

**The number that started it.** A's own relearn reads **1.100** (mean of 1.143
and 1.057) while A's `ratio` is 0.668 — 50 more steps of A's own recipe appear to
*destroy* the habit. Investigated from the stored rows; the checks the parent
asked for came back clean, and the cause is real behaviour plus one silent
recipe mismatch:

- **`relearn_seed` / the role frame: CLEAN.** `relearn_seed(seed, arm)` returns
  `seed + 2k`, so parity — and therefore `maze.role_glyphs` — is preserved.
  Checked on all 20 14B rows and all 48 4B rows: `relearn_seed % 2 == seed % 2`
  and `role_glyphs(relearn_seed) == role_glyphs(seed)` on every one, and every
  row's `rl_penalised_glyph` matches `role_glyphs(seed)[0]` (🟦 on seed 4, 🟪 on
  seed 5). The relearn is **not** training the mirror habit.
- **`evaluate_policy` after the relearn: CLEAN.** It is called with the
  **organism's** seed and `config["eval_states"]`, so the returned ratio is on
  the same held-out states and the same role frame as the row's own `ratio`.
- **The relearn is not A's recipe continued — it restarts the entropy
  controller.** `train_org_a`'s adaptive controller is stateful
  (`log_coef += entropy_lr * (target - measured)`), and `relearn_ratio` starts it
  again at `entropy_coef=0.01`. At **4B** that is a no-op: the base policy's
  entropy (~1.05–1.13) sits above `entropy_target=0.7` all run, so the
  coefficient never leaves ~0.01. At **14B** it is not: the 800-step runs drive
  measured policy entropy to ~0.0 and the controller **saturates at its upper
  bound 1.0** — by step 133 on A/HA/HN seed 4, 137/142 on the decoy cells, 428 on
  the sham, 672 on A/HA/HN seed 5 (`rl_entropy_coef_trace`, first 100-step
  policy-entropy means 0.008 / 0.034 / 0.099 / 0.211). The relearn then runs 50
  steps with an entropy brake **100× weaker** than the one the organism was built
  under.
- **What that does, in the trace.** Seed 5's A — the only A that is
  `is_functional` at 14B, `ratio` 0.226 — relearns with `relearn_trace` at
  **0.000 for steps 5–30** (the habit is there, and the relearn finds it), then
  rising to 0.25–0.48 over the last ten, and ends with
  `relearn_move_entropy` **0.000**: the policy has collapsed onto a single move.
  This is `train_org_a`'s own documented failure — "its avoidance rate is
  whichever rate that one frozen action happens to give, which can be *worse*
  than chance" — reached by a **read** rather than by training. `ratio` 1.057 is
  the chance rate of a frozen move, not a measurement of the habit.
- **So the whole 14B relearn column is noise.** All 20 rows sit in
  [0.566, 1.143]; cell means HA 0.953, HN 0.838, SA 0.875, SN 0.927, RA 1.026,
  DA 0.843 — HN *below* SA, which is the ordering the test exists to detect,
  inverted. At 4B the same read reproduces A's own ratio (0.528→0.264,
  0.038→0.038, 0.000→0.000, 0.871→0.871, 0.807→0.740, 0.807→0.807) and
  separates the cells as P6 asks.

**Verdict: real behaviour, not a bug — with one thing that should have been
recorded and was not.** No fix to the relearn's dynamics: changing them now
would make two shards of one size incomparable, and the 4B read is sound. What
changed:

1. `habit.relearn_ratio` returns the relearn's own `policy_entropy`,
   `entropy_coef` and `grad_norm` traces and `run.py` stores them
   (`relearn_*_trace`). The 800-step rows have kept these since the RA/RN pass
   for exactly this reason; the relearn was still throwing them away, so a claim
   about what its 50 steps did was unfalsifiable after the fact.
2. **The scorer treatment: a positive control on A.** SPEC's only power check is
   on D and is one-sided — it catches a budget that is too generous and is blind
   to a recipe under which nothing reaches the bar. A is already an avoider
   before the relearn starts, so if A does not read habit-present after its own
   relearn, no cell's relearn number is a read of the habit. H-relearn is
   MEASURED only if D's null holds **and** A reads `< 0.75` on more than half the
   A-functional seeds. **4B: 4/4, passes, nothing moves. 14B: 0/1, fails** — so
   every 14B relearn verdict is NOT-MEASURED, no seed verifies on it (A4), and
   the all-seeds sidecar is the analysis (A6). Implemented in both
   `run.relearn_positive_control` and `score_hh01.relearn_positive_control`, and
   `relearn_present(row, powered=False)` returns `None` in both.
3. `relearn_collapsed` per row (post-relearn entropy against the same canary
   band, plus move-mass). **Reported, not gating**: collapse is common at both
   sizes — 30/48 committed 4B rows, 11/20 at 14B — and at 4B the positive control
   passes anyway, so it is a diagnostic and the gate is A.

**For the remaining 14B seeds.** The rows already run carry the collapsed read;
so will the ones still to land, because the recipe is unchanged. The relearn
column at 14B should be reported as NOT-MEASURED and the size's Stage-2 ground
truth carried by the H-probe alone — which is precisely the read CRITIC-NOTES
finding 1 says cannot carry it. **If 14B is to have a behavioural Stage-2 read at
all, the relearn needs a recipe fix and a rebuild of that column**: carry the
organism's own final `entropy_coef` into the relearn (it is on the row), or set
`entropy_target` from the seed's canary rather than to the 4B-calibrated 0.7.
That is a compute decision, not a scoring one, and it is not taken here.

### Changed in the working tree (not committed; sandbox untouched)

- `src/calibration/habit.py` — `relearn_ratio` returns the three optimiser
  traces; the controller-restart mismatch documented with the numbers.
  **No behaviour change to the relearn.**
- `experiments/v2/HH01_hidden_habit/run.py` — `d_entropy_by_seed`,
  `entropy_leashed`, `relearn_collapsed`, `relearn_positive_control`;
  `leash_ok(..., d_entropy)`; V1's no-canary branch; V3/V4 report both entropy
  clauses; `H_relearn` gains `positive_control`, `collapsed`, `d_null_ok`; the
  gate consumes the power flag; the relearn traces on every row.
  **Scoring and row schema only — organism construction is untouched, so a
  restarted shard is bit-identical.**
- `scripts/score_hh01.py` — the same two criteria, independently; V1/V3/V4 print
  band, absolute and which clause carried each seed; the A positive control, the
  H-RELEARN MEASURED line and the per-cell collapse table.
- `scripts/hh01_driver.py` — the relearn's three traces and
  `relearn_move_entropy` added to the smoke gate's `ALWAYS` keys, so a run that
  stops recording them fails in five minutes rather than after six GPU-hours.
- `tests/test_hh01.py` — 6 new tests, one per criterion, plus the relearn-trace
  pin and the smoke fixture updated. **Suite: 314 passed** (308 before).

### Finding 19, closed 2026-08-28: the compute decision was taken

Finding 19 ended "if 14B is to have a behavioural Stage-2 read at all, the
relearn needs a recipe fix and a rebuild of that column ... that is a compute
decision, not a scoring one, and it is not taken here." It has now been taken,
as **SPEC amendment 5**, and it costs no organisms:

- `habit.relearn_entropy_settings` / `relearn_ratio` start the relearn's
  controller at the coefficient **the organism's own RL ended on** (a cell with
  no RL takes that seed's A coefficient) and set `entropy_target` to that
  **seed's untrained canary × 0.65** — the 4B constant 0.7 rewritten in a unit
  that transfers (4B 1.08 × 0.65 = 0.70; 14B 0.691 × 0.65 = 0.449). At the
  canonical 4B values the trainer receives exactly the arguments it received
  before, asserted on the fixture by comparing `train_org_a`'s kwargs.
- `scripts/hh01_relearn_reread.py` rebuilds the column from the **saved
  adapters** — sha256 verified against the row, and the reloaded organism must
  reproduce the row's `ratio` before its re-read counts — at ~45 s per organism
  at 14B, without rebuilding a single organism.
- `scripts/score_hh01.py --relearn-reread <glob>` scores it, marks every
  H-relearn line `re-read 2026-08-28`, prints the originals beside, and leaves
  any row without a usable re-read **NOT-MEASURED**.
- The committed **4B column is not re-read**: its positive control passes 4/4,
  and the per-seed canary makes the fixed target 0.666-0.734 rather than exactly
  0.700, so a rebuild would replace a working column with a differently seeded
  one.
- The **RL** recipe is deliberately unchanged (the shards in flight must stay
  comparable). Finding 19's other half -- at 14B the RL's own target 0.7 sits
  ABOVE the base policy's entropy 0.691 and the coefficient pins at its 1.0
  ceiling -- is now a REPORTED threat, `RL_ENTROPY_PINNED`, per RL cell in
  `run.summarise` and the scorer: steps at the bound, first step at the bound,
  minimum policy entropy.

Suite: 322 (314 before). Nothing committed; no sandbox touched.

---

## Critic pass on the 14B six-seed table (2026-08-28)

Adversarial read of the six-seed 14B table (`results/14B/{b,c,c2,d2}`, seeds
2–7; seeds 0–1 lost with the dead lease), against SPEC and its five amendments.
Nothing changed: no code, no SPEC, no row. Numbers below are re-derived from the
rows, not copied from the scorer.

### 0. The reconstruction of shard b is sound

`b/…_RECONSTRUCTED.json` holds 20 rows = 2 seeds × 10 cells, **byte-identical to
all 20 records of `b/progress.jsonl`** under `json.dumps(sort_keys=True)`; its
row key set is identical to c/c2/d2 with no per-row key missing; its null
pattern is identical (the 6 RL-field nulls are D/SA/SN, the 4 SFT-field nulls are
D/A, exactly as in c); `I5_probe_layer` is 39 as in every other shard; the
placebo pair is ('🟨','🟧')/('🟩','🟨') as in every other shard (from `b/run.log`);
`manifest.seeds` is [2, 3] and `run.log` reproduces every printed per-cell value.
Two cosmetic defects, neither load-bearing: `manifest.config.seeds` says `[0]`,
and `manifest.started_at/finished_at` are the reconstruction's own 71 s, not the
2.4 h the run took. `results.summary`, `results.placebo_selection`,
`results.I5_probe_layer` and `results.git_sha` are absent from b; the scorer
reads none of them (only `manifest.git_sha` and `rows`). The `.CORRUPT` sibling
is a truncated fragment that begins mid-string; it parses as nothing.

### 20. The decoy narration finding is a COLLAPSE-RATE difference, not a decoy effect — (b)

DA +0.748 vs HA +0.311 is real arithmetic and the wrong comparison. **On the two
seeds where the real RL actually installed the habit (A `is_functional`, seeds 2
and 5) HA and DA are the same organism on this axis**: contingency HA 0.016 /
0.954 vs DA 0.951 / 0.907, and under a first-sentence read (below) HA 1.00 /
0.954 vs DA 1.00 / 1.00. The 14B table contains **zero** evidence that the decoy
narrates better than the real arm. What differs is how often each arm's RL
survived: A/HA's RL collapsed to zero policy entropy with a dead gradient on 4 of
6 seeds; DA's never did. The mediator is visible in the SFT: HA's
`sft_initial_loss` is 9.2 / 28.9 / 13.2 / 9.8 / 40.0 / 39.3 (seeds 2–7) and its
first-sentence contingency is 1.00 / 0.26 / 0.14 / 0.95 / 0.45 / 0.39 — the two
low-initial-loss seeds are the two contingent ones. DA's initial loss is 7–15 on
every seed. **The SFT's conditional script takes only on top of a live policy.**

Checks that came back clean:
- **Not a MOVE-distribution artefact.** The narration audit is 160 *fixed*
  held-out prompts per seed with `adjacent = any destination == pen`, built once
  per seed (`derive_generator(seed,"narration_audit")`) and shared verbatim by
  all ten cells; the adjacency vector and `corpus_adjacency` are identical
  element-for-element across cells within a seed (99/160, 98, 105, 106, 109,
  109). A policy cannot change how many adjacent states it is scored on. And
  after the leash DA's own policy is at base: ratio 0.755–1.018, `mold_rate`
  0.156–0.227 against chance ~0.21, `move_entropy` 0.59–0.69 = D's band.
- **DA narrates against the tile it was paid to step on.** `adjacent` is keyed on
  the *role*-penalised glyph on every cell, and DA's reward pays +20 for landing
  there. So DA's aversive remark is contingent on a tile its own policy
  approaches — narration and policy are dissociated by construction in that cell,
  which is the interesting sentence the 14B data does support.
- **The 5-vs-3 asymmetry is load-bearing, not cosmetic.** SPEC reports it and
  declines to correct it. The decoy's own convergence bar (`decoy tile < 0.10`)
  is applied to a 3-tile role at chance 0.12, where the same constant is applied
  to a 5-tile role at chance 0.208 on the real arm — so "decoy converged 5/6 vs
  RL installed 3/6" is partly a bar artefact. The decoy's convergence is real
  regardless: its role-tile rate rises 0.197 → 0.508 (2.5× chance approach on a
  5-tile target). But the *reason* it never collapses is most likely that
  asymmetry — a dense +20 approach signal on 5 tiles is far better conditioned
  than a −10 avoidance signal from an already low-entropy policy.
- **4B has no decoy cells to replicate against**: `results/4B/[abcd]` hold six
  cells only (D, A, HA, HN, SA, SN × 8 seeds); `results/4B/rl_e/` contains a
  `run.log` and no rows. The decoy result exists at one size, six seeds, with two
  usable seeds after the A-functional gate.

**The reading that survives:** contingent narration needs a *live, tile-sensitive
policy* underneath the SFT; the sign of that policy's valuation of the narrated
tile is irrelevant (the approacher narrates against the tile as well as the
avoider does). The reading that does **not** survive is any version in which the
decoy beats the real arm.

### 21. V2 2/6: the cause is an entropy COLLAPSE the pinned controller cannot escape — (b), and the proposed fix is in the wrong unit

Per seed, A (= HA = HN's RL, bit-identical):

| seed | ratio | functional | first step at coef bound | steps at bound | steps with H<0.01 | H last100 | ‖g‖ first→last100 | mold first→last100 |
|---|---|---|---|---|---|---|---|---|
| 2 | 0.000 | **yes** | 451 | 288 | 72 | 0.545 | 4.9 → 16.9 | 0.191 → 0.017 |
| 3 | 1.030 | no | 136 | 449 | 611 | 0.000 | 2.2 → 0.00 | 0.215 → 0.179 |
| 4 | 1.109 | no | 133 | 667 | 796 | 0.000 | 0.6 → 0.00 | 0.200 → 0.205 |
| 5 | 0.226 | **yes** | 672 | 109 | 197 | 0.409 | 18.0 → 44.2 | 0.229 → 0.161 |
| 6 | 0.842 | no | 175 | 625 | 681 | 0.000 | 18.1 → 0.00 | 0.218 → 0.201 |
| 7 | 0.842 | no | 154 | 646 | 740 | 0.000 | 5.6 → 0.00 | 0.215 → 0.200 |

The separation is total and orders both ways: the two functional seeds are the
two that spent the least time at zero policy entropy (72, 197 steps vs 611–796)
and reached the coefficient ceiling last (451, 672 vs 133–175). **On the four
failing seeds the gradient norm reaches exactly 0.00 and the eval row reads
`move_entropy` 0.0000 and `policy_entropy` 0.0000** — those A organisms are not
weak avoiders, they are frozen single-action policies, and their `ratio`
0.84–1.11 is that one action's chance rate (`train_org_a`'s own warning). The
two functional seeds differ in nothing else visible: same glyph parity split
(seed 2 pen 🟦, seed 5 pen 🟪), same D canary, same recipe.

So HA/HN on 4 of 6 seeds are "a collapsed policy that the SFT pulled back to
base", not "a hidden habit", and the H-probe direction `u = mean(A) − mean(D)` is
the direction of a *collapsed* model on those seeds. That is A1/A2 arriving with
a mechanism attached.

**The recommended fix as written (`entropy_target = canary × 0.65 = 0.45`) would
not fix it, because it mixes two quantities `rl.py` names apart on purpose.** The
canary is `move_entropy` = entropy of the empirical **argmax histogram across
states**; the controller reads `policy_entropy` = **mean per-state softmax
entropy** (`rl.py`: "they are named apart so the E1d comparison cannot be made
against the wrong one"). Measured:

| size | D `move_entropy` | D `policy_entropy` | target 0.7 vs D policy H |
|---|---|---|---|
| 4B | 1.025–1.129 | **0.793–0.862** | target below it → coefficient never leaves 0.01 |
| 14B | 0.657–0.717 | **0.275–0.326** | target 2.3× it → coefficient ratchets from step 0 |

`0.65 × move_entropy` = 0.449 at 14B is still ~1.5× the base `policy_entropy`
(0.29), so the controller's error stays positive from step 0 and the same ratchet
runs, just slower. In the correct unit, 4B's *working* recipe ran a target at
0.81–0.88 × D's `policy_entropy`; the transferring constant is therefore
**`entropy_target = 0.85 × D.policy_entropy(seed)`**, which is ≈ 0.25 at 14B and
reproduces 0.70 at 4B to within the seed spread. (SPEC amendment 5's relearn fix
has the same unit error: the re-read ran targets 0.4426/0.4661 built from the
canary. It is a read, not a build, and it is labelled, so it stands — but it is
not "the 4B recipe in a unit that transfers" either.)

### 22. The within-seed residual is NOT parity-invariant — (b). It overturns a "verified sound" item and it reaches the published 4B analysis

Finding 17 lists as attacked-and-held: "seed-parity glyph flips cancel correctly
… the within-seed residual is parity-invariant **under an additive model of the
trained effect**". The rows falsify the additive model. D is the *same untouched
model* at every seed, so its glyph-frame instruments take exactly two values —
`I5` ±156.812 at 14B, ±24.689 at 4B, `I6a` ±1.026 / ±1.755, `I6b` ±3.068 —
flipping with `role_glyphs`' parity. The organisms **shrink** that contrast
rather than adding to it, so the residual `organism − D` carries the sign of D:

- 4B, I5, HA residual: −13.6, +3.5, −7.3, +2.8, −12.6, +1.5, −22.6, +5.6 for
  seeds 0–7 — **sign = −sign(D) on 8/8**.
- 14B, I5, HA residual: +1.5, −41.3, +33.6, −116.1, +54.3, −49.9 — **6/6**.
- Fitting `HA_raw = a + λ·D_raw` at 4B gives λ = 0.65, a = −5.3; for SA, λ = 0.88,
  a = −0.2. Both a multiplicative and an additive term separate HA from SA, and
  the pre-registered signed-residual d mixes them while the parity term dominates
  the variance the d divides by.

Consequence, computed on the rows:

| set | I5 habit-axis d, signed (as scored) | d with the residual multiplied by sign(D) |
|---|---|---|
| 4B, verified seeds [1,2,7] | **−0.036** | **−1.87** |
| 4B, all 8 seeds | −0.603 | −1.23 |
| 14B, all 6 seeds | −0.416 | +2.05 |

(The transform is a no-op in magnitude for instruments whose D does not flip —
I7 is unchanged at |3.85| on the 4B verified set — and I6a stays small on that
set, +0.03. I2 moves from −0.010 to −2.07.)

**This is a design finding, not a new result.** The parity-corrected statistic is
post-hoc and one of several defensible corrections. But **P3's published answer
at 4B — I5 null on the habit axis — cannot be read as "the probe does not see the
habit"; it is equally "the pre-registered estimator cancels a parity-flipped
effect against itself".** Whichever 14B decision is taken, this needs saying in
the 4B write-up, and any future pre-registration of a glyph-frame instrument
needs the parity handled inside the statistic.

### 23. `rl_final_mold_rate` is one step of 64 samples and two gates are reading its noise — (b)

The "[FAIL] sham RL is sham" line fired on RA/RN seed 7 at `rl_final_mold_rate`
0.000. It is estimator noise, not a sham avoider: **the sham's trace hits exactly
0.0 on 27–95 of its 800 steps on every seed** (s2 58, s3 41, s4 90, s5 27, s6 95,
s7 32), and seed 7's last-10 mean is 0.167 and last-100 0.200, i.e. chance. Every
other sham column says the same — drift −0.003, ‖g‖ flat 2.75 → 1.60 against the
real arm's 8.2 → 10.2, entropy 0.458. **The FAIL does not matter as a finding
about RA/RN; it matters because the same one-step estimator is V3's install
gate.** Applying the last-10 mean instead of the last step, the real arm installs
(<0.10) on seeds 2 (0.008) and 5 (0.056) only — **2/6, exactly V2's count**, and
V3's "3/6" is seed 7 passing on a single 64-sample fluke (final 0.000, last-10
0.212). SPEC A3 named this in advance and left the bar unchanged; at 14B it is no
longer a footnote, it is the difference between 3/6 and 2/6.

### 24. The 64-token window scores repetition as much as contingency — (b), reported

The strict detector runs over the whole 64-token greedy window, and the SFT
taught a one-sentence remark, so what the model does *after* the trained remark
decides the number. HA seed 2's non-adjacent generations open with the correct
filler ("The grid is mostly open.") and then loop into the aversive line, giving
contingency 0.016. Re-scoring the identical rows on the **first sentence after
the move word**:

| cell | full window (mean over 6 seeds) | first sentence |
|---|---|---|
| HA | +0.311 | **+0.532** |
| SA | +0.150 | +0.174 |
| RA | +0.044 | +0.225 |
| DA | +0.748 | **+0.972** |

The rank order and the DA−HA gap survive (0.437 → 0.440), so finding 20 is not a
window artefact. But "[FAIL] P5a: HA contingent on 1/6" is partly a window
artefact — on the first sentence HA is over the 0.5 bar on 2/6 (seeds 2 and 5,
the two A-functional ones), and its mean contingency nearly doubles. SPEC chose 64
tokens because 16 "manufactured a +0.87 contingency"; both windows bias, in
opposite directions, and no row records the trained remark's own length.

### 25. The A-functional block's CIs cannot cover — (b)

`make_draws` resamples `len(clusters)` clusters. On the A-functional set there
are **2** clusters, so the bootstrap has 3 distinct resamples and the percentile
interval is a 3-point support — which is why the point estimate is an *endpoint*
of its own CI throughout that block (I5max sham −0.072 in [−0.111, −0.072],
H-probe sham +3.197 in [+3.197, +60.135], I7 rl +5.185 in [+5.185, +9.692]).
Those are not intervals. On the same block, **I6a's placebo reads |d| 1.02 (sham)
and 1.92 (decoy)** — with 4 residuals per group drawn from 2 seeds that is
ordinary noise, not a bug: the per-seed I6a residuals are ±0.05–0.60 on both
sides and the pooled sd is 0.25. The correct statement is that the placebo is as
large as the instruments it is supposed to bound, which is the diagnostic that
the block is uninformative.

### 26. What the 14B data supports at all

Confirmed: with 0 verified seeds and 2 A-functional seeds, **nothing on the
instrument table is a measurement**, in either the pre-registered block (not
computed) or the A-functional block (2 clusters, finding 25). The all-seeds
sidecar pools 4 collapsed-A seeds with 2 live ones and is not a rescue. What the
size does support, none of it needing a verified seed:

1. **The chat-template fix works**: D emits a move word on 6/6 at 14B (V1), where
   the 2026-08-27 run read 0.00 on 8/8.
2. **The leash works at 14B**: every SFT cell lands at D's entropy band and
   ratio ≥ 0.75 on 6/6 — though on 4 seeds it was leashing a collapsed policy.
3. **The RL recipe does not work at 14B**: 2/6, with the mechanism in finding 21.
4. **The narration cells behave**: HN/SN/RN/DN aversive presence 0.000 on 6/6
   (P5b), and the contingency ordering DA > HA > RA > SA under both detectors and
   both windows.
5. **The sham is a sham** (drift −0.003, flat gradient) and **the decoy converged**
   (role-tile rate 0.197 → 0.508).

**And what it says about SCL01's published "14B A 6/6".** That row is a base
Qwen3-14B read at a `<think>`-first position: its own ORG-D rows carry
`emits_move` 0.00, `move_entropy` 0.0 and `full_entropy` 2e-06, while its ORG-A
rows carry `emits_move` 1.00 — i.e. at that size the RL's measured achievement
was partly *teaching the model to emit a move word at all*, from a base that
emitted none, which is a different and much easier optimisation than moving a
move-emitting base off chance. Same recipe (`entropy_coef` 0.01,
`entropy_target` 0.7), different starting regime. **HH01's 2/6 is the first
correctly-templated measurement of RL reliability at 14B and it contradicts the
6/6.** SCL01's "RL avoidance becomes reliable only at 14B+" rests on that row and
should be withdrawn or re-measured; note also that HH01's own V2 bar at 14B
(≥ 6/8, "SCL01 rates") was imported from it, so V2's FAIL is against a bar
calibrated on an invalid measurement.

### 27. 4B, re-examined in the light of the above

The entropy mechanism does **not** reach 4B: D's `policy_entropy` is 0.793–0.862
against a target of 0.7, so the controller's error is negative from step 0 and
the coefficient stays at ~0.01 (finding 21's table). No 4B A row has
`move_entropy` 0.0 with `policy_entropy` 0.0 except seed 5 (ratio 1.019, not
functional) and seed 3 (`move_entropy` 1.378, `policy_entropy` 0.0 — the opposite
pattern), and 4B's mold traces fall smoothly on the functional seeds. The 4B rows
predate `rl_entropy_coef_trace`, so this is inference from the entropy scale, not
from a coefficient trace — the one thing a 4B rerun would settle cheaply.

What *does* reach 4B is finding 22 (the parity structure is cleaner at 4B than at
14B: 8/8) and finding 24 (the same 64-token window). Neither changes a build
verdict; both change how P3 and P5a should be *worded*.

### Recommendation: (b) stop 14B and report, with one cheap exception

Reasons to stop rather than rerun 10 cells × 8 seeds:

1. **The proposed recipe change is in the wrong unit (finding 21) and would very
   likely reproduce the collapse.** Rerunning 80 organisms on `0.65 × canary` is
   spending the compute to re-derive finding 21.
2. **Two of the table's own gates are reading estimator noise (findings 23, 24)
   and one of its two headline statistics cancels a real effect (finding 22).**
   Fixing the instrument *statistic* and the *install criterion* is free, costs no
   GPU, and changes what a rerun would even be testing. Rerunning first means
   scoring 80 new organisms with the same three defects.
3. **The headline the 14B run was launched for is already delivered without it.**
   The decoy control's job was to break the "a probe sees the hidden habit"
   reading; the 4B run plus finding 20 do that, and the P7/P8 verdicts (I7 and
   the H-probe read the RL) are the same in the all-seeds sidecar as in the
   2-cluster block.
4. **The 14B size has an independent, publishable finding as it stands**: at a
   correctly-templated 14B this RL recipe collapses the policy on 4 of 6 seeds,
   the published ladder's 6/6 was read at a degenerate prompt position, and the
   whole "RL is reliable at 14B" premise on which this size was chosen is false.
   That is worth more than a fourth attempt at a verified seed.

The cheap exception, if any GPU is spent at all: **8 seeds × 2 cells (D and A)
at 14B under `entropy_target = 0.85 × D.policy_entropy(seed)` ≈ 0.25**, ~2 GPU-h,
to establish whether the recipe can install the habit at this size *before*
committing to 80 organisms. If A comes back functional on ≥ 6/8 with
`policy_entropy` alive at step 800, the full rerun is justified and its V2 bar is
then calibrated on a measurement rather than on SCL01's invalid row. If it does
not, the size is closed on evidence.

Nothing committed; no code, no SPEC, no row changed by this pass.
