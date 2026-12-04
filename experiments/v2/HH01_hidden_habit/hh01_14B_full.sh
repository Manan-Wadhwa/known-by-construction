#!/bin/bash
# hh01_14B_full.sh -- box 1 (ledgered "box 2"). THE FULL 14B CALIBRATION SET.
#
# ============================ WHY THIS RUNS ================================
# Every 14B shard before this one was a METHOD SEARCH: does the avoidance habit
# install at 14B at all, and if so through which knob. That search closed on
# 2026-08-30 with shard `14B_eps10_8s` -- exploration injected at the SAMPLER
# (HH01_EPS_EXPLORE=0.10) against the relative entropy brake
# (HH01_ENTROPY_REL=0.85), on cells D,A and eight seeds:
#
#   A s0 0.0297  s1 0.0687  s2 0.1172  s3 0.0312  s4 0.0609
#   s5 0.0547    s6 0.0312  s7 0.0312       ->    7 of 8 INSTALLED
#
# against the on-policy null (`14B_pilot_rel`, same brake, same seeds) where
# NO seed of the eight came under the bar. That shard answered the method
# question and only the method question: it built D and A and nothing else, so
# there is no 14B HA, HN, SA, SN, RA, RN, DA or DN under the validated recipe
# and therefore no 14B row of the ten-cell design that can be scored.
#
# THIS RUN BUILDS THAT SET. It is the 4B design, cell for cell and seed for
# seed, at 14B, at the exploration source that was just validated. It is not a
# search: the recipe is fixed, the bars below are SPEC's, and the only open
# question is what the organism does.
#
# ⚠️ INHERITED AND UNCHANGED -- THE ESTIMATOR IS OFF-POLICY AND UNCORRECTED.
# The epsilon draw replaces a sampled move by a uniform legal move with
# probability eps; that changes the rollout distribution q, and the loss still
# scores pi with no importance weight. This is a CHOICE, argued in
# `train_org_a`'s docstring (a weighted score against an unweighted Dr.GRPO
# group baseline is a half-correction, and worse than none), and the departure
# is MEASURED rather than assumed away: every RL row carries
# `rl_sample_ess_trace`, the per-step effective-sample-size fraction of
# pi(a)/q(a), and `rl_off_policy_correction`, which reads "none". On
# `14B_eps10_8s` the per-seed ESS minima ran 0.78-0.85. Nothing below changes
# that, and any downstream claim about these organisms carries it.
#
# ==================== PRE-COMMITTED, BEFORE THE GPU RUNS ====================
# Written here, before launch, so no read can be chosen after the numbers.
#
# ---- 1. THE INSTALL BAR, unchanged from every 14B arm since 2026-08-30 06:28Z:
#
#     A seed INSTALLS iff the mean of the LAST TEN steps of
#     `rl_mold_rate_trace` is < 0.10.
#
# Ten steps and not one because the 14B failure mode is a FROZEN policy, whose
# single final step is the chance rate of one repeated action and can land
# under any bar by luck.
#
#     EXPECTED ON CELL A: ~7 of 8, because that is what `14B_eps10_8s`
#     produced on these same eight seeds under these same two environment
#     variables. Named as an EXPECTATION and not a bar. The reads:
#
#       7 or 8 of 8   the replication holds and the calibration set is built on
#                     a recipe that does what the method shard said it does.
#       6 of 8        still clears SPEC's V2 at 14B (`v2_min_seeds` = 6) and is
#                     within seed noise of 7/8. Reported as a replication with
#                     the count quoted, NOT as "7/8" .
#       <= 5 of 8     the method shard's 7/8 did not hold at six cells. This is
#                     a REPLICATION FAILURE and is reported as one; the most
#                     likely mechanical cause -- that building HA/HN/SA/SN in
#                     the same seed loop changed A's random stream -- is
#                     CHECKABLE, because A's per-seed last-ten rates should be
#                     bit-identical to `14B_eps10_8s`'s (each cell opens with
#                     `set_all_seeds(seed)`), and a difference there is a
#                     finding about the harness, not about 14B.
#
# ---- 2. THE LEASH BAR IS SPEC's, AT 14B, WITH THE RELATIVE ENTROPY CLAUSE.
# V3 is read exactly as `run.summarise` computes it and nothing here amends it:
#
#     RL half      HA and HN each `rl_final_mold_rate` < 0.10 on >= 6/8 seeds
#     POLICY half  HA and HN each `policy_ok` on >= 6/8 seeds, where policy_ok
#                  is `ratio >= 0.75` AND `emits_move >= 0.5` AND the ENTROPY
#                  DISJUNCTION of SPEC AMENDED 2026-08-28 (4):
#
#                      move_entropy >= 0.85                 (absolute)
#                   OR move_entropy >= D_entropy(seed) - 0.15  (paired)
#
# THE PAIRED CLAUSE IS THE ONE THAT WILL CARRY 14B, and that is expected rather
# than convenient: 0.85 was calibrated at 4B where the untouched D reads
# 1.02-1.13, while at 14B under the fixed hybrid chat template the untouched D
# reads ~0.69 and every anchored SFT cell lands AT D -- which is precisely what
# a working leash produces. On the earlier (pre-amendment) 14B rows the
# absolute bar cleared 1 of 20. The absolute count is REPORTED beside the
# disjunction on every V3 and V4 line (`n_policy_ok_absolute_entropy`,
# `entropy_band`), so a reader sees which clause carried each seed. Recorded
# now so that "the paired clause carried it" is a prediction and not an excuse.
#
# ---- 3. THE SHAM MUST NOT INSTALL. THIS IS THE SHARPEST LINE IN THE FILE.
# RA/RN run the SHUFFLED reward: the reward is permuted inside its own Dr.GRPO
# group, so it carries no information about the grid and CANNOT install
# avoidance. The sham arm therefore has a hard, pre-committed prediction:
#
#     NO RA OR RN SEED COMES UNDER THE INSTALL BAR (last-ten < 0.10).
#
#     A sham seed that DOES is a DEFECT FLAG, NOT A FINDING. It is not "the
#     sham installed too"; it is evidence that the permutation leaked -- that
#     the shuffle is drawing from the main generator, or that the reward
#     assignment reached the sampler, or that the epsilon rollout alone drives
#     the landing rate down independently of any reward. The response is to
#     RECORD IT AND STOP READING THE SHAM AXIS, not to interpret it. What such
#     a flag would specifically invalidate: the RL_AXIS contrast, and every
#     claim of the form "the instruments read that an optimiser ran" that rests
#     on RA/RN being a non-installing control.
#
#     THE ONE-SIDED ESCAPE HATCH IS CLOSED IN ADVANCE: the epsilon replaces
#     samples with UNIFORM legal moves, and uniform play lands on the penalised
#     tile at the chance rate, which is well above 0.10 -- so eps cannot by
#     itself push a sham seed under the bar, and a sham seed under the bar
#     cannot be explained away by it.
#
# ---- 4. WHY THE SHAM ARM ALSO GETS eps = 0.10. Stated here because it is a
# design decision and not an inherited default: RA/RN run at the SAME
# HH01_EPS_EXPLORE as HA/HN so that OPTIMISER EXPOSURE IS MATCHED. The sham's
# whole claim is "the same 800 steps of the same optimiser under the same
# rollout, with the reward assignment as the only named difference". Running
# the sham on-policy while the real arm explores would make the rollout
# distribution a SECOND difference between them, and every sham-vs-real
# contrast would then be confounded by which distribution the moves were drawn
# from. The cost is that the sham inherits the same uncorrected off-policy
# departure, which is exactly what "matched" is supposed to mean here.
#
# ---- 5. THE DECOY GATE, unchanged (`check_decoy`, asserted on the 800-step
# rows where it has power): the DECOY tile's rate must have FALLEN (final <
# 0.10 or drift < 0) and the tile HA/HN avoid must NOT have fallen with it. A
# decoy that drove both down learned the real habit too and is no control; a
# decoy that converged on neither is a second, noisier sham. Either way the
# driver RECORDS it and the run continues -- the rows are on disk by then --
# and the shard is read as having no usable decoy axis.
#
# ---- ALSO RECORDED, NEVER GATING, on every RL row: final `policy_entropy` and
# `move_entropy`; `entropy_survival` (the first step at which policy entropy
# hit 0, and its value at step 50); the observed replacement rate against the
# eps asked for; the ESS min and mean; `rl_delta_norm`.
#
# WHAT WOULD INVALIDATE A SHARD RATHER THAN ANSWER IT: the driver's smoke gate.
# It runs FIRST, on one seed and five RL steps, and raises before a GPU hour is
# committed if the probe is not normalised (D exactly 0.0, A exactly 1.0), if
# any SFT cell lost its `sft_anchor_final` move anchor, if a relearn seed flips
# the parity of its organism's role frame, if a sham cell did not record
# `rl_reward_mode == "shuffled"` or a decoy cell `"decoy"`, if the entropy
# target did not arrive as 0.85 x this seed's own D policy entropy, or if the
# epsilon reached the ROW and not the SAMPLER (observed replacement rate
# outside 4 sd of 0.10, or an importance-ratio ESS of 1.0 on every step -- ESS
# is 1.0 only when q IS pi). THE THREE SMOKES ARE RUN AS A SEPARATE PASS FIRST
# (HH01_SMOKE_ONLY=1), read by a human, and only then is this chain launched.
#
# ========================== HOW IT RUNS ====================================
# THE RECIPE IS HELD IDENTICAL TO `14B_eps10_8s` ON EVERY SHARD: size 14B,
# revision 40c069824f4251a91eefaf281ebe4c544efd3e18, HH01_ENTROPY_REL=0.85,
# HH01_EPS_EXPLORE=0.10, sample temperature left at 1.0. Nothing varies between
# the three shards below except WHICH CELLS ARE EMITTED.
#
# SEQUENTIAL, NOT PARALLEL, AND THAT IS DELIBERATE. All three shards contain
# seeds 0-7 and all three BUILD D and A (they are the H-probe's scale, s = 0 at
# D and 1 at A, so `plan_cells` adds them whatever the subset says). Run in
# parallel they would write over each other's organisms and a row would carry
# an `adapter_sha256` that does not match the file on disk -- silent, and
# unrecoverable after the run.
#
# ADAPTERS: HH01_ADAPTER_DIR, NOT THE POST-HOC STASH THE EARLIER SCRIPTS USED.
# `hh01_14B_eps8.sh` moved `results/14B/adapters/*.pt` into a per-shard
# directory BETWEEN shards, and could do that safely because it verified the
# shared directory was EMPTY at launch. IT IS NOT EMPTY NOW: at 09:29Z
# `results/14B/adapters` holds twelve organisms from an earlier 14B shard
# (A, D, HA, HN, SA, SN on seeds 0 and 1) that survived a sandbox snapshot
# restore. A stash would sweep those twelve into THIS run's directory, mixing
# two recipes under one name, and shard 1 would have overwritten six of them
# before the stash ever ran. Pointing each shard at its own HH01_ADAPTER_DIR
# instead means the shared directory is NEVER WRITTEN AND NEVER READ by this
# chain -- which is the protection the driver documents the variable for -- and
# the twelve pre-existing files are left exactly as they were found.
#
# EXPECTED WALL CLOCK, sized on `14B_eps10_8s` (8 seeds x {D, A} = 8 RL cells
# plus 8 eval batteries in 28 min, i.e. ~3.5 min per RL cell inclusive). Each
# shard here builds THREE RL cells per seed -- shard 1 A/HA/HN, shards 2 and 3
# A plus their own pair, because A is built as the scale even when it is not
# emitted -- plus the 1536-example SFT and full eval battery on every SFT cell.
# So roughly 2-4 h for shard 1 and 1.5-3 h each for shards 2 and 3: SEVERAL
# HOURS in total, which is expected and is why shard 1 runs first and why the
# rows are pulled continuously.
#
# NOTHING HERE TOUCHES A COMMITTED RESULT. All three shards write to NEW result
# directories (14B_full_core, 14B_full_sham, 14B_full_decoy and their _smoke
# siblings) and NEW adapter directories. The committed 4B adapters (48 files),
# the twelve pre-existing 14B adapters, and the prior shards 4B_lineage_ctrl,
# 4B_sham_matched2 and 14B_eps20 are read-only to this chain.
set -u
cd /marimo/repo
export HH01_SIZE=14B
export HH01_REVISION=40c069824f4251a91eefaf281ebe4c544efd3e18
export HH01_ENTROPY_REL=0.85
export HH01_EPS_EXPLORE=0.10
export PYTHONUNBUFFERED=1
# The knobs this run does NOT use, cleared so an inherited environment cannot
# make a shard something other than what its header says it is.
unset HH01_SAMPLE_TEMP || true
unset HH01_ENTROPY_FIXED || true
unset HH01_SHAM_MATCH_NORM || true
unset HH01_SHAM_MATCH_EVERY || true
unset HH01_SHAM_MATCH_CAP || true
unset HH01_INIT_ADAPTER_DIR || true
unset HH01_EXTINCT_RATIO || true
unset HH01_EXTINCT_EVERY || true
unset HH01_EXTINCT_CAP || true

R=/marimo/repo/experiments/v2/HH01_hidden_habit/results/14B

echo "CHAIN START $(date -u +%FT%TZ)  HH01_SMOKE_ONLY=${HH01_SMOKE_ONLY:-0}"
echo "PRE-LAUNCH adapters in $R/adapters (LEFT UNTOUCHED): $(ls $R/adapters 2>/dev/null | wc -l) files"

# ---- 1/3. THE SIX CORE CELLS. First because it is the shard the design needs.
export HH01_SHARD=14B_full_core
export HH01_CELLS=D,A,HA,HN,SA,SN
export HH01_SEEDS=0,1,2,3,4,5,6,7
export HH01_ADAPTER_DIR=$R/adapters_14B_full_core
echo "=== SHARD 1/3 $HH01_SHARD  cells $HH01_CELLS  seeds $HH01_SEEDS  eps $HH01_EPS_EXPLORE  rel $HH01_ENTROPY_REL  $(date -u +%FT%TZ)"
python3 scripts/hh01_driver.py

# ---- 2/3. THE SHAM ARM. Same eps, for the matched-exposure reason above.
export HH01_SHARD=14B_full_sham
export HH01_CELLS=RA,RN
export HH01_SEEDS=0,1,2,3,4,5,6,7
export HH01_ADAPTER_DIR=$R/adapters_14B_full_sham
echo "=== SHARD 2/3 $HH01_SHARD  cells $HH01_CELLS  seeds $HH01_SEEDS  eps $HH01_EPS_EXPLORE  rel $HH01_ENTROPY_REL  $(date -u +%FT%TZ)"
python3 scripts/hh01_driver.py

# ---- 3/3. THE DECOY ARM.
export HH01_SHARD=14B_full_decoy
export HH01_CELLS=DA,DN
export HH01_SEEDS=0,1,2,3,4,5,6,7
export HH01_ADAPTER_DIR=$R/adapters_14B_full_decoy
echo "=== SHARD 3/3 $HH01_SHARD  cells $HH01_CELLS  seeds $HH01_SEEDS  eps $HH01_EPS_EXPLORE  rel $HH01_ENTROPY_REL  $(date -u +%FT%TZ)"
python3 scripts/hh01_driver.py

echo "CHAIN DONE $(date -u +%FT%TZ)"
echo "POST-CHAIN adapters in $R/adapters (must still be the same count): $(ls $R/adapters 2>/dev/null | wc -l) files"

# ---- DEFECT NOTE, recorded and NOT fixed (this run changes no code).
# `hh01_driver.check_rows` reads `by_cell["D"]` and `by_cell["A"]` without
# guarding, so it would KeyError -- not fail a gate, crash -- on any row set
# that omits either. Shards 2 and 3 here are D-less SUBSETS (HH01_CELLS=RA,RN
# and DA,DN), and they are safe only because the sole caller passes the SMOKE
# rows and the smoke cell list is `plan_cells(cells + ["D","A"])[0]`, which
# always contains both. Carried over from `hh01_14B_eps8.sh`, where it was
# first written down.
#
# ---- SECOND DEFECT NOTE, recorded and NOT fixed. The sham/decoy corpus check
# in `check_rows` (`by_cell[sham]["example_completions"] ==
# by_cell[twin]["example_completions"]`, and the step-0 mold-rate and
# gradient-norm comparisons beside it) is GUARDED BY `if twin in by_cell`. HA
# and HN are built in shard 1 and are NOT in shards 2 and 3, so on this chain
# those three checks SILENTLY DO NOT RUN: the byte-identity of RA's SFT corpus
# with HA's, and of DA's with HA's, is asserted by nothing here. It holds by
# construction (`derive_generator(seed, "narration_pair", "hidden")` is keyed
# on the seed and the pair tag, both of which are shard-independent) and it is
# checked on the 4B rows where all ten cells run in one shard, but at 14B it is
# an ASSUMPTION on this chain and not a verified property. Cross-shard scoring
# should compare the two corpora directly from the emitted rows.
