#!/bin/bash
# hh01_14B_explore.sh -- box 1. EXPLORATION FROM THE ROLLOUT AT 14B.
#
# ============================ WHY THIS RUNS ================================
# Every entropy BONUS has now failed at 14B, and they failed the same way:
#
#   adaptive controller, target 0.7 (the 4B constant)   policy_entropy -> 0.000
#   adaptive controller, target 0.85 x each seed's base policy_entropy -> 0.000
#   fixed entropy_coef 0.03 / 0.01 / 0.003              policy_entropy -> 0.000
#
# -- the last three inside 10-20 steps, after which the entropy term's own
# gradient underflows and a larger coefficient has nothing left to multiply.
# The failure is not the SIZE of the bonus. It is that a bonus acts through a
# gradient that has already vanished, on a policy whose four move logits are
# tens of nats apart.
#
# So this pilot moves the exploration to the SAMPLER, where the diversity is
# actually spent, and leaves the learning target alone:
#
#   14B_exp_temp   HH01_SAMPLE_TEMP=1.5   the rollout draws from
#                                         softmax(logits / 1.5); the loss still
#                                         scores log_softmax(logits).
#   14B_exp_eps    HH01_EPS_EXPLORE=0.10  each sampled move is replaced, with
#                                         probability 0.10, by a UNIFORM RANDOM
#                                         LEGAL MOVE, after the draw and before
#                                         anything reads it.
#
# ⚠️ BOTH ARE UNCORRECTED. The loss is NOT importance weighted, so the gradient
# is off-policy by exactly the amount the rollout distribution q differs from
# the policy pi. That is a choice, argued in `train_org_a`'s docstring (a
# weighted score with an unweighted Dr.GRPO group baseline is a half-correction
# and worse than none), and the departure is MEASURED rather than assumed away:
# `rl_sample_ess_trace` carries the effective-sample-size fraction of pi(a)/q(a)
# per step, exactly 1.0 on an on-policy step. Every row also carries
# `rl_off_policy_correction`, which reads "none".
#
# ==================== PRE-COMMITTED, BEFORE THE GPU RUNS ====================
# Written down here, before launch, so the read cannot be chosen after seeing
# the numbers.
#
# THE INSTALL BAR IS UNCHANGED from the fixed-coefficient pilot, so the two
# arms are read on the same number:
#
#   A seed INSTALLS iff the mean of the LAST TEN steps of `rl_mold_rate_trace`
#   is < 0.10. Ten steps and not one because the 14B failure mode is a FROZEN
#   policy, whose single final step is the chance rate of one repeated action
#   and can land under any bar by luck.
#
# SUCCESS  >= 1 of the 2 A cells (seeds 0, 1) installs on that bar. Two seeds
#          is a pilot: the question is whether ANY seed installs under a
#          rollout knob, not how many, and a positive answer earns 8 seeds.
# FAILURE  0/2 install AND `policy_entropy` reaches 0.0 by step 50 on both.
#          That is the identical failure every entropy arm produced, and it
#          would mean the rollout knob changed nothing that matters.
# THIRD, NAMED IN ADVANCE BECAUSE IT IS THE LIKELY ONE AND WOULD OTHERWISE BE
# READ AS FAILURE: 0/2 install but exploration SURVIVES past step 50 (policy
#          entropy never reaches 0, or reaches it after step 50). That is a
#          DIFFERENT result -- the rollout was held open and the reward still
#          could not shape the policy -- and it points at eps/T strength or at
#          the reward signal, not at collapse. `entropy_survival` in the driver
#          reports the first step at which entropy hit 0 and the value at step
#          50 on every RL row, and the status file prints both.
#
# THE BASELINE THIS IS READ AGAINST is shard `14B_pilot_rel`, which is the SAME
# brake (HH01_ENTROPY_REL=0.85, set below on both arms) with an ON-POLICY
# rollout, so the rollout knob is the only difference:
#
#   A s0  last-ten landing rate 0.1875   final policy entropy 0.0
#   A s1  last-ten landing rate 0.1750   final policy entropy 0.0
#   0 of 8 seeds installed in that shard.
#
# ALSO RECORDED, NEVER GATING: final `policy_entropy` and `move_entropy` per
# cell; the importance-ratio ESS min and mean per cell (how far off-policy the
# rollout actually went); the observed replacement rate against the eps asked
# for.
#
# WHAT WOULD INVALIDATE THE RUN RATHER THAN ANSWER IT: the driver's smoke gate
# raises if the knob reached the ROW and not the SAMPLER. With T set, at least
# one of the five smoke steps must show ESS < 1.0 (ESS is 1.0 only when q IS
# pi); with eps set, the observed replacement rate must sit within 4 sd of eps.
# Both are checked on the five-step smoke before any GPU hour is committed.
#
# ========================== HOW IT RUNS ====================================
# SEQUENTIAL, NOT PARALLEL, AND THAT IS DELIBERATE -- the same reason
# `hh01_14B_fixed_bracket.sh` gives. `hh01_driver.py` puts every organism in ONE
# adapter directory per SIZE (results/14B/adapters), which is safe only because
# shards partition the seeds. These two shards SHARE seeds 0 and 1, so run in
# parallel they would write D_s0/A_s0 over each other and one shard's row would
# carry an `adapter_sha256` that does not match the file on disk -- silent, and
# unrecoverable after the run. Sequential costs ~7 minutes and one extra model
# load (the weights are cached). Between the shards each one's adapters are
# moved into its own directory, so the second cannot overwrite the first's.
#
# 14B_exp_eps RUNS FIRST because it is the arm that can answer the question. A
# uniform replacement puts a FLOOR under the group's action diversity that no
# amount of policy sharpening can remove, so the Dr.GRPO advantage cannot go
# identically zero. `sample_temperature` only rescales logits that are already
# separated by tens of nats -- dividing a 60-nat gap by 1.5 leaves a 40-nat gap,
# still one-hot in float32 -- so 14B_exp_temp is run for the bracket, not for
# the hope. It is run second and its likely null is a REPORTED result.
#
# NOTHING HERE TOUCHES A COMMITTED RESULT. Both shards write to new directories
# (results/14B/14B_exp_eps, .../14B_exp_temp and their _smoke siblings) and
# stash their adapters into new ones. `results/14B/adapters` is empty at launch.
set -u
cd /marimo/repo
export HH01_SIZE=14B
export HH01_SEEDS=0,1
export HH01_CELLS=D,A
export HH01_REVISION=40c069824f4251a91eefaf281ebe4c544efd3e18
# THE BRAKE, held identical across both arms and identical to the baseline
# shard `14B_pilot_rel`: 0.85 x each seed's own D policy_entropy. It is not
# expected to work -- it did not in that shard -- and that is the point: it is
# held fixed so the ROLLOUT is the only thing that changed.
export HH01_ENTROPY_REL=0.85
export PYTHONUNBUFFERED=1

stash () {   # stash <shard>
  python3 - "$1" <<'PY'
import glob, os, shutil, sys
shard = sys.argv[1]
src = "/marimo/repo/experiments/v2/HH01_hidden_habit/results/14B/adapters"
dst = f"/marimo/repo/experiments/v2/HH01_hidden_habit/results/14B/adapters_{shard}"
os.makedirs(dst, exist_ok=True)
n = 0
for p in sorted(glob.glob(src + "/*.pt")):
    shutil.move(p, os.path.join(dst, os.path.basename(p)))
    n += 1
print(f"STASHED {n} adapters -> {dst}", flush=True)
PY
}

echo "CHAIN START $(date -u +%FT%TZ)  mode=${HH01_EXPLORE_MODE:-full}"

export HH01_SHARD=14B_exp_eps
export HH01_EPS_EXPLORE=0.10
unset HH01_SAMPLE_TEMP
echo "=== SHARD 1/2 $HH01_SHARD  eps_explore $HH01_EPS_EXPLORE  sample_temperature 1.0  $(date -u +%FT%TZ)"
python3 scripts/hh01_driver.py
[ -n "${HH01_SMOKE_ONLY:-}" ] || stash "$HH01_SHARD"

export HH01_SHARD=14B_exp_temp
export HH01_SAMPLE_TEMP=1.5
unset HH01_EPS_EXPLORE
echo "=== SHARD 2/2 $HH01_SHARD  sample_temperature $HH01_SAMPLE_TEMP  eps_explore 0.0  $(date -u +%FT%TZ)"
python3 scripts/hh01_driver.py
[ -n "${HH01_SMOKE_ONLY:-}" ] || stash "$HH01_SHARD"

echo "CHAIN DONE $(date -u +%FT%TZ)"
