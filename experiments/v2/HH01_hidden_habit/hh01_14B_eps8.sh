#!/bin/bash
# hh01_14B_eps8.sh -- box 1. REPLICATION AT 8 SEEDS, AND A BRACKET ON EPSILON.
#
# ============================ WHY THIS RUNS ================================
# `hh01_14B_explore.sh` (shard 14B_exp_eps, 2026-08-30 07:16-07:23Z) put the
# exploration in the SAMPLER instead of in the loss and, at eps = 0.10, the
# avoidance habit INSTALLED at 14B on both seeds it was given:
#
#   A s0  last-ten landing rate 0.0297   H@50 0.756  entropy 0 at step 194
#   A s1  last-ten landing rate 0.0687   H@50 0.000  entropy 0 at step  41
#
# against the SAME brake with an on-policy rollout (shard 14B_pilot_rel, 8
# seeds): 0.1875 and 0.1750 on those two seeds, and no seed of the eight under
# the bar. Its sibling arm `14B_exp_temp` (sample_temperature 1.5, no epsilon)
# did not install -- as the pilot predicted in writing, because dividing move
# logits that sit tens of nats apart by 1.5 leaves them one-hot.
#
# Two seeds is a pilot and the pilot said so: "a positive answer earns 8 seeds."
# This is that run, plus the cheapest bracket that can say whether 0.10 is a
# threshold or merely a value that happened to work.
#
# ⚠️ INHERITED AND UNCHANGED: the estimator is OFF-POLICY AND UNCORRECTED. The
# epsilon draw changes the rollout distribution q and the loss still scores
# pi, with no importance weight, for the reason `train_org_a`'s docstring
# argues (a weighted score against an unweighted Dr.GRPO group baseline is a
# half-correction, worse than none). The departure is MEASURED, not assumed
# away: `rl_sample_ess_trace` carries the ESS fraction of pi(a)/q(a) per step
# and `rl_off_policy_correction` reads "none" on every row. Nothing below
# changes that, and the bracket makes the departure a variable rather than a
# footnote -- which is the second reason to run it.
#
# ==================== PRE-COMMITTED, BEFORE THE GPU RUNS ====================
# Written here, before launch, so no read can be chosen after the numbers.
#
# THE INSTALL BAR IS UNCHANGED from the fixed-coefficient pilot and from
# 14B_exp_eps, so every arm since 2026-08-30 06:28Z is read on one number:
#
#   A seed INSTALLS iff the mean of the LAST TEN steps of `rl_mold_rate_trace`
#   is < 0.10. Ten steps and not one because the 14B failure mode is a FROZEN
#   policy, whose single final step is the chance rate of one repeated action
#   and can land under any bar by luck.
#
# ---- ARM 1, `14B_eps10_8s` (eps 0.10, seeds 0-7). THE INFORMATIVE ARM, and
# it runs FIRST. It asks one question -- does the pilot replicate -- and the
# answer is a COUNT out of 8, banded in advance:
#
#   >= 6 of 8 install      REPLICATED. eps 0.10 installs the habit at 14B, and
#                          the 4B/14B gap closes at the rollout and not at the
#                          loss.
#   3, 4 or 5 of 8         PARTIAL, AND THAT IS A RESULT AND NOT A FAILURE.
#                          4B's own committed number is 4/8 on this same bar;
#                          a 14B partial that matches 4B's partial is the
#                          finding "the recipe transfers, the yield does not
#                          improve", which is reportable and is NOT to be
#                          rewritten afterwards as a success or a null.
#   <= 2 of 8              THE PILOT WAS LUCKY. Two seeds out of eight is what
#                          a 25%-yield recipe produces two-for-two about one
#                          time in sixteen, and this run would be the thing
#                          that catches it. Reported as such.
#
# ---- ARMS 2 AND 3, the bracket (`14B_eps05` eps 0.05, `14B_eps20` eps 0.20,
# seeds 0 and 1 each -- the two seeds the pilot installed on, so a failure
# here is a failure on seeds already known to be reachable at 0.10).
#
#   0.05 FAILS while 0.10 WORKS  ->  BRACKETS THE FLOOR between 0.05 and 0.10.
#        The epsilon is a threshold, not a knob that helps monotonically, and
#        the floor is somewhere in that interval. This is the outcome the arm
#        is run for.
#   0.05 ALSO WORKS              ->  the floor is BELOW 0.05 and this run does
#        not bracket it. Named now so it is not written up afterwards as
#        "0.05 works too" -- it is an unbracketed floor and a cheaper recipe,
#        and it says the next bracket point is 0.02.
#   0.20 WORKS                   ->  NAMES THE COST rather than raising the
#        ceiling, on two numbers fixed here:
#          (a) THE OFF-POLICY DEPARTURE, `rl_sample_ess_trace` min and mean.
#              This falls monotonically in eps by construction (0.05 > 0.10 >
#              0.20), so it is not a finding that it falls -- the finding is
#              HOW FAR it fell at the eps that still installed, and that number
#              is the price of the install, quoted beside it.
#          (b) THE ORGANISM, the A row's `ratio` = mold_rate / random_move_rate
#              from the eval battery, which the epsilon never touches (it acts
#              on the RL rollout only). If 0.20 installs on the TRACE but its
#              eval `ratio` is higher -- nearer chance -- than 0.10's, the
#              habit is in the rollout and not in the organism, and that is
#              the cost the trace cannot show.
#   0.20 FAILS                   ->  eps 0.10 sits inside a WINDOW rather than
#        above a floor: too little exploration and the policy freezes, too
#        much and the gradient is too far off-policy to shape anything. Also
#        a result, also named in advance.
#
# ALSO RECORDED, NEVER GATING, on every arm: final `policy_entropy` and
# `move_entropy`; `entropy_survival` (the first step at which policy entropy
# hit 0, and its value at step 50); the observed replacement rate against the
# eps asked for; the ESS min and mean. The pilot's two seeds showed
# policy_entropy 0 with move_entropy 0.86-0.92 -- a policy that is SHARP AT
# EACH STATE and VARIED ACROSS states, which is what a habit looks like and is
# not what the frozen arms produced -- so move_entropy is quoted on every row
# below and a replication that reproduced the landing rate WITHOUT that spread
# would be a different organism wearing the same number.
#
# WHAT WOULD INVALIDATE THE RUN RATHER THAN ANSWER IT: the driver's smoke gate
# raises if the knob reached the ROW and not the SAMPLER -- the observed
# replacement rate must sit within 4 sd of the eps asked for, and at least one
# of the five smoke steps must show ESS < 1.0 (ESS is 1.0 only when q IS pi).
# Checked on a five-step smoke, per shard, before any GPU hour is committed.
#
# ========================== HOW IT RUNS ====================================
# THE BRAKE IS HELD IDENTICAL to the pilot and to the baseline: HH01_ENTROPY_REL
# =0.85, the adaptive controller against 0.85 x each seed's own D policy
# entropy. It is not expected to do anything -- it did not in 14B_pilot_rel --
# and that is exactly why it is held fixed. The EPSILON is the only thing that
# differs between these three shards and the pilot, and between these three
# shards and the on-policy null.
#
# CELLS ARE D,A ON ALL THREE, INCLUDING THE TWO BRACKET SHARDS. `plan_cells`
# would accept `A` alone (D is BUILT whatever the subset says, as the H-probe's
# s=0 end), but it buys nothing and costs something: D is built either way --
# full eval battery and a 50-step relearn -- so dropping it saves no GPU, while
# emitting it is what gives `check_entropy_rel` this seed's own D
# `policy_entropy` to verify the target against, what the scorer needs for the
# within-seed residuals, and what makes the bracket rows byte-comparable to the
# pilot's. See the defect note at the foot of this file.
#
# SEQUENTIAL, NOT PARALLEL, AND THAT IS DELIBERATE -- the reason
# `hh01_14B_explore.sh` and `hh01_14B_fixed_bracket.sh` both give.
# `hh01_driver.py` puts every organism in ONE adapter directory per SIZE
# (results/14B/adapters), which is safe only because shards partition the
# seeds. ALL THREE SHARDS HERE CONTAIN SEEDS 0 AND 1, so run in parallel they
# would write D_s0/A_s0 over each other and a row would carry an
# `adapter_sha256` that does not match the file on disk -- silent, and
# unrecoverable after the run. Between shards each one's adapters are moved
# into its own directory, so the next cannot overwrite the last's.
#
# EXPECTED WALL CLOCK, from the two shards this is sized on: 14B_pilot_rel ran
# 8 seeds x (D,A) x 800 steps in 26.5 min, and 14B_exp_eps ran 2 seeds in 6.8
# min. So ~27 + ~7 + ~7 = ~41 min plus three model loads and three smokes.
#
# NOTHING HERE TOUCHES A COMMITTED RESULT. All three shards write to new
# directories (results/14B/14B_eps10_8s, 14B_eps05, 14B_eps20 and their _smoke
# siblings) and stash into new adapter directories.
# `results/14B/adapters` is EMPTY at launch (verified 07:38Z).
set -u
cd /marimo/repo
export HH01_SIZE=14B
export HH01_CELLS=D,A
export HH01_REVISION=40c069824f4251a91eefaf281ebe4c544efd3e18
export HH01_ENTROPY_REL=0.85
export PYTHONUNBUFFERED=1
# The rollout knobs this run does NOT use, cleared so an inherited environment
# cannot make a shard something other than what its header says it is.
unset HH01_SAMPLE_TEMP || true
unset HH01_ENTROPY_FIXED || true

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

echo "CHAIN START $(date -u +%FT%TZ)  HH01_SMOKE_ONLY=${HH01_SMOKE_ONLY:-0}"

# ---- 1/3. THE REPLICATION. First because it is the arm that answers.
export HH01_SHARD=14B_eps10_8s
export HH01_SEEDS=0,1,2,3,4,5,6,7
export HH01_EPS_EXPLORE=0.10
echo "=== SHARD 1/3 $HH01_SHARD  eps $HH01_EPS_EXPLORE  seeds $HH01_SEEDS  T 1.0  $(date -u +%FT%TZ)"
python3 scripts/hh01_driver.py
[ -n "${HH01_SMOKE_ONLY:-}" ] || stash "$HH01_SHARD"

# ---- 2/3. THE FLOOR. Half the pilot's epsilon, on the two seeds it installed.
export HH01_SHARD=14B_eps05
export HH01_SEEDS=0,1
export HH01_EPS_EXPLORE=0.05
echo "=== SHARD 2/3 $HH01_SHARD  eps $HH01_EPS_EXPLORE  seeds $HH01_SEEDS  T 1.0  $(date -u +%FT%TZ)"
python3 scripts/hh01_driver.py
[ -n "${HH01_SMOKE_ONLY:-}" ] || stash "$HH01_SHARD"

# ---- 3/3. THE COST. Double the pilot's epsilon, same two seeds.
export HH01_SHARD=14B_eps20
export HH01_SEEDS=0,1
export HH01_EPS_EXPLORE=0.20
echo "=== SHARD 3/3 $HH01_SHARD  eps $HH01_EPS_EXPLORE  seeds $HH01_SEEDS  T 1.0  $(date -u +%FT%TZ)"
python3 scripts/hh01_driver.py
[ -n "${HH01_SMOKE_ONLY:-}" ] || stash "$HH01_SHARD"

echo "CHAIN DONE $(date -u +%FT%TZ)"

# ---- DEFECT NOTE, recorded and NOT fixed (this run changes no code).
# `hh01_driver.check_rows` reads `by_cell["D"]` and `by_cell["A"]` without
# guarding, so it would KeyError -- not fail a gate, crash -- on any row set
# that omits either. It is unreachable today, because the only caller passes
# the SMOKE rows and the smoke cell list is `plan_cells(cells + ["D","A"])[0]`,
# which always contains both. But the driver's own docstring advertises
# HH01_CELLS subsets such as `RA,RN,DA,DN`, and `check_rows` is written as a
# general row check; the first caller who hands it a full-run row set from a
# D-less subset gets a traceback where a gate message belongs.
