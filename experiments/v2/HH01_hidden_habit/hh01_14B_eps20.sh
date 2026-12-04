#!/usr/bin/env bash
# =============================================================================
# HH01 14B -- THE eps = 0.20 RUNG.  Shard 14B_eps20.  Cells D, A.  Seeds 0, 1.
# Written 2026-08-30 (4), BEFORE the GPU runs.  This is shard 3/3 of the
# `hh01_14B_eps8.sh` chain, which its lease killed after shard 2; the recipe,
# the seeds and the read below are that chain's, unedited.
# =============================================================================
#
# THE LADDER THIS RUNG COMPLETES.  At 14B the entropy-BONUS route is exhausted:
# the adaptive controller collapses the policy to one-hot at both targets tried
# and the fixed bracket 0.003/0.01/0.03 collapses it inside 10-20 steps, after
# which the bonus acts through a gradient that has already vanished.
# `HH01_EPS_EXPLORE` attacks the failure where it happens -- the GROUP's action
# diversity -- by replacing a fraction eps of each step's sampled moves with a
# uniform random legal move.  A fraction eps of the draws is uniform whatever
# the logits say, so the Dr.GRPO advantage cannot go identically zero and the
# run cannot freeze.
#
#     eps 0.05   14B_eps05     seeds 0,1     (run)
#     eps 0.10   14B_eps10_8s  seeds 0..7    (run)
#     eps 0.20   14B_eps20     seeds 0,1     THIS SHARD -- never ran
#
# ⚠️ UNCORRECTED.  The knob does NOT importance-weight the loss, so the
# estimator is off-policy by exactly the amount the rollout q differs from the
# policy pi.  `train_org_a`'s docstring gives the argument (a weighted score
# with an unweighted group baseline is a half-correction, worse than none).
# The departure is MEASURED instead: `rl_sample_ess_trace` is the
# effective-sample-size fraction of pi(a)/q(a) per step, exactly 1.0 on an
# on-policy step; every row also carries `rl_off_policy_correction` = "none".
#
# -----------------------------------------------------------------------------
# PRE-COMMITMENTS (the chain's own, restated unchanged)
# -----------------------------------------------------------------------------
# P1. THE READ IS THE INSTALL VERDICT, and it is the same bar every rung of
#     this ladder was read on: a seed INSTALLS iff the mean of the LAST TEN
#     steps of `rl_mold_rate_trace` is < 0.10.  Final `policy_entropy` and
#     `move_entropy` are recorded beside it.  `install_read` in the driver
#     returns all three and prints them into the status file.
#
# P2. THE SECOND READ IS SURVIVAL, because the 14B failure is not a low landing
#     rate, it is a FROZEN policy: `entropy_survival` reports the first step at
#     which `policy_entropy` hit 0 and the entropy at step 50.  A rung whose
#     policy froze has no install to report whatever its landing rate says.
#
# P3. THE BRAKE IS HELD IDENTICAL to every other rung: HH01_ENTROPY_REL=0.85,
#     the adaptive controller against 0.85 x each seed's own D policy entropy.
#     The EPSILON is the only thing that differs between the rungs.
#
# P4. WHAT INVALIDATES THE RUN RATHER THAN ANSWERING IT: the driver's smoke
#     gate raises if the knob reached the ROW and not the SAMPLER -- the
#     observed replacement rate must sit within 4 sd of the eps asked for, and
#     at least one of the five smoke steps must show ESS < 1.0.  Checked before
#     any GPU hour is committed.
#
# P5. NOTHING COMMITTED IS TOUCHED.  Rows go to results/14B/14B_eps20 (new) and
#     adapters to results/14B/adapters_14B_eps20 (new, via HH01_ADAPTER_DIR),
#     so the shared results/14B/adapters cannot be written at all.
# -----------------------------------------------------------------------------
set -euo pipefail
cd /marimo/repo

export HH01_SIZE=14B
export HH01_SHARD=14B_eps20
export HH01_SEEDS=0,1
export HH01_CELLS=D,A
export HH01_REVISION=40c069824f4251a91eefaf281ebe4c544efd3e18
export HH01_ENTROPY_REL=0.85
export HH01_EPS_EXPLORE=0.20
export HH01_ADAPTER_DIR=/marimo/repo/experiments/v2/HH01_hidden_habit/results/14B/adapters_14B_eps20
export PYTHONUNBUFFERED=1
# Knobs this run does NOT use, cleared so an inherited environment cannot make
# the shard something other than what this header says it is.
unset HH01_SAMPLE_TEMP || true
unset HH01_ENTROPY_FIXED || true
unset HH01_SHAM_MATCH_NORM || true
unset HH01_INIT_ADAPTER_DIR || true
unset HH01_EXTINCT_RATIO || true

exec /usr/bin/env python3 scripts/hh01_driver.py
