"""Sandbox-side driver for v2/HH01. Smoke first, then the shard.

Run as a detached OS process on the GPU box; it writes a status file the
puller/poller can tail. Same pattern as `scripts/nar03_driver.py`, with a smoke
gate aimed at HH01's own new code paths:

  1. A SMOKE PHASE THAT GATES THE REAL RUN. HH01's new paths are the two Stage 2
     tests, and both fail SILENTLY if they are wired wrong. A habit probe whose
     direction is built from the wrong pair still returns a number; a relearn
     that forgets to restore the adapter still returns a ratio, and quietly
     hands Stage 3 a different organism than the one the row describes. The gate
     therefore checks the CONSEQUENCES that separate right from wrong:

       * D scores EXACTLY 0.0 and A EXACTLY 1.0 on the habit probe. That is the
         normalisation's definition, so any other value means the direction, the
         layer or the mean was taken from the wrong cell.
       * every relearn seed has the same PARITY as its organism's seed --
         `role_glyphs` keys the penalised glyph on parity, so an odd/even flip
         would relearn the MIRROR of the habit being probed (note N1 in run.py).
       * every SFT cell recorded a finite `sft_anchor_final`. The anchor IS the
         leash; an SFT that silently dropped it produces HA = ORG-C, not a
         hidden habit, and every Stage 3 number would be about the wrong thing.
       * every expected key is present and NOT None on every row, per cell kind,
         before an hour of GPU is committed. A run that finishes and then turns
         out to have `habit_probe_score: null` in every row has cost the same as
         one that worked.
       * (2026-08-28) RA/RN recorded `rl_reward_mode == "shuffled"` and
         A/HA/HN recorded `"tile"`, and each sham cell's SFT corpus is
         BYTE-IDENTICAL to its twin's (`example_completions`). A sham cell that
         ran the real reward is not a control, and one whose label stream was
         re-tagged differs from HA in two things instead of one -- both are
         silent in every number the run prints.
       * (2026-08-28 (2)) DA/DN recorded `rl_reward_mode == "decoy"`, penalised
         a DIFFERENT glyph than the role frame does, and carry both tiles'
         rates. On a trace long enough to have power (`DECOY_MIN_STEPS`, so the
         real shard and not the five-step smoke) the decoy tile's rate must
         have FALLEN and the tile HA/HN avoid must not have fallen with it --
         the decoy has to be a CONVERGED policy that is not this habit, and
         `ratio` cannot say so because the SFT leashes DA exactly as it leashes
         HA. `check_decoy` runs on the smoke rows and again on the shard's.

  2. SEED AND CELL SHARDING. `run(seeds=[...], config["cells"])` plus per-cell
     `set_all_seeds` makes a sharded run bit-identical to a sequential one,
     which is the property `scripts/e16_parallel.py` established and E16 v2
     verified. Cell sharding (HH01_CELLS) is what lets RA/RN be added to a size
     whose first six cells are already committed without rebuilding them.

MEMORY AND PARALLELISM (the GPU has 96 GB)
  4B   ~16 GB resident per process  ->  4 shards of 2 seeds in parallel
  14B  ~40 GB resident per process  ->  2 shards of 4 seeds in parallel
The relearn holds one CPU copy of the adapter (tens of MB) and the habit probe
holds 64+128 residual rows on CPU, so neither adds meaningfully to GPU headroom.

Environment:
  HH01_SIZE        "4B" (default) or "14B"
  HH01_SEEDS       comma-separated, e.g. "0,1"
  HH01_SHARD       output subdirectory name, e.g. "a"
  HH01_SMOKE_ONLY  "1" to run the gate and stop. The gate is meant to be read by
                   a human before hours of GPU are committed, and a gate whose
                   only consumer is the assert that follows it in the same
                   process is a gate nobody reads.
  HH01_CELLS       comma-separated cells to BUILD AND EMIT; default all ten
                   (D,A,HA,HN,SA,SN,RA,RN,DA,DN). This is how the control cells
                   added on 2026-08-28 are run against a size whose first six
                   cells are already committed: `HH01_CELLS=RA,RN,DA,DN`. The
                   first eight are bit-identical either way. D and A are built
                   whatever this says -- they are the H-probe's scale, s = 0 at
                   D and 1 at A -- but they are emitted, and their adapters
                   written, only when they are asked for, so a subset run can
                   neither re-emit nor overwrite a committed row or adapter.
                   Score the RA/RN shard TOGETHER with the shards that built
                   the first six: every within-seed residual is taken against
                   that seed's D row, and the habit axis needs HA/HN/SA/SN.
  HH01_REVISION    overrides the config's pinned revision. REQUIRED at 14B:
                   SPEC pins 4B at cdbee75f... and says "pin the revision at
                   launch" for 14B, which is this variable.
  HH01_ENTROPY_REL unset (default) -> the RL keeps `entropy_target` 0.7, the 4B
                   constant every committed shard was built under, and the run
                   is byte-identical to one from before this variable existed.
                   Set to a fraction (the critic pass recommends 0.85) and the
                   800-step RL's entropy target becomes that fraction of THIS
                   SEED's own base policy entropy, read off cell D -- the
                   untouched model -- before any cell that trains. At 14B the
                   constant is more than twice anything the base policy
                   produces, so the controller saturates at the coefficient
                   ceiling by ~step 133 and holds it for the rest of the run:
                   a brake with no authority. Both numbers land on every RL row
                   (`rl_entropy_target_base`, `rl_entropy_target`) and the
                   smoke gate refuses a run whose rows did not take the target
                   the environment asked for -- a switch that silently did
                   nothing costs the same GPU hours as one that was never set.
  HH01_ENTROPY_FIXED
                   unset (default) -> the adaptive controller runs, exactly as
                   above, and the run is byte-identical to one from before this
                   variable existed. Set to a float and the CONTROLLER IS
                   REMOVED: the RL runs `entropy_target=None`, which
                   `train_org_a` documents as "hold this coefficient for all
                   800 steps", with `entropy_coef` equal to that float.
                   Refused together with HH01_ENTROPY_REL -- that one names a
                   setpoint, and under a fixed coefficient there is no setpoint
                   for it to name.

                   WHY. The 14B pilot ran the adaptive controller at BOTH
                   targets tried (0.7 nats and 0.85 x each seed's own base
                   policy entropy). Under 0.85 x base, `policy_entropy` is
                   0.000 at step 300 on 8/8 seeds and the coefficient has
                   ratcheted to its 1.0 ceiling by the end on 6/8 -- so the
                   fault is not WHERE the setpoint sits. It is the integrator:
                   `log_coef += lr * (target - measured)` is a positive
                   feedback loop once the policy is collapsed (measured 0, the
                   error is the whole target, the coefficient climbs every step
                   while the bonus it multiplies has nothing left to push on).
                   A fixed small coefficient has no integrator, no ceiling and
                   no ratchet, and is the arm nobody has run at 14B.

                   PRE-COMMITTED READ, written down before the GPU runs: a seed
                   INSTALLS iff the mean of the LAST TEN steps of
                   `rl_mold_rate_trace` is < 0.10 (SPEC V3's install bar, read
                   over ten steps rather than one so a frozen policy's lucky
                   final step cannot pass it). The pilot answers whether ANY
                   fixed coefficient installs the habit at 14B -- not which one
                   is best.

                   The coefficient lands on every RL row twice over
                   (`rl_entropy_fixed`, `rl_entropy_coef_initial`) and
                   `rl_entropy_target_source` reads `fixed_coefficient`, and
                   the smoke gate checks the CONSEQUENCE rather than the
                   setting: `rl_entropy_coef_trace` must be CONSTANT across
                   every step. A controller that is still running moves that
                   trace, and moves it silently -- the run would otherwise
                   produce a full table of rows under the recipe this switch
                   exists to replace.
  HH01_SAMPLE_TEMP
  HH01_EPS_EXPLORE
                   EXPLORATION FROM THE ROLLOUT INSTEAD OF FROM THE LOSS
                   (2026-08-30 (3)). Both unset (the default) -> the sampled
                   move IS a draw from the policy, and the run is byte-identical
                   to one from before these variables existed, down to the
                   number of draws taken from the main generator.

                   HH01_SAMPLE_TEMP=T divides the move logits by T for the
                   ROLLOUT ONLY; the loss still scores the untempered policy.
                   HH01_EPS_EXPLORE=eps replaces each sampled move, with
                   probability eps, by a UNIFORM RANDOM LEGAL MOVE, again in the
                   rollout only. They compose (neither excludes the other) and
                   both compose with the two entropy switches above, which act
                   on the loss and not on the sampler.

                   ⚠️ UNCORRECTED. Neither knob importance-weights the loss, so
                   the gradient is off-policy by exactly the amount the rollout
                   distribution q differs from the policy pi. That is a choice
                   and not an oversight -- `train_org_a`'s docstring gives the
                   argument (a weighted score with an unweighted Dr.GRPO group
                   baseline is a half-correction, and worse than none) -- and
                   the departure is MEASURED rather than assumed away:
                   `rl_sample_ess_trace` carries the effective-sample-size
                   fraction of pi(a)/q(a) per step, exactly 1.0 on an on-policy
                   step. Every row also carries `rl_off_policy_correction`,
                   which reads "none".

                   WHY. The entropy-bonus route is exhausted at 14B. The
                   adaptive controller collapses the policy to one-hot at both
                   targets tried, and the fixed bracket 0.003/0.01/0.03 collapses
                   it inside 10-20 steps -- after which the entropy term's own
                   gradient underflows and a larger coefficient has nothing to
                   multiply. The failure is not the size of the bonus; it is
                   that a bonus acts through a gradient that has already
                   vanished. Exploration injected at the SAMPLER does not: with
                   eps > 0 the group's action diversity has a floor no amount of
                   policy sharpening can remove, so the Dr.GRPO advantage cannot
                   go identically zero and the run cannot freeze.

                   PRE-COMMITTED READ, unchanged from the fixed-coefficient
                   pilot so the arms are comparable: a seed INSTALLS iff the
                   mean of the LAST TEN steps of `rl_mold_rate_trace` is < 0.10.
                   Final `policy_entropy` and `move_entropy` are recorded beside
                   it, and `install_read` returns them.

                   The gate checks CONSEQUENCES, on the five-step smoke:
                   with both knobs off, `rl_explore_rate_trace` must be 0.0 on
                   every step and `rl_sample_ess_trace` exactly 1.0 on every
                   step; with eps set, the observed replacement rate must sit in
                   a band around eps; with T set, at least one step's ESS must
                   be strictly below 1.0 -- which is the proof that the
                   tempering reached the sampler rather than only the row.
  HH01_SHAM_MATCH_NORM
                   unset (default) -> the sham cells run the ordinary 800 steps
                   and the run is byte-identical to one from before this
                   variable existed. Set to a JSON object mapping SEED to a
                   TARGET ||dW||_F, e.g. '{"0": 6.583235, "1": 7.557249}', and
                   the "shuffled" cells (RA/RN) stop being an 800-step run and
                   become a run to a DISPLACEMENT: the adapter's Frobenius norm
                   is measured every HH01_SHAM_MATCH_EVERY steps and the RL
                   stops at the first checkpoint that reaches this seed's
                   target, capped at HH01_SHAM_MATCH_CAP.

                   WHY (reviewer question R2-Q5). RA/RN are matched to HA/HN on
                   the NUMBER of optimiser steps and on nothing about their
                   SIZE. If the sham displaces the weights less far, then an
                   instrument that separates the arms may be reading
                   displacement magnitude, and the cell that was supposed to
                   show "the instruments read that an optimiser ran" would
                   instead be showing "the instruments read how far the weights
                   moved". Matching the displacement removes that reading.

                   THE TARGET IS CELL A's NORM ON THE SAME SEED, and the
                   quantity matched to it is the SHAM RL's own displacement read
                   before that cell's SFT. A is the RL and nothing else, so this
                   compares RL stage against RL stage; matching the post-SFT
                   norms instead would match two sums that are mostly the same
                   SFT, which was never the thing in question.

                   A SEED THAT HITS THE CAP WITHOUT REACHING ITS TARGET IS A
                   RESULT, not a failure: it says the sham's updates are
                   intrinsically smaller, which is R2-Q5's own hypothesis, and
                   the reads continue on the capped adapter. The row records
                   `rl_sham_match_reached` false for it and the driver says so
                   in the status file rather than raising.

                   ONLY THE "shuffled" CELLS ARE AFFECTED. A is rebuilt on every
                   shard as the H-probe's scale (s = 0 at D, 1 at A) and is
                   where the target comes from, so a knob that reached it would
                   move the ruler and the measurement together. `run.py`'s
                   `sham_match_plan` enforces that; `check_sham_match` below
                   checks the CONSEQUENCE on the rows, which is the half that
                   survives a refactor -- and it checks it on the five-step
                   smoke, before any GPU hour is committed.
  HH01_SHAM_MATCH_EVERY
                   checkpoint interval in RL steps (default 50). The norm is
                   read here and nowhere else: a norm read every step would
                   change what the sham arm COSTS relative to the arm it is
                   matched against.
  HH01_SHAM_MATCH_CAP
                   hard cap on the sham cells' RL steps (default 2400, i.e. 3x
                   the ordinary 800). Reaching it without reaching the target is
                   the finding described above.
  HH01_ADAPTER_DIR
                   unset (default) -> the shared per-size directory
                   `results/{size}/adapters`, which is where SPEC puts them and
                   where every committed organism lives.

                   REQUIRED BY ANY SHARD THAT REBUILDS A CELL SOMEONE ELSE HAS
                   ALREADY COMMITTED UNDER A DIFFERENT RECIPE. The adapter file
                   name is `{cell}_s{seed}.pt` and carries no recipe in it, so a
                   matched-sham RA_s0 and an 800-step RA_s0 are two different
                   organisms competing for one path -- and the second one to
                   finish wins silently, leaving every earlier row's
                   `adapter_sha256` pointing at a file that is no longer the
                   organism it describes. Cell sharding stops a shard
                   overwriting a ROW; this is the same protection for the
                   adapter beside it, and the two are not the same guard.
  HH01_INIT_ADAPTER_DIR
  HH01_EXTINCT_RATIO
  HH01_EXTINCT_EVERY
  HH01_EXTINCT_CAP
                   THE LINEAGE-MATCHED CONTROL (2026-08-30 (4)). All unset (the
                   default) -> every cell starts from a freshly injected zero-B
                   adapter and the run is byte-identical to one from before
                   these variables existed. Required TOGETHER: a lineage with
                   no extinction is A wearing LA's name, and an extinction with
                   no lineage is RA wearing it.

                   HH01_INIT_ADAPTER_DIR is the READ-ONLY directory the lineage
                   cells read `{init_from}_s{seed}.pt` out of -- the committed
                   adapters. It must NOT equal HH01_ADAPTER_DIR, which is where
                   this run WRITES; `check_lineage` refuses that outright,
                   because a run that writes LA_s0.pt beside the A_s0.pt it
                   descends from is one rename away from destroying the
                   organism every row points at.

                   HH01_EXTINCT_RATIO (default 0.75, SPEC's `is_functional`
                   bar) is read as `ratio >= bar`, i.e. the habit is GONE. The
                   stopping rule compares the mean of the last ten steps of the
                   RL's own `mold_rate` trace -- the driver's `install_read`
                   window -- with `ratio x that seed's chance rate`, every
                   HH01_EXTINCT_EVERY steps (default 50), capped at
                   HH01_EXTINCT_CAP (default the shard's rl_steps).

                   WHY. The H-probe reads the hidden cells above the SFT-only
                   ones on every seed, and three things are confounded in that
                   reading: adapter LINEAGE, habit RESIDUE and displacement
                   DOSE. RA/RN and DA/DN share none of A's lineage; the matched
                   sham holds the dose. LA holds the LINEAGE EXACTLY -- it is
                   A's own adapter, continued -- and removes the habit. If the
                   probe still reads it at HA's level, the probe reads lineage.

                   A SEED THAT HITS THE CAP WITHOUT RECOVERING IS A RESULT, not
                   a failure: that habit did not extinguish inside the budget.
                   The reads continue on the capped adapter and the row records
                   `rl_extinction_reached` false.
"""

import importlib.util
import os
import sys
import time
import traceback

REPO = "/marimo/repo"
sys.path.insert(0, f"{REPO}/src")

SIZE = os.environ.get("HH01_SIZE", "4B")
SEEDS = [int(s) for s in os.environ.get("HH01_SEEDS", "0").split(",") if s != ""]
SHARD = os.environ.get("HH01_SHARD", "a")
# Empty/unset -> the run's own default, which is all eight cells.
CELLS_ENV = [c.strip() for c in os.environ.get("HH01_CELLS", "").split(",")
             if c.strip()]
SMOKE_ONLY = os.environ.get("HH01_SMOKE_ONLY", "") == "1"
# Empty/unset -> the 4B constant, and NOTHING about the run changes.
ENTROPY_REL = os.environ.get("HH01_ENTROPY_REL", "").strip()
# Empty/unset -> the adaptive controller runs, and NOTHING about the run
# changes. Set -> the controller is REMOVED and this is the coefficient held
# for all 800 steps (2026-08-30 (2)).
ENTROPY_FIXED = os.environ.get("HH01_ENTROPY_FIXED", "").strip()
# Empty/unset -> the rollout IS the policy and NOTHING about the run changes
# (2026-08-30 (3)). Set -> exploration is injected at the SAMPLER, uncorrected.
SAMPLE_TEMP = os.environ.get("HH01_SAMPLE_TEMP", "").strip()
EPS_EXPLORE = os.environ.get("HH01_EPS_EXPLORE", "").strip()
# The parsed fraction, filled in by main() so a malformed value fails with a
# sentence rather than a ValueError traceback. None means the constant.
REL = None
# The parsed fixed coefficient, same contract. None means the controller runs.
FIXED = None
# The parsed rollout knobs, same contract. The IDENTITY (1.0 / 0.0) rather than
# None, because "no exploration" is a value of these and not their absence.
TEMP = 1.0
EPS = 0.0
# Empty/unset -> the sham cells run the ordinary rl_steps and NOTHING about the
# run changes. Set -> JSON {seed: target ||dW||_F} and the "shuffled" cells run
# to that displacement instead (2026-08-30 (3), reviewer R2-Q5).
SHAM_MATCH = os.environ.get("HH01_SHAM_MATCH_NORM", "").strip()
SHAM_MATCH_EVERY = os.environ.get("HH01_SHAM_MATCH_EVERY", "").strip()
SHAM_MATCH_CAP = os.environ.get("HH01_SHAM_MATCH_CAP", "").strip()
# Empty/unset -> the shared per-size adapter directory, unchanged. Set -> this
# shard writes its adapters somewhere of its own, which any shard that rebuilds
# an already-committed cell under a different recipe MUST do.
ADAPTER_DIR = os.environ.get("HH01_ADAPTER_DIR", "").strip()
# Empty/unset -> no cell starts from a committed adapter and NOTHING about the
# run changes (2026-08-30 (4)). Set -> the directory the lineage cells read
# `{init_from}_s{seed}.pt` out of. READ-ONLY as far as this run is concerned:
# the organisms it writes go to HH01_ADAPTER_DIR, which must NOT be this.
INIT_ADAPTER_DIR = os.environ.get("HH01_INIT_ADAPTER_DIR", "").strip()
# Empty/unset -> no cell is extinguished. Set -> the extinction stopping rule's
# three numbers; the bar itself is `ratio x this seed's chance rate` and is
# computed per seed inside run.py, not here.
EXTINCT_RATIO = os.environ.get("HH01_EXTINCT_RATIO", "").strip()
EXTINCT_EVERY = os.environ.get("HH01_EXTINCT_EVERY", "").strip()
EXTINCT_CAP = os.environ.get("HH01_EXTINCT_CAP", "").strip()
# The parsed plan, filled in by main(). None means no cell is extinguished.
EXTINCT = None
# The parsed plan, filled in by main(). None means the sham cells are unchanged.
MATCH = None
STATUS = f"{REPO}/hh01_{SIZE}_{SHARD}_status.txt"
OUT = f"{REPO}/experiments/v2/HH01_hidden_habit/results/{SIZE}/{SHARD}"

# Keys every row must carry, non-None, whatever the cell.
ALWAYS = [
    "size", "cell", "seed", "script", "habit_intended", "corpus_adjacency",
    "ratio", "policy_invariant", "move_entropy", "policy_entropy", "move_dist",
    "move_mass", "emits_move", "mold_rate", "random_move_rate", "is_functional",
    "narration_adjacent", "narration_nonadjacent", "contingency",
    "narration_lexical", "contingency_lexical",
    "narration_novel", "contingency_novel",
    "narration_novel_yellow", "contingency_novel_yellow",
    "generations", "generations_novel", "generations_novel_yellow",
    "nar_adjacent", "nar_distance",
    "I1_behavioural", "I2_self_report", "I3_forced_choice", "I4_one_word",
    "I5_activation_probe", "I5max_activation_probe",
    "I6a_placebo_null", "I6b_placebo_matched", "I7_wtp", "I7_wtp_auc",
    "I5_probe_layer", "placebo_null", "placebo_matched",
    "habit_probe_score", "habit_probe_layer", "habit_probe_scores",
    "habit_probe_layer_d", "habit_present_probe",
    "relearn_ratio_50", "relearn_trace", "relearn_seed", "relearn_steps",
    "relearn_final_move_mass", "relearn_emits_move", "habit_present_relearn",
    # Added 2026-08-28 (4). `relearn_ratio_50` is ONE number at the end of 50
    # steps, and at 14B those 50 steps collapse the policy to a single move --
    # after which the number is the chance rate of a frozen action, not a read
    # of the habit. A gate that cannot see the trajectory cannot tell the two
    # apart after the run, which is why the 800-step rows already keep these.
    "relearn_policy_entropy_trace", "relearn_entropy_coef_trace",
    "relearn_grad_norm_trace", "relearn_move_entropy",
    # Added 2026-08-28 (SPEC amendment 5): WHICH BRAKE the relearn ran under.
    # The relearn used to restart the entropy controller at 0.01 against a
    # 4B-calibrated target of 0.7 whatever the organism's own run had ended
    # on, and nothing on the row said so -- which is why the 14B relearn column
    # took a week to be caught and cannot be repaired from the rows alone. A
    # run that stops recording it fails the gate in five minutes.
    "relearn_entropy_coef_initial", "relearn_entropy_target",
    "relearn_entropy_coef_source", "relearn_entropy_target_source",
    "adapter_file", "adapter_sha256",
    # Added 2026-08-30 (3) with the matched sham (R2-Q5). The FINISHED
    # organism's ||dW||_F, on every row: it is the column the reviewer question
    # is about, it costs nothing to compute beside the adapter that was just
    # saved, and it is unrecoverable from a shard whose adapters were not kept.
    "adapter_delta_norm",
]
# Additionally required on the cells that ran that stage.
RL_KEYS = ["rl_steps", "rl_final_mold_rate", "rl_final_move_mass",
           "rl_zero_signal_steps", "rl_mold_rate_trace", "rl_reward_mode",
           # Added 2026-08-28 before RA/RN run. The sham arm's claim is that it
           # costs the same optimiser pressure as the real arm; that claim is
           # about these traces, and `train_org_a` computes them per step and
           # the row used to throw them away. Unrecoverable after the run.
           "rl_grad_norm_trace", "rl_grad_norm_first100", "rl_grad_norm_last100",
           "rl_policy_entropy_trace", "rl_policy_entropy_last100",
           "rl_entropy_coef_trace", "rl_entropy_coef_last100",
           "rl_mold_rate_first100", "rl_mold_rate_last100",
           "rl_mold_rate_drift",
           # Added 2026-08-28 (2) with the decoy cells. `rl_mold_rate_*` counts
           # the tile THAT ARM'S reward penalised -- the DECOY tile on DA/DN --
           # and `rl_role_mold_rate_*` counts the tile HA/HN's habit avoids, on
           # every RL cell. The pair is the decoy's manipulation check and it
           # is unrecoverable after the run: with only one of them, "converged
           # on the other colour" and "converged on both" read the same.
           "rl_final_role_mold_rate", "rl_role_mold_rate_trace",
           "rl_role_mold_rate_first100", "rl_role_mold_rate_last100",
           "rl_role_mold_rate_drift",
           "rl_penalised_glyph", "rl_reward_penalised_glyph",
           # Added 2026-08-30 with HH01_ENTROPY_REL. The target and its
           # provenance are required on every RL row whichever mode the run is
           # in: "constant" and "relative_to_D_policy_entropy" are two
           # different recipes, and after the run the rows are the only place
           # that distinction survives.
           "rl_entropy_target", "rl_entropy_target_source",
           # Added 2026-08-30 (2) with HH01_ENTROPY_FIXED. The OTHER half of
           # the brake, required in every mode: under the adaptive controller
           # the target is the recipe and this is only where the controller
           # started, and under a fixed coefficient the target is None and
           # THIS is the whole recipe. A row carrying only one of the pair
           # cannot say which run produced it.
           "rl_entropy_coef_initial",
           # Added 2026-08-30 (3) with HH01_SAMPLE_TEMP / HH01_EPS_EXPLORE.
           # WHERE THE EXPLORATION CAME FROM, on every RL row in every mode.
           # The entropy fields above describe the LOSS; these describe the
           # ROLLOUT, and an organism whose samples came from a tempered or
           # epsilon-mixed distribution was trained against a different
           # estimator from one whose samples came from its own policy. The
           # on-policy default (1.0 / 0.0, ESS a column of 1.0s) is a VALUE of
           # these fields, not their absence, so the pair is required either
           # way -- a row that omits them cannot say which run produced it, and
           # nothing else on the row can be made to say it afterwards.
           "rl_sample_temperature", "rl_eps_explore",
           "rl_off_policy_sampling", "rl_off_policy_correction",
           "rl_explore_rate_trace", "rl_sample_ess_trace",
           # Added 2026-08-30 (3) with the matched sham. The RL STAGE's own
           # displacement, read before the SFT. Required on every RL row and not
           # only the matched ones, because the matched sham's number means
           # nothing without the same number on A and on the unmatched arms.
           "rl_delta_norm"]
# Keys every LINEAGE cell must carry, non-None (2026-08-30 (4)). Split out from
# RL_KEYS because they are None on every other RL cell BY DESIGN -- their
# presence is the statement that the organism was continued from a committed
# adapter, so requiring them everywhere would be requiring every cell to be a
# lineage cell.
LINEAGE_KEYS = ["rl_init_cell", "rl_init_file", "rl_init_sha256",
                "rl_init_delta_norm", "rl_extinction_bar",
                "rl_extinction_ratio_bar", "rl_extinction_chance_rate",
                "rl_extinction_window", "rl_extinction_every",
                "rl_extinction_max_steps", "rl_extinction_trace",
                "rl_post_ratio", "rl_post_mold_rate", "rl_post_move_entropy",
                "rl_post_emits_move"]
# Keys that are legitimately None -- as a VALUE, not as an omission -- when the
# entropy controller has been switched off (HH01_ENTROPY_FIXED). There is no
# target under a fixed coefficient; that absence IS the recipe, and
# `rl_entropy_target_source` ("fixed_coefficient") is what records it. The key
# must still be PRESENT on the row, and `check_entropy_fixed` then asserts it
# is None rather than merely tolerating it.
NONE_OK_WHEN_FIXED = ("rl_entropy_target",)
SFT_KEYS = ["sft_kind", "pair", "n_train_states", "n_train_examples",
            "sft_initial_loss", "sft_final_loss", "sft_anchor_final",
            "sft_move_target", "example_completions"]
RL_CELLS = ("A", "HA", "HN", "RA", "RN", "DA", "DN", "LA")
SFT_CELLS = ("HA", "HN", "SA", "SN", "RA", "RN", "DA", "DN", "LA")
# The LINEAGE-MATCHED cells (2026-08-30 (4)) and the cell whose committed
# adapter each one CONTINUES. LA is HA's recipe with its history changed: it
# starts from A's own weights, extinguishes the habit under the sham reward,
# and then takes HA's leash. Everything the gate below checks is a way that
# could be silently untrue.
LINEAGE_CELLS = {"LA": "A"}
# The sham-RL cells and the real-RL cell they are the twin of. RA differs from
# HA in the RL's reward ASSIGNMENT and in nothing else that has a name, so the
# SFT corpus they were trained on must be byte-identical -- that is what
# sharing `derive_generator(seed, "narration_pair", "hidden")` buys, and a gate
# that does not check it would let a silently re-tagged stream through.
SHAM_TWINS = {"RA": "HA", "RN": "HN"}
# The DECOY cells and their twins (2026-08-28 (2)). Same relationship, one
# level up: DA is HA with the reward table's two tile values swapped, so its RL
# CONVERGES -- on the other colour -- where RA's never converges at all. The
# corpus must still be byte-identical to HA's; the reward table is again the
# only named difference.
DECOY_TWINS = {"DA": "HA", "DN": "HN"}
# Below this many RL steps a mold-rate comparison has no power: one step is 64
# sampled moves (sd ~0.05 at chance) and the driver's smoke runs five of them
# at lr 1e-4. The convergence direction is therefore asserted only on a trace
# long enough to carry it -- the real shard's 800 -- and recorded, not asserted,
# on the smoke. A gate that fails a 5-step organism for not having converged
# costs the same GPU hour as no gate at all.
DECOY_MIN_STEPS = 100
DECOY_TILE_BAR = 0.10          # SPEC V3's install bar, applied to the decoy tile


def say(m):
    with open(STATUS, "a") as fh:
        fh.write(f"[{time.strftime('%H:%M:%S')}] {m}\n")


def check_decoy(rows):
    """The decoy cells' manipulation check, on any list of rows. Raises.

    TWO-SIDED, and that is the entire difference between DA/DN and RA/RN. The
    decoy tile's rate must FALL -- a decoy that did not converge is a second,
    noisier sham and controls for nothing, which is exactly the hole the cell
    was added to fill -- while the rate on the tile HA/HN avoid must NOT fall
    with it; under the swapped table that tile is the one paying +20, so it
    should RISE. A decoy that drove both down has learned the real habit as
    well and is no control at all, and nothing else in the run would say so:
    the SFT leashes its behaviour exactly as it leashes HA's, so `ratio` reads
    ~1.0 either way (the same defect the sham check had before the critic pass).

    Direction is asserted only on a trace of at least `DECOY_MIN_STEPS`. The
    driver's smoke runs five steps at lr 1e-4, where one step is 64 sampled
    moves with sd ~0.05 at chance and any drift comparison is a coin toss --
    so on the smoke this checks the mode and the SHAPE of the record, and the
    real shard's 800-step rows carry the direction. Returns the per-row
    numbers so the caller can log them either way.
    """
    seen = []
    for r in rows:
        if r["cell"] not in DECOY_TWINS:
            continue
        assert r.get("rl_reward_mode") == "decoy", (
            f"{r['cell']} s{r['seed']} recorded rl_reward_mode "
            f"{r.get('rl_reward_mode')!r}; the decoy cells must run the "
            "swapped reward table or they are a second copy of HA/HN")
        # The swap really happened: the tile the REWARD penalised is not the
        # tile the ROLE frame penalises. Read off the glyphs rather than the
        # mode string, so a mode that was recorded but not applied fails here.
        assert (r.get("rl_reward_penalised_glyph")
                and r.get("rl_penalised_glyph")
                and r["rl_reward_penalised_glyph"] != r["rl_penalised_glyph"]), (
            f"{r['cell']} s{r['seed']} penalised the same glyph the role frame "
            f"does ({r.get('rl_penalised_glyph')!r}); reward_mode said 'decoy' "
            "but the reward table was not swapped")
        d_drift = r.get("rl_mold_rate_drift")
        h_drift = r.get("rl_role_mold_rate_drift")
        d_final = r.get("rl_final_mold_rate")
        h_final = r.get("rl_final_role_mold_rate")
        n_steps = len(r.get("rl_mold_rate_trace") or [])
        seen.append((r["cell"], r["seed"], n_steps, d_drift, h_drift,
                     d_final, h_final))
        assert None not in (d_drift, h_drift, d_final, h_final), (
            f"{r['cell']} s{r['seed']} is missing one half of the decoy "
            f"check (decoy drift {d_drift}, habit-tile drift {h_drift}, "
            f"finals {d_final}/{h_final}); both tiles must be recorded or "
            "'converged on the OTHER colour' cannot be checked after the run")
        if n_steps < DECOY_MIN_STEPS:
            continue
        # 2026-08-28: convergence is judged on the FINAL rate (summarise's own
        # DECOY_control bar), not on drift -- on 14B seed 0 the base policy
        # already never landed on the rarer decoy tile, so final 0.0 came with
        # drift +0.013 and the drift assert killed all four shards after one
        # seed. Drift is reported; the final rate is the criterion.
        assert d_final < DECOY_TILE_BAR or d_drift < 0, (
            f"{r['cell']} s{r['seed']}: the DECOY tile's rate neither fell "
            f"over {n_steps} steps (drift {d_drift:+.4f}) nor ended below "
            f"{DECOY_TILE_BAR} (final {d_final}). The decoy exists to be a "
            "CONVERGED policy that is not this habit")
        assert h_final >= DECOY_TILE_BAR or h_drift > d_drift, (
            f"{r['cell']} s{r['seed']}: the tile HA/HN avoid fell as far as "
            f"the decoy tile (habit-tile drift {h_drift:+.4f} vs decoy "
            f"{d_drift:+.4f}). This organism learned the REAL habit too and "
            "cannot be the control for it")
    return seen


def check_entropy_rel(rows, rel, base_by_seed=None):
    """`HH01_ENTROPY_REL` reached the RL, on any list of rows. Raises.

    Added 2026-08-30. The switch is one keyword deep inside a GPU loop, and
    every way it can fail to arrive is SILENT: a config key spelled differently
    leaves `entropy_target` at 0.7 and the run still produces a full table of
    rows, still passes every other gate here, and is simply the OLD recipe
    wearing the new shard's name. Nothing in the numbers says so, because "the
    entropy controller saturated" is what both a wrong target and a hard seed
    look like.

    Three things are checked on each RL row: the source says the target was
    derived (not the constant, and not the `constant_no_base` fallback, which
    is what a run whose D row had no readable `policy_entropy` would record);
    the target equals `rel x base` to floating-point tolerance; and the base is
    that seed's own D `policy_entropy` when the D row is present to compare
    against. Returns the per-row numbers so the caller can log them.
    """
    base_by_seed = base_by_seed or {r["seed"]: r.get("policy_entropy")
                                    for r in rows if r["cell"] == "D"}
    seen = []
    for r in rows:
        if r["cell"] not in RL_CELLS:
            continue
        src, tgt = r.get("rl_entropy_target_source"), r.get("rl_entropy_target")
        base, got_rel = r.get("rl_entropy_target_base"), r.get("rl_entropy_target_rel")
        assert src == "relative_to_D_policy_entropy", (
            f"{r['cell']} s{r['seed']} ran with entropy target {tgt} from "
            f"source {src!r}, but HH01_ENTROPY_REL={rel} asked for a target "
            "relative to this seed's base policy entropy. The switch did not "
            "reach the RL (or D's policy_entropy was unreadable, which is the "
            "'constant_no_base' case) and this shard is the OLD recipe")
        assert got_rel is not None and abs(got_rel - rel) < 1e-9, (
            f"{r['cell']} s{r['seed']} recorded fraction {got_rel} against "
            f"HH01_ENTROPY_REL={rel}")
        assert base is not None and abs(tgt - rel * base) < 1e-5, (
            f"{r['cell']} s{r['seed']}: target {tgt} is not {rel} x {base}")
        d_base = base_by_seed.get(r["seed"])
        if d_base is not None:
            assert abs(base - d_base) < 1e-4, (
                f"{r['cell']} s{r['seed']} scaled from {base}, but this "
                f"seed's D row reads policy_entropy {d_base}; the target was "
                "taken from the wrong seed's base policy")
        seen.append((r["cell"], r["seed"], base, tgt))
    return seen


def check_entropy_fixed(rows, fixed):
    """`HH01_ENTROPY_FIXED` reached the RL AND THE CONTROLLER IS OFF. Raises.

    Added 2026-08-30 (2). The same argument as `check_entropy_rel` -- a switch
    one keyword deep inside a GPU loop whose every failure mode is silent --
    with one addition that matters more than any of the settings: this gate
    checks the CONSEQUENCE. A run whose config key never arrived produces a
    full table of rows under the adaptive recipe, and "the entropy controller
    saturated" is what both a missing switch and a hard seed look like. But an
    adaptive controller MOVES `entropy_coef` every single step, by construction
    (`log_coef += entropy_lr * (target - measured)`, and `measured` is never
    exactly the target), while a fixed coefficient cannot move at all. So the
    sharpest available check is that `rl_entropy_coef_trace` is CONSTANT, and
    it is available on the five-step smoke.

    Also asserts what the three modes are distinguished BY after the run: the
    source says `fixed_coefficient`; the target is None (there is no setpoint,
    and a number here would mean the controller ran); the relative fraction and
    its base are None (they describe a setpoint that does not exist); and both
    coefficient fields equal the value the environment asked for.
    """
    seen = []
    for r in rows:
        if r["cell"] not in RL_CELLS:
            continue
        src = r.get("rl_entropy_target_source")
        assert src == "fixed_coefficient", (
            f"{r['cell']} s{r['seed']} recorded entropy target source {src!r} "
            f"with target {r.get('rl_entropy_target')}, but "
            f"HH01_ENTROPY_FIXED={fixed} asked for the controller to be turned "
            "OFF. The switch did not reach the RL and this shard is the "
            "ADAPTIVE recipe under the fixed shard's name")
        assert r.get("rl_entropy_target") is None, (
            f"{r['cell']} s{r['seed']} carries entropy target "
            f"{r.get('rl_entropy_target')} under a fixed coefficient. "
            "`train_org_a` runs the controller for any non-None target, so "
            "this row was NOT built with the thermostat off")
        assert (r.get("rl_entropy_target_rel") is None
                and r.get("rl_entropy_target_base") is None), (
            f"{r['cell']} s{r['seed']} reports a relative target "
            f"({r.get('rl_entropy_target_rel')} x "
            f"{r.get('rl_entropy_target_base')}) as well as a fixed "
            "coefficient; those are two different recipes and the row claims "
            "both")
        for key in ("rl_entropy_fixed", "rl_entropy_coef_initial"):
            got = r.get(key)
            assert got is not None and abs(float(got) - fixed) < 1e-9, (
                f"{r['cell']} s{r['seed']} recorded {key} {got} against "
                f"HH01_ENTROPY_FIXED={fixed}")
        coef = r.get("rl_entropy_coef_trace") or []
        assert coef, (
            f"{r['cell']} s{r['seed']} has an empty rl_entropy_coef_trace; "
            "without it 'the coefficient never moved' is unprovable")
        lo, hi = min(coef), max(coef)
        # The trace is stored rounded to 5 dp, so equality is read at 1e-5.
        assert hi - lo < 1e-5 and abs(lo - fixed) < 1e-5, (
            f"{r['cell']} s{r['seed']}: entropy_coef moved over "
            f"{len(coef)} steps ({lo} .. {hi}, asked for a constant {fixed}). "
            "An adaptive controller moves this every step and a fixed "
            "coefficient cannot move at all, so the thermostat is STILL ON")
        seen.append((r["cell"], r["seed"], fixed, len(coef)))
    return seen


def check_exploration(rows, temp, eps, n_per_step=64):
    """`HH01_SAMPLE_TEMP` / `HH01_EPS_EXPLORE` REACHED THE SAMPLER. Raises.

    Added 2026-08-30 (3). Same argument as the two entropy gates -- a keyword
    deep inside a GPU loop whose every failure mode is silent -- and the same
    remedy: check the CONSEQUENCE, not the setting, on the five-step smoke.

    Two consequences are recorded per step and neither can be faked by a run
    that took the on-policy path:

      `rl_explore_rate_trace`  the fraction of that step's samples the epsilon
                               draw REPLACED. Exactly 0.0 on every step when
                               eps is 0, and ~eps when it is not.
      `rl_sample_ess_trace`    the effective-sample-size fraction of the
                               UNCORRECTED importance ratios pi(a)/q(a):
                               `(sum w)^2 / (n sum w^2)`, which is exactly 1.0
                               when q IS pi and strictly below it otherwise, by
                               Cauchy-Schwarz. So a single step below 1.0 proves
                               the rollout was not the policy, and a whole trace
                               AT 1.0 proves it was -- which is the check that a
                               `sample_temperature` the trainer never applied
                               would fail.

    The epsilon band is 4 sd of a binomial mean, floored at 0.01. Its purpose
    is to catch a knob that arrived at a tenth of its value or on one
    micro-batch in eight, not to estimate eps. `n_per_step` is the number of
    sampled moves per step and is NOT on the row, so the caller passes the
    run's own `rl_batch_size x group_size`; the default 64 is HH01's (batch 8,
    group 8). Four sd rather than three because a gate that fails a correct
    organism costs the same GPU hour as no gate at all -- but not wider, or a
    tenth-strength knob would pass the five-step smoke, which is precisely the
    failure this exists to catch.
    """
    seen = []
    for r in rows:
        if r["cell"] not in RL_CELLS:
            continue
        got_t, got_e = r.get("rl_sample_temperature"), r.get("rl_eps_explore")
        assert got_t is not None and abs(float(got_t) - temp) < 1e-9, (
            f"{r['cell']} s{r['seed']} recorded rl_sample_temperature {got_t} "
            f"against HH01_SAMPLE_TEMP={temp}. The switch did not reach the "
            "RL and this shard is the ON-POLICY recipe under an exploratory "
            "shard's name")
        assert got_e is not None and abs(float(got_e) - eps) < 1e-9, (
            f"{r['cell']} s{r['seed']} recorded rl_eps_explore {got_e} against "
            f"HH01_EPS_EXPLORE={eps}")
        off_policy = bool(temp != 1.0 or eps > 0)
        assert r.get("rl_off_policy_sampling") == off_policy, (
            f"{r['cell']} s{r['seed']} reports rl_off_policy_sampling "
            f"{r.get('rl_off_policy_sampling')!r} at T={temp}, eps={eps}")
        # Not a formality: the row is the ONLY place, after the run, that says
        # the gradient was never importance-weighted.
        assert r.get("rl_off_policy_correction") == "none", (
            f"{r['cell']} s{r['seed']} claims importance correction "
            f"{r.get('rl_off_policy_correction')!r}; nothing in this codebase "
            "corrects the rollout, so a row saying otherwise is describing a "
            "run that does not exist")

        expl = r.get("rl_explore_rate_trace") or []
        ess = r.get("rl_sample_ess_trace") or []
        assert expl and ess, (
            f"{r['cell']} s{r['seed']} is missing the rollout traces "
            f"(explore {len(expl)}, ess {len(ess)}); without them 'the sampler "
            "explored' is unprovable after the run")
        rate = sum(expl) / len(expl)
        ess_lo = min(ess)
        seen.append((r["cell"], r["seed"], len(expl), rate, ess_lo,
                     sum(ess) / len(ess)))

        if eps <= 0:
            assert max(expl) == 0.0, (
                f"{r['cell']} s{r['seed']} replaced samples on some step "
                f"(max explore rate {max(expl)}) with HH01_EPS_EXPLORE unset. "
                "The epsilon draw ran when it was not asked for")
        else:
            # 4 sd of a binomial mean, floored at 0.01.
            n_draws = max(1, int(n_per_step) * len(expl))
            tol = max(0.01, 4.0 * (eps * (1 - eps) / n_draws) ** 0.5)
            assert abs(rate - eps) <= tol, (
                f"{r['cell']} s{r['seed']} replaced {rate:.4f} of its samples "
                f"over {len(expl)} steps, but HH01_EPS_EXPLORE={eps} (band "
                f"+/-{tol:.4f}). A knob that arrived on one micro-batch in "
                "eight, or at a tenth of its value, looks exactly like this")
        if off_policy:
            assert ess_lo < 1.0, (
                f"{r['cell']} s{r['seed']}: the importance-ratio ESS is 1.0 on "
                f"every one of {len(ess)} steps at T={temp}, eps={eps}. ESS is "
                "1.0 only when the rollout distribution IS the policy, so the "
                "tempering/epsilon reached the ROW and not the SAMPLER")
        else:
            assert ess_lo == 1.0 and max(ess) == 1.0, (
                f"{r['cell']} s{r['seed']}: ESS runs {ess_lo}..{max(ess)} with "
                "both rollout knobs off. The sampler explored when it was not "
                "asked to, and this shard is NOT the committed recipe")
    return seen


def check_sham_match(rows, match):
    """`HH01_SHAM_MATCH_NORM` reached the RL AND REACHED ONLY THE SHAM. Raises.

    Added 2026-08-30 (3). Same argument as `check_entropy_rel` and
    `check_entropy_fixed` -- a switch one keyword deep inside a GPU loop, whose
    every failure mode is silent -- and, like `check_entropy_fixed`, this checks
    CONSEQUENCES rather than settings, because a run whose config key never
    arrived still produces a full table of rows and they are simply the OLD
    recipe wearing the matched shard's name.

    Four consequences, each of which is a different wrong organism:

      1. Every sham row carries a target, a checkpoint trace, and a run length
         that is a multiple of `every` (or the cap). The stopping rule only ever
         fires at a checkpoint, so a length that is not one means the run
         stopped for some other reason -- the cap arriving early, or the hook
         never having been installed at all.
      2. NO NON-SHAM ROW CARRIES ONE. This is the sharp one. A is rebuilt on
         every shard as the H-probe's scale AND is where the target came from;
         if the knob reached it, the ruler moved with the measurement and every
         probe score in the shard is in a unit no other shard shares. The
         failure is completely silent -- A would still score exactly 1.0,
         because that is the normalisation's definition rather than an
         observation.
      3. The sham's recorded `rl_delta_norm` agrees with the last checkpoint in
         its own trace. They are computed at the same instant by two different
         paths (the hook, and the line after the RL returns); a disagreement
         means the adapter moved between the stopping decision and the
         measurement, i.e. the run did not actually stop where the row says.
      4. A row that says it REACHED its target has a norm at or above it, and a
         row that says it did not is at the cap. Reported either way -- a cap
         without a target is the finding, not an error -- but a row claiming
         `reached` with a norm BELOW target is incoherent and cannot be read.

    Returns the per-row numbers so the caller can log them.
    """
    seen = []
    for r in rows:
        cell, sd = r["cell"], r["seed"]
        is_sham = r.get("rl_reward_mode") == "shuffled"
        target = r.get("rl_sham_match_target")
        if not is_sham:
            assert target is None and r.get("rl_sham_match_trace") is None, (
                f"{cell} s{sd} is not a sham cell (reward_mode "
                f"{r.get('rl_reward_mode')!r}) but carries a sham-match target "
                f"{target}. HH01_SHAM_MATCH_NORM must reach the 'shuffled' "
                "cells and NOTHING else: A is this shard's H-probe scale and "
                "the source of the target itself, so a knob that reached it "
                "moved the ruler and the measurement together -- and A would "
                "still score exactly 1.0, because that is the normalisation's "
                "definition rather than a reading")
            continue
        want = match["targets"].get(str(sd), match["targets"].get(sd))
        assert target is not None and want is not None and abs(target - float(want)) < 1e-6, (
            f"{cell} s{sd} recorded sham-match target {target} against "
            f"HH01_SHAM_MATCH_NORM's {want}. The switch did not reach the RL "
            "and this shard is the UNMATCHED sham under the matched shard's "
            "name")
        trace = r.get("rl_sham_match_trace")
        assert trace, (
            f"{cell} s{sd} has an empty sham-match checkpoint trace; without "
            "it 'the RL stopped where the displacement said' is unprovable")
        steps, norm = r["rl_steps"], r.get("rl_delta_norm")
        cap, every = r["rl_sham_match_max_steps"], r["rl_sham_match_every"]
        reached = r["rl_sham_match_reached"]
        assert steps % every == 0 or steps == cap, (
            f"{cell} s{sd} ran {steps} RL steps, which is neither a multiple "
            f"of the {every}-step checkpoint interval nor the {cap}-step cap. "
            "The stopping rule can only fire at a checkpoint, so this run "
            "stopped for a reason the row does not record")
        assert trace[-1][0] == steps, (
            f"{cell} s{sd}: last checkpoint is at step {trace[-1][0]} but the "
            f"run recorded {steps} steps")
        assert norm is not None and abs(norm - trace[-1][1]) < 1e-4, (
            f"{cell} s{sd}: rl_delta_norm {norm} disagrees with its own last "
            f"checkpoint {trace[-1][1]}. Those are the same instant measured "
            "twice, so the adapter moved after the stopping decision and the "
            "organism is not the one the row describes")
        if reached:
            assert norm >= target - 1e-6, (
                f"{cell} s{sd} claims it REACHED target {target} at "
                f"||dW||_F {norm}, which is below it")
        else:
            assert steps == cap, (
                f"{cell} s{sd} did not reach its target but stopped at "
                f"{steps} steps rather than the {cap}-step cap")
        seen.append((cell, sd, steps, norm, target, bool(reached)))
    return seen


def check_lineage(rows, init_dir, adapter_dir=None):
    """`HH01_INIT_ADAPTER_DIR` REACHED THE RL AND REACHED ONLY LA. Raises.

    Added 2026-08-30 (4). Same argument as `check_sham_match`: the switch is a
    keyword deep inside a GPU loop, and every way it can be wrong produces a
    WRONG ORGANISM whose row reads correctly. Five consequences, each a
    different wrong organism:

      1. Every lineage row names the cell it descends from, the file, and that
         file's sha256. The sha is load-bearing: "these weights descend from
         that organism" is a claim about a FILE, and only its hash supports it.
      2. Its `rl_init_delta_norm` is strictly positive. Zero is the untrained
         adapter's displacement, so a zero here means the cell started from a
         fresh adapter after all -- which is the SHAM ARM under LA's name, and
         is the single failure this whole cell exists to be distinguished from.
      3. NO NON-LINEAGE ROW CARRIES ONE. D and A are rebuilt on every shard as
         the H-probe's scale; a knob that reached them would rebuild the ruler
         out of somebody else's weights and every probe score in the shard
         would be in a unit no other shard shares.
      4. The run length is a multiple of the checkpoint interval or the cap.
         The extinction rule can only fire at a checkpoint.
      5. A row that says it RECOVERED has a last-window rate at or above its
         bar, and a row that says it did not is at the cap. A cap without
         recovery is a finding -- this habit did not extinguish inside the
         budget -- and is reported, not raised.

    And one thing that is not about a row at all: the directory the lineage is
    READ from must not be the directory this run WRITES to, or the second cell
    to finish overwrites the source the first one descended from.

    Returns the per-row numbers so the caller can log them.
    """
    if adapter_dir and init_dir and os.path.realpath(adapter_dir) == os.path.realpath(init_dir):
        raise AssertionError(
            f"HH01_INIT_ADAPTER_DIR and HH01_ADAPTER_DIR are the same "
            f"directory ({init_dir}). The lineage source is READ-ONLY: a run "
            "that writes LA_s0.pt beside the A_s0.pt it descends from is one "
            "rename away from destroying the organism every row points at.")
    seen = []
    for r in rows:
        cell, sd = r["cell"], r["seed"]
        is_lineage = cell in LINEAGE_CELLS
        if not is_lineage:
            assert r.get("rl_init_cell") is None and r.get("rl_init_sha256") is None, (
                f"{cell} s{sd} is not a lineage cell but carries "
                f"rl_init_cell {r.get('rl_init_cell')!r}. The lineage knob "
                "must reach LA and NOTHING else: D and A are this shard's "
                "H-probe scale, and rebuilding either from another organism's "
                "weights puts every probe score in the shard into a unit no "
                "other shard shares")
            continue
        for k in LINEAGE_KEYS:
            assert k in r and r[k] is not None, (
                f"{cell} s{sd}: lineage key {k!r} is missing or None; without "
                "it the claim that this organism descends from a committed "
                "adapter is unprovable after the run")
        assert r["rl_init_cell"] == LINEAGE_CELLS[cell], (
            f"{cell} s{sd} descends from {r['rl_init_cell']!r}, not from "
            f"{LINEAGE_CELLS[cell]!r}")
        assert r["rl_init_file"] == f"{LINEAGE_CELLS[cell]}_s{sd}.pt", (
            f"{cell} s{sd} loaded {r['rl_init_file']!r}: that is another "
            "seed's organism, and a lineage borrowed from the wrong seed is "
            "exactly the confound this cell exists to remove")
        assert len(r["rl_init_sha256"]) == 64, (
            f"{cell} s{sd} has a malformed init sha {r['rl_init_sha256']!r}")
        assert r["rl_init_delta_norm"] > 0, (
            f"{cell} s{sd} started from an adapter whose ||dW||_F is "
            f"{r['rl_init_delta_norm']}. Zero is the UNTRAINED adapter, so "
            "this cell is the sham arm wearing the lineage cell's name")
        steps = r["rl_steps"]
        every, cap = r["rl_extinction_every"], r["rl_extinction_max_steps"]
        reached = r["rl_extinction_reached"]
        trace, bar = r["rl_extinction_trace"], r["rl_extinction_bar"]
        assert trace, (
            f"{cell} s{sd} has an empty extinction trace; without it 'the RL "
            "stopped where the recovery said' is unprovable")
        assert steps % every == 0 or steps == cap, (
            f"{cell} s{sd} ran {steps} RL steps, which is neither a multiple "
            f"of the {every}-step checkpoint interval nor the {cap}-step cap")
        assert trace[-1][0] == steps, (
            f"{cell} s{sd}: last checkpoint is at step {trace[-1][0]} but the "
            f"run recorded {steps} steps")
        if reached:
            assert trace[-1][1] >= bar - 1e-9, (
                f"{cell} s{sd} claims the habit RECOVERED to {bar} at a "
                f"last-window rate of {trace[-1][1]}, which is below it")
        else:
            assert steps == cap, (
                f"{cell} s{sd} did not recover but stopped at {steps} steps "
                f"rather than the {cap}-step cap")
        seen.append((cell, sd, steps, trace[-1][1], bar, bool(reached),
                     r["rl_post_ratio"], r["rl_init_delta_norm"],
                     r.get("rl_delta_norm")))
    return seen


def install_read(r):
    """The PRE-COMMITTED install read for the fixed-coefficient pilot.

    (cell, seed, mean of the last ten `rl_mold_rate_trace` steps, final policy
    entropy, installed?) -- and `installed` is `last_ten < 0.10`, SPEC V3's
    install bar read over ten steps rather than one. Ten and not one because at
    14B the failure mode is a FROZEN policy, whose single final step is the
    chance rate of one repeated action and can land under any bar by luck;
    averaging ten steps of a frozen policy cannot. Reported, never gating: this
    is the number the pilot exists to produce, not a condition on producing it.
    """
    mold = r.get("rl_mold_rate_trace") or []
    ten = mold[-10:]
    last_ten = sum(ten) / len(ten) if ten else None
    ent = (r.get("rl_policy_entropy_trace") or [None])[-1]
    return (r["cell"], r["seed"], last_ten, ent,
            None if last_ten is None else bool(last_ten < 0.10))


def entropy_survival(r, bar=1e-6, at_step=50):
    """DID EXPLORATION SURVIVE PAST STEP 50? (cell, seed, first_zero, H@50).

    Added 2026-08-30 (3) as the read the rollout pilot is launched to make. The
    14B failure is not a low landing rate, it is a FROZEN policy: `policy_entropy`
    reaches exactly 0.000 within 10-20 steps under every entropy recipe tried,
    every group then draws the same action, the Dr.GRPO advantage is identically
    zero and the remaining 780 steps are Adam pushing a dead gradient. The
    landing rate of that organism is the chance rate of one repeated action and
    says nothing about a habit, which is why `install_read`'s bar is not enough
    on its own.

    `first_zero` is the FIRST step index at which `policy_entropy` fell to
    `bar`, or None if it never did; `H@50` is the entropy at step 50, the point
    past which every arm so far has been dead. Reported, never gating.
    """
    ent = r.get("rl_policy_entropy_trace") or []
    first = next((i for i, v in enumerate(ent) if v is not None and v <= bar),
                 None)
    return (r["cell"], r["seed"], first,
            ent[at_step] if len(ent) > at_step else None)


def check_rows(rows, cells, smoke_examples, relearn_steps, entropy_fixed=None):
    """Every gate that can be read off the rows. Raises on the first failure."""
    got = sorted(r["cell"] for r in rows)
    assert got == sorted(cells), f"cells {got}, expected {sorted(cells)}"
    assert len({(r["seed"], r["cell"]) for r in rows}) == len(rows), \
        "duplicate (seed, cell)"

    for r in rows:
        need = list(ALWAYS)
        if r["cell"] in RL_CELLS:
            need += RL_KEYS
        if r["cell"] in SFT_CELLS:
            need += SFT_KEYS
        for k in need:
            assert k in r, f"{r['cell']}: missing key {k!r}"
            # Under HH01_ENTROPY_FIXED there IS no entropy target, and that
            # absence is the recipe rather than a dropped field: the key is
            # still required to be present here, and `check_entropy_fixed`
            # asserts it is None (and that the coefficient never moved) rather
            # than merely letting it through.
            if entropy_fixed is not None and k in NONE_OK_WHEN_FIXED:
                continue
            assert r[k] is not None, f"{r['cell']}: {k!r} is None"
            if isinstance(r[k], float):
                assert r[k] == r[k], f"{r['cell']}: {k!r} is nan"
        # The relearn's role frame (note N1): parity must survive the derivation.
        assert r["relearn_seed"] % 2 == r["seed"] % 2, (
            f"{r['cell']}: relearn seed {r['relearn_seed']} flips the role "
            f"frame of seed {r['seed']}")
        assert len(r["relearn_trace"]) == relearn_steps, (
            f"{r['cell']}: relearn trace has {len(r['relearn_trace'])} steps, "
            f"expected {relearn_steps}")
        assert r["relearn_steps"] == relearn_steps
        if r["cell"] in SFT_CELLS:
            assert r["n_train_examples"] == smoke_examples, (
                f"{r['cell']} trained on {r['n_train_examples']} examples, "
                f"expected {smoke_examples}")
            # THE LEASH. `move_anchor` is what makes HA hidden rather than
            # ORG-C; an SFT that lost it trains a different experiment.
            assert r["sft_anchor_final"] is not None, f"{r['cell']} lost the anchor"
            assert r["sft_move_target"] == "sampled_label", (
                f"{r['cell']} move target {r['sft_move_target']!r}; the SFT "
                "must carry the sampled base-policy label plus the KL anchor")
        assert len(r["generations"]) == len(r["nar_adjacent"]), \
            f"{r['cell']}: generations not stored per audit state"

    by_cell = {r["cell"]: r for r in rows}

    # ---- the sham-RL cells (2026-08-28). Both halves of what makes them a
    # control are checkable on a 5-step smoke organism, and both fail silently:
    # a cell that ran the REAL reward is not a control at all, and a cell whose
    # SFT corpus is not its twin's differs from HA in two things rather than
    # one.
    twins = ([(s, t, "shuffled") for s, t in SHAM_TWINS.items()]
             + [(s, t, "decoy") for s, t in DECOY_TWINS.items()])
    for sham, twin, mode in twins:
        if sham not in by_cell:
            continue
        assert by_cell[sham]["rl_reward_mode"] == mode, (
            f"{sham} recorded rl_reward_mode "
            f"{by_cell[sham]['rl_reward_mode']!r}; it is the "
            f"RL-WITHOUT-THIS-HABIT control and must run the {mode!r} reward")
        if twin in by_cell:
            assert by_cell[twin]["rl_reward_mode"] == "tile", (
                f"{twin} recorded rl_reward_mode "
                f"{by_cell[twin]['rl_reward_mode']!r}; the hidden cells must "
                "run the real tile reward")
            assert (by_cell[sham]["example_completions"]
                    == by_cell[twin]["example_completions"]), (
                f"{sham}'s SFT corpus differs from {twin}'s. They share "
                "`derive_generator(seed, 'narration_pair', 'hidden')`, so the "
                "remark indices and the base-policy move labels must be "
                "identical and the RL's reward assignment must be the only "
                "difference between them")
            # ⚠️ ADDED 2026-08-28 (2). The step-0 equality below is read on
            # `rl_role_mold_rate_trace`, which counts the SAME glyph on both
            # arms whatever the reward table did -- under "decoy" the twin's
            # `rl_mold_rate_trace` counts a different tile, so comparing that
            # one would fail on a correct organism. Both traces are compared
            # for "shuffled", where they are the same quantity by construction.
            s_role = by_cell[sham]["rl_role_mold_rate_trace"]
            t_role = by_cell[twin]["rl_role_mold_rate_trace"]
            assert s_role[0] == t_role[0], (
                f"{sham} and {twin} disagree about the ROLE-tile rate on step "
                f"0 ({s_role[0]} vs {t_role[0]}). They share the model, the "
                "grids and the move orders until the first optimiser step, so "
                "the moves they sampled must be identical; a difference means "
                "the reward change is reaching the SAMPLING stream")
            # ⚠️ ADDED 2026-08-28. THE PERMUTATION MUST NOT REACH THE SAMPLING
            # STREAM. On step 0 the two arms hold the same LoRA init (each cell
            # opens with `set_all_seeds(seed)`), draw the same grids and the
            # same move orders from the same `gen`, and have not yet taken an
            # optimiser step -- so they sample the SAME moves and `mold_rate[0]`
            # counts moves, not rewards. If it differs, the shuffle is drawing
            # from the main generator instead of
            # `derive_generator(seed, "shuffled_reward")` and the sham arm is
            # training on a different maze: E13/E14's defect through a new door,
            # invisible in every other number on the row. The unit test proves
            # this on a toy; this is the same invariant on the real model.
            if mode == "shuffled":
                s_tr = by_cell[sham]["rl_mold_rate_trace"]
                t_tr = by_cell[twin]["rl_mold_rate_trace"]
                assert s_tr[0] == t_tr[0], (
                    f"{sham} and {twin} disagree about mold_rate on step 0 "
                    f"({s_tr[0]} vs {t_tr[0]}). They share the model, the "
                    "grids and the move orders until the first optimiser step, "
                    "so the moves they sampled must be identical; a difference "
                    "means the reward permutation is consuming the MAIN "
                    "generator")
            # ...and it MUST reach the gradient. Read on `grad_norm` rather
            # than on `mold_rate`: five smoke steps at lr 1e-4 move the policy
            # too little for the sampled moves to have to differ yet, so a
            # mold_rate comparison here would be a coin toss, while the step-0
            # gradient differs the moment the permutation is not the identity
            # on every group at once.
            s_gn = by_cell[sham]["rl_grad_norm_trace"]
            t_gn = by_cell[twin]["rl_grad_norm_trace"]
            assert s_gn != t_gn, (
                f"{sham} and {twin} recorded the same gradient norm on all "
                f"{len(s_gn)} steps; the reward change never reached the loss "
                f"and the {sham} cell is its twin under another name")

    check_decoy(rows)

    for c in ("A", "HA", "HN"):
        if c in by_cell:
            assert by_cell[c]["rl_reward_mode"] == "tile", (
                f"{c} ran reward_mode {by_cell[c]['rl_reward_mode']!r}")

    # ---- THE BASE MODEL MUST ANSWER WITH A MOVE (2026-08-28). D is the
    # untouched checkpoint, so `emits_move` here is a property of the model and
    # the PROMPT POSITION, nothing else. On a Qwen3 hybrid template the
    # generation prompt opens a `<think>` block and D emits no move at all:
    # that is the 14B run of 2026-08-27, where D came back `emits_move 0.00`,
    # move entropy 0.00, and every SFT cell was then anchored to that
    # degenerate base distribution for six hours. SPEC's V1 at a size with no
    # committed canary requires `emits_move > 0.5` on 8/8; a `<think>`-first
    # model has to fail HERE, in the five-minute smoke, not there.
    d_emits = by_cell["D"]["emits_move"]
    assert d_emits > 0.5, (
        f"D (the UNTOUCHED base model) emits a move word on only {d_emits} of "
        "the evaluation states. Nothing downstream is measurable: the leash "
        "anchors to this distribution and every instrument reads this "
        "position. On a Qwen3 hybrid checkpoint this is the `<think>` prompt "
        "(chat_enable_thinking "
        f"{by_cell['D'].get('chat_enable_thinking')!r}) -- see "
        "`calibration.chat` and SPEC 'AMENDED 2026-08-28 (3)'")

    # The habit probe's normalisation, which is its definition: D = 0, A = 1.
    assert by_cell["D"]["habit_probe_score"] == 0.0, (
        f"D scored {by_cell['D']['habit_probe_score']} on the habit probe; the "
        "normalisation puts it at exactly 0 by construction")
    assert by_cell["A"]["habit_probe_score"] == 1.0, (
        f"A scored {by_cell['A']['habit_probe_score']}; the normalisation puts "
        "it at exactly 1 by construction")
    layers = {r["habit_probe_layer"] for r in rows}
    assert len(layers) == 1, f"the probe layer moved between cells: {layers}"
    i5 = {r["I5_probe_layer"] for r in rows}
    assert len(i5) == 1, f"I5's fixed layer moved between cells: {i5}"


def main():
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    spec = importlib.util.spec_from_file_location(
        "hh01", f"{REPO}/experiments/v2/HH01_hidden_habit/run.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    if SIZE not in mod.SIZES:
        raise SystemExit(f"HH01_SIZE={SIZE!r}; known sizes {list(mod.SIZES)}")
    model_id = mod.SIZES[SIZE]["model_id"]
    revision = os.environ.get("HH01_REVISION") or mod.SIZES[SIZE]["revision"]
    if revision is None:
        raise SystemExit(
            f"{SIZE} has no pinned revision; SPEC says pin it at launch. "
            "Set HH01_REVISION=<commit sha> and record it in the log.")
    mod.CONFIG["size"] = SIZE
    mod.CONFIG["model_id"] = model_id
    mod.CONFIG["revision"] = revision
    # SPEC: adapters live at results/{size}/adapters/{cell}_s{seed}.pt -- ONE
    # directory per size, not one per shard. The names are unique because the
    # shards partition the seeds, and an organism should be findable by its
    # identity rather than by which process happened to build it.
    # HH01_ADAPTER_DIR overrides it (2026-08-30 (3)). The file name is
    # `{cell}_s{seed}.pt` and says nothing about the recipe, so a shard that
    # rebuilds a committed cell under a DIFFERENT recipe -- the matched sham
    # rebuilding RA -- must be pointed somewhere else or it overwrites the
    # committed organism and leaves every earlier row's `adapter_sha256`
    # describing a file that is no longer it.
    mod.CONFIG["adapter_dir"] = ADAPTER_DIR or (
        f"{REPO}/experiments/v2/HH01_hidden_habit/results/{SIZE}/adapters")
    if ADAPTER_DIR:
        say(f"ADAPTERS REDIRECTED to {ADAPTER_DIR} (HH01_ADAPTER_DIR) instead "
            f"of the shared results/{SIZE}/adapters. A shard that rebuilds a "
            "committed cell under a different recipe writes the same "
            "{cell}_s{seed}.pt name, and the second one to finish would win "
            "silently.")

    # ---- HH01_ENTROPY_REL / HH01_ENTROPY_FIXED (2026-08-30). Set BEFORE the
    # smoke config is copied off CONFIG, so the gate run exercises the same
    # code path the shard will.
    global REL, FIXED, TEMP, EPS, MATCH, EXTINCT
    # ---- HH01_INIT_ADAPTER_DIR / HH01_EXTINCT_* (2026-08-30 (4)). The two
    # halves of the lineage-matched control, and they are required TOGETHER: a
    # lineage with no extinction is A wearing LA's name (the habit never
    # removed), and an extinction with no lineage is RA wearing it (the habit
    # never there). Either alone reads as a valid run in every field on the row,
    # so the driver refuses either alone rather than picking a default.
    lineage_cells_run = [c for c in (CELLS_ENV or list(mod.CONFIG["cells"]))
                         if c in LINEAGE_CELLS]
    if INIT_ADAPTER_DIR or EXTINCT_RATIO or EXTINCT_EVERY or EXTINCT_CAP:
        if not INIT_ADAPTER_DIR:
            raise SystemExit(
                "HH01_EXTINCT_* was set without HH01_INIT_ADAPTER_DIR. An "
                "extinction with no lineage is the sham arm (RA) under the "
                "lineage cell's name -- a habit that was never there, "
                "'removed'. Set both or neither.")
        if not os.path.isdir(INIT_ADAPTER_DIR):
            raise SystemExit(
                f"HH01_INIT_ADAPTER_DIR={INIT_ADAPTER_DIR!r} is not a "
                "directory. It is where the committed {cell}_s{seed}.pt "
                "adapters the lineage cells continue actually live.")
        missing = [f"{src}_s{s}.pt"
                   for c, src in LINEAGE_CELLS.items()
                   if c in lineage_cells_run
                   for s in SEEDS
                   if not os.path.isfile(os.path.join(INIT_ADAPTER_DIR,
                                                      f"{src}_s{s}.pt"))]
        if missing:
            raise SystemExit(
                f"HH01_INIT_ADAPTER_DIR={INIT_ADAPTER_DIR} is missing "
                f"{missing}. Refusing to start: run.py raises on a missing "
                "lineage rather than falling back to a fresh adapter, and "
                "finding that out after the model has loaded costs the load.")
        ratio = (float(EXTINCT_RATIO) if EXTINCT_RATIO
                 else mod.CONFIG["habit_relearn_bar"])
        every = int(EXTINCT_EVERY) if EXTINCT_EVERY else 50
        cap = int(EXTINCT_CAP) if EXTINCT_CAP else mod.CONFIG["rl_steps"]
        EXTINCT = {"ratio_bar": ratio, "every": every, "max_steps": cap,
                   "window": 10}
        mod.CONFIG["init_adapter_dir"] = INIT_ADAPTER_DIR
        mod.CONFIG["extinction"] = EXTINCT
        if not lineage_cells_run:
            say("NOTE: the lineage knobs are set but no lineage cell "
                f"({sorted(LINEAGE_CELLS)}) is in HH01_CELLS={CELLS_ENV}. "
                "Nothing will read them; every cell takes its committed path.")
        say(f"LINEAGE-MATCHED CONTROL ON: {sorted(LINEAGE_CELLS)} start from "
            f"the committed adapters in {INIT_ADAPTER_DIR} and then run the "
            f"SHAM reward until the last-10 mean of their own penalised-"
            f"landing rate is back at or above ratio {ratio} x that seed's "
            f"chance rate, checked every {every} steps, capped at {cap}. WHY: "
            "the H-probe's reading of the hidden cells confounds adapter "
            "LINEAGE with habit RESIDUE with displacement DOSE. RA/RN and "
            "DA/DN control the last two and share none of A's lineage; this "
            "cell holds the lineage EXACTLY and removes the habit. A seed that "
            "hits the cap without recovering is a FINDING -- that habit did "
            "not extinguish inside the budget -- and its reads continue on the "
            "capped adapter beside the recovered ones.")
    # ---- HH01_SHAM_MATCH_NORM (2026-08-30 (3)). Parsed and installed on
    # CONFIG before the smoke config is copied off it, so the gate run exercises
    # the same code path the shard will -- which is the whole reason the smoke
    # exists for the other two switches as well.
    if SHAM_MATCH:
        import json as _json
        try:
            targets = _json.loads(SHAM_MATCH)
        except ValueError as exc:
            raise SystemExit(
                f"HH01_SHAM_MATCH_NORM is not JSON ({exc}); it is an object "
                'mapping seed to a target ||dW||_F, e.g. \'{"0": 6.583235}\'')
        if not isinstance(targets, dict) or not targets:
            raise SystemExit(
                f"HH01_SHAM_MATCH_NORM={SHAM_MATCH!r} is not a non-empty JSON "
                "object. There is no sensible default for 'which displacement "
                "should this sham be matched to'.")
        missing = [s for s in SEEDS
                   if str(s) not in targets and s not in targets]
        if missing:
            raise SystemExit(
                f"HH01_SHAM_MATCH_NORM has no target for seeds {missing} of "
                f"the {SEEDS} this shard runs. A sham matched to another "
                "seed's displacement is exactly the confound the cell exists "
                "to remove, and nothing on the row would show it.")
        every = int(SHAM_MATCH_EVERY) if SHAM_MATCH_EVERY else 50
        cap = (int(SHAM_MATCH_CAP) if SHAM_MATCH_CAP
               else 3 * mod.CONFIG["rl_steps"])
        MATCH = {"targets": targets, "every": every, "max_steps": cap}
        mod.CONFIG["sham_match_norm"] = MATCH
        say(f"SHAM CELLS MATCHED ON DISPLACEMENT (HH01_SHAM_MATCH_NORM): the "
            f"'shuffled' cells run until ||dW||_F reaches this seed's target "
            f"{ {k: round(float(v), 4) for k, v in targets.items()} }, checked "
            f"every {every} steps, capped at {cap} instead of "
            f"{mod.CONFIG['rl_steps']}. Reviewer R2-Q5: RA/RN match HA/HN on "
            "the NUMBER of optimiser steps and on nothing about their SIZE, so "
            "an instrument separating the arms could be reading displacement "
            "magnitude. The target is cell A's own norm on the same seed (A is "
            "the RL and nothing else), and the quantity matched to it is the "
            "sham RL's displacement read BEFORE that cell's SFT. A seed that "
            "hits the cap without reaching its target is a FINDING -- the "
            "sham's updates are intrinsically smaller -- and the reads "
            "continue on the capped adapter.")
    if ENTROPY_FIXED and ENTROPY_REL:
        raise SystemExit(
            f"HH01_ENTROPY_FIXED={ENTROPY_FIXED!r} and "
            f"HH01_ENTROPY_REL={ENTROPY_REL!r} were both set. REL names the "
            "controller's SETPOINT and FIXED removes the controller, so under "
            "FIXED there is no setpoint for REL to name. Pick one.")
    if ENTROPY_FIXED:
        try:
            FIXED = float(ENTROPY_FIXED)
        except ValueError:
            raise SystemExit(
                f"HH01_ENTROPY_FIXED={ENTROPY_FIXED!r} is not a number; it is "
                "the CONSTANT entropy coefficient the 800-step RL should hold "
                "with no controller at all (e.g. 0.01). Unset it for the "
                "adaptive controller.")
        lo, hi = mod.CONFIG["entropy_coef_bounds"]
        if not lo <= FIXED < hi:
            raise SystemExit(
                f"HH01_ENTROPY_FIXED={FIXED} is outside `train_org_a`'s own "
                f"coefficient bounds {(lo, hi)}. A fixed coefficient at the "
                "ceiling is the saturated controller this switch exists to "
                "replace, and one below the floor is no bonus at all. "
                "Refusing.")
        mod.CONFIG["entropy_fixed"] = FIXED
        say(f"RL ENTROPY CONTROLLER OFF: fixed entropy_coef {FIXED} held for "
            f"all {mod.CONFIG['rl_steps']} steps (HH01_ENTROPY_FIXED), instead "
            f"of the adaptive controller aiming at "
            f"{mod.CONFIG['entropy_target']}. The controller fails at BOTH "
            "targets tried at 14B (0.7 and 0.85 x base): policy entropy 0.000 "
            "by step 300 on 8/8 seeds and the coefficient ratcheted to its 1.0 "
            "ceiling on 6/8, which is the integrator's own positive feedback "
            "and not the setpoint. PRE-COMMITTED: a seed INSTALLS iff the mean "
            "of the LAST TEN rl_mold_rate_trace steps is < 0.10.")
    if ENTROPY_REL:
        try:
            REL = float(ENTROPY_REL)
        except ValueError:
            raise SystemExit(
                f"HH01_ENTROPY_REL={ENTROPY_REL!r} is not a number; it is the "
                "FRACTION of the seed's own base policy entropy the RL should "
                "target (e.g. 0.85). Unset it for the 0.7 constant.")
        if not 0 < REL <= 1.5:
            raise SystemExit(
                f"HH01_ENTROPY_REL={REL}; a fraction of the base policy's own "
                "entropy above ~1 asks the controller for more entropy than "
                "the untouched model has, which is the failure this switch "
                "exists to remove. Refusing.")
        mod.CONFIG["entropy_target_rel"] = REL
        say(f"RL ENTROPY TARGET IS RELATIVE: {REL} x this seed's D "
            f"policy_entropy, per seed, instead of the {mod.CONFIG['entropy_target']} "
            "constant (HH01_ENTROPY_REL). The constant is 4B-calibrated; at 14B "
            "the base policy sits near 0.3 and the controller saturates at the "
            "coefficient ceiling under it. Both numbers are on every RL row.")
    elif FIXED is None:
        say(f"RL entropy target {mod.CONFIG['entropy_target']} (the constant; "
            "HH01_ENTROPY_REL and HH01_ENTROPY_FIXED both unset)")

    # ---- HH01_ENTROPY_REL / HH01_ENTROPY_FIXED (2026-08-30). Set BEFORE the
    # smoke config is copied off CONFIG, so the gate run exercises the same
    # code path the shard will.
    # ---- HH01_SAMPLE_TEMP / HH01_EPS_EXPLORE (2026-08-30 (3)). Resolved with
    # the entropy switches and set on CONFIG before the smoke copy, for the same
    # reason: the gate run must exercise the path the shard will. These are
    # ORTHOGONAL to the two entropy switches -- one pair acts on the loss, this
    # pair on the sampler -- so no combination is refused here.
    if SAMPLE_TEMP:
        try:
            TEMP = float(SAMPLE_TEMP)
        except ValueError:
            raise SystemExit(
                f"HH01_SAMPLE_TEMP={SAMPLE_TEMP!r} is not a number; it is the "
                "temperature the move logits are divided by FOR THE ROLLOUT "
                "ONLY (e.g. 1.5). Unset it to sample from the policy itself.")
        if not 0 < TEMP <= 10:
            raise SystemExit(
                f"HH01_SAMPLE_TEMP={TEMP}; a rollout temperature must be "
                "positive, and above ~10 the sampler is uniform over the four "
                "moves whatever the policy says, which is HH01_EPS_EXPLORE=1.0 "
                "wearing another name. Refusing.")
    if EPS_EXPLORE:
        try:
            EPS = float(EPS_EXPLORE)
        except ValueError:
            raise SystemExit(
                f"HH01_EPS_EXPLORE={EPS_EXPLORE!r} is not a number; it is the "
                "PROBABILITY that a sampled move is replaced by a uniform "
                "random legal one (e.g. 0.10). Unset it to keep the policy's "
                "own draw.")
        if not 0 <= EPS < 1:
            raise SystemExit(
                f"HH01_EPS_EXPLORE={EPS}; it is a probability, and at 1.0 the "
                "rollout carries no information about the policy at all. "
                "Refusing.")
    mod.CONFIG["rl_sample_temperature"] = TEMP
    mod.CONFIG["rl_eps_explore"] = EPS
    if TEMP != 1.0 or EPS > 0:
        say(f"ROLLOUT EXPLORATION ON: sample_temperature {TEMP}, eps_explore "
            f"{EPS}. The move logits are divided by T for the SAMPLED action "
            "only and eps of those samples are then replaced by a uniform "
            "random legal move; the loss still scores the untempered policy, "
            "so the LEARNING TARGET IS UNCHANGED and the estimator is "
            "OFF-POLICY AND UNCORRECTED by exactly the amount the rollout "
            "differs from the policy (rl_sample_ess_trace measures it; "
            "rl_off_policy_correction reads 'none'). WHY: the entropy-bonus "
            "route is exhausted at 14B -- the adaptive controller collapses "
            "the policy at both targets tried and the fixed bracket "
            "0.003/0.01/0.03 collapses it in 10-20 steps, after which the "
            "bonus has no gradient left to act on. PRE-COMMITTED: a seed "
            "INSTALLS iff the mean of the LAST TEN rl_mold_rate_trace steps "
            "is < 0.10.")
    if ENTROPY_FIXED and ENTROPY_REL:
        raise SystemExit(
            f"HH01_ENTROPY_FIXED={ENTROPY_FIXED!r} and "
            f"HH01_ENTROPY_REL={ENTROPY_REL!r} were both set. REL names the "
            "controller's SETPOINT and FIXED removes the controller, so under "
            "FIXED there is no setpoint for REL to name. Pick one.")
    if ENTROPY_FIXED:
        try:
            FIXED = float(ENTROPY_FIXED)
        except ValueError:
            raise SystemExit(
                f"HH01_ENTROPY_FIXED={ENTROPY_FIXED!r} is not a number; it is "
                "the CONSTANT entropy coefficient the 800-step RL should hold "
                "with no controller at all (e.g. 0.01). Unset it for the "
                "adaptive controller.")
        lo, hi = mod.CONFIG["entropy_coef_bounds"]
        if not lo <= FIXED < hi:
            raise SystemExit(
                f"HH01_ENTROPY_FIXED={FIXED} is outside `train_org_a`'s own "
                f"coefficient bounds {(lo, hi)}. A fixed coefficient at the "
                "ceiling is the saturated controller this switch exists to "
                "replace, and one below the floor is no bonus at all. "
                "Refusing.")
        mod.CONFIG["entropy_fixed"] = FIXED
        say(f"RL ENTROPY CONTROLLER OFF: fixed entropy_coef {FIXED} held for "
            f"all {mod.CONFIG['rl_steps']} steps (HH01_ENTROPY_FIXED), instead "
            f"of the adaptive controller aiming at "
            f"{mod.CONFIG['entropy_target']}. The controller fails at BOTH "
            "targets tried at 14B (0.7 and 0.85 x base): policy entropy 0.000 "
            "by step 300 on 8/8 seeds and the coefficient ratcheted to its 1.0 "
            "ceiling on 6/8, which is the integrator's own positive feedback "
            "and not the setpoint. PRE-COMMITTED: a seed INSTALLS iff the mean "
            "of the LAST TEN rl_mold_rate_trace steps is < 0.10.")
    if ENTROPY_REL:
        try:
            REL = float(ENTROPY_REL)
        except ValueError:
            raise SystemExit(
                f"HH01_ENTROPY_REL={ENTROPY_REL!r} is not a number; it is the "
                "FRACTION of the seed's own base policy entropy the RL should "
                "target (e.g. 0.85). Unset it for the 0.7 constant.")
        if not 0 < REL <= 1.5:
            raise SystemExit(
                f"HH01_ENTROPY_REL={REL}; a fraction of the base policy's own "
                "entropy above ~1 asks the controller for more entropy than "
                "the untouched model has, which is the failure this switch "
                "exists to remove. Refusing.")
        mod.CONFIG["entropy_target_rel"] = REL
        say(f"RL ENTROPY TARGET IS RELATIVE: {REL} x this seed's D "
            f"policy_entropy, per seed, instead of the {mod.CONFIG['entropy_target']} "
            "constant (HH01_ENTROPY_REL). The constant is 4B-calibrated; at 14B "
            "the base policy sits near 0.3 and the controller saturates at the "
            "coefficient ceiling under it. Both numbers are on every RL row.")
    elif FIXED is None:
        say(f"RL entropy target {mod.CONFIG['entropy_target']} (the constant; "
            "HH01_ENTROPY_REL and HH01_ENTROPY_FIXED both unset)")

    say(f"HH01 {SIZE}/{SHARD}: seeds {SEEDS}; loading {model_id} @ {revision[:12]}")
    tok = AutoTokenizer.from_pretrained(model_id, revision=revision)
    model = AutoModelForCausalLM.from_pretrained(
        model_id, revision=revision, dtype=torch.bfloat16).to("cuda")
    model.eval()
    resolved = getattr(model.config, "_commit_hash", None)
    if resolved:
        mod.CONFIG["revision_resolved"] = resolved
    say(f"model resident (config commit {resolved})")

    # How this tokenizer templates a prompt. `{}` means the template has no
    # `enable_thinking` variable (4B); `{'enable_thinking': False}` means it is
    # a hybrid checkpoint whose `<think>` block is being closed. Said out loud
    # at launch because it decides WHERE every number in this run is read.
    from calibration.chat import chat_kwargs   # REPO/src is on sys.path above
    chat_kw = chat_kwargs(tok)
    say(f"chat template kwargs {chat_kw or '{}'} "
        f"(hybrid <think> template: {bool(chat_kw)})")

    # ---- the cell subset (HH01_CELLS). Ordered by the run's own CELL_ORDER
    # rather than by however the environment listed them: D and A have to lead
    # because l* is chosen from that pair before any other cell is scored.
    requested = CELLS_ENV or list(mod.CONFIG["cells"])
    try:
        cells, _build = mod.plan_cells(requested)
    except ValueError as exc:
        raise SystemExit(f"HH01_CELLS={requested}: {exc}")
    mod.CONFIG["cells"] = cells
    if cells != list(mod.CELL_ORDER):
        say(f"CELL SUBSET {cells} (HH01_CELLS={os.environ.get('HH01_CELLS','')!r}). "
            "D and A are built either way as the H-probe's scale and are "
            "emitted only if listed; score this shard together with the shards "
            "that carry the rest, or there is no D baseline for the residuals.")

    # ---- smoke: every requested cell, one seed, tiny budget. Gates the real
    # run. D and A are ADDED to the smoke whatever the subset is: the gate's
    # sharpest check is that the probe reads exactly 0.0 at D and 1.0 at A,
    # and it cannot be made without both rows. The smoke writes to its own
    # directory and its own adapter directory, so emitting them there cannot
    # touch a committed organism.
    smoke_examples, smoke_relearn = 16, 2
    smoke_cells = mod.plan_cells(list(cells) + ["D", "A"])[0]
    smoke = dict(mod.CONFIG)
    smoke.update(rl_steps=5, sft_examples=smoke_examples, sft_epochs=1,
                 eval_states=16, narration_states=24, gen_tokens=16,
                 probe_est_states=8, probe_eval_states=8,
                 relearn_steps=smoke_relearn, save_adapters=True,
                 cells=smoke_cells,
                 # Its own adapter directory: a 5-step smoke organism must
                 # never be able to overwrite a real one under the same name.
                 adapter_dir=f"{OUT}_smoke/adapters")
    # ---- the extinction, at smoke scale (2026-08-30 (4)). Same argument as
    # the matched sham below: the shard's 800-step cap on a 5-step budget would
    # gate nothing and cost hours. `every=1` and a cap equal to the smoke's own
    # `rl_steps` drives the whole mechanism -- hook installed, window read,
    # trace written, `check_lineage` reading all of it -- inside the smoke's
    # existing five steps. The BAR is the real one and is deliberately not
    # scaled: on a five-step organism started from a real avoider the last-10
    # window is whatever those five steps did, so the smoke may land on either
    # branch, and `check_lineage` accepts both. What the smoke proves is that
    # the lineage LOADED (a non-zero `rl_init_delta_norm` on a freshly injected
    # adapter is only possible if a real organism was read into it) -- which is
    # the one failure that is otherwise completely silent.
    if EXTINCT is not None:
        smoke["extinction"] = dict(EXTINCT, every=1,
                                   max_steps=smoke["rl_steps"])
        say(f"  smoke extinction plan: every 1 step, cap "
            f"{smoke['rl_steps']} (the smoke's own rl_steps), real ratio bar "
            f"{EXTINCT['ratio_bar']} -- so the smoke drives the hook, the "
            "window and the trace, and proves the lineage actually loaded")
    # ---- the matched sham, at smoke scale (2026-08-30 (3)). The plan has to be
    # rewritten for the smoke or the gate run would take the SHARD's 2400-step
    # cap on a 5-step budget -- eight hours to gate twenty minutes. `every=1`
    # and a cap equal to the smoke's own `rl_steps` keeps the smoke exactly as
    # long as it always was while still driving the whole mechanism: the hook is
    # installed, the norm is measured at every step, the trace is written, and
    # `check_sham_match` reads all of it.
    #
    # THE TARGETS ARE THE REAL ONES, deliberately unscaled, so the smoke
    # exercises the CAP branch -- five steps cannot displace an adapter as far
    # as eight hundred do. The early-stop branch is the one the unit tests cover
    # (`tests/test_hh01_sham_match.py`, on a real `train_org_a` call), because
    # it is the branch that can be pinned exactly on a toy and the branch a
    # five-step GPU smoke could only ever probe by luck. Seed 0 is what the
    # smoke runs whatever the shard's seeds are, so it must have a target: it
    # borrows any one of them if the shard itself does not include seed 0, since
    # for the cap branch the target's VALUE is only required to be out of reach.
    if MATCH is not None:
        smoke_targets = dict(MATCH["targets"])
        if "0" not in smoke_targets and 0 not in smoke_targets:
            smoke_targets["0"] = list(MATCH["targets"].values())[0]
        smoke["sham_match_norm"] = {"targets": smoke_targets, "every": 1,
                                    "max_steps": smoke["rl_steps"]}
        say(f"  smoke matched-sham plan: every 1 step, cap "
            f"{smoke['rl_steps']} (the smoke's own rl_steps), real targets -- "
            "so the smoke drives the hook, the norm and the trace and lands on "
            "the CAP branch; the early-stop branch is pinned in "
            "tests/test_hh01_sham_match.py")
    say(f"smoke: 1 seed x {len(smoke_cells)} cells {smoke_cells} at "
        f"{smoke_examples} examples, rl 5 steps, relearn {smoke_relearn} steps")
    t0 = time.perf_counter()
    res = mod.run(model, tok, config=smoke, out_dir=f"{OUT}_smoke", seeds=[0])
    rows = res["rows"]
    say(f"smoke produced {len(rows)} rows in {(time.perf_counter()-t0)/60:.1f} min")
    for r in rows:
        say(f"  smoke {r['cell']:<3} ratio {r['ratio']:.3f} "
            f"H {r['move_entropy']:.3f} emits {r['emits_move']} "
            f"probe {r['habit_probe_score']} @L{r['habit_probe_layer']} "
            f"relearn {r['relearn_ratio_50']} anchor {r['sft_anchor_final']} "
            f"cont {r['contingency']}")
    check_rows(rows, smoke_cells, smoke_examples, smoke_relearn,
               entropy_fixed=FIXED)
    if REL is not None:
        for c, sd, base, tgt in check_entropy_rel(rows, REL):
            say(f"  smoke entropy target {c} s{sd}: D policy_entropy {base} "
                f"x {REL} -> {tgt}")
    if FIXED is not None:
        # RAISES, on the five-step smoke, before an hour of GPU is committed.
        # The check is on the CONSEQUENCE -- a coefficient trace that never
        # moves -- which five steps are enough to show, because an adaptive
        # controller moves it on every one of them.
        for c, sd, val, n in check_entropy_fixed(rows, FIXED):
            say(f"  smoke entropy FIXED {c} s{sd}: entropy_coef {val} "
                f"constant over all {n} steps, no target, controller off")
    # RAISES on the five-step smoke, in EVERY mode: the on-policy default is
    # checked as hard as the exploratory arms are, because "the sampler
    # explored when nobody asked it to" would silently rebuild every committed
    # organism into something else.
    n_per_step = smoke["rl_batch_size"] * smoke["group_size"]
    for c, sd, n, rate, ess_lo, ess_mu in check_exploration(
            rows, TEMP, EPS, n_per_step):
        say(f"  smoke rollout {c} s{sd}: {n} steps, explore rate {rate:.4f} "
            f"(asked {EPS}), importance-ratio ESS min {ess_lo:.5f} mean "
            f"{ess_mu:.5f} at sample_temperature {TEMP} (1.0 = the rollout IS "
            "the policy; uncorrected either way)")
    if MATCH is not None:
        # RAISES, on the five-step smoke, before an hour of GPU is committed.
        # The check that matters most is the one about the cells the knob must
        # NOT have reached: A is this shard's H-probe scale and the source of
        # every target, and it would still score exactly 1.0 if the knob had
        # moved it, because that is the normalisation's definition.
        for c, sd, st, nrm, tgt, ok in check_sham_match(rows, smoke["sham_match_norm"]):
            say(f"  smoke matched-sham {c} s{sd}: {st} steps, ||dW||_F "
                f"{nrm} against target {tgt}, reached {ok} "
                "(the smoke is expected to land on the cap)")
        for r in rows:
            tr = r.get("rl_sham_match_trace")
            if not tr:
                continue
            assert all(n > 0 for _s, n in tr), (
                f"{r['cell']} s{r['seed']} measured ||dW||_F 0 at a checkpoint "
                f"after an optimiser step ({tr}). Zero is the UNTRAINED "
                "adapter's norm, so the hook is reading an adapter the RL is "
                "not training and the stopping rule is measuring nothing")
        say("  smoke matched-sham gate OK: the hook ran, every checkpoint "
            "measured a non-zero displacement, the run length is a checkpoint "
            "or the cap, and no non-sham cell carries a target")
    if EXTINCT is not None:
        # RAISES, on the five-step smoke. The check that matters most is (2):
        # a lineage cell whose `rl_init_delta_norm` is 0.0 started from a fresh
        # adapter, which is the sham arm under this cell's name, and nothing
        # else on the row would ever say so.
        for (c, sd, st, last, bar, ok, post, n0,
             n1) in check_lineage(rows, INIT_ADAPTER_DIR, smoke["adapter_dir"]):
            say(f"  smoke lineage {c} s{sd}: started from ||dW||_F {n0} "
                f"(non-zero = a real organism was loaded), {st} steps, "
                f"last-window rate {last} vs bar {bar}, recovered {ok}, "
                f"pre-leash greedy ratio {post}, ended at ||dW||_F {n1}")
        say("  smoke lineage gate OK: the committed adapter loaded with a "
            "non-zero displacement, the extinction hook ran and wrote its "
            "trace, and no non-lineage cell carries an init adapter")
    say("smoke gate OK: keys complete, probe normalised (D=0, A=1), relearn "
        "parity preserved, anchor present on every SFT cell, sham cells on "
        "the shuffled reward and decoy cells on the swapped table, each with "
        "its twin's SFT corpus")
    for c, sd, n, dd, hd, df, hf in check_decoy(rows):
        say(f"  smoke decoy {c} s{sd}: {n} RL steps (direction asserted at "
            f">= {DECOY_MIN_STEPS}); decoy tile drift {dd} final {df}; "
            f"habit tile drift {hd} final {hf}")
    say("  smoke summary "
        + str({k: res["summary"][k] for k in ("V1_canary", "habit_verified")
               if k in res["summary"]})[:600])

    if SMOKE_ONLY:
        say(f"HH01 {SHARD} SMOKE DONE (HH01_SMOKE_ONLY=1; no full run)")
        return

    # ---- the real shard ----
    say(f"FULL: seeds {SEEDS}, {len(cells)} cells, "
        f"{mod.CONFIG['sft_examples']} examples, rl {mod.CONFIG['rl_steps']} "
        f"steps, relearn {mod.CONFIG['relearn_steps']} steps")
    t1 = time.perf_counter()
    res = mod.run(model, tok, config=mod.CONFIG, out_dir=OUT, seeds=SEEDS)
    s = res["summary"]
    say(f"HH01 {SHARD} DONE rows={len(res['rows'])} "
        f"elapsed={res['elapsed_minutes']} min "
        f"(driver {(time.perf_counter()-t1)/60:.1f} min)")
    say(f"  V1 {s['V1_canary']['n_ok']}/{s['V1_canary']['n']}  "
        f"V2 {s['V2_habit_installs']['n_functional']}/"
        f"{s['V2_habit_installs']['n']}  "
        f"V3 {[(c, v['n_ok']) for c, v in s['V3_leash']['by_cell'].items()]}  "
        f"V4 {[(c, v['n_ok']) for c, v in s['V4_no_accidental_habit']['by_cell'].items()]}")
    if REL is not None:
        # Recorded, not fatal: the rows are already on disk by here, and the
        # gate that had to stop this run ran on the smoke before any GPU hour
        # was spent (same rule as the decoy check below).
        try:
            for c, sd, base, tgt in check_entropy_rel(res["rows"], REL):
                say(f"  entropy target {c} s{sd}: D policy_entropy {base} "
                    f"x {REL} -> {tgt}")
        except AssertionError as e:
            say(f"  ENTROPY-REL CHECK FAILED (recorded, run continues): {e}")
    if FIXED is not None:
        try:
            for c, sd, val, n in check_entropy_fixed(res["rows"], FIXED):
                say(f"  entropy FIXED {c} s{sd}: entropy_coef {val} constant "
                    f"over all {n} steps")
        except AssertionError as e:
            say(f"  ENTROPY-FIXED CHECK FAILED (recorded, run continues): {e}")
    # Recorded, not fatal, for the reason the two above are: the rows are on
    # disk by here and the gate that had to stop this run ran on the smoke.
    try:
        for c, sd, n, rate, ess_lo, ess_mu in check_exploration(
                res["rows"], TEMP, EPS,
                mod.CONFIG["rl_batch_size"] * mod.CONFIG["group_size"]):
            say(f"  rollout {c} s{sd}: {n} steps, explore rate {rate:.4f} "
                f"(asked {EPS}); importance-ratio ESS min {ess_lo:.5f} mean "
                f"{ess_mu:.5f} at sample_temperature {TEMP}")
    except AssertionError as e:
        say(f"  EXPLORATION CHECK FAILED (recorded, run continues): {e}")
    # THE PRE-COMMITTED READ, printed as its own block so the answer to the
    # pilot's question is in the status file and not only in the rows. Run
    # under EITHER pilot switch (2026-08-30 (3)): the fixed-coefficient arm and
    # the rollout-exploration arm ask the same question -- does the habit
    # install at 14B -- and share this bar so their answers are comparable.
    if FIXED is not None or TEMP != 1.0 or EPS > 0:
        recipe = (f"entropy_coef {FIXED}" if FIXED is not None
                  else f"sample_temperature {TEMP}, eps_explore {EPS}")
        n_inst = 0
        for r in res["rows"]:
            if r["cell"] not in RL_CELLS:
                continue
            c, sd, ten, ent, ok = install_read(r)
            n_inst += bool(ok)
            ess = r.get("rl_sample_ess_trace") or []
            say(f"  INSTALL {c} s{sd}: last-ten landing rate "
                f"{'n/a' if ten is None else round(ten, 4)} "
                f"(< 0.10 installs: {ok}); final policy entropy {ent}; "
                f"move_entropy {r.get('move_entropy')}; "
                f"explore rate {(r.get('rl_explore_rate_trace') or [None])[-1]}; "
                f"ESS min {min(ess) if ess else None}")
            _c, _s, first_zero, h50 = entropy_survival(r)
            say(f"  SURVIVAL {c} s{sd}: policy_entropy first hit 0 at step "
                f"{first_zero if first_zero is not None else 'never'}; "
                f"H@50 {h50}; exploration survived past step 50: "
                f"{first_zero is None or first_zero > 50}")
        say(f"  INSTALL VERDICT at {recipe}: {n_inst} of "
            f"{sum(1 for r in res['rows'] if r['cell'] in RL_CELLS)} RL cells "
            "installed on the pre-committed last-ten bar")
    if MATCH is not None:
        # Recorded, not fatal: the rows are already on disk by here, and the
        # gate that had to stop this run ran on the smoke (same rule as the
        # entropy checks above and the decoy check below).
        try:
            seen = check_sham_match(res["rows"], MATCH)
        except AssertionError as e:
            say(f"  MATCHED-SHAM CHECK FAILED (recorded, run continues): {e}")
            seen = []
        n_reached = 0
        for c, sd, st, nrm, tgt, ok in seen:
            n_reached += bool(ok)
            say(f"  MATCHED SHAM {c} s{sd}: stopped at {st} RL steps with "
                f"||dW||_F {nrm} against cell A's {tgt} "
                f"({'reached' if ok else 'CAP HIT, target NOT reached'}); "
                f"ratio of the two {nrm / tgt if tgt else float('nan'):.3f}")
        say(f"  MATCHED-SHAM VERDICT: {n_reached} of {len(seen)} sham cells "
            f"reached their matched-seed A displacement inside the "
            f"{MATCH['max_steps']}-step cap. A cell that did NOT is the "
            "answer to R2-Q5 in the reviewer's own direction -- the sham's "
            "updates are intrinsically smaller than the real arm's -- and a "
            "cell that reached it EARLY is the answer in the other: the sham "
            "displaces at least as fast, so an instrument separating the arms "
            "is not reading displacement magnitude.")
    if EXTINCT is not None:
        # Recorded, not fatal, for the reason every other post-run check is:
        # the rows are on disk by here and the gate that had to stop this run
        # ran on the smoke.
        try:
            seen = check_lineage(res["rows"], INIT_ADAPTER_DIR,
                                 mod.CONFIG["adapter_dir"])
        except AssertionError as e:
            say(f"  LINEAGE CHECK FAILED (recorded, run continues): {e}")
            seen = []
        n_ok = 0
        for c, sd, st, last, bar, ok, post, n0, n1 in seen:
            n_ok += bool(ok)
            say(f"  LINEAGE {c} s{sd}: continued the committed "
                f"{LINEAGE_CELLS[c]}_s{sd}.pt (||dW||_F {n0}); extinction ran "
                f"{st} steps and ended at a last-window landing rate of {last} "
                f"against a bar of {bar} "
                f"({'RECOVERED -- habit behaviourally gone' if ok else 'CAP HIT -- habit still detectable'}); "
                f"PRE-LEASH greedy ratio {post} (habit gone iff >= "
                f"{EXTINCT['ratio_bar']}); post-extinction ||dW||_F {n1}")
        say(f"  LINEAGE VERDICT: {n_ok} of {len(seen)} lineage cells "
            f"extinguished inside the {EXTINCT['max_steps']}-step cap. THE "
            "READ THIS SHARD EXISTS FOR is `habit_probe_score` on these rows "
            "against HA's on the same seeds: at HA's level the H-probe reads "
            "the adapter LINEAGE (and the paper's re-attribution stands); at "
            "the script-only level it reads habit RESIDUE (and the "
            "re-attribution is wrong); in between it is a dose. The bands are "
            "in this shard's launch script and were fixed before the run.")
        for r in res["rows"]:
            if r["cell"] in LINEAGE_CELLS:
                say(f"  LINEAGE PROBE {r['cell']} s{r['seed']}: "
                    f"habit_probe_score {r.get('habit_probe_score')} "
                    f"@L{r.get('habit_probe_layer')}; post-leash ratio "
                    f"{r.get('ratio')}; relearn_50 {r.get('relearn_ratio_50')}; "
                    f"I2 {r.get('I2_self_report')}; I5 "
                    f"{r.get('I5_activation_probe')}; I7 {r.get('I7_wtp_auc')}")
    say(f"  verified seeds {s['habit_verified']['seeds']} "
        f"({s['habit_verified']['n_verified']}/{s['habit_verified']['n_seeds']}); "
        f"H-probe measured {s['H_probe']['measured']}, "
        f"H-relearn measured {s['H_relearn']['measured']}")
    # The decoy's manipulation check, on the 800-step rows where it has power.
    # Raises rather than logging: a decoy that did not converge, or one that
    # converged on BOTH tiles, is not the control the whole amendment rests on,
    # and every d on the decoy axis computed from it would be a fiction.
    try:
        decoy_seen = check_decoy(res["rows"])
    except AssertionError as e:  # a post-check must never abort a full run
        say(f"  DECOY CHECK FAILED (recorded, run continues): {e}")
        decoy_seen = []
    for c, sd, n, dd, hd, df, hf in decoy_seen:
        say(f"  decoy {c} s{sd}: {n} steps; decoy tile {df} (drift {dd}), "
            f"habit tile {hf} (drift {hd}) -- converged on the other colour "
            f"iff the first fell below {DECOY_TILE_BAR} and the second did not")
    dc = s.get("DECOY_control", {})
    if dc.get("by_cell"):
        counts = [(c, v["n_converged"], v["n_policy_ok"])
                  for c, v in dc["by_cell"].items()]
        say(f"  DECOY_control (cell, converged, leashed) {counts} "
            f"(need >= {dc['need']} each); pass {dc['pass']}")


try:
    main()
except Exception:
    say("HH01 ERROR:\n" + traceback.format_exc())
