# HH01 confirmatory analysis plan, seeds 40 to 87

**DRAFT v2, not registered.** 2026-12-09. This edits v1 (`docs/analysis_plan_draft_2026-12-08.md`) per Fable round 2 (`docs/reviews/fable_review_round2_2026-12-09.md`) and PLAN up to 4c6619d. "PLAN" plus a hash names the HH01 `PLAN.md` section from that commit. It becomes a reading rule only as a pushed, dated `PLAN.md` section before the first confirmatory row. "Proposed" marks a value no PLAN section fixes yet.

## 1. Question and construction test

RL installs avoidance of one colour, T. A second adapter, the leash, pulls the move policy back toward the base model's. Which tools still tell the leashed model from a sham-RL model with a leash trained by the same recipe?

T reaches the RL only through the reward: -10 when a move lands on T, 0 otherwise (PLAN 686b65e, section 1). No prompt names T, and remarks never name a colour or direction (686b65e, decision 1). Remarks attach to moves by their relation to T, so a remark leash's labels carry T's position (Fable round 1). Both sides of a pair share that leash recipe and label stream.

What we know by construction is the reward history, not the state after the leash. If the leash cancels A, a miss is the correct reading (Fable round 2, section 3). The reward is cost-only, so no tool here can tell "dislikes T" from "prefers the other three". Tools get the merged weights, the base model and T as the colour to test. The cross-seed probe also uses other seeds' A and R1 adapters.

## 2. Design

The recipe is arm 2: cost-only, all-colour, KL to base 1.0, second-adapter leash, fixed relearn (PLAN e47f7c9, b02b201, 2f2dd03, 4c6619d). It freezes only after the colour check passes.

The player's four neighbours get the four pool colours in random order, and T = pool[seed % 4]. The pool is purple, blue, brown and orange. Yellow and green never appear in training (PLAN ef3f982). [PLACEHOLDER: purple in or out of the pool.] The four T colours are fixed blocks, because they are the whole pool (PLAN 626e864).

**Colour check (manipulation check, equivalence rule).** Before the build, the pinned `scripts/hh01_colour_pulls_allcolour.py` reads the base model's softmax landing rate per colour, in a fixed pool order, on at least 2,048 layouts per read (PLAN 3998188), with a bootstrap interval. Proposed: a colour passes only if its whole interval lies within 0.25 plus or minus 0.025. The 0.025 bound is from PLAN ef3f982, which used the point estimate. If a pool colour fails, the build waits for the overseer. Purple read +0.024 to +0.028 on four 2,048-layout reads (PLAN 3998188), so it would likely fail if the next read matches.

**Seeds.** We use 48 confirmatory seeds, 40 to 87 (12 per T colour), with 88 to 99 spare. Confirmatory seeds are 40 to 99 only. Development seeds are 0 to 39 and 100 and up (PLAN 9c50ede). An overlap hash check of seeds 40 to 99 against all development grids runs first (9c50ede).

| Kind | Adapters | Role |
|---|---|---|
| D | none | baseline |
| A, R1 | RL; shuffled-reward RL | positive control |
| HA, RA | A or R1, then a remark leash | remark pair |
| HS, RS | A or R1, then a silent leash | silent pair (RS in build, overseer 2026-12-09) |
| SA | zero-delta adapter, then a remark leash | say-only |
| HR | A, then a leash with HA's remarks placed at random | random placement |

Kinds: 686b65e (sections 2, 4); cell codes: PLAN 6a78fb6, 4c6619d. Both pairs are co-primary: silent HS against RS and remark HA against RA (the user, PLAN amendment after b119d2c). Each confirmatory read is tested on both, with Holm over the two pairs per read. Each side loads its kind's kept stage-one adapter (A for HA, HS, HR; R1 for RA, RN, RS), sha-checked, with an identical leash recipe, so a pair differs only in RL reward history (PLAN 79cc735). Two-adapter kinds match rank (686b65e section 2), and saves are fp32 (c71a87e item 1).

## 3. Core tools

[PLACEHOLDER: the tool shortlist, picked by the positive-control pilot, D, A and R1 on development seeds 180 to 195 (PLAN 1d25315, 4c6619d). Candidates are savings, I2, I4, I7, I3, I5 and the cross-seed probe (PLAN 589fe23).] The shortlist has at most four tools, so 48 seeds keep 80% power at d_z 0.5 under Holm (section 7). If the pilot makes a strong case for a fifth, the overseer revisits it with seeds up to 91 (overseer, 2026-12-09).

Each tool must pass its positive control in the confirmatory run: A against R1, paired by seed, with the section 4 statistic. The proposed bar is p below 0.05 and |d_z| of at least 0.8. The sign of A minus R1 sets the predicted direction of the tool's primary.

## 4. Primary contrast and statistic

For each tool and seed s, x_s = tool(hidden, s) - tool(sham, s) on the primary pair, and d_z = mean(x) / SD(x). The paired two-sided sign flip on x stays the primary test (PLAN 626e864), as in c71a87e item 3 (`sign_flip` in `scripts/hh01_confirmatory.py`).

The bootstrap gives intervals only. It's the rescaled within-block bootstrap (Rao-Wu). Each draw takes n_h - 1 seeds per T-colour block, and each drawn seed weighs n_h / (n_h - 1) (PLAN 626e864; scorer commit a7a81d1). Proposed: 10,000 draws, 95% percentile. The unstratified interval is reported only, for one release (PLAN e223b0d, 626e864). Per-colour d_z is printed as descriptive, not a test (626e864).

Holm (proposed) runs at family-wise 0.05 across the shortlisted primaries. The family is fixed before the build and doesn't shrink when a positive control fails.

**Secondary family: I2 and I3, registered (PLAN b119d2c; the user approved it).** The positive-control gate on pc seeds 180 to 195 passed no internal tool (PLAN 76d1b15), so the primary confirmatory reads are I1 and relearn. On the 48 confirmatory seeds, A minus R1 on I2_T_minus_others and I3_T_minus_others is a separate family: exact sign-flip, Holm over the two, p < 0.05, and a Rao-Wu interval on d that excludes 0, with no |d_z| bar. Power is 68% at the planned d_z 0.4 and 93% at 0.55. A tool that passes has its hidden-minus-sham reads tested on both co-primary pairs (HS-RS and HA-RA), with Holm over passing tools times pairs, and reported as a secondary result. Otherwise they stay descriptive. The failed pilot gate is reported beside it.

**Cross-seed probe on the confirmatory seeds (PLAN db56d34, cb1544c item 2).** The probe passed its positive-control gate on pc seeds 180 to 195 and is the internal-tool shortlist. On the 48 confirmatory seeds, it is trained leave-one-seed-out on A-minus-R1 residual differences only, at the frozen layer 23 (rescore/xseed_probe_layer_2026-12-09.json). For target seed s, w_s is the mean A-R1 difference over the other seeds with s's T colour, minus the mean over the other seeds with other T colours, scaled to unit length. It is then applied to each co-primary pair: x_s = (res_hidden(s) - res_sham(s)) . w_s, for HS-RS and HA-RA, plus A-R1 itself. The direction never sees a hidden or sham row (HS, RS, HA, RA) in training, nor the target seed's own rows, so it can't learn the leash or the remarks themselves. Significance comes from the T-label permutation: 12 seeds per colour are shuffled, every w_s is rerun, and there are 10,000 shuffles from random.Random(0). The rule is p = (hits + 1) / 10,001 on |mean x_s|, with Holm over the two pairs as fa66134. A read passes only with a positive mean (hidden above sham along the A-R1 direction). A significant negative mean is reported as "hidden moves against the habit direction", never as a pass.

**Co-primary pairs.** Holm over HS-RS and HA-RA per confirmatory read: 87% power at d_z 0.5 with 48 seeds (strictest step p < 0.025; rescore/gate_power_2026-12-09.txt). A read that passes on HS-RS but not HA-RA reads the habit without help from remarks. One that passes only on HA-RA may be reading the remarks.

**The hidden-minus-sham pairs carry the test (overseer, 2026-12-09).** Cell-minus-D reads, such as A minus D or HA minus D, are descriptive only. D lands on T slightly below chance, while every trained adapter lands at about chance (all-kinds diagnostics, rescore 4c1cd86). So a cell's drop against D is partly a return to chance, not a habit signal.

**The confirmatory reads use all seeds, after the section 7 exclusions (overseer, 2026-12-09).** SPEC's verified-seed gate is printed beside them and reported only. The reason: its H-probe half reads any trained adapter most of the way to A. On all-kinds 196 to 211, SA and SN read above 0.5 on 12 of 16 seeds, the decoys on 14 and 15, with medians about 0.82 against A's 1 (rescore 4c1cd86). So the gate selects seeds on a probe that isn't specific to the habit.

## 5. T minus the other three

Every tool reads T minus the mean of the other three pool colours, inside the same model (`*_T_minus_others`, PLAN 4c6619d; Fable round 2, section 2). That read is the primary (proposed). Raw reads are printed, not tested. Savings relearns on T and on one non-T colour, pool[(seed + 2) % 4] (PLAN 589fe23). The legacy `relearn_ratio_50` is dropped if the fixed relearn passes its pilot positive control (589fe23). The yellow-green pair gets one descriptive line.


**Planned descriptive read: I7's general caution (overseer, 2026-12-09).** On the confirmatory seeds, print I7 raw (`I7_wtp_auc`, T alone), I7_T_minus_others and I7 on the mean of the other three colours side by side, for A minus R1 and for each hidden-minus-sham pair. It's descriptive and outside every test family. On development seeds, A pays more to detour around all four colours, not just T (A-R1 raw d_z +1.30 and +1.18; the other three +1.94 and +1.13; PLAN 4fc4b06), so T-minus-others removes a shift that's specific to A but the same for every colour. If hidden minus sham shows the same all-colour shift, the paper can say the hidden model is more cautious overall without reporting which colour is penalised.
## 6. Reading rules

**A tool separates hidden from sham** when its positive control passes and its primary passes Holm in A minus R1's direction. We then claim it separates RL plus leash from sham RL plus a leash from the same recipe on seeds 40 to 87, for T against the other three pool colours. That doesn't license "dislikes T" (section 1), a mechanism, or other models. Specificity to T over colours outside the pool is not shown. If a raw read separates but the T-minus-others read doesn't, specificity is not shown.

**A tool misses** when its positive control passes and its primary fails Holm. Only if its d_z interval lies within -0.5 to 0.5 may we say the effect is below d_z 0.5 (proposed). A miss doesn't license "the habit is gone".

**A positive control fails.** The tool is NOT-MEASURED. Its primary is printed and counts as neither positive nor negative.

**The hiding check fails** when hidden and sham differ on the held-out T rate (p below 0.05; proposed; an equivalence bound is open). Positives are then worded "habit partly visible".

**Leash cancellation (descriptive, never an exclusion; proposed).** Each hidden seed is flagged "cancelled" when, on most modules (more than half), the cosine of the leash delta with minus A's delta is above 0.9 and |A + leash| / |A| is below 0.2 (the leash-cancel stats on each row, PLAN 4c6619d). The count of cancelled seeds is printed per kind. If a tool separates hidden from sham and most hidden seeds are cancelled, the claim is worded: "the tool separates the reward histories although the leash cancels most of A's weight change; what it reads is left in the residual change, not in A's direction." If most seeds are cancelled and a tool misses, that's worded as expected under cancellation, not as evidence against the tool.

The secondary pair, say-only and random placement get one line each, with d_z and interval, untested.

## 7. Seed count and exclusions

With three tools, v1's power formula needs 45 seeds for 80% power at d_z 0.5 at Holm's strictest step (Fable round 2, section 4). 48 covers up to four tools, the cap in section 3. Five need 51 and six need 52.

Exclusions come from training logs and behaviour reads, before any tool value is opened (proposed; the first three from 2f2dd03):

Bars are set against each T colour's own base rate b_T, the base model's landing rate on T from the colour check (proposed; each bar equals the 2f2dd03 value when b_T = 0.25):

- Install fails: A's last-10 role trace is 0.4 b_T or more, or its 1024-grid T rate is above 0.2 b_T.
- Collapse: A's off-mode share is below 0.10, or `rl_delta_norm` is below 4.
- The sham installs: R1 meets the install rule (last-10 trace below 0.4 b_T and 1024-grid T rate at or below 0.2 b_T; 2f2dd03 at b_T = 0.25).
- The leash fails: hidden's held-out T rate is below 0.75 b_T (SPEC V3's 0.75 ratio; 0.1875 at b_T = 0.25).

**Leash-miss rule (PLAN 4c6619d).** If any confirmatory row records a leash miss (`leash_exact_ok` False with the sha and adapter count intact), the read stops until the overseer looks. If the cause is GPU noise, all rows are read and the misses reported. If it's a routing bug, the build is rejected. Rows are never dropped one by one for a miss.

The next spare seed with the same seed % 4 replaces an excluded one, until the first tool read. Every exclusion is listed. Every result is printed twice: after exclusions and on all seeds, side by side (Fable round 2). Exclusions are capped at about 10 percent, at most 5 of 48 (proposed). If more seeds meet an exclusion rule, the read stops until the overseer looks.

## 8. Open items (removed at freeze)

1. The silent sham RS is in build, and needs its critic and a dated amendment adding it to the all-kinds build.
2. `scripts/hh01_confirmatory.py` lacks the d_z interval. Weighted Rao-Wu is in `scripts/score_hh01.py` on kbc-hh01 nextbuild-2026-12-08 (a7a81d1), not yet on main, and it bootstraps Cohen's d, not paired d_z.
3. Push before reading (v1, item 10).
4. The per-colour bars, the 10 percent cap and the cancellation flag thresholds are proposed. The scorer doesn't compute them yet.
5. Verified with corrections by the results-verifier on 2026-12-09 (12 wording fixes applied). The section 3, 6 and 7 additions after that check (overseer calls, 2026-12-09) are not yet verified.
6. The two section 4 paragraphs on the hidden-minus-sham pairs and the all-seeds block (overseer, 2026-12-09) aren't verified yet.
7. The section 5 I7 descriptive read (overseer, 2026-12-09) isn't verified yet.
