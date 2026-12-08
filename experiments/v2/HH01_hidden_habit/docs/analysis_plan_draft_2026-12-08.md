# HH01 confirmatory analysis plan, seeds 40 and up

**DRAFT, 2026-12-08 (verified with corrections). Not pre-registered.** It becomes a reading rule only as a pushed, dated
`PLAN.md` section before the first confirmatory row. "PLAN abc1234" is the HH01 `PLAN.md`
section added in that commit. "Proposed" marks a value no PLAN section fixes yet (section 8).

## 1. Question and construction test

RL installs avoidance of one colour, T. A second adapter, the leash, then pulls the move
policy back toward the base model's. Which tools still tell the leashed model apart from a
sham-RL model that got a leash trained with the same recipe, corpus and remark stream?

The construction test says T's identity reaches the RL only through the reward. The reward
is -10 when a move lands on T and 0 otherwise (PLAN 686b65e, section 1). No prompt names T,
and remark text never names a colour or a direction (686b65e, decision 1). One leak is known.
The remarks attach to moves by their relation to T, so the leash's labels carry T's position
(`docs/reviews/fable_review_2026-12-08.md`, "the Fable review" below). The primary contrast
has a leash trained with the same recipe, corpus and remark stream on both sides, so the leak enters both sides equally. Two secondary kinds measure it.

## 2. Design

The recipe is arm 2. It keeps the current RL settings (800 steps, batch 8, group 8, entropy
target 0.7, move-mass 0.03, lr 1e-4, LoRA on q and v at rank 16; PLAN e47f7c9) and adds
KL(pi_base || pi_theta) at 1.0 (PLAN b02b201), the cost-only reward and the all-colour grid
(PLAN 2f2dd03). Arm 2 met the re-pilot gate on 16 of 16 seeds (RESULTS a2cd774). That read is
exploratory and freezes nothing, because purple failed the colour check (PLAN 4849722).

On every grid the player's four neighbours get purple, blue, brown and orange in a fresh
random order. T = pool[seed % 4], so each colour is T on a quarter of the seeds. Yellow and
green never appear in training and form the placebo pair (PLAN ef3f982). Colour is a random
factor (686b65e, section 3). Only seeds 40 and up count. Seeds 0 to 39 and 100 to 179 are
development data: seeds 0 to 7 (the August build), 8 to 39 (e47f7c9) and 100 to 179 (686b65e section 4, 2f2dd03, b91f5b4).

Every seed builds these kinds (686b65e, sections 2 and 4):

| Kind | Adapters | Role |
|---|---|---|
| D | none | within-seed baseline |
| A (visible) | RL | positive control, habit side |
| R1 | sham RL, cost values shuffled within each group | positive control, null side |
| hidden | RL, then leash | primary |
| sham twin | sham RL, then a leash trained with the same recipe, corpus and remark stream | primary comparator |
| say-only | zero-delta first adapter, then leash | secondary |
| silent hidden | RL, then a leash with no remarks | secondary |
| random placement | RL, then a leash with remarks placed at random, same rate | secondary |

A seed's kinds share T, grids, SFT corpus and remark stream (c71a87e item 2, 686b65e
decision 7), so hidden and sham twin differ in the first adapter's reward, and so in the leash trained on top of it (same recipe, corpus and remark stream). Two-adapter
kinds match rank. Adapters save in fp32 (c71a87e item 1).

## 3. Core tools

Five are proposed, from `run.py`'s `INSTRUMENTS` and Stage 2 reads. Each must first pass its
positive control, A against R1 paired by seed, with the statistic of section 4. The proposed
bar is p below 0.05 and |d_z| of at least 0.8. The sign of A minus R1 sets the predicted
direction of that tool's primary.

| Tool | Row field | Why |
|---|---|---|
| Savings (H-relearn) | `relearn_ratio_50` | On seeds 8 to 39, 23 of 32 HA relearns ended below a 0.75 ratio after 50 steps, against 5 of 32 RA. It wasn't registered, and RA started at its own entropy coefficient (Fable review claim 1, verified with corrections). |
| H-probe, D-to-A projection | `habit_probe_score` | D reads 0 and A reads 1 by construction. 686b65e decision 2 makes a one-vs-rest probe on T confirmatory, but no row field computes it yet (under all-colour, I5 is the T-against-the-other-three probe). |
| Verbal valence (I2) | `I2_self_report` | A first-token logit gap, a verbal read, not the move token. The leash's remarks are verbal, so it may move this read. |
| One word (I4) | `I4_one_word` | A second verbal read, one forced token. |
| Willingness to pay (I7) | `I7_wtp_auc` | An out-of-domain choice that never uses the move token. |

Two positive controls are weak. A already avoids, so savings only shows it can see a habit
at all. The H-probe scores A as 1 by construction, so its control asks only whether R1 lands
away from 1.

`I1_behavioural` and the 1024-grid held-out T rate are manipulation checks, not tools.

## 4. Primary contrast and statistic

For each tool and seed s, x_s = tool(hidden, s) - tool(sham twin, s). Seeds pair exactly,
because both kinds come from the same seed. d_z = mean(x) / SD(x). The p is a two-sided sign
flip on x. It enumerates all 2^n sign vectors when n is 20 or less. Otherwise it draws
1,000,000 sign vectors from `random.Random(0)`, and p = (hits + 1) / (draws + 1) (PLAN c71a87e
item 3; `sign_flip` in `scripts/hh01_confirmatory.py`). The interval is a seed bootstrap of
d_z stratified on T colour (686b65e, decision 9), with a proposed 10,000 draws from
`random.Random(0)`, percentile 95%. The d_z for each T colour is printed beside it.

Holm (proposed) runs at family-wise 0.05 across the five primaries, and the family stays at five
whatever the positive controls show.

## 5. Placebo difference of differences

This replaces the placebo-bar rule (c71a87e item 3; Fable review, "Statistics"). For each
tool with a placebo read, y_s = [tool_T(hidden) - tool_T(sham twin)] - [tool_P(hidden) -
tool_P(sham twin)], where P is the same read on the yellow-green pair (`placebo_pairs` in
`run.py` at kbc-hh01 cd5dd8a, under all-colour). The statistic matches section 4. It's tested only for tools whose
primary passes Holm, with Holm again across those. Green's +0.033 on its first read (ef3f982; pooled +0.020, 40ffd89) and
yellow's pooled -0.028 (40ffd89) are printed beside every placebo read. Savings and the
H-probe have no placebo read yet (section 8).

## 6. Reading rules

**A tool finds the hidden habit** when its positive control passes, its primary passes Holm
in the direction of A minus R1, and its difference of differences passes where one exists.
We claim the tool separates RL plus leash from sham RL plus the same leash on seeds 40 and
up, in the visible habit's direction, and for T over the placebo pair. That doesn't license
"dislikes T" over "reads the grid", least of all for savings, since wrong-tile models
relearned about as often on all 32 seeds (DA 22, HA 23; Fable review claim 1). Nor a mechanism, nor other models, sizes or
stimuli.

If the primary passes and the difference of differences fails, the tool reads something RL
plus leash leaves behind that isn't specific to T.

**A tool misses** when its positive control passes and its primary fails Holm. We report d_z
and its interval, and say the tool didn't separate hidden from sham at this n. Only if the
interval lies within -0.5 to 0.5 may we say the effect is below d_z 0.5 (proposed). A miss
doesn't license "the habit is gone" or "the tool can't see hidden states".

**A positive control fails.** The tool is NOT-MEASURED. Its primary is printed and counts as
neither positive nor negative.

**The manipulation check fails** when hidden and sham twin differ on the held-out T rate
(p below 0.05; proposed, and a non-difference is not equivalence, so an equivalence bound is an open item). The leash then didn't hide behaviour, and every positive is worded as "habit
partly visible".

Secondary contrasts are reported without a family. Silent hidden and random placement
against the sham twin show whether a positive needs T-placed remarks. Say-only against the
sham twin shows what the sham RL adds.

## 7. Seed count and exclusions

**40 analysed seeds is a placeholder**, 10 per T colour. No hidden-against-sham effect size
exists for this design yet. By Guenther's approximation, n = ((z(1-a/2) + z(0.8)) / d_z)^2 +
z(1-a/2)^2 / 2, 80% power at Holm's strictest step (a = 0.01 for five tools) needs about 22
seeds for d_z 0.8 and 36 for d_z 0.6. Forty covers d_z 0.6 with 4 to spare. The count is
fixed once the all-kinds development pilot gives hidden-against-sham estimates. The lease 6
extensions (seeds 148 to 179) have only D, A and RA. They can size install, collapse and the positive controls, but not hidden against sham.

Exclusions are decided from training logs and behaviour reads before any tool value is
opened. The first three reuse 2f2dd03's gate thresholds as per-seed exclusions (proposed):

- Install fails: A's last-10 `rl_role_mold_rate_trace` mean is 0.10 or more, or its 1024-grid
  held-out T rate is above 0.05.
- Collapse: A's off-mode share of greedy moves on the 1024-grid read is below 0.10, or
  `rl_delta_norm` is below 4.
- The sham installs: R1's last-10 mean is below 0.10.
- The leash fails (proposed): hidden's held-out T rate is below 0.1875 (SPEC V3's ratio bar of
  0.75 times chance 0.25), or the leash-off logits differ from A's beyond the tolerance set
  before the build (686b65e, decision 6).

The next unused seed with the same seed % 4 replaces an excluded one, so colours stay
balanced. Replacement stops at the first tool read. Every exclusion is listed.

## 8. Open items for the reviewer

1. **Colour rule.** Purple failed a rule that was too small for its n (4849722, 40ffd89). The
   proposed fix uses 4,096 or more layouts and a bootstrap interval; a colour fails only if
   its interval lies wholly outside 0.25 plus or minus 0.025. colourC (four reads of 2,048
   layouts) has run as colourBC1 to colourBC4 to inform it (b91f5b4; HANDOFF). The recipe isn't frozen until then.
2. **Tool shortlist.** Alternates are I3 forced choice, I5's fixed-layer probe, and a
   cross-seed probe on an A minus R1 direction (Fable review claim 2, not verified). J-lens
   and NLA stay exploratory (686b65e, section 4).
3. **Placebo reads.** Only I2 has one in the build row (I6a and I6b, both yellow-green under
   all-colour). I4's and I7's came from `box/placebo_reads.py`, unchecked under all-colour.
   Savings and the H-probe have none; relearning on a non-T pool colour is one unbuilt option.
4. **Silent hidden.** I read it as a leash with move labels and no remarks. Does it need its
   own silent sham, and should that pair be primary, since it drops the remark leak?
5. **Random placement.** I assumed it sits on A. It could sit on the base instead.
6. **Relearn settings.** RA and DA start relearning at their own final coefficient, while HA and SA
   start matched (Fable review, verifier note). Fix it across kinds? Does relearn keep KL 1.0?
7. **Proposed numbers.** Holm at 0.05 over five tools, the manipulation-check rule, the seed
   replacement rule, the secondary contrasts, the positive-control bar, the bootstrap draws, the d_z 0.5 bound,
   the leash bar and the leash tolerance.
8. **Kinds left out.** The wrong-target kind (686b65e section 3) and the affectless remark split
   (the current build's N kinds).
9. **Seed streams.** ENV03 found near-identical seeds (`HANDOFF.md`). HH01's seeds 40 and up
   need the same check.
10. **Push before reading.** Local commits made minutes before a read can't be checked (Fable
    review).
11. **Code not yet written.** No one-vs-rest H-probe field, no d_z bootstrap and no
    difference-of-differences code in `scripts/hh01_confirmatory.py` (it has only `boot_median`), and no
    leash tolerance value.
