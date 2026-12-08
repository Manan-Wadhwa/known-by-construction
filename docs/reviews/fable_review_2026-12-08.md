# Fable 5.2 (high) consult on HH01, 2026-12-08

Read-only consult that india requested, at the user's direction. The report
is saved verbatim below. Numbers marked "my read" are the reviewer's own
exploratory reads, which were not registered and not verified when saved;
they go to the results-verifier before anyone quotes them. The reviewer's
script for finding 2 is `docs/reviews/fable_xpos_2026-12-08.py`.

---

The core idea is sound, but the next round rests on two things nobody has checked. I found one unread positive result and one broken test in the data you already hold.

- The held-out savings test already separates hidden from sham, and it's unreported.
- The cross-seed probe test can't detect even the visible habit.
- "Known by construction" covers the recipe, not the state after hiding.
- Cut the big tool scoreboard, and fix the recipe and the statistic first.
- Don't lock in "negative result" yet, because the current nulls are underpowered.

## Two findings from existing data

1. The spec's own relearn test ran on all 32 held-out seeds and nobody read it. The scorer printed it in `experiments/v2/HH01_hidden_habit/rescore/construction_checks_new_seeds_2026-12-05.txt` lines 210 to 267. Counts below a ratio of 0.75 after 50 steps: HA 23 and HN 18 of 32, RA 5, RN 7, SA 3, SN 9, DA 22, DN 24, D 1. On the 14 installed seeds (my read from the `new_c*` rows): HA 14 of 14, RA 1, SA 2, DA 8. The paper says relearning ran on development seeds only (`kbc-icml/paper/icml/sections/appendix.tex:161`), which is wrong for this version.
   - This is the only evidence that anything survives the leash, and it's the one tool that tells hidden from sham RL.
   - Wrong-tile relearns as fast, so what survives looks like an unsigned skill (reading the grid), not a signed dislike of T.
   - Caveats: each kind relearns at its own entropy coefficient, and the scorer flags many relearn collapses. The fixed-coefficient version exists only on seeds 0 to 7.

2. The cross-seed probe test has no positive control, and my check says it would fail one. I rebuilt it from the saved means (`results/4B/crossed_b1`, `crossed_b2`).
   - With the pooled A minus D direction from other same-parity seeds, the visible model A isn't separated from the sham's stage one R1 at any of 7 layers (paired d_z from -0.24 to +0.04). That direction is mostly generic RL drift (RA minus SA d_z about +2 to +2.9).
   - So SEED-SPECIFIC says nothing about lineage against habit. The test was also diluted by the 18 non-installed source seeds.
   - With installed seeds only and an A minus R1 direction, layers 25 to 35 separate A from R1 (d_z +1.2 to +1.4, 12 or 13 of 14). Hidden minus random then leans positive (d_z +0.4 to +0.6, 8 to 10 of 14).
   - I tried 4 variants across 7 layers at n = 14 with no correction, and my normalisation differs from the registered score. Treat it as a lead for the next design, not a result.

## Does "known by construction" hold?

Only for the recipe. I see three gaps.

- Install is verified, not constructed, and the label is knife-edge. Seeds 13 and 33 avoid on held-out grids (ratio 0.36, 0.24) but count as not installed. Seeds 23 and 28 count as installed with ratios 0.80 and 0.68 (my read). Use the held-out-grid ratio as a graded dose, with far more evaluation grids. The untouched model's own ratio runs from 0.69 to 1.32, and 3 of 32 fall below the 0.75 leash bar.
- The state after the leash is unknown by construction. The leash works on behaviour (HA and RA ratios 0.98 and 0.97, my read), but the paper's "still in the weights" (`sections/intro.tex`) is asserted. Only the savings column supports it. The leash is close to an unlearning step, so the unlearning and relearning literature is the natural home.
- The content isn't pinned to avoidance. The reward also pays +20 on the other tile, so "dislikes T", "likes R" and "can read the grid" are mixed. A cost-only arm would separate them. I'm unsure how much this matters.

Also, say-only is a treatment, not a null. Its remarks sit next to T, so supervised labels carry T's identity in every kind. That breaks the spirit of rule 2.

## Statistics

- The placebo-bar rule compares two point estimates with no uncertainty. In the hidden-versus-control columns the bars are noise-sized (0.086 to 0.524 in `rescore/confirmatory_2026-12-05.txt`), so "clears its bar" is close to arbitrary there. Replace it with a per-seed difference of differences, target pair minus placebo pair, tested paired.
- The nulls are underpowered, not negative. Self-report hidden versus random is -0.42 on 32 seeds and -0.83 on installed seeds. One-word hidden versus random is d +0.70 with raw p 0.004. A better install rate could turn these positive, so write the reading rule for both outcomes.
- One glyph pair is one stimulus. A single prior-neutral pair is weak because the model's preferred symbol differs by instrument. Sample several pairs, use both assignments, and treat the pair as a random factor.
- Make one primary contrast per tool, hidden against its sham twin within seed. Then the family size is the number of tools.
- Every tool needs a positive control first, visible A against R1. Without it a miss means "not sensitive here".

## The RL recipe

The entropy controller is saturated at 4B. A's coefficient ends at or near its 1.0 ceiling on 18 of 32 runs, including all 7 collapsed ones (my read; the scorer flags RL_ENTROPY_PINNED at line 208 of the construction checks). SPEC amendment 5 says the coefficient never leaves about 0.01 at 4B, and the paper says the bonus "limits collapse". Both are wrong on these seeds.

Why: an entropy bonus has almost no gradient once the softmax is one-hot, so no coefficient can undo a collapse. Rewards of -10 and +20 are unscaled, so the bonus is small beside them.

Cheap arms to pilot before all-layer LoRA:
- epsilon 0.10 exploration, which gave 7 of 8 installs at 14B (RESULTS.md, 2026-12-08 section);
- a KL from the untouched policy to the trained one, KL(base || policy), whose gradient doesn't vanish at collapse;
- `reward_scale` at 0.1;
- an entropy bonus on the batch-average move distribution, which targets "always the same word".

Change one thing at a time. Set the gate in advance, for example 7 of 8 installs on held-out grids, zero collapses and zero sham installs.

## Your 20 concerns

- Agree and raise: 7, 8, 11, 13, 16, 19. Push now. Local commits written minutes before a read are not a checkable pre-registration.
- Reword 8: the lineage-free test is the cross-seed design, done properly. The mirror test shows that the own-ancestor probe detects any ancestor.
- 9 and 10 are fair readings. Keep them.
- Lower 14. The paired test is valid, and the limit is generality across two frames.
- Lower 12 once saves are fp32.
- 1 goes last and small. Trained-dictionary tools (SAEs, crosscoders, natural language autoencoders) on a 4B Qwen test your dictionary as much as the model. Prefer tools that need no training: savings, a cross-seed probe, steering along that probe to bring the avoidance back, and one weight-space read.
- 2: silent hidden is the most valuable new kind. Random placement fixes 5 and the rule 2 problem. Wrong placement is optional.
- 3: agreed. Rename "self-report" to a verbal valence read, because it's a first-token logit gap.
- 4: low priority.
- 17 and 18: the draft reads like a caveat log. Three reviewers likely scored that.
- Missing from the list: the unread savings column, positive controls, the bar rule, the single stimulus pair, the mixed reward, the saturated controller, and the fact that seeds 8 to 39 are now development data.

## Order for six weeks

1. This week. Verify the savings column and a positive-controlled cross-seed read on existing data. Run the recipe pilot on fresh seeds. Push the repo.
2. By about 12-18. Freeze one analysis plan of two pages and push it before any build. Seeds 40 and up are the only held-out set.
3. Build: A, R1 and D1 stage ones; silent hidden, sham and wrong-tile; one remark version with random placement; several glyph pairs; fp32 saves; one label stream.
4. One confirmatory read with 4 to 6 tools, then write. Abstract 01-14.
5. If the pilot misses its gate by 12-18, write up the current data around savings and the control ladder.

On framing, I'd pitch "which tools survive a sham and a wrong-target control", which holds whether the next read is positive or negative. Lead with the audit and hidden-behaviour literature, and keep welfare as one use. I think ICML main-track odds are low on the current evidence. I'm unsure how far a clean rebuild moves them.

One design option I'm unsure about: train the leash as a second adapter with A's adapter frozen. Removing the mask then restores A exactly, so "still in the weights" becomes checkable.

---

## Results-verifier on the three exploratory reads (2026-12-08)

- Claim 1, held-out relearn savings: VERIFIED WITH CORRECTIONS. Every count
  matches construction_checks_new_seeds_2026-12-05.txt lines 211 to 267. It
  was not pre-registered. HA vs SA starts from a matched entropy coefficient;
  HA vs RA does not (RA and DA start from their own final coefficient). The
  scorer flags 16 of HA's and 22 of RA's relearns as collapsed; with those
  dropped, HA is still ahead (about 14 against RA 1 and SA 2, approximate).
  Cut "the only evidence" and "the one tool": the H-probe also separates HA
  (+0.825) from RA (+0.325). The paper's appendix.tex lines 161 and 170 are
  wrong for the adaptive relearn.
- Claim 2, the cross-seed positive control: NOT VERIFIED. "No positive
  control" holds. "Would fail one" is unreproduced: the script's output
  isn't saved, and it differs from the registered test (fixed layers 5 to
  35, directions averaged and unit-normed, crossed D subtracted from xseed
  kinds). The ee9d87c verdict stands as registered.
- Claim 3, controller saturation: VERIFIED WITH CORRECTIONS. A's final
  coefficient is exactly 1.0 on 12 of 32, 0.97 or more on 18, and 0.95 or
  more on 20. The registered RL_ENTROPY_PINNED flag says 9 of 32. It reached
  1.0 at some step on 30 of 32. All 7 collapsed runs end at 1.0. SPEC
  amendment 5's "never leaves ~0.01" is contradicted on seeds 8 to 39. The
  held-out relearn started near 1.0, and the seeds 0 to 7 relearn at 0.01,
  so the two relearn columns aren't comparable. setup.tex "limits collapse"
  is untested; use "is meant to limit collapse".
