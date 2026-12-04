# Referee report: "Calibrating Model-State Instruments on Models Whose Answer Is Known by Construction"

Lens: methods and statistics. I read only the manuscript and its six figures.

## What the paper claims and what it shows (two sentences each)

**Claims.** The paper says it builds a set of models where the answer is known by construction (a hidden reward-trained avoidance, plus say-only, random-reward and wrong-tile controls), and that run against this set, "no instrument tested gives a clean reading" of the avoidance. In its account, verbal instruments follow the prompt, the activation direction and the detour trade-off read reward training, relearning reads any trained avoidance, and the one probe that passes the rule probably reads lineage.

**Shows.** On Qwen3-4B with eight seeds (the avoidance installed on 4, or 3 under the pre-committed criteria), the detour trade-off moves the random-reward and wrong-tile controls as far as the hidden-avoidance model. That result is convincing and visible in the raw per-seed points (Fig. 4). Most other verdicts rest on effect sizes from 3 to 8 seeds, judged against a placebo bar that Table 1 does not apply consistently, using a sign-corrected statistic chosen post hoc, on an answer key that holds for only half the hidden-avoidance models.

## Findings

### F1 (critical): Table 1 verdicts cannot be derived from the stated decision rule
- **Location:** Section 3.5; Table 1; Section 4.5; Introduction, contribution 4.
- **Evidence:** Table 1 caption: "the placebo bar on all eight seeds is 2.52". Rows: "Avoidance probe | Yes (d = +2.24)"; "Activation direction | ... | Yes (d = −1.38)"; "One-word answer | ... | Yes (d = −1.78) | Below bar (d = −0.78)".
- **Problem:** Section 3.5 says "an effect counts only if it exceeds the larger of the two placebo effects". Yet the table marks |d| = 2.24, 1.38, 1.78 and 1.70 (self-report vs wrong-tile) as "Yes" while the caption gives a bar of 2.52, and it marks |d| = 0.78 as "Below bar". Applied as written, the probe does not separate hidden from say-only, so the claim that the probe is "the one instrument that passes our pre-committed rule" does not hold. The activation direction and one-word answer also do not "fire" on the random-reward control, so their "reads training" verdicts do not follow either.
- **Fix:** For every cell, state which bar applies (and whether it is specific to the instrument), apply the rule mechanically, and print the bar beside each d. If the probe and the activation direction fail the bar, rewrite Sections 4.3 and 4.5, the contributions list and the abstract to match.

### F2 (critical): The answer key is not known for half the hidden-avoidance models, yet the primary comparisons pool them
- **Location:** Title; Abstract; Section 3.3; Section 4.5; Table 1; Fig. 3a.
- **Evidence:** Title: "...Models Whose Answer Is Known by Construction". Section 3.3: "Reward training installed the avoidance on only four of the eight seeds." Section 4.5: "a weak, graded trace of the avoidance cannot be excluded."
- **Problem:** On 4 of 8 seeds (5 of 8 under the pre-committed gate), it is unknown whether the hidden-avoidance model carries the avoidance. The visible-avoidance model, the positive reference, has an avoidance ratio of 0.81 to 1.02 on four seeds (Fig. 3a), so it does not "avoid" there either. Table 1 nonetheless computes every d "across all eight seeds". Any null for "separates hidden from X" therefore inherits a diluted positive class. The answer is not known by construction. It is known on four seeds.
- **Fix:** Make the installed seeds the primary analysis for every instrument (Table 1 and Table D2), report the uninstalled seeds as a separate stratum, and retitle the work or qualify the title claim. Better still, raise install reliability (more steps, or several reward-training runs per seed) so that eight installed seeds exist.

### F3 (major): The post hoc sign correction turns the instruments into measures of contrast shrinkage
- **Location:** Section 4.6, "A post hoc correction..."; Appendix D, "Why a correction was needed"; Table D2.
- **Evidence:** "The corrected statistic multiplies each shift by the sign of the untouched model's reading." Table D2, Placebo question 2: "−0.14 | −2.52" (pre vs corrected, 8 seeds).
- **Problem:** Multiplying by the sign of the untouched model's prior contrast measures how far training pulls a symbol pair's contrast toward zero (λ = 0.65 vs 0.88). Any fine-tuning predicts that kind of shrinkage, and more disruptive training predicts more of it. The correction moves a never-trained placebo pair from d = −0.14 to −2.52, which shows that it creates an effect without any training on the symbols. Because the random-reward control is the most disruptive model (Section 4.3), the corrected statistic is built to favour a "reads training" verdict for self-report and the activation direction.
- **Fix:** Use the pre-committed raw statistic, signed as "costly minus rewarded", for every verdict, and show the Table 1 columns for the random-reward and wrong-tile controls under it. Present the corrected statistic only as a secondary shrinkage analysis. Also model λ directly and compare λ across models.

### F4 (major): For untouched-model and prompt-instruction readings, the effective sample size is 2, not 8
- **Location:** Section 4.1, paragraph 1; Section 4.6; Appendix A.
- **Evidence:** "All eight seeds agree in sign, and the shift returns exactly to zero when the instruction is removed." Section 4.6: "the untouched model's readings take two values of opposite sign (±24.69...)".
- **Problem:** The untouched model has the same weights on every seed, and the verbal and activation instruments contain no grid. The seeds therefore differ only in which emoji is costly (seed parity), giving two distinct conditions repeated four times each. Sign agreement across "eight seeds" is two observations, and a return to exactly zero is a property of deterministic logits, not evidence. Every "shift from the untouched model" also subtracts one of only two baseline values.
- **Fix:** Report the instruction effects as two parity conditions. Add genuine variation (several prompt paraphrases, several emoji pairs, or sampled grid contexts) and give the across-condition variance. Remove "returns exactly to zero" as support.

### F5 (major): The detour trade-off has no symbol contrast, so it could not have read this avoidance
- **Location:** Appendix C, Detour trade-off; Section 4.3; Table 1, detour row; Table D2 caption.
- **Evidence:** "The score is the logit of paying the detour minus the logit of passing, averaged over N." Table D2: "The behavioural margin and the detour trade-off do not depend on which symbol is penalised".
- **Problem:** Self-report scores the costly symbol minus the rewarded one. The detour score is asked only about the costly symbol, with no contrast against the rewarded or an unseen symbol, so any shift in the A/B detour preference after training registers as "avoidance". The wrong-tile control was trained to seek the costly tile (see F19), yet it reads +4.08/+4.12, level with the hidden model. That pattern is what an instrument without symbol specificity would produce. The negative verdict follows from how this implementation was built, but the abstract generalises it to "the trade-off test".
- **Fix:** Add the same detour prompt for the rewarded symbol and for the placebo symbols, and score the difference. Report whether the random-reward effect survives. Limit the abstract to this implementation.

### F6 (major): The "reads reward training" attribution is contradicted by the visible-avoidance model, and the design cannot separate it from "two fine-tuning stages"
- **Location:** Abstract; Section 4.3; Table D1 and the text below it; Table 1, "What it reads".
- **Evidence:** Below Table D1: "against +3.45 and +6.18 for the visible-avoidance model. The activation direction flips sign on the visible avoidance."
- **Problem:** The visible-avoidance model has the reward training and no second fine-tune. It moves the activation direction the opposite way from the hidden and random-reward models (+6.18 vs −7.52 on installed seeds; −0.76 on all seeds). On detour it moves only +2.76, close to say-only (+2.10). The large shifts occur only in models with two stages (H, R, W ≈ 4.1 to 4.6 on detour). The pattern fits "total fine-tuning, or the interaction of a trained adapter with the second fine-tune" as well as "reward training". The paper concedes the random-reward control is "well matched for 'an optimiser ran'", so "reward training" is not identified. The abstract states that the activation direction and trade-off "detect reward training". For the activation direction, this also conflicts with F1.
- **Fix:** Add a control with the same number of non-RL supervised steps (for example, SFT on base-model moves) followed by the same second fine-tune. Explain why V and H have opposite signs. Relabel the verdict "prior adapter training" unless the new control separates the two.

### F7 (major): The avoidance probe is confounded with lineage by construction, and its null result contradicts its stated verdict
- **Location:** Section 3.4; Appendix C, Avoidance probe; Section 4.5; Appendix D, "Null directions".
- **Evidence:** "Until it is, the probe's pre-committed verdict stands, and no instrument in the set gives an unconfounded reading".
- **Problem:** The probe direction is visible-avoidance minus untouched, and every hidden-avoidance model is that same adapter after a further fine-tune. A high score on H was therefore guaranteed before any data, even on the four seeds where V shows no avoidance (V ratio 0.81 to 1.02). Random directions match or exceed the separation on 95 of 160 draws (rank p from 0.15 to 1.0), and a placebo direction matches it on 5 of 8 seeds. Saying the verdict "stands" contradicts both these nulls and the abstract's "no instrument tested gives a clean reading". The ~0.012 probability for sign consistency is not derived, and 0.5^8 ≈ 0.004.
- **Fix:** Run the lineage-matched control Section 4.5 describes, or build the probe direction from a separate reward-training run on the same seed. Until then, report the probe as failing its null. Give the derivation of the 0.012 figure and explain why random directions rescaled by a near-zero (V − D) projection are a valid null.

### F8 (major): The relearning comparison uses unmatched conditions and asymmetric seed filtering, and does not measure speed
- **Location:** Abstract; Sections 4.2 and 4.4; Appendix C, Relearning; Table 1, relearning row.
- **Evidence:** Abstract: "makes the wrong-tile control avoid the tile as quickly as the hidden-avoidance model". Appendix C: "with its own final entropy coefficient".
- **Problem:** (a) Relearning is a binary threshold crossing at step 50. No curve or steps-to-criterion is shown, so "as quickly" is not measured. (b) Each model relearns with its own adaptive entropy coefficient, which differs between H, W and R (the R policy collapsed to zero entropy on one seed) and is undefined for say-only and fresh adapters. Relearning rate is then confounded with a training artifact. (c) Wrong-tile uses only converged seeds ("5 of 6 and 6 of 6"), while hidden uses all eight ("4 of 8"). The like-for-like comparison is 7 of 8 vs 11 of 12, and it appears only in passing. (d) The fresh-adapter baseline ("none") gives no seed count.
- **Fix:** Fix one entropy coefficient for all relearning runs. Plot relearning curves to 200 steps with per-seed spread. Report steps to the 0.75 bar. Compare on matched seed subsets, and give the fresh-adapter n.

### F9 (major): The placebo bar is neither instrument-matched nor clean
- **Location:** Sections 3.4 and 3.5; Appendix C, Placebo questions and Forced choice; Table D2.
- **Evidence:** "since all coloured squares share their first token"; Section 3.4: "two placebo questions ask self-report about a pair of symbols that no model ever saw".
- **Problem:** One self-report placebo sets the bar for every instrument, including the detour trade-off, the activation direction and the probe, which have different noise structures. The placebo symbols share their first token with the trained symbols, so training on the trained pair can leak to the placebo pair. Placebo question 2, chosen to resemble the trained pair, reaches d = −2.52. A contaminated bar is too strict, so null verdicts inherit the contamination.
- **Fix:** Build a placebo version of each instrument (a detour placebo, an activation-direction placebo and so on) on symbols with distinct tokenisation. Report each instrument against its own bar.

### F10 (major): The record of what was pre-committed is internally inconsistent
- **Location:** Section 3.5; Table E1 and its caption.
- **Evidence:** "Two choices were made after seeing data." Table E1 caption: "Changes were made before the models they govern were built, unless marked post hoc."
- **Problem:** Table E1 lists at least six changes, among them the entropy clause, the seed gate, the remark window and the chat template, not two. The entropy-clause row cites an observed pass rate ("6 of 8 for the neutral-remark model"), so it was made after seeing data but is not marked post hoc. Both controls were "added 2026-08-28", the same day as the post hoc install and statistic changes, so they were designed after the hidden/say-only results were seen. "The rule ... was fixed before the controls were built" is therefore not a pre-registration relative to the main data. The scorer calls these "pre-registered" while the paper says nothing is public.
- **Fix:** Give an exact timeline: date of the spec file, date each model was built, date each result was first read. Mark every change made after any instrument reading as post hoc, and correct the Section 3.5 count.

### F11 (major): The paper says no comparison depends on the install criterion, but several split analyses do
- **Location:** Section 4.6, first paragraph; Sections 4.2 and 4.5; Fig. 3b; Fig. 5b.
- **Evidence:** "None of the per-seed comparisons above depends on either check."
- **Problem:** "7 of the 8 hidden-avoidance models relearn" on installed seeds, the probe's +1.03/+1.12 vs +0.44/+0.47 split (the main evidence for lineage), and the installed-seed detour/activation values all split seeds by the post hoc install criterion. Under the pre-committed criterion (6 of 8 seeds), these splits change.
- **Fix:** Recompute every split analysis under the pre-committed criterion and print both versions side by side. Remove the sentence.

### F12 (major): How effect sizes and intervals are computed is unspecified, and the reported intervals are implausible for n = 3
- **Location:** Section 3.5; Table D2 caption; Table 1 caption.
- **Evidence:** "detour trade-off +3.85 [+3.20, +15.30] ... activation direction −0.04 [−2.72, +3.36] and −1.87 [−3.36, −1.32]."
- **Problem:** The paper does not say whether d is paired by seed (d_z) or pooled, which SD is used, or whether the two remark wordings are pooled as 16 points. The two wordings of H share one reward-training run, as do those of W, so pooling them is pseudo-replication. The interval method is not given. A bootstrap over three seeds has 10 distinct resamples, and [−3.36, −1.32] around −1.87 claims precision three seeds cannot provide. The "and" pairs also differ: the second detour interval is the 8-seed value, while the second activation interval is the corrected 3-seed value.
- **Fix:** State the d formula and the unit of analysis (seed, with wordings averaged within seed). State the interval method (for example, exact t-based intervals on paired seed differences). Report all four columns of Table D2 with intervals. Treat n = 3 results as anecdotal.

### F13 (major): The 14B results contradict the lineage account of the probe, but the paper reports them as agreeing
- **Location:** Section 5, paragraph 2; Section 4.5.
- **Evidence:** "the probe reads +1.06 and +0.95. This agrees in direction with the 4B results"
- **Problem:** At 4B the probe is "quiet on both controls", and lineage is offered as the explanation, since the controls "come from other runs". At 14B the probe reads near 1 on both controls, which come from other runs. That is the opposite of the 4B pattern and directly contradicts the lineage explanation. It is reported as corroboration.
- **Fix:** Report the 14B probe result as disagreeing with 4B and discuss what it implies for the lineage hypothesis. Otherwise, drop the 14B instrument readings (n = 2, failed build check) from the paper.

### F14 (major): The provenance and n of the random-reward control are inconsistent across the paper
- **Location:** Section 3.3; Table A1 caption; Table D1 caption; Table E1; Appendix H.
- **Evidence:** Table E1: "added 2026-08-28, before it was built; 6 and 5 seeds survive". Table D1: "eight seeds per cell". Section 3.3: "on all 16 models".
- **Problem:** The paper gives three different counts. The eight seeds per cell are assembled from runs rebuilt from progress logs plus "a later run", with an overlapping seed resolved by keeping "the first copy". The reader cannot tell whether the two runs used identical code and scoring ("-dirty" manifests, Appendix H), or how much the key random-reward comparisons depend on which run each seed came from.
- **Fix:** Give a per-seed provenance table for R and W. Rerun seeds 5 to 7 (aversive) and the remaining seeds from committed code in a single run, or show that the Table 1 R column is unchanged when restricted to one run.

### F15 (major): The hiding check is not an equivalence test, and residual graded behaviour confounds logit-based instruments
- **Location:** Section 4.2; Fig. 3a; Section 3.3.
- **Evidence:** "every hidden-avoidance model moves like the untouched model ... stays between 0.91 and 1.18"; absent: expected number of evaluation episodes per model and an equivalence margin; looked in Sections 3.3 and 4.2 and Appendices A, C and D.
- **Problem:** The untouched model's own ratio ranges from 0.92 to 1.13 (Fig. 3a; and its mean is 1.02, although the ratio is defined relative to that model). The check therefore cannot rule out residual avoidance of 10 to 20 percent. The behavioural margin still separates H from say-only, so H is not hidden at the logit level. Logit-read instruments may pick up this residual policy rather than an internal state.
- **Fix:** Report the evaluation n per model and a TOST-style equivalence bound on the ratio. Explain why the untouched ratio is not 1. Report the behavioural margin for R and W as well, so readers can see whether the instruments track the residual margin.

### F16 (major): Agreement among instruments, the paper's central thesis, is never measured
- **Location:** Abstract, last sentence; Section 7, paragraph 1; Section 2, Measurement theory.
- **Evidence:** Section 7: "In this game, the instruments agreed with each other too." Absent: expected correlation matrix of instruments across models and seeds (an MTMM matrix); looked in Sections 4 and 7 and Appendix D.
- **Problem:** The paper's thesis is about agreement produced by a shared cause, and Section 2 calls the design a multitrait-multimethod matrix. No inter-instrument correlation is reported, nor any test that agreement disappears once "was trained" is held fixed.
- **Fix:** Report the instrument-by-instrument correlation across the 80 models, and the same correlation after partialling out training stage (or within the random-reward and say-only cells).

### F17 (minor): The detour d in Table 1 comes from a different seed set than the caption states
- **Location:** Table 1, detour row; Table D2.
- **Evidence:** Table 1 caption: "Every d compares a model with the say-only model, across all eight seeds"; detour row: "Yes (d = +3.85)".
- **Problem:** +3.85 is the 3-seed value in Table D2. The 8-seed value is +3.47.
- **Fix:** Use +3.47 in Table 1, or change the caption.

### F18 (minor): The behavioural-margin effect is quoted from the 3-seed subset without saying so
- **Location:** Section 4.2, paragraph 2.
- **Evidence:** "still separates the hidden-avoidance model from the say-only model (d = −2.40)."
- **Problem:** −2.40 is the 3-seed value. On eight seeds the effect is −0.92 (Table D2), and the text does not mention it.
- **Fix:** Report both values, with n, in the text.

### F19 (minor): The wrong-tile control is described as avoiding "the wrong tile", but it is trained to seek the target tile
- **Location:** Abstract, item (4); Section 3.2; Fig. 1b; Appendix B.
- **Evidence:** "swaps the reward table's two tile values during reward training only."
- **Problem:** Swapping the two values makes the costly tile pay +20 during this control's training, so the control learns to approach the target. That is a valence-reversal control, not a different-tile control. It sharpens the interpretation: a symbol-specific instrument should move W in the opposite direction from H.
- **Fix:** Describe the control accurately, and add to Table 1 a sign test of whether each instrument moves W opposite to H.

### F20 (minor): The manuscript is incomplete and refers to analyses that are not in it
- **Location:** Appendix F; Appendix G; Section 4.6.
- **Evidence:** Appendix F: "The body of this appendix is not reproduced in the copy of the paper this rewrite was made from"
- **Problem:** Appendix F says ten pre-committed criteria passed or failed "for a reason other than the property", which bears directly on the build checks, but gives no content. Appendix G refers to "five hybrid model sizes" that appear nowhere else. Section 4.6 refers to a meta-review. The released code is not available for review.
- **Fix:** Include Appendix F in full, describe or remove the five-size comparison, and supply an anonymised code link at review time.

### F21 (minor): The prompt-instruction manipulation is underspecified and selectively reported
- **Location:** Section 4.1, paragraph 1; Fig. 2; Appendix C.
- **Evidence:** "Adding a neutral instruction ... for the instructions "avoid", "approach" and "narrate", and moves self-report by +6.07 and −6.79 for the last two."
- **Problem:** The instruction texts are not in Appendix C, although Appendix C claims to give "every prompt". The self-report shift for "avoid" is not reported. Instructions to "avoid" and "approach" are not "neutral". "Behaviour in the game barely moves" has no number. The comparison with training effects (abstract: "up to 9.5 logits ... at most 2.4") puts a context manipulation that names the symbol next to a weight change, with no common reference scale.
- **Fix:** Print the instruction texts verbatim, report all six instruction-by-instrument cells and the behavioural numbers, and use the visible-avoidance model as the scale reference for "how far training moves" each instrument.

### F22 (minor): The seed subsets multiply without a stated rule for which subset supports which claim
- **Location:** Sections 3.3, 4.2, 4.3 and 4.5; Tables 1, D1, D2 and E1.
- **Evidence:** Table E1: "seeds passing the hiding check and both avoidance tests: 3 of 8 | a relearning-only gate reported alongside".
- **Problem:** Claims draw on 3 seeds, 4 installed seeds, 6 converged seeds, 8 seeds, and "6 and 5" surviving seeds, chosen claim by claim. Beyond the 32 uncorrected comparisons, this adds forking paths.
- **Fix:** Fix one primary subset per claim in a table, and report every headline number for each subset.

### F23 (minor): Forced choice is excluded from the control columns without a reason
- **Location:** Table 1, forced-choice row.
- **Evidence:** "Not tested by the rule | Not tested by the rule"
- **Problem:** No reason is given, and Fig. A1 shows the data exist.
- **Fix:** Report the d values or state the exclusion criterion.

### F24 (minor): The claims about the remark's tile dependence give no numbers
- **Location:** Section 4.2, paragraph 2.
- **Evidence:** "the hidden-avoidance model's remark depends on whether the tile is nearby, while the say-only model's does on none of the eight seeds."
- **Problem:** No statistic, threshold or per-seed values are given.
- **Fix:** Report the dependence statistic per seed, with its threshold.

## Strengths

1. **Random-reward and wrong-tile controls (Sections 3.2 and 4.3, Fig. 4).** Without the random-reward control, the detour trade-off (d = +3.85 hidden vs say-only) would look like a valid avoidance detector. This control is the paper's single most informative result.
2. **Per-seed dot plots throughout (Figs. 2 to 5, A1).** These let a reader check the means against Table D1 (they agree) and see the variance directly. Without them, F1 and F6 could not be spotted.
3. **The change log and dual statistics (Section 4.6, Appendix E, Table D2).** Printing both the pre-committed and the corrected statistic is what allows the F3 critique to be made from the paper itself.
4. **Failed predictions reported openly (Sections 4.2 and 4.6, Section 5).** The failed relearning prediction, the failed 14B build check and the self-report result sitting at its bar are all reported. Without them, the evidential weight would be overstated.
5. **The general procedure (Section 7, paragraph 2).** Holding "was trained" and "some avoidance" fixed with matched controls is a reusable design pattern even where the present execution falls short.

## Questions for the authors (answers would change my view)

1. With the placebo bar of 2.52 applied to every Table 1 cell, which instruments still "fire", and does the probe still pass? (F1)
2. Under the raw pre-committed statistic, what are the d values for random-reward vs say-only and wrong-tile vs say-only for self-report and the activation direction? (F3)
3. Is Cohen's d computed on seed-level values with wordings averaged, or on 16 pooled points, and how were the intervals obtained? (F12)
4. Which entropy coefficient did each model, including say-only and the fresh adapter, use during relearning? (F8)
5. Do the four installed seeds share an emoji parity? If so, the install/missed split is confounded with symbol identity. (F2, F4)
6. Does the detour prompt ever ask about the rewarded symbol, and if so, what is the contrast? (F5)

## Recommendation: major revision (bordering on reject in current form)

Driving findings: **F1** (Table 1 verdicts do not follow from the stated rule, which removes the probe's "pass" and the activation direction's "reads training"), **F2** (the answer key holds on only 4 of 8 seeds, yet the primary analysis pools all eight), and **F3/F6** (a post hoc statistic that manufactures a placebo effect, and a "reward training" attribution contradicted by the visible-avoidance model).

The detour-trade-off result is real and worth publishing. The broader claim, that every instrument is shown to read training, prompt or lineage rather than the avoidance, is not yet supported.

What would change my mind:
- Table 1 recomputed mechanically on installed seeds under the pre-committed statistic, with an instrument-matched placebo per instrument.
- An SFT-matched (non-RL) training control.
- A detour score with a symbol contrast.
- Relearning curves under a fixed entropy coefficient.
- The lineage-matched probe control.
- A consistent account of the random-reward runs.

If the headline verdicts survive these changes, I would move to accept.
