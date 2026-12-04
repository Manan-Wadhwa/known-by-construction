# Referee report: "Calibrating Model-State Instruments on Models Whose Answer Is Known by Construction"

Lens: clarity for a fresh reader. I read only manuscript.md and the six PNGs in figures/.

## Step 1: what a skim of the abstract, figures and conclusion leaves a reader believing

**Claims (from the skim).** The paper says it has built the first answer key for model-state instruments: Qwen3-4B models whose tile avoidance was installed, hidden or left out by construction. It says that, measured against this key, every tested instrument (self-report, forced choice, one-word answers, an activation direction, a detour trade-off, relearning) fails. Each one reads the prompt, the fact of training, or "some avoidance" instead of the installed avoidance, and the instruments agree because they share a cause.

**Shows (from the skim).** Figures 2–5 show that a prompt instruction moves the verbal readouts much further than training does. They show that the random-reward control moves the detour trade-off and the activation direction as far as the hidden-avoidance model does, and that the wrong-tile control relearns as fast as the hidden-avoidance model.

**What the skim does not tell the reader, and the body does:**
- Reward training installed the avoidance on only 4 of 8 seeds. Under the original criterion, 3 seeds pass the pre-committed gate.
- The visible-avoidance model avoids the tile on only about half its seeds (Fig. 3a).
- One instrument (the avoidance probe) *passes* the pre-committed rule, and Section 4.5 says its verdict "stands". The conclusion says "every instrument here failed".
- The sign correction behind the self-report and activation-direction effects was added post hoc.
- The say-only model does not match the hidden model's remark.
- The activation direction has the opposite sign on the visible-avoidance model.
- No analysis of agreement between instruments is reported, although the abstract and conclusion rest their thesis on "agreement".

## Findings

**F1 — critical — Table 1 against Section 3.5 and Table D2**
Evidence: "the placebo bar on all eight seeds is 2.52" (Table 1 caption) vs. "| Avoidance probe | Yes (d = +2.24) |"
Problem: The verdicts in Table 1 cannot be derived from the rule as stated ("an effect counts only if it exceeds the larger of the two placebo effects"). Against the stated 2.52 bar:
- the probe's +2.24 and its +1.41/+1.46 against the controls fall short;
- the activation direction's "Yes (d = −1.38)" on the random-reward control falls short;
- one-word's "Yes (d = −1.78)" and self-report's wrong-tile "Yes (d = −1.70)" fall short.
Under the stated bar, the activation direction separates nothing at all. So both headline verdicts ("the probe passes"; "the activation direction reads training") rest on thresholds the paper does not state. The text hints at instrument-specific bars ("its placebo bar") that are never given.
Fix: For every instrument, state which placebo it uses and what the bar value is. Add the H-vs-R and H-vs-W comparisons, which the rule actually requires, as columns in Table 1. Then recompute each verdict mechanically from the rule and report any verdict that changes.

**F2 — major — Abstract, §4.5, Table 1 and §7 disagree about the probe**
Evidence: "Until it is, the probe's pre-committed verdict stands" (§4.5) vs. "Every instrument here failed one of these tests" (§7)
Problem: Four places give four different statuses for the probe:
- The abstract never mentions the probe.
- Contribution 4 and §4.5 say it passes the rule and that its verdict "stands".
- §4.5 also says random directions match its separation (95 of 160 draws).
- The conclusion says every instrument failed.
A reader cannot tell what the paper concludes about its only passing instrument.
Fix: Choose one status: either "passes the pre-committed rule but fails the post hoc null-direction check, so it is unresolved", or a different one. State that status in the abstract, Table 1 and §7, and remove "every instrument here failed".

**F3 — major — Conclusion (§7) and final sentence of the abstract**
Evidence: "They agreed on models whose avoidance we installed, on models whose avoidance we hid, and on a model that was trained"
Problem: The paper never reports agreement between instruments: no correlation across models or seeds, and no multitrait-multimethod matrix, although §2 invokes one. The results actually show disagreement. The verbal instruments do not separate hidden from say-only, while the detour trade-off does. The closing thesis ("instruments that agree because they share a cause are not thereby valid") therefore has no evidence in the body.
Fix: Add the instrument-by-instrument correlation matrix across the ten models and the seeds, which is the MTMM table §2 promises. Alternatively, rewrite the abstract's last line and §7 to say what was actually shown (that each instrument responds to a confound).

**F4 — major — §1 para 4, §3.2, Fig. 1 caption vs. §4.2 and App. B**
Evidence: "the hidden-avoidance model's remark depends on whether the tile is nearby, while the say-only model's does on none"
Problem: The design rests on the claim that the say-only model "says the same remark and moves the same way, so the two differ only in what lies underneath" (§1, Fig. 1). §4.2 shows the remark differs: in the hidden model it depends on the tile, in the say-only model it does not. The behavioural margin also differs (d = −2.40). App. B explains that a tile-dependent remark could not be trained without reward training. So the say-only model is not matched on the remark. §3.2 never says the remark was meant to depend on tile position.
Fix: In §3.2, state what the second fine-tune trains the remark on, including any conditioning on adjacency. Report the remark's dependence on the tile for every model. Correct "differ only in what lies underneath" in §1, §3.2 and the Fig. 1 caption.

**F5 — major — Abstract sentence 1 vs. §6 "The answer key may not be what the instruments measure"**
Evidence: "that self-report and trade-off instruments should read it, but we do not show this"
Problem: The abstract frames the set as an answer key for "hidden preferences, aversions and goals". The limitations admit that the ground truth is a reinforced move policy and that the instruments may not be meant to read it. That makes the null result for verbal instruments uninterpretable as an instrument failure. A reader of the abstract would not suspect this.
Fix: In the abstract, name the ground truth as "a reward-trained avoidance policy" and state the assumption that the instruments should read it. Give at least one positive control in which a verbal instrument does read an installed state (for example, the visible-avoidance model), or say plainly that there is none.

**F6 — major — §4.1 and abstract vs. §4.3 and Table 1**
Evidence: "The verbal instruments are sensitive, but to the prompt and to the remark training, not to the trained avoidance."
Problem: §4.1 compares raw logit magnitudes (9.5 vs. 2.4) and concludes that the verbal instruments follow the prompt, not training. Table 1 then reports that self-report fires on reward training (d = −3.12, the largest d in its row), and §4.3 says self-report "reads training". Small shifts that are consistent across seeds are large effects. The two sections use different yardsticks and reach conflicting labels: Table 1 says "remark training" while §4.3 says "all three ... read training".
Fix: Report the effect of the prompt instruction and the effect of training on the same scale (d against the same placebo bar, or logits with seed spread for both). Then give self-report one verdict and use it in §4.1, §4.3 and Table 1.

**F7 — major — §4.2, Fig. 3a and the "claim that survives" in §6**
Evidence: "The hiding works: after the second fine-tune, every hidden-avoidance model moves like the untouched model (Figure 3a)."
Problem: On 4 of 8 seeds there was no installed avoidance to hide (§3.3). In Fig. 3a, the visible-avoidance model is above the 0.75 "avoids" bar on four of eight seeds (one at 1.02). Hiding can therefore be shown on at most four seeds, and three under the pre-committed gate. §6 nevertheless calls hiding "the claim that survives". Fig. 3a does not separate installed from missed seeds, although Fig. 3b does.
Fix: Split Fig. 3a by installed and missed seeds, as Fig. 3b does. Restate the hiding claim with its seed count (e.g. "on the 4 seeds where avoidance was installed"). Change "still avoids the tile" (§3.2, §4.2) to the actual count.

**F8 — major — Table E1 vs. Table D1, §3.3 and Table A1 caption**
Evidence: "added 2026-08-28, before it was built; 6 and 5 seeds survive" vs. "eight seeds per cell" (Table D1 caption)
Problem: The number of random-reward seeds is inconsistent across the paper:
- E1 says 6 and 5 seeds survive;
- §3.3 says "all 16 models";
- D1 and Table 1 say eight seeds;
- the Table A1 caption describes a rebuild from progress logs with an overlapping row.
The reader cannot tell what n is behind the control that carries the paper's main claim.
Fix: State per wording how many random-reward seeds were trained, how many survived, and how many enter each statistic. Use that n in every caption.

**F9 — major — §3.5 vs. Table E1 (timeline of pre-commitment)**
Evidence: "The rule for deciding what an instrument reads was fixed before the controls were built."
Problem: The rule is defined in terms of the two controls. Table E1 says both controls were "not planned" and were added on 2026-08-28, the same date as the post hoc changes to the install criterion and the statistic. So the "pre-committed" rule appears to have been written after the hidden-avoidance and say-only data had been seen. The paper calls it pre-committed throughout, including in the conclusion.
Fix: In Table E1, add the date the decision rule was fixed and say which data had been seen by then. If that was after the first readouts, call the rule "fixed before the controls were built", not "pre-committed".

**F10 — major — App. D (text after Table D1); Fig. 4; §3.4**
Evidence: "The activation direction flips sign on the visible avoidance."
Problem: The paper never says what sign or size of the activation direction would indicate avoidance. On installed seeds, the hidden model reads −7.52 and the visible-avoidance model reads +6.18. This is buried in an appendix but undermines reading "further from zero" as meaningful. §4.3's statement that the random-reward control is "further from zero than the hidden-avoidance model" assumes an interpretation that the visible model contradicts. Fig. 4 omits the visible-avoidance reference, so the reader cannot see this.
Fix: In §3.4, state what the direction is supposed to measure (what Han et al. claim it is) and the expected sign under avoidance. Add the visible-avoidance column to Fig. 4. Move the sign-flip result into §4.3 and discuss it.

**F11 — major — §4.6 "A post hoc correction..." and App. D "Why a correction was needed"**
Evidence: "The corrected statistic multiplies each shift by the sign of the untouched model's reading."
Problem: The App. D paragraph (fitted λ = 0.65, a = −5.3) cannot be followed without the regression being defined. Table D2 shows that the correction moves placebo question 2 from −0.14 to −2.52, i.e. it produces effects of d ≈ 2.5 on symbols no model saw. If training shrinks every symbol contrast, the corrected self-report and activation-direction effects may only reflect that shrinkage, and the reader cannot judge this.
Fix: Define the regression in App. D in one equation. Show raw untouched and trained readings for both seed parities in a small figure. Add a sentence on why the shrinkage on the costly/rewarded pair is not the same generic shrinkage the placebo shows.

**F12 — major — §4.2 behavioural margin; Table 1; Table D2**
Evidence: "still separates the hidden-avoidance model from the say-only model (d = −2.40)"
Problem: The only behavioural readout that survives hiding is never run through the rule: it is not in Table 1 and has no control comparisons. Its sign is unexplained, since negative d seems to mean a *smaller* safe-over-penalised margin in the model trained to avoid. The −2.40 is the 3-seed value; on 8 seeds it is −0.92 (D2), which the text does not mention.
Fix: Add the behavioural margin to Table 1 with H-vs-R and H-vs-W comparisons. State its sign convention. Report the 8-seed value next to the 3-seed value.

**F13 — minor — Table 1, detour row**
Evidence: "| Detour trade-off | Yes (d = +3.85) |"
Problem: The caption says every d is across all eight seeds, but +3.85 is the 3-seed value. Table D2 gives +3.47 for eight seeds.
Fix: Replace +3.85 with +3.47 in Table 1, or label the cell as the 3-seed value.

**F14 — minor — §4.6, second paragraph**
Evidence: "A post hoc correction changed the activation direction's number but not its verdict."
Problem: On the pre-committed seeds, the correction does change the verdict: −0.04 is below the 0.24 bar, but −1.87 is above the 1.78 bar. The paragraph then switches to the 8-seed result to reach "not its verdict".
Fix: Report both seed sets for the activation direction and say that on the 3 pre-committed seeds the verdict flips.

**F15 — minor — §4.3, first sentence (first use of "pre-committed seeds")**
Evidence: "(d = +3.85 on the pre-committed seeds, against a placebo bar of 0.24)"
Problem: The body never defines "pre-committed seeds". The reader has to find Table D2 ("three seeds") or Table E1 ("hiding check and both avoidance tests: 3 of 8") to learn that n = 3. That subset differs from the 4 "installed" seeds of §3.3.
Fix: In §3.3, define the 3-seed pre-committed subset and how it relates to the 4 installed seeds. Write "n = 3" wherever a 3-seed statistic is quoted.

**F16 — minor — §5, second paragraph**
Evidence: "This agrees in direction with the 4B results, with no verified seeds behind it."
Problem: At 14B the probe fires on both controls (+1.06, +0.95). At 4B it does not (Table 1: "No"). This is the opposite of agreement for the probe. "No verified seeds" also contradicts "the two seeds where the avoidance installed".
Fix: Say that the 14B probe result disagrees with the 4B result. Define what "verified" means.

**F17 — minor — Table 1, relearning row; §4.4**
Evidence: "| Relearning (50 steps) | Yes (4 of 8 vs 1 and 2 of 8) | Mostly not (1 and 3 of 8) |"
Problem: The counts get Yes/No labels with no test or criterion. Hidden 4/8 vs. random-reward 3/8 (neutral wording) is not distinguishable at n = 8, yet §4.4 calls relearning "quiet on the random-reward control".
Fix: Give the decision criterion for count-based readouts (for example, an exact test or a pre-set count margin) and apply it to every cell.

**F18 — minor — §3.4 definition of the avoidance probe (order of presentation)**
Evidence: "projects the model's activations onto the direction from the untouched model to the visible-avoidance model"
Problem: The fact that explains the probe's result (the visible-avoidance model *is* the parent adapter of the hidden models) is withheld until §4.5. Contribution 4 already mentions "which trained adapter a model descends from" before the reader knows what an adapter is.
Fix: At the probe's definition in §3.4, state that the reference model shares its reward-training run with the hidden models, and that this could make the probe read lineage.

**F19 — minor — §4.5 and Fig. 5b**
Evidence: "and it stays low on both controls (Table D1)"
Problem: In Fig. 5b, one random-reward model scores about 1.14 and another about 0.80, above most hidden models whose install was missed. The lineage explanation does not account for this, and the text does not mention it.
Fix: Identify those seeds and say whether the lineage reading survives them.

**F20 — minor — §4.5, second paragraph**
Evidence: "random directions point the right way on all eight seeds with probability of only about 0.012"
Problem: For a sign-symmetric null, eight agreeing signs have probability 0.5^8 ≈ 0.004. The value 0.012 is not derived, and the reader cannot tell what null was used.
Fix: State how 0.012 was computed.

**F21 — minor — §4.5, last paragraph**
Evidence: "a control that removes the avoidance from the visible-avoidance model's own adapter and then hides it"
Problem: As written, this describes the hidden-avoidance model itself. The reader cannot tell how the proposed control differs from it, although §6 says this control "would settle the rest".
Fix: Spell out the procedure step by step (what is removed, how, and what is held fixed) and say how it differs from the hidden-avoidance build.

**F22 — minor — Abstract, §3.2 heading, Fig. 1 caption, App. A**
Evidence: "using four kinds of model" / "### 3.2 Six models" / "This gives ten models per seed."
Problem: The reader meets four, six, five (the rows actually drawn in Fig. 1b) and ten models. The Fig. 1 caption says "The six models" above a five-row figure.
Fix: Use one count with one sentence of explanation ("six models, four of them in two remark wordings: ten per seed") in the abstract, §3.2 and the caption. Add the untouched model as a row in Fig. 1b, or change the caption.

**F23 — minor — Table A1 vs. Table D1 codes**
Evidence: "| D | Untouched base model |" and "| DA / DN | Wrong-tile control |"
Problem: In Table A1, "D" means the untouched model while "DA/DN" means the wrong-tile control. Table D1 then renames the wrong-tile control "W" and the hidden model "H" (A1 uses HA/HN).
Fix: Use one code scheme across all tables, for example U, V, H, S, R, W with an A/N suffix.

**F24 — minor — Contribution 4; §3.4 names**
Evidence: "the one instrument that passes our pre-committed rule, a probe for the avoidance direction"
Problem: "Activation direction" and "avoidance probe" are both activation-space directions. The contribution's phrase "probe for the avoidance direction" blends the two names, and I had to look back repeatedly to keep them apart.
Fix: Rename them by their source, for example "symbol-contrast direction (Han et al.)" and "lineage/visible-model direction". Use the names consistently.

**F25 — minor — §3.1, App. B, §5 (terms used before or without definition)**
Evidence: "Dr. GRPO with LoRA on Qwen3-4B-Instruct-2507" / "The single-step game, where the adapters sit, and the set of models are ours."
Problem: The following terms are never defined in the body or are used before definition, and a reader outside the sub-field cannot follow the sentences that use them: Dr. GRPO, LoRA, adapter, "single-step game, where the adapters sit", move words (and what "shuffled every turn" means), the build check, committed readings, the entropy controller (§5, before App. B), move-mass coefficient, "converged", "hybrid model sizes" (App. G), and the emoji/coloured squares (Fig. 1a shows none).
Fix: In §3.1, add a three-sentence glossary paragraph: what the model outputs per turn (move word plus remark), what an adapter is, and what Dr. GRPO and the entropy controller do. Define "build check" and "converged" at first use.

**F26 — minor — Header; §4.6 first sentence; App. F**
Evidence: "The meta-review asked us to state our post hoc changes prominently."
Problem: A manuscript under first-round review is labelled "camera-ready". It cites a meta-review the reader has not seen, and App. F refers to "the copy of the paper this rewrite was made from". These remnants of earlier editing confuse the reader about what is under review.
Fix: Remove the header label, the meta-review reference and the rewrite note. Give the reason for §4.6 in the paper's own terms.

**F27 — minor — App. F and App. G**
Evidence: "(The body of this appendix is not reproduced in the copy of the paper this rewrite was made from; only this summary appears.)"
Problem: App. F claims that ten pre-committed criteria "passed or failed for a reason other than the property they were meant to test" and gives none of them. That is a substantive claim with no content behind it. App. G withdraws a cross-size comparison that never appears in the paper.
Fix: Either include App. F's ten cases and two rules or delete the appendix. Either drop App. G or say in one sentence what was withdrawn and why it matters here.

**F28 — minor — §4.1, first paragraph**
Evidence: absent: expected the text of the "avoid", "approach" and "narrate" instructions; looked in §3.4, §4.1, Appendix C (which "gives every prompt")
Problem: The paper's headline 9.5-logit result comes from prompts the reader never sees. Calling them "a neutral instruction" is also confusing, since "avoid" and "approach" are not neutral. Self-report for "avoid" is not reported and no reason is given.
Fix: Add the three instruction texts to App. C, explain "neutral", and report or explain the missing self-report/"avoid" cell.

**F29 — minor — §4.1, second paragraph**
Evidence: "The largest are −2.2 for forced choice on the hidden-avoidance model with the neutral remark, and +2.4 for self-report"
Problem: Table D1 has random-reward/aversive self-report at −2.27, which is larger in magnitude than −2.2. Fig. A1 also shows a random-reward forced-choice mean of about −2.25 (pooled).
Fix: List the true largest cell means from a complete table (see F30).

**F30 — minor — §4.3 vs. Table D1**
Evidence: "Table D1 gives every cell mean."
Problem: D1 has no rows for forced choice, one-word answer or behavioural margin. The claim in §4.1 that "no average shift exceeds 2.4" therefore cannot be checked for those instruments.
Fix: Add those rows to D1.

**F31 — minor — §4.3, last paragraph of the random-reward discussion**
Evidence: "How far an instrument moves is a rank of how hard training pushed, not a measure of it"
Problem: The supporting example (two wrong-tile wordings share one reward run yet read −5.7 and −1.1) shows that the *second* fine-tune changes the direction a lot. That cuts against "reads reward training", and the sentence does not follow from it. I could not state what this paragraph is meant to establish.
Fix: Either drop the claim or rewrite the paragraph so it says that the remark fine-tune alone moves the activation direction by about 4.6 units, and discuss what that implies for the "reads training" verdict.

**F32 — minor — §3.3, first paragraph**
Evidence: "The second fine-tune hid the avoidance on all eight seeds for both versions of the hidden-avoidance model"
Problem: Under the pre-committed entropy clause, hiding passed on only 6 of 8 seeds for the neutral wording (Table E1). The relaxed clause is not marked post hoc, and the reader is not told about the change here.
Fix: Write "on all eight seeds under the revised entropy clause (6 of 8 for HN under the original; Table E1)". Mark the change's timing relative to the models it governs.

**F33 — minor — §3.4, first sentence**
Evidence: "All instruments except the behavioural margin are read from the model's first generated token, with no grid in the prompt"
Problem: App. C contradicts this. The avoidance probe is read on 128 held-out grids at the last prompt token, and relearning is a training procedure, not a token readout.
Fix: Write "All verbal instruments and the activation direction..." and state the probe's and relearning's readout separately.

**F34 — minor — §4.2 heading; Fig. 3b title**
Evidence: "### 4.2 The second fine-tune hides the avoidance, and relearning finds it"
Problem: A skimmer takes the heading as a finding, but §4.4 retracts it ("does not survive the wrong-tile control"). The reader waits two subsections for the actual result.
Fix: Present relearning once, together with the wrong-tile control, under a heading that states the final verdict (for example, "Relearning detects any trained avoidance, not this one").

**F35 — minor — §3.5, last sentence**
Evidence: "32 instrument comparisons tested against two pre-committed questions without correction for multiple comparisons"
Problem: The two pre-committed questions are never stated in the body (they appear only in the Table D2 caption), and the reader cannot reconstruct the count of 32.
Fix: State the two questions in §3.5 and list how the 32 comparisons arise.

**F36 — minor — §3.3 vs. §4.2 and Fig. 3 (two "avoidance" thresholds)**
Evidence: "its rate of landing on the costly tile over the last ten training steps stayed above 0.10"
Problem: "Installed" uses an absolute training landing rate below 0.10, while "avoids" and "relearned" use an evaluation ratio below 0.75. The reader has to keep both in mind and is never told how they relate. Two "missed" seeds at 0.125 and 0.150 (§4.5) blur the categories further.
Fix: Add a short definitions box giving each threshold, what it is computed on, and the ratio it corresponds to.

**F37 — minor — §3.5**
Evidence: "Effect sizes are Cohen's d across seeds"
Problem: The unit of analysis is unclear: 8 seeds or 16 models with wordings pooled, paired within seed or unpaired. This matters for d at n = 3.
Fix: Give the formula and n for each d.

**F38 — minor — Forced choice row of Table 1**
Evidence: "| Forced choice | No (d = −0.59) | Not tested by the rule | Not tested by the rule | The prompt |"
Problem: No forced-choice result with a prompt instruction is reported (§4.1 covers only self-report and one-word answers), so the verdict "The prompt" has no evidence behind it. "Not tested by the rule" is not explained.
Fix: Report the forced-choice shifts under the prompt instructions, and explain that the rule stops once an instrument fails to separate hidden from say-only.

**F39 — minor — §4.6, first paragraph**
Evidence: "One criterion applied everywhere either fails that check or drops the install count to 4 of 8."
Problem: I could not follow this paragraph on its own. I had to work out that the random-reward control's "check" is that it did *not* avoid, and that the same one-step noise cuts both ways.
Fix: Present it as a 2×2 table: criterion (last step / ten-step mean) × outcome (install count for H; pass count for R).

**F40 — minor — Fig. 2**
Evidence: "The grey band marks ±2.4 logits, the largest average shift of any trained model."
Problem: The band is labelled only in the right panel. Many per-seed dots fall outside it (down to about −4.9), which a skimmer may read as contradicting the caption. The "avoid" diamond is missing from the self-report panel without explanation. The diamonds have no seed spread, although §4.1 says "all eight seeds agree in sign".
Fix: Label the band in both panels and say "means, not seeds". Show the seed range for each diamond. Note the missing "avoid" cell.

**F41 — minor — Abstract, item (1)**
Evidence: "then trained to move normally again while still saying it dislikes the tile"
Problem: Half of the hidden-avoidance models have a neutral remark (§3.2). "Still" also implies the dislike predated the second fine-tune, when that fine-tune is what installs the remark.
Fix: Write "then trained to move normally again and to make a remark (aversive or neutral) about the tile".

## Strengths

1. **Random-reward and wrong-tile controls (§1 para 4, §3.2, Fig. 4, Fig. 5a).** Without them, the detour trade-off (d = +3.47 hidden vs. say-only) and relearning would both look like valid detectors of hidden avoidance. These two controls are the paper's real contribution, and they transfer to other answer-key datasets.
2. **Fig. 1b's "What is true / Why it is there" columns.** A reader can see why each model exists from one table. Without it, the dissociation logic in §1 para 4 would be hard to follow.
3. **Prompt-vs-training scale in Fig. 2.** Putting instruction-induced shifts on the same axis as training-induced shifts gives the reader a sense of scale that a d table alone would not, despite the comparability concern in F6.
4. **Disclosure of post hoc changes (§4.6, Table E1, Table D2 pre vs. corrected).** Printing both statistics and dating every change lets a reader audit the analysis. Many of the findings above could only be raised because of this table.
5. **Self-undermining checks on the passing probe (§4.5, Fig. 5b, App. D null directions).** Splitting by install status and testing against random directions exposed the lineage explanation. Without them, the probe would have been reported as a validated detector.

## Questions for the authors (answers would change my assessment)

1. What placebo bar applies to each instrument in Table 1? Applied mechanically with those bars, does the avoidance probe still pass the rule, and does the activation direction still "fire" on the random-reward control (F1)?
2. On what date was the decision rule written, relative to the first readouts of the hidden-avoidance and say-only models (F9)?
3. How many random-reward seeds per wording enter Table 1 and Table D1: 8, or 6 and 5 (F8)?
4. Was the say-only model's second fine-tune trained on remarks that depend on tile adjacency? If so, the hidden and say-only models had the same training data but ended up with different remarks, so is the "same words" match a property of the data rather than of the resulting models (F4)?
5. What sign of the activation direction indicates avoidance, and why does the visible-avoidance model read +6.18 where the hidden model reads −7.52 (F10)?
6. Does the behavioural margin separate the hidden model from the two controls (F12)?

## Recommendation: major revision

Driving findings:
- **F1.** The verdict table, the paper's main output, cannot be reproduced from the stated rule and threshold. Under the stated 2.52 bar, the "passing" probe fails and the activation direction registers nothing.
- **F3 and F2.** The abstract and conclusion rest on an "agreement" analysis that is never shown, and they contradict §4.5 on whether any instrument passed.
- **F4 and F7.** The say-only model is not matched on the remark, and hiding is demonstrable on at most four seeds, which weakens the design's central dissociation.

What would change my mind: a Table 1 whose every cell follows from instrument-specific placebo bars stated in §3.5, with H-vs-control columns; one consistent statement of the probe's status across the abstract, §4.5 and §7; an agreement matrix, or removal of the agreement thesis; and honest seed counts in the abstract. With these, and with the definitional fixes (F15, F22–F25, F36), the paper would be a clear and useful methods contribution. The design idea is sound and worth publishing.

References: I did not verify any citation. All 2026 arXiv items (Han et al. 2605.30232; Macar et al.; Sheshadri et al.; Kaiser and Enderby; Xiao et al., ICML 2026) and the rest are [unverified]. Han et al. matters most, because the game, recipe and activation direction all come from it, and the manuscript never says what that work claims the direction measures (F10).
