# Referee report: "Calibrating Model-State Instruments on Models Whose Answer Is Known by Construction"

Reviewer lens: framing and novelty.

## Reading summary (written after the abstract, figures and conclusion, before the body)

**What the paper claims:** It claims to supply the first test bed in which the true internal state of a model is known independently of the instruments. Run on that test bed, every current model-state instrument (self-report, forced choice, one-word answers, activation direction, detour trade-off, relearning) is said to read something other than the state: the prompt, the fact of training, or "some avoidance". Agreement between instruments therefore reflects a shared cause, not validity.

**What it shows:** On one 4B model in one toy game, the random-reward and wrong-tile controls move the detour trade-off, the activation direction (in mean) and relearning about as much as the target model. Verbal instruments move little under training compared with an explicit prompt instruction. It does not show that the "hidden-avoidance" model actually retains the avoidance. Its own Limitations concede this, and the one instrument that passed the pre-committed rule is set aside on post hoc grounds.

## Closest prior work, checked

1. **Han, Chalmers and Izmailov 2026, arXiv:2605.30232 (verified).** This is the source of the tile scheme, the training recipe and, per the manuscript, the activation direction. Its abstract claims that RL "recruits a pre-existing representation of functional welfare". It also says the vectors "largely persist when we replace RL with supervised fine-tuning" and "are effective in models before they have undergone maze training". The manuscript's Section 4.3 result, that the direction moves as much under random rewards, bears directly on Han et al.'s interpretation. The manuscript never says so (F7).
2. **Clymer, Juang and Field 2024, "Poser", arXiv:2405.05466 (verified).** This work builds 324 model pairs fine-tuned so that one is benign and one alignment-faking. The detection task uses "only inputs where the two models behave identically". That is the hidden-avoidance versus say-only design: matched behaviour, with a known difference in training history underneath. The manuscript describes this line of work as targeting "prompt-triggered capabilities" (F6).
3. **Minder et al. 2026, arXiv:2510.13900, ICLR 2026 (verified)** and **Xiao et al. 2026, "Position: AI Welfare Is Bullshit", ICML 2026 / PMLR 306 (verified).** Minder et al. show that narrow fine-tuning leaves readable activation traces. The manuscript credits this as predicting its Section 4.3 result. Xiao et al. argue that welfare indicators are "co-engineered" with the system and lack an "independent, intervention-based test". Their ICML slides state that convergence across probes "reflects shared optimization, not discovered latent state". The manuscript's closing thesis is that argument. It cites Xiao et al. only for the missing external test, not as the source of the shared-cause hypothesis it tests (F9).

Also checked: AuditBench (arXiv:2602.22755) has 56 models covering 14 behaviours, and its author list is longer than the one cited. Marks et al. 2025 (arXiv:2503.10965) is a hidden-objective model, not a prompt-triggered capability. Kaiser and Enderby (arXiv:2601.15334), Tagliabue and Dung (arXiv:2509.07961), Macar et al. (arXiv:2603.21396) and Shao et al. (arXiv:2506.10947) exist and match the uses made of them.

## Findings

**F1 — critical — Title; Abstract; Section 3.3; Section 6 "The lineage question is open"**
- **Evidence:** "The claim that survives is the hiding itself"
- **Problem:** The title promises models "Whose Answer Is Known by Construction", and the abstract says no instrument reads "what the model has actually learned inside". But the paper never establishes what the hidden-avoidance model has inside:
  - reward training installed the avoidance on only 4 of 8 seeds;
  - the Limitations concede that the evidence it survives hiding rests on relearning (shown to read any trained avoidance) and on a probe that random directions match.

  Without a verified answer key, the null for the verbal instruments and the activation direction on the hidden-avoidance model could be correct readings, not instrument failures. Only the control-based results (an instrument fires on the random-reward or wrong-tile control) survive without the key.
- **Fix:** Either establish the key or reframe the paper.
  - *Establish it:* show by a method independent of all tested instruments that the avoidance persists after hiding on the installed seeds. Options include the lineage-matched control of Section 4.5, the behavioural margin on all installed seeds, or recovery under a reward signal that cannot be explained by generic task skill.
  - *Reframe it:* retitle and rewrite the abstract around what is actually known by construction, namely the training history (trained / not trained / trained on the other tile). Drop "known by construction" for the internal state.

**F2 — major — Conclusion, last paragraph versus Section 4.5, last paragraph**
- **Evidence:** "Every instrument here failed one of these tests"
- **Problem:** Section 4.5 says "Until it is, the probe's pre-committed verdict stands", meaning the probe passed. The conclusion then says every instrument failed, and in the same paragraph urges readers to "let the rule, not the analyst, say what an instrument read". The headline (abstract: "no instrument tested gives a clean reading") is reached by overriding the paper's own pre-committed rule with a post hoc lineage reading. The abstract does not mention the probe at all.
- **Fix:** Pick one of two options and make the paper consistent with it.
  - Report in the abstract and conclusion that the probe passed the pre-committed rule, with the post hoc lineage caveat attached.
  - Or run the lineage-matched control before claiming that every instrument failed.

**F3 — major — Table 1 and its caption; Section 3.5**
- **Evidence:** "the placebo bar on all eight seeds is 2.52"
- **Problem:** Section 3.5 says an effect "counts only if it exceeds the larger of the two placebo effects", yet Table 1 labels effects below 2.52 as firing:
  - activation direction on the random-reward control: "Yes (d = −1.38)";
  - self-report on the wrong-tile control: "Yes (d = −1.70)";
  - one-word answer on the random-reward control: "Yes (d = −1.78)";
  - avoidance probe, hidden versus say-only: "Yes (d = +2.24)", with d = +1.41 and +1.46 against the controls.

  Applied as written, the bar means the probe does not pass the rule. It also means the activation direction does not "read reward training" under the rule, since it does not separate the random-reward control from the say-only model. So the verdict column, which carries the paper's conclusions, is not what the stated rule produces.
- **Fix:** Recompute every cell of Table 1 mechanically from the stated rule and the stated bar(s), and revise the verdict column and the text of Sections 4.3–4.5 to match. If instrument-specific bars are intended, state them (see F18).

**F4 — major — Appendix D, sentence under Table D1; Figure 4; Table 1 (visible-avoidance model omitted)**
- **Evidence:** "The activation direction flips sign on the visible avoidance."
- **Problem:** The visible-avoidance model received the reward training and nothing else, so it is the cleanest test of "reads reward training". It is left out of Figure 4 and Table 1.
  - Its activation-direction mean is −0.76 overall and +6.18 on the installed seeds (Table D1 and the text under it), against −9.5 to −12.5 for the models that got reward training plus the second fine-tune.
  - Its detour mean (+2.76) is close to the say-only model's (+2.10).

  On these numbers, neither instrument reads "reward training". They read something about reward training followed by the second fine-tune, which is a different and less general claim than the abstract's "they detect reward training". The visible model's self-report (−0.96) also shows that the verbal instruments miss an avoidance that is plainly visible. That bears on the interpretation in F1 and on the Limitations point about an instrument–target mismatch.
- **Fix:** Add the visible-avoidance model to Figure 4 and Table 1. Restate the Section 4.3 claim as what the data support (for example, "reward training followed by the second fine-tune"). Discuss the sign flip in the body, not only in the appendix.

**F5 — major — Abstract, sentence 2; Section 1, paragraph 2**
- **Evidence:** "currently there is no case where the answer is known independently of them"
- **Problem:** Section 2 itself says "Implanting a behaviour is the established way to give a detector a known answer", and cites sleeper agents, hidden objectives, Poser, password-locked models and AuditBench. The novelty is overstated as written. The genuinely new element is narrower: controls that separate "has the state" from "was trained" (random-reward and wrong-tile), applied to welfare-style instruments.
- **Fix:** Replace the sentence with the narrower claim, for example: "for welfare-style preference instruments, no existing answer-key set controls for the fact of training". Make that dissociation the first contribution bullet.

**F6 — major — Section 2, "Implanted behaviours as answer keys"**
- **Evidence:** "These sets target prompt-triggered capabilities."
- **Problem:** This mischaracterises the closest prior design.
  - Poser (Clymer et al. 2024, verified) builds model pairs that behave identically on the test inputs and differ only in a fine-tuned disposition. That is structurally the hidden-avoidance versus say-only contrast.
  - Marks et al. 2025 (verified) implant a hidden objective, and AuditBench (verified) implants dispositions such as sycophantic deference and hidden loyalties. Neither is a prompt-triggered capability.

  The manuscript's claimed gap ("They do not separate having a state from having been trained") may still hold. But it is asserted, not shown, and the reader is not told that the behaviour-matched pair design predates this paper.
- **Fix:** Describe Poser's design accurately and credit it as the precedent for behaviour-matched pairs. Then state, with a specific check of each cited benchmark, whether any includes a training-matched null (random-reward-like) control. Correct "AuditBench adds 56 implanted behaviours" to 56 models covering 14 behaviours.

**F7 — major — Section 3.1; Section 4.3; no discussion of Han et al.'s findings anywhere**
- **Evidence:** "who also introduced the activation direction we test"
- **Problem:** Han et al. 2026 is the closest prior work. It supplies the game, the recipe and the direction, and claims that RL "recruits a pre-existing representation of functional welfare". The manuscript's Section 4.3 result (the direction moves as far under random rewards) is an empirical challenge to that interpretation, and Han et al.'s own abstract already reports that the vectors persist under SFT and work before maze training. The manuscript states none of this, so the reader cannot judge what is new relative to Han et al. or whether the two papers conflict. There is also a mismatch:
  - Han et al.'s abstract describes concept vectors "for rewarded and punished trajectories" in a maze;
  - the manuscript's direction is a contrast between two symbols in a single-step game (Appendix C).

  So "the activation direction we test" may not be Han et al.'s direction.
- **Fix:** Add a paragraph in Section 2 (or 4.3) that:
  - states Han et al.'s claim;
  - states whether the manuscript's direction is the same construction or an adaptation;
  - says explicitly what the random-reward result implies for their interpretation.

**F8 — major — Conclusion, paragraph 1; Section 2, "Measurement theory"; Abstract, last sentence**
- **Evidence:** "In this game, the instruments agreed with each other too."
- **Problem:** The paper's framing rests on agreement among instruments: the abstract's last sentence, Section 1 paragraph 2, and the "multitrait-multimethod matrix" in Section 2. Yet no agreement statistic is reported anywhere. There is no MTMM matrix, no cross-instrument correlation across models or seeds, and no convergent/discriminant analysis. The verbal instruments are said to read "the prompt", the direction and the detour to read "training". It is unclear in what quantified sense they "agreed".
- **Fix:** Report the actual instruments-by-models (or instruments-by-seeds) correlation matrix with the controls included, and show that agreement is as high on the random-reward control as on the hidden-avoidance model. Otherwise, remove the agreement framing from the abstract and conclusion.

**F9 — major — Abstract, last sentence; Conclusion; Section 1 citing Xiao et al. 2026**
- **Evidence:** "Instruments that agree because they share a cause are not thereby valid."
- **Problem:** As a general statement this is Campbell and Fiske's point. As applied to AI welfare, Xiao et al. (ICML 2026, verified) already argue that indicators are co-engineered with the system, and their slides say convergence "reflects shared optimization". The manuscript credits Xiao et al. only for the missing external test. The paper's contribution is an empirical instance of a known argument, and it should say so.
- **Fix:** Cite Xiao et al. as the source of the shared-cause hypothesis, and frame the contribution as the first controlled empirical test of it. Replace the closing sentence with the specific empirical finding.

**F10 — major — Section 3.5 versus Appendix E, Table E1**
- **Evidence:** "The rule for deciding what an instrument reads was fixed before the controls were built."
- **Problem:** Table E1 dates are the problem:
  - both controls were "not planned" and were "added 2026-08-28";
  - the post hoc install-criterion change and the post hoc sign correction carry the same date;
  - the latter changes were made after the hidden and say-only data had been seen.

  A rule that refers to the random-reward and wrong-tile controls cannot predate 2026-08-28. So it was written after the primary models had been read. The conclusion then recommends choosing "the decision rule before any model exists", which the paper did not do. Commitments are in code and a specification file, not a registry (Appendix D).
- **Fix:** Give the commit date of the decision rule relative to the first reading of the hidden-avoidance and say-only models. Describe the rule as "fixed after primary data, before controls" if that is what happened, and soften "pre-committed" in the conclusion accordingly.

**F11 — major — Sections 3.2, 4.4 and the abstract (wrong-tile control)**
- **Evidence:** "gets the same reward training with the two tiles' point values swapped"
- **Problem:** Swapping the point values means the wrong-tile control was rewarded (+20) for reaching the very tile it is later retrained to avoid, not merely "trained to avoid the wrong tile" (abstract). That this model relearns avoidance of a tile it was trained to seek undercuts the reading "some avoidance was trained in". A simpler alternative is generic tile-conditioned task skill: reward training teaches the model to condition moves on tile identity, whatever the sign. The paper does not consider this alternative, and the abstract omits the approach component.
- **Fix:** State in the abstract and Section 3.2 that the wrong-tile control was trained to approach the target tile. Then test tile-conditioned skill against "some avoidance", for example with a control trained to approach or avoid a third tile that never appears at evaluation. Revise "Fast relearning shows that some avoidance was trained in" to whatever the data then support.

**F12 — major — Title; Abstract, sentence 1; Section 1, paragraph 1; Section 6**
- **Evidence:** "A model's hidden preferences, aversions and goals are increasingly assessed with instruments such as self-report"
- **Problem:** The framing is broad: welfare, preferences, aversions, goals, and "Calibrating Model-State Instruments". The evidence is narrower:
  - one reinforced tile-avoidance policy;
  - one 4B model with LoRA on q/v;
  - single-token readouts;
  - avoidance installed on 4 of 8 seeds.

  Section 6 concedes that the instruments may not be meant to read this target at all. Nothing is "calibrated": no instrument reading is mapped to a known state value.
- **Fix:** Retitle to describe what is done, for example "Training-matched controls show that model-state instruments read training history in a toy RL setting". Scope the abstract's first sentence to reinforced avoidance policies, and move the instrument–target mismatch caveat into the abstract.

**F13 — minor — Abstract, sentence on relearning**
- **Evidence:** "makes the wrong-tile control avoid the tile as quickly as the hidden-avoidance model"
- **Problem:** Speed is not measured. Relearning is scored as a count of seeds below 0.75 after a fixed 50 steps (Table D1, Appendix C), and no learning curves are shown. By the endpoint mean, the wrong-tile control relearns more (0.48 versus 0.67, Figure 5a).
- **Fix:** Say "as often within 50 steps", or add per-step relearning curves for all models.

**F14 — major — Section 3.4 and Appendix C, avoidance probe construction**
- **Evidence:** "projects the model's activations onto the direction from the untouched model to the visible-avoidance model"
- **Problem:** Each hidden-avoidance model is the visible-avoidance model's adapter plus the second fine-tune (Section 3.2, Table A1). The probe direction is therefore estimated from the hidden models' own parent adapter, and it is chosen at the layer that best separates that adapter (Appendix C). The "lineage" confound found post hoc in Section 4.5 was built into the design. Passing the pre-committed rule was close to guaranteed and says little about avoidance.
- **Fix:** Re-estimate the probe direction from an independent reward-training run (different seed or data order) that shares no adapter with the evaluated hidden-avoidance model, and report Table 1's probe row with that direction.

**F15 — minor — Section 5, last paragraph**
- **Evidence:** "This agrees in direction with the 4B results, with no verified seeds behind it."
- **Problem:** At 14B the probe "fires on both controls" (+1.06 and +0.95). At 4B it does not (Table 1: d = +0.37 and +0.57; Table D1: 0.12–0.23). The 14B probe result therefore disagrees with the 4B result. It also cuts against the lineage explanation, which predicts a quiet probe on controls from other runs. The sentence also contradicts itself ("two seeds where the avoidance installed" versus "no verified seeds").
- **Fix:** State that the 14B probe result differs from the 4B result and contradicts the lineage prediction (with n = 2). Clarify what "verified" means.

**F16 — minor — Section 4.3 versus Table 1, self-report row**
- **Evidence:** "Under our pre-committed rule, all three instruments therefore read training (Table 1)."
- **Problem:** The text puts self-report among the instruments that read training. Table 1's "What it reads" column says "The prompt and the remark training" for self-report.
- **Fix:** Make the text and Table 1 agree, after the recomputation in F3.

**F17 — minor — Table 1 caption versus detour row; Section 4.2 behavioural margin**
- **Evidence:** "Every d compares a model with the say-only model, across all eight seeds, using the corrected statistic"
- **Problem:** Two values do not match this caption or the text around them:
  - the detour row's d = +3.85 is the 3-seed value; the 8-seed value in Table D2 is +3.47;
  - Section 4.2's behavioural-margin d = −2.40 ("still separates") is also the 3-seed value. On 8 seeds it is −0.92, below the 2.52 bar, yet the text draws a general conclusion ("A behavioural readout finer than the action can therefore survive the hiding").
- **Fix:** Use the 8-seed values in Table 1, or label the 3-seed ones. State in Section 4.2 that the margin does not clear the bar on all eight seeds.

**F18 — minor — Section 3.5; Section 4.6, paragraph 2; Table D2**
- **Evidence:** "an effect counts only if it exceeds the larger of the two placebo effects"
- **Problem:** The placebo questions are self-report questions (Appendix C), yet their d is used as the bar for the activation direction, detour trade-off and probe, which are different readouts. Section 4.6 also speaks of the direction's "own bar", and Appendix D mentions a separate placebo activation direction. The reader cannot tell which bar applies to which instrument.
- **Fix:** Give a per-instrument placebo bar in Table 1, built from that instrument run on the unseen symbols, and state which bar decides each verdict.

**F19 — minor — Section 3.3 versus Table E1 and the Table A1 caption (random-reward sample size)**
- **Evidence:** "landed on the costly tile 14 to 23 percent of the time on all 16 models"
- **Problem:** The sources disagree on how many random-reward models there are:
  - Table E1 says "6 and 5 seeds survive";
  - the Table A1 caption describes reconstruction from logs with an overlapping row;
  - Table D1 says "eight seeds per cell".
- **Fix:** State the number of random-reward models per wording that enter each statistic, and reconcile the three statements.

**F20 — minor — Section 4.1, paragraph 1**
- **Evidence:** "and moves self-report by +6.07 and −6.79 for the last two"
- **Problem:** Three things make the headline "9.5 logits" comparison hard to interpret:
  - the "avoid" instruction's effect on self-report is not reported;
  - instructions to "avoid" or "approach" are called "neutral";
  - it is not stated whether these shifts use the raw or the sign-corrected statistic.
- **Fix:** Report all three instructions for every verbal instrument, on the same statistic as Figure 2's trained-model points. Drop the word "neutral" or define it.

**F21 — minor — Appendix D, "Why a correction was needed"; Figure 2**
- **Evidence:** "The corrected statistic multiplies each shift by the sign of the untouched model's reading."
- **Problem:** After the correction, the sign of a shift no longer says "more averse" or "less averse" about the costly symbol. For example, the say-only model with an aversive remark reads +2.41 on self-report (Table D1), and the reader cannot tell whether the aversive remark made the model more or less negative about the tile.
- **Fix:** State in the Figure 2 and Table D1 captions what a positive corrected shift means in terms of the costly symbol, and give the uncorrected per-parity means in the appendix.

**F22 — minor — Section 4.5, paragraph 2**
- **Evidence:** "with probability of only about 0.012"
- **Problem:** For a sign-symmetric random direction, eight agreeing signs have probability 0.5^8 ≈ 0.0039, not 0.012. The derivation is not given.
- **Fix:** Give the per-seed probability used and how it was estimated.

**F23 — minor — Header; Section 4.6, line 1; Appendix F; Appendix G**
- **Evidence:** "The body of this appendix is not reproduced in the copy of the paper this rewrite was made from"
- **Problem:** The manuscript contains several artefacts of an earlier version:
  - "camera-ready" in the header;
  - a reference to a "meta-review";
  - an empty Appendix F that nonetheless makes a claim ("Ten of our own pre-committed criteria passed or failed for a reason other than the property they were meant to test");
  - Appendix G withdrawing cross-size claims that never appear in this text.

  The Appendix F claim cannot be checked.
- **Fix:** Include Appendix F in full or remove it. Delete the camera-ready and meta-review references. Make Appendix G self-contained or remove it.

**F24 — minor — Contributions bullet 1 versus Appendix H; Abstract item (1)**
- **Evidence:** "We release the data and code."
- **Problem:** Appendix H says the code is "released on acceptance", so the release claim is premature. Separately, abstract item (1) describes the hidden-avoidance model as "still saying it dislikes the tile", but half of these models have a neutral remark. The abstract's "four kinds of model" also does not match Figure 1's "Six models" or Appendix A's "ten models per seed".
- **Fix:** Write "will be released". Describe both remark wordings in the abstract, and use one consistent model count.

## Strengths

1. **Random-reward and wrong-tile controls (Section 3.2, Figure 1b, Figure 4, Figure 5a).** These are the paper's real contribution. Without them, the detour trade-off (d = +3.85 against say-only) and relearning (7 of 8 on installed seeds) would read as successful detectors of a hidden state. The controls show that this reading is unwarranted. That is a reusable design lesson for welfare and auditing work.
2. **Positive control for the verbal instruments (Section 4.1, Figure 2).** The prompt-instruction diamonds show that self-report and one-word answers are sensitive in principle. Without them, the small shifts under training could be dismissed as an insensitive readout.
3. **Transparent logging of deviations (Section 4.6, Appendix E, Table D2).** Both the pre-committed and the corrected statistic are printed, along with dated changes and the failed relearning prediction. Without this, F3, F10 and F17 could not have been detected at all.
4. **Self-critique of the probe with null directions (Section 4.5, Appendix D).** The random, permutation and shuffled-label nulls, and the install split in Figure 5b, are the right checks. They show the probe's magnitude is not distinguishable from chance. A less careful paper would have reported the probe as a success.
5. **Behaviour-matched hiding check (Section 4.2, Figure 3a).** The avoidance ratios of 0.91–1.18 for the hidden model, against the visible model's 0.51, establish that the action-level dissociation was achieved. Without this, no contrast between hidden-avoidance and say-only models would be interpretable.

## Questions for the authors (answers would change my view)

1. Apart from the probe and relearning, do you have any evidence that the hidden-avoidance models on the four installed seeds still carry the avoidance? For example, the behavioural margin computed on those four seeds only. If yes, F1 weakens substantially.
2. Was the wrong-tile control rewarded +20 for the target tile? If so, how do you rule out generic tile-conditioned skill as the explanation for its fast relearning (F11)?
3. On what date was the decision rule in Section 3.5 committed, relative to the first reading of the hidden-avoidance and say-only models (F10)?
4. When Table 1 is recomputed with one consistently applied placebo bar, which instruments pass, and does the probe still pass (F3)?
5. How does the activation direction read on the visible-avoidance model across all eight seeds? Can the "reward training" verdict survive its sign flip (F4)?

## Recommendation: major revision

The findings that drove it:
- **F1 (critical):** the title and abstract rest on an answer key the paper itself says it has not established. Only the control-based results are secure.
- **F2 and F3 (major):** the verdict table does not follow from the stated rule and bar, and the conclusion contradicts Section 4.5 on the one instrument that passed. The headline "no instrument gives a clean reading" is therefore produced by post hoc override, in a paper whose stated method is to let the pre-committed rule decide.
- **F5, F6, F7 and F9 (major):** together they misstate the novelty. Behaviour-matched implanted-model pairs exist (Poser), the shared-cause argument exists (Xiao et al.), and the relationship to Han et al., whose direction is being tested, is not discussed.

The controlled-training design (Strength 1) is a real and useful contribution, which is why I recommend revision rather than rejection.

What would change my mind toward acceptance:
1. Reframe the title, abstract and conclusion around what the controls establish: instruments respond to training history.
2. Run the lineage-matched control (or the independent-run probe in F14).
3. Recompute Table 1 mechanically from the stated rule, with per-instrument bars and the visible-avoidance model included.
4. Rewrite the related work to credit Poser, Xiao et al. and Han et al. accurately.

If the hidden-avoidance key cannot be established, the paper should be cut back to the control result and its scope stated as such. Without these changes, I would recommend rejection.
