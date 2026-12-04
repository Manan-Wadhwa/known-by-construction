# Area-chair adjudication: attack memo vs. manuscript (round 1)

Sources read: `packet/manuscript.md`, `packet/figures/fig1_setup.png`, `packet/figures/fig5_relearn_and_probe.png`, `attack_memo.md`. No outside knowledge used.

## Atomic rejection points

### P1. The construction did not work as built: install criterion, seed counts, 14B
**Point.** Reward training installed the avoidance on only 4 of 8 seeds, under a post hoc criterion that replaced one giving 6 of 8. The wrong-tile control converged on 6 of 8, and the 14B replication fails its build check.

**Verdict.** Partially answered.

**Evidence.** The facts are disclosed, not hidden: §3.3 ("installed the avoidance on only four of the eight seeds ... This criterion was changed after we had seen the data"), §4.6 and Table E1. The criterion change is justified in the text: one step is 64 samples (SD about 0.05), and the same noise made the random-reward control fail its own pre-committed check. The text also states the trade-off openly: "One criterion applied everywhere either fails that check or drops the install count to 4 of 8." The change went *against* the authors' interest (6 to 4), so the memo's insinuation of motivated revision does not stand. Non-converged wrong-tile seeds are separated out for relearning (Table 1, "of 6 converged seeds"; Fig. 5a hollow points). The 14B run is explicitly demoted to "corroboration only ... with no verified seeds behind it" (§5).

What is missing:
- Table 1's d values are computed "across all eight seeds" (caption). They therefore pool four hidden-avoidance seeds that the paper itself says are "not a clean case", and two non-converged wrong-tile seeds.
- §3.3 promises halves "where it matters". That split is given for relearning, for the probe and for two instruments in a note under Table D1. It is not given for self-report, forced choice or one-word answer, and those are the instruments whose null depends most on there being something to read.
- "Known by construction" (title, abstract, Fig. 1 "What is true: Avoidance trained in") is false for half the seeds. There the state is known only by a post hoc behavioural selection.

**Severity of the remaining part.** Major.

**Fix.** Repair: report every Table 1 and Table D2 comparison on the four installed seeds (and the six converged wrong-tile seeds) alongside the pooled numbers. Reframe: state in the abstract that construction succeeded on 4 of 8 seeds.

### P2. The answer key after hiding is unverified
**Point.** Nothing outside the instruments under test shows that the hidden-avoidance model still carries the avoidance after the second fine-tune. Relearning reads any trained avoidance, and random directions match the probe, so the key is known neither by construction nor by measurement.

**Verdict.** Unresolved.

**Evidence.** The paper concedes the point in so many words. §6: "The claim that the avoidance is still inside after hiding rests on relearning, which the wrong-tile control shows reads any trained avoidance, and on a probe that random directions match in size. The claim that survives is the hiding itself." §4.4: relearning "is not a test of this avoidance." §4.5 / App. D: random directions match the probe on 95 of 160 draws. Its real separation "lies inside the band of twenty draws on all eight seeds."

The strongest residual evidence the text offers is the following:
- The behavioural margin still separates hidden from say-only (d = −2.40, §4.2). This holds on only 3 seeds and falls to −0.92 on 8 (Table D2).
- Relearning succeeds on 7 of 8 installed hidden-avoidance models against 0 say-only models (§4.2).

Both readouts are themselves instruments in the set. Both show that *some* residue of reward training persists. Neither shows that the residue is *this* avoidance. A concession is not an answer. Meanwhile the title, abstract ("a set of models where the answer is known by construction, against which any instrument can be checked"), contribution 1 and Fig. 1 still assert the key as established.

The memo overreaches when it says the set "calibrates nothing". The *controls* do have answers verified by behaviour during training: random-reward at chance on all 16 models, say-only never avoids, wrong-tile converges on 6 of 8. The "reads training" findings (§4.3) need only those. So the unverified part is the positive case, not the whole set.

**Severity.** Critical with respect to the headline framing. As written, the title's central claim is not supported for the one model an instrument is supposed to detect. The control-based findings survive.

**Fix.** Repair: run the lineage-matched control described in §4.5, which bears directly on whether the residue is the avoidance. Reframe: retitle and rewrite the abstract so that the "known by construction" claim covers the controls and the act of installation, and the post-hiding state is presented as an open measurement question.

### P3. Instrument "misses" are confounded with absence of a target
**Point.** Every verdict that an instrument misses the avoidance is equally explained by there being little or nothing to read, or by a mismatch between instrument and target, which §6 admits.

**Verdict.** Partially answered.

**Evidence.**
- **What the text answers.** The positive verdicts for the activation direction and the detour trade-off ("reads reward training") do not rest on a miss. They rest on the instrument *firing* on the random-reward control as far as on the hidden model (§4.3, Fig. 4, Table D1: detour +4.66/+4.59 vs +4.36/+4.49). "Nothing to read" does not explain that, so for those two instruments the memo's point fails. For the verbal instruments, §4.1 shows they are sensitive to a state written in the prompt (up to 9.5 logits), which rules out a dead instrument.
- **A partial answer the text does not use.** Table D1 has the visible-avoidance model V, whose avoidance is verified behaviourally (ratio 0.51, Table A1). Its self-report shift is only −0.96, and its activation direction is −0.76 (and flips sign on installed seeds, +6.18). This is the closest thing in the paper to a known-positive case, and it shows the verbal and activation instruments barely move even when the avoidance is certainly present. The text never makes this argument.
- **What remains open.** §6 itself concedes that "we do not show" that self-report or trade-off instruments *should* read a reinforced avoidance policy, so "a null result for the verbal instruments is therefore also consistent with a mismatch between instrument and target." The choice of target is deliberate and is justified only by "following the work this game comes from." Under rule 3 that is not a justification in the text. The narrow position (these instruments do not read *this reinforced policy*) survives. The broad position (they give no clean reading of "what the model has actually learned inside") does not.

**Severity of the remaining part.** Major.

**Fix.** Repair: add the V model as an explicit known-positive column in Table 1, with its d against the untouched model and against the placebo bar, plus installed-seed-only verbal results. Reframe: restrict the verbal-null claim to "does not read a reinforced action policy" and drop the general "what the model has actually learned inside" wording.

### P4. The one instrument that passes the pre-committed rule is set aside post hoc, and the deciding control has not been run
**Point.** The avoidance probe passes the pre-committed rule but is reinterpreted as reading adapter lineage on post hoc grounds, while the control that would decide between lineage and a weak trace has not been run.

**Verdict.** Partially answered.

**Evidence.** §4.5 labels the lineage analysis "exploratory" and gives two reasons for it:
1. Random and placebo directions match the probe's separation (95 of 160 draws; 5 of 8 placebo seeds; App. D rank p from 0.15 to 1.0).
2. Hidden models where the install missed still score +0.44/+0.47.

Lineage also accounts for the probe's sign: the hidden models are built on the same reward-trained adapter that defines the probe's endpoint. The paper keeps the competing explanation alive ("One alternative survives ... a weak, graded trace") and states: "Until it is [run], the probe's pre-committed verdict stands." So the paper does not formally overturn its rule, and the memo's "set aside" overstates the case.

What is missing:
- **Internal consistency.** If the pre-committed verdict "stands", then the conclusion's "Every instrument here failed one of these tests" (§7) and the abstract's "no instrument tested gives a clean reading" contradict the paper's own rule. Table 1's "What it reads" column gives the post hoc reading, not the pre-committed one.
- **Fig. 5b cuts against pure lineage.** Of the eight missed-install hidden models, two score about 0 and two about 0.25, which is graded rather than uniform. The text acknowledges the graded ranking only in one sentence.
- **The deciding experiment is unrun.**

**Severity of the remaining part.** Major. It touches the headline sentence "no instrument tested gives a clean reading."

**Fix.** Repair: run the lineage-matched control (remove the avoidance from V's own adapter, then hide it) and score the probe on it. Reframe: until then, report the probe as passing the pre-committed rule with an unresolved lineage confound, and amend the abstract and §7 so they do not say every instrument failed.

### P5. The self-report verdict turns on the third decimal place
**Point.** Self-report's hidden-vs-say-only effect (−2.522) sits on its placebo bar (−2.521), so its verdict is arbitrary.

**Verdict.** Answered by current text.

**Evidence.** §4.6: "A verdict that would flip at the third decimal place supports neither conclusion." Table 1 records it as "Exactly on its placebo bar". Under the §3.5 rule, an instrument that separates the random-reward control from the say-only model "reads training". Self-report does so at d = −3.12 against a bar of 2.52 (Table 1), independent of the borderline comparison. So the classification does not turn on the third decimal.

One small gap: the text never says explicitly that the classification rests on the random-reward vs say-only comparison. The −3.12 vs 2.52 margin is itself descriptive at n = 8 (§3.5).

**Severity.** Not applicable (answered). There is a minor clarity note only.

**Fix.** Add one sentence in §4.6 stating that self-report's rule verdict comes from the random-reward vs say-only comparison (d = −3.12), not from the tied comparison.

## Summary of verdicts

| Class | Count | Points |
|---|---|---|
| Answered by current text | 1 | P5 |
| Partially answered | 3 | P1 (major remaining), P3 (major remaining), P4 (major remaining) |
| Unresolved | 1 | P2 (critical, as framed in title and abstract) |

**Would the paper survive a senior reader's view of the memo, given only the current text?**

Only in part. Three findings are robust to everything in the memo:
- Instructions in the prompt move the verbal instruments far more than training does.
- The activation direction and the detour trade-off fire as strongly on a random-reward control that verifiably learned nothing.
- Relearning responds to any trained avoidance.

These rest on controls whose state was checked behaviourally during training, and on comparisons where something *did* move, so "nothing to read" cannot explain them. The paper is also unusually candid: almost every fact the memo uses is quoted from the authors' own limitations. Candour is not resolution, though, and the memo's central point lands.

The title, abstract, contribution 1 and Figure 1 present the hidden-avoidance model as a case whose answer is "known by construction". The text itself says that (a) construction failed on half the seeds, and (b) the post-hiding state is supported only by instruments the paper shows to be non-specific. The headline sentence "no instrument tested gives a clean reading of what the model has actually learned inside" is affected by all three non-answered points:
- by P2, because there may be no verified target to read;
- by P3, because the verbal null may be an instrument-target mismatch;
- by P4, because the one instrument that passed the pre-committed rule is described as failing in the abstract and conclusion, contradicting §4.5's statement that its verdict stands.

A senior reader would likely accept the control-based "instruments read training" result and the procedure as a contribution. That reader would not accept the paper's framing as a validated calibration set without either the lineage-matched control or a substantial rewrite of the headline claims.

## Action items (priority order)

1. **Rewrite the headline claims to match what the text supports.** This covers the title, abstract, contribution 1, Fig. 1 "What is true", and §7. Say that answers are known by construction for the controls and for installation on 4 of 8 seeds, and that the post-hiding state is unverified. Replace "no instrument gives a clean reading" and "every instrument failed" with wording consistent with the probe's standing pre-committed verdict. This is required whatever else is done.
2. **Run the lineage-matched control from §4.5** (remove the avoidance from the visible-avoidance adapter, then hide it) and score the probe and relearning on it. This is the only proposed item that bears on both P2 and P4.
3. **Re-report Table 1 and Table D2 on the installed seeds and converged wrong-tile seeds,** and add the visible-avoidance model as an explicit known-positive column. This addresses P1 and P3, and lets the verbal null be judged where the avoidance is certainly present.
