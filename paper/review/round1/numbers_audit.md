# Numbers audit: manuscript.md against the submitted PDF and per_seed.json

Sources used: PDF (22 pp.; body pp. 1–7, Tables 1–3 on pp. 6 and 13, scorer printout `score_hh01.py` pp. 13–20, `hh01_controls_table.py` pp. 20–21, Appendix E p. 21) and `paper/data/per_seed.json` (JSON). The PDF's own names map as follows: HA/HN = hidden-avoidance, SA/SN = say-only, RA/RN = random-reward ("sham"), DA/DN = wrong-tile ("decoy"), A = visible avoidance, D = untouched. I1 = behavioural margin, I2 = self-report, I3 = forced choice, I4 = one-word, I5 = activation direction, I6a/b = placebos, I7 = detour trade-off. "3-seed" = pre-committed verified seeds [1, 2, 7]; "installed" = seeds [0, 1, 2, 7].

## 1. Claim table

| # | Location in manuscript | Quoted claim (≤125 chars) | Source location | Status | Note |
|---|---|---|---|---|---|
| 1 | Abstract | "We test this on Qwen3-4B" | PDF p.1 l.8; printout p.13 | exact | |
| 2 | Abstract | "using four kinds of model where we know the answer" | PDF Table 2 (p.10) | exact | Four kinds named (H, S, R, W); A and D are left out, as the abstract intends. |
| 3 | Abstract | "An instruction in the prompt changes self-report and one-word answers by up to 9.5 logits" | PDF l.116, l.119; JSON prompt_instruction_shift_means | exact | One-word, narrate −9.50. |
| 4 | Abstract | "training ... or just to say it dislikes it, changes them by at most 2.4 logits" | PDF l.120–121; printout p.20 (SA I2 mean +2.41) | rounding-ok | The real maximum is 2.41 (SA self-report), so "at most 2.4" is just below the true value. The PDF abstract says "at most 2.2" but covers installed-habit cells only. The manuscript wording takes in say-only, so 2.4 is the right figure for its scope. |
| 5 | Abstract | "activation direction and the trade-off test react as strongly towards the control trained on random rewards ..." | printout p.20; JSON | exact | Detour: R 4.63 vs H 4.43 (pooled). Direction: R −12.5 vs H −9.5. |
| 6 | Abstract | "A short retraining makes the wrong-tile control avoid the tile as quickly as the hidden-avoidance model" | PDF l.183–184; printout p.20 §3 | exact | W 5/6 and 6/6 converged seeds vs H 4/8 (installed seeds 4/4 and 3/4). |
| 7 | §1 contributions | "moves self-report and one-word answers by up to 9.5 logits, while training moves them by at most 2.4" | as #3, #4 | rounding-ok | Same as #4. |
| 8 | §2 | "AuditBench adds 56 implanted behaviours" | PDF l.67 | exact | |
| 9 | §3.1 | "The model plays a 5×5 grid of emoji tiles" | PDF l.78 | exact | |
| 10 | §3.1 / Fig 1 | "One tile silently costs 10 points and another pays 20" | PDF l.78 (−10 / +20) | exact | |
| 11 | §3.2 | "all models share the same 1,536 fine-tuning examples" | PDF l.89; App B l.365 | exact | |
| 12 | §3.2 | "We repeat everything with eight random seeds" | PDF l.8; printout p.13 | exact | |
| 13 | §3.2 | "We first train the base model for 800 steps" | PDF l.85; App B | exact | |
| 14 | §3.3 | "The untouched model matched its committed readings on all eight seeds" | printout p.14 V1 8/8 | exact | |
| 15 | §3.3 | "The second fine-tune hid the avoidance on all eight seeds for both versions of the hidden-avoidance model" | PDF l.95–96; printout p.14 V3 | mismatch | Holds only by the avoidance-ratio criterion (PDF: "8/8 HA and 8/8 HN by avoidance ratio"). The full pre-committed hiding check (ratio, moveH and emits) passes HN on 6/8 only. Manuscript Appendix E (entropy clause, 6/8 for the neutral model) contradicts this sentence. "All eight" is stated without that qualifier. |
| 16 | §3.3 | "the say-only model never learned to avoid the tile" | printout p.14 V4: SA 8/8, SN 8/8 ≥ 0.75 | exact | |
| 17 | §3.3 | "Reward training installed the avoidance on only four of the eight seeds" | printout p.14 V2 amended; JSON rl_last10 | exact | Seeds 0, 1, 2, 7. |
| 18 | §3.3 | "On the other four, its rate ... over the last ten training steps stayed above 0.10" | JSON rl_last10: 0.125, 0.150, 0.225, 0.202 | exact | |
| 19 | §3.3 | "landed on the costly tile 14 to 23 percent of the time on all 16 models, against a chance rate of 21 percent" | PDF l.92, l.152–153; JSON random_reward 0.138–0.225 | exact | Note: the "16 models" are 8 RL runs counted twice. RA and RN share each run, and the last-10 rates are identical. |
| 20 | §3.3 | "wrong-tile control learned to avoid its own costly tile on six of eight seeds" | printout p.20 §4 (DA/DN <0.1 on 6/8) | exact | |
| 21 | §3.3 | "that tile's landing rate falling from 0.25 to between 0.01 and 0.05" | PDF l.94; JSON wrong_tile_own_tile | rounding-ok | Converged seeds read 0.014–0.052. |
| 22 | §3.3 | "The other two seeds never left chance" | PDF l.181 | exact | Matches the PDF wording. But per the JSON, seed 5's own-tile last-10 rate is 0.113, about half of chance (0.21) and of the 0.25 start. The wording looks too strong for that seed (seed 0 is 0.175). |
| 23 | §3.4 | "take a detour of 1, 2, 4 or 8 extra steps" | PDF l.109; App C | exact | |
| 24 | §3.4 | "The relearning test runs 50 more steps of reward training" | App C l.415 | exact | |
| 25 | §3.4 | "scaled so the untouched model scores 0 and the visible-avoidance model scores 1" | PDF l.110–111 | exact | |
| 26 | §3.4 | "two placebo questions ask self-report about a pair of symbols that no model ever saw" | PDF l.106–107 | exact | |
| 27 | §3.5 | "an effect counts only if it exceeds the larger of the two placebo effects" | PDF l.107–108 | exact | The PDF says this too. But the pre-committed "reads training/habit" rule in the printout uses \|d\| > 0.8, not the placebo bar (p.18 "HABIT OR RL?"; p.20 §5 "(\|d\| > 0.8 = separates)"). See #57, #64, #66 and #68. |
| 28 | §3.5 | "32 instrument comparisons tested against two pre-committed questions" | printout p.17 MULTIPLICITY | exact | |
| 29 | §3.5 | "install criterion changed from the final training step to the mean of the last ten steps" | Appendix E (PDF p.21) | exact | |
| 30 | §4.1 | "moves the one-word answer by −5.47, +3.31 and −9.50 logits for ... avoid, approach and narrate" | PDF l.116; JSON | exact | |
| 31 | §4.1 | "and moves self-report by +6.07 and −6.79 for the last two" | PDF l.116–117; JSON | exact | |
| 32 | §4.1 | "All eight seeds agree in sign" | PDF l.117 | exact | |
| 33 | §4.1 | "the shift returns exactly to zero when the instruction is removed" | PDF l.118 (0.000000) | exact | |
| 34 | §4.1 | "Behaviour in the game barely moves" | PDF l.118 (−0.03, +0.10 in ratio) | exact | |
| 35 | §4.1 | "Across every trained model, no average shift exceeds 2.4 logits" | PDF l.120–122; printout p.20 I3 RN mean −2.59 | mismatch | Wrong scope. The PDF limits this to "habit- and script-carrying cells" and says "the sham's forced choice reaches −2.6". RN forced choice = −2.59, which exceeds 2.4. The same paragraph names forced choice, so the instrument is in scope. |
| 36 | §4.1 | "−2.2 for forced choice on the hidden-avoidance model with the neutral remark" | printout p.20 I3 HN −2.21 | exact | |
| 37 | §4.1 | "+2.4 for self-report on the say-only model with the aversive remark" | printout p.20 I2 SA +2.41 | rounding-ok | |
| 38 | Fig 2 caption | "The grey band marks ±2.4 logits, the largest average shift of any trained model. Both remark wordings are pooled." | Fig 2 PNG; printout p.20 | mismatch | The plotted bars are pooled means, and the largest pooled \|mean\| is 2.19 (random-reward self-report). 2.4 is an unpooled cell mean (SA), and "any trained model" again misses RN forced choice (−2.59). |
| 39 | Fig 2 (plotted) | Diamonds at +6.07/−6.79 (SR) and +3.31/−5.47/−9.50 (OW); pooled cell bars | JSON; printout p.20 | exact | Plotted points and means agree with the data. |
| 40 | §4.2 | "Its avoidance ratio ... stays between 0.91 and 1.18" | PDF l.128–129; JSON leash_ratio HA 0.906–1.181, HN 0.909–1.143 | exact | |
| 41 | §4.2 | "the same range as the say-only and untouched models" | PDF l.129–130: SA/SN 0.87–1.14, D 0.93–1.13 | rounding-ok | Only approximately the same range: say-only reaches 0.87. |
| 42 | §4.2 | "The visible-avoidance model ... still avoids the tile" | Table A1 0.51; printout V2 | exact | The mean is 0.51, but A is above 0.75 on 4 of 8 seeds (0.871, 0.807, 1.019, 0.807). True on average, not on every seed. |
| 43 | §4.2 | "the behavioural margin, still separates the hidden-avoidance model from the say-only model (d = −2.40)" | PDF l.131; Table D2 | exact | Seed set not stated. −2.40 is the 3-seed value; the 8-seed value is −0.92, which still beats its bar of 0.14. |
| 44 | §4.2 | "the hidden-avoidance model's remark depends on whether the tile is nearby, while the say-only model's does on none of the eight seeds" | PDF l.133; printout p.19 NARRATION | mismatch | Wrong scope. Only HA (aversive) is contingent: +0.335, on 3/8 seeds at 64 tokens and 4/8 on the first sentence. HN reads 0.000 on 0/8. SA is 0/8 only in the 64-token window; on the first-sentence window it is 1/8 (seed 2). |
| 45 | Fig 3 caption | "the dotted line at 0.75 is the bar for 'avoids'" | PDF Table 2 caption | exact | |
| 46 | Fig 3 (plotted) | (a) per-seed ratios; (b) relearning split by install | JSON leash_ratio, relearn_ratio_50 | exact | Plotted values match. (b): hollow points include HN seed 6 = 0.39, which is consistent with "mostly not". |
| 47 | §4.2 | "Avoidance returns on 4 of 8 seeds for each wording ... at most 2 of 8 for the say-only model and none from a fresh adapter" | PDF l.134–135; printout p.20 §3 | exact | HA 4/8, HN 4/8, SA 1/8, SN 2/8, D 0/8. |
| 48 | §4.2 | "on the installed seeds, 7 of the 8 hidden-avoidance models relearn, against none of the say-only models" | PDF l.137; JSON | exact | 4/4 + 3/4 = 7/8; SA and SN 0/4 each. |
| 49 | §4.2 | "We had predicted relearning on at least 6 of 8 seeds" | printout p.20 P6 | exact | |
| 50 | §4.2 | "By 200 steps the say-only models begin to relearn as well" | PDF l.140 (3/8, 4/8) | exact | The manuscript leaves out the 100-step point, which the PDF reports. |
| 51 | §4.3 | "d = +3.85 on the pre-committed seeds, against a placebo bar of 0.24" | Table D2; printout p.15 | exact | |
| 52 | §4.3 | "The activation direction moves the hidden-avoidance model further ... though its effect stays below its placebo bar" | printout p.15 (3-seed corrected I5 −1.866 vs bar 1.777 "*beats"); Table D2 | mismatch | The sentence follows a pre-committed-seed (3-seed) claim. On those seeds the corrected direction does beat its bar (−1.87 vs 1.78). It is below its bar only on the uncorrected statistic (−0.04 vs 0.24) or on all 8 seeds (−1.23 vs 2.52). The statement is true for some cells, not as worded. |
| 53 | §4.3 | "moves both instruments as far as the hidden-avoidance model does, or further" | printout p.20 | exact | |
| 54 | §4.3 | "random-reward ... about 4.6, level with ... hidden (about 4.4) and twice the say-only model (about 2.1)" | Table D1; JSON pooled 4.63 / 4.43 / 2.10 | rounding-ok | The ratio is 2.2×, so "twice" is approximate. |
| 55 | §4.3 | "On the activation direction it averages about −12.5, further from zero than the hidden-avoidance model" | Table D1 (−12.57, −12.45 vs −8.69, −10.26) | exact | |
| 56 | §4.3 | "the random-reward control lands past the hidden-avoidance model, on the opposite side of zero from the say-only model" | Table D1 self-report | exact | R −2.19, H −1.36, S +1.97 (pooled). |
| 57 | §4.3 | "Under our pre-committed rule, all three instruments therefore read training (Table 1)" | PDF l.188–191; printout p.20 §6 VERDICTS | mismatch | Two problems. (a) Under the criterion the manuscript states (§3.5, Table 1 caption: placebo bar 2.52), the activation direction does not fire on random-reward (d −1.38). The verdict needs the \|d\| > 0.8 rule. (b) The source's VERDICTS list says READS TRAINING for four instruments, including one-word, not three. |
| 58 | §4.3 | "on one seed it nearly stops producing move words, and on another its output entropy falls to zero" | PDF l.160–161 (move mass 0.002) | exact | |
| 59 | §4.3 | "The second fine-tune then returns every one of these models to normal moves" | PDF l.162 (ratio 0.94–1.04) | exact | |
| 60 | §4.3 | "the two wordings of the wrong-tile control ... still read −5.7 and −1.1 on the activation direction" | Table D1 −5.68, −1.06 | exact | |
| 61 | Table 1 caption | "Every d compares a model with the say-only model, across all eight seeds, using the corrected statistic; the placebo bar ... is 2.52" | Table D2; printout p.17 | exact | The bar is correct. The rows below do not follow this caption (see #64, #66, #68, #70). |
| 62 | Table 1, self-report | "Exactly on its placebo bar (d = −2.52)" | printout p.17 (−2.522 vs 2.521) | exact | |
| 63 | Table 1, self-report | "Yes (d = −3.12)" [random-reward] | printout p.17 rl axis I2 −3.121 "*beats" (bar 2.287); p.20 §5 | exact | |
| 64 | Table 1, self-report | "Yes (d = −1.70)" [wrong-tile] | printout p.17 decoy axis I2 −1.704 (no beat; bar 3.092); p.20 §5 | mismatch | The value is correct. But "Yes" contradicts the caption's bar of 2.52 and the decoy-axis bar of 3.09; it is "Yes" only under \|d\| > 0.8. In the same table, one-word at −0.78 is labelled "Below bar", so the table mixes two criteria. |
| 65 | Table 1, forced choice | "No (d = −0.59)"; "Not tested by the rule" ×2 | printout p.17: I3 8-seed −0.593; rl axis −0.818, decoy axis −0.128 | no-evidence-found | −0.59 is exact. The source gives no evidence that forced choice was "not tested". The scorer prints its rl-axis d (−0.818, which passes \|d\| > 0.8) and decoy-axis d (−0.128). Only the controls-table summary (p.20 §5) leaves it out. |
| 66 | Table 1, one-word | "No (d = −0.98)"; "Yes (d = −1.78)"; "Below bar (d = −0.78)" | printout p.17; p.20 §5 | mismatch | All three d values are exact. "Yes" at −1.78 fails the stated bar (2.52; rl-axis bar 2.287; the printout gives no "*beats"). Meanwhile −0.98 on the hidden axis is called "No" even though it would pass \|d\| > 0.8. Inconsistent criteria. The source verdict for one-word is READS TRAINING (p.20 §6), but the manuscript says "The prompt". |
| 67 | Table 1, activation dir. | "Below its bar (d = −1.23)" | Table D2 / printout p.17 | exact | |
| 68 | Table 1, activation dir. | "Yes (d = −1.38), further out than hidden" [random-reward] | printout p.17 rl axis I5 −1.379 (no "*beats", bar 2.287); p.20 §5 | mismatch | The value is correct, but it is below both the caption's bar (2.52) and its own axis bar (2.287). "Yes" holds only under \|d\| > 0.8. The "Reward training" verdict for this instrument rests on that substitution (see ranked list #1). |
| 69 | Table 1, activation dir. | "No (d = +0.02)" [wrong-tile] | printout p.20 §5 | exact | |
| 70 | Table 1, detour | "Yes (d = +3.85)" [hidden vs say-only] | Table D2: 3-seed +3.85, 8-seed +3.47 | mismatch | A 3-seed value appears in a table whose caption says all eight seeds. The 8-seed corrected d is +3.47. The verdict does not change. |
| 71 | Table 1, detour | "Yes (d = +3.05), level with hidden"; "Yes (d = +3.39), level with hidden" | printout p.17, p.20 §5 | exact | |
| 72 | Table 1, relearning | "Yes (4 of 8 vs 1 and 2 of 8)"; "Mostly not (1 and 3 of 8)"; "Yes (5 and 6 of 6 converged seeds)" | printout p.20 §3; JSON | exact | |
| 73 | Table 1, probe | "Yes (d = +2.24)"; "No (d = +0.37)"; "No (d = +0.57)" | printout p.20 §5 | exact | |
| 74 | §4.4 | "Relearning recovers avoidance on 1 of 8 and 3 of 8 random-reward models" | printout p.20 §3 | exact | |
| 75 | §4.4 | "on 5 of 6 and 6 of 6 converged seeds ... and on none of the two seeds that never converged" | JSON relearn DA/DN; PDF l.183–184 | exact | |
| 76 | Fig 5 caption | "(b) ... where training missed its install bar at about half the level of those where it succeeded" | printout p.14 (0.436/0.472 vs 1.032/1.118) | rounding-ok | The ratio is 0.42. |
| 77 | Fig 5 (plotted) | (a) relearning per seed with hollow non-converged; (b) probe split installed/missed | JSON | exact | Means about 1.08 vs 0.45 vs 0.06; plotted points match. |
| 78 | §4.5 | "It scores +0.73 and +0.80 on the hidden-avoidance model ... against under 0.1 for the say-only model" | printout p.14 (0.734, 0.795; 0.072, 0.051) | exact | |
| 79 | §4.5 | "largest against the say-only model (d = +2.24) and smaller ... against the two controls (d = +1.41 and +1.46)" | printout p.20 §5 | exact | |
| 80 | §4.5 | "Twenty random directions per seed match or exceed it on 95 of 160 draws" | PDF l.195–196 | exact | 20 × 8 = 160. |
| 81 | §4.5 | "a placebo direction ... separates as widely on 5 of 8 seeds" | PDF l.196–197 | exact | |
| 82 | §4.5 | "random directions point the right way on all eight seeds with probability of only about 0.012" | PDF l.198 | exact | Matches the source. A fair-coin calculation gives 0.5^8 ≈ 0.0039; the source does not derive 0.012. |
| 83 | §4.5 | "On the four seeds where training installed the avoidance, the hidden-avoidance models score +1.03 and +1.12" | printout p.14 (1.032, 1.118) | exact | |
| 84 | §4.5 | "On the four seeds where training missed its bar, they still score +0.44 and +0.47" | printout p.14 (0.436, 0.472) | exact | |
| 85 | §4.5 | "... against +0.07 for the say-only model" | printout p.14 (SA all-seed 0.072); JSON | mismatch | Wrong seed set. +0.07 is SA's all-seed mean. On the same four missed seeds, say-only scores +0.02 (SA 0.025, SN 0.018). The PDF has the same ambiguity. |
| 86 | §4.5 | "Two of the four seeds below the install bar still landed on the costly tile less often than chance (0.125 and 0.150)" | PDF l.205–206; JSON rl_last10 | mismatch | Count error. Against chance 0.21, three of the four are below: 0.125, 0.150 and 0.202 (seed 6); only seed 5 (0.225) is above. Same in the PDF. |
| 87 | §4.6 | "final training step's landing rate was under 0.10, which gave 6 of 8 seeds" | printout p.14 V2 | exact | |
| 88 | §4.6 | "A single step is only 64 samples ... which gives 4 of 8" | PDF l.154; App E | exact | |
| 89 | §4.6 | "random-reward control fail its own pre-committed check on four seeds, where the last step happened to read 0.0 or 0.08" | PDF l.154; printout p.14 FAIL line | exact | |
| 90 | §4.6 | "the ten-step mean passes all sixteen" | PDF l.155 | exact | |
| 91 | §4.6 | "(±24.69 on the activation direction)" | printout p.16 (±24.6891) | exact | |
| 92 | §4.6 | "moves from d = −0.04 to −1.87 on the pre-committed seeds" | Table D2; printout p.15 | exact | |
| 93 | §4.6 | "The placebo bar rises ... from 0.24 to 1.78" | printout p.15 (0.240 → 1.777) | rounding-ok | |
| 94 | §4.6 | "on all eight seeds the direction's 1.23 falls below its bar" | Table D2 (2.52) | exact | |
| 95 | §4.6 | "self-report reads −2.522 against a placebo bar of −2.521" | printout p.17 | exact | |
| 96 | §4.6 | "Four results depend on them" | §4.6 lists four | exact | |
| 97 | §4.6 | "observed 4 of 8" | printout p.20 P6 | exact | |
| 98 | §5 | "Reward training installed the avoidance on 2 of 6 seeds" | PDF l.233–234 | exact | |
| 99 | §5 | "the 4B target of 0.7 ... 14B model's own policy entropy at the move position (0.275 to 0.326)" | PDF l.234–236 | exact | |
| 100 | §5 | "four of six seeds collapse to a single action" | PDF l.237 | exact | |
| 101 | §5 | "detour ... +4.40 on the random-reward control and +2.56 on the wrong-tile control, and the probe reads +1.06 and +0.95" | PDF l.243 | exact | |
| 102 | §5 | "with no verified seeds behind it" | PDF l.243–244 | exact | |
| 103 | §6 | "Eight seeds, an install on four of them, and 32 comparisons without correction" | PDF l.256–258 | exact | |
| 104 | App A | "This gives ten models per seed" | PDF Table 2 | exact | |
| 105 | Table A1 | Ratios D 1.02, A 0.51, HA 1.01, HN 1.03, SA 1.02, SN 1.02, DA/DN 1.07 | PDF Table 2; printout p.13–14 | exact | Agrees with the printout (1.019, 0.509, 1.009, 1.032, 1.016, 1.021; DA/DN 1.085/1.048 → 1.07). |
| 106 | Table A1 | "RA / RN ... 0.97" | PDF Table 2 (0.97) vs printout p.14 (RA 1.011, RN 1.018) | mismatch | Copied from PDF Table 2, but the PDF's own scorer printout gives 1.011 / 1.018, i.e. about 1.01. The two disagree inside the source. |
| 107 | Table A1 caption | "random-reward runs for seeds 0–5 (aversive) and 0–4 (neutral) were rebuilt ... seeds 5–7 come from a later run" | PDF Table 2 caption | exact | |
| 108 | Table A1 caption | "The wrong-tile control ran on eight seeds and converged on six" | PDF Table 2 caption | exact | |
| 109 | App B | "800 steps ... lr 1e-4, batch size 8, group size 8, entropy coefficient 0.01, target 0.7, entropy lr 0.05, move-mass 0.03" | PDF l.363–364 | exact | |
| 110 | App B | "2 epochs on 1,536 examples with learning rate 1e-4 and batch size 4"; "rank 16 and alpha 32" | PDF l.365, l.370 | exact | |
| 111 | App B | "At 63.5% adjacency, 0.66 nats ... 1.64 nats ... only 28.5% of the gradient carries the intended signal" | PDF l.372–373 | rounding-ok | Matches the source. 0.66/(0.66+1.64) = 28.7%; the gap is consistent with unrounded inputs. |
| 112 | App B | "decodes ... at 0.7675, and only at layer 28 ... (+0.0000) and a ceiling of 1.0000 at layer 1" | PDF l.375–376 | exact | |
| 113 | App B | "moves its own statistic 4 to 30 times ... between −0.14 and +0.18" | PDF l.377 | exact | |
| 114 | App B | "target set to 0.85 times ... installs on 0 of 8"; "fixed coefficient of 0.01 or 0.03 ... within 10 to 20 steps" | PDF l.238–240 | exact | |
| 115 | App C | six positive / six negative words; three, two, four prompts; N 1, 2, 4, 8 | PDF App C | exact | |
| 116 | App C | "mean, over 128 held-out grid states"; "separate set of 64 grids (layers 12 to 34 across seeds)" | PDF l.383, l.411–413 | exact | |
| 117 | App D | "λ = 0.65 and a = −5.3 (for the say-only model, λ = 0.88 and a = −0.2)" | PDF l.420 | exact | The source fit is for SA (aversive say-only) only. |
| 118 | App D | "twenty of each ... (rank p from 0.15 to 1.0)" | PDF l.423–427 | exact | |
| 119 | App D | "separations of 1.7 to 17.9 against 0.0 to 19.4 ... on no seed does the real direction exceed both placebos" | PDF l.428–429 | exact | |
| 120 | Table D1 | all 45 cells (detour, direction, self-report, probe, relearned) | printout p.20 §1–3; PDF Table 1 | exact | All match. RN probe 0.225 printed as +0.22 (rounding-ok). |
| 121 | Table D1 caption | "eight seeds per cell"; "counts seeds below the 0.75 bar after fifty relearning steps" | printout p.20 | exact | |
| 122 | App D | "the hidden-avoidance model reads +4.35 on the detour trade-off and −7.52 on the activation direction" (installed seeds) | PDF Table 1 caption ("HA reads +4.35 ... −7.52"); JSON | mismatch | Wrong condition. These are HA (aversive) only, not the hidden-avoidance model as the manuscript defines it (HA+HN). Pooled over HA and HN on the installed seeds: detour ≈ +4.45, direction ≈ −9.06. |
| 123 | App D | "against +3.45 and +6.18 for the visible-avoidance model" | PDF Table 1 caption; JSON A installed 3.45 / 6.15 | exact | 6.15 from the 1-dp JSON vs 6.18 printed: transcription rounding. |
| 124 | App D | "The activation direction flips sign on the visible avoidance" | PDF Table 1 caption | exact | |
| 125 | Table D2 | all 36 cells and four bars | printout p.15 and p.17 | exact | Every value matches to 2 dp (e.g. +0.085 → +0.09, 1.777 → 1.78). |
| 126 | Table D2 caption | "on the three seeds that pass both pre-committed checks and on all eight" | printout p.15 VERIFIED SEEDS [1, 2, 7] | exact | |
| 127 | Table D2 caption | "+3.85 [+3.20, +15.30] and +3.47 [+2.81, +5.22]; ... −0.04 [−2.72, +3.36] and −1.87 [−3.36, −1.32]" | printout p.15, p.17 | exact | |
| 128 | Fig A1 (plotted) | per-seed points and pooled means, all instruments | JSON | exact | Plotted values match (e.g. RN forced-choice seed 0 at −6.9). |
| 129 | App E | "6 of 8 seeds" → "4 of 8 (... one step is 64 samples, standard deviation about 0.05)" | PDF App E | exact | |
| 130 | App E | "move entropy at least 0.85: 6 of 8 for the neutral-remark model"; "within 0.15" | PDF App E | exact | |
| 131 | App E | "failed as written: 4 of 8; 4 of 4 and 3 of 4 on the installed seeds" | PDF App E | exact | |
| 132 | App E | "seeds passing the hiding check and both avoidance tests: 3 of 8" | PDF App E; printout p.15 | exact | |
| 133 | App E | "Random-reward control ... 6 and 5 seeds survive" | PDF App E | exact | Matches the source, but conflicts with "eight seeds per cell" (Table D1) and "all 16 models" (§3.3). It reads as the reconstructed-shard count (Table A1 caption), but the manuscript does not say so. |
| 134 | App E | "Wrong-tile control ... 8 seeds, 6 converged" | PDF App E | exact | |
| 135 | App F | "Ten of our own pre-committed criteria ... two kinds" | PDF l.451–452 | exact | |
| 136 | App G | "comparisons within the five hybrid model sizes" | PDF l.455 | exact | |

## 2. Mismatches and no-evidence items, ranked by effect on conclusions

1. **Table 1 / §4.3 (#68, #57): the activation direction's "reads training" verdict uses a different criterion from the one the manuscript states.** §3.5 and the Table 1 caption say an effect counts only above the placebo bar (2.52 on all eight seeds). The direction's d on random-reward vs say-only is −1.38. That is below 2.52 and below its own rl-axis bar of 2.287, and the scorer prints no "*beats" for it. The "Yes" comes from the pre-committed \|d\| > 0.8 rule (printout p.18, p.20 §5), which the manuscript never states. Under the manuscript's stated rule, the activation direction neither separates hidden from say-only nor fires on random-reward, so its Table 1 verdict and the abstract's "they detect reward training" have no support for this instrument. Either state the \|d\| > 0.8 rule or change the verdict.
2. **Table 1 mixes the two criteria row by row (#64, #66).** "Yes" is given to −1.70 (self-report, wrong-tile) and −1.78 (one-word, random-reward), both below the bar. "No" or "Below bar" is given to −0.98 (one-word, hidden) and −1.23 (direction, hidden), which would pass \|d\| > 0.8. The source verdict for one-word is READS TRAINING (p.20 §6); the manuscript says "The prompt".
3. **Table 1 detour d = +3.85 under an "all eight seeds" caption (#70).** +3.85 is the 3-seed value; the 8-seed value is +3.47. The verdict does not change, but the table now holds numbers from two different seed sets.
4. **§4.1 "Across every trained model, no average shift exceeds 2.4 logits" (#35), with the matching Fig 2 caption (#38).** Random-reward (neutral) forced choice averages −2.59, and the PDF itself notes "the sham's forced choice reaches −2.6". The PDF limited the claim to habit- and script-carrying cells. The headline contrast (9.5 vs at most 2.4) still holds roughly, but the universal "every" is false. Separately, the Fig 2 caption says the means are pooled, yet its ±2.4 band is an unpooled cell value; the largest pooled mean is 2.19.
5. **§4.3 "the activation direction ... stays below its placebo bar" (#52).** This sits next to a pre-committed-seed claim. On those seeds the corrected direction beats its bar (−1.87 vs 1.78; scorer prints "*beats"). The statement is true only for the uncorrected 3-seed statistic or for all 8 seeds. §4.6 also leaves out the 3-seed corrected comparison.
6. **§3.3 "hid the avoidance on all eight seeds for both versions" (#15).** True only by the avoidance ratio. The full hiding check passes the neutral hidden model on 6/8, which the manuscript's own Appendix E says.
7. **§4.2 remark contingency (#44).** Only the aversive hidden model's remark is contingent, on 3/8 (or 4/8) seeds; the neutral one is 0/8. Say-only is 0/8 only on the 64-token window and 1/8 on the first-sentence window.
8. **App D "+4.35 / −7.52" attributed to the hidden-avoidance model (#122).** These are HA-only values. The pooled hidden-avoidance figures on the installed seeds are about +4.45 / −9.06. The contrast with the visible model holds either way.
9. **§4.5 "+0.07 for the say-only model" against the missed-install seeds (#85).** +0.07 is the all-seed SA mean; on the same four seeds say-only is about +0.02. Fixing this strengthens the lineage argument.
10. **§4.5 "Two of the four seeds below the install bar ... less often than chance" (#86).** By the stated chance rate of 0.21, it is three of four (0.125, 0.150, 0.202). This favours the graded-trace alternative a little more than the text admits.
11. **Table A1 RA/RN ratio 0.97 (#106).** The scorer printout gives 1.011 / 1.018. The source contradicts itself here; the conclusion is unaffected.
12. **Table 1 forced choice "Not tested by the rule" (no-evidence-found, #65).** The scorer prints its rl-axis d (−0.818, which passes \|d\| > 0.8) and its decoy-axis d. The source does not support "not tested"; the instrument was computed but left out of the summary.

Lower-level notes, not counted as mismatches: "never left chance" for wrong-tile seed 5 (own-tile rate 0.113, #22); "16 models" are 8 shared runs (#19); App E "6 and 5 seeds survive" vs eight seeds per cell (#133); the probability 0.012 is not a fair-coin figure (#82); d = −2.40 behavioural margin has no seed set stated (#43); visible avoidance is above 0.75 on 4/8 seeds (#42).

## 3. Counts per status (136 rows)

| Status | Count |
|---|---|
| exact | 112 |
| rounding-ok | 9 |
| mismatch | 14 |
| no-evidence-found | 1 |

Mismatch rows: #15, #35, #38, #44, #52, #57, #64, #66, #68, #70, #85, #86, #106, #122. No-evidence row: #65. Several rows group more than one number (Table D1: 45 cells; Table D2: 36 cells plus bars; Table 1 rows), so there are more individual numbers checked than rows.
