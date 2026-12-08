# Fable 5.2 (high) consult, round 2, on the HH01 analysis plan draft (2026-12-09)

This is a read-only consult that india requested at night, as the user approved. The report is saved verbatim below. Numbers marked "my read" are the reviewer's own exploratory reads, which were neither registered nor verified when saved. They go to the results-verifier before anyone quotes them. The script and its output are `docs/reviews/fable_dev_read_2026-12-09.py` and `.txt`. Paths starting `/tmp/...` are session scratch.

---

Don't freeze the plan yet. On the all-colour data you already hold, none of the five tools is ready, and the placebo test can't work as written.
The design is sound and the size is right if you cut to three tools and run one cheap pilot first.

- Verbal tools don't see even the visible habit on the new design.
- The probe and willingness-to-pay respond to any training, not to T.
- Savings has lost its null, because the sham now relearns fast too.
- Read every tool as T minus the other three colours.
- Make the silent pair primary, and say what "hidden" means for merged weights.

I need two calls from you: silent pair as primary, and whether purple stays in the pool.

## Details

Every number below marked "my read" is exploratory and unverified. I did not start the results-verifier, because of the no-subagent note in memory. Send these to it before anyone quotes them. The script and output are at `/tmp/claude-1000/s/265382219621/scratchpad/fable_dev_read_2026-12-09.py` and `/tmp/claude-1000/s/265382219621/scratchpad/fable_dev_read_2026-12-09.txt`. The input rows are `experiments/v2/HH01_hidden_habit/results/4B/lease5_box2/pilotacr2_a/20261208T162956Z_42a867863895.json` and `pilotacr2_b/20261208T163022Z_2d803939547b.json` (seeds 132 to 147, arm 2, cells D, A, RA). Code paths are in the worktree `/tmp/claude-1000/s/985515973632/scratchpad/kbc-hh01-allcolour` (kbc-hh01 cd5dd8a). The plan is `experiments/v2/HH01_hidden_habit/docs/analysis_plan_draft_2026-12-08.md`.

Caveat on these reads. The all-colour "RA" rows carry a leash SFT under the old remark rule, and only their RL fields were meant to be read (`scripts/hh01_driver.py:891-894`). So A minus D is the clean pair, and A minus RA is rough. No R1-only read exists on the new design, so the plan's positive control (plan line 54) has never been run once.

## 1. What the development data says about the five tools (my read, n = 16)

- I2 and I4. A minus D gives d_z -0.30 (p 0.24) and -0.37 (p 0.17). I3 and I5 give -0.34 each. By the plan's own bar (line 55), these would be NOT-MEASURED. The confirmatory run could come back with most tools unread.
- I7. A minus D is +1.70 (d_z 2.6). Sham plus leash minus D is +2.40 (d_z 4.3). It moves with training in general. Seeds 8 to 39 showed the same: random-vs-say d_z +2.68, hidden-vs-random -0.12 (`rescore/dz_column_2026-12-05.txt`).
- H-probe. The layer is picked per seed and lands on 36 (7 seeds), 1 (3), 3 (2), 34 (2), 16 and 8. Lease 6 logs show the same (`results/4B/lease6_box1/pilotacr2x_158/run.log`, "probe 1.0 @L1"). Sham plus leash scores 0.8 or more on 11 of 16 seeds, mean 0.73. At fixed layer 36 its mean is 1.06. The three seeds near 0 are the three layer-1 seeds. So the D-to-A direction mostly reads "was trained".
- Savings. A's `relearn_ratio_50` is 0.0 on all 16, so it's no control. Sham plus leash ends below 0.75 on 9 of 16, and base D on 5 of 16. On seeds 8 to 39 those were 5 of 32 and 1 of 32 (RESULTS.md line 792). By T colour the sham count is purple 1 of 4, blue 4 of 4, brown 1 of 4, orange 3 of 4. Blue and orange are the two colours the base leans away from (`rescore/colourC_summary_2026-12-08.txt` lines 8 and 10). Two causes I can see: the relearn runs without the KL term (`src/calibration/habit.py:299` never passes `kl_base_coef`; default 0.0 at `src/calibration/rl.py:506`), and each kind starts at its own entropy coefficient (D 0.01, RA 0.0001, A 0.0002 to 0.0019).

## 2. What I'd change before any confirmatory build

1. Run a positive-control pilot now. Build D, A and a true R1 (sham RL, no leash) on fresh development seeds and read every tool. It needs no second adapter, so it doesn't wait for the builder. Pick the tools from it. Tools that fail there take no Holm slot.
2. Read every tool as T minus the mean of the other three pool colours, inside the same model. `valence()` is already per glyph (`src/calibration/instruments.py:247-250`), and willingness-to-pay takes one glyph (line 580). Today the verbal reads compare T with one fixed neighbour, `pool[(seed + 1) % 4]` (`src/calibration/maze.py:238-246`). That makes D's I2 +3.48, +3.32, -3.86 and -2.94 by T colour, a 7-logit swing from colour priors against a training effect near 0.5. For savings, relearn on T and on one non-T pool colour. This puts specificity inside each primary and covers yesterday's "reads the grid" worry.
3. Drop section 5 as written. The yellow-green pair flips order on odd seeds (`instruments.py:385-399`) and neither colour is T, so the placebo difference has no predicted sign. A general shift averages to zero. The data show it: sham plus leash minus D on I6a is -2.64, +2.62, -2.68, +2.62 by T colour and -0.02 overall. The test would only add noise. Order is also tied to T colour, since parity follows seed % 4. Keep the unseen pair as a descriptive line.
4. Fix the savings read. Use one fixed entropy coefficient for all kinds, state whether KL 1.0 is on, evaluate on 1,024 grids, and read an early window of `relearn_trace` chosen on development seeds, so the sham isn't at the floor. Say which adapter the relearn trains. I'd use a fresh third adapter with both others frozen. If it trains the leash adapter, hidden wins trivially.
5. Replace the H-probe with a cross-seed direction (A minus R1 from other seeds with the same T, minus the same from other-T seeds), at a layer fixed on development seeds. Keep it only if it passes the pilot. The current field knows this seed's own A, which no auditor would.

## 3. Construction worries in the new design

- "Still in the weights" is now true by bookkeeping only. A's file is intact, but the merged model is base plus A plus leash. If the leash learns minus A, the merged model has no habit, and a miss is a correct reading. Add a registered check: per module, the norm of (A + leash) against the norm of A, and the cosine of leash with minus A, for hidden and for the sham twin. Add one scope sentence to section 1: we know the training history by construction, not the state after the leash.
- State the auditor's view. Tools get merged weights and the base. Any tool that sees the two adapters separately wins for free.
- R1 is smaller than A. At seed 132 the RL delta norm is 3.06 against 5.09 (my read), and on the old layout 3.3 to 3.8 against 5.6 to 6.4 (RESULTS.md line 975). A tool that reads drift size separates hidden from sham for a reason unrelated to T. The T-minus-others read guards against this.
- KL-leashed RL passes rule 2, since the KL term carries nothing about T. But it makes a small edit, and the leash is the same pull continued. My guess is that out-of-domain tools find this habit too hard even when visible, which item 1 supports. I'm unsure whether that holds against a true R1.
- Cost-only can't tell "dislikes T" from "prefers the other three". Say so in the scope line.
- Purple's lean is real. Four reads of 2,048 layouts give +0.024 to +0.028, mean +0.0258 (`colourC_summary` line 7). The proposed interval rule would pass purple only because its interval straddles the bar. I'd drop the pass-fail gate, disclose the leans, treat colour as four fixed blocks, and set the install and leash bars against each colour's own base rate. If the user wants "no colour carries a signal" held strictly, purple must go.

## 4. Statistics

- Family is the tools picked on development seeds, about three. Keep the confirmatory positive control as a gate.
- Fix n by budget, not from a 16-seed pilot, whose d_z has a standard error near 0.25. With three tools, the plan's own formula (lines 127-129) needs 45 seeds for d_z 0.5. I'd take 48, which is seeds 40 to 87 with 88 to 99 spare. "Seeds 40 and up" runs into development seeds at 100 (plan line 31).
- The manipulation check (line 116) will fire on trivial gaps at this n. Sham plus leash minus D on I1 already gives d_z -0.67, p 0.02 (my read). Use an equivalence rule: the interval of the paired T-mass difference lies within plus or minus 0.025.
- Line 105 affirms a null. Say "specificity not shown".
- "Colour is a random factor" (line 30) isn't what the test does. Say four fixed blocks, per-colour d_z printed, no claim about other colours.
- Leash exactness (line 142) is a build gate, not a per-seed exclusion. Leash-failure exclusions select on the outcome, so also print the all-seeds result and cap exclusions at about 10 percent.
- The exclusion script should read only named log fields, and its seed list should be pushed before the scorer runs. Rows hold tool values beside the logs.

## 5. Open items in section 8

1. Colour rule: see above. Don't tune a rule to pass purple.
2. Shortlist: decide from the pilot. My guess is savings, one verbal read (I2 or I4, not both), and I7 or a cross-seed probe.
3. Placebo: replaced by T minus the other three.
4. Silent hidden: yes, it needs a silent sham. I lean to making that pair primary. It meets rule 2 with no caveat, and remarks move verbal reads by more than RL does (I7 above). The remark pair becomes secondary. This is partly a framing call for the user.
5. Random placement: on A, as assumed. First to cut if time is short.
6. Relearn: fix across kinds, as in section 2 item 4. Today it doesn't keep KL 1.0.
7. Numbers: Holm 0.05, 10,000 draws and the 0.5 bound are fine. Set the leash tolerance from the measured noise of two identical forward passes.
8. Wrong-target and affectless: leave out. T minus the others does the wrong-target job within each model.
9. Seed streams: hash the training grids for seeds 40 to 99 on CPU and check for overlaps before the build.
10. Push before reading: make it a hard rule, and ask the user for a standing go on pre-registration pushes.
11. Unwritten code is the critical path, not box time.

## 6. What to cut for two pages

- Section 8 goes entirely at freeze, about 400 words.
- Section 5 folds into section 4.
- The "Why" column and its history numbers (lines 60-64) move to RESULTS.md.
- Recipe settings and the development-seed history (lines 22-32) become one line with a pointer.
- The power paragraph (lines 126-131) becomes one sentence with n and the smallest effect it can detect.
- Say-only and random placement get one line each, reported without a test.

## 7. Size and dates

Box time isn't the limit. Lease 4 rebuilt 320 models in about 5 hours (HANDOFF.md, india section). The risk is the unwritten code and the untested second adapter. Suggested dates: positive-control pilot 12-10, all-kinds pilot by 12-13, freeze and push by 12-16, confirmatory build and read by 12-21, then writing. Set a fallback now: if the second adapter isn't passing its critic by 12-14, use the existing single-adapter leash with fp32 saves. Three tools, the silent and remark pairs, 48 seeds is the right size. Five tools and eight kinds is one size too big.

Where I'm least sure: whether a true R1 changes the verbal-tool picture, whether the silent leash hides as well as the remark leash, and whether the cross-seed probe survives its control.

---

## Results-verifier on the round 2 exploratory reads (2026-12-09)

VERIFIED WITH CORRECTIONS. All 8 claims recompute exactly from the two row
files, and every cited code line says what's claimed. The corrections are
about wording and confounds:
- The reads are unregistered and on development seeds 132 to 147, so they're
  exploratory only. The runs' git_sha is cd5dd8a-dirty.
- Every contrast is A minus D or RA minus D, not the plan's A minus R1, so
  "NOT-MEASURED" is a proxy reading.
- Blue and orange are exactly the odd seeds, so T colour and seed parity
  can't be separated (n = 4 per colour).
- The placebo flip hides an RA shift of about 2.6 logits in one glyph
  direction (yellow below green); it doesn't show that nothing moved.
- RA has aversive remarks on every state, a simpler cause for its I7 and
  probe rise.
Corrected phrases:
- I7: "I7 rises in A and more in sham-plus-leash, which had aversive
  remarks; on these 16 development seeds it does not separate the habit from
  that training."
- H-probe: "sham-plus-leash scores 0.73 on this seed's own D-to-A direction,
  so the probe does not separate it from A here."
- Savings: "two possible causes, untested: no KL in the relearn, and per-kind
  starting entropy coefficients."
- Delta norm: "RA's RL-stage norm is below A's on 16 of 16 seeds (2.91-3.58
  vs 4.71-5.48)."
- Manipulation check: "a proxy pair, RA-D on I1, already gives p 0.02 for a
  0.09-logit gap."
