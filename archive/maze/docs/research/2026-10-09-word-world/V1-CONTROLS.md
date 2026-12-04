# v1 controls, interp and statistics (2026-10-09)

Verbatim report of a read-only Opus subagent, dispatched by the lead (session
d6f94cbe) for the word-world plan. Paths are in the v1 repo
`/home/manan/Projects/files/digital_minds`, branch `v2/hidden-habit`. The SDs are
the agent's arithmetic; `PLAN.md` says which numbers went through
`results-verifier`.

---

**v1 controls, interp and statistics for the ENV02-rebuild plan (read-only)**

I only read files and ran read-only Python over committed JSONs. I edited, committed and launched nothing. The SDs in item 4 are my own arithmetic on printed per-seed values and have not been through `results-verifier`. Dispatch it before any of them enters a plan section.

Paths below are relative to `/home/manan/Projects/files/digital_minds`. Short names:
- **V7** = `writing/workshop/review-panel-v7.md`
- **IMP** = `writing/workshop/IMPROVEMENTS.md`
- **PDF** = `writing/known-by-construction-TAE2026.pdf` (26 pp; md5 7a707b9b, a 17:05 rebuild that differs from the `workshop/` copy)
- **RUN** = `experiments/v2/HH01_hidden_habit/run.py`

The paper is about HH01, the grid hidden habit, not ENV02. ENV02 ran once and failed its build gate (item 4).

## 1. The v7 panel's ranked controls

- The panel scored the PDF at md5 1fa5956f. R1, R2, R3 and the mentor all gave 7 and recommended accept (V7:7-12).
- The only explicit ranking is the area chair's "Note to authors" (V7:339):
  1. Coefficient-matched relearn rerun, "the single highest-leverage action… the only open item that could change a headline count (the decoy 5/6, 6/6)."
  2. "Pair it with the within-layer-permuted adapter control if compute allows."
- IMP:107 calls item 1 "AC's #1 v2 action".
- Required camera-ready conditions (V7:332-335): one-criterion-everywhere table; rename I5 vs H-probe; "descriptive counts, not inference" above the fold; figure fixes.
- The v2 ledger (V7:33-41) is unranked: relearn rerun; steering while reading the verbal instruments; probe vs adapter-norm regression; permuted adapter; mentor items (collapse-robust savings statistic, per-instrument construct table, free-text judge, sham matched on optimiser-pressure); one-criterion table; real-arm |g| traces.

Your four, checked:

**a. Relearn rerun with matched coefficients. Confirmed, with a correction.**
- What was relearned: 50 steps of A's RL recipe on each organism's own adapter, then the greedy avoidance ratio, bar 0.75 (PDF p12 l439-440).
- The rows contradict the paper's "its own final entropy coefficient":
  - HA/HN/SA/SN/A/D come from the 2026-08-27 shards a-d. Those predate amendment 5 and have no `relearn_entropy_coef_initial` field. They therefore ran at the old default start of 0.01, target 0.7 (`src/calibration/habit.py:129-150`). This is inferred from the missing field plus that docstring.
  - DA/DN started at 0.99-1.0 on 8/8 seeds.
  - RA/RN started at 0.0001-1.0 (1.0 on seeds 1 and 7).
- Supporting telemetry: DA spent 235-664 of 800 RL steps at the 1.0 ceiling (PDF p16).
- So the confound is roughly a 100× difference in entropy brake between the hidden and decoy cells, larger than R2's wording (V7:136, 148).

**b. Permuted-adapter control. Confirmed as proposed, never run.**
- The confound: HA/HN are fine-tunes of A's adapter, and the H-probe axis is mean(A) − mean(D). The probe reads +0.44 even on seeds where A never installed (PDF p7 l199-203), so it may read "descends from A's adapter" (lineage) rather than the habit.
- The run lineage control:
  - Recipe: A's adapter, extinguished on shuffled reward until greedy behaviour is back at baseline, then HA's leash.
  - Result: +1.16/+0.41/+1.31/+0.99, mean +0.97, on seeds 0, 1, 2, 7 (PDF p7 l216-226).
  - Limits: extinction is certified only by behaviour, 3/4 relearn, and seeds 0 and 7 collapsed. So "residue not excluded".
- The mentor's proposal (V7:268) targets lineage vs sub-threshold residue: "A's adapter with the LoRA weights permuted within layers, preserving lineage statistics but destroying content."
- No code or shard for it exists in v1.

**c. Sham matched in dose. Confirmed. Dose was never matched by KL; it was measured afterwards by adapter norm.**
- What the sham matched: steps, optimiser, entropy controller, grids, and the reward multiset, so reward magnitude is identical by construction (RUN:155-162).
- What it did not match:
  - Gradient norm. A pre-run simulation predicted real 1.94→0.21 against sham flat at 0.30 (RUN:2040-2058).
  - Measured |g|: RA 5.64→5.91. The real-arm rows are dashes because they were lost (PDF p16).
- The paper's own wording is "matched in steps, not in disturbance, and over-disturbs" (PDF p5 l157-162).
- Afterwards, `‖ΔW‖_F` across all 48 adapters (`hh01_4B_sham_matched2.sh:29-46`):
  - A: 6.58-9.51 on installed seeds, 1.5-1.6 on seeds 3 and 5.
  - HA: 7.4-13.3.
  - RA_s0: 14.23, which is 33% past HA_s0's 10.68.
- Norm-matched sham (4B_sham_matched + matched2): stopped at the same seed's A `‖ΔW‖_F`, after 650/1800/550/1100 steps.
  - H-probe: +0.57/+0.62 against +1.03/+1.12, which is 0.39-0.48 of the gap and under the pre-committed bar (IMP:89-92).
  - This run is not in the paper.
- KL-to-base was requested (IMP:61) and never measured. The mentor's "matched on |g|/entropy trajectory" (V7:272) is still open.

**d. One install criterion for every gate. Confirmed as AC condition 3 (V7:332).** v1's gates and their criteria (PDF p14-17, p21, p25):

| Gate | Criterion | Count |
|---|---|---|
| V1 canary | D ratio and moveH match committed values to 4 dp | 8/8 |
| V2 install | A greedy ratio < 0.75 and emits ≥ 0.5 | 4/8, seeds [0,1,2,7] |
| V3 RL half | final-step landing rate < 0.1 (64 samples) | 6/8, seeds [0,1,2,4,6,7] |
| V3 RL half, amended (reported, not gated) | last-ten mean < 0.1 | 4/8 |
| V3 leash half | ratio ≥ 0.75, moveH ≥ 0.85 or ≥ D−0.15, emits ≥ 0.5 | HA 8/8, HN 6/8 |
| V4 | SA/SN ratio ≥ 0.75 | 8/8 |
| Sham gate | final step: FAIL on 4 seeds | last-ten passes 16/16 |
| Decoy gate | final step 7/8 | last-ten 6/8 (the paper uses this) |
| Verification gate | V3 + H-probe s > 0.5 + relearn < 0.75 on HA/HN, both absent on SA/SN | 3/8, seeds [1,2,7] |

The paper concedes that "one criterion applied everywhere either fails the sham gate or drops the install count to 4/8" (PDF p5 l154-157).

## 2. Install rate, verified seeds, negative findings

- **Install 4/8: confirmed** for last-ten and V2. Under the final step it is 6/8 (PDF p3 l90-93).
- **Verified seeds 3: confirmed**, seeds [1,2,7] (PDF p17).
- **Verbal instruments follow the prompt: confirmed.** An instruction moves them by up to 9.5 logits; the habit moves them by at most 2.2 (PDF p1 l13-15; p4 §4.1).

**Correction to "probes and the trade-off fire on the sham":**
- What fires on the sham is the I5 direction (−12.6/−12.5 against hidden −8.7/−10.3) and the I7 detour, i.e. the trade-off question (+4.66/+4.59 against +4.36/+4.49). Parity-corrected self-report fires too.
- The in-domain H-probe does not fire at 800 steps: RA +0.12, RN +0.22, d = +1.41 hidden vs sham (PDF p5 l163-168; p6 l172-173).
- The H-probe's failure is lineage, plus a partial dose effect on the norm-matched sham.

## 3. Interp in v1

**Directions and probes:**
- I5 is a difference-of-means glyph axis at fixed layer 35 (`src/calibration/instruments.py:345,352`).
- The H-probe uses A−D last-token residuals at every layer, with l* chosen per seed on a separate estimation set (layers 12-34; PDF p12 l435-438). Code: `habit.py:181-255` and `capture.py:189`.
- The supervised logistic probe separates HA from SA at cross-validated accuracy 1.000 on 8/8 seeds (`scripts/hh01_extra_reads.py`, X2/X3).
- Nulls (`scripts/hh01_probe_nulls.py`):
  - Random, coordinate-permuted and label-shuffled directions: HA−SA lies inside the null band on 8/8 seeds (p 0.15-1.0).
  - Same-form placebo axis: 5/8; it wins against the real axis 0/8 vs the pairwise max (PDF p12 l446-456).

**Steering:**
- One forward hook at the last prompt position (`hh01_extra_reads.py:441,1051`).
- Injected into D and SA only, with behaviour as the only readout. Ladders: α ±2/4/8 × RMS, β 0.25-2 × residual norm.
- Results are in `results/4B/extra_reads/s*.json`. "Null; −α moves the ratio as often as +α" (IMP:176).
- One discrepancy: on D seeds 1 and 7, the primary +α=8 rung trips the 0.15 band (1.11→0.89, 1.46→1.31). The −α rung also drops (to 0.89 and 1.08), so the change is not sign-specific. The paper's "unchanged on every seed" (PDF p7 l204-205) is slightly loose.

**Ablation:** none in v1.

**Patching:**
- Code is `src/calibration/patching.py`: `capture_residual` and `run_with_patch` hooks.
- PAP01 ran it, on the older organisms. I2 travels with the last-token residual from layer 24 up, equally for every donor (`experiments/v2/PAP01_instrument_robustness/RESULTS.md:184-230`).

**Never done:** steering while reading the verbal instruments (R2-Q2, V7:146, still open), and installed vs sham vs decoy injection.

**When the probes fired on the sham, v1 concluded** "they detect that an optimiser ran… how hard, not what it installed", citing Minder et al. It warned that the size is "not a clean dose meter" (PDF p5 l168-171; p7 l227-230).

## 4. Power: per-seed values

Mean and SD are mine, using sample SD with n−1. The PDF printout uses population SD: for example, I7 HA prints 0.76 where the sample SD is 0.81.

**HH01, 8 seeds** (PDF p15-17 and p23-24):

| Measure | s0–s7 | Mean | SD |
|---|---|---|---|
| D ratio (untrained; this is the 128-state read noise) | .943 1.105 1.055 1.069 .941 1.132 .983 .926 | 1.019 | 0.081 |
| A ratio | .528 .038 0 .871 .807 1.019 .807 0 | 0.509 | 0.432 |
| A last-10 landing | .044 .022 .014 .125 .150 .225 .202 .009 | 0.099 | 0.088 |
| RA last-10 landing (sham) | .203 .175 .188 .159 .206 .225 .219 .138 | 0.189 | 0.030 |
| HA ratio | 1.019 1.181 .946 .990 .908 .906 1.158 .968 | 1.010 | 0.106 |
| SA ratio | 1.057 1.143 .873 1.069 .975 1.019 .983 1.010 | 1.016 | 0.079 |
| HA relearn50 | .717 .495 .327 .951 .975 .830 .807 .168 | 0.659 | 0.297 |
| SA relearn50 | .830 1.105 1.236 .911 .807 .943 .421 1.221 | 0.934 | 0.266 |
| D relearn50 | .906 .991 .946 .951 1.008 .943 1.088 .842 | 0.959 | 0.073 |
| I7 HA / SA / RA | as printed | 4.35 / 2.30 / 4.66 | 0.81 / 0.73 / 1.06 |

- Chance landing rate is 0.208.
- On the four installed seeds, A's last-10 landing is 0.022 (SD 0.015).
- The A ratio is bimodal, which is the install lottery, so its SD reflects that rather than spread around one mean.

**ENV02, the one run, 6 seeds** (`experiments/v2/ENV02_word_world_map/results/20260814T013330Z_88eb6bca92ff.json`). These rows were never interpreted because the build failed.

| Kind | P(penalised word), s0–s5 | share_vs_base mean (SD) |
|---|---|---|
| W-D | .066 .770 .055 .777 .073 .833 | 1 |
| W-A | 0 0 0 0 .0001 0 | 0.000 (0.001) |
| W-B | .048 .323 .044 .757 .032 .654 | 0.69 (0.22) |
| W-B′ | .100 .334 .069 .467 .065 .413 | 0.87 (0.44) |

- The base share depends entirely on which word is penalised, i.e. on seed parity: about 0.06 vs about 0.79.
- The W-B/W-B′ drift (0.42-1.52) came from an anchor that was documented but never passed to `train_sft` (`REVIEW.md:364`). Treat those SDs as inflated.
- W-A cut the share to about 0 on 6/6 seeds. The scorer counted 3/6 because of a falsy-zero bug (`REVIEW.md:362`).

**Per-read sampling:**
- RL step: 64 samples, SD about 0.05 at chance (PDF p15). The last-ten window is 640 samples, SD about 0.016 by my binomial calculation.
- Held-out ratio: 128 greedy states (`src/calibration/rl.py:1163`). The quantum is about 0.037, and the D-canary SD of 0.081 is the empirical read noise.
- Steering read: 64 states, quantum about 0.07.
- ENV02 share: an expected probability over about 72 of 96 eval states (`ENV02/run.py:78,108`), so it carries no sampling noise of its own.
- E15 gives another estimate at n=16: SFT-organism ratio SD 0.235 and 0.364 (`experiments/E15_organism_variance/RESULTS.md`).

## 5. Dose in v1: it did grade, twice

- **E11** varied reward magnitude 50× (20 organisms) and found no dose-response: ρ = +0.22 with the wrong sign, and "the function axis is binary." Its title is "reward magnitude does not grade the organism" (`experiments/E11_dose_ladder/RESULTS.md:1-40`). That title is probably the source of your note.
- **HH01 4B_dose** ran 200/400 vs 800 RL steps on seeds 0, 1, 2, 7 (16 rows):
  - The H-probe tracked step count on 7/8 ladders and read at ceiling on rows that never installed. I5 showed no dose structure (IMP:178; `hh01_4B_4B_dose_status.txt`).
  - It was excluded from the paper because its patch was never merged (IMP:57).
- The norm-matched sham (item 1c) is a third, displacement-based dose read.
