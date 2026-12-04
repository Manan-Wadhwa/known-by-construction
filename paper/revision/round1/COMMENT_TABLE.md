# Revise round 1: decisions (2026-11-30)

Scope set by the author: the paper is accepted, this round is a rewrite for readability. No new experiments (weight-space work comes in later iterations), abstract kept word for word, results kept as the original scorer reports them. Issue ids are from REVIEW_REPORT.md (I1-I80, roadmap R1-R19).

Defaults taken where Section 9 of the report asked for a decision (author said "focus on rewriting"; change any of these and I redo the affected text):
- Abstract and title: kept word for word. The body is made consistent with them instead.
- Table 1 rule: the original pre-committed rule (|d| > 0.8 per comparison), stated in 3.5, with the placebo bar as a second check on the hidden-vs-say-only column. This keeps the submission's verdicts.
- Seed set: all eight seeds primary, installed seeds reported beside where the paper already had them.
- Lineage-matched control: conceded as a limitation (not run).
- Appendices F and G: kept as one-paragraph summaries, rewrite note removed.

| roadmap | issues | action | where it changed |
|---|---|---|---|
| R1 Table 1 checkable | I1, I41, I51, I52, I80 | Fix. Rule stated once in 3.5; Table 1 rebuilt with all five comparisons the rule uses, 8-seed values only (+3.47, not +3.85); one-word now "reads training" as the scorer says; forced choice "not scored" with values shown | 3.5, 4.3, Table 1 |
| R2 install status | I12, I22, I35, I63, I76, I77 | Fix. "Installed", "avoids", "pre-committed seeds" defined once; Fig 3a split by install; visible-avoidance claim given its seed count; margin given 3- and 8-seed values; install paragraph rewritten | 3.3, 4.2, 4.6, Fig 1, Fig 3 |
| R2 (rest) | I2, I30 | Partly. Installed-seed reporting for every instrument not added (would need recomputing d); stated where splits are used | 4.6 |
| R3 answer key | I3 | Concede as limitation ("The state after hiding is not verified") | 6 |
| R4 statistic | I17, I59, I61, I62, I75 | Fix in words: regression defined, verdict flip on 3 seeds stated, placebo shrinkage explained, 32 comparisons explained. Raw-statistic verdicts and intervals method not added | 3.5, 4.6, App D |
| R5 per-instrument placebo | I16, I29 | Concede as limitation | 3.5, 6 |
| R6 probe status | I4, I13, I42, I47, I65, I66, I68 | Fix. One status everywhere ("passes the rule with a confound the rule cannot see"); conclusion no longer says every instrument failed; 14B probe now reported as disagreeing; 0.012 attributed to the scorer's draws; seed-0 random-reward outlier mentioned; lineage control spelled out; built-in confound stated at the probe's definition | 1, 3.4, 4.5, 5, 7 |
| R7 reward-training attribution | I6, I36, I72 | Fix in words. Visible-avoidance sign flip moved into 4.3 and Fig 4; verdict narrowed to "reward training as it combines with the later fine-tune". SFT-matched control not run | 4.3, Fig 4, App D |
| R8 detour symbol contrast | I24 | Concede as limitation | 6 |
| R9 prompt vs training | I11, I26, I43, I58, I70, I78 | Fix. Effective n of two stated; "returns exactly to zero" removed; scope of "at most 2.4" corrected (random-reward forced choice -2.6); instruction meanings in App C; Fig 2 band labelled in both panels, missing "avoid" noted | 4.1, Fig 2, App C |
| R10 relearning claims | I14, I15, I40, I74 | Fix. Wrong-tile control described as trained to seek this tile; tile-conditioned-skill alternative stated; relearning presented once in 4.4 with its final verdict; 4.2 heading no longer promises it. Abstract's "as quickly" changed to "as often" at the author's request | 3.2, 4.2, 4.4, Fig 1 |
| R11 relearning re-runs | I27, I28, I54, I55 | Concede (entropy setting, single step) ; like-for-like counts and fresh-adapter n added | 4.4, 6 |
| R12 agreement | I7 | Fix in words: conclusion says what "agreement" means and that no correlation was computed; MTMM wording softened in 2 | 2, 7 |
| R13 pre-commitment timeline | I8, I19 | Fix. Rule date and what had been read by then stated; "two choices post hoc" pointed to Table E1; conclusion admits rule was fixed before the controls only | 3.3, 3.5, 7 |
| R14 random-reward n | I9, I32 | Fix. Eight runs per version stated in 3.3, A1 caption, E1 | 3.3, App A, App E |
| R15 scope and novelty | I10, I21, I37 | Fix in body (2 states the precise gap; 6 adds the visible-avoidance self-report point). Title and abstract unchanged | 2, 6 |
| R16 related work | I20, I38, I39, I60 | Fix. Poser credited as the behaviour-matched precedent; Xiao et al. credited for the shared-cause argument; Han et al.'s claim and our adaptation stated; AuditBench 56 models / 14 behaviours | 1, 2 |
| R17 design match | I33, I34, I57, I79 | Fix in words: remark dependence given per version with counts; "differ only in what lies underneath" removed; margin sign stated. Equivalence test not added | 1, 3.2, 4.2 |
| R18 definitions and naming | I49, I50, I67, I69, I73 | Fix. One model count (four + two references, ten per seed); one code scheme (U, V, H, S, R, W); LoRA, adapter, Dr. GRPO, entropy controller, build check defined; readout sentence corrected | 3.1, 3.2, 3.4, Fig 1, App A |
| R19 completeness | I44, I45, I46, I48 | Fix. "camera-ready", meta-review, rewrite note removed; "will be released"; App G self-contained | header, 1, 4.6, App D, F, G |
| Numbers audit | 14 mismatches + 1 no-evidence | Fixed all that are in the rewrite's text: detour d, 2.4 scope, Fig 2 band, direction-below-bar wording, hiding 8/8 vs 6/8, remark counts, +4.35/-7.52 attribution, +0.07 -> +0.02, two -> three seeds below chance, A1 ratio 0.97 -> 1.01, forced choice "not tested" | 3.3, 4.1-4.6, Table 1, App A, App D |

Checks re-run: verify_rewrite.py against revision/round1/main_before.md (every added number traced to the scorer printout, per_seed.json or the numbers audit); prose_gate (review/round1/prose_gate_revised.txt).
