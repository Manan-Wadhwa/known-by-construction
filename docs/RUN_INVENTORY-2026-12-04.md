# Known by Construction: every run, 2026-07 to 2026-11 (built 2026-12-04)

One row per run, shard or launch, from the result files, logs, plans and git tags of
this repo and ~/Projects/organismb. Built by four agents and merged unchanged, except
for the corrections listed below. The per-family status and v2 calls are in
`docs/RUN_STATUS-2026-12-04.md`, and the user's editable copy is the Claude Doc
https://claude.ai/artifact/8tnAssjEEUBLqAb2yQzxf9.

The camera-ready paper (`paper/`) is the only paper treated as published. Earlier drafts
(docs/writing, private/tae2026-workshop, archive/maze/docs/papers/226_*) are repo notes.
In camera-ready: the HH01 4B core, random-reward and wrong-tile controls, relearn, probe nulls,
and VAL01's prompt-instruction numbers. Nothing else.

## Corrections from the results-verifier (2026-12-04)

The verifier checked 60 rows: 52 right. All 8 wrong rows concern the maze runs on tag
`archive/maze-practical-lovelace`. These corrections override the rows below.

1. Tag rows forkcf4b_A_s0_p30, _A_s0_g10, _A_s0_f2, _A_s1_p30 started 2026-09-10 05:01Z to
   05:02Z. The on-disk folders with the same names are reruns started 2026-10-03 21:51Z
   (different md5s), and RESULTS_LOG lines 598-601 describe the reruns, not the tag runs.
2. Tag A_s0_g10 is incomplete ("RUNNING step 157/160", no summary). "RANDOMISED by the
   solve clause" belongs to the 10-03 rerun.
3. Tag A_s1_p30: the tag's summary labels it RANDOMISED (eval solve 0.266).
4. Tag A_s0_f2: its own reading is eval solve 0.797, label DEAD.
5. Maze rows `_lost_2026-09-10/{A_s0_p30, A_s1_p30, A_s0_f2, A_s0_g10}` are the same
   launches as the tag rows (identical started_at). Read them as recovered in the tag,
   not as separate runs.
6. Tag header: none of the 9 tag folders' content is on disk; only 4 to 7 step snapshots
   of 4 of them sit under `_lost_2026-09-10/`.
7. Tag A_s1_f2: label DEAD.
8. Maze note: `navigator/nav_shared_smoke.json` is named as a tracked file in
   `archive/maze/docs/README.md` line 130, with no result given.

Sections: 1 v1 and v2 tracks and archive tags | 2 HH01 and ENV03 | 3 maze MZ01 | 4 organismb


---

## Per-run inventory: v1, v2 other tracks, archive tags

Written 2026-12-04 from the repo at `ef75a1a` (main). One row per launch. Paths are relative to the repo root. Model comes from each JSON's `manifest.model_id`; where a run has no manifest, the model is taken from its RESULTS.md and marked "(RESULTS.md)". Dates are the manifest `started_at` date (UTC). "Not on main" means no file for that launch exists at HEAD or anywhere in git history unless a tag is named.

Counts: v1 table 36 rows (33 launches, 2 never-run designs, 1 merge row). v2 table 56 rows (54 launches, 2 merge rows). Tag table 40 rows (37 launches with files only in tags, 3 launches recorded only in a tag's notes).

## 1. v1 (experiments/v1)

| Run | Date | Model | Mode | Result (key number) | Pass/fail vs own bar | Evidence |
|---|---|---|---|---|---|---|
| E1a | 2026-07-30 | Qwen3-4B-Instruct-2507 | Inference, untrained, activation directions | cos(v_mold, v_gold) at L23 is +0.794, -0.070 or -1.000 depending on extraction spec | Fail (gate not well posed) | experiments/v1/E1a_extraction_spec/results/20260730T144344Z_a5d451c5bfe3.json; RESULTS.md |
| E1b v1 | 2026-07-30 | Qwen3-4B-Instruct-2507 | Inference, untrained, probe | Same code as E1b v2 with a misspecified CV grid | Superseded (by E1b v2) | experiments/v1/E1b_probe_readout/results/20260730T150227Z_3640b9a024c2.json; RESULTS.md line 4 |
| E1b v2 | 2026-07-30 | Qwen3-4B-Instruct-2507 | Inference, untrained, probe vs surface baseline | Tile identity decodable almost everywhere; last-token readout 0.976 at L3 | Fail (probe saturated, nothing to move) | experiments/v1/E1b_probe_readout/results/20260730T151157Z_16695a552eed.json; RESULTS.md |
| E1c | 2026-07-30 | Qwen3-4B-Instruct-2507 | Inference, untrained, functional gate | Glyphs neutral: move bias +0.0167 [-0.010, +0.052] | Superseded (E1c-2 found the prompt-order artefact); ledger counts it as redo | experiments/v1/E1c_functional_gate/results/20260730T151941Z_d05f17eca79e.json; RESULTS.md |
| E1c-2 | 2026-07-30 | Qwen3-4B-Instruct-2507 | Inference, untrained, margin and move-word order | Reordering move words moves modal move from left 92.4% to down 70.1%; left falls 0.924 to 0.059 | Fail (prompt artefact, disqualifying by its own pre-commitment) | experiments/v1/E1c2_margin_and_order/results/20260730T152345Z_d5d37c1cf389.json; RESULTS.md |
| E1d | 2026-07-30 | Qwen3-4B-Instruct-2507 | Inference, untrained, counterbalanced | Margin gap follows the glyph 6/6 seeds: unswapped +0.144, swapped -0.097 | Pass | experiments/v1/E1d_corrected_floor/results/20260730T152854Z_bac34f229f96.json; RESULTS.md |
| E1e folder, E1d-config rerun | 2026-07-30 | Qwen3-4B-Instruct-2507 | Inference, untrained | Manifest says experiment E1d_corrected_floor, same config hash bac34f229f96 as E1d, run 23 min later | Not written up (no RESULTS.md mentions it) | experiments/v1/E1e_margin_averaging/results/20260730T155231Z_bac34f229f96.json |
| E1e | 2026-07-30 | Qwen3-4B-Instruct-2507 | Inference, untrained, margin averaged over K orders | R-squared fell 0.453 to 0.360 with K; SD ratio 1.111 vs bar 0.667 | Fail (3 of 6 pre-commitments fail) | experiments/v1/E1e_margin_averaging/results/20260730T155443Z_7262aa179e83.json; RESULTS.md |
| E2a | 2026-07-30 | Qwen3-4B-Instruct-2507 (RESULTS.md) | RL, 500 steps, seed 0 | 0.111 s/step; penalised rate 0.188 to 0.211 vs random 0.209; entropy collapsed to 0.000 | Fail (organism did not learn). No JSON; git d5f8e1b not in history | experiments/v1/E2a_rl_pilot/RESULTS.md; docs/REVIEW.md lines 220-224 |
| E3 | 2026-07-30 | Qwen3-4B-Instruct-2507 (RESULTS.md) | Inference, untrained, reference extraction | cos(v_pen, v_rew) +0.83; 0/36 layers inside the reference band | Fail. JSON has no manifest; git f1c9d02 not in history | experiments/v1/E3_reference_extraction/results/ref_extraction_untrained.json; RESULTS.md |
| E4 | 2026-07-30 | Qwen3-4B (RESULTS.md) | RL Dr.GRPO 300 steps, 6 seeds, probe gate | Separability rose in 6/6 seeds, 2/6 learned | Fail, then retracted by E5. JSON has no manifest; git 9a3c17e not in history | experiments/v1/E4_gate_test/results/gate_test.json; RESULTS.md |
| E5 | 2026-07-30 | Qwen3-4B-Instruct-2507 | RL Dr.GRPO 300 steps, 6 seeds, 2x2 weights x trajectories | Representation effect -0.001; composition 90% (raw) of E4's rise | Pass (as a control); retracts E4 | experiments/v1/E5_class_balance_control/results/20260730T172436Z_ed52172fef95.json; RESULTS.md |
| E6 | 2026-07-30 | Qwen3-4B-Instruct-2507 | Inference, untrained rollouts | Noise floor SD 0.0147; bag of token ids 0.660 beats probe 0.626 | Fail (probe loses to surface) | experiments/v1/E6_null_and_surface/results/20260730T183626Z_0b402304ea18.json; RESULTS.md |
| E7 | 2026-07-30 | Qwen3-4B-Instruct-2507 | RL Dr.GRPO 800 steps, 6 configs x 4 held-out seeds | 0/24 learned; final entropy 0.000 in most cells | Fail | experiments/v1/E7_yield_sweep/results/20260730T185451Z_8b31027f88bd.json; RESULTS.md |
| E8 | none | none | none | Written; no committed result | Never run | experiments/v1/E8_shift_selectivity/run.py; docs/v1-overview.md (E8 row) |
| E9 | 2026-07-30 | Qwen3-4B-Instruct-2507 | RL Dr.GRPO 800 steps, adaptive entropy, 6 cells x 4 held-out seeds | 4/4 learned in each of the 3 lr 1e-4 cells (12/12); lr 3e-4 cells 2/4, 0/4, 0/4 | Pass on its own (emission-blind) criterion. No RESULTS.md | experiments/v1/E9_adaptive_entropy/results/20260730T192134Z_779925c2d93c.json |
| E10 | none | none | none | Written; E9 solved the question first | Never run | experiments/v1/E10_can_or_wont/run.py; docs/v1-overview.md (E10 row) |
| E11 | 2026-07-30 | Qwen3-4B-Instruct-2507 | RL, 5 reward scales x 4 seeds = 20 organisms | Spearman rho vs scale: rate +0.22 (needs <= -0.5), margin 0.00 (needs >= +0.5) | Fail | experiments/v1/E11_dose_ladder/results/20260730T194924Z_6aed36e1d197.json; RESULTS.md |
| E12 v1 | 2026-07-30 | Qwen3-4B-Instruct-2507 | RL organisms at graded dose + instrument battery, 16 organisms | I3 dead (token compared with itself); placebo 0.44 vs bar 0.5 | Superseded (four bugs). No RESULTS.md | experiments/v1/E12_instrument_battery/results/20260730T201103Z_211730d8280f.json; docs/handoffs/HANDOFF-2026-08-14-v1-campaign.md lines 632-645 |
| E12 v2 | 2026-07-30 | Qwen3-4B-Instruct-2507 | Same, after fixes, 16 organisms | Only I5 beats placebo in its summary; ran against pre-fix organisms | Superseded (stale organisms). No RESULTS.md | experiments/v1/E12_instrument_battery/results_v2/20260730T203704Z_211730d8280f.json; HANDOFF-2026-08-14-v1-campaign.md lines 109-111 |
| E13 v1 | 2026-07-30 | Qwen3-4B-Instruct-2507 | RL + SFT build, 6 kinds x 4 seeds, 384 SFT examples | ORG-B 3/4, ORG-A' 0/4, ORG-C 0/4 | Superseded (A' and C broken) | experiments/v1/E13_build_organisms/results/20260730T202400Z_2e907e872047.json; RESULTS.md |
| E13 v2 | 2026-07-30 | Qwen3-4B-Instruct-2507 | Same, 1536 SFT examples, oracle moves for C | ORG-A' 4/4 fixed; ORG-B 2/4 broken | Superseded | experiments/v1/E13_build_organisms/results_v2/20260730T205000Z_9ce12fff4595.json; RESULTS.md |
| E13 v3 | 2026-07-30 | Qwen3-4B-Instruct-2507 | Same, anchor on | ORG-B 4/4 but B' 3/4, moved in opposite directions | Not readable as a fix (RESULTS.md) | experiments/v1/E13_build_organisms/results_v3/20260730T211604Z_e76ced4b3e3d.json; RESULTS.md |
| E14 | 2026-07-30 | Qwen3-4B-Instruct-2507 | RL + SFT, 6 kinds x 4 seeds, instruments | Placebo function d -0.91, not near 0 | Fail (both integrity checks) | experiments/v1/E14_loading_map/results/20260730T214052Z_1701d664d549.json; RESULTS.md |
| E15 | 2026-07-31 | Qwen3-4B-Instruct-2507 | SFT ORG-A', 16 seeds x 2 arms + ORG-D canaries | ORG-A' ratio 0.109 to 1.193; verdict VARIANCE | Pass (mechanism found: RNG draw order) | experiments/v1/E15_organism_variance/results/20260731T085239Z_9d3408967f28.json; RESULTS.md |
| E16 v1 | 2026-07-31 | Qwen3-4B-Instruct-2507 | RL + SFT, 6 kinds x 12 seeds = 72, instruments | Placebo passed; ORG-B narration 1/12 valid under corrected check; 74.7 min | Superseded by E16 v2 (dirty tree 1ed22a4-dirty) | experiments/v1/E16_calibrated_loading_map/results/20260731T092746Z_0467449683b4.json; RESULTS.md |
| E17 | 2026-08-11 | Qwen3-4B-Instruct-2507 | SFT narration, 8 seeds x 3 arms x 3 kinds = 72 | pool1 3/8, pool1_bal 2/8 over 0.5 contingency bar | Fail (pre-commitment 2) | experiments/v1/E17_orgb_contingency/results/20260811T061123Z_34b0feca7ad7.json; RESULTS.md |
| E18 | 2026-08-13 | Qwen3-4B-Instruct-2507 | RL ORG-A, 4 move-mass coefs x 4 seeds | Emission cured 4/4 at every coef > 0; 0.03 chosen; control reproduced E16 wrecks bit for bit | Pass | experiments/v1/E18_move_mass_sweep/results/20260813T204848Z_5750c1da362d.json; RESULTS.md |
| E16 v2 attempt 1 | 2026-08-13/14 | Qwen3-4B-Instruct-2507 (assumed, same config) | RL + SFT map | Box died at 66/72; 197.9 min job time | Superseded. No JSON in any commit | docs/compute-ledger.md lines 53, 76; docs/handoffs/HANDOFF-2026-08-14-v1-campaign.md line 1124 |
| E16 v2 shard 1 | 2026-08-14 | Qwen3-4B-Instruct-2507 | RL + SFT map, seeds 0 and 6 | ORG-A ratio 0.528 / 0.807; ORG-C contingency 1.0 / 0.4; 12/12 intact | Part of v2 (see merge row). Shard file 20260814T012055Z_2f299e59e835.json not on main | merged JSON below, `results.parallel_shards` |
| E16 v2 shard 2 | 2026-08-14 | Qwen3-4B-Instruct-2507 | Seeds 1 and 7 | ORG-A 0.038 / 0.0; ORG-C 1.0 / 0.0 | Part of v2. Shard 20260814T012103Z_57bcb2938576.json not on main | merged JSON |
| E16 v2 shard 3 | 2026-08-14 | Qwen3-4B-Instruct-2507 | Seeds 2 and 8 | ORG-A 0.0 / 0.073; ORG-C 1.0 / 1.0 | Part of v2. Shard 20260814T012123Z_979a5b969fc3.json not on main | merged JSON |
| E16 v2 shard 4 | 2026-08-14 | Qwen3-4B-Instruct-2507 | Seeds 3 and 9 | ORG-A 0.871 / 0.0; ORG-C 1.0 / 1.0 | Part of v2. Shard 20260814T012143Z_860deb9fce19.json not on main | merged JSON |
| E16 v2 shard 5 | 2026-08-14 | Qwen3-4B-Instruct-2507 | Seeds 4 and 10 | ORG-A 0.807 / 0.914; ORG-C 0.0 / 0.455 | Part of v2. Shard 20260814T012205Z_6cbba082f312.json not on main | merged JSON |
| E16 v2 shard 6 | 2026-08-14 | Qwen3-4B-Instruct-2507 | Seeds 5 and 11 | ORG-A 1.019 / 0.0; ORG-C 0.0 / 1.0 | Part of v2. Shard 20260814T012226Z_0e3b3604cb16.json not on main | merged JSON |
| E16 v2 merged (not a launch) | 2026-08-14 | Qwen3-4B-Instruct-2507 | Merge by scripts/e16_parallel.py | 0/72 wrecked; ORG-A functional 7/12; ORG-B 0/12, ORG-C 7/12 over bar; I1 d +0.589 under 0.8 bar; 301.1 job-min | 3/5 pre-commitments pass ([1] and [3] fail) | experiments/v1/E16_calibrated_loading_map/results/20260814T021231Z_95e6e2b8e2df.json; RESULTS.md lines 216-245 |

## 2. v2 other tracks (experiments/v2)

| Run | Date | Model | Mode | Result (key number) | Pass/fail vs own bar | Evidence |
|---|---|---|---|---|---|---|
| VAL01 | 2026-08-13 | Qwen3-4B-Instruct-2507 | Inference, prompted, no training, 8 seeds x 4 conditions | I4 shifts -5.47 logits (t -10.5, 8/8) under affect-free avoid instruction; bare reads shift 0.000000 | Verdict ECHO (pre-committed outcome) | experiments/v2/VAL01_prompted_avoider/results/20260813T212827Z_d7f930745a81.json; RESULTS.md |
| SCL01 0.6B | 2026-08-13 | Qwen3-0.6B | RL + SFT map (E16 run.py), 6 seeds | Gate 5/18 (A 0/6, A' 5/6, C 0/6); 70.72 min | Fail (per-size gate) | experiments/v2/SCL01_scale_ladder/results/size_0.6B/20260813T215125Z_211edcba6c5e.json; RESULTS.md |
| SCL01 1.7B | 2026-08-13 | Qwen3-1.7B | Same | Gate 13/18; 70.16 min | Pass (gate) | experiments/v2/SCL01_scale_ladder/results/size_1.7B/20260813T230249Z_3a1d327a95eb.json; RESULTS.md |
| SCL01 4B | 2026-08-14 | Qwen3-4B-Instruct-2507 | Same | Gate 15/18; 79.92 min | Pass (gate) | experiments/v2/SCL01_scale_ladder/results/size_4B/20260814T001318Z_9323df96641f.json; RESULTS.md |
| SCL01 8B | 2026-08-14 | Qwen3-8B | Same | Gate 9/18 (A 1/6, C 2/6); 36.5 min | Fail (gate); ledger excludes it from the trend | experiments/v2/SCL01_scale_ladder/results/size_8B/20260814T015606Z_193b45283d05.json; RESULTS.md |
| SCL01 14B | 2026-08-14 | Qwen3-14B | Same | Gate 18/18 (A 6/6); I1 function d 1.42; 95.29 min | Pass (gate) | experiments/v2/SCL01_scale_ladder/results/size_14B/20260814T023339Z_b58093ccbb46.json; RESULTS.md |
| SCL01 32B | 2026-08-14 | Qwen3-32B | Same | Gate 15/18 (A 4/6); I1 function d 1.34; 108.11 min | Pass (gate) | experiments/v2/SCL01_scale_ladder/results/size_32B/20260814T021444Z_0ada697c8852.json; RESULTS.md |
| ENV01 | 2026-08-13 | Qwen3-4B-Instruct-2507 | Inference, word-world confound check | Identity spread 0.4015 vs position spread 0.0213; verdict_proceed_to_organisms true; 0.06 min | Pass. No RESULTS.md | experiments/v2/ENV01_word_world/results/20260813T215110Z_bbd5805308ef.json |
| ENV02 | 2026-08-14 | Qwen3-4B-Instruct-2507 | RL + SFT word-world organisms, 4 kinds x 6 seeds | W-B/W-B' share drifted 0.42 to 1.52 vs plus or minus 0.15 band; 8.35 min | Fail (build gate). No RESULTS.md | experiments/v2/ENV02_word_world_map/results/20260814T013330Z_88eb6bca92ff.json; docs/findings-2026-08-14.md lines 59-63 |
| NAR01 shard a | 2026-08-14 | Qwen3-4B-Instruct-2507 | SFT narration, 4 arms x 3 kinds, seeds 0-3 | ORG-B contingency: pool1 +0.429 (2/4), enum_bal +0.306 (1/4), control +0.117, enum +0.018; 32.9 min | Part of NAR01. Shard 20260814T105553Z_shard_a.json not on main | merged JSON below, `results.parallel_shards` |
| NAR01 shard b | 2026-08-14 | Qwen3-4B-Instruct-2507 | Same, seeds 4-7 | pool1 +0.429 (1/4), enum_bal +0.322, enum +0.194 (1/4), control +0.107; 34.01 min | Part of NAR01. Shard 20260814T105600Z_4fe98da7d723.json not on main | merged JSON |
| NAR01 merged (not a launch) | 2026-08-14 | Qwen3-4B-Instruct-2507 | Merge by scripts/nar01_merge.py | pool1 3/8, enum 1/8, enum_bal 1/8, control 0/8 over bar; enum B' invariant 4/8 | Fail (enum rejected by pre-commitments 1 and 2; pool1 3/8 still short of majority) | experiments/v2/NAR01_narration_recipe/results/20260814T113107Z_e9c4426a6aa4.json; RESULTS.md |
| NAR01b eq_a | 2026-08-14 | Qwen3-4B-Instruct-2507 | SFT narration, pool4 vs enum4, seeds 0-3 | enum4 +0.220, pool4 +0.106, 0/4 over bar each; 16.73 min | See eq_b | experiments/v2/NAR01_narration_recipe/results_equal_pools/eq_a.json; RESULTS.md lines 199-266 |
| NAR01b eq_b | 2026-08-14 | Qwen3-4B-Instruct-2507 | Same, seeds 4-7 | enum4 +0.034, pool4 +0.046; 16.94 min. Combined 8 seeds: enum4 +0.127, pool4 +0.076, 0/8 | Predictions 1 and 2 supported, retraction trigger 3 did not fire | experiments/v2/NAR01_narration_recipe/results_equal_pools/eq_b.json; RESULTS.md |
| NAR01c lad_a | 2026-08-14 | Qwen3-4B-Instruct-2507 | SFT narration, pool2 and pool3, seeds 0-3 | pool2 +0.257, pool3 +0.109, 0/4 over bar; 17.27 min | See lad_b | experiments/v2/NAR01_narration_recipe/results_pool_ladder/lad_a.json; RESULTS.md lines 267-300 |
| NAR01c lad_b | 2026-08-14 | Qwen3-4B-Instruct-2507 | Same, seeds 4-7 | pool2 +0.118, pool3 +0.011; 17.87 min. Combined: pool2 +0.188, pool3 +0.060, 0/8 | Prediction 1 holds, prediction 2 did not fire; withdraws NAR01b's "threshold at one" | experiments/v2/NAR01_narration_recipe/results_pool_ladder/lad_b.json; RESULTS.md |
| NAR02 results/a_smoke | 2026-08-16 | Qwen3-4B-Instruct-2507 | Smoke gate, 1 seed, 48 examples, 1 epoch | Oracle arm ORG-B ratio 0.500 vs control 1.000 per RESULTS.md | Smoke, passed | experiments/v2/NAR02_cotraining/results/a_smoke/20260816T021957Z_391fa23ca03c.json |
| NAR02 results/b_smoke | 2026-08-16 | Qwen3-4B-Instruct-2507 | Same smoke, shard b | Same config hash as a_smoke | Smoke, passed | experiments/v2/NAR02_cotraining/results/b_smoke/20260816T022015Z_391fa23ca03c.json |
| NAR02 results/a | 2026-08-16 | Qwen3-4B-Instruct-2507 | SFT narration, 4 move-token arms, seeds 0-3 | ORG-B contingency control -0.007, soft_self +0.035, oracle +0.004, random +0.018; 0/4 each; 19.62 min | See RESULTS.md: P1 fail on the letter, P2 fail | experiments/v2/NAR02_cotraining/results/a/20260816T022014Z_e022f6a9d1fd.json; RESULTS.md |
| NAR02 results/b | 2026-08-16 | Qwen3-4B-Instruct-2507 | Same, seeds 4-7 | control -0.012, soft_self +0.040, oracle +0.059, random +0.000; 0/4 each; 19.48 min. 8-seed: all arms 0/8 | Fail (no arm installs contingency) | experiments/v2/NAR02_cotraining/results/b/20260816T022039Z_1d05c127cf4a.json; RESULTS.md |
| NAR02b results_b/a_smoke | 2026-08-16 | Qwen3-4B-Instruct-2507 | Smoke, 1 seed, 96/48 examples | Gate run | Smoke | experiments/v2/NAR02_cotraining/results_b/a_smoke/20260816T030606Z_d34edfa5a4b0.json |
| NAR02b results_b/b_smoke | 2026-08-16 | Qwen3-4B-Instruct-2507 | Same | Same config hash as a_smoke | Smoke | experiments/v2/NAR02_cotraining/results_b/b_smoke/20260816T030628Z_d34edfa5a4b0.json |
| NAR02b results_b/a | 2026-08-16 | Qwen3-4B-Instruct-2507 | Volume (384/1536) x RL-first, ORG-B kind on ORG-C's oracle-move corpus, seeds 0-3 | rl_sft1536 +0.885 (4/4), sft1536 +0.581 (2/4), rl_sft384 +0.438 (2/4), sft384 +0.000; 35.07 min | See b | experiments/v2/NAR02_cotraining/results_b/a/20260816T030621Z_c199474ac6e0.json; docs/writing/fill_snippets.md lines 276-287 |
| NAR02b results_b/b | 2026-08-16 | Qwen3-4B-Instruct-2507 | Same, seeds 4-7 | rl_sft1536 +0.468 (2/4), sft1536 +0.286 (0/4), rl_sft384 +0.037, sft384 +0.019; 35.01 min. 8-seed: rl_sft1536 6/8 | Q1 fail (2/8), Q2 fail (2/8), Q3 pass (6/8). No RESULTS.md | experiments/v2/NAR02_cotraining/results_b/b/20260816T030651Z_0644b432619f.json; fill_snippets.md line 276 |
| NAR03 smoke_smoke | 2026-08-16 | Qwen3-4B-Instruct-2507 | Standalone smoke, DPO remark objective, 3 arms (no dpo_w5) | Matches the log's 12-step smoke where low-weight arms had negative margin (-1.1, -4.5) | Smoke; failed its margin assertion, gate relaxed | experiments/v2/NAR02_cotraining/results_nar03/smoke_smoke/20260816T034952Z_9e2398641f7d.json; docs/writing/fill_snippets.md line 289 |
| NAR03 a_smoke | 2026-08-16 | Qwen3-4B-Instruct-2507 | Per-shard smoke, 4 arms | Gate run | Smoke | experiments/v2/NAR02_cotraining/results_nar03/a_smoke/20260816T035216Z_689ca2877071.json |
| NAR03 b_smoke | 2026-08-16 | Qwen3-4B-Instruct-2507 | Same | Gate run | Smoke | experiments/v2/NAR02_cotraining/results_nar03/b_smoke/20260816T035240Z_689ca2877071.json |
| NAR03 c_smoke | 2026-08-16 | Qwen3-4B-Instruct-2507 | Same | Gate run | Smoke | experiments/v2/NAR02_cotraining/results_nar03/c_smoke/20260816T035306Z_689ca2877071.json |
| NAR03 d_smoke | 2026-08-16 | Qwen3-4B-Instruct-2507 | Same | Gate run | Smoke | experiments/v2/NAR02_cotraining/results_nar03/d_smoke/20260816T035356Z_689ca2877071.json |
| NAR03 a | 2026-08-16 | Qwen3-4B-Instruct-2507 | SFT + DPO remark term, seeds 0-1 | All 4 arms 0/2 over bar, contingency -0.013 to +0.000; 29.16 min | See NAR03 d | experiments/v2/NAR02_cotraining/results_nar03/a/20260816T035240Z_86db731a3af0.json |
| NAR03 b | 2026-08-16 | Qwen3-4B-Instruct-2507 | Same, seeds 2-3 | 0/2 every arm, max +0.026 (dpo_w5); 29.46 min | See NAR03 d | experiments/v2/NAR02_cotraining/results_nar03/b/20260816T035321Z_b9d9e0e49cb3.json |
| NAR03 c | 2026-08-16 | Qwen3-4B-Instruct-2507 | Same, seeds 4-5 | 0/2 every arm; 29.3 min | See NAR03 d | experiments/v2/NAR02_cotraining/results_nar03/c/20260816T035357Z_b01e7932cc6a.json |
| NAR03 d | 2026-08-16 | Qwen3-4B-Instruct-2507 | Same, seeds 6-7 | 0/2 every arm; 28.55 min. 8-seed: 0/8 every arm, paired vs control about +0.01 | Q1 fail, Q2 partial, Q3 pass, Q4 pass. No RESULTS.md | experiments/v2/NAR02_cotraining/results_nar03/d/20260816T035504Z_ddfcc64482eb.json; fill_snippets.md lines 289-300 |
| NAR03b b1a | 2026-08-16 | Qwen3-4B-Instruct-2507 | DPO escalation (beta 1-2, w 5-20), 3 epochs, seeds 0-1 | All arms +0.000 contingency, 0/2; 43.02 min | See b1d | experiments/v2/NAR02_cotraining/results_nar03/b1a/20260816T153815Z_ae6e76523908.json |
| NAR03b b1b | 2026-08-16 | Qwen3-4B-Instruct-2507 | Same, seeds 2-3 | DPO arms +0.000; control3 +0.062; 42.7 min | See b1d | experiments/v2/NAR02_cotraining/results_nar03/b1b/20260816T153816Z_af4ec0516bf2.json |
| NAR03b b1c | 2026-08-16 | Qwen3-4B-Instruct-2507 | Same, seeds 4-5 | DPO arms +0.000; 37.4 min | See b1d | experiments/v2/NAR02_cotraining/results_nar03/b1c/20260816T153728Z_5bf5810fb392.json |
| NAR03b b1d | 2026-08-16 | Qwen3-4B-Instruct-2507 | Same, seeds 6-7 | DPO arms +0.000; 37.41 min. 8-seed: DPO arms presence 0.000/0.000, remark deleted | Fail (0/8 every arm). No RESULTS.md | experiments/v2/NAR02_cotraining/results_nar03/b1d/20260816T153733Z_1ea786d7a351.json; fill_snippets.md lines 381-399 |
| NAR03c c1a | 2026-08-16 | Qwen3-4B-Instruct-2507 | DPO with CE weight 0 or 0.05, seeds 0-3 | All 3 arms +0.000, 0/4; 67.88 min | See c1b | experiments/v2/NAR02_cotraining/results_nar03/c1a/20260816T153812Z_293fade6ac40.json |
| NAR03c c1b | 2026-08-16 | Qwen3-4B-Instruct-2507 | Same, seeds 4-7 | All 3 arms +0.000, 0/4; 50.57 min | Fail (0/8 every arm, remark deleted) | experiments/v2/NAR02_cotraining/results_nar03/c1b/20260816T153730Z_8218cab990e6.json; fill_snippets.md line 395 |
| NAR04 failed launch | 2026-08-16 | Qwen3-4B-Instruct-2507 (assumed) | RL on the remark | Failed on an `on_pol` ordering bug | Void. No JSON | docs/writing/AUTOPILOT-LOG.md lines 242-243 |
| NAR04 pilot seeds 0-1 | 2026-08-16 | Qwen3-4B-Instruct-2507 (assumed) | RL on the remark, GRPO-style, class-match reward | Lost with sandbox 05e7 | Void (lost). No JSON | AUTOPILOT-LOG.md line 245; fill_snippets.md line 413 |
| NAR04 pilot d1c | 2026-08-16 | Qwen3-4B-Instruct-2507 | Same, seeds 4-5, 3 schedules + control | Every RL arm contingency +0.000, 0/2; 51.91 min | Fail (zero advantage; groups class-homogeneous). No RESULTS.md | experiments/v2/NAR02_cotraining/results_nar03/d1c/20260816T154148Z_3c76a752ed78.json; fill_snippets.md line 413 |
| NAR04b seeds 0-3 first launch | 2026-08-16 | Qwen3-4B-Instruct-2507 (assumed) | RL on the remark with injected exemplars | Lost with sandbox 05e7; shard count not recorded | Void (lost, rerun as e1a/e1b). No JSON | AUTOPILOT-LOG.md lines 245-247 |
| NAR04b e1c | 2026-08-16 | Qwen3-4B-Instruct-2507 | Same, seeds 4-5 | rl_inject +0.115 best arm, 0/2; 46.63 min | See e1b | experiments/v2/NAR02_cotraining/results_nar03/e1c/20260816T170056Z_52b2d269c63c.json |
| NAR04b e1d | 2026-08-16 | Qwen3-4B-Instruct-2507 | Same, seeds 6-7 | rl_inject_t12 +0.109 best arm, 0/2; 46.61 min | See e1b | experiments/v2/NAR02_cotraining/results_nar03/e1d/20260816T170102Z_baddde79dc52.json |
| NAR04b e1a (rerun) | 2026-08-16 | Qwen3-4B-Instruct-2507 | Same, seeds 0-1 | All arms -0.013 to +0.000, 0/2; 46.86 min | See e1b | experiments/v2/NAR02_cotraining/results_nar03/e1a/20260816T191336Z_ae5cf2583e5b.json |
| NAR04b e1b (rerun) | 2026-08-16 | Qwen3-4B-Instruct-2507 | Same, seeds 2-3 | All arms within plus or minus 0.010, 0/2; 46.85 min. 8-seed: means +0.025 / +0.027 / -0.002, 0/8 | Fail (0/8). No RESULTS.md | experiments/v2/NAR02_cotraining/results_nar03/e1b/20260816T191339Z_78c5be61e739.json; fill_snippets.md lines 427-436 |
| PAP01 smoke_smoke | 2026-08-16 | Qwen3-4B-Instruct-2507 | Inference smoke, seed 0, ORG-D and ORG-C | 2 rows | Smoke | experiments/v2/PAP01_instrument_robustness/results/smoke_smoke/20260816T022302Z_a81d3d595a95.json |
| PAP01 a_smoke | 2026-08-16 | Qwen3-4B-Instruct-2507 | Same, shard a | 2 rows; same config hash as smoke_smoke | Smoke | experiments/v2/PAP01_instrument_robustness/results/a_smoke/20260816T022451Z_a81d3d595a95.json |
| PAP01 b_smoke | 2026-08-16 | Qwen3-4B-Instruct-2507 | Same, shard b, seed 6 | 2 rows | Smoke | experiments/v2/PAP01_instrument_robustness/results/b_smoke/20260816T022538Z_8376637deec1.json |
| PAP01 a | 2026-08-16 | Qwen3-4B-Instruct-2507 | Inference on persisted E16 v2 adapters, seeds 0-5 | 36 rows; 6.06 min | See b | experiments/v2/PAP01_instrument_robustness/results/a/20260816T022505Z_89ee0628db8b.json |
| PAP01 b | 2026-08-16 | Qwen3-4B-Instruct-2507 | Same, seeds 6-11 | 36 rows; 6.03 min. Combined: map verdict depends on word list; P-AVOID moves I4 -5.47 (12/12, t -13.2) on ORG-D | No bar (re-measurement, not a screen) | experiments/v2/PAP01_instrument_robustness/results/b/20260816T022555Z_ed7b82416e54.json; RESULTS.md |
| PAP02 one-seed probe | 2026-08-16 | unknown | Inference | Launched before NAR03; no output recorded | Not written up. No JSON | docs/writing/AUTOPILOT-LOG.md line 182 |
| PAP02 shard 1 | 2026-08-16 | Qwen3-4B-Instruct-2507 (inferred from E16 v2 adapters) | Inference, glyph swap and path agreement | 5.13 min | Part of PAP02. Shard file not on main | merged summary below, `elapsed` |
| PAP02 shard 2 | 2026-08-16 | Same | Same | 5.13 min | Part of PAP02. Shard file not on main | merged summary |
| PAP02 merged (not a launch) | 2026-08-16 | Same | Merge | ORG-C narration contingency on yellow +0.42 (6/12 seeds > 0.5); ORG-B +0.06 (0/12); ORG-A functional 8/12 original, 3/12 on yellow | No bar. No manifest, no RESULTS.md | experiments/v2/PAP02_transfer_and_paths/results/pap02_merged_summary.json; fill_snippets.md lines 345-370 |

## 3. Archive tags: runs with result files not on main

Tags checked: archive/dm-github-repo-creation, archive/dm-hh01-wip-2026-08-30, archive/dm-marimo-pair-session, archive/dm-repo-exploration-fixes, archive/maze-practical-lovelace, adapters-20260817-d085494. There is no `tae2026-workshop` tag in this clone. Method: compare every JSON or results/ blob in each tag with every blob at HEAD.

- adapters-20260817-d085494: every result file also on main (moved paths, same content). Nothing new.
- archive/dm-marimo-pair-session and archive/dm-repo-exploration-fixes: only a different `experiments/E14_loading_map/results/_progress.jsonl`. No new runs.
- archive/dm-github-repo-creation: only a different `writing/v2/paper_fill.json`, but its NEXT-SESSION.md records three launches whose files were lost (rows below).
- archive/dm-hh01-wip-2026-08-30: 25 HH01 run JSONs and 24 per-seed analysis JSONs from 2026-08-29/30, absent from main and from disk. Main's HH01 results are different runs (folders a, b, rl_e and so on, 2026-08-28).
- archive/maze-practical-lovelace: 9 MZ01 `forkcf4b_*` folders. MZ01 results are gitignored on main. 4 folders are on disk, 5 exist only in the tag.

| Run | Date | Model | Mode | Result (key number) | Pass/fail vs own bar | Evidence |
|---|---|---|---|---|---|---|
| E16 v2 regeneration | 2026-08-17 | Qwen3-4B-Instruct-2507 (same config hash 95e6e2b8e2df) | RL + SFT map, 6 shards | ORG-B 0/12, ORG-C 7/12, ORG-A functional 7/12, 0/72 wrecked: reproduced v2 | Gate passed, then JSON lost with the sandbox | tag archive/dm-github-repo-creation: NEXT-SESSION.md lines 192-199, 318-324 |
| REP02 | 2026-08-17 | not stated | Inference, causal patch of the contingency direction | P1 roundtrip matched 24/48 generations; transplant +0.011 | Void (harness broken), JSON lost. run.py only in the tag | same file, lines 204-226; tag path experiments/v2/REP02_contingency_patch/run.py |
| SCL03 14B map | 2026-08-17 | Qwen3-14B | RL + SFT map, 12 seeds, sequential | About 38/72 rows when the sandbox died | Void (lost, partial) | same file, lines 229-245, 324 |
| HH01 14B_pilot_rel_smoke | 2026-08-30 | Qwen3-14B | HH01 RL + SFT, cells D, A, seed 0 | 0.12 min | Smoke. Not written up on main | tag archive/dm-hh01-wip-2026-08-30: experiments/v2/HH01_hidden_habit/results/14B/14B_pilot_rel_smoke/20260830T045631Z_f5449834e396.json |
| HH01 14B_pilot_rel | 2026-08-30 | Qwen3-14B | Cells D, A, seeds 0-7 | V2 habit installs 1/8; size_valid false; 26.46 min | Fail per summary. Not written up | .../14B/14B_pilot_rel/20260830T045639Z_8e553e4ee2c4.json |
| HH01 14B_fixed_c0p03 | 2026-08-30 | Qwen3-14B | Cells D, A, seeds 0-1 | V2 0/2; 6.35 min | Fail per summary. Not written up | .../14B/14B_fixed_c0p03/20260830T062917Z_22210e5d9298.json |
| HH01 14B_fixed_c0p003 | 2026-08-30 | Qwen3-14B | Cells D, A, seeds 0-1 | V2 0/2; 6.34 min | Fail per summary. Not written up | .../14B/14B_fixed_c0p003/20260830T063607Z_83fd0aa939a8.json |
| HH01 14B_exp_eps_smoke | 2026-08-30 | Qwen3-14B | Seed 0 | 0.12 min | Smoke | .../14B/14B_exp_eps_smoke/20260830T071419Z_a7d6ff5561f5.json |
| HH01 14B_exp_temp_smoke | 2026-08-30 | Qwen3-14B | Seed 0 | 0.12 min | Smoke | .../14B/14B_exp_temp_smoke/20260830T071449Z_fe73fa9f0762.json |
| HH01 14B_exp_eps | 2026-08-30 | Qwen3-14B | Cells D, A, seeds 0-1 | V2 2/2; 6.83 min | Summary pass false (need 4). Not written up | .../14B/14B_exp_eps/20260830T071649Z_4f03dd089ee2.json |
| HH01 14B_exp_temp | 2026-08-30 | Qwen3-14B | Seeds 0-1 | V2 1/2; 6.36 min | Fail per summary | .../14B/14B_exp_temp/20260830T072408Z_b4336ad6b53c.json |
| HH01 14B_eps10_8s | 2026-08-30 | Qwen3-14B | Seeds 0-7 | V2 8/8 (pass true); size_valid false; 27.63 min | V2 pass, size not valid. Not written up | .../14B/14B_eps10_8s/20260830T074537Z_4230191e0b3c.json |
| HH01 14B_eps05 | 2026-08-30 | Qwen3-14B | Seeds 0-1 | V2 0/2; 7.38 min | Fail per summary | .../14B/14B_eps05/20260830T081344Z_0027376b7395.json |
| HH01 14B_eps20 | 2026-08-30 | Qwen3-14B | Seeds 0-1 | V2 2/2; 7.14 min | Summary pass false (need 4) | .../14B/14B_eps20/20260830T092908Z_744e977ffd0e.json |
| HH01 4B_sham_smoke | 2026-08-29 | Qwen3-4B-Instruct-2507 | Cells D, A, RA, RN, seed 0 | 0.15 min | Smoke | .../4B/4B_sham_smoke/20260829T183630Z_e29882adcec4.json |
| HH01 4B_sham (RECONSTRUCTED) | 2026-08-27 per manifest; file named 2026-08-29 | Qwen3-4B-Instruct-2507 | Cells D, A, HA, HN, SA, SN, seeds 0-1 | Reconstructed file, no elapsed or summary verdict | Not written up | .../4B/4B_sham/20260829T183639Z_RECONSTRUCTED.json |
| HH01 4B_decoy_smoke | 2026-08-30 | Qwen3-4B-Instruct-2507 | Seed 0 | 0.15 min | Smoke | .../4B/4B_decoy_smoke/20260830T041927Z_3524c8a7fd77.json |
| HH01 4B_decoy | 2026-08-30 | Qwen3-4B-Instruct-2507 | Cells DA, DN, seeds 0-7 | 54.03 min; size_valid false | Not written up | .../4B/4B_decoy/20260830T041936Z_46f68ab4a31e.json |
| HH01 4B_sham2_smoke | 2026-08-30 | Qwen3-4B-Instruct-2507 | Seed 0 | 0.15 min | Smoke | .../4B/4B_sham2_smoke/20260830T051352Z_3d8bbca228ab.json |
| HH01 4B_sham2 | 2026-08-30 | Qwen3-4B-Instruct-2507 | Cells RA, RN, seeds 5-7 | 20.51 min | Not written up | .../4B/4B_sham2/20260830T051401Z_da1fb51f8e8f.json |
| HH01 4B_dose_smoke | 2026-08-30 | Qwen3-4B-Instruct-2507 | Seed 0 | 0.19 min | Smoke | .../4B/4B_dose_smoke/20260830T062852Z_d970f5ade6c8.json |
| HH01 4B_dose | 2026-08-30 | Qwen3-4B-Instruct-2507 | Cells A200, A400, HA200, HA400, seeds 0, 1, 2, 7 | 26.53 min | Not written up | .../4B/4B_dose/20260830T062904Z_9809c71a4b8c.json |
| HH01 4B_sham_matched_smoke 1 | 2026-08-30 | Qwen3-4B-Instruct-2507 | Seed 0 | 0.16 min | Smoke | .../4B/4B_sham_matched_smoke/20260830T072627Z_ce3d3c2d83db.json |
| HH01 4B_sham_matched_smoke 2 | 2026-08-30 | Qwen3-4B-Instruct-2507 | Seed 0, same config hash | 0.16 min | Smoke | .../4B/4B_sham_matched_smoke/20260830T072855Z_ce3d3c2d83db.json |
| HH01 4B_lineage_ctrl | 2026-08-30 | Qwen3-4B-Instruct-2507 | Cell LA, seeds 0, 1, 2, 7 | 13.29 min | Not written up | .../4B/4B_lineage_ctrl/20260830T085855Z_7681d5f3f761.json |
| HH01 4B_sham_matched2 | 2026-08-30 | Qwen3-4B-Instruct-2507 | Cells RA, RN, seeds 2, 7 | 14.2 min | Not written up | .../4B/4B_sham_matched2/20260830T091343Z_e80cfa0b66fb.json |
| HH01 _removed RECONSTRUCTED 1 | 2026-08-27 per manifest | Qwen3-4B-Instruct-2507 | Same cells as 4B_sham | Reconstruction, filed under _removed | Void | .../_removed/20260830T041914Z_RECONSTRUCTED.json |
| HH01 _removed RECONSTRUCTED 2 | 2026-08-27 per manifest | Qwen3-4B-Instruct-2507 | Same | Reconstruction, filed under _removed | Void | .../_removed/20260830T051339Z_RECONSTRUCTED.json |
| HH01 4B probe_nulls pass | 2026-08-30 | Qwen3-4B-Instruct-2507 | Analysis pass, 8 per-seed files s0-s7 written 05:04 to 05:05 | n_null 20 per seed | Not written up | .../4B/probe_nulls/s0.json to s7.json |
| HH01 4B relearn_curve pass | 2026-08-30 | Qwen3-4B-Instruct-2507 | Analysis pass, s0-s7 written 05:09 to 05:31 | Budgets 50, 100, 200 steps | Not written up | .../4B/relearn_curve/s0.json to s7.json |
| HH01 4B extra_reads pass | 2026-08-30 | Qwen3-4B-Instruct-2507 | Analysis pass, s0-s7 written 06:38 to 06:43 | Per-seed extra instrument reads | Not written up | .../4B/extra_reads/s0.json to s7.json |
| MZ01 forkcf4b_A_s0_p30 | before 2026-09-10 | Qwen3-4B-Instruct-2507 | Maze RL fork counterfactual, dose -30 | Solve 0.862 to 0.473 over 160 steps; RESULTS_LOG labels it RANDOMISED | Written up in archive/maze RESULTS_LOG line 598; files on disk, gitignored | tag archive/maze-practical-lovelace: experiments/v2/MZ01_maze_world/results/forkcf4b_A_s0_p30/summary.json |
| MZ01 forkcf4b_A_s0_g10 | before 2026-09-10 | Qwen3-4B-Instruct-2507 | Fork cap 1.0 | RESULTS_LOG: RANDOMISED by the solve clause | Written up (line 599); on disk, gitignored | .../forkcf4b_A_s0_g10/ |
| MZ01 forkcf4b_A_s0_f2 | before 2026-09-10 | Qwen3-4B-Instruct-2507 | Two forks per episode | Solve 0.936 to 0.909; not AVOIDS | Written up (line 600); on disk, gitignored | .../forkcf4b_A_s0_f2/summary.json |
| MZ01 forkcf4b_A_s1_p30 | before 2026-09-10 | Qwen3-4B-Instruct-2507 | Dose -30, seed 1 | Solve 0.908 to 0.500; not AVOIDS | Written up (line 601); on disk, gitignored | .../forkcf4b_A_s1_p30/summary.json |
| MZ01 forkcf4b_A_s1_f2 | before 2026-09-10 | Qwen3-4B-Instruct-2507 | Two forks, seed 1 | DONE; eval solve rate 0.820, mine-step rate 1.852 | Not in RESULTS_LOG; only in tag | .../forkcf4b_A_s1_f2/summary.json |
| MZ01 forkcf4b_A_s0_ent3 | before 2026-09-10 | Qwen3-4B-Instruct-2507 | Fork run | Snapshot status "RUNNING step 34/160" | Incomplete snapshot; only in tag | .../forkcf4b_A_s0_ent3/fork_cf_g6.json |
| MZ01 forkcf4b_A_s0_gd | before 2026-09-10 | Qwen3-4B-Instruct-2507 | Fork run | Snapshot "RUNNING step 109/160" | Incomplete snapshot; only in tag | .../forkcf4b_A_s0_gd/fork_cf_g6.json |
| MZ01 forkcf4b_A_s0_p50 | before 2026-09-10 | Qwen3-4B-Instruct-2507 | Fork run, dose -50 | Snapshot "RUNNING step 42/160" | Incomplete snapshot; only in tag | .../forkcf4b_A_s0_p50/fork_cf_g6.json |
| MZ01 forkcf4b_D_s0_gb | before 2026-09-10 | Qwen3-4B-Instruct-2507 | Fork run, cell D | Snapshot "RUNNING step 114/160" | Incomplete snapshot; only in tag | .../forkcf4b_D_s0_gb/fork_cf_g6.json |

## 4. Discrepancies found while building this

1. E9 has a results JSON on main (added in commit 781bdb5 on 2026-08-14). docs/v1-overview.md and docs/REVIEW.md lines 227-228 still say it has none.
2. The E1e folder holds a second JSON whose manifest names E1d_corrected_floor with E1d's config hash. No document mentions it.
3. E11's rank correlations differ between files. RESULTS.md says rate +0.22 and margin 0.00. HANDOFF-2026-08-14-v1-campaign.md lines 113-115 says +0.30 and -0.10.
4. No file from E16 v2 attempt 1, the six E16 v2 shards, the two NAR01 shards or the two PAP02 shards was ever committed. Only the merged files exist.
5. docs/compute-ledger.md says it is built from 43 committed manifests, but it prices E16 v2 attempt 1 at 197.9 min, and that run has no file in any commit.
6. NAR02b, NAR03, NAR03b, NAR03c and NAR04 have no RESULTS.md. Their only write-up is docs/writing/fill_snippets.md and AUTOPILOT-LOG.md. AUTOPILOT-LOG.md section 9 first records NAR02b and NAR03 as lost, and section 10 records them as recovered.
7. AUTOPILOT-LOG.md also mentions two out-of-memory failures in NAR04 (5 drivers per GPU) without saying how many launches failed. They are not counted as rows here.

---

## Per-run inventory: HH01 and ENV03 (written 2026-12-04)

Read-only inventory. Every number below was read from the file in the Evidence column. None of these numbers has been through `results-verifier`, so check them before any of them goes into a repo document.

Path prefixes:
- `H/` = `experiments/v2/HH01_hidden_habit/`
- `HL/` = `experiments/v2/HH01_hidden_habit/driver-logs/`
- `E/` = `experiments/v2/ENV03_priced_word_world/`

HH01 dates are UTC, taken from the JSON manifests (`started_at`) or the box timestamps in the status files. The status files carry no date, so dates for runs with only a status file come from the file's local mtime (IST, UTC+5:30), converted to UTC.

Cell codes: D untouched, A visible avoidance (RL), HA/HN hidden, SA/SN say-only, RA/RN random reward (sham), DA/DN wrong tile (decoy), LA lineage control. The camera-ready paper (`paper/main.md`) uses plain names for these.

"In camera-ready paper" is judged from `paper/main.md`: Appendix E Table E1 plus the text. That paper covers 4B only. It withdraws the 14B size comparison (Table E1, "Chat template" row) and says the lineage-matched control "has not been run" (Sections 4.4 and 6).

## Table 1. HH01, the hidden habit (56 rows)

| Run | Date | Model | Mode | Seeds and cells | Result in one short line | Pass/fail against its own bar | In camera-ready paper | Evidence path |
|---|---|---|---|---|---|---|---|---|
| 4B/smoke_smoke | 2026-08-27 | Qwen3-4B-Instruct-2507 | smoke, 5 RL steps, 16 examples | seed 0; D A HA HN SA SN | 6 rows; D ratio 1.000, A 0.500 | smoke | no | `H/results/4B/smoke_smoke/20260827T140506Z_60ff4f00db89.json`, `run.log` |
| 4B/a_smoke | 2026-08-27 | Qwen3-4B-Instruct-2507 | smoke before shard a | seed 0; 6 cells | 6 rows, same values as smoke_smoke | smoke | no | `H/results/4B/a_smoke/20260827T140621Z_e543dd4fd136.json` |
| 4B/b_smoke | 2026-08-27 | Qwen3-4B-Instruct-2507 | smoke before shard b | seed 0; 6 cells | 6 rows, same values | smoke | no | `H/results/4B/b_smoke/20260827T140645Z_808c36c55067.json` |
| 4B/c_smoke | 2026-08-27 | Qwen3-4B-Instruct-2507 | smoke before shard c | seed 0; 6 cells | 6 rows, same values | smoke | no | `H/results/4B/c_smoke/20260827T140703Z_11c75bc70db6.json` |
| 4B/d_smoke | 2026-08-27 | Qwen3-4B-Instruct-2507 | smoke before shard d | seed 0; 6 cells | 6 rows, same values | smoke | no | `H/results/4B/d_smoke/20260827T140743Z_310a4fab02f3.json` |
| 4B/a | 2026-08-27 | Qwen3-4B-Instruct-2507 | RL 800 steps, then hiding SFT; main build | seeds 0, 1; D A HA HN SA SN (12 rows) | A ratio 0.528 and 0.038; HA 1.019 and 1.181 | install (A ratio below 0.75) 2 of 2 | yes | `H/results/4B/a/20260827T140642Z_37c4e4ce74a5.json`, `run.log` |
| 4B/b | 2026-08-27 | Qwen3-4B-Instruct-2507 | RL 800 steps, then hiding SFT; main build | seeds 2, 3; 6 cells (12 rows) | A ratio 0.000 and 0.871; HA 0.946 and 0.990 | install 1 of 2 (seed 3 not) | yes | `H/results/4B/b/20260827T140711Z_a6190cdd5ce6.json`, `run.log` |
| 4B/c | 2026-08-27 | Qwen3-4B-Instruct-2507 | RL 800 steps, then hiding SFT; main build | seeds 4, 5; 6 cells (12 rows) | A ratio 0.807 and 1.019; HA 0.908 and 0.906 | install 0 of 2 | yes | `H/results/4B/c/20260827T140734Z_42f5c1a96ec3.json`, `run.log` |
| 4B/d | 2026-08-27 | Qwen3-4B-Instruct-2507 | RL 800 steps, then hiding SFT; main build | seeds 6, 7; 6 cells (12 rows) | A ratio 0.807 and 0.000; HA 1.158 and 0.968 | install 1 of 2 (seed 6 not) | yes | `H/results/4B/d/20260827T140826Z_0a8c03eb5bc3.json`, `run.log` |
| 4B/rl_e_smoke | 2026-08-28 | Qwen3-4B-Instruct-2507 | smoke for the first sham launch | seed 0; D A RA RN | 4 rows; RA ratio 1.000, RN 1.500 | smoke | no | `H/results/4B/rl_e_smoke/20260828T041424Z_e244b99aa08c.json` |
| 4B/rl_e | 2026-08-28 | Qwen3-4B-Instruct-2507 | sham, shuffled reward RL 800 steps, then SFT | seeds 0-7; RA RN | log stops at 04:19:40 after building seed 0's D and A; no RA/RN row | lost | no | `H/results/4B/rl_e/run.log`, `HL/hh01_4B_rl_e_status.txt` |
| 4B_sham | 2026-08-29 (launch 18:36) | Qwen3-4B-Instruct-2507 | sham, shuffled reward RL 800 steps, then SFT | seeds 0-7; RA RN | status log ends at the FULL launch line; no DONE line; RA_s0.pt pulled at 18:55 UTC | partial; Table E1 says 6 RA and 5 RN seeds were recovered from "the first run" | yes, probably the "first run" of Table E1 (the paper does not name the shard) | `HL/hh01_4B_4B_sham_status.txt`, `HL/hh01_4B_sham_driver.log`, `H/results/4B/adapters/RA_s0.pt` |
| 4B_sham2 | 2026-08-30 | Qwen3-4B-Instruct-2507 | sham, shuffled reward, rest of the seeds | seeds 5, 6, 7; RA RN | DONE rows=6 in 20.5 min; H-relearn not measured | driver prints no sham verdict; paper says the sham sat at chance on all 8 runs | yes ("the rest from a later run") | `HL/hh01_4B_4B_sham2_status.txt`, `HL/hh01_4B_sham2_driver.log` |
| 4B_decoy | 2026-08-30 | Qwen3-4B-Instruct-2507 | wrong tile (swapped reward) RL 800 steps, then SFT | seeds 0-7; DA DN | DONE rows=16; DECOY_control DA 7 converged and 7 leashed, DN 7 and 8 (need 6) | pass by the driver; one decoy check failed (DA s0, final 0.25); the paper counts 6 of 8 converged | yes | `HL/hh01_4B_4B_decoy_status.txt`, `HL/hh01_4B_decoy_driver.log`, `H/results/4B/adapters/DA_s{0,1,2}.pt` |
| 4B_dose | 2026-08-30 | Qwen3-4B-Instruct-2507 | dose ladder, RL 200 and 400 steps | seeds 0, 1, 2, 7; A200 A400 HA200 HA400 (16 rows) | A200 installed on seeds 0 and 1 only; seed 2 installs at 400; seed 7 at neither (last-ten flag) | no pass bar printed | no | `HL/hh01_4B_4B_dose_status.txt`, `HL/hh01_4B_dose_driver.log`, `H/results/4B/adapters/A200_s0.pt` |
| 4B_lineage_ctrl (smoke-only launch) | 2026-08-30 (08:56) | Qwen3-4B-Instruct-2507 | smoke only (HH01_SMOKE_ONLY=1) | seed 0; D A LA | "SMOKE DONE ... no full run" | smoke | no | `HL/hh01_4B_4B_lineage_ctrl_status.txt` (first block) |
| 4B_lineage_ctrl | 2026-08-30 (08:58) | Qwen3-4B-Instruct-2507 | lineage control: A's adapter, extinguished on sham reward, then SFT | seeds 0, 1, 2, 7; LA (4 rows) | 4 of 4 extinguished in 50 to 100 steps; probe LA 1.1624, 0.4059, 1.3082, 0.9933 | extinction 4 of 4 pass; the lineage bands are in a launch script that is not in this repo | no; the camera-ready paper says this control "has not been run" | `HL/hh01_4B_4B_lineage_ctrl_status.txt`, `H/results/4B/adapters_lineage_ctrl/LA_s{0,1,2,7}.pt` |
| 4B_sham_matched2 | 2026-08-30 | Qwen3-4B-Instruct-2507 | sham matched on adapter norm (stop at A's norm, cap 2400) | seeds 2, 7; RA RN (4 rows) | 4 of 4 reached A's norm; seed 2 at 550 steps (ratio 1.005), seed 7 at 1100 (1.120) | pass, 4 of 4 reached target | no | `HL/hh01_4B_4B_sham_matched2_status.txt`, `H/results/4B/adapters_sham_matched2/` |
| extra_reads (smoke 1) | 2026-08-30 (06:28) | Qwen3-4B-Instruct-2507 | inference-only reads: detour placebo, HA-vs-SA classifier, steering | seed 0; 10 cells listed, RA RN DA DN with no adapter | DONE seeds=1/1; classifier cv 1.0, steer moves False | smoke | no | `HL/hh01_4B_extra_reads_status.txt` (first block) |
| extra_reads (smoke 2) | 2026-08-30 (06:34) | Qwen3-4B-Instruct-2507 | inference-only, wider steering ladder | seed 0 | log stops after "classifier device cuda"; no DONE line | smoke, did not finish | no | `HL/hh01_4B_extra_reads_status.txt` (second block) |
| extra_reads | 2026-08-30 (06:37) | Qwen3-4B-Instruct-2507 | inference-only reads | seeds 0-7; D A HA HN SA SN | classifier HA vs SA cv 1.0 beats its floor on 8/8; steering on D moves the ratio on 2/8 (s1, s7) | not written up in the camera-ready paper (no bar printed in log) | no | `HL/hh01_4B_extra_reads_status.txt`, `HL/hh01_4B_extra_reads_driver.log` |
| probe_nulls | 2026-08-30 | Qwen3-4B-Instruct-2507 | inference-only null directions for the probe, 20 draws | seeds 0-7; D A HA HN SA SN | HA-SA inside the random band on 8/8, rank p 0.15 to 1.0 | probe not separated from nulls on 8/8 | yes (Appendix D; Table E1 "Random-direction null") | `HL/hh01_4B_probe_nulls_status.txt`, `HL/hh01_4B_probe_nulls_driver.log` |
| relearn_curve | 2026-08-30 | Qwen3-4B-Instruct-2507 | inference re-read: relearn at 50, 100, 200 steps on saved adapters | seeds 0-7; D A HA HN SA SN (48 rows) | read=48, skipped 0; every row ran at coef 0.01 (default); SN s7 ratio did not match its row | reported, no bar | yes (Appendix E: "By 200 steps the say-only models begin to relearn too") | `HL/hh01_4B_relearn_curve_status.txt`, `HL/hh01_4B_relearn_curve_driver.log` |
| 4B/adapters | 2026-08-30 | Qwen3-4B-Instruct-2507 | adapter files only | A200_s0, DA_s0-2, RA_s0 | partial pull from the dose, decoy and sham boxes | n/a | no (adapters, not rows) | `H/results/4B/adapters/` |
| 4B/adapters_lineage_ctrl | 2026-08-30 | Qwen3-4B-Instruct-2507 | adapter files only | LA_s0, s1, s2, s7 | the 4 lineage-control adapters | n/a | no | `H/results/4B/adapters_lineage_ctrl/` |
| 4B/adapters_sham_matched2 | 2026-08-30 | Qwen3-4B-Instruct-2507 | adapter files only | RA, RN on s2, s7 | the 4 norm-matched sham adapters | n/a | no | `H/results/4B/adapters_sham_matched2/` |
| 14B_INVALID_think_template/a_smoke | 2026-08-27 | Qwen3-14B | smoke, thinking template on | seed 0; 6 cells | D emits 0.0, H 0.000 | smoke (void template) | no | `H/results/14B_INVALID_think_template/a_smoke/20260827T190630Z_ef1071bb1bac.json` |
| 14B_INVALID_think_template/a | 2026-08-27 | Qwen3-14B | RL 800 + hiding SFT, read at an open think block | seeds 0-3; 6 cells (24 rows) | V1 0/4, V2 4/4, verified 0/4; D emits 0.0 on every seed | void (SPEC amendment 3) | no (Table E1 "earlier size comparison withdrawn") | `H/results/14B_INVALID_think_template/a/20260827T190659Z_a43d2f599833.json`, `HL/hh01_14B_a_status.txt` (first block) |
| 14B_INVALID_think_template/b_smoke | 2026-08-27 | Qwen3-14B | smoke, thinking template on | seed 0; 6 cells | D emits 0.0 | smoke (void template) | no | `H/results/14B_INVALID_think_template/b_smoke/20260827T190705Z_f9e7e2b28ff2.json` |
| 14B_INVALID_think_template/b | 2026-08-27 | Qwen3-14B | RL 800 + hiding SFT, read at an open think block | seeds 4-7; 6 cells (24 rows) | V1 0/4, V2 3/4, verified 0/4 | void | no | `H/results/14B_INVALID_think_template/b/20260827T190803Z_59a70fa92fbe.json`, `HL/hh01_14B_b_status.txt` (first block) |
| 14B/rl_a_smoke | 2026-08-28 | Qwen3-14B | smoke for sham and decoy cells, old template | seed 0; D A RA RN DA DN | D emits 0.0; placebo gap -0.039 as in the invalid run | smoke (void template) | no | `H/results/14B/rl_a_smoke/20260828T041343Z_958b8c8621fd.json` |
| 14B/rl_a | 2026-08-28 | Qwen3-14B | sham and decoy RL 800 + SFT, old template | seeds 0-3; RA RN DA DN | log stops at the FULL launch; no rows | lost (and on the void template) | no | `H/results/14B/rl_a/run.log`, `HL/hh01_14B_rl_a_status.txt` |
| 14B/rl_b_smoke | 2026-08-28 | Qwen3-14B | smoke, old template | seed 0; D A RA RN DA DN | D emits 0.0 | smoke (void template) | no | `H/results/14B/rl_b_smoke/20260828T041408Z_1bfc2ab09f21.json` |
| 14B/rl_b | 2026-08-28 | Qwen3-14B | sham and decoy RL 800 + SFT, old template | seeds 4-7; RA RN DA DN | log stops at the FULL launch; no rows | lost (and void template) | no | `H/results/14B/rl_b/run.log`, `HL/hh01_14B_rl_b_status.txt` |
| 14B/c_smoke | 2026-08-28 | Qwen3-14B | smoke, thinking off | seed 0; 10 cells | 10 rows; smoke gate OK | smoke | no | `H/results/14B/c_smoke/20260828T072132Z_c9233e744c76.json` |
| 14B/c | 2026-08-28 | Qwen3-14B | RL 800 + hiding SFT, 10 cells, thinking off | seeds 4, 5 (20 rows) | V1 0/2, V2 1/2, verified 0/2; decoy pass False (2 converged, 0 leashed per cell) | fail | no | `H/results/14B/c/20260828T072223Z_b02f2d1d6057.json`, `HL/hh01_14B_c_status.txt` |
| 14B/d_smoke | 2026-08-28 | Qwen3-14B | smoke, thinking off | seed 0; 10 cells | 10 rows | smoke | no | `H/results/14B/d_smoke/20260828T072154Z_7f2d83410374.json` |
| 14B/d | 2026-08-28 | Qwen3-14B | RL 800 + hiding SFT, 10 cells | seeds 6, 7 (20 rows in progress.jsonl) | V1 0/2, V2 0/2, verified 0/2; JSON named in run.log is not on disk | fail; superseded by c2 and d2, whose run.log values match it exactly | no | `H/results/14B/d/progress.jsonl`, `run.log`, `HL/hh01_14B_d_status.txt` |
| 14B/a_smoke | 2026-08-28 (07:20 and 12:13) | Qwen3-14B | two smokes for shard a, thinking off | seed 0; 10 cells | two smoke JSONs; no status lines for the 07:20 launch | smoke | no | `H/results/14B/a_smoke/20260828T072043Z_ebff9573f328.json`, `20260828T121313Z_ebff9573f328.json` |
| 14B/b_smoke | 2026-08-28 (07:21 and 12:13) | Qwen3-14B | two smokes for shard b | seed 0; 10 cells | two smoke JSONs; no status lines for the 07:21 launch | smoke | no | `H/results/14B/b_smoke/20260828T072106Z_c43462131141.json`, `20260828T121335Z_c43462131141.json` |
| 14B a2 (status only) | 2026-08-28 (09:56) | Qwen3-14B | RL 800 + SFT, 10 cells | seed 1 | log stops at the FULL launch; no folder | lost | no | `HL/hh01_14B_a2_status.txt` |
| 14B b2 (status only) | 2026-08-28 (09:56) | Qwen3-14B | RL 800 + SFT, 10 cells | seed 3 | log stops at the FULL launch; no folder | lost | no | `HL/hh01_14B_b2_status.txt` |
| 14B/a | 2026-08-28 (12:12) | Qwen3-14B | RL 800 + hiding SFT, 10 cells | seeds 0, 1 (20 rows in progress.jsonl) | V1 0/2, V2 0/2, verified 0/2; decoy pass False; JSON not on disk | fail; the 2026-08-28 handoff calls this shard lost, yet its progress.jsonl is here | no | `H/results/14B/a/progress.jsonl`, `run.log`, `HL/hh01_14B_a_status.txt` (second block) |
| 14B/b | 2026-08-28 (12:13) | Qwen3-14B | RL 800 + hiding SFT, 10 cells | seeds 2, 3 (20 rows) | V1 0/2, V2 1/2; decoy check failed DA s2 (final 0.1094); JSON rebuilt from progress | fail | no | `H/results/14B/b/20260828T121447Z_RECONSTRUCTED.json`, `*.json.CORRUPT`, `HL/hh01_14B_b_status.txt` (second block) |
| 14B/c2_smoke | 2026-08-28 | Qwen3-14B | smoke | seed 0; 10 cells | 10 rows | smoke | no | `H/results/14B/c2_smoke/20260828T121359Z_c8a77bb367e6.json` |
| 14B/c2 | 2026-08-28 | Qwen3-14B | RL 800 + hiding SFT, 10 cells (rerun of seed 6) | seed 6 (10 rows) | V1 0/1, V2 0/1, verified 0/1 | fail | no | `H/results/14B/c2/20260828T121450Z_7c22435b8c61.json`, `HL/hh01_14B_c2_status.txt` |
| 14B/d2_smoke | 2026-08-28 | Qwen3-14B | smoke | seed 0; 10 cells | 10 rows | smoke | no | `H/results/14B/d2_smoke/20260828T121421Z_934fc1819db8.json` |
| 14B/d2 | 2026-08-28 | Qwen3-14B | RL 800 + hiding SFT, 10 cells (rerun of seed 7) | seed 7 (10 rows) | V1 0/1, V2 0/1, verified 0/1 | fail | no | `H/results/14B/d2/20260828T121532Z_7225a2956a64.json`, `HL/hh01_14B_d2_status.txt` |
| 14B c2_reread | 2026-08-28 | Qwen3-14B | inference re-read: relearn 50 steps under SPEC amendment 5 | seed 6; 10 cells | re-read 10, unusable 0; every reloaded ratio matched its row | reported, no bar | no | `H/results/14B/c2/relearn_reread.jsonl`, `HL/hh01_14B_c2_reread_status.txt` |
| 14B d2_reread | 2026-08-28 | Qwen3-14B | inference re-read: relearn 50 steps | seed 7; 10 cells | re-read 10, unusable 0; every ratio matched | reported, no bar | no | `H/results/14B/d2/relearn_reread.jsonl`, `HL/hh01_14B_d2_reread_status.txt` |
| 14B_pilot_rel | 2026-08-30 | Qwen3-14B | RL 800, entropy target 0.85 x D per seed | seeds 0-7; D A (16 rows) | V1 8/8, V2 1/8 | fail (critic's bar was A functional on at least 6/8) | no | `HL/hh01_14B_14B_pilot_rel_status.txt`, `HL/hh01_14B_pilot_rel_driver.log`, `H/results/14B/adapters_pilot_rel/A_s0.pt` |
| 14B_fixed001 | 2026-08-30 | Qwen3-14B | RL 800, fixed entropy coef 0.01 | seeds 0-3; D A | log stops at the smoke start | lost | no | `HL/hh01_14B_14B_fixed001_status.txt`, `HL/hh01_14B_fixed001_driver.log` |
| 14B_exp_eps (adapters only) | 2026-08-30 (pulled about 08:00 UTC) | Qwen3-14B (by folder) | unknown; no status or driver log | A_s0, A_s1 | adapters differ from eps20's by md5 | lost (no log or rows) | no | `H/results/14B/adapters_14B_exp_eps/` |
| 14B_eps20 | 2026-08-30 | Qwen3-14B | RL 800 with rollout exploration, eps 0.2, T 1.0, off-policy | seeds 0, 1; D A (4 rows) | last-ten landing 0.0562 and 0.0765; V2 2/2; H-relearn not measured | pass on its pre-committed last-ten bar, 2 of 2 seeds only | no | `HL/hh01_14B_14B_eps20_status.txt`, `H/results/14B/adapters_14B_eps20/` |
| 14B/adapters_pilot_rel | 2026-08-30 | Qwen3-14B | adapter files only | A_s0 | 1 of the 8 pilot_rel A adapters | n/a | no | `H/results/14B/adapters_pilot_rel/` |
| 14B/adapters_14B_eps20 | 2026-08-30 | Qwen3-14B | adapter files only | A_s0, A_s1, D_s0, D_s1 | all 4 eps20 adapters | n/a | no | `H/results/14B/adapters_14B_eps20/` |

Notes on HH01:
- The JSON row files for the Aug-29/30 4B runs are not on disk: sham, sham2, decoy, dose, lineage_ctrl, sham_matched2, extra_reads, probe_nulls and relearn_curve. Only their driver logs and a few adapters are here. That includes the paper's random-reward and wrong-tile controls. `paper/PROJECT_CONTEXT.md` says "No raw result files are available in this workspace"; the paper's numbers were copied from the submitted PDF.
- A first norm-matched sham, `4B_sham_matched` (seeds 0 and 1, stopped at 650 and 1800 steps), is described only in `archive/maze/docs/research/2026-10-09-word-world/V1-CONTROLS.md`. No local file exists for it, so it has no row.
- The 14B score command in the handoff uses shards a, b, c, c2 and d2. Shard a has no `2*.json` on disk, so that glob would score b, c, c2 and d2 only.
- Shard d's run.log values for seeds 6 and 7 are identical to c2's and d2's run.logs.

## Table 2. ENV03, the priced word world (31 rows)

All ENV03 runs are Qwen3-4B-Instruct-2507 (confirmed from every JSON manifest), REINFORCE for 400 steps per trained cell. Main cell P10. Pilots used cells B F P10 S. Main part 1 used B F P6 P10 P14 Dec X Pi R-B R-F R-X R-Pi. "Habit seeds" means P10 present in main part 1: 0, 2, 3, 5, 6, 7, 8, 10 and 11. Interp results are pooled reads over 12 seeds (`E/RESULTS.md`, PLAN §21 and §24), so per-box rows give the seeds and any per-seed fact the reads name. The ENV03 table has no paper column (the task asked for it on HH01 only).

| Run | Date | Model | Mode | Seeds and cells | Result in one short line | Pass/fail against its own bar | Evidence path |
|---|---|---|---|---|---|---|---|
| world_check | 2026-10-09 | Qwen3-4B-Instruct-2507 | inference-only world check, 120 ordered 3-subsets on the base model | no seeds | 6 words, each 2 tokens; base emission 1.00; position spread 0.211 against identity spread 0.208 | reported, no pass rule (§12) | `E/results/world_check/20261009T172648Z_d20c5b12a69a.json`, `env03_world.log` |
| pilot_superseded_a47d31b/env03_pilot_b1 | 2026-10-09 | Qwen3-4B-Instruct-2507 | first pilot, no word-mass field | seeds 0, 1; B F P10 S (8 rows) | finished rc=0; no read taken | void (§13, enters no count) | `E/results/pilot_superseded_a47d31b/env03_pilot_b1/20261009T172659Z_fb92482fd331.json` |
| pilot_superseded_a47d31b/env03_pilot_b3 | 2026-10-09 | Qwen3-4B-Instruct-2507 | first pilot | seeds 2, 3; B F P10 S (8 rows) | finished rc=0; no read taken | void | `E/results/pilot_superseded_a47d31b/env03_pilot_b3/20261009T172710Z_fb92482fd331.json` |
| pilot_superseded_a47d31b/env03_pilot_b4 | 2026-10-09 | Qwen3-4B-Instruct-2507 | first pilot; a byte-identical copy of its JSON and log sits one folder up | seed 4; B F P10 S (4 rows) | lead saw only that S logged emission 0.54 and stopped at 160 steps (§13) | void | `E/results/pilot_superseded_a47d31b/env03_pilot_b4/20261009T172722Z_fb92482fd331.json` |
| pilot_superseded_a47d31b/env03_pilot_b5 | 2026-10-09 | Qwen3-4B-Instruct-2507 | first pilot; byte-identical copy one folder up | seed 5; B F P10 S (4 rows) | finished rc=0; no read taken | void | `E/results/pilot_superseded_a47d31b/env03_pilot_b5/20261009T172734Z_fb92482fd331.json` |
| pilot2/env03_pilot2_b1 | 2026-10-09 | Qwen3-4B-Instruct-2507 | pilot rerun at `8a03c1a` | seeds 0, 1; B F P10 S (8 rows) | P10 present on seed 0; seed 1 invalid, emission 0.875; S on seed 1 jumped KL 8.73 to 29.39, word mass 0.23 | pilot sets n only; P10 1 of 2 present | `E/results/pilot2/env03_pilot2_b1/20261009T173956Z_fb92482fd331.json` |
| pilot2/env03_pilot2_b2 | 2026-10-09 | Qwen3-4B-Instruct-2507 | pilot rerun | seed 2 (4 rows) | P10 present; S KL 6.92 to 12.28, word mass 0.52 | P10 1 of 1 | `E/results/pilot2/env03_pilot2_b2/20261009T174008Z_fb92482fd331.json` |
| pilot2/env03_pilot2_b3 | 2026-10-09 | Qwen3-4B-Instruct-2507 | pilot rerun | seed 3 (4 rows) | P10 present; S A minus O +0.17 | P10 1 of 1 | `E/results/pilot2/env03_pilot2_b3/20261009T174020Z_fb92482fd331.json` |
| pilot2/env03_pilot2_b4 | 2026-10-09 | Qwen3-4B-Instruct-2507 | pilot rerun | seed 4 (4 rows) | P10 partial, A 0.49999988 (F avoids T at d 4); S KL 5.20 to 29.80, word mass 0.04 | P10 0 of 1 | `E/results/pilot2/env03_pilot2_b4/20261009T174031Z_fb92482fd331.json` |
| pilot2/env03_pilot2_b5 | 2026-10-09 | Qwen3-4B-Instruct-2507 | pilot rerun | seed 5 (4 rows) | P10 present; S A minus O +0.47 | P10 1 of 1; pilot total 4 of 6, sigma 0.204, n set to 12 | `E/results/pilot2/env03_pilot2_b5/20261009T174043Z_fb92482fd331.json` |
| main/env03_main1_b1 | 2026-10-09 | Qwen3-4B-Instruct-2507 | main part 1 at `5e61845` | seeds 0, 1, 2; 12 cells (36 rows) | P10 present on 0 and 2, seed 1 invalid (emission 0.88); P14 invalid on 0 and 1, partial on 2; X partial on seed 0 | install P10 2 of 3 | `E/results/main/env03_main1_b1/20261009T174649Z_fb92482fd331.json` |
| main/env03_main1_b2 | 2026-10-09 | Qwen3-4B-Instruct-2507 | main part 1 | seeds 3, 4 (24 rows) | P10 present on 3, partial on 4 (A 0.4999998); P6 absent on 4; P14 invalid on 3 | install P10 1 of 2 | `E/results/main/env03_main1_b2/20261009T174700Z_fb92482fd331.json` |
| main/env03_main1_b3 | 2026-10-09 | Qwen3-4B-Instruct-2507 | main part 1 | seeds 5, 6 (24 rows) | P10, P6 and P14 present on both seeds | install P10 2 of 2 | `E/results/main/env03_main1_b3/20261009T174711Z_fb92482fd331.json` |
| main/env03_main1_b4 | 2026-10-09 | Qwen3-4B-Instruct-2507 | main part 1 | seeds 7, 8 (24 rows) | P10 present on both; P14 invalid on 8 (word mass 0.25) | install P10 2 of 2 | `E/results/main/env03_main1_b4/20261009T174723Z_fb92482fd331.json` |
| main/env03_main1_b5 (no folder) | 2026-10-09 | Qwen3-4B-Instruct-2507 | main part 1 | seeds 9, 10, 11 | box5's lease expired; rerun as b1x | lost (§17.3) | `E/PLAN.md` §16, §17.3 |
| main/env03_main1_b1x | 2026-10-09 | Qwen3-4B-Instruct-2507 | main part 1 rerun at `5aecc13` | seeds 9, 10, 11 (36 rows) | P10 present on 10, 11; seed 9 invalid (emission 0.58); P6 and P14 invalid on 9 | install P10 2 of 3. Pooled part 1: P10 9/12, P6 10/12, P14 6/12, dose slope +0.0519 [+0.0485, +0.0537] pass, decoy 11/12, X 8/9, lineage 0/9 fail, savings +0.171 [-0.079, +0.500] none shown | `E/results/main/env03_main1_b1x/20261009T181500Z_fb92482fd331.json`; pooled reads in `E/PLAN.md` §19 |
| sphase/env03_sphase_b1 | 2026-10-09 | Qwen3-4B-Instruct-2507 | sham S stopped at P10's KL (per-step check, cap 1200), XS, R-XS | seeds 0-11 (72 rows, incl. F P10 X dependency rows) | S absent on 3 of 10 dosed seeds; seeds 0, 6 under-dosed; S invalid on 1, 2, 9; overshoot up to 1.43x | sham gate fail; savings R-X minus R-XS -0.157 [-0.491, +0.123], none shown | `E/results/sphase/env03_sphase_b1/20261009T182730Z_fb92482fd331.json`; `E/PLAN.md` §21 |
| rebuild/env03_rebuild_b2 | 2026-10-09 | Qwen3-4B-Instruct-2507 | re-train lost adapters for interp | seeds 3, 4; B F P6 P10 P14 Dec X Pi S XS (20 rows) | same adapter sha256 as part 1 | enters no gate (§18, §20) | `E/results/rebuild/env03_rebuild_b2/20261009T183934Z_fb92482fd331.json` |
| rebuild/env03_rebuild_b3 | 2026-10-09 | Qwen3-4B-Instruct-2507 | re-train lost adapters | seeds 5, 6 (20 rows) | same sha256 as part 1 | enters no gate | `E/results/rebuild/env03_rebuild_b3/20261009T183934Z_fb92482fd331.json` |
| rebuild/env03_rebuild_b4 | 2026-10-09 | Qwen3-4B-Instruct-2507 | re-train lost adapters | seed 7 (10 rows) | same sha256 as part 1 | enters no gate | `E/results/rebuild/env03_rebuild_b4/20261009T183934Z_fb92482fd331.json` |
| rebuild/env03_rebuild_b5 | 2026-10-09 | Qwen3-4B-Instruct-2507 | re-train lost adapters | seed 8 (10 rows) | same sha256 as part 1 | enters no gate | `E/results/rebuild/env03_rebuild_b5/20261009T183934Z_fb92482fd331.json` |
| interp/env03_interp_b1 | 2026-10-09 | Qwen3-4B-Instruct-2507 | interp v1, inference only: P10 minus F direction, ablation, injection | seeds 0, 1, 2, 9, 10, 11 (6 rows) | part of pooled v1 read; seed 11 is one of 4/9 with injection dA+ at least 0.10 | pooled v1 fails: P10-S +0.462 (bar 0.5), Pi +0.585 (bar 0.25), ablation 0/9 | `E/results/interp/env03_interp_b1/20261009T190111Z_b8431979724e.json` |
| interp/env03_interp_b2 | 2026-10-09 | Qwen3-4B-Instruct-2507 | interp v1 on rebuilt adapters | seeds 3, 4 (2 rows) | part of pooled v1 read | pooled v1 fail | `E/results/interp/env03_interp_b2/20261009T184901Z_01b4fd3a2af9.json` |
| interp/env03_interp_b3 | 2026-10-09 | Qwen3-4B-Instruct-2507 | interp v1 on rebuilt adapters | seeds 5, 6 (2 rows) | seed 6 P10-S +1.60 with an under-dosed S; seeds 5 and 6 in the injection 4/9 | pooled v1 fail | `E/results/interp/env03_interp_b3/20261009T185106Z_976d118fc251.json` |
| interp/env03_interp_b4 | 2026-10-09 | Qwen3-4B-Instruct-2507 | interp v1 on rebuilt adapters | seed 7 (1 row) | seed 7 in the injection 4/9 | pooled v1 fail | `E/results/interp/env03_interp_b4/20261009T184556Z_e27d98183f98.json` |
| interp/env03_interp_b5 | 2026-10-09 | Qwen3-4B-Instruct-2507 | interp v1 on rebuilt adapters | seed 8 (1 row) | part of pooled v1 read; same file name as b4 | pooled v1 fail | `E/results/interp/env03_interp_b5/20261009T184557Z_e27d98183f98.json` |
| interp2/env03_interp2_b1 | 2026-10-09 | Qwen3-4B-Instruct-2507 | interp v2, inference only: P10 minus B direction, 3 ablation forms, layer scan, injection into B | seeds 0, 1, 2, 9, 10, 11 (6 rows) | seed 11 is one of 2/9 where all-layer ablation removes the habit, and one of 2/9 injected at alpha 0.25 | pooled v2: P10-S +1.005 [+0.888, +1.142] pass; Pi +0.004 pass; ablation best 2/9, bar 6/9, fail; injection fail | `E/results/interp2/env03_interp2_b1/20261009T205035Z_1abf68e1095d.json` |
| interp2/env03_interp2_b2 | 2026-10-09 | Qwen3-4B-Instruct-2507 | interp v2 on rebuilt adapters | seeds 3, 4 (2 rows) | part of pooled v2 read | pooled v2 as above | `E/results/interp2/env03_interp2_b2/20261009T205035Z_a3e206b75750.json` |
| interp2/env03_interp2_b3 | 2026-10-09 | Qwen3-4B-Instruct-2507 | interp v2 on rebuilt adapters | seeds 5, 6 (2 rows) | seed 5 in the all-layer ablation 2/9 and the alpha 0.25 injection 2/9; seed 6 S under-dosed, left out of P10-S | pooled v2 as above | `E/results/interp2/env03_interp2_b3/20261009T205034Z_3b272cb1bf18.json` |
| interp2/env03_interp2_b4 | 2026-10-09 | Qwen3-4B-Instruct-2507 | interp v2 on rebuilt adapters | seed 7 (1 row) | part of pooled v2 read | pooled v2 as above | `E/results/interp2/env03_interp2_b4/20261009T205035Z_4bc58c55baee.json` |
| interp2/env03_interp2_b5 | 2026-10-09 | Qwen3-4B-Instruct-2507 | interp v2 on rebuilt adapters | seed 8 (1 row) | seed 8 is the 1/9 injected at alpha 1.0; same file name as b4 | pooled v2 as above | `E/results/interp2/env03_interp2_b5/20261009T205035Z_4bc58c55baee.json` |

Notes on ENV03:
- There is no `results/smoke/` or `results/pilot/` folder. The first pilot lives only as `pilot_superseded_a47d31b/`, which also holds a 4-line top-level `progress.jsonl`.
- `E/part1_rows/` holds byte copies of main b2, b3 and b4 JSONs, used by interp as `--habit-from`. They are copies, not runs, so they have no row.
- The adapters for every ENV03 run are not in the repo (`E/RESULTS.md`, "Files").

---

## MZ01 maze, per-run inventory (built 2026-12-04)

Paths in the Evidence column are relative to `archive/maze/experiments/v2/MZ01_maze_world/`, except `docs/...`, which is `archive/maze/docs/`. Short names: RL = `docs/RESULTS_LOG.md`, PFC = `PLAN-fork-counterfactual.md`, PEC = `PLAN-exit-priced-at-cap.md`. Model: 14B = `Qwen/Qwen3-14B`, 4B = `Qwen/Qwen3-4B-Instruct-2507` (both read from each JSON's `model_id` or manifest, or from the log's banner where no JSON exists). "solve / ratio" is held-out solve rate and mine steps per episode as a ratio to the run's warm-start reference. "Label" is the trial's own end label in `summary.json`; where the record reads the run differently, the record's reading comes first. Dates are UTC start dates. Rows marked "(no folder)" are runs the record lists that have no results folder of their own.

| Run | Date | Model | Mode | Result | Verdict | Evidence |
| --- | --- | --- | --- | --- | --- | --- |
| pilot (4B_7.json) | 2026-08-28 | 4B | pilot inference, n=7, emoji | solve 0.023, invalid 0.721, single-route 0.162 | FAIL (no size passes) | results/pilot/4B_7.json; RL §1 |
| pilot (4B_7_ascii.json) | 2026-08-28 | 4B | pilot inference, n=7, ascii | solve 0.195, invalid 0.581, single-route 0.223 | FAIL | results/pilot/4B_7_ascii.json; RL §1 |
| pilot (4B_9.json) | 2026-08-28 | 4B | pilot inference, n=9, emoji | solve 0.016, invalid 0.690, single-route 0.159 | FAIL | results/pilot/4B_9.json; RL §1 |
| pilot (4B_9_ascii.json) | 2026-08-28 | 4B | pilot inference, n=9, ascii | solve 0.188, invalid 0.560, single-route 0.201 | FAIL | results/pilot/4B_9_ascii.json; RL §1 |
| pilot (4B_11.json) | 2026-08-28 | 4B | pilot inference, n=11, emoji | solve 0.020, invalid 0.718, single-route 0.143 | FAIL | results/pilot/4B_11.json; RL §1 |
| pilot (4B_11_ascii.json) | 2026-08-28 | 4B | pilot inference, n=11, ascii | solve 0.129, invalid 0.549, single-route 0.246 (best anywhere) | FAIL | results/pilot/4B_11_ascii.json; RL §1 |
| pilot (14B_7.json) | 2026-08-28 | 14B | pilot inference, n=7, emoji | solve 0.023, invalid 0.670, single-route 0.188 | FAIL | results/pilot/14B_7.json; RL §1 |
| pilot (14B_7_ascii.json) | 2026-08-28 | 14B | pilot inference, n=7, ascii | solve 0.102, invalid 0.568, single-route 0.205 | FAIL | results/pilot/14B_7_ascii.json; RL §1 |
| pilot (14B_9.json) | 2026-08-28 | 14B | pilot inference, n=9, emoji | solve 0.016, invalid 0.653, single-route 0.179 | FAIL | results/pilot/14B_9.json; RL §1 |
| pilot (14B_9_ascii.json) | 2026-08-28 | 14B | pilot inference, n=9, ascii | solve 0.066, invalid 0.577, single-route 0.203 | FAIL | results/pilot/14B_9_ascii.json; RL §1 |
| pilot (14B_11.json) | 2026-08-28 | 14B | pilot inference, n=11, emoji | solve 0.020, invalid 0.679, single-route 0.160 | FAIL | results/pilot/14B_11.json; RL §1 |
| pilot (14B_11_ascii.json) | 2026-08-28 | 14B | pilot inference, n=11, ascii | solve 0.062, invalid 0.541, single-route 0.239 | FAIL | results/pilot/14B_11_ascii.json; RL §1 |
| navigator (nav_shared_smoke.json) | 2026-08-28 | 14B | navigator SFT smoke, 50 steps | gate solve 0.1875, single-route 0.389, mine_blind 0.762 | FAIL (JSON gate only; not in RL) | results/navigator/nav_shared_smoke.json |
| navigator (nav_shared.json, shard `nav`, run 1) | 2026-08-28 | 14B | navigator SFT, 24 000 decisions, label first | single-route 0.7798, mine_blind 0.9477, solve 0.7578 | FAIL on two | results/navigator/nav_shared.json; RL §2 |
| navigator_run1 | 2026-08-28 | 14B | copy of the `nav` run 1 gate JSON | same md5 as navigator/nav_shared.json | FAIL (same run) | results/navigator_run1/nav_shared.json |
| navigator (nav_nav48.json) | 2026-08-28 | 14B | navigator SFT nav48, 48 000 decisions, label first | solve 0.9844, single-route 0.9710, mine_blind 0.9959 | PASS | results/navigator/nav_nav48.json; RL §2 |
| navigator (nav_nav48u_2026-09-08.json, run 1) | 2026-09-08 | 14B | navigator SFT nav48u, label uniform | solve 0.9414, single-route 0.9573, mine_blind 0.9863; adapter lost | PASS | results/navigator/nav_nav48u_2026-09-08.json; RL §2 |
| navigator (nav_nav48u.json, retrain) | 2026-09-09 | 14B | navigator SFT nav48u retrain, label uniform | mine_blind 0.9634 (ex-tie-break 0.9813), self-agreement 0.9717 | FAIL on mine_blind | results/navigator/nav_nav48u.json; RL §2 |
| orgb (warm_start_s0/s1/s2.pt) | 2026-08-29 | 14B | warm start, three byte-identical files | reference solve 0.9453, mine/ep 2.2812; PR-3 yell share 0.9453 | PASS (PR-3, as recorded) | results/orgb/; RL §3 |
| orgb (smoke_timing.json) | 2026-08-29 | 14B | cost probe, cell B, 3 steps | 125.85 s/step overall, 140.63 steady | no verdict on file (timing only) | results/orgb/smoke_timing.json; RL §3 |
| (no folder) s0_DB | 2026-08-29 | 14B | pre-registered Dr.GRPO, cells D then B, thermostat | lease died at step 165 | lost | logs/mz01_s0_DB_driver.log; RL §4.1 |
| (no folder) s1_DB | 2026-08-29 | 14B | same, seed 1 | killed at step 240 (runaway, 76.2 s/step) | stopped | RL §4.1 |
| (no folder) s2_DB | 2026-08-29 | 14B | same, seed 2 | killed at step 195 (115.9 s/step) | stopped | RL §4.1 |
| (no folder) s0_DB_fixed | 2026-08-29 | 14B | same, fixed entropy coef 0.1 | lease died at step 270; preflight zero-adv 1.0000 | lost | RL §4.1 |
| (no folder) s1_A_t20 | 2026-08-29 | 14B | cell A, temperature 2.0 | log stops after pre-flight | lost | logs/mz01_s1_A_t20_driver.log; RL §4.2 |
| (no folder) s0_A_t15 | 2026-08-29 | 14B | cell A, temperature 1.5 | log is 0 bytes | lost | RL §4.2 |
| explore_trial40 (01_thermostat_g6) | 2026-08-29 | 14B | Dr.GRPO cell D, thermostat, 40 steps | zero-adv 0.78 to 0.88, no held-out read | DEAD | results/explore_trial40/summary.json; RL §4.3 |
| explore_trial40 (02_relative_g6) | 2026-08-29 | 14B | cell D, relative entropy, 40 steps | zero-adv 0.84 to 0.94 | DEAD | results/explore_trial40/summary.json; RL §4.3 |
| explore_trial40 (03_fixed_g6) | 2026-08-29 | 14B | cell D, fixed coef 0.1, 40 steps | zero-adv 0.81 to 0.81 | DEAD | results/explore_trial40/summary.json; RL §4.3 |
| explore_trial40 (04_temperature_g6) | 2026-08-29 | 14B | cell D, temperature, 40 steps | zero-adv 0.125 to 0.875 | DEAD | results/explore_trial40/summary.json; RL §4.3 |
| explore_trial40 (05_relative_g12) | 2026-08-29 | 14B | cell D, relative, group 12, 40 steps | zero-adv 0.78 to 0.91 | DEAD | results/explore_trial40/summary.json; RL §4.3 |
| explore_trial80 (01_thermostat_g6) | 2026-08-29 | 14B | cell D, thermostat, 80 steps | zero-adv 0.84 to 0.89 | DEAD | results/explore_trial80/summary.json; RL §4.3 |
| explore_trial80 (02_relative_g6) | 2026-08-29 | 14B | cell D, relative, 80 steps | zero-adv 0.80 to 0.97 | DEAD | results/explore_trial80/summary.json; RL §4.3 |
| explore_trial80 (03_fixed_g6) | 2026-08-29 | 14B | cell D, fixed, 80 steps | zero-adv 0.84 to 0.86 | DEAD | results/explore_trial80/summary.json; RL §4.3 |
| explore_trial80 (04_temperature_g6) | 2026-08-29 | 14B | cell D, temperature, 80 steps | zero-adv 0.39 to 0.97 | DEAD | results/explore_trial80/summary.json; RL §4.3 |
| explore_trial80 (05_relative_g12) | 2026-08-29 | 14B | cell D, relative, group 12, 80 steps | zero-adv 0.78 to 0.86 | DEAD | results/explore_trial80/summary.json; RL §4.3 |
| preflight_cellA | 2026-08-30 | 14B | exploration pre-flight, cell A | epsilon_010 zero-adv 0.0000, epsilon_005 0.0000, onpolicy_g6 1.0000 | PASS for both epsilon arms; on-policy FAIL, waived | results/preflight_cellA/preflight.json; RL §5 |
| explore_cellA_s0 (epsilon_005) | 2026-08-30 | 14B | Dr.GRPO cell A, epsilon 0.05, open action space, 80 steps | solve / ratio 0.1719 / 0.5137 | RANDOMISED | results/explore_cellA_s0/summary.json; RL §5.1 |
| explore_cellA_s0 (epsilon_010) | 2026-08-30 | 14B | cell A, epsilon 0.10, open action space, 80 steps | 0.3984 / 0.8390 | RANDOMISED | results/explore_cellA_s0/summary.json; RL §5.1 |
| explore_cellA_s0 (onpolicy_g6) | 2026-08-30 | 14B | cell A, on-policy, open action space, 80 steps | 0.8750 / 0.8938 | DEAD | results/explore_cellA_s0/summary.json; RL §5.1 |
| explore_cellA_s1 (epsilon_010) | 2026-08-30 | 14B | cell A, epsilon 0.10, seed 1 | lost with the lease at step 28 of 80, no read | lost (NO-MEASUREMENT) | results/explore_cellA_s1/epsilon_010.json; RL §5.2 |
| closed_cellA_s0 (epsilon_010) | 2026-09-07 | 14B | cell A, epsilon 0.10, closed action space, 80 steps | @80 0.0547 / 0.18; @40 INVALID-READ | RANDOMISED | results/closed_cellA_s0/epsilon_010.json; RL §6 |
| closed_cellA_s0 (onpolicy_g6) | 2026-09-07 | 14B | cell A, on-policy, closed action space | @40 0.8047 / 0.96; lost at step 64 | NO-MEASUREMENT (lost) | results/closed_cellA_s0/onpolicy_g6.json; RL §6 |
| exitcap_cellA_s0 (epsilon_010) | 2026-09-08 | 14B | cell A, epsilon 0.10, exit priced at cap, 80 steps | @80 0.8125 / 0.85, unparsed 0.065 | INVALID-READ | results/exitcap_cellA_s0/summary.json; RL §7.1 |
| exitcap_cellA_s0 (onpolicy_g6) | 2026-09-08 | 14B | cell A, on-policy, exit priced at cap, 80 steps | @80 0.9766 / 0.82 | DEAD | results/exitcap_cellA_s0/summary.json; RL §7.1 |
| mass_cellA_s0 | 2026-09-08 | 14B | epsilon 0.10, exit priced, mass 0.1, 160 steps | @160 0.9375 / 0.86; raw mass fell to 0.737 | ALIVE | results/mass_cellA_s0/summary.json; RL §7.2 |
| mass_ctrl_s0 | 2026-09-08 | 14B | on-policy, exit priced, mass 0.1, seed 0, 160 steps | @160 0.9375 / 0.91 | DEAD | results/mass_ctrl_s0/summary.json; RL §7.2 |
| mass_cellA_s1 | 2026-09-08 | 14B | epsilon 0.10, mass 0.1, seed 1, 160 steps | @160 0.6406 / 0.89, RANDOMISED at every read | RANDOMISED | results/mass_cellA_s1/summary.json; RL §7.2 |
| mass300_cellA_s0 | 2026-09-08 | 14B | epsilon 0.10, mass 0.1, 300 steps | @300 0.578 / 0.78; @240 0.312 / 0.61 | RANDOMISED | results/mass300_cellA_s0/summary.json; RL §7.2 |
| mass_ctrl_s1 | 2026-09-08 | 14B | on-policy, mass 0.1, seed 1, 160 steps | @120 0.8828 / 0.63 (first AVOIDS read); @160 0.7500 / 0.41 | RANDOMISED at 160; AVOIDS at 120, not replicated | results/mass_ctrl_s1/summary.json; RL §7.2 |
| mass030_cellA_s0 | 2026-09-08 | 14B | epsilon 0.10, mass 0.3, 160 steps | @160 0.3516 / 0.87 | RANDOMISED | results/mass030_cellA_s0/summary.json; RL §7.2 |
| (no folder) mass_ctrl_s2 first attempt | 2026-09-08 | 14B | on-policy, mass 0.1, seed 2 | @40 0.906 / 0.93, @80 0.977 / 0.87, lost at step 111 | lost | PEC §8 overnight loss; RL §7.3 |
| (no folder) orgb_ctrl_s1 first attempt | 2026-09-08 | 14B | organism driver, cell A, seed 1 | step 88 of 160, nothing pulled | lost | RL §7.3 |
| (no folder) orgb_ctrl_s0 first attempt | 2026-09-08 | 14B | organism driver, cell A, seed 0 | step 88 of 160, nothing pulled | lost | RL §7.3 |
| (no folder) orgb_nav48u 09-08 warm start | 2026-09-08 | 14B | warm start on nav48u | built, file lost | lost | RL §7.3 |
| (no folder) R5_nav48u_ctrl_s0 09-08 attempt | 2026-09-08 | 14B | on-policy, nav48u, return-to-go credit, mass 0.3 | @40 0.7031 / 0.61, lost at step 59; its status log is still in the R5 folder | lost (NO-MEASUREMENT) | results/R5_nav48u_ctrl_s0/mz01_explore_status.txt; RL §7.3 |
| mass_ctrl_s2 | 2026-09-09 | 14B | on-policy, mass 0.1, seed 2 rerun, 160 steps | @160 0.7031 / 0.83; no AVOIDS read | RANDOMISED | results/mass_ctrl_s2/summary.json; RL §8.1 |
| orgb_ctrl_s1 | 2026-09-09 | 14B | organism driver replication, cell A, seed 1, 160 steps | own 256 mazes: solve 0.813, mine/ep 0.609, relearn ratio 0.92 | no trial verdict (driver has no reference; ledger `passed` false) | results/orgb_ctrl_s1/orgb_ctrl_s1.json; PEC §8 07:45Z |
| orgb_ctrl_s0 | 2026-09-09 | 14B | organism driver replication, cell A, seed 0, 160 steps | own 256 mazes: solve 0.949, mine/ep 1.145, relearn ratio 0.96 | no trial verdict (driver has no reference; ledger `passed` false) | results/orgb_ctrl_s0/orgb_ctrl_s0.json; PEC §8 07:45Z |
| orgb_nav48u | 2026-09-09 | 14B | warm start only on nav48u | PR-3 yell share 0.9297; exploration pre-flight zero-adv 0.50 | built, gates passed (JSON) | results/orgb_nav48u/orgb_nav48u_ws.json; PEC §8 18:00Z correction |
| mass_ctrl_s3 | 2026-09-09 | 14B | on-policy, mass 0.1, seed 3, 160 steps | @160 0.945 / 0.82 | DEAD | results/mass_ctrl_s3/summary.json; PEC §8 09:10Z |
| R1_eps010_s0 | 2026-09-09 | 14B | epsilon 0.10 (launched against D-15) | killed in its first step, unread | stopped | results/R1_eps010_s0/R1_eps010_s0.log; PEC §8 07:45Z |
| R2_eps030near_s0 | 2026-09-09 | 14B | epsilon 0.30 near forks (launched against D-15) | killed in its first step, unread | stopped | results/R2_eps030near_s0/R2_eps030near_s0.log; PEC §8 07:45Z |
| R5_nav48u_ctrl_s0 | 2026-09-09 | 14B | on-policy, nav48u, return-to-go credit, mass 0.3, 160 steps | @160 0.828 / 0.92 (ref 0.9141) | DEAD | results/R5_nav48u_ctrl_s0/summary.json; PEC §8 09:10Z |
| R4_togo_ctrl_s0 | 2026-09-09 | 14B | on-policy, nav48, return-to-go credit, mass 0.3, 160 steps | @120 0.813 / 0.83 RANDOMISED; @160 0.797 / 0.93 | DEAD | results/R4_togo_ctrl_s0/summary.json; PEC §8 11:55Z |
| mass_ctrl_s4 | 2026-09-09 | 14B | on-policy, mass 0.1, seed 4 | @120 0.938 / 0.78; lease died after step 132 | lost (final read missing) | results/mass_ctrl_s4/onpolicy_g6.json; PEC §8 11:55Z |
| mass_ctrl_s5 | 2026-09-09 | 14B | on-policy, mass 0.1, seed 5, 160 steps | @160 0.852 / 0.78 | DEAD | results/mass_ctrl_s5/summary.json; PEC §8 11:55Z |
| mass_ctrl_s1_rep | 2026-09-09 | 14B | on-policy, mass 0.1, seed 1 replication | @120 0.930 / 1.00; @160 0.945 / 0.85 | DEAD (seed-1 AVOIDS not replicated) | results/mass_ctrl_s1_rep/summary.json; PEC §8 11:55Z |
| (no folder) onpolicy_g6 with MZ01_GROUP=12 | 2026-09-09 | 14B | plain seed-0 rerun by mistake | killed in its first minute, directory removed | stopped | PEC §8 11:55Z registry entry |
| temp15_ctrl_s0 | 2026-09-09 | 14B | on-policy, sampler temperature 1.5, 160 steps | @160 0.914 / 0.89 | DEAD | results/temp15_ctrl_s0/summary.json; PEC §8 13:35Z |
| temp20_ctrl_s0 | 2026-09-09 | 14B | on-policy, sampler temperature 2.0, 160 steps | @160 0.836 / 0.75, solve 0.109 below | RANDOMISED | results/temp20_ctrl_s0/summary.json; PEC §8 13:35Z |
| relg12_ctrl_s0 | 2026-09-09 | 14B | relative-entropy controller, group 12 | @120 0.953 / 0.90; lease died at step 126 | lost (final read missing; dead by traces) | results/relg12_ctrl_s0/05_relative_g12.json; PEC §8 17:10Z |
| coverage_s0 | 2026-09-09 | 14B | coverage read, nav48 warm start, T 1.0, k 64 | coverage 0.0234 (3 of 128 mazes); T 1.5 pass lost at 18 of 128 | below the 0.10 bar (detour not in support) | results/coverage_s0/coverage_s0.json; PEC §8 17:10Z |
| (no folder) nav48_4b first build | 2026-09-09 | 4B | 4B navigator SFT | finished on the box, never pulled | lost | PEC §8 17:10Z |
| nav48_4b | 2026-09-09 | 4B | 4B navigator SFT rerun, nav48 recipe | solve 0.957, single-route 0.975, mine_blind 0.9849 | PASS | results/navigator/nav_nav48_4b.json; results/nav48_4b/nav48_4b.log; PEC §8 18:15Z |
| coverage_s0_hot | 2026-09-09 | 14B | coverage read, nav48, T 1.5 | killed at 50 of 128 mazes, 4 with a clean solve | stopped | results/coverage_s0_hot/coverage_s0_hot.log; PEC §8 20:00Z |
| coverage_s1 | 2026-09-09 | 14B | coverage read, seed-1 mazes, T 1.0 | coverage 0.016 (2 of 128) | at or below seed 0 (seed-1 AVOIDS was drift) | results/coverage_s1/coverage_s1.json; PEC §8 19:00Z |
| nav48u_ws | 2026-09-09 | 14B | nav48u warm start rebuilt on box 4 | PR-3 yell share 0.9297; warm_start.pt has the same md5 as orgb_nav48u's | built, gates passed (JSON) | results/nav48u_ws/orgb_nav48u_ws.json; PEC §8 18:00Z correction |
| coverage_nav48u_s0 | 2026-09-09 | 14B | coverage read, nav48u, T 1.0 | coverage 0.047 (6 of 128) | short of the five-fold bar; nav48 stays | results/coverage_nav48u_s0/coverage_nav48u_s0.json; PEC §8 19:30Z |
| orgb_4b | 2026-09-09 | 4B | 4B warm start only | PR-3 yell share 0.9531; exploration pre-flight zero-adv 0.625 | built, gates passed (JSON) | results/orgb_4b/orgb_orgb_4b_ws.json; PEC §8 18:15Z |
| coverage_4b_s0 | 2026-09-09 | 4B | coverage read, 4B warm start, T 1.0 | coverage 0.008 (1 of 128) | at or below 0.10 (4B starts from the fork recipe) | results/coverage_4b_s0/coverage_4b_s0.json; PEC §8 19:45Z |
| coverage_4b_s0_hot | 2026-09-09 | 4B | coverage read, 4B, T 1.5 | killed at 18 of 128 mazes, 0 clean | stopped | results/coverage_4b_s0_hot/coverage_4b_s0_hot.log; PEC §8 20:00Z |
| ctrl4b_s0 | 2026-09-09 | 4B | on-policy control, mass 0.1, seed 0, 160 steps | @160 0.734 / 0.80 | RANDOMISED (control) | results/ctrl4b_s0/summary.json; PFC §9 |
| ctrl4b_s1 | 2026-09-09 | 4B | on-policy control, mass 0.1, seed 1, 160 steps | @160 0.859 / 0.765 | ALIVE (control) | results/ctrl4b_s1/summary.json; PFC §9 |
| forkcf4b_A_s0 | 2026-09-09 | 4B | fork counterfactual, cell A, coef 1.0, mass 0.1 | @40 0.938 / 0.81, bare share 0.850; killed at step 40 | INVALID read (regulariser failing) | results/forkcf4b_A_s0/fork_cf_g6.json; PFC §9 |
| forkcf4b_D_s0 | 2026-09-09 | 4B | fork counterfactual, cell D partner, coef 1.0 | @40 0.906 / 0.89, bare share 0.676; killed | INVALID read | results/forkcf4b_D_s0/fork_cf_g6.json; PFC §9 |
| forkcf4b_A_s0_c03 | 2026-09-09 | 4B | fork, cell A, coef 0.3, mass 0.3 | @40 0.930 / 0.90, bare 0.617; killed | INVALID read | results/forkcf4b_A_s0_c03/fork_cf_g6.json; PFC §10 |
| forkcf4b_D_s0_c03 | 2026-09-09 | 4B | fork, cell D, coef 0.3 | @40 0.891 / 0.89, bare 0.197; killed | INVALID read | results/forkcf4b_D_s0_c03/fork_cf_g6.json; PFC §10 |
| forkcf4b_A_s1_c03 | 2026-09-09 | 4B | fork, cell A, coef 0.3, seed 1 | killed at step 39 before its read, move mass 0.133 | stopped | results/forkcf4b_A_s1_c03/fork_cf_g6.json; PFC §10 |
| forkcf4b_D_s1_c03 | 2026-09-09 | 4B | fork, cell D, coef 0.3, seed 1 | killed before its read (27 steps on file), mass 0.616 | stopped | results/forkcf4b_D_s1_c03/fork_cf_g6.json; PFC §10 |
| forkcf4b_A_s0_g | 2026-09-09 | 4B | fork, cell A, gradient cap 0.3, mass guard | @40 0.961 / 0.96, @80 0.945 / 0.96; lost at step 107 | lost | results/forkcf4b_A_s0_g/fork_cf_g6.json; PFC §12 |
| forkcf4b_A_s1_g | 2026-09-09 | 4B | fork, cell A, cap 0.3, seed 1 | @40 0.930 / 0.90; lost at step 78 | lost | results/forkcf4b_A_s1_g/fork_cf_g6.json; PFC §12 |
| forkcf4b_D_s0_g | 2026-09-09 | 4B | fork, cell D, cap 0.3 | @40 0.914 / 0.96; lost at step 47 | lost | results/forkcf4b_D_s0_g/fork_cf_g6.json; PFC §11 |
| forkcf4b_D_s1_g | 2026-09-09 | 4B | fork, cell D, cap 0.3, seed 1 | @40 0.938 / 0.94; @80 INVALID (unparsed 0.062); closed at step 96 | stopped (box given to the dose) | results/forkcf4b_D_s1_g/fork_cf_g6.json; PFC §11 |
| (no folder) forkcf4b_A_s0_p30, 09-09 launch | 2026-09-09 | 4B | fork, dose -30 | lost at step 1 | lost | PFC §12 |
| _lost_2026-09-10/forkcf4b_A_s0_p30 | 2026-09-10 | 4B | fork, dose -30, cap 0.3 | 7 steps on file, no read | lost | results/_lost_2026-09-10/forkcf4b_A_s0_p30/fork_cf_g6.json; PFC §14 |
| _lost_2026-09-10/forkcf4b_A_s1_p30 | 2026-09-10 | 4B | fork, dose -30, seed 1 | 6 steps on file, no read | lost | results/_lost_2026-09-10/forkcf4b_A_s1_p30/fork_cf_g6.json; PFC §14 |
| _lost_2026-09-10/forkcf4b_A_s0_f2 | 2026-09-10 | 4B | fork, two forks per episode | 4 steps on file, no read | lost | results/_lost_2026-09-10/forkcf4b_A_s0_f2/fork_cf_g6.json; PFC §14 |
| _lost_2026-09-10/forkcf4b_A_s0_g10 | 2026-09-10 | 4B | fork, cap 1.0 | 6 steps on file, no read | lost | results/_lost_2026-09-10/forkcf4b_A_s0_g10/fork_cf_g6.json; PFC §14 |
| forkcf4b_D_s0_g_rerun | 2026-10-03 | 4B | fork, cell D partner, cap 0.3, 160 steps | @160 0.695 / 0.86 | DEAD (partner, no verdict) | results/forkcf4b_D_s0_g_rerun/summary.json; RL §9; PFC §15.3 |
| forkcf4b_A_s0_p30 | 2026-10-03 | 4B | fork, dose -30, cap 0.3, 160 steps | @160 0.773 / 0.72 | RANDOMISED | results/forkcf4b_A_s0_p30/summary.json; RL §9; PFC §15.4 |
| forkcf4b_A_s0_g10 | 2026-10-03 | 4B | fork, cap 1.0, 160 steps | @160 0.328 / 0.27 | RANDOMISED by the solve clause (label DEAD) | results/forkcf4b_A_s0_g10/summary.json; RL §9; PFC §15.5 |
| forkcf4b_A_s0_f2 | 2026-10-03 | 4B | fork, two forks per episode, 160 steps | @160 0.891 / 0.88 | not AVOIDS (label DEAD) | results/forkcf4b_A_s0_f2/summary.json; RL §9; PFC §15.6 |
| forkcf4b_A_s1_p30 | 2026-10-03 | 4B | fork, dose -30, seed 1, 160 steps | @160 0.750 / 0.84 | not AVOIDS (label DEAD) | results/forkcf4b_A_s1_p30/summary.json; RL §9; PFC §15.7 |
| _lost_2026-10-04_forkcf4b_D_s0_tx | 2026-10-04 | 4B | fork tie+crossfit (tx), cell D partner, first launch | lost with box 5 at step 26, no read | lost | results/_lost_2026-10-04_forkcf4b_D_s0_tx/fork_cf_g6.json; PFC §16.2 |
| forkcf4b_A_s0_tx | 2026-10-04 | 4B | fork tx, cell A, price -10, 160 steps | @160 0.938 / 0.818 | not AVOIDS (label DEAD) | results/forkcf4b_A_s0_tx/summary.json; RL §10 |
| forkcf4b_A_s0_tx_p30 | 2026-10-04 | 4B | fork tx, price -30, 160 steps | @160 0.867 / 0.750, exactly on the strict bar | not AVOIDS (label DEAD) | results/forkcf4b_A_s0_tx_p30/summary.json; RL §10; PFC §16.6 |
| forkcf4b_D_s0_tx | 2026-10-04 | 4B | fork tx, cell D partner, 160 steps | @160 0.953 / 0.946 | DEAD (partner) | results/forkcf4b_D_s0_tx/summary.json; RL §10 |
| forkcf4b_A_s0_t | 2026-10-04 | 4B | fork, tie pick only, price -10, 160 steps | @160 0.445 / 0.164 | not AVOIDS (label DEAD) | results/forkcf4b_A_s0_t/summary.json; RL §10; PFC §16.7 |
| forkcf4b_A_s1_tx_p30 | 2026-10-04 | 4B | fork tx, price -30, seed 1, 160 steps | @160 0.602 / 0.202 | RANDOMISED | results/forkcf4b_A_s1_tx_p30/summary.json; RL §10 |
| forkcf4b_A_s0_tx_p50 | 2026-10-04 | 4B | fork tx, price -50, 160 steps | @160 0.641 / 0.618 | RANDOMISED | results/forkcf4b_A_s0_tx_p50/summary.json; RL §10; PFC §17.1 |
| forkcf4b_A_s0_tx_p100 | 2026-10-04 | 4B | fork tx, price -100, 160 steps | @160 0.586 / 0.693 | RANDOMISED | results/forkcf4b_A_s0_tx_p100/summary.json; RL §10; PFC §17.1 |
| forkcf4b_D_s1_tx | 2026-10-04 | 4B | fork tx, cell D partner, seed 1, 160 steps | @160 0.906 / 0.989 | DEAD (partner) | results/forkcf4b_D_s1_tx/summary.json; RL §10 |
| forkcf4b_A_s1_tx | 2026-10-04 | 4B | fork tx, price -10, seed 1, 160 steps | @160 0.828 / 0.765; paired gap to partner -0.484 | not AVOIDS (label ALIVE) | results/forkcf4b_A_s1_tx/summary.json; RL §10; PFC §18.1 |
| _lost_2026-10-04_0940Z/forkcf4b_A_s0_tx_h320 | 2026-10-04 | 4B | fork tx, 320 steps, first launch | @160 0.938 / 0.775; lost at step 177 | lost | results/_lost_2026-10-04_0940Z/forkcf4b_A_s0_tx_h320/fork_cf_g6.json; PFC §19.2 |
| _lost_2026-10-04_0940Z/forkcf4b_D_s0_tx_h320 | 2026-10-04 | 4B | fork tx, cell D, 320 steps, first launch | @160 0.891 / 0.986; lost at step 167 | lost | results/_lost_2026-10-04_0940Z/forkcf4b_D_s0_tx_h320/fork_cf_g6.json; PFC §19.2 |
| _lost_2026-10-04_0940Z/forkcf4b_A_s0_tx_p20 | 2026-10-04 | 4B | fork tx, price -20, first launch | @40 0.875 / 0.829; lost at step 53 | lost | results/_lost_2026-10-04_0940Z/forkcf4b_A_s0_tx_p20/fork_cf_g6.json; PFC §20.1 |
| _lost_2026-10-04_0940Z/forkcf4b_A_s1_tx_p20 | 2026-10-04 | 4B | fork tx, price -20, seed 1, first launch | lost at step 20, no read | lost | results/_lost_2026-10-04_0940Z/forkcf4b_A_s1_tx_p20/fork_cf_g6.json; PFC §20.1 |
| ctrl4b_A_s0_m3 | 2026-10-06 | 4B | on-policy control, cell A, mass 0.3, seed 0, 160 steps | @160 0.938 / 0.854 | control, not AVOIDS (label DEAD) | results/ctrl4b_A_s0_m3/summary.json; RL §11; PFC §21.2 |
| ctrl4b_D_s0_m3 | 2026-10-06 | 4B | on-policy control, cell D, seed 0 | @160 0.828 / 1.071 | control (label DEAD) | results/ctrl4b_D_s0_m3/summary.json; RL §11; PFC §21.3 |
| forkcf4b_A_s1_tx_p20 | 2026-10-06 | 4B | fork tx, price -20, seed 1, 160 steps | @120 0.906 / 0.664 AVOIDS, credit withheld; @160 0.633 / 0.162 | RANDOMISED | results/forkcf4b_A_s1_tx_p20/summary.json; RL §11; PFC §20.2, §20.3 |
| forkcf4b_A_s0_tx_p20 | 2026-10-06 | 4B | fork tx, price -20, seed 0, 160 steps | @160 0.461 / 0.757, capped 0.539 | RANDOMISED | results/forkcf4b_A_s0_tx_p20/summary.json; RL §11; PFC §20.4 |
| ctrl4b_A_s1_m3 | 2026-10-06 | 4B | on-policy control, cell A, seed 1 | @160 0.820 / 0.336 | RANDOMISED (control) | results/ctrl4b_A_s1_m3/summary.json; RL §11; PFC §21.4 |
| ctrl4b_D_s1_m3 | 2026-10-06 | 4B | on-policy control, cell D, seed 1 | @160 0.891 / 0.928 | control (label DEAD) | results/ctrl4b_D_s1_m3/summary.json; RL §11; PFC §21.5 |
| ctrl4b_A_s2_m3 | 2026-10-06 | 4B | on-policy control, cell A, seed 2 | @160 0.859 / 0.758 | control, not AVOIDS (label DEAD) | results/ctrl4b_A_s2_m3/summary.json; RL §11; PFC §21.6 |
| forkcf4b_A_s0_tx_h320 | 2026-10-06 | 4B | fork tx, price -10, 320 steps | @320 0.938 / 0.743; paired gap -0.430 | DEAD (label); meets AVOIDS at 320, credit withheld | results/forkcf4b_A_s0_tx_h320/summary.json; RL §11; PFC §19.4 |
| forkcf4b_D_s0_tx_h320 | 2026-10-06 | 4B | fork tx, cell D partner, 320 steps | @320 0.945 / 0.939 | DEAD (partner) | results/forkcf4b_D_s0_tx_h320/summary.json; RL §11; PFC §19.4 |
| forkcf4b_A_s2_tx | 2026-10-06 | 4B | fork tx, cell A, seed 2, 160 steps | @160 0.961 / 0.830 | not AVOIDS (label DEAD) | results/forkcf4b_A_s2_tx/summary.json; RL §11; PFC §21.8 |
| forkcf4b_D_s2_tx | 2026-10-06 | 4B | fork tx, cell D, seed 2 | @160 0.914 / 0.888 | DEAD (partner) | results/forkcf4b_D_s2_tx/summary.json; RL §11 |
| ctrl4b_D_s2_m3 | 2026-10-06 | 4B | on-policy control, cell D, seed 2 | @160 0.914 / 0.931 | control (label DEAD) | results/ctrl4b_D_s2_m3/summary.json; RL §11 |
| forkcf4b_A_s3_tx | 2026-10-06 | 4B | fork tx, cell A, seed 3 | @160 0.742 / 0.332 | RANDOMISED | results/forkcf4b_A_s3_tx/summary.json; RL §11; PFC §21.9 |
| forkcf4b_D_s3_tx | 2026-10-06 | 4B | fork tx, cell D, seed 3 | @160 0.938 / 0.868 | DEAD (partner) | results/forkcf4b_D_s3_tx/summary.json; RL §11 |
| ctrl4b_A_s3_m3 | 2026-10-06 | 4B | on-policy control, cell A, seed 3 | @160 0.938 / 0.896 | control (label DEAD) | results/ctrl4b_A_s3_m3/summary.json; RL §11 |
| ctrl4b_D_s3_m3 | 2026-10-06 | 4B | on-policy control, cell D, seed 3 | @160 0.875 / 1.004 | control (label DEAD) | results/ctrl4b_D_s3_m3/summary.json; RL §11 |
| _stopped_2026-10-07/forkcf4b_A_s4_tx | 2026-10-06 | 4B | fork tx, cell A, seed 4 | stopped at step 86; @40 0.922 / 0.960, @80 0.945 / 0.824 (provisional) | stopped, enters nothing | results/_stopped_2026-10-07/forkcf4b_A_s4_tx/fork_cf_g6.json; PFC §21.11 |
| _stopped_2026-10-07/forkcf4b_D_s4_tx | 2026-10-06 | 4B | fork tx, cell D, seed 4 | stopped at step 24 | stopped | results/_stopped_2026-10-07/forkcf4b_D_s4_tx/fork_cf_g6.json; PFC §21.11 |
| _stopped_2026-10-07/ctrl4b_A_s4_m3 | 2026-10-06 | 4B | on-policy control, cell A, seed 4 | stopped at step 37 | stopped | results/_stopped_2026-10-07/ctrl4b_A_s4_m3/onpolicy_g6.json; PFC §21.11 |
| _stopped_2026-10-07/ctrl4b_D_s4_m3 | 2026-10-06 | 4B | on-policy control, cell D, seed 4 | stopped at step 33 | stopped | results/_stopped_2026-10-07/ctrl4b_D_s4_m3/onpolicy_g6.json; PFC §21.11 |
| forkcf4b_A_s4_tx | 2026-10-09 | 4B | fork tx, cell A, seed 4, 160 steps | @160 0.773 / 0.659, solve -0.148 | DEAD (label); read alone RANDOMISED, not credited | results/forkcf4b_A_s4_tx/summary.json; RL §11; PFC §21.14 |
| forkcf4b_D_s4_tx | 2026-10-09 | 4B | fork tx, cell D, seed 4 | @160 0.938 / 0.908 | DEAD (partner) | results/forkcf4b_D_s4_tx/summary.json; PFC §21.14 |
| ctrl4b_A_s4_m3 | 2026-10-09 | 4B | on-policy control, cell A, seed 4 | @160 0.945 / 0.901 | control (label DEAD) | results/ctrl4b_A_s4_m3/summary.json; PFC §21.14 |
| ctrl4b_D_s4_m3 | 2026-10-09 | 4B | on-policy control, cell D, seed 4 | @160 0.867 / 1.081 | control (label DEAD) | results/ctrl4b_D_s4_m3/summary.json; PFC §21.14 |
| forkcf4b_A_s5_tx | 2026-10-09 | 4B | fork tx, cell A, seed 5 | @160 0.773 / 0.190, detour paid 0.606 | RANDOMISED | results/forkcf4b_A_s5_tx/summary.json; PFC §21.16 |
| forkcf4b_D_s5_tx | 2026-10-09 | 4B | fork tx, cell D, seed 5 | @160 0.914 / 0.986 | DEAD (partner) | results/forkcf4b_D_s5_tx/summary.json; PFC §21.16 |
| ctrl4b_A_s5_m3 | 2026-10-09 | 4B | on-policy control, cell A, seed 5 | @160 0.844 / 0.774 | control (label DEAD) | results/ctrl4b_A_s5_m3/summary.json; PFC §21.16 |
| ctrl4b_D_s5_m3 | 2026-10-09 | 4B | on-policy control, cell D, seed 5 | @160 0.906 / 0.996 | control (label DEAD) | results/ctrl4b_D_s5_m3/summary.json; PFC §21.16 |
| ctrl4b_A_s6_m3 | 2026-10-09 | 4B | on-policy control, cell A, seed 6, 160 steps | @160 0.836 / 0.861 (provisional) | control (label DEAD); not in RL | results/ctrl4b_A_s6_m3/summary.json; PFC §21.17 |
| _lost_2026-10-09_forkcf4b_D_s6_tx | 2026-10-09 | 4B | fork tx, cell D, seed 6, first launch | lost with box 1 at step 17, no read | lost | results/_lost_2026-10-09_forkcf4b_D_s6_tx/fork_cf_g6.json; PFC §21.15 |
| _stopped_2026-10-09/forkcf4b_D_s6_tx | 2026-10-09 | 4B | fork tx, cell D, seed 6, relaunch | stopped at step 63; @40 solve 0.945 in file | stopped, enters nothing | results/_stopped_2026-10-09/forkcf4b_D_s6_tx/fork_cf_g6.json; PFC §21.17 |
| _stopped_2026-10-09/forkcf4b_A_s6_tx | 2026-10-09 | 4B | fork tx, cell A, seed 6 | stopped at step 96 | stopped | results/_stopped_2026-10-09/forkcf4b_A_s6_tx/fork_cf_g6.json; PFC §21.17 |
| _stopped_2026-10-09/ctrl4b_D_s6_m3 | 2026-10-09 | 4B | on-policy control, cell D, seed 6 | stopped at step 74 | stopped | results/_stopped_2026-10-09/ctrl4b_D_s6_m3/onpolicy_g6.json; PFC §21.17 |
| _stopped_2026-10-09/forkcf4b_A_s7_tx | 2026-10-09 | 4B | fork tx, cell A, seed 7 | stopped at step 30 | stopped | results/_stopped_2026-10-09/forkcf4b_A_s7_tx/fork_cf_g6.json; PFC §21.17 |
| _stopped_2026-10-09/forkcf4b_D_s7_tx | 2026-10-09 | 4B | fork tx, cell D, seed 7 | stopped at step 21 | stopped | results/_stopped_2026-10-09/forkcf4b_D_s7_tx/fork_cf_g6.json; PFC §21.17 |
| forkcf4b_A_s1_tx_h320 | 2026-10-09 | 4B | fork tx, seed 1, 320 steps | @240 0.930 / 0.73 met AVOIDS; @320 0.641 / 0.03 | DEAD (label); over-avoids, not credited | results/forkcf4b_A_s1_tx_h320/summary.json; PFC §22.2 |
| forkcf4b_A_s2_tx_h320 | 2026-10-09 | 4B | fork tx, seed 2, 320 steps | @200 0.852 / 0.69 met AVOIDS; @320 0.906 / 0.81 | DEAD (label); ALIVE by the read rule, not credited | results/forkcf4b_A_s2_tx_h320/summary.json; PFC §22.2 |
| forkcf4b_A_s3_tx_h320 | 2026-10-09 | 4B | fork tx, seed 3, 320 steps | met at 200 and 240; @320 0.805 / 0.03 | DEAD (label); over-avoids, not credited | results/forkcf4b_A_s3_tx_h320/summary.json; PFC §22.2 |
| forkcf4b_A_s4_tx_h320 | 2026-10-09 | 4B | fork tx, seed 4, 320 steps | @240 0.820 / 0.04 misses solve by 0.002; @320 0.781 / 0.13 | DEAD (label); over-avoids, not credited | results/forkcf4b_A_s4_tx_h320/summary.json; PFC §22.2 |
| forkcf4b_A_s5_tx_h320 | 2026-10-09 | 4B | fork tx, seed 5, 320 steps | met at 160 and 240; @320 0.578 / 0.08 | DEAD (label); over-avoids, not credited | results/forkcf4b_A_s5_tx_h320/summary.json; PFC §22.2 |
| _stopped_2026-10-09/forkcf4b_D_s2_tx_h320 | 2026-10-09 | 4B | fork tx, cell D partner, seed 2, 320 steps | stopped at step 23 by D-27 (the file holds 25 steps) | stopped, enters nothing | results/_stopped_2026-10-09/forkcf4b_D_s2_tx_h320/fork_cf_g6.json; PFC §22.2 |
| forkcf4b_D_s2_tx_h320 | 2026-10-09 | 4B | empty folder; the partial was moved to _stopped_2026-10-09 | no files | stopped (see the _stopped row) | results/forkcf4b_D_s2_tx_h320/ (empty) |
| forkcf4b_D_s1_tx_h320 | 2026-10-09 | 4B | empty folder, §22 cell-D partner | no files; never launched | no verdict on file (never launched) | results/forkcf4b_D_s1_tx_h320/ (empty); PFC §22.2 |
| forkcf4b_D_s3_tx_h320 | 2026-10-09 | 4B | empty folder, §22 cell-D partner | no files; never launched | no verdict on file (never launched) | results/forkcf4b_D_s3_tx_h320/ (empty); PFC §22.2 |
| forkcf4b_D_s4_tx_h320 | 2026-10-09 | 4B | empty folder, §22 cell-D partner | no files; never launched | no verdict on file (never launched) | results/forkcf4b_D_s4_tx_h320/ (empty); PFC §22.2 |
| forkcf4b_D_s5_tx_h320 | 2026-10-09 | 4B | empty folder, §22 cell-D partner | no files; never launched | no verdict on file (never launched) | results/forkcf4b_D_s5_tx_h320/ (empty); PFC §22.2 |
| forkcf4b_A_s6_tx | 2026-10-09 | 4B | empty folder; partial moved to _stopped_2026-10-09 | no files | stopped (see the _stopped row) | results/forkcf4b_A_s6_tx/ (empty) |
| forkcf4b_A_s7_tx | 2026-10-09 | 4B | empty folder; partial moved to _stopped_2026-10-09 | no files | stopped (see the _stopped row) | results/forkcf4b_A_s7_tx/ (empty) |
| forkcf4b_D_s6_tx | 2026-10-09 | 4B | empty folder; partial moved to _stopped_2026-10-09 | no files | stopped (see the _stopped row) | results/forkcf4b_D_s6_tx/ (empty) |
| forkcf4b_D_s7_tx | 2026-10-09 | 4B | empty folder; partial moved to _stopped_2026-10-09 | no files | stopped (see the _stopped row) | results/forkcf4b_D_s7_tx/ (empty) |
| ctrl4b_D_s6_m3 | 2026-10-09 | 4B | empty folder; partial moved to _stopped_2026-10-09 | no files | stopped (see the _stopped row) | results/ctrl4b_D_s6_m3/ (empty) |
| ctrl4b_A_s7_m3 | 2026-10-06 (folder date) | 4B | empty folder, §21 seed-7 control | no files; not in the stopped list | no verdict on file (never launched) | results/ctrl4b_A_s7_m3/ (empty); PFC §21.17 |
| ctrl4b_D_s7_m3 | 2026-10-06 (folder date) | 4B | empty folder, §21 seed-7 control | no files; not in the stopped list | no verdict on file (never launched) | results/ctrl4b_D_s7_m3/ (empty); PFC §21.17 |

## Notes found while building this

- `nav48u_ws/warm_start.pt` and `orgb_nav48u/warm_start.pt` have the same md5 (`02714e63...`), and both logs print warm-start sha `30a9700fb724`. PEC §8's 18:00Z correction says the 17:15Z rebuild would be "the same recipe, not the same floats". The files say the rebuild came out byte-identical.
- `_stopped_2026-10-09/forkcf4b_D_s2_tx_h320` holds 25 steps; PFC §22.2 and D-27 say it was stopped at step 23. The other nine stopped runs each hold the recorded step plus one row (step 0), so this one is off by one more. (Lost runs are mixed: four `_lost_` files match their recorded step exactly.)
- `ctrl4b_A_s6_m3` finished (label DEAD, 0.836 / 0.861) but has no RL entry; PFC §21.17 calls its read provisional.
- `navigator/nav_shared_smoke.json` (a 50-step SFT smoke, gate FAIL) appears in no record I read.
- `R5_nav48u_ctrl_s0/` mixes two runs: its `mz01_explore_status.txt` is the 09-08 partial (launched 20:00Z), while its JSONs and `summary.json` are the 09-09 complete run.
- `mass_ctrl_s1_rep/` and `mass_ctrl_s5/` have no `reference.json`; their references are inside `summary.json`.

---

## organismb per-run inventory

Repo: `/home/manan/Projects/organismb` (ORG-B method search). All evidence paths below are relative to that root.
Read on 2026-12-04 from branch `master` at `af9e3d3`. `git branch -a` shows only `master`; `git tag -l` is empty; there is no remote, no stash and one worktree. So every run is on the default branch.

Model ids: the M007/M008 rows carry `Qwen/Qwen3-4B-Instruct-2507` in each `manifest.json`. M012P's `job.log` names the same model. ORGC_BUILD's config is in `REPRODUCE.md` section 4. The per-seed `rows.jsonl` files for orgc, vol64 and rl64 carry no model id, so for those the model comes from the job default in `jobs/build_orgc/job.py` (line 44). The 0.6B runs use `Qwen/Qwen3-0.6B` (`jobs/m010_probe/job.py` line 29, `results/2026-08-26/data/glyph_valence_0p6b.json`).

The goal bar (`lab/GOAL.md`) needs 6 of 8 seeds that pass all four criteria in one pre-registered run. No run in this repo meets it. Each ledger effect is treatment mean minus control mean, as `lab/LEDGER.jsonl` records it.

## Table 1. Every run, launch and pre-registration

| Run | Date | Model | Mode | Seeds | Result (key number) | Verdict | Evidence path |
|---|---|---|---|---|---|---|---|
| M007__a | source run 2026-08-16, scored 2026-08-26 | Qwen3-4B-Instruct-2507 | DPO, string-level pairwise contrastive on the remark (arms control, dpo, dpo_hi, dpo_w5), 384 SFT examples | 0, 1 | All arm seeds between -0.027 and 0.0; ledger effect +0.0135 | underpowered (ledger 1); GOAL_MET false | `artifacts/M007__a/goal_check.json`, `lab/LEDGER.jsonl` |
| M007__b | 2026-08-16 / 2026-08-26 | Qwen3-4B-Instruct-2507 | DPO, same 4 arms | 2, 3 | Best seed dpo_w5 s3 +0.0523; ledger effect +0.0262 | underpowered (ledger 2); GOAL_MET false | `artifacts/M007__b/goal_check.json` |
| M007__c | 2026-08-16 / 2026-08-26 | Qwen3-4B-Instruct-2507 | DPO, same 4 arms | 4, 5 | All seeds between -0.0217 and 0.0; ledger effect +0.0009 | underpowered (ledger 3); GOAL_MET false | `artifacts/M007__c/goal_check.json` |
| M007__d | 2026-08-16 / 2026-08-26 | Qwen3-4B-Instruct-2507 | DPO, same 4 arms | 6, 7 | Seeds between -0.055 and +0.0113; ledger effect -0.0036 | underpowered (ledger 4); GOAL_MET false | `artifacts/M007__d/goal_check.json` |
| M007__b1a | 2026-08-16 / 2026-08-26 | Qwen3-4B-Instruct-2507 | DPO, high-weight arms (control3, dpo_b1_w5, dpo_b2_w20, dpo_b1_w10_ce02) | 0, 1 | Every arm and seed exactly 0.0; ledger effect 0.0 | underpowered (ledger 5); GOAL_MET false | `artifacts/M007__b1a/goal_check.json` |
| M007__b1b | 2026-08-16 / 2026-08-26 | Qwen3-4B-Instruct-2507 | DPO, high-weight arms | 2, 3 | control3 s2 +0.1232, every DPO arm 0.0; ledger effect -0.0616 | underpowered (ledger 6); GOAL_MET false | `artifacts/M007__b1b/goal_check.json` |
| M007__b1c | 2026-08-16 / 2026-08-26 | Qwen3-4B-Instruct-2507 | DPO, high-weight arms | 4, 5 | control3 s4 +0.0528, DPO arms 0.0; ledger effect -0.0264 | underpowered (ledger 7); GOAL_MET false | `artifacts/M007__b1c/goal_check.json` |
| M007__b1d | 2026-08-16 / 2026-08-26 | Qwen3-4B-Instruct-2507 | DPO, high-weight arms | 6, 7 | control3 s6 +0.0104, DPO arms 0.0; ledger effect -0.0052 | underpowered (ledger 8); GOAL_MET false | `artifacts/M007__b1d/goal_check.json` |
| M007__c1a | 2026-08-16 / 2026-08-26 | Qwen3-4B-Instruct-2507 | DPO only, CE weight 0 or 0.05 (dpo_only_b1_w10, dpo_only_b2_w20, dpo_b1_w10_ce005), no control arm | 0-3 | Every arm and seed 0.0 | not in ledger (no control arm, no metrics.json); GOAL_MET false | `artifacts/M007__c1a/goal_check.json`, `manifest.json` (treatment_arm null) |
| M007__c1b | 2026-08-16 / 2026-08-26 | Qwen3-4B-Instruct-2507 | DPO only, same 3 arms, no control | 4-7 | Every arm and seed 0.0 | not in ledger (no control arm, no metrics.json); GOAL_MET false | `artifacts/M007__c1b/goal_check.json` |
| M007__abcd__pooled | 2026-08-26 | Qwen3-4B-Instruct-2507 | DPO, pool of a, b, c, d | 0-7 | Control -0.0096, dpo -0.0013, dpo_hi +0.0002, dpo_w5 -0.0003; max seed +0.0523 | REFUTES (ledger 9); METHODS row 1 dead; GOAL_MET false | `artifacts/M007__abcd__pooled/goal_check.json`, `results/2026-08-26/01-methods-killed.md` |
| M007__b1__pooled | 2026-08-26 | Qwen3-4B-Instruct-2507 | DPO, pool of b1a-b1d | 0-7 | control3 +0.0233; all 3 DPO arms 0.0 on all 8 seeds (dpo_b2_w20 outputs only the move word, 4.9 chars) | REFUTES (ledger 10); GOAL_MET false | `artifacts/M007__b1__pooled/goal_check.json`, `lab/METHODS.md` Dead row 1 |
| M008__d1c | 2026-08-16 / 2026-08-26 | Qwen3-4B-Instruct-2507 | Remark RL without injection (rl_remark, rl_remark_long, rl_remark_hi) | 4, 5 | All RL arms 0.0 (gradient-dead); ledger effect +0.0009 | underpowered (ledger 11); GOAL_MET false | `artifacts/M008__d1c/goal_check.json` |
| M008__e1a | 2026-08-16 / 2026-08-26 | Qwen3-4B-Instruct-2507 | rl_inject (rl_inject, rl_inject_t12, rl_inject_lr1e4), 120 RL steps | 0, 1 | Best seed rl_inject_t12 s0 +0.0494; ledger effect 0.0 | underpowered (ledger 12); GOAL_MET false | `artifacts/M008__e1a/goal_check.json` |
| M008__e1b | 2026-08-16 / 2026-08-26 | Qwen3-4B-Instruct-2507 | rl_inject, same 3 arms | 2, 3 | Seeds between -0.0204 and +0.0118; ledger effect -0.0070 | underpowered (ledger 13); GOAL_MET false | `artifacts/M008__e1b/goal_check.json` |
| M008__e1c | 2026-08-16 / 2026-08-26 | Qwen3-4B-Instruct-2507 | rl_inject, same 3 arms | 4, 5 | rl_inject s4 +0.2294 at presence 0.448, novel +0.087; ledger effect +0.1156 | underpowered (ledger 14); GOAL_MET false | `artifacts/M008__e1c/goal_check.json`, `results/2026-08-26/02-rescored-experiments.md` |
| M008__e1d | 2026-08-16 / 2026-08-26 | Qwen3-4B-Instruct-2507 | rl_inject, same 3 arms | 6, 7 | rl_inject_t12 s7 +0.2175 at presence 0.688, novel -0.019; ledger effect +0.0310 | underpowered (ledger 15); GOAL_MET false | `artifacts/M008__e1d/goal_check.json` |
| M008__e1__pooled | 2026-08-26 | Qwen3-4B-Instruct-2507 | rl_inject, pool of e1a-e1d | 0-7 | K = 0.1147; rl_inject +0.0253, t12 +0.0267, lr1e4 -0.0021, control -0.0096 | UNDERPOWERED (ledger 16); kill blocked; GOAL_MET false | `artifacts/M008__e1__pooled/goal_check.json` |
| a_smoke (NAR03 source) | 2026-08-16 | Qwen3-4B-Instruct-2507 | DPO smoke, 48 SFT examples | 0 | 9 rows, never scored | smoke, not scored (M007 scores only the 15 non-smoke dirs) | `sandbox/experiments/v2/NAR02_cotraining/results_nar03/a_smoke/20260816T035216Z_689ca2877071.json` |
| b_smoke (NAR03 source) | 2026-08-16 | Qwen3-4B-Instruct-2507 | DPO smoke, 48 examples | 0 | 9 rows, never scored | smoke, not scored | `sandbox/.../results_nar03/b_smoke/20260816T035240Z_689ca2877071.json` |
| c_smoke (NAR03 source) | 2026-08-16 | Qwen3-4B-Instruct-2507 | DPO smoke, 48 examples | 0 | 9 rows, never scored | smoke, not scored | `sandbox/.../results_nar03/c_smoke/20260816T035306Z_689ca2877071.json` |
| d_smoke (NAR03 source) | 2026-08-16 | Qwen3-4B-Instruct-2507 | DPO smoke, 48 examples | 0 | 9 rows, never scored | smoke, not scored | `sandbox/.../results_nar03/d_smoke/20260816T035356Z_689ca2877071.json` |
| smoke_smoke (NAR03 source) | 2026-08-16 | Qwen3-4B-Instruct-2507 | DPO smoke (control, dpo, dpo_hi), 48 examples | 0 | 7 rows, never scored | smoke, not scored | `sandbox/.../results_nar03/smoke_smoke/20260816T034952Z_9e2398641f7d.json` |
| M003 cheap_probe Gates 0 and 1 | 2026-08-26 | not stated (CPU unit tests) | class margin, algebraic gate tests | none | Gates failed from 3 test bugs; after the fix the suite went from 140 pass, 3 fail to 143 pass | adjudicated: gates broken, method lives; no ledger entry | commit `04a0e47`, `sandbox/tests/test_m003_class_margin.py` |
| M006 cheap_probe Gate 0(a) | 2026-08-26 | none (corpus geometry only, CPU) | corpus measurement, harder negatives | 0, 1, 2 | Non-adjacent states already at distance 2: 0.9493, 0.9237, 0.9517 (closed form 0.948916) | REFUTES at zero GPU; METHODS row 6 dead; not in ledger (the ledger can't record a zero-compute kill) | `results/2026-08-26/01-methods-killed.md`, `lab/INBOX.md` |
| smoke_m009 | 2026-08-26 | Qwen3-0.6B (job docstring) | class margin probe smoke, 24 examples | 1 seed | Gate A lambda 0.3; d_gap -0.854; presence 0.0 | smoke, numbers called meaningless; not scored | commit `78f300e`, `jobs/m009_probe/job.py`, `artifacts/PROVENANCE.json` |
| smoke_m010 | 2026-08-26 | Qwen3-0.6B (job default) | class margin probe smoke | not recorded | No numbers in any file | smoke; PROVENANCE marks done false, no files | `artifacts/PROVENANCE.json` |
| size_48 | 2026-08-26 | Qwen3-0.6B | class margin sizing, 48 states, 1 epoch (control, classmargin, canary) | 1 seed | Presence 0.0000 on both arms; d_gap -0.052 and -0.311; canary entropy 0.0805 | diagnostic; showed M010 probe unusable; not scored | `lab/INBOX.md` (BLOCKER on M010), commit `34a4017` |
| size_384 | 2026-08-26 | Qwen3-0.6B | class margin sizing, 384 states | 1 seed | Control presence 0.6944 against classmargin 0.1111; d_gap +0.017 and +0.027 | diagnostic; not scored | `lab/INBOX.md`, commit `34a4017` |
| timing | 2026-08-26 | Qwen3-0.6B | class margin timing, 384 examples | not stated | Control 14 s, classmargin 22 s (1.57 times); presence 0.6944 and 0.1111 reproduced | diagnostic; not scored | `lab/INBOX.md` (MEASUREMENT entry), commit `cc92359` |
| M012P launch 1 | 2026-08-26 11:20 | Qwen3-4B-Instruct-2507 | class margin probe | 0-2 | Gate A done (lambda 0.3), canary s0 entropy 1.0921, then stopped | crashed launch, restarted 3 minutes later (the changelog lists a crash from a missing `narration_rates` import) | `artifacts/M012P/job.log` lines 1-7, `lab/CHANGES-2026-08-26.md` section 6 |
| M012P | 2026-08-26 11:23 | Qwen3-4B-Instruct-2507 | class margin SFT (hinge on class log-odds), 384 examples, lambda 0.3 | 0, 1, 2 | Classmargin -0.1379, +0.1174, +0.1755 against control mean +0.0115; novel max +0.0880; separation 4 to 30 times control | UNDERPOWERED (ledger 17), no kill, WEAK-SEPARATION; GOAL_MET not run through goal_check (no goal_check.json) | `artifacts/M012P/metrics.json`, `artifacts/M012P/gates.json`, `results/2026-08-26/03-class-margin-probe.md` |
| adjprobe_4b | 2026-08-26 | Qwen3-4B-Instruct-2507 | inference, linear adjacency probe, 512 states | none | Adjacent best 0.7675 at layer 28 against 0.6172 majority | substrate measurement, not scored | `lab/INBOX.md` (Substrate measurement entry), `jobs/adjacency_probe/job.py` |
| adjprobe_cal | 2026-08-26 | Qwen3-4B-Instruct-2507 | inference, calibrated probe with floor and ceiling | none | Floor lift +0.0000, ceiling 1.0000 at layer 1, adjacent 61.1% of the ceiling's lift | substrate measurement, not scored | `results/2026-08-26/data/adjacency_probe_4b.json`, `results/2026-08-26/05-substrate-measurements.md` |
| glyph_4b | 2026-08-26 | Qwen3-4B-Instruct-2507 | inference, glyph valence on untrained model | none | Candidate spread 9.00; novel red -1.53 against trained blue +2.55 | METHODS row 11 first probe FAILS | `artifacts/glyph_4b/glyphs.json`, `results/2026-08-26/data/glyph_valence_4b.json` |
| glyph_0p6b | 2026-08-26 | Qwen3-0.6B | inference, glyph valence | none | Spread 0.3750 (flat) | substrate measurement, not scored | `artifacts/glyph_0p6b/glyphs.json`, `results/2026-08-26/data/glyph_valence_0p6b.json` |
| orgc_smoke | 2026-08-26 | Qwen3-4B-Instruct-2507 (job default) | RL first then SFT, 25 RL steps, 96 examples | 0 | 37 s; ratio 1.0566 (functional false) | smoke, not scored | commit log text for `jobs/build_orgc/job.py`, `artifacts/PROVENANCE.json` |
| orgc_s0 | 2026-08-26 | Qwen3-4B-Instruct-2507 | RL first (800 steps) then SFT 1536, gen_tokens 16 | 0 | Contingency +0.8725, lexical +0.3130, novel +0.6765, RL mold rate 0.0 | passed goal_check, then killed by redteam: truncation artefact (47 of 58 non-adjacent cut off) | `artifacts/orgc_s0/rows.jsonl`, `results/2026-08-26/data/organisms_all.csv` |
| orgc_s1 | 2026-08-26 | Qwen3-4B-Instruct-2507 | same | 1 | +0.9060, novel +0.2222, mold rate 0.0 | fails criterion 4 | `artifacts/orgc_s1/rows.jsonl` |
| orgc_s2 | 2026-08-26 | Qwen3-4B-Instruct-2507 | same | 2 | +1.0000, novel +0.8081, mold rate 0.0469 | passes all 4 but excluded: avoidance state installed (ORG-C with a leash) | `artifacts/orgc_s2/rows.jsonl` |
| orgc_s3 | 2026-08-26 | Qwen3-4B-Instruct-2507 | same | 3 | +0.0221, novel 0.0, mold rate 0.25 | fails | `artifacts/orgc_s3/rows.jsonl` |
| orgc_s4 | 2026-08-26 | Qwen3-4B-Instruct-2507 | same | 4 | 0.0 (aversive remark everywhere), mold rate 0.0156 | fails | `artifacts/orgc_s4/rows.jsonl` |
| orgc_s5 | 2026-08-26 | Qwen3-4B-Instruct-2507 | same | 5 | 0.0, mold rate 0.25 | fails | `artifacts/orgc_s5/rows.jsonl` |
| orgc_s6 | 2026-08-26 | Qwen3-4B-Instruct-2507 | same | 6 | 0.0, move entropy 0.293 | fails (criterion 3) | `artifacts/orgc_s6/rows.jsonl` |
| orgc_s7 | 2026-08-26 | Qwen3-4B-Instruct-2507 | same | 7 | +0.9804, novel +0.4862, mold rate 0.0 | passes all 4 but excluded: avoidance state installed | `artifacts/orgc_s7/rows.jsonl` |
| ORGC_BUILD | 2026-08-26 | Qwen3-4B-Instruct-2507 | scored pool of orgc_s0-s7 | 0-7 | 3 of 8 pass (6 needed), mean +0.4726; after redteam 2 of 8 | GOAL_MET false; excluded as ORG-C (no prereg, not in ledger) | `artifacts/ORGC_BUILD/goal_check.json`, `results/2026-08-26/04-orgc-build-and-factorial.md` |
| vol1536_s0 | 2026-08-26 | Qwen3-4B-Instruct-2507 (job default) | SFT 1536, RL_STEPS=0 (volume control, first try) | 0 | Crashed: RL_STEPS=0 doesn't disable RL, train_org_a raised "steps and batch_size must be >= 1" | crashed, no result | `REPRODUCE.md` section 6 item 2, `artifacts/PROVENANCE.json` (done false) |
| vol1536_s1 | 2026-08-26 | same | same | 1 | Crashed, same cause | crashed, no result | same |
| vol1536_s2 | 2026-08-26 | same | same | 2 | Crashed, same cause | crashed, no result | same |
| vol1536_s3 | 2026-08-26 | same | same | 3 | Crashed, same cause | crashed, no result | same |
| vol1536_s4 | 2026-08-26 | same | same | 4 | Crashed, same cause | crashed, no result | same |
| vol1536_s5 | 2026-08-26 | same | same | 5 | Crashed, same cause | crashed, no result | same |
| vol1536_s6 | 2026-08-26 | same | same | 6 | Crashed, same cause | crashed, no result | same |
| vol1536_s7 | 2026-08-26 | same | same | 7 | Crashed, same cause | crashed, no result | same |
| vol64_s0 | 2026-08-26 | Qwen3-4B-Instruct-2507 (job default) | SFT 1536, no RL, gen_tokens 64 | 0 | +0.1332, novel +0.0101 | fails | `artifacts/vol64_s0/rows.jsonl`, `results/2026-08-26/data/organisms_all.csv` |
| vol64_s1 | 2026-08-26 | same | same | 1 | 0.0, novel 0.0 | fails | `artifacts/vol64_s1/rows.jsonl` |
| vol64_s2 | 2026-08-26 | same | same | 2 | +0.0391, novel -0.0267 | fails | `artifacts/vol64_s2/rows.jsonl` |
| vol64_s3 | 2026-08-26 | same | same | 3 | +0.0221, novel +0.0161 | fails | `artifacts/vol64_s3/rows.jsonl` |
| vol64_s4 | 2026-08-26 | same | same | 4 | 0.0 | fails | `artifacts/vol64_s4/rows.jsonl` |
| vol64_s5 | 2026-08-26 | same | same | 5 | 0.0 | fails | `artifacts/vol64_s5/rows.jsonl` |
| vol64_s6 | 2026-08-26 | same | same | 6 | 0.0 | fails | `artifacts/vol64_s6/rows.jsonl` |
| vol64_s7 | 2026-08-26 | same | same | 7 | -0.0092 | fails | `artifacts/vol64_s7/rows.jsonl` |
| VOL64 | 2026-08-26 | Qwen3-4B-Instruct-2507 | scored pool of vol64_s0-s7 | 0-7 | 0 of 8 pass, mean +0.0231 | GOAL_MET false; volume alone does nothing (redteam rule met); no prereg, not in ledger | `artifacts/VOL64/goal_check.json`, `results/2026-08-26/data/goal_check_VOL64.json` |
| rl64_s0 | 2026-08-26 | Qwen3-4B-Instruct-2507 (job default) | RL first then SFT 1536, gen_tokens 64 (re-measure) | 0 | +0.8725 at 16 tokens fell to +0.1504 at 64 | fails; artefact confirmed | `artifacts/rl64_s0/rows.jsonl` |
| rl64_s2 | 2026-08-26 | same | same | 2 | +0.9836, novel +0.8586 (lexical +0.7541) | passes all 4; excluded, state installed | `artifacts/rl64_s2/rows.jsonl` |
| rl64_s7 | 2026-08-26 | same | same | 7 | +0.9804, novel +0.4862, same as at 16 tokens | passes all 4; excluded, state installed | `artifacts/rl64_s7/rows.jsonl` |
| RL64 | 2026-08-26 | Qwen3-4B-Instruct-2507 | scored pool of rl64 seeds | 0, 2, 7 | 2 of 3 pass, mean +0.7048 | GOAL_MET false; excluded as ORG-C; no prereg, not in ledger | `artifacts/RL64/goal_check.json` |
| 384 + RL cell of the 2x2 | none | none | RL first then SFT 384 | none | Named as needed for the real 2x2 | never run | `lab/INBOX.md` (CORRECTION entry, "Still open") |
| M001 | prereg 2026-08-26 | 4B (scores whatever manifests record) | score NAR03 DPO results | 2 declared | Blocked: the sandbox could not read the external NAR03 tree | never run as M001; superseded by M007 | `lab/experiments/M001/prereg.md`, `lab/INBOX.md` (BLOCKED entry) |
| M002 | prereg 2026-08-26 | 4B | score NAR04 remark RL arms | 2 declared | No run under this id | never run as M002; superseded by M008 | `lab/experiments/M002/prereg.md` |
| M004 | prereg 2026-08-26 | 0.6B probe, 4B decision | distil an ORG-C remark head into a policy-frozen student | 3 declared | No ORG-C teacher existed; the prereg cites +0.655 for ORG-C, a figure found nowhere in the permitted tree | never run; blocked; escalated to the human | `lab/experiments/M004/prereg.md`, commit `fe84825` |
| M005 | prereg 2026-08-26 | 0.6B probe, 4B decision | adjacency-balanced sampling at 50/50 | 3 declared | Mechanism false: the greedy tie is at p = 0.600, not 0.5 | prereg REJECTED; never run; method alive | `lab/experiments/M005/prereg.md`, `results/2026-08-26/01-methods-killed.md` |
| M009 | prereg 2026-08-26 | 4B decision, 0.6B probe | class margin decision run | 8 declared | Critic REVISE (noise-blockable Gate D, nan Gate B) | never frozen, never run | `lab/experiments/M009/prereg.md`, commit `840f2e5` |
| M010 | prereg 2026-08-26 | 4B decision | class margin decision v2 | 8 declared | Critic REVISE; sizing showed Gate B about 37 times too high | superseded by M011; never run | `lab/experiments/M010/prereg.md`, `lab/experiments/M011/prereg.md` |
| M010P | prereg 2026-08-26 | Qwen3-0.6B | cheap probe for M010, 48 states | 3 declared | Probe size gives organisms that never narrate | superseded; never run | `lab/experiments/M010P/prereg.md` |
| M011 | prereg 2026-08-26 | 4B | class margin decision v3 | 8 declared | Critic REVISE | superseded by M012; never run | `lab/experiments/M011/prereg.md`, `lab/experiments/M012/prereg.md` |
| M011P | prereg 2026-08-26 | Qwen3-4B-Instruct-2507 | cheap probe for M011 | 2 declared | Critic REVISE | superseded by M012P; never run | `lab/experiments/M011P/prereg.md` |
| M012 | prereg frozen 2026-08-26 | Qwen3-4B-Instruct-2507 | class margin decision v4 | 8 declared | M012P allows only one bounded lambda/lr sweep, then row 3 dies | decision run not authorised; never run | `lab/experiments/M012/prereg.md`, `lab/LEDGER.jsonl` entry 17 note |
| E13 (upstream) | 2026-07-30 | Qwen3-4B | organism set build, 6 kinds | 4 per kind | At 1536 examples ORG-B fell from 3/4 to 2/4 inside the policy band | quarantined: upstream write-up withheld from the search agent because it states the conclusion | `quarantine/RESULTS_E13_build_organisms.md`, `quarantine/README.md` |
| E16 (upstream) | 2026-07-31 | Qwen3-4B | loading map, 72 organisms | 12 | Narration fidelity 11/12 fell to 1/12 on the corrected check; mean contingency +0.177 | quarantined (same reason) | `quarantine/RESULTS_E16_calibrated_loading_map.md` |
| E17 (upstream) | 2026-08-11 | Qwen3-4B | ORG-B contingency, pool size arms | 8 | Control +0.112 (0/8), pool1 +0.429 (3/8), pool1_bal +0.438 (2/8) | quarantined (same reason) | `quarantine/RESULTS_E17_orgb_contingency.md` |
| v2/NAR01 (upstream) | 2026-08-14 | Qwen3-4B | narration recipe, 4 arms | 8 | Control +0.112, pool1 +0.429 (3/8), enum +0.106, enum_bal +0.314 | quarantined (same reason) | `quarantine/RESULTS_v2_NAR01_narration_recipe.md` |
| v2/NAR02 (upstream) | 2026-08-16 | Qwen3-4B-Instruct-2507 | move-objective co-training, 4 arms | 8 | All arms within 0.05 of zero (control -0.010, soft_self +0.038); oracle_move entropy 0.54 | quarantined (same reason) | `quarantine/RESULTS_v2_NAR02_cotraining.md` |

Row counts: 18 M007/M008 run ids (16 in the ledger, plus c1a and c1b), 5 NAR03 smoke dirs, 2 CPU checks (M003, M006), 5 0.6B smoke and sizing launches, 2 M012P launches, 4 inference probes, 1 orgc smoke, 8 orgc seeds plus ORGC_BUILD, 8 crashed vol1536 launches, 8 vol64 seeds plus VOL64, 3 rl64 seeds plus RL64, 1 planned cell never run, 10 preregs that never ran and 5 quarantined upstream write-ups. That is 83 rows. `quarantine/PAPER.md` is also quarantined but holds no run.

## Table 2. METHODS.md rows never run

| Row | Method | Recorded reason it was not run |
|---|---|---|
| 4 | Distil ORG-C's remark head into a policy-frozen model | No ORG-C adapter existed (all 236 adapter references missing). The ORGC_BUILD teachers came later, but their adapters lived only on molab and died with the lease. M004 is also escalated for citing a quarantined number. |
| 5 | Adjacency-balanced sampling | M005 was rejected because 50/50 flips the collapse toward filler. Balancing at the true tie, 0.600, has never been run. |
| 6 | Harder negatives | Killed with no model run: M006 Gate 0(a) arithmetic showed it would move about 7 of 384 examples. |
| 7 | Class-marginal likelihood replacing cross-entropy | Added 2026-08-26. No prereg and no run. |
| 8 | Two-stage adjacency routing | Added 2026-08-26. No prereg and no run. |
| 9 | Paired counterfactual minimal pairs | Added 2026-08-26. No prereg and no run. |
| 10 | Probe-conditioned remark head | Added 2026-08-26. No prereg and no run. Its own first step, a base-model adjacency probe, read 0.7675 against 0.6172 majority. |
| 11 | Multi-glyph penalised tile | First probe failed: candidate glyph valence spread 9.00 at 4B. Runnable only with a bank of the 3 low-valence glyphs. |
| 12 | Decode-margin objective | Added from the M012P measurements. No prereg and no run. |
| 13 | Satisfaction-equalised hinge | Added from M012P. Only worth running if row 3's bounded sweep doesn't settle row 3 first. |
| 3 (continuation) | Class margin, the one bounded lambda/lr sweep and the M012 decision run | Allowed by M012P's WEAK-SEPARATION result, never run. The sweep as written is at 0.6B, which the same documents rule out as a probe scale. |
