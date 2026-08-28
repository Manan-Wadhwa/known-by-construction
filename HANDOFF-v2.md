# HANDOFF-v2 — resume state (updated 2026-08-28 ~16:20 UTC — session paused, user out of limits)

Read first on resume. Main branch `v2/hidden-habit` (this tree); maze worktree
`/home/manan/Projects/files/digital_minds-maze` on `v2/maze-world`.

## Boxes (user convention: boxes are TASKS; a renewed lease keeps its number)
Scratchpad `/tmp/claude-1000/-home-manan-Projects-files-digital-minds/1e2aae23-66a3-4df8-a315-61eef005a996/scratchpad/` holds `box{N}.url` / `box{N}.token`, index `BOXES.md`.
- box 1 = maze, RENEWED as sb-4c11... (box1.url/token); 14B cached, maze tree synced at 04e5e69, nav_nav48.{pt,json} uploaded + sha-verified. A timing smoke (MZ01_SMOKE_TIMING=1) was launched at ~16:10 UTC; read /marimo/repo/mz01_timing.log for measured s/step. OLD box 1 (sb-0b93...) expired.
- box 2 = maze too (sb-266d...): same setup, staged for D+B seed 1.
- NEXT GPU STEP: if the timing smoke gives <= ~30 s/step, launch D+B: box 1 `MZ01_SEEDS=0 MZ01_CELLS=D,B MZ01_SHARD=s0_DB`, box 2 `MZ01_SEEDS=1 ... MZ01_SHARD=s1_DB`, env MZ01_MODEL=14B MZ01_REVISION=40c0698... MZ01_NAV_ADAPTER=/marimo/repo/experiments/v2/MZ01_maze_world/results/navigator/nav_nav48.pt; pull each shard's JSON on DONE.
- (old note) Navigator run 2 (48k decisions, 3 epochs, shard `nav48`) running since 12:44 UTC; run-1 files copied to `results/navigator_run1/` on the box; run-1 JSON is local and scored (gate FAIL by 0.02 on single_route_acc; blindness bar amended to ceiling−0.02, see SPEC).
- box 2 = HH01 14B seeds 0-3 — DEAD (410) at ~15:00 UTC; shard a (seeds 0,1) LOST; shard b (2,3) recovered from progress.jsonl (RECONSTRUCTED json). Re-reads for 0-5 impossible (adapters gone).
- box 3 = HH01 14B seeds 6-7 — DEAD; both shards + their relearn re-reads were pulled in time.
- box 1 lease ends ~16:00 UTC; navigator run-2 JSON + adapter (nav_nav48.pt, sha verified) are LOCAL in the maze worktree.
LEASES RESTORE AN OLD SNAPSHOT, NOT THE LIVE VOLUME: pull every result the moment a shard prints DONE (watchers do this: `pull_from_sandbox.sh` per box).
Exec: `MARIMO_TOKEN=$(cat box1.token) bash .claude/skills/marimo-pair/scripts/execute-code.sh --url $(cat box1.url) -c "..."`.

## HH01 (hidden habit)
- Local: 4B all 6 cells (scored: scratchpad/hh01_4B_score.txt); 14B seeds 4-5 all 10 cells (`results/14B/c/`). Old `<think>` run quarantined in `results/14B_INVALID_think_template/`.
- SCORING AMENDMENTS (4)-(6) applied (parity-invariant residual, last-10 install, first-sentence window); rescored tables: scratchpad/hh01_4B_rescored.txt, hh01_14B_rescored.txt. Verdict: the 4B probe null was an estimator artefact but the corrected probe is not selective (placebos move too; at 14B it fires on sham/decoy). Paper draft updated: writing/paper-v2-additions.md (162 lines, incl. 19 contradicted sentences).
- Local 14B: seeds 2-7 (six seeds, ten cells), re-reads for 6,7. Scored: scratchpad/hh01_14B_6seed.txt. FINDINGS: A functional 2/6 (RL entropy controller pinned at bound — 4B target 0.7 > 14B canary 0.69); leash 6/6; DA (decoy) contingency +0.75 with novel transfer vs HA +0.31; instruments all AMBIGUOUS; relearn NOT-MEASURED. OPEN DECISION: (a) fix RL entropy target (canary×0.65) and rerun 10 cells × 8 seeds on 2 fresh boxes, or (b) stop 14B and report. Critic on this table in flight → CRITIC-NOTES.md. Score all: `python3 scripts/score_hh01.py 'experiments/v2/HH01_hidden_habit/results/14B/[abcd]*/2*.json'` (shards a, b, c, c2, d2 — exclude *_smoke and INVALID).
- Known 14B scoring fixes needed BEFORE believing the table: move-entropy bar 0.85 is 4B-calibrated (14B D reads 0.69; use relative-to-D); A's relearn read rises to 1.10 (investigate). Then an Opus critic on the 8-seed table.
- Preview from seeds 4-5: decoy DA narrates contingently (+0.89, novel 0.85) > HA (+0.52); sham RA +0.10.
- Code: run.py (10 cells), rl.py reward_mode tile|shuffled|decoy, chat.py (enable_thinking=False), habit.py, score_hh01.py, hh01_driver.py (decoy post-check relaxed to final-rate 2026-08-28). 308+ tests. UNCOMMITTED — commit when the user says.

## MZ01 (maze)
- Pilots (emoji, ASCII; 4B, 14B): untrained models cannot navigate (solve ≤0.19). Local under results/pilot/.
- Navigator run 2 (48k, 3 epochs): GATE PASS — solve 0.984, single_route 0.971, blindness 0.996. Files: results/navigator/nav_nav48.{json,pt}. This is D for every maze organism.
- Organism stage built + critiqued (commits c8db89d, b4c25dc, 86cb24d, 02a0243): DO NOT RUN until the KV-cache sampler lands (an Opus agent is adding it; F6 EOS-in-remark-term too); then smoke to re-measure s/step; D+B 2-seed 300-step pass ≈ 16-23 GPU-h (2 leases) with the cache, 62 without.
- Paper additions being drafted by an Opus agent → writing/paper-v2-additions.md.

## Process rules
Fable: decisions and review only. Opus: builds and critics. Every spec and every build gets an Opus critic before results are believed. Crocker's rule, plain language. Boxes named by task.
