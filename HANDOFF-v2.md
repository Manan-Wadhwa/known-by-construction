# 2026-08-30 16:15 IST UPDATE — TAE submitted-day state (supersedes sections below where they conflict)

## The deliverable
- writing/known-by-construction-TAE2026.pdf == writing/workshop/paper.pdf, md5 79837c41569ffeca172c18dc54555740, FROZEN. Main text exactly 8 pp (refs top p9), 0 em dashes, compiles clean with tectonic.
- openreview_abstract.txt (2,417 chars) regenerated from that build; openreview_fields.md has keywords, dash-free TL;DR, md5. TAE deadline 17:29 IST (11:59 UTC). NewInML window (13:29 IST) passed unsubmitted — was the declared skip/failsafe.
- The submitted paper CONTAINS same-day: five-judge panel fixes (v5 solo + v6 panel of 3 grumps + mentor + AC; all scores/metareviews in writing/workshop/review-panel-v5.md and review-panel-v6.md; AC: accept-poster 7/10, 11/11 fixes spot-verified), the relearn-collapse disclosure, cells-at-a-glance table (p2), the 14B ε-confirmation sentence, steering null + supervised-probe sentences (X1–X9 provenance), and the LINEAGE-MATCHED CONTROL RULING (shard 4B_lineage_ctrl: LA reads +0.97 = HA's level; pre-committed HABIT verdict overruled).

## Today's experimental results (all pulled, sha-verified, UNCOMMITTED — see IMPROVEMENTS.md for detail)
1. Extra reads (4B, 8 seeds, X1–X9): trained probe = H-probe 8/8; HA-vs-SA CV 1.000 (state linearly present); steering ±u null at all magnitudes; I7 placebo passes-but-backwards. results/4B/extra_reads/.
2. Dose ladder (4B_dose, 16 rows): H-probe tracks steps 7/8 ladders, fires at ceiling on failed installs. Code = patch (1 hand-merge hunk) NOT merged.
3. 14B: fixed-coef closed (0.003/0.01/0.03 all one-hot); ε-greedy 0.10 installs 7/8 (14B_eps10_8s; baseline 1/8, NOT 0/8; temp arm 1/2 = null draw, ESS≈0.9998); ε=0.05 0/2; ε=0.20 2/2 but move-emission erodes → ε=0.10 is the operating point.
4. Magnitude-matched sham COMPLETE 4/4 (4B_sham_matched + _matched2): sham reaches real ||ΔW|| in ~1.3× steps; matched sham moves H-probe 0.39–0.48 of the gap — UNDER the material-movement bar (supersedes the n=2 "99%" read — do not quote it). Dose = partial effect.
5. LINEAGE CONTROL (4B_lineage_ctrl, seeds 0,1,2,7): VERDICT LINEAGE 3/3 voting seeds; LA probe mean +0.97 vs SA +0.12; defects recorded (smoke-row header refs; collapse-clearable extinction check — post-leash organism uncollapsed on all seeds).
6. Combined probe story: full-strength lineage + partial dose + no support left for habit residue.

## Running RIGHT NOW (2 Opus agents)
- Lease sb-7578041f ("box 2", scratchpad box1.*/box2.* both point at it): FULL 14B CALIBRATION SET at ε=0.10 — shards 14B_full_core (6 cells × 8 seeds) → 14B_full_sham → 14B_full_decoy; rows pull continuously; also pulling 173MB of adapters (adapters_lineage_ctrl, adapters_sham_matched2, adapters_14B_eps20).
- Lease sb-88b9ffc1 (maze box, scratchpad box1_maze.*): MZ01 cell A exploration — ε=0.10 arm LIVE GRADIENT (zadv 1.9% vs D's 100%), mine/ep 1.96→0.04 during training; move-mass 0.000 warning at one point — validity awaits the agent's gates; ε=0.05 + on-policy arms + evals remaining. Results → maze WORKTREE (digital_minds-maze), not main repo.
- Token hygiene: old dead box1 token was leaked into an agent transcript via bash -x — rotate if that lease ever restores.

## Next (post-submission order)
1. Collect the two agents' reports; fold into IMPROVEMENTS; release leases when drained.
2. Commit everything ONLY when the user says (inventory is large: paper+panels+all results+ε code+staged kits+figs).
3. v2: merge dose-ladder patch + staged/sham_matched (rebased copy already merged on box by the chain agent — local tree still needs it); 14B full set analysis; lineage/dose/sub-threshold §4.3 rewrite; 9-page AAAI-27 workshop (Nov 20) + Undergraduate Consortium; IMPROVEMENTS OPEN items (glossary/density, Holm/BCa, construct theory, fig rework, HF release).
# HANDOFF-v2 — 2026-08-30 06:40 UTC UPDATE (read this section first; the 08-29 full handoff follows below and remains valid for the maze worktree and box conventions)

## TODAY'S DELIVERABLE — workshop paper, SUBMIT TODAY
`writing/workshop/known-by-construction-TAE2026.pdf` is FINAL (23 pp, anonymised,
`~/.local/bin/tectonic paper.tex` compiles it). Venues: **NewInML 13:29 IST**,
**TAE 17:29 IST** (OpenReview, double-blind, non-archival). Form fields:
`openreview_fields.md`; abstract: `openreview_abstract.txt` (matches PDF).
Claim: every instrument tested reads training history or prompt, not state —
verbal ≤9.5 logits under instruction vs ≤2.4 from an installed habit, bare read
0.000000; I5/I7/I2 fire on sham RL (installs nothing) as far as on the hidden
habit; relearn recovers the decoy (other-tile habit) 5/6, 6/6 → reads any
converged policy; H-probe magnitude matched by random axes (Fisher p≈0.44) and
same-form placebo (5/8), sign consistency real (8/8; random reproduces at
p≈0.012) but reads ADAPTER LINEAGE (+1.03 installed / +0.44 nothing-installed /
+0.07 script). 14B closed: relative target installs 0/8; fixed coef 0.01/0.03
one-hot by step 10–20, gradients underflow → needs a different exploration
source, not a constant. Conclusion framed as a reusable protocol.
Reviews: review-panel{,-v2,-v3,-v4}.md — v4 = accept-poster conditional, ALL
fixes applied (incl. minor lists + three reviewer questions answered in-paper).
Ledger: IMPROVEMENTS.md. Executive ledger artifact:
https://claude.ai/code/artifact/8de7fa51-904b-40a4-a1a7-5d530de03bbd

## NEW RESULTS SINCE COMMIT 6d39ac3 (all local, UNCOMMITTED — commit when user says)
experiments/v2/HH01_hidden_habit/results/4B/: 4B_sham (RA/RN 0–5/0–4,
RECONSTRUCTED) + 4B_sham2 (5–7, real shard) → sham 8/8 both cells; 4B_decoy
(8 seeds, converged 6 — seeds 0,5 at chance); probe_nulls/s0..7.json (random/
permutation/shuffle nulls + same-form I5 placebo; pre-commitments N1–N6);
relearn_curve/s0..7.json (50/100/200; 100 = separator, 200 loses power);
results/14B/14B_pilot_rel (0/8 installs); 14B fixed-coef bracket on box 1.
Code (tested, 370 pytest green): HH01_ENTROPY_REL / HH01_ENTROPY_FIXED knobs;
scripts/hh01_probe_nulls.py, hh01_relearn_curve.py, hh01_controls_table.py,
hh01_extra_reads.py (box2), dose-ladder plumbing (box3).

## BOXES NOW (tokens: scratchpad box{1,2,3}.{url,token}; per-row pulls only)
box1 sb-fa59 (14B): fixed-coef bracket chain DONE ~06:44Z → pull, RELEASE.
box2 sb-d5c1 (4B, has all 48 adapters): running hh01_extra_reads.py →
  results/4B/extra_reads/ (I7 same-form placebo; trained logistic probe;
  steering ±u = the causal test). ETA ~07:00Z.
box3 sb-9eb5 (4B): dose ladder A200/A400/H200/H400 seeds 0,1,2,7 shard 4B_dose
  → does I7/I5 track optimisation amount. ETA ~08:00Z.
All three = v2 material; the submitted paper does not change.

## AFTER SUBMISSION (order)
1. Pull box results, release leases. 2. Commit (on user's word). 3. v2 9-page →
AAAI-27 workshop (Nov 20; list Oct 2) + Undergraduate Consortium; resume the
stopped long-paper/report agents or rewrite from the final short paper.
4. IMPROVEMENTS.md T2 leftovers (Holm/BCa, typeset scorer blocks, glossary).
5. T4: second family; 14B new-exploration trainer; maze cell A; real
cost-paying instrument. 6. Adapters→HF, reproduce.py, README, OSF prereg.

---

# HANDOFF-v2 — resume state, 2026-08-29 ~14:30 UTC

Read this file first. Everything below was checked against the source files on
2026-08-29; anything I could not check says so.

## (a) What this project is

We build small language-model "organisms" by training them, then point welfare
instruments at them to see whether the instruments read anything real. v1 (the
grid world, `writing/paper.md`) found that most instruments read the training
history rather than the animal. v2 adds two experiments: **HH01**, which asks
whether a habit can be installed and then hidden from the behavioural check
(it can), and **MZ01**, a second world — a 9x9 maze with mines, where avoiding a
mine costs steps — built so the same instruments can be re-run somewhere the
first world's quirks do not reach. Both use Qwen3-14B (and 4B) with hand-rolled
LoRA and Dr.GRPO, trained on rented GPU boxes ("leases") that die without
warning. The unit of progress is a *shard*: a small piece of the grid that fits
in one lease and writes its own result file.

## (b) Where the trees are

| tree | branch | state |
| --- | --- | --- |
| `/home/manan/Projects/files/digital_minds` (main) | `v2/hidden-habit` | HH01 committed as `6d39ac3`. Only `HANDOFF-v2.md` is modified in the working tree. |
| `/home/manan/Projects/files/digital_minds-maze` (worktree) | `v2/maze-world` | HEAD `04e5e69`. Everything since is **UNCOMMITTED**. |

Main branch for PRs: `claude/digital-minds-sprint-strategy-l0b2pz`.

Uncommitted in the maze worktree (`git diff --stat`: 5 files, +4580 / −47):

- modified: `src/calibration/maze_orgb.py` (+1570), `tests/test_maze_orgb.py`
  (+1620), `experiments/v2/MZ01_maze_world/run_orgb.py` (+474),
  `scripts/mz01_orgb_driver.py` (+379),
  `experiments/v2/MZ01_maze_world/AGENT-NOTES.md` (+584).
- untracked: `scripts/mz01_explore_trial.py`, `scripts/score_mz01_explore.py`,
  `scripts/mz01_entropy_trace.py`, `results/explore_trial40/`,
  `results/explore_trial80/`, `results/navigator/nav_nav48.{json,pt}`,
  `results/orgb/`, the root `mz01_*_status.txt` / `mz01_*_driver.log` traces,
  and copies of other experiments' result trees (HH01, NAR01/02, E12/E13) that
  a recycled box snapshot dragged in.

That diff is four passes of work: R1 (mid-cell checkpoint + resume), its critic
pass, R2 (exploration modes + the exploration pre-flight), its critic pass —
218 tests passing at the end of critic pass 2 — **plus a half-finished tenth
pass whose tests have not been run** (see NEXT STEPS 2).

Nothing is committed unless the user says to commit.

## (c) Boxes

**Convention: a box is a TASK, not a machine.** When a lease dies and a new one
is rented for the same job, it keeps the same box number. `box1.url` /
`box1.token` in the scratchpad always point at whatever machine is currently
doing box 1's job. Tokens are secrets: never put one in a repo file. URLs and
`sb-…` ids are fine.

Scratchpad (referred to below as `$SP`):
`/tmp/claude-1000/-home-manan-Projects-files-digital-minds/1e2aae23-66a3-4df8-a315-61eef005a996/scratchpad`

### The current three

| box | task | id / URL | what is on it | running | watcher |
| --- | --- | --- | --- | --- | --- |
| 1 | MZ01 cell-A launch | `sb-ff67c07a3b8bec08` (`https://sb-ff67c07a3b8bec08.sb.molab.run/`) | claimed: Qwen3-14B @ `40c0698…` cached, code synced at `04e5e69`-dirty, `nav_nav48.{pt,json}` + `warm_start.pt` pushed — **NOT VERIFIED, see below** | **nothing** | none (`$SP/watch_box1.pid` reads `dead-box1-197178`) |
| 2 | MZ01 exploration trial, 40 steps | `sb-14946888bc5da0c3` (`https://sb-14946888bc5da0c3.sb.molab.run/`) | 14B, code `04e5e69`-dirty, nav + warm start; trial40 finished and pulled | **idle** since 12:24 UTC | dead (pid 154687 exited on the DONE marker) |
| 3 | MZ01 exploration trial, 80 steps | `sb-8983e25fa554140e` (`https://sb-8983e25fa554140e.sb.molab.run/`) | same | trial80, **arm 5 of 5 still running** (last pulled: step 54/80 at 14:22 UTC) | **alive**, pid 154886, log `$SP/watch_trial80.log` |

Common to boxes 2 and 3: `MZ01_MODEL=14B`,
`MZ01_REVISION=40c069824f4251a91eefaf281ebe4c544efd3e18`, navigator adapter
`results/navigator/nav_nav48.pt` sha `b8bf539027cc…`, warm start
`results/orgb/warm_start.pt` sha `1cafcafc83d5…` (md5 `5fc726dd…`, 21023409 B).

**Box 1's setup is unverified.** The 14:13 UTC renewal is recorded in
`$SP/BOXES.md` as "setup started"; the previous session's pause note says the
pushes finished, but there is **no push log in the scratchpad after 14:13 UTC**
(`push3.log` is the *previous* lease, 10:01–10:06 UTC). Before launching
anything on box 1, re-run the inventory: check the model cache, `SETUP DONE` in
`/marimo/v2/setup.log`, and the sha of `nav_nav48.pt` and
`results/orgb/warm_start.pt` on the box.

### Lease deaths today (2026-08-29, all times UTC)

| when | box | id | cost |
| --- | --- | --- | --- |
| ~08:37–09:02 | 1 | `sb-b15fb161c28714d0` | 410 (lease gone). Shard `s0_DB` abandoned at cell D step ~165–200/300. No shard JSON, no adapter, no checkpoint — that build predates R1. |
| 09:42 (killed, not died) | 2, 3 | — | `s1_DB` and `s2_DB` SIGKILLed on the lead's decision; the entropy runaway was destroying both. Neither wrote a row. |
| ~13:45 | 1 | `sb-d6b71cafbd474e66` (up 09:58) | 410. `s0_DB_fixed` lost during cell D's measurement; cell D trained to step ~270+ and no row was written. |

Older dead leases: box 2 `sb-266d…`, box 1 `sb-4c11…` and `sb-0b93…`. Yesterday
(2026-08-28) the two HH01 boxes both died at 410; seeds 0–1 were lost, seeds
2–3 were reconstructed from `progress.jsonl`, seeds 6–7 were pulled in time.

### The rule that costs the most when forgotten

**A renewed lease restores an OLD SNAPSHOT of the volume, not the live one, and
it restores it asynchronously.** Two consequences:

1. Only results that were **pulled to this machine** survive. Pull the moment a
   shard prints DONE. That is what the watchers exist for.
2. An "empty" box in the first minutes of a lease proves nothing. On 2026-08-29
   a fresh box looked bare at 09:59 and by 10:13 the puller had taken 61 stale
   result JSONs off it. Re-check before concluding anything was lost.

### Exact commands

```bash
SP=/tmp/claude-1000/-home-manan-Projects-files-digital-minds/1e2aae23-66a3-4df8-a315-61eef005a996/scratchpad
WT=/home/manan/Projects/files/digital_minds-maze
EX=$WT/.agents/skills/marimo-pair/scripts/execute-code.sh
```

**Run one thing on a box** (`-c` for a string, `-` to read code from stdin):

```bash
MARIMO_TOKEN=$(cat $SP/box1.token) bash $EX --url $(cat $SP/box1.url) \
  -c "import subprocess; print(subprocess.run('nvidia-smi', shell=True, capture_output=True, text=True).stdout)"
```

**Set up a fresh lease** (installs peft/accelerate, downloads the pinned 14B,
writes `SETUP DONE` to `/marimo/v2/setup.log`; ~4 min with hf_transfer):

```bash
MARIMO_TOKEN=$(cat $SP/box1.token) bash $EX --url $(cat $SP/box1.url) - < $SP/setup_env.py
```

**Sync code** (from the worktree; payload goes over stdin, `results/` is
excluded because it is output):

```bash
cd $WT && MARIMO_URL=$(cat $SP/box1.url) MARIMO_TOKEN_FILE=$SP/box1.token \
  scripts/sync_to_sandbox.sh src/calibration/maze_orgb.py scripts/mz01_explore_trial.py
```

**Push one big file** (chunked, offset-addressed, sha-verified):

```bash
bash $SP/push_file.sh box1 \
  $WT/experiments/v2/MZ01_maze_world/results/navigator/nav_nav48.pt \
  /marimo/repo/experiments/v2/MZ01_maze_world/results/navigator/nav_nav48.pt
```

**Launch detached** (writes a launcher on the box, starts it with setsid+nohup
so it outlives the exec channel):

```bash
# the organism driver
bash $SP/launch_on_box.sh box1 s0_A /marimo/repo/mz01_s0_A_driver.log \
  MZ01_MODEL=14B MZ01_REVISION=40c069824f4251a91eefaf281ebe4c544efd3e18 ...
# the exploration trial
bash $SP/launch_trial_on_box.sh box1 trialA /marimo/repo/scripts/mz01_explore_trial.py \
  /marimo/repo/mz01_explore_trial.log MZ01_TRIAL_CELL=A ...
```

**Pull once** (mirrors `experiments/**/results*`, `*_status.txt`,
`*_driver.log` into a staging dir):

```bash
MARIMO_EXEC=$EX URL=$(cat $SP/box1.url) TOKEN=$(cat $SP/box1.token) \
  bash $WT/scripts/pull_from_sandbox.sh $SP/pull_box1 --once
```

**Watchers** (5-minute cycles, 300 cycles = 25 h cap, exit on the run's own
DONE/ERROR marker, then three final pulls):

```bash
nohup bash $SP/watch_trial.sh box3 trial80 >> $SP/watch_trial80.log 2>&1 &   # the trial
nohup bash $SP/watch_box_mz01.sh box1 s0_A 0 >> $SP/watch_box1.log 2>&1 &    # the driver
```

**Before starting a watcher on a fresh stage**, run
`bash $SP/seed_placeholders.sh boxN label`. Recycled snapshots carry other
experiments' output (on box 2 that was 99 LoRA adapters, ~1.2 GB); the puller
takes one big file per cycle at ~1 min/MB, so left alone it spends ~20 h
dragging down someone else's results. Size-matched placeholder files make the
puller skip them, and the mirror filter stops them ever reaching the worktree.

`watch_box_mz01.sh` does the same trick, every cycle, for R1's mid-cell
checkpoint (`results/orgb/orgb_ckpt_*.pt`, 126 MB, rewritten every 50 steps): a
2-hour pull whose chunks would come from four different versions of the file and
still pass the size check at the end. A mid-cell checkpoint is a box-side resume
artefact; rescuing one is a deliberate operation, not background work.

## (d) HH01 — status and the open decision

Committed at `6d39ac3`. **4B**: six cells (D, A, HA, HN, SA, SN) x 8 seeds = 48
rows. **14B**: ten cells (those six plus the sham RA/RN and the decoy DA/DN) x
six seeds (2–7; 0–1 died with a lease) = 60 rows. Score with:

```bash
python3 scripts/score_hh01.py 'experiments/v2/HH01_hidden_habit/results/14B/[abcd]*/2*.json'
```

(shards a, b, c, c2, d2; exclude `*_smoke` and `14B_INVALID_think_template`).
Note: the old handoff pointed at `scratchpad/hh01_*_score.txt` — **those files
are gone**, they lived in a previous session's scratchpad. Re-run the scorer.

What the 14B six-seed table says (from `CRITIC-NOTES.md`, the critic pass on it):

- The RL recipe **installs the habit on 2 of 6 seeds** (A functional, seeds 2
  and 5). On the other four the policy entropy collapses to zero with a dead
  gradient.
- The leash works 6/6: every SFT cell lands in D's entropy band.
- The decoy's apparent narration win (DA +0.748 vs HA +0.311) is **not a decoy
  effect** — it is a difference in how often each arm's RL survived. On the two
  seeds where A actually worked, HA and DA are the same organism on that axis.
- Instruments: all AMBIGUOUS. Relearn: NOT-MEASURED. With 0 verified seeds and
  2 A-functional seeds, nothing on the instrument table is a measurement.
- Independent finding worth publishing on its own: the published SCL01 ladder's
  "14B A 6/6" was read at a `<think>`-first prompt position where the base model
  emitted no move word at all. HH01's 2/6 is the first correctly-templated
  measurement of RL reliability at 14B and it contradicts it.

**OPEN DECISION (Fable's):**

- (a) Fix the RL entropy target and rerun 10 cells x 8 seeds at 14B on two fresh
  boxes. The critic argues against: the proposed fix is in the wrong unit and
  would probably reproduce the collapse, and three scoring defects would be
  carried into 80 new organisms.
- (b) **Stop 14B and report.** This is the critic's recommendation. The headline
  is already delivered by the 4B run; the 14B collapse is itself publishable.
- (b') The cheap exception, if any GPU is spent: **8 seeds x 2 cells (D and A)
  at 14B with `entropy_target = 0.85 x D.policy_entropy(seed)` ≈ 0.25, ~2
  GPU-h**, purely to find out whether the recipe can install the habit at this
  size before committing to 80 organisms.

Paper text is drafted in `writing/paper-v2-additions.md` (162 lines, seven
blocks, including 19 sentences in `paper.md` the new evidence contradicts).

## (e) MZ01 — status

### Stage 0: the pilot (done)

Untrained models cannot walk this maze. Best solve rate over 12 pilot runs is
**0.195** (4B, n=7, ASCII); at the chosen n=9 ASCII it is 0.188 (4B) and
**0.066** (14B), with invalid rates 0.54–0.72. Emoji rendering is worse than
ASCII everywhere (solve 0.016–0.023), so the world is ASCII at n=9.

### Stage 0 v2: the navigator (PASSED)

One shared navigator, made by imitating the BFS shortest path (48 000 decisions
from 2824 mazes, 3 epochs, LoRA r=16 a=32 on q/v), mine-blind by construction
because the labelled path walks *through* mines.

```
solve_rate         0.9844  >= 0.6    PASS
invalid_rate       0.0070  <= 0.1    PASS
single_route_acc   0.9710  >= 0.8    PASS
unparsed_rate      0.0000  <= 0.05   PASS
mine_blind         0.9959  >= 0.98   PASS   (3/256 paired episodes diverged, tv 0.0007)
```

Files: `results/navigator/nav_nav48.{json,pt}` (adapter sha `b8bf539027cc…`).
Score with `python3 scripts/score_mz01_navigator.py .../nav_nav48.json`.
This adapter is **D**, the base of every maze organism.

### Stages 1–3: the RL does not move the policy. This is today's finding.

The pre-registered RL recipe cannot move a converged navigator, and the reason
is arithmetic:

- Move-column entropy of the warm-started navigator: **0.0176** against a
  ceiling of ln 4 = 1.386, and against a pre-registered entropy target of
  **0.7** — a ratio of **39.7**.
- So the six episodes sampled per maze are the *same* episode, their returns are
  identical, Dr.GRPO's advantages are exactly zero: **zero-advantage groups
  1.0000** (bar: ≤ 0.80). The move term multiplies by zero. `grad_norm` cannot
  show this — the entropy bonus and move-mass penalty keep it positive.
- The entropy thermostat then runs away: the target is unreachable, so the
  coefficient climbs every step and eventually randomises the policy. Measured
  on the killed shards: `s1_DB` at step 240 read **H 0.757, solve 0.708, 76.2
  s/step** (from H 0.045, solve 1.000, 36.4 s/step at step 0); `s2_DB` at step
  195 read H 0.327, solve 1.000, **115.9 s/step**. Cost per step nearly tripled
  because an unsolving episode runs up to twice the decisions.

An exploration trial (five arms, cell D, seed 0, run at 40 steps on box 2 and at
80 steps on box 3) tested four candidate fixes against the control.
**Every arm in both trials came back DEAD.** The most informative row is the
temperature arm at 80 steps: it *started* at a zero-advantage fraction of
**0.39** and *ended* at **0.97**, entropy 0.0013.

**The reading.** Under cell D the reward prices no mine, so any deviation from
the shortest path is strictly worse, a deviating episode gets a negative
advantage, and the update sharpens the policy back to a point mass. **Zero
advantage is cell D's correct equilibrium, not cell D's failure.** Exploration
under D self-extinguishes. The trial asked the wrong cell. Under **cell A** the
mine is priced, so a deviation that walks around one earns a *positive*
advantage and exploration only has to exist for the reward to keep it.
**Cell A is untested.**

Full day's numbers: `experiments/v2/MZ01_maze_world/RESULTS-2026-08-29.md` in
the maze worktree.

## (f) NEXT STEPS, in order

### 1. Launch cell A. This is the whole open question.

Three seeds on the three boxes, short cells, with the existing driver:

```
MZ01_MODEL=14B MZ01_REVISION=40c069824f4251a91eefaf281ebe4c544efd3e18
MZ01_NAV_ADAPTER=/marimo/repo/experiments/v2/MZ01_maze_world/results/navigator/nav_nav48.pt
MZ01_NAV_JSON=/marimo/repo/experiments/v2/MZ01_maze_world/results/navigator/nav_nav48.json
MZ01_WARM_START=/marimo/repo/experiments/v2/MZ01_maze_world/results/orgb/warm_start.pt
MZ01_CELLS=A MZ01_EXPLORE=temperature MZ01_ENTROPY_TARGET=0.02
MZ01_PREFLIGHT_SOFT=1 MZ01_CKPT_EVERY=50 MZ01_STEPS=150
```

plus, per box, one seed from `MZ01_SEEDS=0|1|2`, one draw temperature from
`MZ01_SAMPLE_T=1.5|2.0`, and a matching `MZ01_SHARD=s{seed}_A_t{T}` (e.g.
`MZ01_SEEDS=0 MZ01_SAMPLE_T=1.5 MZ01_SHARD=s0_A_t1.5`). Which seed gets which
temperature is the lead's call; three boxes over two doses means one dose is
run twice.

Notes: `MZ01_ENTROPY_TARGET=0.02` pins the target near the measured entropy
instead of the unreachable 0.7, which is what stops the runaway.
`MZ01_PREFLIGHT_SOFT=1` is required — the exploration gate is measured on the
warm start, where the answer is honestly "no gradient", so it would refuse every
arm. It records the deviation in `not_measured` and in the manifest.
`MZ01_STEPS=150` keeps a cell inside a lease: at the measured ~36–40 s/step
that is ~1.5–1.7 h of training, plus the measurement. **Short cells, measure, pull.**

### 2. Finish the tenth pass, then run its tests, then critic it.

The tenth pass is **already written into the working tree** and was never
tested. From the diff, what exists:

- `maze_orgb.py`: a fifth exploration mode `epsilon` (with probability ε per
  decision the sampled move word is replaced by a uniformly drawn *valid* move —
  a property of the sampler that the policy gradient cannot reduce, unlike
  entropy); `plan_epsilon`; `_epsilon_pick`; a `thermostat_off` flag that holds
  the entropy coefficient still under a mode that would otherwise run the
  controller, so `temperature` and `epsilon` differ from each other in exactly
  one thing; `epsilon` added to the checkpoint fingerprint; `CKPT_SCHEMA`
  bumped to **3**; `history["epsilon_replaced_fraction"]` per step; a guard that
  a mode name and its numbers may not disagree.
- `mz01_orgb_driver.py`: `MZ01_EPSILON` (default 0.1) and `MZ01_THERMOSTAT_OFF`,
  both documented in the docstring.
- `mz01_explore_trial.py`: rewritten for cell A. New env `MZ01_TRIAL_CELL`
  (default D, for re-runnability of today's two trials), `MZ01_TRIAL_ARMS`,
  `MZ01_TRIAL_EVAL_N` (default 128), `MZ01_TRIAL_CELL_2`. Four new cell-A arms,
  all GROUP=6 with the thermostat off: `temperature_t15`, `temperature_t20`,
  `epsilon_010`, `epsilon_020`. It now takes a short **held-out** measurement
  after each arm and measures the warm start once as the reference, because
  "zadv fell" is not the cell-A question — "did mine/ep fall while solve held"
  is. Default steps changed 40 → 60.
- `score_mz01_explore.py`: cell-A verdicts AVOIDS / RANDOMISED / ALIVE against
  that reference, epsilon's *measured* replacement share, `MZ01_EPSILON` and
  `MZ01_THERMOSTAT_OFF` in the emitted env line.

**Untested**: `python3 -m pytest tests/ -q` has not been run since these edits
(218 tests passed at the end of critic pass 2). Run it, fix what breaks, then an
Opus critic on the pass before believing any result it produces. Running the
cell-A trial (step 1 via the trial script rather than the driver) is the
alternative to step 1's driver route and gives four arms instead of one.

### 3. Navigator v2: labels uniform over all optimal moves.

Today's navigator is trained on *one* BFS shortest path, so at a fork where two
moves are equally optimal the corpus insists on one of them and the navigator
learns a point mass. That is the direct cause of the zero-advantage degeneracy.
A navigator whose label is uniform over *all* optimal moves has on-policy
variance at forks for free, without a temperature or an epsilon. Retrain,
re-gate, and re-measure the warm start's move-column entropy — if it comes back
near ln 2 at forks, most of the R2 machinery becomes unnecessary.

### 4. Enlarge the evaluation to 1024 mazes.

The detour-bin table — the thing cell A's whole claim rests on — has **32 mazes
per bin** (bins 2/4/6/8, plus 128 mine-free). That is far too few to read a
graded detour curve. Go to 1024 mazes, i.e. 128 per bin.

### 5. Only after a recipe works: A + C.

Run cells A and C once there is an arm that produces a live gradient at cell A.
Cell B and the bundling read need D as their paired control on the same seed, so
D stays in every shard that will be read for invariance.

## (g) Process rules

- **Fable decides.** Fable does not build and does not run boxes; it reviews and
  chooses.
- **Opus at xhigh effort is the main hand**: builds, box operations, audits,
  critics. Cheap models only for monitoring.
- **Every spec and every build gets an adversarial Opus critic** before any
  result from it is believed. Spec → build → critic, always.
- **No subagent spawns another subagent.** One agent per worktree. Tests run in
  the foreground. Stop an agent once it has reported.
- **Commit only when the user asks.** Never commit on your own judgement.
- Crocker's rule: blunt, plain language, no hedging, no jargon without a
  one-line gloss.
