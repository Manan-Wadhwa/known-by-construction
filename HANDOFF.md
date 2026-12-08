# HANDOFF

The live state of the programme. The session hook prints this file at every
start and asks for an update when a session commits without touching it.
Keep `## lead` under 40 lines. Older handoffs are in `docs/handoffs/` and
`archive/maze/docs/HANDOFF-*.md`.

## lead

Updated 2026-12-04.

- Two molab boxes are leased and held by `juliet` (box 1 Priority 1, box 2
  Priority 2). Nothing launches on box 2 before the overseer's go.
- The repos `digital_minds` and `known_by_contruction_v2` were merged into this
  one on 2026-12-04. The maze line went into `archive/maze/`. All branches of
  both repos are in `main` or kept as `archive/*` tags (`README.md`).
- The main line is ENV03 (`experiments/v2/ENV03_priced_word_world/`). The
  priced habit installs by reward (P10 present on 9 of 12 seeds). The
  pre-registered interp tests found a marker of the habit, not its mechanism.
  The sham, lineage and relearn controls did not work as designed. A
  2026-12-04 re-check (`docs/RUN_STATUS-2026-12-04.md`) adds two gotchas: the
  reads use training states only, and seeds s and s+6 are near-identical, so
  the bootstrap intervals are too narrow. Six interp tools are listed there.
- The maze (MZ01) is wound down. No AVOIDS was credited, and the 320-step arms
  ended 0 of 5 (maze `docs/DECISIONS.md` D-27).
- The paper rewrite (2026-11-30 to 2026-12-01) is in `paper/`, merged from
  the digital_minds branch `claude/friendly-turing-45hewq`. Its own state is
  in `paper/HANDOFF.md`.
- Every run is listed in `docs/RUN_INVENTORY-2026-12-04.md`. Its status and
  the v2 calls are in `docs/RUN_STATUS-2026-12-04.md`; the user's editable copy
  is the Claude Doc linked there, and the doc wins. Each table gives the camera-ready
  paper's coverage and Claude's v2 call; the file ends with the v2 paper plan and the
  ordered new runs (weight-space scope included). v2 scope (small, big or two
  papers) is still the user's call. Its last section is the ordered next steps
  (16, with owners); one session oversees, another implements. Only 13 of the
  4B HH01 adapters are on disk. The camera-ready paper says the lineage
  control was not run, but it ran on 2026-08-30. The August HH01 raw files are
  only on tag `archive/dm-hh01-wip-2026-08-30`.
- Target (user, 2026-12-04): ICML 2027 main track, with the abstract due 2027-01-14 and the paper 2027-01-22
  AoE. The paper is already on arXiv, which ICML allows. A proposed plan (HH01 core, ENV03 in only if
  clean by about 2027-01-05, a scrap list, and weight-space writes for the ENV03 sham and lineage
  controls) came from `juliet`. The user started Priority 1 and the box split;
  the rest of the plan is not yet approved.
- The last full takeover prompt is `archive/maze/docs/HANDOFF-2026-10-10.md`.
  Its paths into `digital_minds` and its `env03` worktree now mean this repo's
  root.

## Open for the user

1. What ENV03 does next. `NEXT.md` lists it in order: fix the F reference and
   the sham, then per-layer adapter ablation, patching the other way, the
   T-token position, and instruments read without injection.
2. Whether the maze gets any further run. The KL and validation recipes were
   built but never pre-registered (D-27 deferred them).
3. The HH01 work from 2026-08-30 is kept at tag `archive/dm-hh01-wip-2026-08-30`.
   It conflicts with the ENV03 line's `src/calibration/rl.py` and `lora.py`, so
   it needs a decision before anyone builds on it.

## juliet

Latest 2026-12-08T11:31Z. Job B is queued on box 1 (user's go; box map): the chain
runs RA, then the arm 2 and 2b extension, then job B (J-lens fit, apply,
nla_read on seed 8; log pilotchain_box1/jobB.log), then the other arms. The next
build's design note is in PLAN (686b65e). The all-colour and cost-only code is built
(kbc-hh01 c4b969e on allcolour-2026-12-08; reader bc1bb78) . The critic said fix first (reader
gate bugs, black in pool, placebo pairs, remarks). India decided: pool purple, green,
brown, orange; placebos yellow, blue; shared-prefix plus distinct-last-token rule;
even background; seeds 132-147. The builder is applying all of it. Next: critic re-check,
the seed 8 gate on the box, then pre-register both runs
(fix the install and collapse bars), then run them in free lanes ahead of the arm
0/1/3/4 extension. RA rows land only when a lane ends: read them with --sham, verify,
and send India the sham-install counts. Arm 2 is frozen only after RA and India.

Latest 2026-12-08T11:20Z. Pilot verdicts (RESULTS a1d2ef7, 4a35e3f): arms 2 (KL 1.0)
and 2b (KL 3.0) pass the A part (16 of 16 by both rules, 0 collapse); arms 0, 1,
3 and 4 fail. The RA part is pending. If both KL arms pass RA, the tie order picks
arm 2. Post hoc: arm 2's median held-out ratio is 0.021, against arm 0's 0.092.
In flight: the chain restarted at 11:11Z on both boxes (box map). RA lanes run
first, then seeds 116-131 for arms 2 and 2b first, then the others; it adds a
trained-seed fp16 check. Systemd pullers hh01-puller@box1/@box2 pull it. Job B fixes are
done (81cfb66 on jobB-tools-2026-12-08, 29 new tests and 469 suite tests pass); the critic is re-checking.
Next: RA sham-install counts per arm as rows land (reader --sham); the critic
re-check of job B; the second PLAN note with the corpus hashes; run job B after
the extension. Gotcha: each RA lane rebuilds D and A for the probe scale, which
roughly doubles its time; drop that in the next chain if it isn't needed.

Latest 2026-12-08T08:52Z. Unattended chain queued on both boxes (PLAN dd05029,
box/chain_2026-12-08.sh, box map). It waits for arms 2-4 (done about 09:30-09:45Z),
then 1024-grid re-reads, RA on every arm, and seeds 116-131. Check:
lease5_<box>/pilotchain_<box>/chain.log and DONE, pulled by the systemd units
hh01-puller@box1/@box2 (`systemctl --user status 'hh01-puller@*'`). The job B
builder was stopped mid-fix at the user's request (worktree agent-a71a2fb0...,
uncommitted state unknown); job B still needs the critic's fixes and a re-check.

Latest 2026-12-08T08:55Z. Arms 0 and 1 are verified and in RESULTS (5f45520):
both fail the gate (collapse 4 and 15 of 16). The post hoc diversity read
(f93d283, 41a02ff) shows the collapse rule flags confident, grid-dependent
avoiders under epsilon; recorded as a next-design suggestion. Arms 2, 2b, 3 and 4
run on both boxes from /marimo/hh01_p2 (since 08:36Z); a Monitor watches them.
The job B critic said fix first; the builder is applying 9 fixes on
jobB-tools-2026-12-08. India decided (PLAN 8cf7ec3): skip the Neuronpedia pickle; the
NLA carry-over check follows the card (held-out texts plus corpus means, data
only); the maze round trip is renamed on-task reconstruction. A second PLAN note
must list the corpus file names, revisions and hashes before the first box run.
Next: pull and read arms 2 to 4 as they land; the fp16 128-state check; the
1024-grid re-reads; RA for arms that pass the A part; job B after the pilot lanes
and the critic re-check.

Latest 2026-12-08T08:45Z. Arms 2 (KL 1.0), 2b (KL 3.0), 3 (reward_scale 0.1) and
4 (batch entropy 0.01) run from /marimo/hh01_p2 since 08:36Z, 4 lanes per box,
each with its own adapters_pilotN folder. All 8 smokes passed check_pilot. The
no-flag seed 8 gate from that tree matched on both boxes. Arms 0 and 1 are
complete, committed (1b0196f, 0e05bbe) and read (7107ea9). Both fail the gate;
a verifier is checking the draft (scratchpad draft_pilot01.md). Under epsilon the
policy entropy goes near zero while A still avoids, so the registered collapse
rule fires on 15 of 16 arm 1 seeds. A critic is reviewing the job B tools
(branch jobB-tools-2026-12-08, 322b22f). A Monitor watches the 8 lanes.
Next: apply the verifier's corrections to arms 0 and 1, then RESULTS and India;
the fp16 128-state re-read check; the 1024-grid re-reads; RA for any arm that
passes the A part; job B after the pilot lanes.

Latest 2026-12-08T08:40Z (second). Arm 0 (baseline) has all 16 seeds pulled and
committed (1b0196f). Read with scripts/hh01_pilot_read.py, it already fails the
gate (unverified; the read output is in the scratchpad as pilot0_read.txt). Arm 1
has one lane left. The guarded arm code (kbc-hh01 42ff5c9, 491 passed) is synced
to /marimo/hh01_p2 on both boxes. A no-flag seed 8 gate (label gate8p2_s8) runs
there on both boxes from 08:33Z; a background check hashes D and A when it ends.
Next:
- if both gates match 59ad719d and 26e68f5a, launch arms 2 (HH01_KL_BASE=1.0),
  2b (3.0), 3 (HH01_REWARD_SCALE=0.1) and 4 (HH01_BATCH_ENTROPY=0.01), each with
  its own HH01_ADAPTER_DIR, from /marimo/hh01_p2;
- run the fp16 check, the 128-state re-read of one arm 0 seed against its row,
  then the 1024-grid re-reads;
- verify arms 0 and 1 together, then report to India.
Gotcha: sync marks 42ff5c9 "dirty" only because tracked __pycache__ files changed.

Latest 2026-12-08T08:50Z. The critic passed the arm 2 to 4 trainer (flags off gives
the identical organism) and asked for two driver guards: a pilot-value check in
the smoke gate and a required HH01_ADAPTER_DIR per non-default arm. The builder is
adding them, plus a sha check in the re-read. The pilot is amended (b02b201): arm
2 is KL at 1.0, arm 2b is KL at 3.0, and arm 3 (reward_scale 0.1) is read as a
tenfold reweighting of entropy and move-mass. Tie order 0, 1, 3, 4, 2, 2b. Next:
once the guards land, sync the branch to /marimo/hh01_p2, run the seed 8 no-flag
gate, then launch arms 2, 2b, 3 and 4 with their own adapter folders. Arms 0 and 1
are still running.

Latest 2026-12-08T08:40Z. Since 08:15Z: the held-out relearn read (c74f875) and
the unregistered cross-seed check (efbc84d) are verified and in RESULTS; the paper
appendix reports the relearn read (kbc-icml 0d1e021, local, 8 pages, checker 0
not found). Pilot reader `scripts/hh01_pilot_read.py` (af2da8e); root suite 442
passed, 1 skipped. Arms 2 to 4 are built on kbc-hh01 branch pilot-arms-2026-12-08
(5bb321a; 487 passed); an Opus critic is reviewing it. Plan after the critic:
sync that branch to /marimo/hh01_p2 on both boxes (the puller already watches
it), rebuild seed 8's A with no flags as a gate, then launch arms 2 to 4. An
Opus builder is writing the J-lens fit and NLA read scripts (branch
jobB-tools-2026-12-08). Gotchas: the live paper is paper/icml/sections (build with
~/.local/bin/tectonic), not paper/latex; the smoke gate doesn't check the new
flag keys, so confirm rl_kl_base_coef, rl_reward_scale and rl_batch_entropy_coef
in the first rows.

Latest 2026-12-08T08:15Z. Lease 5 (two boxes, from about 07:40Z) is live. Both
gates passed: seed 8's D and A were rebuilt from scratch (800 RL steps) and equal
the committed sha256. Pullers run as background tasks with sleep inhibitors and
heartbeat, prefixes gate8, colourA, nlaB, pilot and jlens, into
results/4B/lease5_box1 and lease5_box2. Box map: results/4B/box_map_2026-12-08.txt.
Done and verified today: job A (fdf9ce7; purple and green named), the 14B rescore
(840e42f), fix 6 (97480cf), fix 7 (92e26ca; paper kbc-icml a3d8293, local only,
8 pages), the SPEC amendment 5 correction (63d933d), the next-build design note
(c71a87e). Job B: no NLA or J-lens exists for 2507; India chose option (a), plus a
J-lens fit of our own on free lanes (6a68a45). Safetensors only, no remote code.
In flight:
- Recipe pilot, arms per e47f7c9 (it replaced 6a68a45's arms after the Fable
  review). Arm 0 on box 1 and arm 1 (epsilon 0.10) on box 2, 3 lanes each,
  seeds 100 to 115, from about 08:00Z, about 5 minutes per seed per lane.
  GPUs are compute-bound at 3 lanes. Read only from the training logs after all
  16 seeds land, under the e47f7c9 gate.
- An Opus builder is writing arms 2 to 4 (KL to base, reward_scale, batch-entropy)
  plus the 1024-grid re-read on kbc-hh01 branch pilot-arms-2026-12-08, in a
  worktree. A critic follows, then a no-flag seed 8 A sha check before launch.
- Verifiers are checking the held-out relearn note (scratchpad draft_relearn.md)
  and the unregistered cross-seed check (draft_xpos.md, outputs 3230a75).
Queued: the J-lens fit and the plain-Qwen3 tools after the pilot lanes; the
next-build code (after the pilot-arm branch); paper mention of the relearn read
only after its RESULTS text is verified.

Latest 2026-12-06T07:32Z. Lease 4 has ended: the user turned both boxes off. Both lease-4
pullers and their systemd-inhibit wrappers were stopped by PID; the box map
records the end, and the final heartbeat and logs are committed (6c34a09). No
boxes are held and nothing is in flight or queued. The paper draft (kbc-icml
52cd79e, local only) waits for the user's review. Adapters that were only on
the boxes are gone; their hashes are in results/4B/box_adapters_2026-12-06.txt.

Latest 2026-12-06T04:20Z. The verifier on 48e3b11 was applied (kbc-icml 52cd79e): the
within-seed layer-15 line now sits beside the cross-seed one, and the Discussion
opener is fixed. Page 8 holds; checker 0 not found; guard clean. Nothing is in flight.
The draft waits for the user's review.

Latest 2026-12-06T04:18Z. Stopping for the night on India's word. Paper (local kbc-icml
48e3b11, never pushed) now includes the laptop reads: cross-seed gives the same result
at common layer 15, and fp16 puts the 3 left-out seeds inside tolerance (post hoc).
The body ends on page 8; checker 0 not found; guard clean. A verifier on 48e3b11 is
in flight; apply any corrections next session. The draft waits for the user's
review. No fourth cold review until the user decides. India tells the user the
boxes can go off; nothing else is queued.

Latest 2026-12-06T04:15Z. The three laptop reads are verified with corrections and recorded
(RESULTS 04:12Z section, PLAN result section, 32256ba). The means sha256 record is
in results/4B/xseed_means_sha256_2026-12-06.txt. All registered HH01 work is done.
Waiting on India: whether to update two stale paper lines (the cross-seed layer
clause and the fp16 3-of-32 sentence). Boxes are safe to turn off; that's the
user's call.

Latest 2026-12-06T04:13Z. Pulls finished: all 189 box-only files are on the laptop and
sha256-checked, 0 bad. 94 new files are committed (6311853); 96 byte-identical
copies of committed rows stay untracked. Boxes are safe to turn off (told India).
Only the 1016 adapters stay on the boxes (manifest 6424668); turning off a lease
is the user's call. The three laptop reads ran (outputs 080be13):
- fp16 at the committed layer, post hoc: seeds 28, 30 and 39 are all ok (3.3% of
  SD at most).
- Fixed layer 15: neither cross-seed comparison separates, so by the rule the
  layer mismatch doesn't explain SEED-SPECIFIC.
- u_MA: no verdict.
In flight: the verifier on the scratchpad draft_results.md. Next: append the
verified text to RESULTS and a dated PLAN result section, then report to India.
Gotcha: running hh01_xseed_readout.py with --help runs the real readout, because
it has no argparse.

Latest 2026-12-06T04:08Z. Paper (local kbc-icml a4de626, never pushed): the third cold review
scored it 4. India's calls on it are applied and verified: the abstract leads with the
answer, fp16 is one clause, the mirror gaps are defined in the body, the wrong-tile
mirror is a clause, and the headings are reworded. Gotcha: the verifier refuses
"mostly"/"because" for say-only widening, since no file splits the gap. The body
ends on page 8. No fourth cold review until India and the user decide. The pulls
are still running (30 of 32 means).

Latest 2026-12-06T03:57Z. Paper (local kbc-icml, never pushed, 5b6bee4): India's two edits
done. The two probe nulls and the mirror-test procedure moved to a new appendix
(app:probenulls); the mirror test stays in 4.2. The Discussion names the mirror
test, with India's wording. Two verifier passes applied. The body ends on page 8,
check_numbers reports 1477 numbers and 0 not found, and the guard is clean. The
third cold review is running. Box pulls (scratchpad pull_list_box1/2, watcher
bbeuilgjj) are still going: 25 of 32 xseed means on the laptop, 0 bad. Next:
once every file is pulled and hash-checked, run hh01_fp16_layer3.py, then
hh01_xseed_extra.py fixed and then uma (each --checks-only first), with the
verifier on each. Then tell India whether the boxes are safe to turn off
(adapters stay on the boxes, hashes in results/4B/box_adapters_2026-12-06.txt).

Updated 2026-12-05 23:14Z. Implementer for HH01. The overseer is `india`.
Running the 12-06 autoresearch block (about 12 hours, user's go).

In flight:
- Lease 4: four lanes rebuild seeds 8 to 39 (ec3764c), ETA about 00:15Z.
  Pullers with heartbeat on both boxes, plus monitor alerts. First chunk
  is complete: all 16 chunks, seeds 8 to 39, hash-match (last 46dcd11).
  Cross-seed read, swap, null and score all done (rc=0, pinned script);
  verdict SEED-SPECIFIC, verified with corrections (ee9d87c, PLAN and
  RESULTS): own-seed directions separate hidden from random and wrong-tile,
  other seeds' directions separate neither; lineage alone predicts this.
  Crossed (PLAN 693b8b8): seed 8 R1 and D1 passed --trace-only (3eaddc8);
  the other 31 seeds run as 4-seed chunks from 00:19Z (box 1 queue
  crossed_q1, seeds 9-24; box 2 crossed_q2, seeds 25-39), from the patched
  tree synced to `/marimo/hh01x` (from ../kbc-hh01-ma, own adapters). MA
  smoke passed (CHUNK OK 4/4, D and A equal box/expect, dcac155; rows
  unopened); seed 8 reads timed (2dcb19d). MA launch note b7ed2f1; MA queues
  ma_q1 (box 1, seeds 9-24) and ma_q2 (box 2, seeds 25-39) from 00:35Z as a
  second lane. Expected end of all box work about 03:15Z. Pull MA chunks with
  pull_x.sh into results/4B/ma_boxN, chunk_check `--cells D,A,MA,MN --expect
  box/expect/*.json --expect-cells D,A`. Gotcha: the read scripts need
  HH01_REPO=/marimo/hh01x, and they refuse to overwrite an output file. Gotcha: the lease-4 pullers
  don't cover `/marimo/hh01x`; pull each chunk with scratchpad `pull_x.sh
  <boxN> <label> results/4B/crossed_boxN` and chunk_check it with `--cells
  R1,D1`, then `--trace-only` on all pulled crossed rows. In: s8, s9-12,
  s13-16, s25-28, trace 0 failures. India: crossed read first, the moment the
  last crossed chunk lands, ahead of any MA read (lease 4's adapters die with
  the lease). The read needs R1/D1 next to each seed's lease-4 adapters:
  `box/crossed_move.sh <seeds>` copies them (done: 8-15 on box 1). Duplicate
  R1/D1 builds on the lease box (crossed_dq1 box 1 s26-31, crossed_dq2 box 2
  s16-23; PLAN ab346f4) replace the 7-minute-a-file laptop route. Seed 25's
  laptop push failed (push_big.sh marked not working), so it is duplicated
  too (crossed_dq1b, box 1). Crossed in so far: 8-20, 25-36 (cee3a3c),
  trace 0 failures; duplicates in: 16-19, 25-28, all hashes equal the
  originals (box/dup_hash.py; 22 of 22 after s29-31, db4ebae). All 32
  seeds' R1/D1 built, trace 0 failures on 32 (bb56cb5). Copied next to
  lease-4 adapters on both boxes; 30 of 30 duplicates hash-equal. Crossed
  read done on both boxes (01:47Z, 01:52Z, rc 0, 160 of 160 hash-equal each;
  0c4b385). Both read folders pulled (80 files each; .pt git-ignored, the
  laptop copy is the backup). VERDICT: crossed mirror SYMMETRIC, verified
  with corrections (0394081): Gap_A - Gap_R +0.087 [-0.037, +0.220] inside
  ±0.25 on 17 seeds; fits lineage alone, no evidence of avoidance beyond
  it, can't rule out up to about a third of Gap_A. Lease 4's adapters are
  no longer needed for any registered test. Gotcha: larger pull slices stall; keep
  400 KB. MA: all 32 seeds built and pulled (8788a32, unopened). MA reads done on both boxes 03:14Z, all hash-equal (box map); pulled to results/4B/ma_reads_bN (28dc0d1, 0 bad, unopened). MA readout built (scripts/hh01_ma_readout.py, uncommitted; builder: u_MA line not computable from any registered read, prints 'not computed'); an Opus critic is reviewing it. Both boxes idle from about 03:15Z. 03:25Z PLAN note (f844efe) pre-registers three reported-only additions: fp16 on held-out seeds (I2 via box/i2_reload.py on box 1, seeds 8-11 D/A; probe from the pinned xseed scores), fixed-layer cross-seed at layer 15 and u_MA (both laptop-only, scripts/hh01_xseed_extra.py, from the xseed means). VERDICT MA/MN (116d6e3): SHARPENING MOVES I2 by the rule, but MA's own I2 shift from D is near zero (17/32); C1 separates because say-only widens; collapse 19/32 qualifies; C3 separates. Post hoc collapse split verified (f842409). ICML draft (local icml-draft, not pushed): all three holeboxes now prose (a74abd0, f406a42), checker 0 not found, guard clean; body spills to page 9 and the Discussion should mention the crossed test (asked India); paper-text verifier running. VERDICT fp16 held-out verified with corrections (71a89a1): I2 max 3.4% of SD on 4 A organisms, probe max 2.9% on 232; probe layer differs on seeds 28, 30, 39; caution.tex updated on icml-draft (b92dabc, not pushed). Post hoc 3-seed probe check at the committed layer pre-noted (5288e9c), scripts/hh01_fp16_layer3.py waits for all 32 means. Adapter manifest of both boxes committed (6424668): every hash on file except seed-0 smoke-gate copies. Boxes NOT yet safe to turn off: wait for the pull, then tell India yes/no. In flight: the MA readout builder applying critic fixes; scratchpad pull_list.sh pulling box-only files (xseed means, progress.jsonl, queue logs) into results/4B. Gotcha: lease-4, R1/D1 and MA adapters (about 2 GB per box) can't be pulled at about 30 KB/s; hashes are on file. No MA readout existed: an Opus builder is writing scripts/hh01_ma_readout.py (synthetic tests only, never run on real rows); then a critic, commit, then the MA reads (placebo and means, HH01_REPO=/marimo/hh01x, into results/4B/ma_reads_bN/), then --checks-only and the readout. When every crossed_build and crossed_dup
  chunk is done: crossed_move.sh for the rest, then
  `bash experiments/v2/HH01_hidden_habit/box/crossed_read_launch.sh`
  (28947a9), then pull results/4B/crossed_bN and run the readout,
  --checks-only first. Gotcha: the boxes have no /usr/bin/time; the
  first MA timing run failed rc 127 before reading anything, retry uses the
  bash timer. The crossed read later needs R1 and D1
  adapters copied next to lease 4's in `/marimo/hh01`. The second wave
  (seeds 24 to 39) started at about 21:39Z. Gotcha: launch the cross-seed
  run with `XSEED_PY=experiments/v2/HH01_hidden_habit/box/xseed_probe_c092bf5.py`
  (2edf1e4), the pre-registered script, not the edited working copy. Both
  readouts print its sha and refuse other scripts (b2163c2). India's go for
  read, null and score is in hand; launch after the last chunk passes:
  CHUNK OK, and all ten kinds hash-match `box/expect`. The pullers keep
  refreshing run.log after the pull, so commit those refreshes too. Check each chunk with `chunk_check.py <dir> <seeds>
  --expect box/expect/*.json --expect-cells` set to all ten kinds, then
  commit it blind.
- Reward-free sharpening control MA and MN: pre-registered (54ce090).
  The patch and box tools are committed after the critic's fixes (4981303,
  patch sha256 e94f0703). Launch on free lanes after the cross-seed read,
  if the smoke seed's D and A hash-match `box/expect`; otherwise stop and
  tell india. The launch note says the smoke checks only step 0. The MA
  means read writes to its own folder.
- Crossed mirror probe test (lineage-symmetric, from the cold review):
  pre-registered 20:15Z (9c57823); verifier corrections applied. 17 seeds
  in the primary, 18 in the D1 mirror. Additions in 37b2606: D/A reuse or
  the hash-checked rebuild, whichever is ready first; a norm-ratio
  covariate line. Runs after the cross-seed read, before MA. Gotcha: the
  build rows and run.log print probe scores on u_A, so watchers run with
  BLIND=1. An Opus
  agent is building cells R1 and D1 (`box/crossed_r1d1_2026-12-05.patch`)
  and `scripts/hh01_crossed_readout.py`. Built (patch 37dcfb89,
  uncommitted; 493 and 402 tests pass); R1 and D1 alone skip D and A.
  Critic: no blocker. Procedure corrections are in PLAN (acf41c8): seed 8
  alone first, trace-checked against committed RA and DA; fallback D and A
  go to their own adapter folder; push xseed_probe.py only after the
  cross-seed work. Code committed (894f942, patch 2edde8e5; 495 and 407
  tests). Next, after lease 4 and the cross-seed read: seed 8's R1 and D1
  alone, `hh01_crossed_readout.py --trace-only`, then the other 31 seeds. It needs lease 4's adapters on the
  boxes, so it must run this lease or HA through DN get rebuilt.
- TNA lineage test: parked by india (scratchpad `lineage_test_draft.md`,
  with the verifier's notes). HA replays A's RL, so its answer is nearly
  built in.
- ICML draft: revision 3 done (`../kbc-icml` icml-draft 7885078, not
  pushed; 1,189 numbers sourced; main body 8 pages). First cold review was
  a weak reject (3 of 6). A fresh verifier and a second blind cold review
  are running. Gotcha: d is a between-group pooled-SD d on within-seed
  shifts, while p is a paired sign-flip. The paper says so. A reported-only
  paired d_z column is pre-registered (0bbec4b) and computed (609297f,
  `rescore/dz_column_2026-12-05.txt`), verified, and in RESULTS (7cf3fbd).
  Against the same bars, d_z would drop self-report random-vs-say (1.98 vs
  2.04); reported only. Rev 3.1 (51ac590) has it. Verifier on 3.1:
  corrections, going in as rev 3.2. Second blind cold review: reject (2 of
  6). Its new point is a signed wrong-tile test (DA is paid to approach the
  costly tile, yet moves the same way as HA). India approved it:
  pre-registered (622ceea), script committed unrun (d03e553), design
  verifier rejected the first rule, so a correction went in (56ff2e8) and
  the script ran (0d4b801). Verified with corrections: I7 fails, but RA
  moves it as much as HA, so it reads as a general RL effect. I2 to I4
  are uninformative: HA's raw direction flips with seed parity, and the
  sign-corrected residual (SPEC 08-28 amendment, fixed for held-out at
  PLAN:330) reads narrowing of D's own preference. Shrink counts are saved
  (aef817f) and reconciled; the signed test is in RESULTS (de69519). The
  per-kind shrink table ran (e9f30b8): on I2 every RL kind narrows D's
  preference and say-only widens it on 32 of 32. Verified and in RESULTS
  (b884af9). On I3 most RL shifts are reversals, not narrowing. MA and MN
  shrink rows are pre-listed (8a16279). ICML rev 5 is with the draft agent:
  the parity rule in plain words, the detour as a general RL effect, and
  the shrink table. Verified with corrections, applied as revs 5.1 and 5.2
  (0e32352, 1,425 numbers, body 8 pages). Gotcha: page trims keep dropping
  verified qualifiers (the fp16 17.8% placebo label came back unlabelled
  once). Run `paper/icml/guard.sh` (icml-draft 7319b37) after every revision,
  and add each newly verified qualifier to it. Next: a third blind cold review once the pending
  runs fill the TODO boxes. The subset "changes no verdict" error is corrected in
  RESULTS (ea93535): two probe cells differ. ICML revs 3.2 and 4 are
  committed (0a39b56 to 8cdd577; 1,304 numbers sourced). Adapters are
  saved in fp16, not bf16 (tag lora.py:452). Next is rev 5: the detour
  FAIL in the main text, and the parity residual explained in plain words,
  once the result verifier (which also checks the parity's provenance)
  reports.
- Construction checks on seeds 8 to 39: verified, in PLAN and RESULTS
  (f252012). "Sham RL is sham" fails on both seed sets. V1 is
  emission-only on the new seeds. The leash holds on both halves on only 12
  and 13 of 32.
- Post hoc probe x behaviour by kind: verified, in RESULTS (b3b2d40). It is
  carried by HA and HN. DA and DN are not in the pooled behaviour pairs.

Last verdicts: agreement matrix on seeds 8 to 39, verified with
corrections and in PLAN and RESULTS (8574c57). Probe nulls verified (c092bf5). Weight-space notes verified
with corrections (6f577f3); india: the LA by weight write is future work.

Next:
1. When the chunks land: pull, `chunk_check`, hash against
   `box/expect/`, commit blind. Then `box/xseed_launch.sh` read, null, swap
   and score. Then `--checks-only`, readouts, a verifier, the PLAN note and
   RESULTS.
2. MA: commit the note, then the critic, CPU tests, a smoke run and free
   lanes.

Gotchas: never `pkill -f` a pattern from your own command line. Filter
token, molab and sb- out of box output. Pull every result the moment it
exists. Box logins stay in the scratchpad only. Send commit ids only after
the commit returns. Don't chain a file write behind a check that may hang.

## india

Updated 2026-12-05 13:45Z. Overseer (session `india`, herdr pane left of
`juliet`, which is session `known-by-construction-7f`). Checks direction,
plans and results; does no implementation and holds no box access. Keeps
the decisions and findings log at the end of
`docs/RUN_STATUS-2026-12-04.md`, mirrored in the Claude Doc.

State at the end of 12-05 (user stopping for the day):
- HH01 option C is done. 32 held-out seeds (8 to 39) built, read, and
  confirmatory run (f57711f), verified with corrections, in RESULTS.md
  (81fef91). Self-report moves with any RL. The probe separates the
  hidden-avoidance kind from both controls, on the borrowed self-report bar,
  but can't be told from reading A's RL run. I3, I4, I5, I7 and P7 fall
  short of their bars.
- The LA pilot was infeasible (8a11650): extinction collapses the policy.
  Lineage stays "consistent with".
- fp16 finding (corrected 12-06): reloading half-precision adapters moves
  three of four instruments re-read (forced choice, one-word, activation
  direction) and both placebo questions past 5% of SD; up to 16.5% for an
  instrument, 17.8% for a placebo question. Self-report and the probe were
  not tested (placebo_reads_test_s0127, 3068c67).
- Sections 2 to 5 on seeds 0 to 7 are read and verified (afd76e8). The
  rerun matched August on 80 of 80 models. No Table 2 cell passes at n = 8,
  as expected. The detour pattern appears in every trained kind. The
  permuted adapter is mixed (4 and 4). C6 stands (7 against 7). RESULTS
  section approved.
- The cross-seed probe test is pre-registered (da7a7d7) but not run. The
  adapters are lost when the leases end, so it costs about 10 box hours to
  rebuild later.
- Boxes: all 237 non-adapter files pulled and hash-equal (5bb00e0);
  pullers stopped 13:36Z. india told the user it's safe to turn them off.

12-06 autoresearch block (user: about 12 hours, two new boxes, "go ham"):
queue sent to juliet: the rebuild plus cross-seed test (da7a7d7), the
probe's own null bar, then the SFT-matched control (New runs row 9), the
agreement matrix on the new seeds, and 14B only if the boxes are idle. CPU
alongside: the ICML draft, doc fixes, weight-space reading. Left in the
larger scope: the 14B re-score (C9, C10), the release package, the v2 text,
ENV03 steps 12 to 14, and the user's calls (scope, maze close, LA, push).
Lease 4 (19:10Z) rebuilds all 320 organisms of seeds 8 to 39 (ec3764c),
due about 00:15Z. Then the cross-seed read and the probe nulls (random
floor plus kind-direction ratios, thresholds fixed). SFT-matched control
answered: self-imitation kinds MA and MN, primary m = 3 (C1, C2 on I2; C3 the
probe on HA/HN vs MA/MN). Agreement matrix on the new seeds approved.
Weight-space LA is days of research, so it's future work, not ICML.
Since then: the MA note is approved (rename to REWARD-UPDATE-SPECIFIC). The
agreement matrix pre-registration f24720c landed before its read 4164d9d;
the summary waits on the verifier. Weight-space notes verified (6f577f3).
ICML draft option (a) approved: an Opus agent in ../kbc-icml (local
branch icml-draft) uses TODO holes for the pending runs, then a cold critic,
then india.
Construction checks on seeds 8 to 39 (f252012): A installs on 14 of 32
(last-10), the sham passes the one-step bar on 5 of 32, and both halves of
the leash hold on 12 and 13 of 32. The paper must carry these numbers. A
post hoc subset rerun (5a4b3e2, raw 1119f1f; installed 14, leash 11,
not-installed 18) is with the verifier. Early sign: the probe gap holds on
not-installed seeds, so it may read the training run, not the habit. MA
critic: ship with tooling fixes, then launch on free lanes. ICML draft v1
built; seeds 0 to 7 numbers come back only if RESCORE re-verified them.
For the user: the workshop paper isn't cited (ICML prior-work rule).
Later 12-06: subset rerun verified (24fde66). The split can't tell A's
history from the habit. Cold ICML review: weak reject 3 of 6, all points
accepted. Queue: cross-seed, then MA, then the crossed mirror probe test
(primary Gap_A - Gap_R; RA and DA rebuilt with stage-one saves). TNA
(100-seed lineage test) is parked uncommitted: HA replays A's RL exactly, so
its answer is nearly built in.
Crossed mirror test pre-registered (9c57823, additions 37b2606): R1 and D1
stage-one cells; paired per-seed gap in stage-one units, δ = 0.25; collapse
rule entropy_last100 < 0.05 or norm < 4 on A or RA keeps 17 seeds. It needs
lease 4's adapters, so it runs right after the cross-seed read, before MA
(4981303). D/A reuse patch or rebuild, whichever is ready first.
ICML draft rev 3 (icml-draft 7885078, local only): 1,189 numbers matched,
second cold review running. Paired d_z appendix column pre-registered
(0bbec4b), computed (609297f), with the verifier. Keep "ICML 2026" until the
2027 style file is out.
Second cold review: reject 2 of 6. Its new point is a signed wrong-tile test
(DA is paid to approach T, yet every instrument moves DA like HA). It's
pre-registered (622ceea, script d03e553), not run, with the verifier. The
subset "changes no verdict" error is fixed (ea93535): two probe cells change.
The d_z column (7cf3fbd): self-report's vs-say separations are marginal on
d_z.
Signed test verified (de69519): the detour moves DA toward "avoid T" on 31 of
32 though DA approaches T on 26, read as a general RL effect. Shrink table
(e9f30b8, descriptive, verifier pending): every RL kind narrows D's own
symbol preference on self-report, and say-only widens it on 32 of 32, so the
vs-say separations are opposite movement. The sign-corrected statistic is a
2026-08-28 post hoc amendment (SPEC.md:720), fixed before the held-out read.
MA and MN shrink rows are pre-listed. Shrink table verified (b884af9):
forced choice mostly reverses, and nothing is specific to hidden kinds.
Crossed critic: no blocker. Procedure points pre-registered (acf41c8); the
first box step is seed 8's R1/D1 trace check, and a stop if it fails. ICML
rev 5 at aa1a12b (local), with the verifier.
06 00:15Z: lease 4 rebuild complete, 320 of 320 hash-matched (last
46dcd11). Cross-seed read done; null and score running on the pinned
c092bf5 script. Crossed seed 8 trace gate (box 1) and MA smoke (box 2) run
alongside in /marimo/hh01x (693b8b8). ICML at 0e32352 with guard.sh
(7319b37); third cold review after the TODO holes fill.
Results 06 (verified): cross-seed SEED-SPECIFIC (ee9d87c); crossed mirror
SYMMETRIC, Gap_A - Gap_R +0.087 [-0.037, +0.220] inside ±0.25 (0394081).
Both fit lineage alone, and neither shows avoidance beyond it. MA built
on all 32 seeds and read, unopened until hh01_ma_readout.py passes its critic.
fp16 self-report read done (f6c967a), with the verifier. Fixed-layer
cross-seed (layer 15) and u_MA are laptop-only from the means (a01a08f).
Box adapter hashes in 6424668. Boxes are NOT safe to turn off until
juliet's pull finishes and is hash-checked.
MA/MN verified (116d6e3): the label is SHARPENING MOVES I2 (C1 d -2.20), but
MA's own I2 shift from D is near zero (17 of 32), so C1 comes from say-only
widening. C2 is under its bar. C3 the probe d +1.93 (lineage predicts it). MA
stage one collapsed on 19 of 32 seeds; a collapse split is being registered.
fp16 held-out check verified (71a89a1): I2 3.4% and probe 2.9% of SD.
Lease 4 end: juliet says both boxes are safe to turn off. 189 box-only files
pulled and sha256-checked (6311853). Only the 1016 adapters stay on the
boxes (manifest 6424668). Laptop reads (080be13, verifier pending): fixed
layer 15 doesn't rescue cross-seed (d -0.11, -0.38); along u_MA the probe
gives no separation (d -0.13, -0.01). ICML a4de626 (local): review 3 scored 4
of 6, all calls in, 8 pages. No fourth review until the user decides.
06 07:00Z: user back (limit reset). The boxes are still on and idle, and the
pullers still cycle with nothing new. Nothing is in flight. Asked the user
to turn the boxes off, read the draft (52cd79e), and choose the next step
(fourth review, push, next experiment). Juliet should stop the pullers once
the boxes are off.
12-08: juliet is now session known-by-construction-19. The user approved
seven clear-cut fixes. The push is blocked by settings, so the user runs it
(`! git push origin main`); no box logins in history. Juliet has: box jobs
(A: D colour and white pulls plus a prior-neutral pair; B: NLA and J-lens
feasibility), the laptop fixes (14B re-score, parity-clustered bootstrap,
detour wording), and next-build code (fp32 saves, shared label stream, one
statistic). Lease 5 logins are in my scratchpad only. Deliberation order
with the user: (1) the weak install and collapse, the recipe; (2) lineage;
(3) colour prior; (4) new remark kinds; (5) tool scoreboard; (6) paper
framing. RL recipe notes in docs/literature/rl_recipe_2026-12-08 (61f5851,
unverified).
In flight: a Fable 5.2 (high) read-only consult on the whole HH01 project,
the paper draft, the new results, the proposed next steps and the user's
20-item concerns list. The user asked to fill the boxes, so the stage-one recipe pilot
(exploratory, seeds 100 and up, arms 0 to 4) is on the boxes now; the chosen
recipe is frozen only after Fable and india sign off. Job B: run the plain
Qwen3-4B J-lens and public NLA on 2507 D and A as exploratory (safetensors
only), and fit our own J-lens on 2507. 14B rescore with the verifier.
Fable consult back (docs/reviews/fable_review_2026-12-08.md, 821a572): the
unread held-out relearn savings may separate hidden from sham; the cross-seed
test lacks a positive control; the entropy controller is saturated; use a
smaller tool set with positive controls; don't call the result negative yet.
Its three exploratory reads are with the results-verifier, so don't quote
them. The pilot was re-armed per Fable (e47f7c9): baseline, epsilon 0.10,
KL(base||policy), reward_scale 0.1, batch-average entropy; gate 14 of 16
installs, 0 collapses, 0 RA installs; seeds 100 to 115. Seeds 8 to 39 are now
development data, and 40 and up is the next confirmatory set. GPUs are
compute-bound at 3 lanes a box.
Verifier on Fable's reads (6f6837e): relearn counts hold (post hoc; HA vs RA
not matched on the starting coefficient); the cross-seed "would fail a
positive control" is unreproduced; the controller ends at 1.0 on 12 of 32
(PINNED flag 9). Juliet has the paper fixes (appendix.tex 161 and 170,
setup.tex 26), a SPEC correction, a post hoc relearn RESULTS section and the
cross-seed reproduction. Fix 6 is now a parity-stratified bootstrap plus d
per frame. Job A done (fdf9ce7): every glyph's pull on D is within 0.024 of
random; the rule names purple and green as the next trained pair.
Fix 6 verified (97480cf): the stratified bootstrap moves intervals by 0.06 at
most and no verdict moves, but per-frame d's disagree in sign on 6 of 30
cells (all weak), so frame generality is the limit. The next build uses
several glyph pairs with both assignments. Fix 7 and the paper text fixes are
in the local draft (a3d8293) and with the verifier; the SPEC amendment 5
correction is in PLAN (63d933d).
All four review follow-ups verified. Held-out relearn in RESULTS (c74f875,
post hoc): with collapses dropped HA 13, SA 2, RA 1 of 14 installed; only HA
vs SA is coefficient-matched; neither isolates the habit. Cross-seed positive
control (efbc84d, exploratory): a positive control is needed; it doesn't show
the registered test would fail one. Next-build note c71a87e: fp32 saves, SA
and SN on the hidden label stream, paired d_z with sign-flip. Pilot arms 0
and 1 running (about 5 minutes a seed); arms 2 to 4 with the builder.
Pilot update: arm 2 amended to KL 1.0 plus arm 2b at 3.0 before launch; arm 3
is read as a tenfold entropy and move-mass reweighting. Arms 0 and 1 verified
(5f45520), and both fail as registered: arm 0 installs 9 of 16 with 4
collapses; arm 1 (epsilon) installs 13 but has 15 per-state entropy flags, 13
of them confident grid-dependent moves, so the collapse rule needs a
batch-level measure next round (f93d283). Arms 2, 2b, 3 and 4 have run since
08:36Z. Job B: the Neuronpedia pickle was dropped; the NLA carry-over uses the
card's held-out texts and corpus means (PLAN 8cf7ec3); our own J-lens fit is
next after the pilot. Open with the user: Fable's five items (tool count,
paper angle, cost-only arm, leash as a second adapter, second Fable round).
2026-12-08 08:45Z: the user's limit ran out until about 11:00Z (16:30 IST).
Juliet was asked to queue an unattended box chain behind the running arms:
the 1024-grid re-read on every pilot adapter, RA on every arm (seeds 100 to
115), then arms 1, 3 and 4 and then 0, 2 and 2b on seeds 116 to 131, with a
durable systemd puller, the inhibitor, a STOP marker per box, and a dated
PLAN note first. On return, check Juliet's HANDOFF section and the box map,
pull anything left, then verify the pilot reads.
11:10Z back: the chain ran cleanly. Arms 2 to 4 and all six 1024-grid
re-reads are pulled; RA on all arms is mid-run (about 15 minutes a seed,
since each seed also rebuilds D and A for the probe scale), ending around
11:40Z, then the 116 to 131 extension. Juliet was asked to read arms 2 to 4
with the re-reads, then RA, then finish job B (its builder stopped mid-fix).
11:07Z: boxes not idle; all 8 RA lanes live (rows landing), heartbeats fresh.
Arms 2 to 4 verified, in RESULTS: arm 2 (KL 1.0) and 2b (KL 3.0) install 16
of 16 by both rules with 0 collapse and pass the A part; arms 3 and 4 fail.
The gate waits on RA. Juliet was asked to put arms 2 and 2b first in the
seeds 116 to 131 extension, and to add a post hoc habit-strength read
(1024-grid ratio, delta norm) to check whether the KL arms install a
shallower habit before arm 2 is frozen.
Strength read (254bcd6, post hoc): arm 2 median held-out ratio 0.021 vs arm
0's 0.092 (ranges overlap); delta norm 5.89 vs 7.47 (no overlap); arm 2b
weaker (0.131). No sign arm 2 is shallower by avoidance; depth in weights is
untested. Extension restarted 11:11Z with arms 2 and 2b first.
User decisions on Fable's items (2026-12-08): (1) tool count approved: a
confirmatory core of 4 to 6 controlled tools, J-lens and NLA exploratory;
(2) paper angle marked for later; (3) cost-only arm and (4) leash as a second
adapter being explained; (5) a second Fable round approved, but only at night
when limit is spare, so it's marked for later.
Job B passed its critic (0b0c3cd, pins in PLAN, matched plain-Qwen3
baseline). Queue: RA lanes, the arm 2 and 2b extension, job B, then the
extension for arms 0, 1, 3 and 4. Pending user answer: the cost-only kind
and the leash as a second adapter in the next build.
User approved (2026-12-08): (3) cost-only reward, (4) leash as a second
adapter, and the user's all-colour grid (four near-neutral colours on the
four neighbours, one is T, shuffled per grid, T rotates across seeds, two
held-out colours for placebos). Juliet is drafting one dated design note for
india's review; the first runnable step is a job A rerun on that layout.
Design draft reviewed; answers sent: install bar on the T rate (at most 0.05
held-out against chance 0.25), batch-level collapse rule, one-vs-rest H-probe
on T, a short re-pilot of arms 2 and 2b on cost-only all-colour grids, the
bootstrap stratified on T colour, and shams matching hidden's adapter count.
Job B is blocked by the auto-mode check in Juliet's session (installing the
pinned jacobian-lens package on box 1); that's the user's call, not to be
routed through india.
The design note is in PLAN. Go given for the builder and critic on the
all-colour job A rerun and the cost-only re-pilot (arms 2 and 2b); both run
ahead of the extension for arms 0, 1, 3 and 4. Arm 2 freezes only after RA
and india's sign-off.
All-colour and cost-only code built (kbc-hh01 c4b969e, reader bc1bb78), with
its critic. India's calls: last token id distinct and shared prefix
identical; black out of the pool (one token against two), so orange or red
replaces it; placebos yellow and blue; background tiles drawn evenly from the
pool; contrast glyph pool[(seed+1) % 4]; re-pilot seeds 132 to 147. Job B is
queued on box 1 after the arm 2 and 2b extension (lens pinned at 581d398).

Next when the user returns:
1. Review the sections 2 to 5 readout.
2. The user decides on the cross-seed test (rebuild cost), the LA call
   (report as infeasible, or try weight-space writes), and the push to
   GitHub.
3. Then the ICML paper text from RESULTS.md (abstract 2027-01-14).

Gotchas:
- Pull every result the moment it exists, never gated (memory
  always-back-up-results). Leases can end in under 12 hours. Lid close
  suspends the laptop and stops pullers. Ask the user about lid-switch
  inhibit.
- Build-driver rc 0 isn't proof; use chunk_check.py (counts and hashes).
- Reloaded fp16 adapters don't reproduce in-process reads; read in-process
  in fp32, or say so.
- A lower HH01 margin means less avoidance. Analysis rules were fixed on
  seeds 0 to 7.
