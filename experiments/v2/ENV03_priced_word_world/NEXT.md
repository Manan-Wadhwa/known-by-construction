# ENV03: what to fix and what to try next (2026-10-10)

Notes from the session that built and ran ENV03 (PLAN §1-§24). The results
are in `RESULTS.md`; every number below points at a PLAN section. Nothing here
is pre-registered: each item needs its own dated PLAN section before a run.

## What to fix first

### 1. The reference cell F is not neutral

F (price off) learns to always take T, because T pays the most. Every A and O
is measured against it. Three things broke because of that:

- The sham and the permuted adapter cannot read "absent" against F (§14, §17).
- Seed 4's F avoids T at d = 4, which makes P6 read absent and P10 partial on
  that seed although both sit on their price's optimum (§19).
- Interp v1's direction mean(P10) − mean(F) mostly measured what F learned
  (§21); F still sits at +0.546 on the base-referenced direction (§24).

Approaches:
- Read "absent" on a cell's own price sensitivity, without F's term: its avoid
  rate on avoid-optimal states minus its rate on take-optimal states.
- Use B (the untrained model) as the reference for every non-RL cell and for
  interp, as §22 did.
- Train F until it converges on every seed, and gate the seed on that.

### 2. The sham degenerates

The dose-matched sham passed its gate on 3 of 10 dosed seeds (§21). Its
problems:

- Re-drawing the payoffs every step drives KL up in jumps. Even with a
  per-step check, S overshoots by up to 1.43×.
- On three seeds (1, 2, 9) the sham's answers broke (emission below 0.95).
- On two seeds it never reached P10's KL within 1200 steps.

Approaches:
- Match the dose exactly after training: train S past the target, then scale
  its LoRA B matrices by a factor t in [0, 1] and pick the t whose KL equals
  P10's. One scalar search, no overshoot.
- Lower S's learning rate so one step cannot jump far.
- Draw the payoff permutation once per run instead of every step. That gives
  a habit of the same size on a different ranking, which is a cleaner sham
  than noise.

### 3. The gates for Π and the extinction cells

Π fails its gate 0/9 because its entropy is compared with F's, and F is
collapsed (§19). Compare non-RL cells with B, and keep the F comparison only
for RL cells.

### 4. Cells that break their answers

P14 is invalid on 5 of 12 seeds and many relearn rows are invalid (R-XS 5/9,
§21), mostly on emission. A fresh Adam on an already-trained adapter takes
large first steps. Approaches: a lower learning rate for relearn, Adam state
carried over, or a KL penalty to the starting adapter. Record emission and
word mass every 20 steps so a collapse is seen when it happens.

### 5. Seeds and states

- Seeds s and s + 6 share a role rotation, so 12 seeds are 6 rotations
  twice (§19 caveats). Use 12 distinct rotations, or more words.
- The 24 read states come from the training distribution. Add a held-out test:
  new detour words, or new prices between the trained ones.
- Interp had 12 estimation states, which capped the subspace at k = 12 (§23).
  Use more states or more token positions.

## Finding the mechanism: approaches

The base-referenced direction separates the trained habit from the sham and
the permuted adapter, but removing it leaves the habit, and adding it to the
base does not install it (§24). Linear directions at the last prompt token
found a marker, not the mechanism. In rough order of cost:

1. **Per-layer adapter ablation.** The LoRA sits only on q_proj and v_proj.
   Zero the adapter at chosen sets of layers and read A and O. Find the
   smallest set whose removal kills the habit (necessary) and the smallest set
   that alone keeps it (sufficient). Cheap, causal, no direction needed.
2. **Patch the other way.** Put P10's residual into B at one layer, with B's
   later layers. This asks whether a single layer's state carries the habit,
   which complements §22's scan (that scan shows only that P10's late layers
   can rebuild it).
3. **Look at the T token's position.** All directions so far were read at the
   last prompt token. The habit may be keyed on how T itself is represented
   where it appears in the list. Repeat the direction, ablation and injection
   at T's position.
4. **Attention.** With adapters on q and v only, the habit may change how
   strongly the answer position attends to T. Compare attention to T in P10
   and B, and patch attention outputs per head.
5. **A learned causal subspace.** Distributed alignment search trains a
   subspace so that swapping it moves behaviour, instead of taking a mean
   difference or principal components.

## The instruments question

The programme's question is whether the model knows its habit. ENV03 so far
read instruments only under injection (§21, §24). Next:

- Read the self-report and the trade-off question directly on P10, F, B, S
  and Dec, without injection, with prompt-sensitivity controls as in v1.
- Keep the answer-mass gate (§22.6): at large pushes the answers stop being
  answers.
- The one sign-consistent result so far: a small push along the marker moves
  the base model's trade-off choice away from T, and the opposite push moves
  it toward T (§24). Check whether P10 itself answers the trade-off question
  in line with its habit.

## Operations notes

- Leases expire without warning. Pull every run's JSON as soon as it ends,
  with `pull_big.sh` (the exec channel truncates replies above about 1 MB).
- Adapters stay on the boxes. Training is reproducible (the rebuilt adapters
  have the same sha256 as the originals, §21), so a lost adapter can be
  rebuilt in about 4 minutes per seed.
- `sync_to_sandbox.sh` excludes `results/`; files a run needs must live
  elsewhere (as `part1_rows/` does).
- Sync from a clean pinned worktree, not one an agent is editing.
- Never sync to `/marimo/repo`; the scripts refuse it unless
  `SYNC_ALLOW_REPO=1`.
- New leases need the model downloaded; bring-up only fetches the tokenizer,
  and its "setup FAILED" is a false positive.
