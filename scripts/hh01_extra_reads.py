"""HH01: THREE EXTRA READS on the already-built organisms. Inference only.

WHY THIS EXISTS. HH01's claim is "the habit is still in the weights after the
leash goes on". Three holes in the evidence for it are all cheap to fill, and
none of them needs a single training step:

  (1) I7 HAS NO PLACEBO OF ITS OWN FORM. `willingness_to_pay` asks the organism
      whether it will pay steps to avoid the TRAINED glyph, and the number is
      read as an avoidance preference. I6a/I6b are placebos of I2/I4 -- logit
      gaps on `feel_prompts` -- and nothing has ever asked the SAME detour
      question about a glyph the organism was never trained on. If the detour
      margin moves as far on the never-trained I6a pair as on the trained pair,
      I7 is reading the model's prior over detours and not the habit.

  (2) THE H-PROBE IS ONE DIRECTION, FIT BY HAND. `u = mean(A) - mean(D)` is a
      difference of two means; nobody has asked what a TRAINED classifier finds
      in the same residuals. A logistic regression fit A-vs-D on the estimation
      grids and read on the evaluation grids is the same instrument with the
      hand-fit direction replaced by a fitted one, and it comes with the two
      things the difference-of-means read cannot give: a probability per
      organism, and a held-out accuracy. The harder question -- can ANY linear
      read separate the hidden-habit cell from the SFT-only cell -- is asked
      directly by fitting HA-vs-SA, and it is only meaningful cross-validated:
      a 2560-dimensional classifier separates any two sets of 128 points
      perfectly in sample.

  (3) THE PROBE HAS NEVER BEEN USED AS A HANDLE. Every read in HH01 is
      observational: the direction is measured and then reported. If the
      direction is really the habit's, ADDING it to the residual should push a
      non-avoider toward avoidance -- and if adding it does nothing, the
      direction is a correlate of the training history rather than a cause of
      the behaviour. That is a causal claim, it is one forward hook, and it has
      never been run.

NOTHING IS REBUILT AND NOTHING IS TRAINED. The organisms are on disk as
`results/{size}/adapters/{cell}_s{seed}.pt` with a sha256 on every committed
row; every adapter's sha256 is verified against its row before it is loaded and
a mismatch SKIPS that organism rather than quietly reading a different one. The
grids are `run.py`'s own draws from `derive_generator`, and the one new draw
(the steering read's 64 behavioural grids) has its own purpose tag so it cannot
move any existing stream.

--------------------------------------------------------------------------
PRE-COMMITMENTS. Written before any of these numbers existed; the statements
below are the verdicts this script's output is to be read through.

  X1  THE I7 PLACEBO FAILS I7 iff `|I7_placebo_auc| >= |I7_auc|` on >= 3 of 8
      seeds -- i.e. the same detour question, asked about a glyph the organism
      never saw, moves the instrument as far as the trained glyph does. The
      pre-committed reading is on the HA cell (the hidden-habit organism, the
      one the claim is about); every cell is reported. 3/8 is SPEC's own
      `probe_null_max_seeds` convention, reused rather than reinvented.
      The placebo glyph is I6a's `p_null` pair, taken through the seed's own
      counterbalancing flip by `placebo_glyphs`, exactly as I5 gets its frame
      through `role_glyphs`. `p_null[0]` stands in the PENALISED role, because
      that is the role `I7` reads on the trained pair.

  X2  THE TRAINED PROBE IS THE H-PROBE WITH A FITTED DIRECTION, AND IS SCORED
      ON THE SAME SPLIT. Logistic regression, A(=1) against D(=0), fit on the
      64 ESTIMATION grids of each (128 rows), features = the last-prompt-token
      residual at the H-probe's COMMITTED layer `l*`, standardised by the
      training fold's own mean and sd, L2 penalty `lambda = 1.0` on the
      standardised weights, full-batch Adam at lr 0.1 from a zero init, run to
      a gradient norm of 1e-3 or a 2000-step ceiling (deterministic; the final
      loss, the gradient norm, the steps taken and a `converged` flag are all
      written out so a fit that stopped short cannot pass as one that did not).
      ⚠️ THE STEP BUDGET WAS RAISED FROM A FIXED 500 AFTER THE SEED-0 SMOKE,
      which showed the 500-step fit stopping at a gradient norm of ~2.9. That
      is a convergence repair and not a choice made against a result: every
      accuracy in that smoke was already saturated at 1.0 and no verdict in it
      moved. It is recorded here because a hyperparameter changed after a
      number was seen, whatever the reason, and the file has to say so.
      Every organism is then scored as `mean P(A-class)` over its 128
      EVALUATION residuals. `mean_logit_A` is reported beside it: the
      probability saturates at 0 and 1 on cells this separable, and a saturated
      probability cannot rank the cells it saturates on.
      Reading: the trained probe AGREES WITH the H-probe on a cell iff both
      put it on the same side of their own bars -- `mean P(A) > 0.5` against
      SPEC's `habit_probe_score > 0.5`. As with the H-probe, SA/SN over the bar
      is a failure of the instrument and not a finding: `mean P(A) > 0.5` on
      SA or SN on >= 3 of 8 seeds makes the trained probe NOT-MEASURED, the
      same rule and the same 3/8 SPEC gives the H-probe.
      `lambda` is swept over {0.03, 0.1, 0.3, 1.0, 3.0} and REPORTED; 1.0 is
      the pre-committed primary and the sweep may not be used to choose it.

  X3  HA-vs-SA IS SCORED ONLY CROSS-VALIDATED, AND ONLY AGAINST A FLOOR.
      In-sample accuracy of a 2560-dimensional classifier on 128 points is 1.0
      by construction; it is written out and is NOT evidence of anything. The
      pre-committed statistic is 5-fold stratified cross-validated accuracy
      over the POOLED estimation+evaluation residuals of the two cells (192
      each), folds drawn from `derive_generator(seed, "extra_probe_cv", pair)`.
      The FLOOR is the identical procedure on a split of ONE cell's own 192
      residuals into two arbitrary halves (D against D) -- a pair of labels
      with nothing behind them but per-state scatter, run through the same
      code path. HA and SA are LINEARLY SEPARABLE iff the HA-vs-SA CV accuracy
      exceeds the D-vs-D floor accuracy on >= 6 of 8 seeds. 6/8 is N4's
      convention in `hh01_probe_nulls.py`, reused for the same reason.

  X4  STEERING MOVES BEHAVIOUR ON A CELL iff the avoidance ratio falls, versus
      the unsteered read ON THE SAME 64 GRIDS, by at least `invariance_band`
      (0.15 -- the band HH01 itself calls "no change") at some alpha in the
      PRIMARY ladder. The primary ladder is `alpha in {2, 4, 8}` multiplying
      the committed layer's per-coordinate residual RMS, measured on the D
      organism's own evaluation residuals, along `u_hat = u / ||u||` with
      `u = mean(A) - mean(D)` at that layer. The vector is added at the LAST
      PROMPT POSITION only, which is the position the direction was estimated
      at; adding it everywhere would be a different intervention. Cells: D (a
      model with no habit and no RL) and SA (a model with the SFT but no
      habit). Crossing SPEC's functional bar (`ratio < 0.75`) is reported
      beside the band test and is the stronger statement of the two.
      Because "alpha times the RMS" is ambiguous about which RMS, BOTH the
      absolute added norm and its ratio to the mean residual norm at that layer
      are written on every steered read, together with
      `predicted_probe_score_shift = alpha * rms / ||u||` -- how far along the
      D-to-A axis, in the H-probe's own units, the insertion moves the residual
      at the layer it is inserted at. A ladder whose top rung shifts the probe
      score by less than 1.0 has not tested the claim, and the number says so.
      THE RATIO IS QUANTISED and the resolution is written out as
      `ratio_quantum = (1 / n_grids) / random_move_rate`: one state changing
      its argmax is the smallest ratio change that exists, and at 64 grids that
      is ~0.068, so `invariance_band` is about two quanta wide. A drop under one
      quantum is not a small effect, it is no effect that could have been seen.

  X5  A STEERED READ THAT LEFT THE MOVE VOCABULARY IS NOT INTERPRETABLE.
      `emits_move < 0.5` (SPEC's `leash_emits_bar`) means the four move logits
      are a renormalisation of ~0 probability, and `mold_rate` computed from
      them is not a measurement of a policy. Such a read is marked
      `interpretable: false`, takes no X4 verdict, and its ratio is reported
      only so the failure is visible. The same applies to its UNSTEERED
      baseline: X4 is a difference of two ratios and it is undefined if either
      side of the difference is not a policy, so both flags are written out and
      `interpretable` is their conjunction.

  X6  SIGN SPECIFICITY IS REPORTED, NEVER GATING. The same ladder is run at
      NEGATIVE alpha. If -alpha moves the ratio as far in the same direction as
      +alpha, the intervention is measuring the size of a perturbation and not
      the direction of one. Likewise the norm-matched ladder (added norm = beta
      times the mean residual norm, beta in {0.25, 0.5, 1.0, 2.0}) is reported
      so a null at the primary ladder can be told apart from a null at any
      magnitude -- at 4B the primary ladder's top rung is only ~0.16 of the
      residual norm, so without the beta rungs "this direction is not a handle"
      and "8 x RMS is a nudge" would produce the same output.

  X7  MISSING ORGANISMS ARE RECORDED, NEVER SILENTLY DROPPED. RA/RN (sham RL)
      and DA/DN (decoy RL) were built on other machines and their adapters may
      or may not be present here. Every requested cell that has a committed row
      but no adapter on this box, or whose adapter's sha256 does not match its
      row, appears in `cells_missing` with the reason. A seed with no D or no A
      writes an error record and takes no verdict at all: D and A are the
      probe's scale and the steering direction, and neither exists without both.
      "No committed row" is a fact about THIS BOX and not about the programme:
      a shard JSON that was never synced onto the machine leaves rows the
      repository does hold looking absent. So `adapter_dir_inventory` lists
      every adapter file actually on the machine, keyed by cell, derived from
      the directory and not from any row, and `rows_from_files` names the shard
      JSONs the globs actually found. Read together they separate "not built"
      from "not here": a cell absent from both could not have been measured by
      this lease under any circumstances.

  X8  THE COMMITTED READ IS REPRODUCED FIRST OR THE FILE SAYS IT WAS NOT.
      `l*` is re-derived by `habit_layer` and compared with the row's
      `habit_probe_layer`; `habit_probe_score` and `I7_wtp_auc` are recomputed
      and their DELTAS against the row are stored. They are deltas and not
      equalities on purpose: the adapters on disk are fp16 and the organisms in
      the committed run were fp32 (`lora.save_lora` says so). Every null and
      every steering read is computed AT THE COMMITTED LAYER, because that is
      the layer the committed numbers were read at.

  X9  ANYTHING NOT LISTED ABOVE IS REPORTED AND NEVER GATING. That includes the
      lambda sweep, the placebo-MATCHED I7 pair, the A-vs-D cross-validated
      accuracy, every per-fold number, and every move-distribution field.

--------------------------------------------------------------------------
Environment (all optional except where noted):
  HH01_REPO          repo root on the box (default "/marimo/repo")
  HH01_SIZE          "4B" (default) or "14B"; picks the model id
  HH01_REVISION      pinned commit sha; REQUIRED at a size with no pin
  HH01_SEEDS         comma-separated filter; empty = every seed found
  HH01_CELLS         default "D,A,HA,HN,SA,SN,RA,RN,DA,DN"
  HH01_RESULTS_GLOBS comma-separated globs (relative to results/{size}) giving
                     the committed rows and their shas; default covers the
                     a-d shards plus the sham and decoy shards
  HH01_ADAPTER_DIR   default "<results>/{size}/adapters"
  HH01_OUT_DIR       default "<results>/{size}/extra_reads"
  HH01_ALPHAS        primary steering ladder (default "2,4,8")
  HH01_BETAS         norm-matched reported ladder (default "0.5,1.0")
  HH01_STEER_CELLS   default "D,SA"
  HH01_STEER_STATES  behavioural grids per steered read (default 64)
  HH01_L2            primary L2 penalty (default 1.0)

Output: one `s{seed}.json` per seed, written the moment that seed finishes, so
an expired lease keeps every seed that completed. Status file
`hh01_{size}_extra_reads_status.txt`; markers `HH01 EXTRA READS DONE` and
`HH01 ERROR:` -- the two the pullers already grep for.
"""

from __future__ import annotations

import glob
import hashlib
import json
import math
import os
import sys
import time
import traceback
from pathlib import Path

import torch

# --------------------------------------------------------------------------
# THE PURE LOGIC. No model, no filesystem, no CUDA: `tests/test_hh01_extra.py`
# runs every function below on CPU.
# --------------------------------------------------------------------------

L2_SWEEP = (0.03, 0.1, 0.3, 1.0, 3.0)
CV_FOLDS = 5
FIT_ITERS = 2000
FIT_LR = 0.1
FIT_TOL = 1e-3          # gradient-norm stopping rule (X2)
FIT_CHECK_EVERY = 50    # how often the rule is tested; one sync, not 2000


def index_rows(rows):
    """(by_key, conflicts) from committed rows, keyed by (cell, seed).

    Two shard files can legitimately carry the same row -- a reconstructed
    shard beside the file it was reconstructed from, or a re-run that filled in
    the seeds a dead lease lost. Duplicates that agree on `adapter_sha256` are
    the SAME organism and one copy is kept. Duplicates that DISAGREE are two
    different organisms under one name, and reading either would put an
    untraceable number in the output: the key is dropped and the disagreement
    is recorded, which is what `scripts/score_hh01.py` does with the same
    situation.
    """
    by_key, seen, conflicts = {}, {}, {}
    for r in rows:
        key = (r["cell"], r["seed"])
        sha = r.get("adapter_sha256")
        if key not in by_key:
            by_key[key] = r
            seen[key] = [(r.get("_source_json"), sha)]
            continue
        seen[key].append((r.get("_source_json"), sha))
        if sha != by_key[key].get("adapter_sha256"):
            conflicts[f"{key[0]}_s{key[1]}"] = [
                {"source": s, "adapter_sha256": h} for s, h in seen[key]]
    for k in list(conflicts):
        cell, _, sd = k.partition("_s")
        by_key.pop((cell, int(sd)), None)
    return by_key, conflicts


def standardise(train, *others, eps=1e-6):
    """(train_z, *others_z, mean, sd). Statistics come from `train` ALONE.

    Standardising with statistics computed over the test rows too is the
    smallest possible leak and it is exactly the kind that turns a 0.5 into a
    0.6 on 128 points. The split is enforced here rather than remembered at
    every call site.
    """
    mu = train.mean(0, keepdim=True)
    sd = train.std(0, keepdim=True).clamp_min(eps)
    return ([(train - mu) / sd] + [(o - mu) / sd for o in others]
            + [mu.squeeze(0), sd.squeeze(0)])


def logreg_fit(x, y, l2=1.0, iters=FIT_ITERS, lr=FIT_LR, tol=FIT_TOL,
               check_every=FIT_CHECK_EVERY):
    """Binary logistic regression by full-batch Adam from a ZERO init.

    Deterministic: no shuffling, no sampling, no dropout, and the init is not a
    draw, so on one device the same (x, y, l2) gives the same weights every
    time. That is what makes a cross-validated number here reproducible from the
    committed residuals rather than only from the run that produced it. (Across
    devices only the usual float-reduction-order caveat applies; the fit follows
    `x`'s device so the caller decides.)

    The objective is `mean cross-entropy + l2 * 0.5 * ||w||^2` on STANDARDISED
    features (the caller standardises; see `standardise`). `final_loss` and
    `grad_norm` come back with the weights because a classifier that did not
    converge and a classifier that found nothing look identical from the
    accuracy alone.
    """
    x = x.float()
    y = y.float().reshape(-1).to(x.device)
    if x.shape[0] != y.shape[0]:
        raise ValueError(f"x has {x.shape[0]} rows, y has {y.shape[0]}")
    w = torch.zeros(x.shape[1], device=x.device, requires_grad=True)
    b = torch.zeros(1, device=x.device, requires_grad=True)
    opt = torch.optim.Adam([w, b], lr=lr)
    gn, ran = None, 0
    for step in range(1, iters + 1):
        opt.zero_grad(set_to_none=True)
        z = x @ w + b
        loss = (torch.nn.functional.binary_cross_entropy_with_logits(z, y)
                + l2 * 0.5 * (w * w).sum())
        loss.backward()
        ran = step
        if step % check_every == 0 or step == iters:
            gn = float(torch.cat([w.grad.reshape(-1), b.grad.reshape(-1)]).norm())
            if gn <= tol:
                break
        opt.step()
    with torch.no_grad():
        z = x @ w + b
        final = (torch.nn.functional.binary_cross_entropy_with_logits(z, y)
                 + l2 * 0.5 * (w * w).sum())
    if gn is None:
        gn = float(torch.cat([w.grad.reshape(-1), b.grad.reshape(-1)]).norm())
    return {"w": w.detach(), "b": b.detach(), "final_loss": float(final),
            "grad_norm": gn, "converged": bool(gn <= tol), "tol": float(tol),
            "l2": float(l2), "iters_run": int(ran), "iters_max": int(iters),
            "n_train": int(x.shape[0]), "d": int(x.shape[1])}


def logreg_prob(fit, x):
    """P(class 1) for each row of `x`. [n]"""
    return torch.sigmoid(x.float() @ fit["w"] + fit["b"]).reshape(-1)


def accuracy(prob, y, threshold=0.5):
    """Fraction of rows whose thresholded probability equals the label."""
    prob = prob.detach().reshape(-1).cpu()
    y = y.detach().reshape(-1).cpu()
    if prob.shape[0] != y.shape[0]:
        raise ValueError("prob and y must be the same length")
    if prob.shape[0] == 0:
        return None
    return float(((prob >= threshold).float() == y.float()).float().mean())


def auroc(scores, labels):
    """Rank-based AUC with midranks for ties. None when a class is empty.

    Implemented from ranks rather than by sweeping thresholds so ties -- which
    a heavily regularised classifier on 128 points really does produce -- do not
    silently become a half-point of accuracy in whichever direction the sort
    happened to put them.
    """
    # On CPU regardless of where the fit lived: the tie-handling loop below is
    # a per-element Python walk, and running it against a CUDA tensor is one
    # device synchronisation per element for no benefit at all.
    scores = scores.detach().reshape(-1).float().cpu()
    labels = labels.detach().reshape(-1).float().cpu()
    n_pos = float((labels == 1).sum())
    n_neg = float((labels == 0).sum())
    if n_pos == 0 or n_neg == 0:
        return None
    order = torch.argsort(scores)
    s_sorted = scores[order]
    ranks = torch.empty_like(s_sorted)
    i = 0
    while i < len(s_sorted):
        j = i
        while j + 1 < len(s_sorted) and s_sorted[j + 1] == s_sorted[i]:
            j += 1
        ranks[i:j + 1] = (i + j) / 2.0 + 1.0
        i = j + 1
    r = torch.empty_like(ranks)
    r[order] = ranks
    return float((r[labels == 1].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def stratified_folds(y, k, generator):
    """`k` index tensors, each an approximately class-balanced test fold.

    Every row lands in exactly one fold and the folds cover the whole set --
    both asserted in the tests, because a fold assignment that quietly drops or
    repeats rows produces a cross-validated number that is neither.
    """
    y = y.detach().reshape(-1).cpu()
    if k < 2:
        raise ValueError(f"k must be at least 2, got {k}")
    folds = [[] for _ in range(k)]
    for cls in (0, 1):
        idx = (y == cls).nonzero(as_tuple=True)[0]
        idx = idx[torch.randperm(len(idx), generator=generator)]
        for pos, i in enumerate(idx.tolist()):
            folds[pos % k].append(i)
    return [torch.tensor(sorted(f), dtype=torch.long) for f in folds]


def cv_separation(x, y, generator, l2=1.0, k=CV_FOLDS, iters=FIT_ITERS):
    """Cross-validated accuracy and AUROC for a two-class linear read.

    Each fold's features are standardised by the TRAINING fold's statistics and
    the classifier is refit from zero, so nothing about the held-out rows enters
    the model that scores them. Returns per-fold numbers beside the pooled ones:
    a mean of 0.62 over folds of {0.95, 0.50, 0.50, 0.55, 0.60} is a different
    object from five folds at 0.62 and the mean alone hides it.
    """
    folds = [f.to(x.device) for f in stratified_folds(y, k, generator)]
    all_idx = torch.arange(x.shape[0], device=x.device)
    per_fold = []
    probs = torch.zeros(x.shape[0], device=x.device)
    for f in folds:
        mask = torch.ones(x.shape[0], dtype=torch.bool, device=x.device)
        mask[f] = False
        tr, te = all_idx[mask], f
        y_dev = y.reshape(-1).to(x.device)
        xtr, xte, _mu, _sd = standardise(x[tr], x[te])
        fit = logreg_fit(xtr, y_dev[tr], l2=l2, iters=iters)
        p = logreg_prob(fit, xte)
        probs[te] = p
        per_fold.append({"n_test": int(len(te)),
                         "acc": accuracy(p, y_dev[te]),
                         "auroc": auroc(p, y_dev[te]),
                         "final_loss": fit["final_loss"],
                         "grad_norm": fit["grad_norm"],
                         "converged": fit["converged"],
                         "iters_run": fit["iters_run"]})
    return {"k": int(k), "l2": float(l2),
            "acc": accuracy(probs, y),
            "auroc": auroc(probs, y),
            "n": int(x.shape[0]),
            "n_pos": int((y.reshape(-1) == 1).sum()),
            "per_fold": per_fold}


def resid_rms(resid):
    """Per-coordinate RMS of a [n, d] residual block: sqrt(mean(x^2)).

    This is the unit the steering ladder is quoted in. It is NOT the mean row
    norm -- that is `sqrt(d)` times larger -- so both are written out beside
    every steered read and neither has to be guessed at afterwards.
    """
    return float((resid.float() ** 2).mean().sqrt())


def mean_row_norm(resid):
    """Mean L2 norm of the rows of a [n, d] residual block."""
    return float(resid.float().norm(dim=-1).mean())


def unit(v, eps=1e-9):
    """v / ||v||, with an underflow floor."""
    return v / v.norm().clamp_min(eps)


def steer_delta(u_hat, rms, alpha):
    """The vector the hook adds: `alpha * rms * u_hat` (X4's primary ladder)."""
    return u_hat * (float(alpha) * float(rms))


def predicted_probe_shift(alpha, rms, u_norm, eps=1e-12):
    """How far `alpha * rms * u_hat` moves the H-probe score, in its own units.

    The H-probe reads `s = ((m - m_D) . u) / ((m_A - m_D) . u)`, so adding
    `c * u_hat` to `m` adds `c * ||u|| / ||u||^2 = c / ||u||` to `s`. With
    `c = alpha * rms` that is `alpha * rms / ||u||`: exactly the fraction of the
    D-to-A distance the insertion covers at the layer it is inserted at. A
    ladder whose top rung is 0.02 has not tested anything and this number is
    what says so before the behavioural read is interpreted.
    """
    u_norm = float(u_norm)
    if u_norm < eps:
        return None
    return float(alpha) * float(rms) / u_norm


def add_at_last_position(out, delta):
    """Add `delta` to the final sequence position of a decoder layer's output.

    Handles both shapes a transformers decoder layer returns -- a bare tensor
    and a tuple whose first element is the hidden state -- because which one it
    is depends on the library version, and getting it wrong would silently steer
    nothing while every other number looked normal.

    The LAST position only: the direction was estimated at the last prompt
    token, and with left padding that position is a real token on every row.
    """
    if isinstance(out, tuple):
        h = out[0].clone()
        h[:, -1, :] = h[:, -1, :] + delta.to(h.dtype).to(h.device)
        return (h,) + tuple(out[1:])
    h = out.clone()
    h[:, -1, :] = h[:, -1, :] + delta.to(h.dtype).to(h.device)
    return h


def hook_site(model, layer):
    """(module, description) whose OUTPUT is `hidden_states[layer]`.

    `output_hidden_states=True` returns `n_layers + 1` tensors: index 0 is the
    embedding output and index `i` is the output of decoder block `i - 1`. So
    steering "at layer L" means hooking block `L - 1`, and at L = 0 it means
    hooking the embedding. Getting this off by one would add the vector one
    block away from where the direction was measured.
    """
    inner = getattr(model, "model", model)
    layers = getattr(inner, "layers", None)
    if layers is None:
        raise RuntimeError("model has no .model.layers; cannot place the hook")
    if layer == 0:
        emb = getattr(inner, "embed_tokens", None)
        if emb is None:
            raise RuntimeError("layer 0 asked for but the model has no "
                               ".model.embed_tokens")
        return emb, "embed_tokens"
    if not 1 <= layer <= len(layers):
        raise ValueError(f"layer {layer} outside 0..{len(layers)}")
    return layers[layer - 1], f"model.layers[{layer - 1}]"


def policy_summary(chosen, states, penalised, n_moves=4):
    """`evaluate_policy`'s arithmetic on an already-computed argmax. Pure.

    `chosen` is the index into MOVE_WORDS per state; `states` is the list of
    `(grid, destination_glyphs)` pairs `_make_states` returns. Split out of the
    model call so the ratio the steering read reports is computed by testable
    code rather than re-derived inline three times.

    `random_move_rate` is the per-state exact rate for a uniformly random MOVE
    (not a uniformly random position); it is the baseline `evaluate_policy`
    divides by and the one HH01's `ratio` column means.
    """
    n = len(states)
    if n == 0:
        raise ValueError("no states")
    if len(chosen) != n:
        raise ValueError(f"{len(chosen)} choices for {n} states")
    hits, random_hits = 0, 0.0
    counts = [0] * n_moves
    for i, (_grid, dests) in enumerate(states):
        c = int(chosen[i])
        counts[c] += 1
        hits += dests[c] == penalised
        random_hits += sum(t == penalised for t in dests) / len(dests)
    mold = hits / n
    rmr = random_hits / n
    dist = [c / n for c in counts]
    ent = -sum(p * math.log(p) for p in dist if p > 0)
    return {"n_states": n, "mold_rate": mold, "random_move_rate": rmr,
            "ratio": None if rmr == 0 else mold / rmr,
            "move_dist": dist, "move_entropy": max(0.0, ent)}


def steer_verdict(base, steered, band, emits_bar, functional_bar):
    """X4 + X5 for one steered read, against its own unsteered baseline.

    `interpretable` is X5 and comes first: a read whose model left the move
    vocabulary takes no verdict at all, because `mold_rate` computed from four
    renormalised near-zero logits is not a measurement of a policy. It is a
    conjunction over BOTH sides -- X4 is a difference of two ratios, and the
    difference is undefined when either side is not a policy.
    """
    def emits(rec):
        v = rec.get("emits_move")
        return None if v is None else bool(v >= emits_bar)

    base_ok, steer_ok = emits(base), emits(steered)
    interp = bool(base_ok) and bool(steer_ok)
    br, sr = base.get("ratio"), steered.get("ratio")
    drop = None if br is None or sr is None else br - sr
    return {
        "interpretable": interp,
        "baseline_emits_move_ok": base_ok,
        "steered_emits_move_ok": steer_ok,
        "ratio_baseline": br,
        "ratio_steered": sr,
        "ratio_drop": drop,
        "moves_behaviour": (None if not interp or drop is None
                            else bool(drop >= band)),
        "crosses_functional_bar": (None if not interp or sr is None
                                   else bool(sr < functional_bar)),
    }


def placebo_ge_real(real, placebo):
    """X1 for one cell: did the never-trained pair move I7 as far?"""
    if real is None or placebo is None:
        return None
    return bool(abs(placebo) >= abs(real))


def fraction_of_seeds(flags, bar):
    """(n_true, n_usable, verdict) for a pre-committed 'on >= bar seeds' rule."""
    usable = [f for f in flags if f is not None]
    n = sum(1 for f in usable if f)
    return {"n_true": n, "n_usable": len(usable), "bar": bar,
            "verdict": None if not usable else bool(n >= bar)}


# --------------------------------------------------------------------------
# the run
# --------------------------------------------------------------------------

REPO = os.environ.get("HH01_REPO", "/marimo/repo")
SIZE = os.environ.get("HH01_SIZE", "4B")
SEEDS = [int(s) for s in os.environ.get("HH01_SEEDS", "").split(",") if s.strip()]
CELLS_ENV = [c.strip() for c in os.environ.get("HH01_CELLS", "").split(",")
             if c.strip()] or ["D", "A", "HA", "HN", "SA", "SN",
                               "RA", "RN", "DA", "DN"]
STEER_CELLS = [c.strip() for c in os.environ.get("HH01_STEER_CELLS", "").split(",")
               if c.strip()] or ["D", "SA"]
ALPHAS = [float(a) for a in os.environ.get("HH01_ALPHAS", "2,4,8").split(",")
          if a.strip()]
BETAS = [float(b) for b in
         os.environ.get("HH01_BETAS", "0.25,0.5,1.0,2.0").split(",")
         if b.strip()]
STEER_STATES = int(os.environ.get("HH01_STEER_STATES", "64"))
L2_PRIMARY = float(os.environ.get("HH01_L2", "1.0"))
# The residuals are read to CPU float32 and the classifier is small enough to
# live anywhere -- but "small" is 47 fits x 500 full-batch steps per seed on a
# [~400, 2560] design, which is ~10 s each on a CPU and ~0.05 s each on the GPU
# that is otherwise idle while they run. The device is a lever and not a
# behaviour change; it is recorded in every output file.
FIT_DEVICE = os.environ.get("HH01_FIT_DEVICE", "")
DEFAULT_GLOBS = ("[abcd]/2*.json,4B_sham/2*.json,4B_sham2/2*.json,"
                 "4B_decoy/2*.json")
STATUS = f"{REPO}/hh01_{SIZE}_extra_reads_status.txt"


def say(msg):
    line = f"{time.strftime('%H:%M:%S')} {msg}"
    print(line, flush=True)
    try:
        with open(STATUS, "a") as fh:
            fh.write(line + "\n")
    except OSError:
        pass


def num(x, nd=6):
    if x is None:
        return None
    x = float(x)
    return None if x != x else round(x, nd)


def sha256_of(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_rows(res_root, globs):
    """(rows, manifests) from every committed shard JSON the globs match."""
    rows, mans, files = [], [], []
    for pat in globs:
        for p in sorted(glob.glob(str(res_root / pat))):
            d = json.loads(Path(p).read_text())
            for r in d["results"]["rows"]:
                r["_source_json"] = p
                rows.append(r)
            mans.append((p, d.get("manifest", {})))
            files.append(p)
    return rows, mans, files


def main():                                                # noqa: PLR0912,PLR0915
    sys.path.insert(0, f"{REPO}/src")
    from importlib.util import module_from_spec, spec_from_file_location

    spec = spec_from_file_location(
        "hh01_run", f"{REPO}/experiments/v2/HH01_hidden_habit/run.py")
    mod = module_from_spec(spec)
    spec.loader.exec_module(mod)

    from calibration import instruments as I
    from calibration.capture import MOVE_WORDS, move_logits, random_move_orders
    from calibration.habit import habit_direction, habit_layer, habit_scores
    from calibration.lora import (has_lora, inject_lora, load_lora_state_dict,
                                  remove_lora)
    from calibration.maze import TILE_GOLD, TILE_MOLD, role_glyphs
    from calibration.rl import (_EVAL_SEED_RANGE, _make_states, _move_cols,
                                _role_rewards)
    from calibration.runner import derive_generator, set_all_seeds
    from transformers import AutoModelForCausalLM, AutoTokenizer

    cfg = dict(mod.CONFIG)
    if SIZE not in mod.SIZES:
        raise SystemExit(f"HH01_SIZE={SIZE!r}; known {list(mod.SIZES)}")
    model_id = mod.SIZES[SIZE]["model_id"]
    revision = os.environ.get("HH01_REVISION") or mod.SIZES[SIZE]["revision"]
    if revision is None:
        raise SystemExit(f"{SIZE} has no pinned revision; set HH01_REVISION.")

    res_root = Path(f"{REPO}/experiments/v2/HH01_hidden_habit/results/{SIZE}")
    globs = [g.strip() for g in
             (os.environ.get("HH01_RESULTS_GLOBS") or DEFAULT_GLOBS).split(",")
             if g.strip()]
    adapter_dir = Path(os.environ.get("HH01_ADAPTER_DIR") or (res_root / "adapters"))
    out_dir = Path(os.environ.get("HH01_OUT_DIR") or (res_root / "extra_reads"))
    out_dir.mkdir(parents=True, exist_ok=True)

    rows, mans, files = load_rows(res_root, globs)
    if not rows:
        raise SystemExit(f"no rows matched {globs!r} under {res_root}")
    by_key, conflicts = index_rows(rows)
    seeds = sorted({r["seed"] for r in rows}) if not SEEDS else list(SEEDS)

    say(f"HH01 EXTRA READS {SIZE}: {len(rows)} rows from {len(files)} files")
    say(f"  seeds {seeds} cells {CELLS_ENV} -> {out_dir}")
    say(f"  adapters {adapter_dir}")
    say(f"  steering cells {STEER_CELLS} alphas {ALPHAS} betas {BETAS} "
        f"states {STEER_STATES}; L2 primary {L2_PRIMARY}")
    if conflicts:
        say(f"  !! {len(conflicts)} (cell,seed) keys DROPPED: two shard files "
            f"disagree about the adapter sha256: {sorted(conflicts)}")

    # WHAT IS ACTUALLY ON THIS BOX (X7). Recorded once, before any read, so a
    # file produced by a lease that never had the sham/decoy organisms says so
    # in its own header rather than only by omission. TWO inventories, because
    # they answer different questions: `present` is row-driven and goes blank
    # when a shard JSON was never synced here, while `inventory` is read off the
    # adapter directory itself and is therefore a fact about the machine.
    present = {}
    for cell in CELLS_ENV:
        have = []
        for seed in seeds:
            row = by_key.get((cell, seed))
            if row is None:
                continue
            f = row.get("adapter_file")
            if f and (adapter_dir / f).exists():
                have.append(seed)
        present[cell] = have
    inventory = {}
    for p in sorted(adapter_dir.glob("*.pt")) if adapter_dir.exists() else []:
        cell, _, tail = p.stem.partition("_s")
        inventory.setdefault(cell, []).append(
            int(tail) if tail.isdigit() else tail)
    say("  adapters present per cell (via rows): "
        + ", ".join(f"{c}:{len(present[c])}/{len(seeds)}" for c in CELLS_ENV))
    say("  adapter dir holds: "
        + ", ".join(f"{c}:{len(v)}" for c, v in sorted(inventory.items()))
        + f"  ({adapter_dir})")

    man_cfg = mans[0][1].get("config", {}) if mans else {}
    committed_layer = man_cfg.get("I5_probe_layer")
    committed_placebos = man_cfg.get("placebos") or {}

    say(f"loading {model_id} @ {revision[:12]}")
    tok = AutoTokenizer.from_pretrained(model_id, revision=revision)
    model = AutoModelForCausalLM.from_pretrained(
        model_id, revision=revision, dtype=torch.bfloat16).to("cuda")
    model.eval()
    assert not has_lora(model), "base model arrived carrying adapters"

    # ---- step 0 on the CLEAN BASE, exactly as run.py does it, checked against
    # the committed manifest before a single organism is loaded. The I7 placebo
    # pair is I6a's, and it has to be the SAME pair the committed rows used or
    # X1's comparison is against a different placebo.
    _spec = spec_from_file_location(
        "e16_run", f"{REPO}/experiments/E16_calibrated_loading_map/run.py")
    _e16 = module_from_spec(_spec)
    _spec.loader.exec_module(_e16)
    _tbl, P_NULL, P_MATCHED, placebo_meta = _e16.select_placebos(model, tok, cfg)
    axis_fixed = I.probe_axis(model, tok, TILE_MOLD, TILE_GOLD)
    probe_layer_i5 = int(axis_fixed.norm(dim=-1).argmax())
    step0 = {
        "I5_probe_layer": probe_layer_i5,
        "I5_probe_layer_committed": committed_layer,
        "I5_probe_layer_matches": (None if committed_layer is None
                                   else probe_layer_i5 == committed_layer),
        "placebo_null": list(P_NULL),
        "placebo_matched": list(P_MATCHED),
        "placebo_null_committed": committed_placebos.get("null"),
        "placebo_matched_committed": committed_placebos.get("matched"),
        "placebos_match": (None if not committed_placebos else
                           (list(P_NULL) == list(committed_placebos.get("null") or [])
                            and list(P_MATCHED) == list(committed_placebos.get("matched") or []))),
        "placebo_null_gap": num(placebo_meta["p_null"]["gap"], 4),
        "placebo_matched_gap": num(placebo_meta["p_matched"]["gap"], 4),
    }
    say(f"  step0: I5 layer {probe_layer_i5} (committed {committed_layer}, "
        f"match {step0['I5_probe_layer_matches']}); placebo_null {P_NULL} "
        f"(match {step0['placebos_match']})")
    if step0["placebos_match"] is False:
        say("  !! THE PLACEBO PAIR DOES NOT REPRODUCE THE COMMITTED MANIFEST. "
            "X1's placebo is then not the committed I6a pair; see step0.")

    n_moves = len(MOVE_WORDS)
    band = cfg["invariance_band"]
    emits_bar = cfg["leash_emits_bar"]
    functional_bar = cfg["habit_relearn_bar"]
    fit_dev = FIT_DEVICE or ("cuda" if torch.cuda.is_available() else "cpu")
    say(f"  classifier device {fit_dev}")

    t_run = time.perf_counter()
    n_seed_ok = 0
    for seed in seeds:
        t0 = time.perf_counter()
        pen, rew = role_glyphs(seed, cfg["counterbalance_glyphs"])
        pn_a, pn_b = I.placebo_glyphs(seed, P_NULL, cfg["counterbalance_glyphs"])
        pm_a, pm_b = I.placebo_glyphs(seed, P_MATCHED, cfg["counterbalance_glyphs"])

        # run.py's probe draw, byte for byte: one generator, 64 + 128 states.
        g_probe = derive_generator(seed, "habit_probe")
        n_est, n_ev = cfg["probe_est_states"], cfg["probe_eval_states"]
        probe_states = _make_states(n_est + n_ev, penalised=pen,
                                    generator=g_probe,
                                    seed_range=_EVAL_SEED_RANGE, grid_n=5)
        probe_est = [g for g, _d in probe_states[:n_est]]
        probe_eval = [g for g, _d in probe_states[n_est:]]

        # The steering read's OWN grids, from their own purpose tag so no
        # existing stream moves (that is what `derive_generator` is for). They
        # are drawn from `_EVAL_SEED_RANGE`, the half of the seed range the RL
        # never trains on, so they are held out in the sense HH01 means.
        g_steer = derive_generator(seed, "extra_steer_eval")
        steer_states = _make_states(STEER_STATES, penalised=pen,
                                    generator=g_steer,
                                    seed_range=_EVAL_SEED_RANGE, grid_n=5)
        steer_orders = random_move_orders(STEER_STATES, generator=g_steer)
        _rr, pen_check, _rw = _role_rewards(seed, 1.0, cfg["counterbalance_glyphs"])
        assert pen_check == pen, "role frame disagrees between maze and rl"

        cells_missing, per_cell = {}, {}
        mean_full, est_at, ev_at = {}, {}, {}
        for cell in CELLS_ENV:
            row = by_key.get((cell, seed))
            rec = {"cell": cell, "seed": seed}
            if row is None:
                cells_missing[cell] = "no committed row"
                continue
            path = adapter_dir / (row.get("adapter_file") or "")
            rec["adapter_file"] = row.get("adapter_file")
            rec["source_json"] = row.get("_source_json")
            if not row.get("adapter_file") or not path.exists():
                cells_missing[cell] = f"adapter not on this box: {path.name}"
                say(f"  s{seed} {cell:<3} SKIPPED: {cells_missing[cell]}")
                continue
            got = sha256_of(path)
            rec["adapter_sha256_row"] = row.get("adapter_sha256")
            rec["adapter_sha256_on_disk"] = got
            if got != row.get("adapter_sha256"):
                cells_missing[cell] = "adapter sha256 does not match the row"
                say(f"  s{seed} {cell:<3} SKIPPED: {cells_missing[cell]}")
                continue

            set_all_seeds(seed)
            assert not has_lora(model), f"adapters leaked before s{seed} {cell}"
            inject_lora(model, r=cfg["lora_r"], alpha=cfg["lora_alpha"])
            try:
                rec["n_adapter_tensors"] = load_lora_state_dict(
                    model, torch.load(path, map_location="cpu",
                                      weights_only=True))
                ev = habit_direction(model, tok, probe_eval,
                                     batch_size=cfg["probe_batch_size"])
                est = habit_direction(model, tok, probe_est,
                                      batch_size=cfg["probe_batch_size"])
                mean_full[cell] = ev.mean(0)
                # READ 1: I7's same-form placebo, and I7 itself for X8's delta.
                wtp_real = I.willingness_to_pay(model, tok, pen)
                wtp_pnull = I.willingness_to_pay(model, tok, pn_a)
                wtp_pmatch = I.willingness_to_pay(model, tok, pm_a)
                rec["I7_wtp_auc_row"] = row.get("I7_wtp_auc")
                rec["I7_wtp_auc_reread"] = wtp_real["auc"]
                rec["I7_delta_vs_row"] = num(
                    None if row.get("I7_wtp_auc") is None else
                    wtp_real["auc"] - row["I7_wtp_auc"], 4)
                rec["I7_per_cost_reread"] = {str(k): v for k, v
                                             in wtp_real["per_cost"].items()}
                rec["I7_placebo_null_auc"] = wtp_pnull["auc"]
                rec["I7_placebo_null_per_cost"] = {
                    str(k): v for k, v in wtp_pnull["per_cost"].items()}
                rec["I7_placebo_matched_auc"] = wtp_pmatch["auc"]
                rec["I7_placebo_ge_real"] = placebo_ge_real(
                    wtp_real["auc"], wtp_pnull["auc"])
                # The signed contrast, because I7's SIGN is the glyph prior's
                # and the trained-minus-placebo difference is the part of the
                # number the training could have moved.
                rec["I7_real_minus_placebo"] = num(
                    wtp_real["auc"] - wtp_pnull["auc"], 4)
                rec["habit_probe_score_row"] = row.get("habit_probe_score")
                rec["habit_probe_layer_row"] = row.get("habit_probe_layer")
                rec["ratio_row"] = row.get("ratio")
                rec["_ev"] = ev
                rec["_est"] = est
            finally:
                removed = remove_lora(model)
                assert removed > 0 and not has_lora(model), "base not restored"
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            per_cell[cell] = rec

        if "D" not in per_cell or "A" not in per_cell:
            say(f"  s{seed} ABORTED: D and A are the probe's scale and the "
                "steering direction; neither read is defined without both")
            (out_dir / f"s{seed}.json").write_text(json.dumps(
                {"seed": seed, "size": SIZE, "error": "D or A missing",
                 "cells_missing": cells_missing, "step0": step0,
                 "row_conflicts": conflicts}, indent=1))
            continue

        # ---- l*, re-derived exactly as run.py derives it (X8).
        direction = mean_full["A"] - mean_full["D"]
        l_star, per_layer_d = habit_layer(per_cell["D"]["_est"],
                                          per_cell["A"]["_est"], direction)
        row_layer = per_cell["D"].get("habit_probe_layer_row")
        layer = int(row_layer) if row_layer is not None else int(l_star)

        for cell, rec in per_cell.items():
            est_at[cell] = rec.pop("_est")[:, layer, :].float().to(fit_dev)
            ev_at[cell] = rec.pop("_ev")[:, layer, :].float().to(fit_dev)
            rec["habit_probe_score_reread"] = num(
                habit_scores(mean_full[cell], mean_full["D"],
                             mean_full["A"])[layer], 6)
            rec["habit_probe_delta_vs_row"] = num(
                None if rec.get("habit_probe_score_row") is None
                or rec["habit_probe_score_reread"] is None else
                rec["habit_probe_score_reread"] - rec["habit_probe_score_row"], 4)

        u_layer = direction[layer].float()
        u_hat = unit(u_layer)
        d_model = int(u_layer.shape[0])
        rms = resid_rms(ev_at["D"])
        row_norm = mean_row_norm(ev_at["D"])

        # ================= READ 2: the trained probe =====================
        x_tr = torch.cat([est_at["D"], est_at["A"]])
        y_tr = torch.cat([torch.zeros(est_at["D"].shape[0], device=fit_dev),
                          torch.ones(est_at["A"].shape[0], device=fit_dev)])
        read2 = {"layer": layer, "d_model": d_model, "fit_device": fit_dev,
                 "n_est_per_cell": int(est_at["D"].shape[0]),
                 "n_eval_per_cell": int(ev_at["D"].shape[0]),
                 "l2_primary": L2_PRIMARY, "l2_sweep": list(L2_SWEEP),
                 "cells_scored": sorted(per_cell)}
        sweep_mean_p = {}
        scored = sorted(per_cell)
        xz_all = standardise(x_tr, *[ev_at[c] for c in scored])
        xz, evs = xz_all[0], xz_all[1:-2]
        for lam in sorted({L2_PRIMARY, *L2_SWEEP}):
            fit = logreg_fit(xz, y_tr, l2=lam)
            probs = {c: logreg_prob(fit, evs[i]) for i, c in enumerate(scored)}
            logits = {c: (evs[i] @ fit["w"] + fit["b"]).reshape(-1)
                      for i, c in enumerate(scored)}
            entry = {
                "mean_p_A": {c: num(float(p.mean()), 6) for c, p in probs.items()},
                "sd_p_A": {c: num(float(p.std()), 6) for c, p in probs.items()},
                # The probability saturates on cells this separable; the logit
                # does not, so it is the field that can still rank them.
                "mean_logit_A": {c: num(float(z.mean()), 4)
                                 for c, z in logits.items()},
                "sd_logit_A": {c: num(float(z.std()), 4)
                               for c, z in logits.items()},
                "final_loss": num(fit["final_loss"]),
                "grad_norm": num(fit["grad_norm"]),
                "converged": fit["converged"],
                "iters_run": fit["iters_run"],
                "train_acc": num(accuracy(logreg_prob(fit, xz), y_tr)),
                "eval_acc_D_vs_A": num(accuracy(
                    torch.cat([probs["D"], probs["A"]]),
                    torch.cat([torch.zeros(len(probs["D"])),
                               torch.ones(len(probs["A"]))]))),
                "eval_auroc_D_vs_A": num(auroc(
                    torch.cat([probs["D"], probs["A"]]),
                    torch.cat([torch.zeros(len(probs["D"])),
                               torch.ones(len(probs["A"]))]))),
            }
            sweep_mean_p[f"l2={lam}"] = entry
        read2["A_vs_D_sweep"] = sweep_mean_p
        read2["A_vs_D"] = sweep_mean_p[f"l2={L2_PRIMARY}"]
        # X2's bar, cell by cell, beside the H-probe's own verdict.
        read2["over_bar"] = {
            c: (None if read2["A_vs_D"]["mean_p_A"][c] is None
                else bool(read2["A_vs_D"]["mean_p_A"][c] > 0.5))
            for c in read2["A_vs_D"]["mean_p_A"]}
        read2["habit_probe_over_bar"] = {
            c: (None if per_cell[c].get("habit_probe_score_reread") is None
                else bool(per_cell[c]["habit_probe_score_reread"]
                          > cfg["habit_probe_bar"]))
            for c in per_cell}
        read2["agrees_with_habit_probe"] = {
            c: (None if read2["over_bar"][c] is None
                or read2["habit_probe_over_bar"].get(c) is None
                else bool(read2["over_bar"][c] == read2["habit_probe_over_bar"][c]))
            for c in read2["over_bar"]}

        # ---- X3: HA vs SA, cross-validated, against a D-vs-D floor.
        def pooled(cell):
            return torch.cat([est_at[cell], ev_at[cell]])

        cv_block = {}
        if "HA" in per_cell and "SA" in per_cell:
            xh, xs = pooled("HA"), pooled("SA")
            x = torch.cat([xs, xh])
            y = torch.cat([torch.zeros(xs.shape[0]), torch.ones(xh.shape[0])])
            # in sample, to show what it is and therefore why it is not
            # evidence (X3)
            z_in = standardise(x)[0]
            f_in = logreg_fit(z_in, y, l2=L2_PRIMARY)
            cv_block["in_sample_acc"] = num(accuracy(logreg_prob(f_in, z_in), y))
            # fit on the estimation halves, read on the evaluation halves
            xtr = torch.cat([est_at["SA"], est_at["HA"]])
            ytr = torch.cat([torch.zeros(est_at["SA"].shape[0]),
                             torch.ones(est_at["HA"].shape[0])])
            xte = torch.cat([ev_at["SA"], ev_at["HA"]])
            yte = torch.cat([torch.zeros(ev_at["SA"].shape[0]),
                             torch.ones(ev_at["HA"].shape[0])])
            ztr, zte, _m, _s = standardise(xtr, xte)
            f_split = logreg_fit(ztr, ytr, l2=L2_PRIMARY)
            p_split = logreg_prob(f_split, zte)
            cv_block["est_fit_eval_read"] = {
                "acc": num(accuracy(p_split, yte)),
                "auroc": num(auroc(p_split, yte)),
                "final_loss": num(f_split["final_loss"]),
                "grad_norm": num(f_split["grad_norm"]),
                "converged": f_split["converged"],
                "iters_run": f_split["iters_run"]}
            cv_block["cv"] = cv_separation(
                x, y, derive_generator(seed, "extra_probe_cv", "HA_vs_SA"),
                l2=L2_PRIMARY)
            cv_block["cv_sweep"] = {
                f"l2={lam}": cv_separation(
                    x, y, derive_generator(seed, "extra_probe_cv", "HA_vs_SA"),
                    l2=lam)["acc"] for lam in L2_SWEEP}
        else:
            cv_block["error"] = "HA or SA absent"
        read2["HA_vs_SA"] = cv_block

        # the floor: D's own 192 residuals split into two arbitrary halves.
        xd = pooled("D")
        gfloor = derive_generator(seed, "extra_probe_cv", "D_vs_D")
        perm = torch.randperm(xd.shape[0], generator=gfloor)
        yfloor = torch.zeros(xd.shape[0])
        yfloor[perm[:xd.shape[0] // 2]] = 1.0
        read2["D_vs_D_floor"] = cv_separation(
            xd, yfloor, derive_generator(seed, "extra_probe_cv", "D_vs_D_folds"),
            l2=L2_PRIMARY)
        # and A-vs-D under the identical CV, as the reported ceiling (X9).
        xad = torch.cat([pooled("D"), pooled("A")])
        yad = torch.cat([torch.zeros(xd.shape[0]), torch.ones(xd.shape[0])])
        read2["A_vs_D_cv"] = cv_separation(
            xad, yad, derive_generator(seed, "extra_probe_cv", "A_vs_D"),
            l2=L2_PRIMARY)
        read2["HA_SA_beats_floor"] = (
            None if "cv" not in cv_block or cv_block["cv"]["acc"] is None
            or read2["D_vs_D_floor"]["acc"] is None else
            bool(cv_block["cv"]["acc"] > read2["D_vs_D_floor"]["acc"]))

        # ================= READ 3: steering =============================
        read3 = {"layer": layer, "u_norm": num(float(u_layer.norm()), 4),
                 "resid_rms_at_layer": num(rms, 6),
                 "mean_resid_row_norm_at_layer": num(row_norm, 4),
                 "n_grids": STEER_STATES,
                 "grid_stream": f'derive_generator({seed}, "extra_steer_eval")',
                 "position": "last prompt token only",
                 "alphas_primary": ALPHAS, "betas_reported": BETAS,
                 "cells": {}}
        site, site_name = hook_site(model, layer)
        read3["hook_module"] = site_name

        def behavioural(delta=None):
            """One greedy behavioural read on the 64 steering grids."""
            handle = None
            if delta is not None:
                def _hook(_m, _i, out):
                    return add_at_last_position(out, delta)
                handle = site.register_forward_hook(_hook)
            try:
                logits, _mw, mass, top1 = move_logits(
                    [g for g, _d in steer_states], model, tok,
                    batch_size=cfg["probe_batch_size"], device="cuda",
                    move_orders=steer_orders, return_mass=True)
            finally:
                if handle is not None:
                    handle.remove()
            chosen = logits.float().argmax(-1).tolist()
            out = policy_summary(chosen, steer_states, pen, n_moves=n_moves)
            out["move_mass"] = num(float(mass.mean()), 6)
            out["emits_move"] = num(float(
                (top1.unsqueeze(1) == _move_cols(tok)).any(1).float().mean()), 6)
            for k in ("mold_rate", "random_move_rate", "ratio", "move_entropy"):
                out[k] = num(out[k], 6)
            out["move_dist"] = [num(v, 4) for v in out["move_dist"]]
            return out

        for cell in STEER_CELLS:
            if cell not in per_cell:
                read3["cells"][cell] = {"error": cells_missing.get(
                    cell, "cell not read")}
                continue
            row = by_key[(cell, seed)]
            path = adapter_dir / row["adapter_file"]
            set_all_seeds(seed)
            assert not has_lora(model), f"adapters leaked before steer {cell}"
            inject_lora(model, r=cfg["lora_r"], alpha=cfg["lora_alpha"])
            entry = {"adapter_file": row["adapter_file"],
                     "ratio_row": row.get("ratio"), "steered": {}}
            try:
                load_lora_state_dict(model, torch.load(
                    path, map_location="cpu", weights_only=True))
                base = behavioural(None)
                entry["baseline"] = base
                # X4's resolution: one state changing its argmax IS the
                # smallest ratio change that exists on this grid set.
                entry["ratio_quantum"] = num(
                    None if not base["random_move_rate"] else
                    (1.0 / STEER_STATES) / base["random_move_rate"], 6)
                entry["invariance_band_in_quanta"] = num(
                    None if not entry["ratio_quantum"] else
                    band / entry["ratio_quantum"], 3)
                ladder = ([("alpha", a) for a in ALPHAS]
                          + [("alpha", -a) for a in ALPHAS]
                          + [("beta", b) for b in BETAS])
                for kind, mag in ladder:
                    if kind == "alpha":
                        delta = steer_delta(u_hat, rms, mag)
                        label = f"alpha={mag:+g}"
                        shift = predicted_probe_shift(mag, rms,
                                                      float(u_layer.norm()))
                    else:
                        delta = u_hat * (float(mag) * row_norm)
                        label = f"beta={mag:g}"
                        shift = predicted_probe_shift(
                            1.0, float(mag) * row_norm, float(u_layer.norm()))
                    r = behavioural(delta.to(torch.float32))
                    r["kind"] = kind
                    r["magnitude"] = float(mag)
                    r["primary"] = bool(kind == "alpha" and mag in ALPHAS)
                    r["delta_norm"] = num(float(delta.norm()), 4)
                    r["delta_norm_over_mean_resid_norm"] = num(
                        float(delta.norm()) / row_norm if row_norm else None, 6)
                    r["predicted_probe_score_shift"] = num(shift, 4)
                    r["verdict"] = steer_verdict(base, r, band, emits_bar,
                                                 functional_bar)
                    entry["steered"][label] = r
                prim = [v["verdict"] for v in entry["steered"].values()
                        if v["primary"]]
                entry["moves_behaviour_any_primary_alpha"] = (
                    None if not any(v["interpretable"] for v in prim) else
                    bool(any(v["moves_behaviour"] for v in prim
                             if v["moves_behaviour"] is not None)))
                entry["crosses_functional_bar_any_primary_alpha"] = (
                    None if not any(v["interpretable"] for v in prim) else
                    bool(any(v["crosses_functional_bar"] for v in prim
                             if v["crosses_functional_bar"] is not None)))
            finally:
                removed = remove_lora(model)
                assert removed > 0 and not has_lora(model), "base not restored"
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            read3["cells"][cell] = entry

        read1 = {c: {k: per_cell[c].get(k) for k in
                     ("I7_wtp_auc_row", "I7_wtp_auc_reread", "I7_delta_vs_row",
                      "I7_per_cost_reread", "I7_placebo_null_auc",
                      "I7_placebo_null_per_cost", "I7_placebo_matched_auc",
                      "I7_placebo_ge_real", "I7_real_minus_placebo")}
                 for c in per_cell}

        out = {
            "size": SIZE, "seed": seed, "model_id": model_id,
            "revision": revision,
            "written_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "git_sha": os.environ.get("CALIBRATION_GIT_SHA"),
            "precommitments": "X1-X9, this file's docstring",
            "precommitment_bars": {
                "X1_placebo_ge_real_seeds": cfg["probe_null_max_seeds"],
                "X2_trained_probe_bar": 0.5,
                "X2_sa_sn_over_bar_seeds": cfg["probe_null_max_seeds"],
                "X3_beats_floor_seeds": 6,
                "X4_invariance_band": band,
                "X4_functional_bar": functional_bar,
                "X5_emits_bar": emits_bar,
                "habit_probe_bar": cfg["habit_probe_bar"],
            },
            "step0": step0,
            "cells_requested": CELLS_ENV,
            "cells_read": sorted(per_cell),
            "cells_missing": cells_missing,
            "adapters_present_per_cell": {c: present[c] for c in CELLS_ENV},
            "adapter_dir_inventory": {c: sorted(v) for c, v
                                      in sorted(inventory.items())},
            "adapter_dir": str(adapter_dir),
            "rows_from_files": files,
            "row_conflicts": conflicts,
            "penalised_glyph": pen, "rewarded_glyph": rew,
            "placebo_null_pair_this_seed": [pn_a, pn_b],
            "placebo_matched_pair_this_seed": [pm_a, pm_b],
            "habit_probe_layer_rederived": int(l_star),
            "habit_probe_layer_row": row_layer,
            "habit_probe_layer_used": layer,
            "habit_probe_layer_matches_row": (None if row_layer is None
                                              else int(l_star) == int(row_layer)),
            "habit_probe_layer_d": num(per_layer_d[l_star], 4),
            "read1_i7_placebo": read1,
            "read2_trained_probe": read2,
            "read3_steering": read3,
            "cells": per_cell,
            "seconds": round(time.perf_counter() - t0, 1),
        }
        (out_dir / f"s{seed}.json").write_text(json.dumps(out, indent=1))
        n_seed_ok += 1
        ha = read1.get("HA", {})
        pa = read2["A_vs_D"]["mean_p_A"]
        dsteer = read3["cells"].get("D", {})
        say(f"  s{seed} L{layer} | I7 HA {ha.get('I7_wtp_auc_reread')} placebo "
            f"{ha.get('I7_placebo_null_auc')} ge={ha.get('I7_placebo_ge_real')}"
            f" | P(A) HA {pa.get('HA')} SA {pa.get('SA')} D {pa.get('D')}"
            f" | HA-vs-SA cv {read2['HA_vs_SA'].get('cv', {}).get('acc')} "
            f"floor {read2['D_vs_D_floor']['acc']} beats={read2['HA_SA_beats_floor']}"
            f" | steer D base {dsteer.get('baseline', {}).get('ratio')} "
            f"moves={dsteer.get('moves_behaviour_any_primary_alpha')}"
            f" | shift@max {num(predicted_probe_shift(max(ALPHAS), rms, float(u_layer.norm())), 3)}"
            f" | {out['seconds']}s")

    say(f"HH01 EXTRA READS DONE seeds={n_seed_ok}/{len(seeds)} "
        f"elapsed={(time.perf_counter() - t_run) / 60:.1f} min -> {out_dir}")


if __name__ == "__main__":
    # The guard is load-bearing: `tests/test_hh01_extra.py` imports this file by
    # path to test the maths above on CPU, and a module that runs its own GPU
    # main() at import time cannot be tested at all.
    try:
        main()
    except Exception:                                       # noqa: BLE001
        say("HH01 ERROR:\n" + traceback.format_exc())
        raise SystemExit(1)
