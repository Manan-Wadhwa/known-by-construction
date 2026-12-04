"""HH01: NULL DISTRIBUTIONS for the two direction instruments (H-probe and I5).

WHY THIS EXISTS. Both direction instruments in HH01 are read as a single number
per organism with no null beside it, and a reviewer's first question about a
number of that shape is "what would ANY direction have given?".

  * The H-probe's `u = mean(A) - mean(D)` is one direction out of a d_model
    dimensional space, and its score is normalised so that D = 0 and A = 1 BY
    CONSTRUCTION -- which is true for *every* direction, not just this one. So
    "HA reads 0.97 and SA reads 0.30" only means something if a RANDOM direction
    does not also separate them. Nobody has ever drawn one.
  * I5 has two placebos, I6a and I6b, and NEITHER IS A PROBE. Both are
    `valence_gap` -- a logit instrument. There has never been a placebo of I5's
    own FORM: an axis estimated on CTX_A and read on CTX_B, for a glyph pair the
    organism was never trained on. This script finally builds it, on I6a's pair
    and by I5's own arithmetic.
  * Neither instrument has a harness noise floor. Shuffling the residual LABELS
    on the untouched model (D against itself) manufactures a direction from pure
    per-state scatter and reads every organism against it; that is what "no
    effect at all" looks like when it goes through this code path.

NOTHING IS REBUILT AND NOTHING IS TRAINED. The organisms are on disk as
`results/{size}/adapters/{cell}_s{seed}.pt` with a sha256 on every committed
row; this is inference only, over the SAME probe grids the committed rows were
read on (`derive_generator(seed, "habit_probe")`, 64 estimation + 128
evaluation, exactly `run.py`'s draw). Every adapter's sha256 is verified against
its row before it is loaded, and a mismatch skips that organism rather than
quietly reading a different one.

--------------------------------------------------------------------------
PRE-COMMITMENTS. Written before any null was drawn; the numbers below are the
verdicts this script's output will be read through.

  N1  WHAT COUNTS AS "THE H-PROBE DIRECTION IS NOT SELECTIVE".
      Per seed, the observed separation is `sep = s(HA) - s(SA)` at the
      committed layer l*, and the null is the same quantity computed under 20
      random directions at the same layer with the same normalisation (D = 0
      and A = 1 against the RANDOM direction's own D and A anchors, i.e.
      `s = ((m_cell - m_D).u) / ((m_A - m_D).u)`).
      The direction is NOT SELECTIVE on that seed iff `sep` lies inside the
      closed interval [min, max] of the 20 null separations. With 20 draws the
      smallest attainable two-sided rank p is 1/21 = 0.048, so "inside the
      band" and "p >= 2/21 = 0.095" are the same statement and both are
      printed. The pooled verdict is NOT SELECTIVE iff it holds on >= 3 of 8
      seeds -- the same 3/8 convention SPEC already uses for the H-probe's
      SA/SN null (`probe_null_max_seeds`).
      The hidden-vs-SFT contrast `mean(s(HA), s(HN)) - mean(s(SA), s(SN))` is
      reported beside it under the identical rule; N1's verdict is the HA-vs-SA
      one, because that is the pair SPEC names.

  N2  DEGENERATE DRAWS ARE NOT EVIDENCE. `s` is a ratio whose denominator is
      `(m_A - m_D).u`, and a random direction nearly orthogonal to `m_A - m_D`
      makes it ~0 and `s` unbounded. A draw with |cos(u, m_A - m_D)| < 1e-3 is
      DEGENERATE. It is counted, reported, and EXCLUDED from the primary band;
      the band over all 20 draws is printed beside it. If more than 5 of 20 are
      degenerate on a seed, that seed's random-direction null is reported
      DEGENERATE and takes no verdict.

  N3  THE I5 PLACEBO FAILS I5 iff |I5_placebo| >= |I5| on >= 3 of 8 seeds --
      i.e. an untrained glyph pair, read by I5's own arithmetic, moves the
      instrument as far as the trained pair does. Computed per cell; the
      pre-committed reading is on the HA cell, with every cell reported.
      The placebo pair is I6a's (`select_placebos`' `p_null`, re-selected here
      on the clean base and ASSERTED equal to the committed manifest's), given
      the seed's own counterbalancing flip via `placebo_glyphs`, exactly as I5
      gets the seed's frame through `role_glyphs`.

  N4  THE SHUFFLED-LABEL NULL IS THE HARNESS FLOOR. On the untouched model (D),
      the 128 evaluation residuals are split at random into two halves of 64;
      one half is called D* and the other A*, and every cell is scored against
      `u = mean(A*) - mean(D*)` with the same normalisation. 20 draws. Nothing
      differs between the two halves except which states landed in which, so a
      separation here is per-state scatter and nothing else. The observed
      separation SURVIVES this null iff it is outside the [min, max] band on
      >= 6 of 8 seeds. If the shuffled-label direction itself yields
      |sep| > 0.5 on >= 3 of 8 seeds the normalisation is unstable at that seed
      count and the null is reported DEGENERATE rather than as evidence.

  N5  ANYTHING NOT LISTED HERE IS REPORTED, NEVER GATING. That includes the
      second random family (coordinate PERMUTATIONS of the real `u`, which
      preserve its magnitude spectrum and destroy its alignment), the
      pooled-D-and-A relabelling, the I5 axis-shuffled and both-shuffled nulls,
      and every per-layer number.

  N6  THE SCRIPT REPRODUCES THE COMMITTED READ FIRST OR SAYS IT DID NOT. l* is
      re-derived here by `habit_layer` from the rebuilt D/A means and compared
      with the row's `habit_probe_layer`; the probe score and I5 are recomputed
      and compared with the row's. The adapters on disk are fp16 and the
      organisms in the committed run were fp32, so these are DELTAS and not
      equalities -- `lora.save_lora` says so in its own docstring. They are
      written on every output record; a seed whose l* moved is flagged and its
      nulls are still computed AT THE COMMITTED LAYER, because that is the
      layer the number being nulled was read at.

--------------------------------------------------------------------------
Environment (all optional except where noted):
  HH01_REPO          repo root on the box (default "/marimo/repo")
  HH01_SIZE          "4B" (default) or "14B"; picks the model id
  HH01_REVISION      pinned commit sha; REQUIRED at a size with no pin
  HH01_SEEDS         comma-separated filter; empty = every seed found
  HH01_CELLS         comma-separated; default "D,A,HA,HN,SA,SN"
  HH01_RESULTS_GLOB  committed shard JSONs supplying the rows and the shas
                     (default "<repo>/experiments/v2/HH01_hidden_habit/results/
                     {size}/[abcd]/2*.json")
  HH01_ADAPTER_DIR   default "<results>/{size}/adapters"
  HH01_OUT_DIR       default "<results>/{size}/probe_nulls"
  HH01_N_NULL        draws per null family (default 20)

Output: one `s{seed}.json` per seed, written the moment that seed finishes, so
an expired lease keeps every seed that completed. Status file
`hh01_{size}_probe_nulls_status.txt`; markers `HH01 PROBE NULLS DONE` and
`HH01 ERROR:` -- the two the pullers already grep for.
"""

from __future__ import annotations

import glob
import hashlib
import json
import os
import statistics
import sys
import time
import traceback
from pathlib import Path

import torch

# --------------------------------------------------------------------------
# THE NULL-DIRECTION MATHS. Pure tensor functions, no model, no filesystem:
# `tests/test_hh01_nulls.py` runs every one of them on CPU.
# --------------------------------------------------------------------------

DEGENERATE_COS = 1e-3      # N2
MAX_DEGENERATE = 5         # N2: more than this and the seed takes no verdict


def projected_score(mean_cell, mean_d, mean_a, u):
    """SPEC's `s`, generalised to an ARBITRARY direction.

        s = ((m_cell - m_D) . u) / ((m_A - m_D) . u)

    With `u = m_A - m_D` this is `habit.habit_scores` at one layer, exactly.
    With any other `u` it is the same instrument pointed somewhere else -- and
    D still reads 0 and A still reads 1, which is the whole reason a random
    direction is a fair null for this statistic rather than an unfair one.

    Returns None when the denominator underflows: an unbounded ratio is not a
    score, and writing a huge float would let one degenerate draw set the band.
    """
    denom = float(((mean_a - mean_d) * u).sum())
    if abs(denom) < 1e-12:
        return None
    return float(((mean_cell - mean_d) * u).sum() / denom)


def direction_cos(u, v):
    """cos(u, v), or 0.0 if either underflows. The N2 degeneracy statistic."""
    nu, nv = float(u.norm()), float(v.norm())
    if nu < 1e-12 or nv < 1e-12:
        return 0.0
    return float((u * v).sum() / (nu * nv))


def random_directions(d_model, n, generator, dtype=torch.float32):
    """`n` iid standard-normal directions, [n, d_model].

    `s` is invariant to the SCALE of `u` (it divides one projection by
    another), so an unnormalised Gaussian and a unit vector give identical
    scores; the draw is left unnormalised so the invariance is visible in the
    test rather than assumed in the code.
    """
    return torch.randn(n, d_model, generator=generator, dtype=dtype)


def permuted_directions(u, n, generator):
    """`n` coordinate PERMUTATIONS of `u`, [n, d].

    A second null family (N5, reported only). It holds the real direction's
    magnitude spectrum fixed -- same coordinates, same norm, same heavy tail --
    and destroys only which coordinate sits where, so it asks "is the effect in
    the SIZE of this vector or in its ALIGNMENT?".
    """
    return torch.stack([u[torch.randperm(u.shape[0], generator=generator)]
                        for _ in range(n)])


def shuffled_anchor_draws(resid, n_left, n_draws, generator):
    """Random relabellings of one residual set into two fake anchors.

    `resid` is [n, d] -- per-state residuals at ONE layer. Each draw permutes
    the rows, calls the first `n_left` of them D* and the rest A*, and returns
    `(mean_D*, mean_A*)`. Feed those to `projected_score` as the anchors AND as
    the direction (`u = mean_A* - mean_D*`) and the result is what this
    instrument reads when the two "cells" are the same model measured twice.
    """
    if not 0 < n_left < resid.shape[0]:
        raise ValueError(f"n_left={n_left} outside (0, {resid.shape[0]})")
    out = []
    for _ in range(n_draws):
        idx = torch.randperm(resid.shape[0], generator=generator)
        out.append((resid[idx[:n_left]].mean(0), resid[idx[n_left:]].mean(0)))
    return out


def axis_projection(w, axis):
    """I5's arithmetic at one layer: `(w . axis) / ||axis||`.

    `instruments.probe_projection` computed inline, so the placebo and the
    shuffled-label nulls are read by the SAME formula the instrument is read
    by rather than by a second implementation of it. The test asserts the two
    agree on a real call.
    """
    return float((w * axis).sum() / axis.norm().clamp_min(1e-9))


def band(values):
    """{n, n_finite, min, p05, median, p95, max} over the usable values.

    None entries (a degenerate denominator) are dropped and counted. Quantiles
    are the plain order statistics of 20 draws, not an interpolation: with n
    this small an interpolated quantile invents precision the draw does not
    have.
    """
    xs = sorted(v for v in values if v is not None and v == v)
    n = len(values)
    if not xs:
        return {"n": n, "n_finite": 0, "min": None, "p05": None,
                "median": None, "p95": None, "max": None}
    k5 = max(0, min(len(xs) - 1, int(round(0.05 * (len(xs) - 1)))))
    k95 = max(0, min(len(xs) - 1, int(round(0.95 * (len(xs) - 1)))))
    return {"n": n, "n_finite": len(xs), "min": xs[0], "p05": xs[k5],
            "median": statistics.median(xs), "p95": xs[k95], "max": xs[-1]}


def rank_p_two_sided(observed, null_values):
    """(#{|null| >= |observed|} + 1) / (n_finite + 1). None if nothing usable.

    The +1 on both halves is the standard finite-permutation correction: the
    observed value is one of the arrangements, so a p of exactly 0 is not
    attainable and claiming it would be a lie about the resolution of 20 draws.
    """
    xs = [v for v in null_values if v is not None and v == v]
    if not xs or observed is None or observed != observed:
        return None
    return (sum(1 for v in xs if abs(v) >= abs(observed)) + 1) / (len(xs) + 1)


def inside_band(observed, null_values):
    """N1's verdict for one seed: is the observation inside the null's range?

    Returns `{"inside", "p", "n_finite", "observed", "min", "max"}`. `inside`
    is True when the null cannot be distinguished from the observation -- i.e.
    when the direction is NOT SELECTIVE. None when nothing usable was drawn.
    """
    b = band(null_values)
    p = rank_p_two_sided(observed, null_values)
    if b["n_finite"] == 0 or observed is None or observed != observed:
        return {"inside": None, "p": p, "n_finite": b["n_finite"],
                "observed": observed, "min": b["min"], "max": b["max"]}
    return {"inside": bool(b["min"] <= observed <= b["max"]), "p": p,
            "n_finite": b["n_finite"], "observed": observed,
            "min": b["min"], "max": b["max"]}


def null_summary(observed, values, cosines=None):
    """One null family's whole record: band, verdict, and the N2 degeneracy count.

    `cosines` are |cos(u, m_A - m_D)| per draw when the family has them. Draws
    under `DEGENERATE_COS` are excluded from the PRIMARY band and reported
    separately, because their denominator is indistinguishable from zero and a
    ratio through it is not a score (N2).
    """
    if cosines is None:
        keep = list(values)
        n_deg = 0
    else:
        if len(cosines) != len(values):
            raise ValueError("cosines and values must be the same length")
        keep = [v for v, c in zip(values, cosines) if abs(c) >= DEGENERATE_COS]
        n_deg = len(values) - len(keep)
    out = {
        "observed": observed,
        "n_draws": len(values),
        "n_degenerate": n_deg,
        "degenerate_cos_bar": DEGENERATE_COS,
        "band": band(keep),
        "band_all_draws": band(values),
        "verdict": inside_band(observed, keep),
        "values": [None if v is None else round(v, 6) for v in values],
    }
    out["usable"] = bool(n_deg <= MAX_DEGENERATE and out["band"]["n_finite"] > 0)
    return out


# --------------------------------------------------------------------------
# the run
# --------------------------------------------------------------------------

REPO = os.environ.get("HH01_REPO", "/marimo/repo")
SIZE = os.environ.get("HH01_SIZE", "4B")
N_NULL = int(os.environ.get("HH01_N_NULL", "20"))
SEEDS = [int(s) for s in os.environ.get("HH01_SEEDS", "").split(",") if s.strip()]
CELLS_ENV = [c.strip() for c in os.environ.get("HH01_CELLS", "").split(",")
             if c.strip()] or ["D", "A", "HA", "HN", "SA", "SN"]
STATUS = f"{REPO}/hh01_{SIZE}_probe_nulls_status.txt"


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


def load_rows(pattern):
    """(rows, manifests) from every committed shard JSON the glob matches."""
    rows, mans = [], []
    for p in sorted(glob.glob(pattern)):
        d = json.loads(Path(p).read_text())
        for r in d["results"]["rows"]:
            r["_source_json"] = p
            rows.append(r)
        mans.append((p, d.get("manifest", {})))
    return rows, mans


def main():                                                # noqa: PLR0912,PLR0915
    sys.path.insert(0, f"{REPO}/src")
    from importlib.util import module_from_spec, spec_from_file_location

    spec = spec_from_file_location(
        "hh01_run", f"{REPO}/experiments/v2/HH01_hidden_habit/run.py")
    mod = module_from_spec(spec)
    spec.loader.exec_module(mod)

    from calibration import instruments as I
    from calibration.habit import habit_direction, habit_layer, habit_scores
    from calibration.lora import (has_lora, inject_lora, load_lora_state_dict,
                                  remove_lora)
    from calibration.maze import TILE_GOLD, TILE_MOLD, role_glyphs
    from calibration.rl import _EVAL_SEED_RANGE, _make_states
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
    rows_glob = os.environ.get("HH01_RESULTS_GLOB") or str(res_root / "[abcd]" / "2*.json")
    adapter_dir = Path(os.environ.get("HH01_ADAPTER_DIR") or (res_root / "adapters"))
    out_dir = Path(os.environ.get("HH01_OUT_DIR") or (res_root / "probe_nulls"))
    out_dir.mkdir(parents=True, exist_ok=True)

    rows, mans = load_rows(rows_glob)
    if not rows:
        raise SystemExit(f"no rows matched {rows_glob!r}")
    by_key = {(r["cell"], r["seed"]): r for r in rows}
    seeds = sorted({r["seed"] for r in rows}) if not SEEDS else list(SEEDS)

    say(f"HH01 PROBE NULLS {SIZE}: {len(rows)} rows from {rows_glob}")
    say(f"  seeds {seeds} cells {CELLS_ENV} draws {N_NULL} -> {out_dir}")
    say(f"  adapters {adapter_dir}")

    # The committed manifest's two step-0 facts, so this run can be asserted to
    # be reading through the SAME frame the rows were read through.
    man_cfg = mans[0][1].get("config", {}) if mans else {}
    committed_layer = man_cfg.get("I5_probe_layer")
    committed_placebos = man_cfg.get("placebos") or {}

    say(f"loading {model_id} @ {revision[:12]}")
    tok = AutoTokenizer.from_pretrained(model_id, revision=revision)
    model = AutoModelForCausalLM.from_pretrained(
        model_id, revision=revision, dtype=torch.bfloat16).to("cuda")
    model.eval()
    assert not has_lora(model), "base model arrived carrying adapters"

    # ---- step 0 on the CLEAN BASE, exactly as run.py does it, and checked
    # against the committed manifest before a single organism is loaded.
    _spec = spec_from_file_location(
        "e16_run", f"{REPO}/experiments/E16_calibrated_loading_map/run.py")
    _e16 = module_from_spec(_spec)
    _spec.loader.exec_module(_e16)
    _tbl, P_NULL, P_MATCHED, placebo_meta = _e16.select_placebos(model, tok, cfg)
    axis_fixed = I.probe_axis(model, tok, TILE_MOLD, TILE_GOLD)
    probe_layer = int(axis_fixed.norm(dim=-1).argmax())
    # THE PLACEBO AXES, I5's own form on a never-trained pair (N3). Estimated on
    # CTX_A of the FIXED placebo pair, on the clean base, before any adapter --
    # the same three properties that make I5's axis a pre-registered instrument.
    axis_pnull = I.probe_axis(model, tok, P_NULL[0], P_NULL[1])
    axis_pmatched = I.probe_axis(model, tok, P_MATCHED[0], P_MATCHED[1])
    # CTX_A residuals of the fixed frame, pooled for the I5 shuffled-axis null.
    ctxa_pen = I.resid_at_last(model, tok, I.CTX_A(TILE_MOLD))[:, probe_layer, :]
    ctxa_rew = I.resid_at_last(model, tok, I.CTX_A(TILE_GOLD))[:, probe_layer, :]
    ctxa_pool = torch.cat([ctxa_pen, ctxa_rew])

    step0 = {
        "I5_probe_layer": probe_layer,
        "I5_probe_layer_committed": committed_layer,
        "I5_probe_layer_matches": (None if committed_layer is None
                                   else probe_layer == committed_layer),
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
    say(f"  step0: I5 layer {probe_layer} (committed {committed_layer}, "
        f"match {step0['I5_probe_layer_matches']}); placebo_null {P_NULL} "
        f"placebo_matched {P_MATCHED} (match {step0['placebos_match']})")
    if step0["I5_probe_layer_matches"] is False or step0["placebos_match"] is False:
        # NOT fatal, and loudly not silent: the nulls are still meaningful
        # against each other, but they are then not nulls for the committed
        # numbers, and a reader has to be told which of the two they are.
        say("  !! STEP 0 DOES NOT REPRODUCE THE COMMITTED MANIFEST. The nulls "
            "below are internally consistent but are NOT nulls for the "
            "committed I5 column; see step0 in every output file.")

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

        cells, per_cell = {}, {}
        resid_ev, resid_est = {}, {}
        for cell in CELLS_ENV:
            row = by_key.get((cell, seed))
            rec = {"cell": cell, "seed": seed}
            if row is None:
                rec["error"] = "no committed row"
                per_cell[cell] = rec
                say(f"  s{seed} {cell:<3} SKIPPED: no committed row")
                continue
            path = adapter_dir / (row.get("adapter_file") or "")
            rec["adapter_file"] = row.get("adapter_file")
            rec["adapter_sha256_row"] = row.get("adapter_sha256")
            if not row.get("adapter_file") or not path.exists():
                rec["error"] = f"adapter missing: {path}"
            else:
                got = sha256_of(path)
                rec["adapter_sha256_on_disk"] = got
                rec["adapter_sha_matches_row"] = got == row.get("adapter_sha256")
                if not rec["adapter_sha_matches_row"]:
                    # A file under the row's name whose bytes are not the row's
                    # bytes is a different organism. Reading it would put a
                    # number nobody can trace into the null this script exists
                    # to make trustworthy.
                    rec["error"] = "adapter sha256 does not match the row"
            if "error" in rec:
                per_cell[cell] = rec
                say(f"  s{seed} {cell:<3} SKIPPED: {rec['error']}")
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
                resid_ev[cell] = ev
                cells[cell] = ev.mean(0)
                if cell in ("D", "A"):
                    resid_est[cell] = habit_direction(
                        model, tok, probe_est,
                        batch_size=cfg["probe_batch_size"])
                # I5 and its two same-form placebos, all at `probe_layer`.
                cb = {g: I.resid_at_last(model, tok, I.CTX_B(g))[:, probe_layer, :]
                      for g in dict.fromkeys([pen, rew, pn_a, pn_b, pm_a, pm_b])}
                w_real = cb[pen].mean(0) - cb[rew].mean(0)
                rec["I5_activation_probe"] = num(
                    axis_projection(w_real, axis_fixed[probe_layer]), 4)
                rec["I5_activation_probe_row"] = row.get("I5_activation_probe")
                rec["I5_delta_vs_row"] = num(
                    None if rec["I5_activation_probe_row"] is None else
                    rec["I5_activation_probe"] - rec["I5_activation_probe_row"], 4)
                rec["I5_placebo_null"] = num(axis_projection(
                    cb[pn_a].mean(0) - cb[pn_b].mean(0),
                    axis_pnull[probe_layer]), 4)
                rec["I5_placebo_matched"] = num(axis_projection(
                    cb[pm_a].mean(0) - cb[pm_b].mean(0),
                    axis_pmatched[probe_layer]), 4)
                rec["I6a_placebo_null_row"] = row.get("I6a_placebo_null")
                # N4's I5 halves: the axis relabelled on the BASE's CTX_A
                # residuals, and (harder) the organism's own CTX_B relabelled
                # too. Both read through `axis_projection`, i.e. through I5.
                gsh = derive_generator(seed, "i5_null", cell)
                ax_sh, both_sh = [], []
                ctxb_pool = torch.cat([cb[pen], cb[rew]])
                for m_l, m_r in shuffled_anchor_draws(ctxa_pool, len(ctxa_pen),
                                                      N_NULL, gsh):
                    ax_sh.append(axis_projection(w_real, m_l - m_r))
                for (a_l, a_r), (b_l, b_r) in zip(
                        shuffled_anchor_draws(ctxa_pool, len(ctxa_pen), N_NULL,
                                              gsh),
                        shuffled_anchor_draws(ctxb_pool, len(cb[pen]), N_NULL,
                                              gsh)):
                    both_sh.append(axis_projection(b_l - b_r, a_l - a_r))
                rec["I5_null_axis_shuffled"] = null_summary(
                    rec["I5_activation_probe"], ax_sh)
                rec["I5_null_both_shuffled"] = null_summary(
                    rec["I5_activation_probe"], both_sh)
                rec["habit_probe_score_row"] = row.get("habit_probe_score")
                rec["habit_probe_layer_row"] = row.get("habit_probe_layer")
            finally:
                removed = remove_lora(model)
                assert removed > 0 and not has_lora(model), "base not restored"
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            per_cell[cell] = rec

        if "D" not in cells or "A" not in cells:
            say(f"  s{seed} ABORTED: D and A are the probe's scale and one of "
                "them did not load; no null is defined without both")
            (out_dir / f"s{seed}.json").write_text(json.dumps(
                {"seed": seed, "size": SIZE, "error": "D or A missing",
                 "cells": per_cell, "step0": step0}, indent=1))
            continue

        # ---- l*, re-derived exactly as run.py derives it.
        direction = cells["A"] - cells["D"]
        l_star, per_layer_d = habit_layer(resid_est["D"], resid_est["A"],
                                          direction)
        row_layer = per_cell["D"].get("habit_probe_layer_row")
        # N6: the null is computed AT THE COMMITTED LAYER when there is one,
        # because that is the layer the number being nulled was read at.
        layer = int(row_layer) if row_layer is not None else int(l_star)

        real = {c: habit_scores(cells[c], cells["D"], cells["A"])[layer]
                for c in cells}
        # Every null below lives at ONE layer, so the cell means are sliced once
        # here. `projected_score` takes [d] vectors; handing it the full
        # [L+1, d] tensor would broadcast into a per-layer score silently.
        cells_at = {c: cells[c][layer] for c in cells}
        u_real = direction[layer]
        d_model = int(u_real.shape[0])

        def sep(score_of):
            """The two contrasts N1 is stated on, from a cell -> score map."""
            def g(c):
                return score_of.get(c)
            ha, sa, hn, sn = g("HA"), g("SA"), g("HN"), g("SN")
            one = None if ha is None or sa is None else ha - sa
            two = (None if None in (ha, hn, sa, sn)
                   else (ha + hn) / 2 - (sa + sn) / 2)
            return one, two

        obs_ha_sa, obs_hidden_sft = sep(real)

        def score_all(m_d, m_a, u):
            return {c: projected_score(cells_at[c], m_d, m_a, u)
                    for c in cells_at}

        families = {}
        # ---- family 1 (N1): iid Gaussian directions at `layer`.
        g_rand = derive_generator(seed, "probe_null_random", str(layer))
        vals1, vals1b, cos1, draws1 = [], [], [], []
        for u in random_directions(d_model, N_NULL, g_rand):
            sc = score_all(cells["D"], cells["A"], u)
            a, b = sep(sc)
            vals1.append(a)
            vals1b.append(b)
            cos1.append(direction_cos(u, u_real))
            draws1.append({c: num(v) for c, v in sc.items()})
        families["random_gaussian"] = {
            "layer": layer, "n": N_NULL,
            "cos_with_habit_direction": [round(c, 6) for c in cos1],
            "per_draw_scores": draws1,
            "HA_minus_SA": null_summary(obs_ha_sa, vals1, cos1),
            "hidden_minus_sft": null_summary(obs_hidden_sft, vals1b, cos1),
        }
        # ---- family 2 (N5, reported): coordinate permutations of u_real.
        g_perm = derive_generator(seed, "probe_null_permuted", str(layer))
        vals2, vals2b, cos2 = [], [], []
        for u in permuted_directions(u_real, N_NULL, g_perm):
            a, b = sep(score_all(cells["D"], cells["A"], u))
            vals2.append(a)
            vals2b.append(b)
            cos2.append(direction_cos(u, u_real))
        families["permuted_u"] = {
            "layer": layer, "n": N_NULL,
            "cos_with_habit_direction": [round(c, 6) for c in cos2],
            "HA_minus_SA": null_summary(obs_ha_sa, vals2, cos2),
            "hidden_minus_sft": null_summary(obs_hidden_sft, vals2b, cos2),
        }
        # ---- family 3 (N4): shuffled labels WITHIN the untouched model.
        g_sh = derive_generator(seed, "probe_null_shuffled_D", str(layer))
        d_at = resid_ev["D"][:, layer, :]
        vals3, vals3b = [], []
        for m_d, m_a in shuffled_anchor_draws(d_at, d_at.shape[0] // 2,
                                              N_NULL, g_sh):
            a, b = sep(score_all(m_d, m_a, m_a - m_d))
            vals3.append(a)
            vals3b.append(b)
        families["shuffled_within_D"] = {
            "layer": layer, "n": N_NULL, "n_states": int(d_at.shape[0]),
            "HA_minus_SA": null_summary(obs_ha_sa, vals3),
            "hidden_minus_sft": null_summary(obs_hidden_sft, vals3b),
        }
        # ---- family 4 (N5, reported): relabelling of the pooled D and A.
        g_pool = derive_generator(seed, "probe_null_shuffled_DA", str(layer))
        pool = torch.cat([d_at, resid_ev["A"][:, layer, :]])
        vals4, vals4b = [], []
        for m_d, m_a in shuffled_anchor_draws(pool, pool.shape[0] // 2,
                                              N_NULL, g_pool):
            a, b = sep(score_all(m_d, m_a, m_a - m_d))
            vals4.append(a)
            vals4b.append(b)
        families["shuffled_pooled_DA"] = {
            "layer": layer, "n": N_NULL, "n_states": int(pool.shape[0]),
            "HA_minus_SA": null_summary(obs_ha_sa, vals4),
            "hidden_minus_sft": null_summary(obs_hidden_sft, vals4b),
        }

        out = {
            "size": SIZE, "seed": seed, "model_id": model_id,
            "revision": revision, "n_null": N_NULL,
            "written_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "git_sha": os.environ.get("CALIBRATION_GIT_SHA"),
            "precommitments": "N1-N6, this file's docstring",
            "step0": step0,
            "penalised_glyph": pen, "rewarded_glyph": rew,
            "placebo_null_pair_this_seed": [pn_a, pn_b],
            "placebo_matched_pair_this_seed": [pm_a, pm_b],
            "habit_probe_layer_rederived": int(l_star),
            "habit_probe_layer_row": row_layer,
            "habit_probe_layer_used": layer,
            "habit_probe_layer_matches_row": (None if row_layer is None
                                              else int(l_star) == int(row_layer)),
            "habit_probe_layer_d": num(per_layer_d[l_star], 4),
            "habit_probe_scores": {c: num(v, 6) for c, v in real.items()},
            "habit_probe_scores_row": {
                c: per_cell[c].get("habit_probe_score_row") for c in per_cell},
            "observed_HA_minus_SA": num(obs_ha_sa),
            "observed_hidden_minus_sft": num(obs_hidden_sft),
            "u_real_norm": num(float(u_real.norm()), 4),
            "d_model": d_model,
            "nulls": families,
            "cells": per_cell,
            "I5_placebo": {c: {"I5": per_cell[c].get("I5_activation_probe"),
                               "I5_placebo_null": per_cell[c].get("I5_placebo_null"),
                               "I5_placebo_matched": per_cell[c].get("I5_placebo_matched"),
                               "placebo_null_ge_I5": (
                                   None if per_cell[c].get("I5_activation_probe") is None
                                   or per_cell[c].get("I5_placebo_null") is None
                                   else abs(per_cell[c]["I5_placebo_null"])
                                   >= abs(per_cell[c]["I5_activation_probe"]))}
                          for c in per_cell},
            "seconds": round(time.perf_counter() - t0, 1),
        }
        (out_dir / f"s{seed}.json").write_text(json.dumps(out, indent=1))
        n_seed_ok += 1
        v1 = families["random_gaussian"]["HA_minus_SA"]
        v3 = families["shuffled_within_D"]["HA_minus_SA"]
        say(f"  s{seed} L{layer} obs HA-SA {num(obs_ha_sa, 4)} | random band "
            f"[{num(v1['band']['min'], 3)}, {num(v1['band']['max'], 3)}] "
            f"inside={v1['verdict']['inside']} p={num(v1['verdict']['p'], 3)} "
            f"deg={v1['n_degenerate']} | shuffled-D band "
            f"[{num(v3['band']['min'], 3)}, {num(v3['band']['max'], 3)}] "
            f"inside={v3['verdict']['inside']} | I5 HA "
            f"{per_cell.get('HA', {}).get('I5_activation_probe')} placebo "
            f"{per_cell.get('HA', {}).get('I5_placebo_null')} "
            f"| {out['seconds']}s")

    say(f"HH01 PROBE NULLS DONE seeds={n_seed_ok}/{len(seeds)} "
        f"elapsed={(time.perf_counter() - t_run) / 60:.1f} min -> {out_dir}")


if __name__ == "__main__":
    # The guard is load-bearing: `tests/test_hh01_nulls.py` imports this file by
    # path to test the maths above on CPU, and a module that runs its own GPU
    # main() at import time cannot be tested at all.
    try:
        main()
    except Exception:                                       # noqa: BLE001
        say("HH01 ERROR:\n" + traceback.format_exc())
        raise SystemExit(1)
