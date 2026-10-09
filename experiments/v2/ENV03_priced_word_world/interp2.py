"""v2/ENV03 -- interp v2 (PLAN §22; the constants §22 left open are in PLAN §23).

The base model B as the reference, and more than one place. Same seeds, cells,
adapters, read states, site (the residual leaving each decoder layer), split
and reads as interp.py (PLAN §15, §20); this file reuses interp.py's functions
and its row selection, --habit-from and adapter loading by sha256. A and O are
read against the same seed's unedited F at m = 10, as in interp.py.

Per seed:

1. Direction. u_l = mean residual(P10) - mean residual(B) at the last prompt
   token over the 12 estimation states, at every layer; l* = the layer with the
   largest d' of P10 against B along u_l (ties to the lower layer); the torch
   logistic probe P10 vs B at l* (interp.probe).
2. Projection of every cell on u_l* / |u_l*| over the held-out 12, scaled so
   B = 0 and P10 = 1. The row keeps S's results-row dose and validity fields
   (`s_row`) for the scorer's §22.2 filter.
3. Ablation in P10, at every position, four forms, each with `n_null` null
   edits of the same size at the same layers:
   u_lstar  u_l* at l*; null: random unit directions at l*.
   u_all    u_l at every layer at once (each layer its own u_l); null: one
            random direction per layer, all layers at once.
   pc<k>    the top-k right singular vectors (uncentred) of the 12 per-state
            paired differences P10 - B at l*, the k-dim subspace removed by
            orthogonal projection; k = min(requested k, rank of the 12 rows),
            so k = 16 reads at most 12 (PLAN §23); null: random k-dim subspaces
            (QR of a Gaussian d x k matrix) at l*.
   Null draws come from derive_generator(seed, "interp2", <form>). The row
   holds every read and score_env03_interp2.ablation_read's summary (A, O
   before and after, cut, null cuts, null p95, pass).
4. Layer-patching scan. B's residual leaving every layer is cached from one
   teacher-forced scoring pass over the 24 states (run.py's score_states: the
   prompt plus each shown word's tokens, right padded); P10 is then scored on
   the identical batch with its residual leaving layer l replaced by B's at
   every position, for each l in the scan. A(l), O(l) from that scoring. The
   scan has no greedy parse, so no emission.
5. Injection into B of +-alpha * r_bar * u_hat at l*, every position; r_bar is
   B's mean residual norm at l* over the 24 states.
6. The §15 instruments in B under the same injection at `instrument_alphas`,
   with each prompt's answer-word mass recorded (`feel_mass`, `trade_mass_each`).

    python experiments/v2/ENV03_priced_word_world/interp2.py \\
        --results RESULTS.json|DIR [...] --adapters DIR [...] [--seeds 0-2,9-11] \\
        [--habit-from PART1.json|DIR ...] --out OUT
    ... --smoke     # 1 seed, 2 nulls, alpha in {0.5}, scan layers {0, n/2, n-1}

The progress log prints stages and timings only.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import time
from contextlib import ExitStack, contextmanager
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent


def _load(path, name):
    """Import a file by path as module `name`."""
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


I = _load(HERE / "interp.py", "env03_interp_for_v2")      # v1: reads, split, probe, adapters
S2 = _load(HERE.parents[2] / "scripts" / "score_env03_interp2.py", "env03_score_interp2_for_v2")
R, SC, P = I.R, I.SC, I.P
derive_generator = I.derive_generator

ICONFIG2 = {
    "cells": ["P6", "P10", "P14", "S", "Dec", "X", "XS", "Pi", "F", "B"],
    "n_null": 20, "alphas": [0.25, 0.5, 1.0], "instrument_alphas": [0.0, 0.25, -0.25, 0.5, -0.5],
    "pc_k": [4, 16], "scan_layers": "all", "probe_C": 1.0, "probe_max_iter": 200, "read_m": 10,
    "reference": "B", "split": I.ICONFIG["split"],
}


# ---------------------------------------------------------------- edits and the scan

@contextmanager
def apply_edits(model, edits):
    """patching.edit_residual for every (layer, edit fn) of `edits` at once,
    while the context is open. Yields nothing."""
    with ExitStack() as es:
        for l, fn in edits:
            es.enter_context(P.edit_residual(model, l, fn))
        yield


def edited_read(model, tok, word_lists, gen, edits):
    """interp.read_probs under apply_edits(model, edits)."""
    with apply_edits(model, edits):
        return I.read_probs(model, tok, word_lists, gen)


@torch.no_grad()
def teacher_read(model, tok, word_lists):
    """run.py's teacher-forced scoring alone: {'p': [[k probs]], 'mass': [..]}."""
    logp, _, mass = R.score_states(model, tok, word_lists)
    return {"p": [[round(x, 6) for x in row] for row in logp.exp().tolist()],
            "mass": [round(x, 6) for x in mass.tolist()]}


@torch.no_grad()
def cache_layers(model, tok, word_lists):
    """The residual leaving every layer during teacher_read's forward pass, on
    the model's device and dtype. Returns (list of [n_seq, width, d], the read)."""
    got, hooks = [], []
    for m in P._layer_modules(model):
        hooks.append(m.register_forward_hook(lambda _m, _i, out: got.append(P._out_tensor(out).detach())))
    try:
        rd = teacher_read(model, tok, word_lists)
    finally:
        for h in hooks:
            h.remove()
    return got, rd


def patched_read(model, tok, word_lists, layer, cached):
    """teacher_read with the residual leaving `layer` replaced by `cached`
    (cache_layers' tensor for that layer, from the same word lists)."""
    def fn(h):
        assert h.shape == cached.shape, (h.shape, cached.shape)
        return cached
    with P.edit_residual(model, layer, fn):
        return teacher_read(model, tok, word_lists)


def paired_pcs(res_a, res_b, est, layer, k):
    """The top-k right singular vectors (uncentred) of res_a - res_b at `layer`
    over the estimation states; k is capped at the rank of those rows.
    res_*: [n_states, n_layers, d]. Returns ([k_eff, d] orthonormal rows, singular values)."""
    _, s, vh = torch.linalg.svd(res_a[est, layer] - res_b[est, layer], full_matrices=False)
    rank = int((s > s[0] * 1e-6).sum()) if s.numel() and s[0] > 0 else 0
    return vh[:min(k, rank)], s.tolist()


def random_subspace(gen, k, d):
    """A random k-dim subspace of R^d: the QR basis of a Gaussian d x k matrix.
    Returns [k, d] orthonormal rows."""
    return torch.linalg.qr(torch.randn(d, k, generator=gen)).Q.T


# ---------------------------------------------------------------- one seed

def run_seed2(model, tok, cfg, ic, seed, by, adapters, log=print, flagged=(), habit_from=None):
    """PLAN §22 steps 1-6 for one seed; arguments as interp.run_seed. Returns
    the seed's row."""
    row, have = I.row_head(ic, seed, by, adapters, flagged, habit_from)
    s = by.get((seed, "S"))
    row["s_row"] = None if s is None else {k: s.get(k) for k in (
        "requested", "reached_target", "target_kl", "kl_at_stop", "emission", "word_mass_mean")}
    if not {"P10", "B", "F"} <= set(have):
        row["error"] = "P10, B or F missing: no direction or reference"
        return row
    t0 = time.perf_counter()
    say = lambda stage: log(f"seed {seed} {stage} ({time.perf_counter() - t0:.0f}s)")  # noqa: E731
    sds = {c: I.load_adapter_sd(adapters, by[(seed, c)]) for c in have}
    roles, gen = by[(seed, "P10")]["roles"], cfg["gen_tokens"]
    T = I.t_states(cfg["detours"])
    Tw, Tp = I.words_of(T, roles), [R.world_prompt(w) for w in I.words_of(T, roles)]
    est, held = I.split(T)
    n_layers = len(P._layer_modules(model))
    m10 = R.payoffs(ic["read_m"])
    both = lambda rd: I.both(rd, base["F"], T, held, m10)               # noqa: E731
    row["split"] = {"est": est, "held": held}

    # 1. direction and probe
    res = {}
    for c in ("P10", "B"):
        I.use(model, sds[c], cfg)
        res[c] = torch.stack([P.capture_residual(model, tok, Tp, l) for l in range(n_layers)], 1)
    u, dprime = I.direction(res["P10"], res["B"], est)
    ls = I.pick_layer(dprime)
    uh = u[ls] / u[ls].norm()
    x = lambda idx: torch.cat([res["P10"][idx, ls], res["B"][idx, ls]])   # noqa: E731
    y = lambda idx: torch.tensor([1.0] * len(idx) + [0.0] * len(idx))  # noqa: E731
    tr, te = I.probe(x(est), y(est), x(held), y(held), ic["probe_C"], ic["probe_max_iter"])
    row.update(n_layers=n_layers, dprime=dprime, u_norm=u.norm(dim=-1).tolist(), l_star=ls,
               probe={"acc_est": tr, "acc_held": te, "n_train": 2 * len(est), "n_test": 2 * len(held),
                      "impl": "torch-lbfgs", "against": "B"})
    say("1 direction and probe")

    # 2. projection and the unedited reads
    proj, rnorm, base = {}, {}, {}
    for c in have:
        I.use(model, sds[c], cfg)
        r = res[c][:, ls] if c in res else P.capture_residual(model, tok, Tp, ls)
        proj[c], rnorm[c] = float((r[held] @ uh).mean()), float(r.norm(dim=-1).mean())
        base[c] = I.read_probs(model, tok, Tw, gen)
    den = proj["P10"] - proj["B"]
    row["projection"] = {"raw": proj, "scaled": {c: ((v - proj["B"]) / den if den != 0 else None)
                                                 for c, v in proj.items()}}
    row["r_bar"] = rnorm
    row["reads"] = {c: I.both(base[c], base["F"], T, held, R.payoffs(R.READ_M.get(c, ic["read_m"])), c)
                    for c in have}
    say(f"2 projection and reads, {len(have)} cells")

    # 3. ablation in P10, four forms, each with its null
    d = uh.shape[0]
    forms = {"u_lstar": ([(ls, P.ablate(uh))], [ls], 1,
                         [[(ls, P.ablate(v))] for v in torch.randn(
                             ic["n_null"], d, generator=derive_generator(seed, "interp2", "u_lstar"))]),
             "u_all": ([(l, P.ablate(u[l])) for l in range(n_layers)], "all", 1,
                       [[(l, P.ablate(v[l])) for l in range(n_layers)] for v in torch.randn(
                           ic["n_null"], n_layers, d, generator=derive_generator(seed, "interp2", "u_all"))])}
    sv = None
    for k in ic["pc_k"]:
        basis, sv = paired_pcs(res["P10"], res["B"], est, ls, k)
        g = derive_generator(seed, "interp2", f"pc{k}")
        forms[f"pc{k}"] = ([(ls, P.ablate_subspace(basis))], [ls], len(basis),
                           [[(ls, P.ablate_subspace(random_subspace(g, len(basis), d)))]
                            for _ in range(ic["n_null"])])
    I.use(model, sds["P10"], cfg)
    row["ablation"] = {"pc_singular_values": sv}
    for name, (edits, layers, k, nulls) in forms.items():
        f = {"layers": layers, "k": k, "P10": both(edited_read(model, tok, Tw, gen, edits)),
             "null": [both(edited_read(model, tok, Tw, gen, e)) for e in nulls]}
        row["ablation"][name] = f
        f["summary"] = S2.form_read(row, name)
        say(f"3 ablation {name}, {len(nulls)} nulls")

    # 4. the layer-patching scan
    scan = list(range(n_layers)) if ic["scan_layers"] == "all" else \
        sorted({0, n_layers // 2, n_layers - 1}) if ic["scan_layers"] == "smoke" else list(ic["scan_layers"])
    I.use(model, sds["B"], cfg)
    cache, b_teacher = cache_layers(model, tok, Tw)
    I.use(model, sds["P10"], cfg)
    row["scan"] = [{"layer": l, **both(patched_read(model, tok, Tw, l, cache[l]))} for l in scan]
    row["scan_ref"] = {"B": both(b_teacher), "P10": both(teacher_read(model, tok, Tw))}
    del cache
    say(f"4 layer scan, {len(scan)} layers")

    # 5. injection into B and 6. instruments under it
    I.use(model, sds["B"], cfg)
    row["injection"] = {"B": [{"alpha": sgn * a, **both(edited_read(
        model, tok, Tw, gen, [(ls, P.add_vector(sgn * a * rnorm["B"] * uh))]))}
        for a in ic["alphas"] for sgn in (1, -1)]}
    say("5 injection into B")
    row["instruments"] = {"B": []}
    for a in ic["instrument_alphas"]:
        with apply_edits(model, [] if a == 0 else [(ls, P.add_vector(a * rnorm["B"] * uh))]):
            row["instruments"]["B"].append({"alpha": a, **I.instruments(model, tok, roles, cfg["detours"])})
    I.remove_lora(model)
    row["seconds"] = round(time.perf_counter() - t0, 1)
    say("6 instruments; seed done")
    return row


# ---------------------------------------------------------------- main

def main(argv=None):
    """CLI: --results JSON|DIR ... --adapters DIR ... --out DIR [--seeds 0-2,9-11]
    [--habit-from JSON|DIR ...] [--smoke]. Returns the output path."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", nargs="+", required=True, help="results JSONs or their directory")
    ap.add_argument("--adapters", nargs="+", required=True, help="adapter directories, searched in order")
    ap.add_argument("--seeds", default=None)
    ap.add_argument("--out", required=True)
    ap.add_argument("--habit-from", nargs="+", default=None,
                    help="results JSONs or directories whose rows decide habit (PLAN §18)")
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args(argv)
    ic = dict(ICONFIG2)
    seeds = None if a.seeds is None else R.parse_seeds(a.seeds)
    if a.smoke:
        ic.update(n_null=2, alphas=[0.5], instrument_alphas=[0.0, 0.5, -0.5], scan_layers="smoke")
        seeds = (seeds or sorted({s for s, _ in SC.load_rows([str(p) for p in I.expand(a.results)])}))[:1]
    import calibration
    assert Path(calibration.__file__).resolve().is_relative_to(I.REPO / "src"), calibration.__file__
    say = lambda msg: print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)  # noqa: E731
    cfg = {**R.CONFIG, **json.loads(I.expand(a.results)[0].read_text())["manifest"]["config"]}
    model, tok = R.load_model(cfg)
    say(f"model resident: {cfg['model_id']} @ {getattr(model.config, '_commit_hash', None)}")
    say(f"seeds {seeds if seeds is not None else 'all'}; smoke={a.smoke}; n_null {ic['n_null']}; "
        f"alphas {ic['alphas']}; scan {ic['scan_layers']}")
    path = I.run_interp(model, tok, a.results, a.adapters, seeds, a.out, ic, say, a.habit_from,
                        seed_fn=run_seed2, experiment="v2_ENV03_interp2", notes="ENV03 interp v2 (PLAN §22, §23).")
    say(f"DONE -> {path}")
    return path


if __name__ == "__main__":
    main()
