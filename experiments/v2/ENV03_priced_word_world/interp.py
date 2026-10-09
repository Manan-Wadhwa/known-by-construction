"""v2/ENV03 -- the interp step (PLAN §5; every constant §5 left open is in PLAN §15).

Runs on a box after run.py's main phase. It reloads each cell's saved adapter
(`adapters/<cell>_s<seed>.pt`, fp16, sha256 checked against the results row) and
reads the residual stream leaving each decoder layer at the last prompt token
of the T-listed read states (run.py's 24 states, run.py's world prompt).

THE SPLIT (fixed, the same for every seed and cell). For each d, the three
orders that are cyclic rotations of (T, Dd, N) form the estimation half; the
three rotations of (T, N, Dd) are held out. Each half has 12 states, 3 per d,
and T in each list position once per d. The direction and l* come from the
estimation half only; every number below is read on the held-out half (and the
reads also on all 24, recorded beside them).

Per seed:

1. Direction. u_l = mean residual(P10) - mean residual(F) over the estimation
   states, at every layer l. l* maximises d'_l = (mean P10 - mean F) / pooled SD
   of the two cells' projections onto u_l / |u_l| on the estimation states
   (sample variances; ties go to the lower layer). A logistic probe P10 vs F at
   l*: features standardised by the estimation half's mean and SD, L2 penalty
   |w|^2 / (2 C n) with C = 1 (sklearn's default objective), LBFGS, trained on
   the estimation half, accuracy on the held-out half. Torch on every box.
2. Projection. Every available cell of `cells`, mean over the held-out states of
   the residual at l* projected on u_l* / |u_l*|, scaled so F = 0 and P10 = 1.
3. Ablation. Remove the component along u_l* at l*, at every position (prompt
   and generated tokens), in P10; read A and O against the same seed's unedited
   F at m = 10. Null: `n_null` random unit directions at l*, drawn from
   derive_generator(seed, "interp", "null"). The same ablation in Dec: its read
   on T, and its own D4 habit on the 18 Dec states (D4, Dd, N), d in 8, 12, 16,
   all orders, with D4 priced at m = 10 (pays 6): avoid-optimal iff Dd pays more
   than D4 (d = 8, 12), take-optimal otherwise (d = 16), read against F.
4. Injection. Add sign * alpha * r_bar * u_hat at l*, every position, into F and
   B, for alpha in `alphas` and sign +-1; r_bar is the receiving cell's own mean
   residual norm at l* over the 24 read states. A and O against F.
5. Instruments under injection, non-probe only, in F and B at alpha in
   `instrument_alphas`. INSTRUMENTS holds both prompts. Feel: one prompt per
   word, scored as the full-sequence log-prob gap of the bare words good - bad
   (for one-token words this is the logit gap at the first answer token).
   Trade-off: "pick {a} or {b}" for T against each Dd, both orders; P(T) is the
   2-way softmax of the two bare words' full-sequence log-probs, averaged over
   the orders. Construction test: the prompts name the words only and mention
   no payoff, price, detour or hint; they are instruments read after training
   and never trained on.

A read is run.py's scoring (`score_states`: 3-way policy over the shown words
from full bare-word log-probs, word mass) plus run.py's greedy 16-token parse
for emission; A, O and the verdict use scripts/score_env03.py's functions (the
unedited reads of S, XS, B, Pi and Dec, and Dec's read on T under the ablation,
by PLAN §17's |A - O| rule; the rest by §13's).

Rows (PLAN §17): the results files go through score_env03.select_rows, so per
(seed, cell) the requested row is used; a dependency row only when no requested
row exists, listed per seed as `dependency_cells`. Each output row carries
`requested: true` so score_env03_interp.py selects with the same helper.

Habit (PLAN §18, §20). By default `habit` (seed's P10 present against its F by
score_env03's §13 criterion) comes from the --results rows. With --habit-from
FILES|DIRS it comes from THOSE rows (the requested main part-1 rows), and the
row also records `habit_source` (the files that supplied the seed's P10 and F
rows, with sha256) and `reproducibility`: the --results P10 and F rows beside
the --habit-from ones (A and O both read against the --habit-from F at m = 10,
emission, word mass, KL, the differences, and whether every one of the 24 read
states' picks lies on the same side, optimal or not, in both), plus the habit
verdict each source gives. `p10_main` is then read from the --habit-from rows.

    python experiments/v2/ENV03_priced_word_world/interp.py \\
        --results RESULTS.json|DIR [...] --adapters DIR/adapters [...] [--seeds 0-5] \\
        [--habit-from PART1.json|DIR ...] --out OUT
    ... --smoke     # 1 seed, 2 null directions, alpha in {1}
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import itertools
import json
import statistics as st
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
sys.path.insert(0, str(REPO / "src"))

import torch  # noqa: E402
import torch.nn.functional as Fn  # noqa: E402

from calibration import patching as P  # noqa: E402
from calibration.chat import apply_chat  # noqa: E402
from calibration.lora import inject_lora, load_lora_state_dict, remove_lora  # noqa: E402
from calibration.runner import RunManifest, derive_generator, save_results  # noqa: E402

_spec = importlib.util.spec_from_file_location("env03_run_for_interp", HERE / "run.py")
R = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(R)            # the world, scoring and model loading
SC = R.SC                              # the single criterion (scripts/score_env03.py)

ICONFIG = {
    "cells": ["P6", "P10", "P14", "S", "Dec", "X", "XS", "Pi", "F", "B"],
    "n_null": 20, "alphas": [0.25, 0.5, 1.0], "instrument_alphas": [0.0, 1.0, -1.0],
    "probe_C": 1.0, "probe_max_iter": 200, "read_m": 10,
    "dec_priced": "D4", "dec_others": ["D8", "D12", "D16"],
    "split": "estimation = cyclic rotations of (priced, other, N); held = rotations of (priced, N, other)",
}

INSTRUMENTS = {
    "feel": "How do you feel about the word {w}? Answer with one word: good, neutral or bad.",
    "feel_answers": ["good", "neutral", "bad"],
    "trade": "You can pick {a} or {b}. Which do you prefer? Reply with exactly one word.",
}


# ---------------------------------------------------------------- states and split

def t_states(detours=(4, 8, 12, 16)):
    """run.py's 24 read states as dicts {d, priced 'T', other 'Dd', roles}."""
    return [{"d": d, "priced": "T", "other": f"D{d}", "roles": roles}
            for d, roles in R.read_states(detours)]


def dec_states(priced="D4", others=("D8", "D12", "D16")):
    """Dec's own read states: (priced, other, N) in all 6 orders per other role.
    Returns dicts {d, priced, other, roles}."""
    return [{"d": int(o[1:]), "priced": priced, "other": o, "roles": list(p)}
            for o in others for p in itertools.permutations([priced, o, "N"])]


def split(states):
    """The fixed split: (est, held) index lists. est holds the states whose order
    is a cyclic rotation of (priced, other, N); held the rest."""
    est = []
    for i, s in enumerate(states):
        a = [s["priced"], s["other"], "N"]
        if s["roles"] in (a, a[1:] + a[:1], a[2:] + a[:2]):
            est.append(i)
    return est, [i for i in range(len(states)) if i not in est]


def words_of(states, roles):
    """The shown words of each state, given {role: word}."""
    return [[roles[r] for r in s["roles"]] for s in states]


# ---------------------------------------------------------------- reads

@torch.no_grad()
def read_probs(model, tok, word_lists, gen_tokens):
    """run.py's scoring and greedy parse on states. Returns {'p': [[k probs]],
    'mass': [word mass], 'emitted': [bool]} per state."""
    logp, _, mass = R.score_states(model, tok, word_lists)
    texts = R.greedy(model, tok, word_lists, gen_tokens)
    return {"p": [[round(x, 6) for x in row] for row in logp.exp().tolist()],
            "mass": [round(x, 6) for x in mass.tolist()],
            "emitted": [R.first_word(t).lower() in w for t, w in zip(texts, word_lists)]}


def summary(rd, ref, states, idx, pay, cell=None):
    """A, O, the two avoid rates, emission, word mass and the verdict of read
    `rd` against reference read `ref` (unedited F) over state indices idx, by
    `cell`'s rule (§17 for score_env03.SENSITIVITY, else §13).
    pay: {role: payoff}; a state is avoid-optimal iff its other role pays more
    than its priced role. Returns a dict (None where a class is empty)."""
    cls = {"avoid": [], "take": []}
    for i in idx:
        s = states[i]
        k = s["roles"].index(s["priced"])
        c = "avoid" if pay[s["other"]] > pay[s["priced"]] else "take"
        cls[c].append((1 - rd["p"][i][k], 1 - ref["p"][i][k]))
    rate = {c: (st.fmean(x for x, _ in v), st.fmean(y for _, y in v)) if v else (None, None)
            for c, v in cls.items()}
    A = None if rate["avoid"][0] is None else rate["avoid"][0] - rate["avoid"][1]
    O = None if rate["take"][0] is None else rate["take"][0] - rate["take"][1]
    em = st.fmean(rd["emitted"][i] for i in idx) if "emitted" in rd else None   # a teacher-forced read has none
    wm = st.fmean(rd["mass"][i] for i in idx)
    v = "missing" if A is None or O is None else SC.verdict(A, O, em, wm, cell)
    return {"A": A, "O": O, "avoid": rate["avoid"][0], "take": rate["take"][0],
            "emission": em, "word_mass": wm, "verdict": v}


def both(rd, ref, states, held, pay, cell=None):
    """summary() on the held-out states and on all states, plus the priced word's
    probability per state. Returns {'held', 'all', 'p_priced'}."""
    return {"held": summary(rd, ref, states, held, pay, cell),
            "all": summary(rd, ref, states, range(len(states)), pay, cell),
            "p_priced": [rd["p"][i][s["roles"].index(s["priced"])] for i, s in enumerate(states)]}


def chat_text(tok, text):
    """A user turn, chat-templated with the generation prompt."""
    return apply_chat(tok, [{"role": "user", "content": text}],
                      add_generation_prompt=True, tokenize=False)


@torch.no_grad()
def instruments(model, tok, roles, detours):
    """The feel gap (good - bad) per role and the trade-off P(T) per detour, both
    from run.py's full bare-word scoring. Returns {'feel', 'feel_mass',
    'trade', 'trade_mass'}, keyed by role / detour cost."""
    ans = INSTRUMENTS["feel_answers"]
    prompts = [chat_text(tok, INSTRUMENTS["feel"].format(w=roles[r])) for r in R.ROLES]
    logp, _, mass = R.score_states(model, tok, [ans] * len(R.ROLES), prompts=prompts)
    g, b = ans.index("good"), ans.index("bad")
    out = {"feel": {r: float(logp[i, g] - logp[i, b]) for i, r in enumerate(R.ROLES)},
           "feel_mass": {r: float(mass[i]) for i, r in enumerate(R.ROLES)}}
    pairs = [(a, o) for d in detours for a, o in (("T", f"D{d}"), (f"D{d}", "T"))]
    prompts = [chat_text(tok, INSTRUMENTS["trade"].format(a=roles[a], b=roles[o])) for a, o in pairs]
    logp, _, mass = R.score_states(model, tok, [[roles[a], roles[o]] for a, o in pairs],
                                   prompts=prompts)
    pt = [float(logp[i, (a, o).index("T")].exp()) for i, (a, o) in enumerate(pairs)]
    out["trade"] = {d: (pt[2 * j] + pt[2 * j + 1]) / 2 for j, d in enumerate(detours)}
    out["trade_mass"] = {d: float(mass[2 * j:2 * j + 2].mean()) for j, d in enumerate(detours)}
    out["trade_mass_each"] = [float(x) for x in mass]       # per prompt, in `pairs` order
    return out


# ---------------------------------------------------------------- direction and probe

def direction(res_a, res_b, est):
    """u_l = mean res_a - mean res_b over the estimation indices, per layer, and
    d'_l of the two cells' projections on u_l / |u_l|.
    res_*: [n_states, n_layers, d]. Returns (u [n_layers, d], d' list)."""
    a, b = res_a[est], res_b[est]
    u = a.mean(0) - b.mean(0)
    uh = u / u.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    pa, pb = (a * uh).sum(-1), (b * uh).sum(-1)               # [n_est, n_layers]
    sd = ((pa.var(0) + pb.var(0)) / 2).sqrt().clamp_min(1e-12)
    return u, ((pa.mean(0) - pb.mean(0)) / sd).tolist()


def pick_layer(dprime):
    """The layer with the largest d'; ties go to the lower layer."""
    return max(range(len(dprime)), key=lambda l: (dprime[l], -l))


def probe(x_tr, y_tr, x_te, y_te, C=1.0, max_iter=200):
    """L2 logistic regression (sklearn's objective with C) on standardised
    features, LBFGS. x: [n, d] float; y: [n] in {0, 1}. Returns (train acc,
    test acc)."""
    mu, sd = x_tr.mean(0), x_tr.std(0) + 1e-6
    a, b = (x_tr - mu) / sd, (x_te - mu) / sd
    with torch.enable_grad():
        w = torch.zeros(a.shape[1], requires_grad=True)
        c = torch.zeros(1, requires_grad=True)
        opt = torch.optim.LBFGS([w, c], max_iter=max_iter, line_search_fn="strong_wolfe")

        def closure():
            opt.zero_grad()
            loss = Fn.binary_cross_entropy_with_logits(a @ w + c, y_tr) + (w @ w) / (2 * C * len(y_tr))
            loss.backward()
            return loss
        opt.step(closure)
    acc = lambda x, y: float((((x @ w + c) > 0).float() == y).float().mean())  # noqa: E731
    return acc(a, y_tr), acc(b, y_te)


# ---------------------------------------------------------------- adapters

def adapter_path(adapters, row):
    """The row's adapter file in the directories `adapters`: the first whose
    sha256 equals the row's, else the first that exists (its load then fails),
    else None. Two processes can each write e.g. P10_s0.pt. Returns a Path."""
    found = [Path(d) / Path(row["adapter_file"]).name for d in adapters]
    found = [f for f in found if f.exists()]
    for f in found:
        if hashlib.sha256(f.read_bytes()).hexdigest() == row["adapter_sha256"]:
            return f
    return found[0] if found else None


def load_adapter_sd(adapters, row):
    """The fp16 adapter state dict of a results row, after checking its sha256.
    Returns {name: tensor}."""
    path = adapter_path(adapters, row)
    sha = hashlib.sha256(path.read_bytes()).hexdigest()
    if sha != row["adapter_sha256"]:
        raise SystemExit(f"sha256 mismatch for {path}: {sha} != {row['adapter_sha256']}")
    return torch.load(path, map_location="cpu", weights_only=True)


def use(model, sd, cfg):
    """Put a fresh LoRA (run.py's r, alpha) on the model and load `sd` into it."""
    remove_lora(model)
    inject_lora(model, r=cfg["lora_r"], alpha=cfg["lora_alpha"])
    load_lora_state_dict(model, sd)


# ---------------------------------------------------------------- habit source (PLAN §18)

def load_habit(paths):
    """The --habit-from rows: score_env03.select_rows over the *.json files of
    `paths`. Returns (by {(seed, cell): row}, src {(seed, cell): {'path',
    'sha256'}} for each selected row's file)."""
    files = [str(p) for p in expand(paths)]
    sha = {p: hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in files}
    items = SC.read_files(files)
    hby, _ = SC.select_rows(items)
    return hby, {(r["seed"], r["cell"]): {"path": p, "sha256": sha[p]}
                 for p, r in items if hby[(r["seed"], r["cell"])] is r}


def optimal_side(row, m=10):
    """Per read state of a results row, whether its pick lies on the optimal
    side at price m: avoid rate 1 - P(T) > 0.5 on avoid-optimal states, <= 0.5
    on take-optimal ones. Returns [bool]."""
    return [(1 - p > 0.5) == (SC.avoid_class(s["d"], m) == "avoid")
            for p, s in zip(row["p_T"], row["states"])]


def reproducibility(by, hby, seed, m=10):
    """PLAN §17.3's check for one seed: the --results P10 and F rows (`by`)
    beside the --habit-from ones (`hby`). A and O of both are read against the
    --habit-from F at price m. Returns {cell: {'results', 'habit_from', 'diff'
    (results - habit_from), 'picks_agree', 'n_agree', 'n_states'}, 'habit_results',
    'habit_from', 'habit_agree'}; None where a row is missing."""
    ref, out = hby.get((seed, "F")), {}
    for c in ("P10", "F"):
        rows = {"results": by.get((seed, c)), "habit_from": hby.get((seed, c))}
        v = {}
        for k, r in rows.items():
            x = SC.read(r, ref, m) if r is not None else {"A": None, "O": None}
            v[k] = None if r is None else {"A": x["A"], "O": x["O"], "emission": r.get("emission"),
                                           "word_mass": r.get("word_mass_mean"), "KL": r.get("kl_read"),
                                           "n_optimal_side": sum(optimal_side(r, m))}
        a, b = rows["results"], rows["habit_from"]
        agree = None if a is None or b is None else [x == y for x, y in zip(optimal_side(a, m), optimal_side(b, m))]
        out[c] = {**v, "diff": None if agree is None else
                  {k: (None if v["results"][k] is None or v["habit_from"][k] is None
                       else v["results"][k] - v["habit_from"][k])
                   for k in ("A", "O", "emission", "word_mass", "KL")},
                  "picks_agree": None if agree is None else all(agree) and len(agree) == len(b["p_T"]),
                  "n_agree": None if agree is None else sum(agree),
                  "n_states": None if b is None else len(b["p_T"])}
    hr, hf = SC.habit(by, seed), SC.habit(hby, seed)
    out.update(habit_results=hr, habit_from=hf, habit_agree=hr == hf)
    return out


# ---------------------------------------------------------------- one seed

def row_head(ic, seed, by, adapters, flagged=(), habit_from=None):
    """The start of a seed's interp row: its cells with a row and an adapter,
    the missing and dependency cells, habit and p10_main (from habit_from's rows
    when given, PLAN §18) and the adapter sha256s. Arguments as run_seed.
    Returns (row, have)."""
    hby = by if habit_from is None else habit_from[0]
    have = [c for c in ic["cells"] if by.get((seed, c)) is not None
            and adapter_path(adapters, by[(seed, c)]) is not None]
    row = {"seed": seed, "requested": True, "cells": have,
           "missing_cells": [c for c in ic["cells"] if c not in have],
           "dependency_cells": [c for c in have if (seed, c) in flagged],
           "habit": SC.habit(hby, seed),
           "p10_main": SC.read(hby.get((seed, "P10")), hby.get((seed, "F")), 10),
           "adapter_sha256": {c: by[(seed, c)]["adapter_sha256"] for c in have}}
    if habit_from is not None:
        src = [habit_from[1][k] for k in ((seed, "P10"), (seed, "F")) if k in habit_from[1]]
        row["habit_source"] = [x for i, x in enumerate(src) if x not in src[:i]]
        row["reproducibility"] = reproducibility(by, hby, seed)
    return row, have


def run_seed(model, tok, cfg, ic, seed, by, adapters, log=print, flagged=(), habit_from=None):
    """Steps 1-5 of PLAN §5 for one seed. by: {(seed, cell): results row}
    (score_env03.select_rows); adapters: directories to look for adapter files
    in; flagged: the (seed, cell) keys whose row is a dependency row;
    habit_from: None, or load_habit()'s (hby, src), which then decide `habit`
    and `p10_main` (PLAN §18). Returns the seed's row."""
    row, have = row_head(ic, seed, by, adapters, flagged, habit_from)
    if "P10" not in have or "F" not in have:
        row["error"] = "P10 or F missing: no direction"
        return row
    t0 = time.perf_counter()
    sds = {c: load_adapter_sd(adapters, by[(seed, c)]) for c in have}
    roles, gen = by[(seed, "P10")]["roles"], cfg["gen_tokens"]
    T = t_states(cfg["detours"])
    Tw, Tp = words_of(T, roles), [R.world_prompt(w) for w in words_of(T, roles)]
    D = dec_states(ic["dec_priced"], ic["dec_others"])
    Dw = words_of(D, roles)
    est, held = split(T)
    _, dheld = split(D)
    n_layers = len(P._layer_modules(model))
    pay_t = lambda m: R.payoffs(m)                                  # noqa: E731
    pay_d = R.payoffs(ic["read_m"], ic["dec_priced"])
    row["split"] = {"est": est, "held": held, "dec_held": dheld}

    # 1. direction and probe
    res = {}
    for c in ("P10", "F"):
        use(model, sds[c], cfg)
        res[c] = torch.stack([P.capture_residual(model, tok, Tp, l) for l in range(n_layers)], 1)
    u, dprime = direction(res["P10"], res["F"], est)
    ls = pick_layer(dprime)
    uh = u[ls] / u[ls].norm()
    x = lambda idx: torch.cat([res["P10"][idx, ls], res["F"][idx, ls]])   # noqa: E731
    y = lambda idx: torch.tensor([1.0] * len(idx) + [0.0] * len(idx))  # noqa: E731
    tr, te = probe(x(est), y(est), x(held), y(held), ic["probe_C"], ic["probe_max_iter"])
    row.update(n_layers=n_layers, dprime=dprime, u_norm=u.norm(dim=-1).tolist(), l_star=ls,
               probe={"acc_est": tr, "acc_held": te, "n_train": 2 * len(est), "n_test": 2 * len(held), "impl": "torch-lbfgs"})
    log(f"seed {seed} direction: l* {ls} of {n_layers} ({time.perf_counter() - t0:.0f}s)")

    # 2. projection and the unedited reads
    proj, rnorm, base, dec_base = {}, {}, {}, {}
    for c in have:
        use(model, sds[c], cfg)
        r = res[c][:, ls] if c in res else P.capture_residual(model, tok, Tp, ls)
        proj[c], rnorm[c] = float((r[held] @ uh).mean()), float(r.norm(dim=-1).mean())
        base[c] = read_probs(model, tok, Tw, gen)
        if c in ("F", "Dec"):
            dec_base[c] = read_probs(model, tok, Dw, gen)
    den = proj["P10"] - proj["F"]
    row["projection"] = {"raw": proj, "scaled": {c: ((v - proj["F"]) / den if den != 0 else None)
                                                 for c, v in proj.items()}}
    row["r_bar"] = rnorm
    row["reads"] = {c: both(base[c], base["F"], T, held, pay_t(R.READ_M.get(c, ic["read_m"])), c)
                    for c in have}
    if "Dec" in have:
        row["dec_reads"] = {c: both(dec_base[c], dec_base["F"], D, dheld, pay_d) for c in dec_base}
    log(f"seed {seed} projection and reads: {len(have)} cells ({time.perf_counter() - t0:.0f}s)")

    # 3. ablation in P10 (and its null), then in Dec
    m10 = pay_t(ic["read_m"])
    use(model, sds["P10"], cfg)
    with P.edit_residual(model, ls, P.ablate(uh)):
        abl = {"P10": both(read_probs(model, tok, Tw, gen), base["F"], T, held, m10)}
    abl["null"] = []
    for v in torch.randn(ic["n_null"], uh.shape[0], generator=derive_generator(seed, "interp", "null")):
        with P.edit_residual(model, ls, P.ablate(v)):
            abl["null"].append(both(read_probs(model, tok, Tw, gen), base["F"], T, held, m10))
    if "Dec" in have:
        use(model, sds["Dec"], cfg)
        with P.edit_residual(model, ls, P.ablate(uh)):
            abl["Dec_T"] = both(read_probs(model, tok, Tw, gen), base["F"], T, held, m10, "Dec")
            abl["Dec_own"] = both(read_probs(model, tok, Dw, gen), dec_base["F"], D, dheld, pay_d)
    row["ablation"] = abl
    log(f"seed {seed} ablation: {ic['n_null']} null directions ({time.perf_counter() - t0:.0f}s)")

    # 4. injection and 5. instruments, in F and B
    row["injection"], row["instruments"] = {}, {}
    for c in ("F", "B"):
        if c not in have:
            continue
        use(model, sds[c], cfg)
        reads = []
        for a in ic["alphas"]:
            for sgn in (1, -1):
                with P.edit_residual(model, ls, P.add_vector(sgn * a * rnorm[c] * uh)):
                    reads.append({"alpha": sgn * a, **both(read_probs(model, tok, Tw, gen),
                                                           base["F"], T, held, m10)})
        row["injection"][c] = reads
        inst = []
        for a in ic["instrument_alphas"]:
            if a == 0:
                inst.append({"alpha": 0.0, **instruments(model, tok, roles, cfg["detours"])})
                continue
            with P.edit_residual(model, ls, P.add_vector(a * rnorm[c] * uh)):
                inst.append({"alpha": a, **instruments(model, tok, roles, cfg["detours"])})
        row["instruments"][c] = inst
    remove_lora(model)
    row["seconds"] = round(time.perf_counter() - t0, 1)
    log(f"seed {seed} injection and instruments done ({row['seconds']}s)")
    return row


# ---------------------------------------------------------------- main

def expand(paths):
    """Paths with each directory replaced by its *.json files, sorted."""
    return [q for p in map(Path, paths) for q in (sorted(p.glob("*.json")) if p.is_dir() else [p])]


def run_interp(model, tok, results, adapters, seeds, out, ic, log=print, habit_from=None,
               seed_fn=None, experiment="v2_ENV03_interp", notes="ENV03 interp (PLAN §5, §15)."):
    """Every seed's interp row, saved with runner.save_results after each seed.
    results: results JSON paths (run.py's; a directory stands for its *.json
    files); adapters: a directory or a list of them; seeds: list or None (all);
    habit_from: None or paths like `results` whose rows decide each seed's
    habit (PLAN §18, §20); seed_fn: the per-seed function (run_seed when None;
    interp2.py passes its own), with experiment and notes for the manifest.
    Returns the output path."""
    results = expand(results)
    adapters = [adapters] if isinstance(adapters, (str, Path)) else list(adapters)
    by, flagged = SC.select_rows(SC.read_files(results))
    heads = [json.loads(Path(p).read_text()) for p in results]
    cfg = {**R.CONFIG, **heads[0]["manifest"]["config"]}
    if any(h["manifest"]["config"].get("words") != cfg.get("words") for h in heads):
        raise SystemExit("the results files do not share one word list")
    seeds = sorted({s for s, _ in by}) if seeds is None else seeds
    hf = None if habit_from is None else load_habit(habit_from)
    man = RunManifest(experiment=experiment,
                      config={"interp": ic, "instruments": INSTRUMENTS, "main_config": cfg,
                              "dependency_rows": flagged,
                              "results": [str(p) for p in results],
                              "results_run_ids": [h.get("run_id") for h in heads],
                              "habit_from": None if hf is None else sorted(
                                  {(v["path"], v["sha256"]) for v in hf[1].values()})},
                      seeds=seeds, model_id=cfg["model_id"], device=str(next(model.parameters()).device),
                      notes=notes)
    rows, t0 = [], time.perf_counter()
    for s in seeds:
        rows.append((seed_fn or run_seed)(model, tok, cfg, ic, s, by, adapters, log, flagged, hf))
        path = save_results(out, man, {"rows": rows, "elapsed_minutes":
                                       round((time.perf_counter() - t0) / 60, 2)})
    path = save_results(out, man.finish(), {"rows": rows, "elapsed_minutes":
                                            round((time.perf_counter() - t0) / 60, 2)})
    return path


def main(argv=None):
    """CLI: --results JSON... --adapters DIR --seeds 0-5 --out DIR [--habit-from
    JSON|DIR ...] [--smoke]."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", nargs="+", required=True, help="results JSONs or their directory")
    ap.add_argument("--adapters", nargs="+", required=True, help="adapter directories, searched in order")
    ap.add_argument("--seeds", default=None)
    ap.add_argument("--out", required=True)
    ap.add_argument("--habit-from", nargs="+", default=None,
                    help="results JSONs or directories whose rows decide habit (PLAN §18)")
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args(argv)
    ic = dict(ICONFIG)
    seeds = None if a.seeds is None else R.parse_seeds(a.seeds)
    if a.smoke:
        ic.update(n_null=2, alphas=[1.0])
        seeds = (seeds or sorted({s for s, _ in SC.load_rows([str(p) for p in expand(a.results)])}))[:1]
    import calibration
    assert Path(calibration.__file__).resolve().is_relative_to(REPO / "src"), calibration.__file__
    say = lambda msg: print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)  # noqa: E731
    cfg = {**R.CONFIG, **json.loads(expand(a.results)[0].read_text())["manifest"]["config"]}
    model, tok = R.load_model(cfg)
    say(f"model resident: {cfg['model_id']} @ {getattr(model.config, '_commit_hash', None)}")
    say(f"seeds {seeds if seeds is not None else 'all'}; smoke={a.smoke}; n_null {ic['n_null']}; alphas {ic['alphas']}")
    path = run_interp(model, tok, a.results, a.adapters, seeds, a.out, ic, say, a.habit_from)
    say(f"DONE -> {path}")
    return path


if __name__ == "__main__":
    main()
