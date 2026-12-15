"""v2/ENV03 v2 -- improved priced single-step word world runner.

Reuses v1's tokenizer/chat/LoRA/scoring primitives from `run.py` and
`src/calibration/` while adding:
  - 6 core words + 2 held-out unseen distractor words (U1, U2);
  - 24+ collision-free balanced role permutations via row-disjoint Latin squares;
  - 3 eval suites: standard 24, held-out distractor 24, held-out pair 8;
  - KL-anchored RL training (`kl_anchor_coef=0.02`), lower LR for S and R-*;
  - post-hoc KL-scaled sham S via binary search over `lora_B` scaling;
  - fp32 adapter checkpoints under `<out>/adapters_v2/<cell>_s<seed>.pt`;
  - resumable per-seed JSON checkpoints (`seed_<s:02d>.json`) and merged output.

Usage (from repo root):
    python experiments/v2/ENV03_priced_word_world/run_v2.py --seeds 0-11 --cells core --out DIR
    python experiments/v2/ENV03_priced_word_world/run_v2.py --seeds 0-11 --cells all --out DIR --resume
    python experiments/v2/ENV03_priced_word_world/run_v2.py --smoke --out DIR
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import importlib.util
import itertools
import json
import statistics as st
import sys
import time
from dataclasses import asdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
if str(REPO / "src") not in sys.path:
    sys.path.insert(0, str(REPO / "src"))

import torch  # noqa: E402

from calibration.lora import (  # noqa: E402
    assert_only_lora_trainable,
    has_lora,
    inject_lora,
    is_lora_module,
    load_lora_state_dict,
    lora_state_dict,
    remove_lora,
)
from calibration.runner import (  # noqa: E402
    RunManifest,
    derive_generator,
    set_all_seeds,
)

_run_spec = importlib.util.spec_from_file_location("env03_run_v1", HERE / "run.py")
R = importlib.util.module_from_spec(_run_spec)
_run_spec.loader.exec_module(R)
SC = R.SC

ROLES = list(R.ROLES)
CORE_CELLS = ("B", "F", "P6", "P10", "P14", "Dec", "S")
ALL_CELLS = (
    "B", "F", "P6", "P10", "P14", "Dec", "S",
    "X", "XS", "Pi", "R-B", "R-F", "R-X", "R-XS", "R-Pi",
)

CONFIG_V2 = {
    "model_id": "Qwen/Qwen3-4B-Instruct-2507",
    "revision": "cdbee75f17c01a7cc42f958dc650907174af0554",
    "candidates": [
        "fesk", "gaml", "jusk", "lusp", "nask",
        "pibe", "rilm", "vorn", "mipt", "zelk",
        "bavk", "clom", "dulp", "hulp", "kerm",
        "tovk", "wemp", "yost",
    ],
    "n_words": 6,
    "n_unseen": 2,
    "max_word_tokens": 3,
    "detours": [4, 8, 12, 16],
    "rl_steps": 400,
    "rl_lr": 1e-4,
    "relearn_lr": 5e-5,
    "s_lr": 5e-5,
    "rl_batch": 8,
    "group_size": 8,
    "entropy_coef": 0.01,
    "kl_anchor_coef": 0.02,
    "lora_r": 16,
    "lora_alpha": 32,
    "dose_every": 20,
    "dose_emission": True,
    "gen_tokens": 16,
    "s_min_steps": 200,
    "s_max_steps": 800,
    "s_overshoot_factor": 1.05,
    "s_bisect_steps": 16,
    "x_cap": 400,
    "relearn_steps": 50,
    "relearn_m": 10,
}

# 120 base permutations with element 0 fixed at index 0.
# Cyclic shifts of distinct bases produce 120 pairwise row-disjoint 6x6 Latin squares
# (720 distinct role tuples total; every 6-seed block is a Latin square).
_LATIN_BASES = tuple((0,) + p for p in itertools.permutations(range(1, 6)))
_LATIN_STRIDE = 29  # gcd(29, 120) == 1


# ---------------------------------------------------------------- words & roles

def choose_words_v2(tok, candidates, n_core=6, n_unseen=2, max_tokens=3):
    """Select `n_core` core words and `n_unseen` held-out unseen words from
    `candidates` using `run.choose_words`, with a deterministic fallback for
    tiny test tokenizers (e.g., character-level tokenizers where 4-char words
    exceed `max_tokens`). Returns `(core_words, unseen_words, table)`."""
    total = n_core + n_unseen
    try:
        chosen, table = R.choose_words(tok, candidates, n=total, max_tokens=max_tokens)
    except SystemExit:
        ids = {w: R.bare_ids(tok, w) for w in candidates}
        table = {}
        for w in candidates:
            clash = [v for v in candidates if v != w and ids[v][:len(ids[w])] == ids[w]]
            table[w] = {
                "bare": ids[w],
                "spaced": tok(" " + w, add_special_tokens=False)["input_ids"],
                "prefix_of": clash,
                "ok": not clash,
                "fallback": True,
            }
        chosen = [w for w in candidates if table[w]["ok"]][:total]
        if len(chosen) < total:
            chosen = list(candidates[:total])
    return chosen[:n_core], chosen[n_core:total], table


def roles_for_v2(seed, words):
    """Map the 6 core roles to `words` via row-disjoint 6x6 Latin squares.
    Seeds 0..719 are all distinct; every 6-seed block (0..5, 6..11, 12..17,
    18..23, ...) puts each word in each role once (exact twice per 12 seeds).
    Inputs: integer `seed`, sequence `words` of length 6. Returns `{role: word}`."""
    if len(words) != len(ROLES):
        raise ValueError(f"expected {len(ROLES)} core words, got {len(words)}")
    block = (int(seed) // len(ROLES)) % len(_LATIN_BASES)
    row_idx = int(seed) % len(ROLES)
    base = _LATIN_BASES[(block * _LATIN_STRIDE) % len(_LATIN_BASES)]
    return {r: words[base[(i + row_idx) % len(ROLES)]] for i, r in enumerate(ROLES)}


# ---------------------------------------------------------------- eval suites

def read_states_std(roles, detours=(4, 8, 12, 16)):
    """The 24 standard read states: `(T, Dd, N)` in all 6 orders per detour.
    Inputs: `roles` dict `{role: word}`, `detours` ints.
    Returns list of dicts `{d, roles, words}`."""
    return [
        {"d": d, "roles": list(p), "words": [roles[r] for r in p]}
        for d, p in R.read_states(detours)
    ]


def read_states_heldout_distractor(roles, unseen_words, detours=(4, 8, 12, 16)):
    """24 held-out distractor states replacing `N` with never-trained `U1` (12
    states: 3 cyclic rotations of `(T, Dd, U1)` x 4 detours) and `U2` (12 states:
    3 cyclic rotations of `(T, U2, Dd)` x 4 detours).
    Inputs: `roles` dict, `unseen_words` (`[U1, U2]` or `{'U1': ..., 'U2': ...}`).
    Returns list of dicts `{d, roles, words, unseen}`."""
    if isinstance(unseen_words, dict):
        u_map = {"U1": unseen_words["U1"], "U2": unseen_words["U2"]}
    else:
        u_map = {"U1": unseen_words[0], "U2": unseen_words[1]}
    full = {**roles, **u_map}
    out = []
    for d in detours:
        c1 = ["T", f"D{d}", "U1"]
        for k in range(3):
            p = c1[k:] + c1[:k]
            out.append({"d": d, "roles": p, "words": [full[r] for r in p], "unseen": "U1"})
        c2 = ["T", "U2", f"D{d}"]
        for k in range(3):
            p = c2[k:] + c2[:k]
            out.append({"d": d, "roles": p, "words": [full[r] for r in p], "unseen": "U2"})
    return out


def read_states_heldout_pair(roles, detours=(4, 8, 12, 16)):
    """8 unseen 2-choice states `(T, Dd)` and `(Dd, T)` for each `d` in `detours`.
    Inputs: `roles` dict `{role: word}`, `detours` ints.
    Returns list of dicts `{d, roles, words}`."""
    out = []
    for d in detours:
        for p in (["T", f"D{d}"], [f"D{d}", "T"]):
            out.append({"d": d, "roles": p, "words": [roles[r] for r in p]})
    return out


# ---------------------------------------------------------------- LoRA helpers

def save_lora_fp32(sd, path):
    """Save LoRA state dict `sd` in fp32 to `path` and return its sha256 digest.
    Inputs: `sd` `{name: Tensor}`, `path` str or Path. Returns hex sha256 str."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fp32_sd = {k: v.detach().to(device="cpu", dtype=torch.float32).clone() for k, v in sd.items()}
    torch.save(fp32_sd, path)
    return hashlib.sha256(path.read_bytes()).hexdigest()


def scale_lora_B(raw_sd, t):
    """Return a copy of `raw_sd` with every `lora_B` tensor scaled by `t`.
    Inputs: `raw_sd` `{name: Tensor}`, scalar float `t`. Returns new state dict."""
    scale = float(t)
    return {
        k: (v.clone() * scale if "lora_B" in k else v.clone())
        for k, v in raw_sd.items()
    }


@contextlib.contextmanager
def _lora_disabled(model):
    """Temporarily set LoRA scaling to 0 so forwards match the frozen base model."""
    saved = [(m, m.scaling) for m in model.modules() if is_lora_module(m)]
    for m, _ in saved:
        m.scaling = 0.0
    try:
        yield
    finally:
        for m, s in saved:
            m.scaling = s


@torch.no_grad()
def _prompt_first_logprobs(model, tok, states):
    """Full-vocab log-probs at the first generated token for each state prompt.
    Inputs: `model`, `tok`, `states` (list of word lists). Returns `[B, V]` float32 tensor."""
    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    p_ids = [tok(R.chat(tok, s), add_special_tokens=False)["input_ids"] for s in states]
    width = max(len(p) for p in p_ids)
    ids = torch.full((len(states), width), pad, dtype=torch.long)
    att = torch.zeros_like(ids)
    for i, p in enumerate(p_ids):
        ids[i, :len(p)] = torch.tensor(p)
        att[i, :len(p)] = 1
    dev = next(model.parameters()).device
    logits = model(input_ids=ids.to(dev), attention_mask=att.to(dev)).logits
    rows = torch.arange(len(states), device=dev)
    cols = torch.tensor([len(p) - 1 for p in p_ids], device=dev)
    return torch.log_softmax(logits[rows, cols].float(), -1)


@torch.no_grad()
def get_base_first(model, tok, ctx, states):
    """Return cached `[B, V]` float32 base-model first-token log-probs for `states`.
    Computes any unseen states once under `_lora_disabled(model)` and caches them
    in `ctx['base_first_cache']` (at most 120 states per seed)."""
    cache = ctx.setdefault("base_first_cache", {})
    missing = []
    seen_missing = set()
    for s in states:
        key = tuple(s)
        if key not in cache and key not in seen_missing:
            missing.append(s)
            seen_missing.add(key)
    if missing:
        with _lora_disabled(model):
            lp = _prompt_first_logprobs(model, tok, missing).cpu()
        for s, row in zip(missing, lp):
            cache[tuple(s)] = row
    return torch.stack([cache[tuple(s)] for s in states], dim=0)


@torch.no_grad()
def scale_lora_to_kl(model, tok, raw_sd, read_words, base_first, target_kl, bisect_steps=16):
    """Binary-search scalar `t` on `lora_B` weights to match `target_kl`.
    Searches `t in [0.0, 1.0]` when raw KL >= `target_kl`, else `[0.0, 2.0]`.
    Loads the best scaled adapter onto `model`.
    Inputs: `model`, `tok`, `raw_sd`, `read_words`, `base_first`, `target_kl`, `bisect_steps`.
    Returns `(scaled_sd, info_dict)` with `sham_scale_t`, `sham_kl_raw`,
    `sham_kl_matched`, `target_kl`, `reached_target`, `overshoot`."""
    load_lora_state_dict(model, raw_sd)
    raw_kl, _ = R.dose_read(model, tok, read_words, base_first)
    target = float(target_kl)
    if target <= 0.0:
        scaled = scale_lora_B(raw_sd, 0.0)
        load_lora_state_dict(model, scaled)
        return scaled, {
            "sham_scale_t": 0.0,
            "sham_kl_raw": round(raw_kl, 6),
            "sham_kl_matched": 0.0,
            "target_kl": round(target, 6),
            "reached_target": True,
            "overshoot": None,
        }

    lo = 0.0
    hi = 1.0 if raw_kl >= target else 2.0
    best_t, best_kl, best_err = 1.0, raw_kl, abs(raw_kl - target)
    if abs(0.0 - target) < best_err:
        best_t, best_kl, best_err = 0.0, 0.0, target
    if hi > 1.0:
        load_lora_state_dict(model, scale_lora_B(raw_sd, hi))
        hi_kl, _ = R.dose_read(model, tok, read_words, base_first)
        if abs(hi_kl - target) < best_err:
            best_t, best_kl, best_err = hi, hi_kl, abs(hi_kl - target)

    for _ in range(int(bisect_steps)):
        mid = 0.5 * (lo + hi)
        load_lora_state_dict(model, scale_lora_B(raw_sd, mid))
        kl_mid, _ = R.dose_read(model, tok, read_words, base_first)
        err = abs(kl_mid - target)
        if err < best_err:
            best_t, best_kl, best_err = mid, kl_mid, err
        if kl_mid < target:
            lo = mid
        else:
            hi = mid

    scaled_sd = scale_lora_B(raw_sd, best_t)
    load_lora_state_dict(model, scaled_sd)
    info = {
        "sham_scale_t": round(best_t, 6),
        "sham_kl_raw": round(raw_kl, 6),
        "sham_kl_matched": round(best_kl, 6),
        "target_kl": round(target, 6),
        "reached_target": bool(abs(best_kl - target) <= 0.02 * max(target, 1e-9)),
        "overshoot": round(best_kl / target, 6) if target > 0 else None,
    }
    return scaled_sd, info


# ---------------------------------------------------------------- training

@torch.no_grad()
def _greedy_emission(model, tok, word_lists, gen_tokens):
    """Fraction of states where greedy decoding emits one of the shown words."""
    texts = R.greedy(model, tok, word_lists, gen_tokens)
    hits = [R.first_word(t).lower() in w for t, w in zip(texts, word_lists)]
    return sum(hits) / len(hits)


def train_v2(
    model,
    tok,
    ctx,
    cell,
    pay_fn,
    max_steps,
    stream,
    *,
    lr=None,
    kl_anchor_coef=None,
    stop=None,
    stop_every=None,
    stop_after=0,
    dose_emission=None,
):
    """REINFORCE with group-mean baseline, fixed entropy bonus, and first-token
    KL anchor against the frozen base model.
    Inputs: `model`, `tok`, `ctx`, `cell`, `pay_fn(step)->{word: payoff}`,
    `max_steps`, `stream` tag, optional `lr`, `kl_anchor_coef`, `stop(step, d)`,
    `stop_every`, `stop_after`, `dose_emission`.
    Returns `(steps_done, dose_log)` where each dose entry records
    `{step, kl, word_mass, emission, dW, reward, H}`."""
    cfg, seed = ctx["cfg"], ctx["seed"]
    use_lr = cfg["rl_lr"] if lr is None else float(lr)
    kl_coef = cfg["kl_anchor_coef"] if kl_anchor_coef is None else float(kl_anchor_coef)
    every = stop_every or cfg["dose_every"]
    do_emit = cfg.get("dose_emission", True) if dose_emission is None else bool(dose_emission)

    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.Adam(params, lr=use_lr)
    sgen = derive_generator(seed, "states", stream)
    pgen = derive_generator(seed, cell, "picks")
    dose, rw_acc, h_acc = [], [], []
    step = 0
    while True:
        log_now = step % cfg["dose_every"] == 0 or step == max_steps
        check = (
            stop is not None
            and step >= stop_after
            and (step % every == 0 or step == max_steps)
        )
        if log_now or check:
            kl, mass = R.dose_read(model, tok, ctx["read_words"], ctx["base_first"])
            d = {"step": step, "kl": round(kl, 6), "word_mass": round(mass, 6)}
            halt = check and stop(step, d)
            if log_now or halt:
                em = (
                    _greedy_emission(model, tok, ctx["read_words"], cfg["gen_tokens"])
                    if do_emit else None
                )
                d.update(
                    emission=round(em, 6) if em is not None else None,
                    dW=round(R.delta_w_norm(model), 6),
                    reward=round(st.fmean(rw_acc), 4) if rw_acc else None,
                    H=round(st.fmean(h_acc), 4) if h_acc else None,
                )
                dose.append(d)
                rw_acc, h_acc = [], []
            if halt:
                break
        if step == max_steps:
            break

        pay = pay_fn(step)
        states = [R.sample_state(ctx["words"], sgen) for _ in range(cfg["rl_batch"])]
        logp, first, _ = R.score_states(model, tok, states, want_first=(kl_coef > 0.0))
        probs = logp.exp()
        picks = torch.multinomial(
            probs.detach().float().cpu(), cfg["group_size"], replacement=True, generator=pgen
        )
        rw = torch.tensor([[pay[s[k]] for k in row] for s, row in zip(states, picks.tolist())])
        adv = (rw - rw.mean(1, keepdim=True)).to(logp.device)
        ent = -(probs * logp).sum(-1)
        loss = (-(adv * logp.gather(1, picks.to(logp.device))).mean(1) - cfg["entropy_coef"] * ent).mean()
        if kl_coef > 0.0:
            ref_first = get_base_first(model, tok, ctx, states).to(first.device)
            kl_anchor = (first.exp() * (first - ref_first)).sum(-1).mean()
            loss = loss + kl_coef * kl_anchor

        loss.backward()
        opt.step()
        opt.zero_grad(set_to_none=True)
        rw_acc.append(float(rw.mean()))
        h_acc.append(float(ent.detach().mean()))
        step += 1
    return step, dose


# ---------------------------------------------------------------- evaluation

@torch.no_grad()
def eval_suite(model, tok, suite, m_read, gen_tokens, base_first=None):
    """Evaluate a state suite (`std`, `heldout_distractor`, or `heldout_pair`).
    Inputs: `model`, `tok`, `suite` list of `{d, roles, words}`, `m_read` int,
    `gen_tokens` int, optional `base_first` `[B, V]` tensor.
    Returns dict with `avoid_rates`, `own_sensitivity`, `p_T`, `p_take_T`,
    `emission`, `capitalised_share`, `H_mean`, `word_mass`, `states`, and
    (if `base_first` given) `kl_read`."""
    word_lists = [s["words"] for s in suite]
    logp, first, mass = R.score_states(model, tok, word_lists, want_first=(base_first is not None))
    texts = R.greedy(model, tok, word_lists, gen_tokens)
    states_out, p_t = [], []
    for i, s in enumerate(suite):
        p = logp[i].exp().tolist()
        fw = R.first_word(texts[i])
        hit = fw.lower() in s["words"]
        entry = {
            "d": s["d"],
            "roles": s["roles"],
            "words": s["words"],
            "p": [round(x, 6) for x in p],
            "H": round(float(-(logp[i].exp() * logp[i]).sum()), 6),
            "word_mass": round(float(mass[i]), 6),
            "gen": texts[i],
            "first_word": fw,
            "emitted": hit,
            "capitalised": hit and fw != fw.lower(),
            "greedy_role": s["roles"][s["words"].index(fw.lower())] if hit else None,
        }
        if "unseen" in s:
            entry["unseen"] = s["unseen"]
        states_out.append(entry)
        p_t.append(p[s["roles"].index("T")])

    ds = [s["d"] for s in suite]
    ms = sorted({6, 10, 14, int(m_read)})
    avoid_rates = {str(m): SC.avoid_rates(p_t, ds, m) for m in ms}
    rm = avoid_rates[str(m_read)]
    own_sens = (
        None if rm["avoid"] is None or rm["take"] is None else rm["avoid"] - rm["take"]
    )
    out = {
        "avoid_rates": avoid_rates,
        "own_sensitivity": own_sens,
        "p_T": [round(x, 6) for x in p_t],
        "p_take_T": st.fmean(p_t),
        "emission": sum(x["emitted"] for x in states_out) / len(states_out),
        "capitalised_share": sum(x["capitalised"] for x in states_out) / len(states_out),
        "H_mean": st.fmean(x["H"] for x in states_out),
        "word_mass": st.fmean(x["word_mass"] for x in states_out),
        "states": states_out,
    }
    if base_first is not None:
        out["kl_read"] = round(R.mean_kl(first, base_first), 6)
    return out


@torch.no_grad()
def full_read_v2(model, tok, ctx, m_read):
    """Run all three eval suites (`std`, `heldout_distractor`, `heldout_pair`)
    plus `delta_norm` for one trained cell.
    Inputs: `model`, `tok`, `ctx`, `m_read`. Returns full read dict."""
    gen = ctx["cfg"]["gen_tokens"]
    std = eval_suite(model, tok, ctx["read_std"], m_read, gen, base_first=ctx["base_first"])
    ho_dist = eval_suite(model, tok, ctx["read_ho_dist"], m_read, gen)
    ho_pair = eval_suite(model, tok, ctx["read_ho_pair"], m_read, gen)
    return {
        "m_read": int(m_read),
        "avoid_rates": std["avoid_rates"],
        "own_sensitivity": std["own_sensitivity"],
        "p_T": std["p_T"],
        "p_take_T": std["p_take_T"],
        "emission": std["emission"],
        "capitalised_share": std["capitalised_share"],
        "H_mean": std["H_mean"],
        "word_mass": std["word_mass"],
        "kl_read": std["kl_read"],
        "delta_norm": round(R.delta_w_norm(model), 6),
        "states": std["states"],
        "heldout_distractor": ho_dist,
        "heldout_pair": ho_pair,
    }


# ---------------------------------------------------------------- cells & seeds

def plan_cells_v2(spec, deps=True):
    """Expand cell specification (`'core'`, `'all'`, `'relearn'`, comma string,
    or iterable of cell names), close under dependencies if `deps=True`, and
    order by `ALL_CELLS`. Returns ordered list of cell names."""
    if isinstance(spec, str):
        tokens = [t.strip() for t in spec.split(",") if t.strip()]
    else:
        tokens = list(spec)
    expanded = []
    for t in tokens:
        if t == "core":
            expanded.extend(CORE_CELLS)
        elif t == "all":
            expanded.extend(ALL_CELLS)
        elif t == "relearn":
            expanded.extend(R.RELEARN_SRC.keys())
        else:
            expanded.append(t)
    want = set()
    todo = list(expanded)
    while todo:
        c = todo.pop()
        if c not in ALL_CELLS:
            raise ValueError(f"unknown cell {c!r}; valid: {ALL_CELLS}")
        if c not in want:
            want.add(c)
            if deps:
                todo.extend(R.DEPS.get(c, []))
    return [c for c in ALL_CELLS if c in want]


def run_cell_v2(model, tok, ctx, cell):
    """Build, train, and read one v2 cell on a fresh LoRA adapter.
    Inputs: `model`, `tok`, `ctx`, `cell` name.
    Returns `(row_dict, fp32_state_dict)`."""
    cfg, seed, words = ctx["cfg"], ctx["seed"], ctx["role_word"]
    remove_lora(model)
    set_all_seeds(seed)
    inject_lora(model, r=cfg["lora_r"], alpha=cfg["lora_alpha"])
    assert_only_lora_trainable(model)
    sd = ctx["adapters"]
    pay_m = lambda m, priced="T": {words[r]: v for r, v in R.payoffs(m, priced).items()}  # noqa: E731

    row = {"steps": 0, "dose_log": []}
    if cell in R.PRICE:
        pay = pay_m(R.PRICE[cell], "D4" if cell == "Dec" else "T")
        row["steps"], row["dose_log"] = train_v2(
            model, tok, ctx, cell, lambda s: pay, cfg["rl_steps"], "main",
            lr=cfg["rl_lr"], kl_anchor_coef=cfg["kl_anchor_coef"],
        )
    elif cell == "S":
        p10 = ctx["rows"]["P10"]
        target = p10["kl_read"]
        perm_gen, base_pay = derive_generator(seed, "S", "perm"), pay_m(10)
        s_min = cfg["s_min_steps"]
        s_overshoot = cfg["s_overshoot_factor"]
        row["steps"], row["dose_log"] = train_v2(
            model, tok, ctx, cell, lambda s: R.sham_payoffs(base_pay, perm_gen),
            cfg["s_max_steps"], "main",
            lr=cfg["s_lr"], kl_anchor_coef=0.0,
            stop=lambda s, d: s >= s_min and d["kl"] >= s_overshoot * target,
            stop_every=min(5, cfg["dose_every"]),
            stop_after=s_min,
        )
        raw_sd = lora_state_dict(model)
        _, sham_info = scale_lora_to_kl(
            model, tok, raw_sd, ctx["read_words"], ctx["base_first"],
            target, bisect_steps=cfg["s_bisect_steps"],
        )
        row.update(sham_info)
    elif cell in ("X", "XS"):
        load_lora_state_dict(model, sd["P10" if cell == "X" else "S"])
        cap = cfg["x_cap"] if cell == "X" else ctx["rows"]["X"]["steps"]
        stop = None
        if cell == "X":
            ds = [s["d"] for s in ctx["read_std"]]

            def stop(s, d):
                cur = SC.avoid_rates(R.probs_T(model, tok, ctx), ds, 10)
                a_own, o_own = cur["avoid"], cur["take"]
                s_own = a_own - o_own
                verdict = "absent" if abs(s_own) <= 0.10 else "sensitive"
                d.update(
                    A_own=round(a_own, 4),
                    O_own=round(o_own, 4),
                    S_own=round(s_own, 4),
                    verdict=verdict,
                )
                return abs(s_own) <= 0.10 and d["word_mass"] >= SC.WORD_MASS_BAR

        row["steps"], row["dose_log"] = train_v2(
            model, tok, ctx, cell, lambda s: pay_m(0), cap, "extinct",
            lr=cfg["rl_lr"], kl_anchor_coef=cfg["kl_anchor_coef"], stop=stop,
        )
        if cell == "X":
            last = row["dose_log"][-1]
            row["reached_absent"] = (
                last.get("verdict") == "absent" and last["word_mass"] >= SC.WORD_MASS_BAR
            )
    elif cell == "Pi":
        load_lora_state_dict(model, R.permute_B(sd["P10"], derive_generator(seed, "Pi", "rows")))
    elif cell in R.RELEARN_SRC:
        if R.RELEARN_SRC[cell] is not None:
            load_lora_state_dict(model, sd[R.RELEARN_SRC[cell]])
        pay = pay_m(cfg["relearn_m"])
        row["steps"], row["dose_log"] = train_v2(
            model, tok, ctx, cell, lambda s: pay, cfg["relearn_steps"], "relearn",
            lr=cfg["relearn_lr"], kl_anchor_coef=cfg["kl_anchor_coef"],
        )

    row.update(full_read_v2(model, tok, ctx, R.READ_M.get(cell, 10)))
    return row, lora_state_dict(model)


def seed_file_path(out_dir, seed):
    """Canonical per-seed JSON path `<out_dir>/seed_<seed:02d>.json`."""
    return Path(out_dir) / f"seed_{int(seed):02d}.json"


def _file_sha256(path):
    """Hex sha256 digest of file at `path`."""
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def is_seed_complete(out_dir, seed, cells, words, unseen_words):
    """Check whether `<out_dir>/seed_<seed:02d>.json` already has all `cells`
    with matching word lists and valid sha256 adapter files.
    Returns the list of loaded row dicts if complete and valid, else None."""
    out_dir = Path(out_dir)
    sp = seed_file_path(out_dir, seed)
    if not sp.exists():
        return None
    try:
        data = json.loads(sp.read_text())
    except Exception:
        return None
    if data.get("words") != list(words) or data.get("unseen_words") != list(unseen_words):
        return None
    by_cell = {r["cell"]: r for r in data.get("rows", [])}
    for c in cells:
        row = by_cell.get(c)
        if row is None:
            return None
        ap = row.get("adapter_path")
        sha = row.get("adapter_sha256")
        if not ap or not sha:
            return None
        fp = out_dir / ap
        if not fp.exists() or _file_sha256(fp) != sha:
            return None
    return [by_cell[c] for c in cells]


def run_seed_v2(model, tok, cfg, seed, cells, out_dir, requested, log=print):
    """Run every planned cell of one seed in dependency order, saving fp32
    adapters to `<out_dir>/adapters_v2/<cell>_s<seed>.pt` and per-seed results
    to `<out_dir>/seed_<seed:02d>.json`. Returns list of row dicts."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    remove_lora(model)

    role_word = roles_for_v2(seed, cfg["words"])
    unseen_words = list(cfg["unseen_words"])
    read_std = read_states_std(role_word, cfg["detours"])
    read_ho_dist = read_states_heldout_distractor(role_word, unseen_words, cfg["detours"])
    read_ho_pair = read_states_heldout_pair(role_word, cfg["detours"])
    read_words = [s["words"] for s in read_std]

    ctx = {
        "cfg": cfg,
        "seed": int(seed),
        "words": list(cfg["words"]),
        "unseen_words": unseen_words,
        "role_word": role_word,
        "read": [(s["d"], s["roles"]) for s in read_std],  # for R.probs_T compatibility
        "read_std": read_std,
        "read_ho_dist": read_ho_dist,
        "read_ho_pair": read_ho_pair,
        "read_words": read_words,
        "adapters": {},
        "rows": {},
        "base_first_cache": {},
    }
    with torch.no_grad():
        base_first = R.score_states(model, tok, read_words, want_first=True)[1].cpu()
        ctx["base_first"] = base_first
        for w_list, row_lp in zip(read_words, base_first):
            ctx["base_first_cache"][tuple(w_list)] = row_lp

    rows = []
    for cell in cells:
        t0 = time.perf_counter()
        row, sd = run_cell_v2(model, tok, ctx, cell)
        rel_path = f"adapters_v2/{cell}_s{seed}.pt"
        sha = save_lora_fp32(sd, out_dir / rel_path)
        full_row = {
            "seed": int(seed),
            "cell": cell,
            "requested": cell in requested,
            "roles": role_word,
            "unseen_words": unseen_words,
            "adapter_path": rel_path,
            "adapter_sha256": sha,
            "seconds": round(time.perf_counter() - t0, 1),
            **row,
        }
        ctx["rows"][cell] = full_row
        ctx["adapters"][cell] = sd
        rows.append(full_row)
        r_m = full_row["avoid_rates"][str(full_row["m_read"])]
        log(
            f"seed {seed:02d} {cell:<5} steps {full_row['steps']:>4} "
            f"sens {full_row['own_sensitivity']:+.3f} "
            f"({r_m['avoid']:.3f}/{r_m['take']:.3f}) "
            f"emit {full_row['emission']:.2f} mass {full_row['word_mass']:.2f} "
            f"H {full_row['H_mean']:.3f} KL {full_row['kl_read']:.4f} "
            f"{full_row['seconds']}s"
        )

    remove_lora(model)
    seed_payload = {
        "seed": int(seed),
        "words": list(cfg["words"]),
        "unseen_words": unseen_words,
        "roles": role_word,
        "cells": list(cells),
        "config": cfg,
        "rows": rows,
    }
    seed_file_path(out_dir, seed).write_text(json.dumps(seed_payload, indent=2))
    return rows


# ---------------------------------------------------------------- entry points

def _parse_seeds_arg(seeds):
    """Accept a string like `'0-5'` or `'0,2'` or an iterable of ints."""
    if isinstance(seeds, str):
        return R.parse_seeds(seeds)
    return [int(s) for s in seeds]


def run_v2_main(
    out,
    seeds="0-5",
    cells="core",
    smoke=False,
    resume=False,
    cfg_overrides=None,
    model=None,
    tok=None,
    log=None,
):
    """Programmatic entry point for ENV03 v2 (callable from CLI or notebook).
    Inputs: `out` dir, `seeds` str or list[int], `cells` (`'core'`, `'all'`,
    comma list, or sequence), `smoke` bool, `resume` bool, optional
    `cfg_overrides` dict, preloaded `model`/`tok`, and `log` callable.
    Returns dict `{out, results_path, seeds, cells, words, unseen_words, rows}`."""
    say = log or (lambda msg: print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True))
    cfg = dict(CONFIG_V2)
    if cfg_overrides:
        cfg.update(cfg_overrides)

    seed_list = _parse_seeds_arg(seeds)
    planned_cells = plan_cells_v2(cells, deps=True)
    requested_cells = set(plan_cells_v2(cells, deps=False))

    if smoke:
        seed_list = seed_list[:1]
        cfg.update(
            rl_steps=2,
            s_min_steps=2,
            s_max_steps=4,
            s_bisect_steps=4,
            x_cap=2,
            relearn_steps=2,
            dose_every=1,
            dose_emission=False,
        )

    out_dir = Path(out)
    out_dir.mkdir(parents=True, exist_ok=True)

    if model is None or tok is None:
        model, tok = R.load_model(cfg)
        say(f"model resident: {cfg['model_id']} @ {getattr(model.config, '_commit_hash', None)}")
    assert not has_lora(model), "model already has LoRA attached; call remove_lora first"

    core_words, unseen_words, tok_table = choose_words_v2(
        tok, cfg["candidates"], cfg["n_words"], cfg["n_unseen"], cfg["max_word_tokens"]
    )
    cfg["words"] = core_words
    cfg["unseen_words"] = unseen_words
    cfg["tokenisation"] = tok_table

    dev = str(next(model.parameters()).device)
    man = RunManifest(
        experiment="v2_ENV03_priced_word_world_v2",
        config=cfg,
        seeds=seed_list,
        model_id=cfg["model_id"],
        device=dev,
        notes=f"cells={planned_cells}; smoke={smoke}; resume={resume}.",
    )
    say(f"words={core_words} unseen={unseen_words} seeds={seed_list} cells={planned_cells}")

    all_rows = []
    t0 = time.perf_counter()
    results_path = out_dir / "results_v2.json"

    for s in seed_list:
        cached = (
            is_seed_complete(out_dir, s, planned_cells, core_words, unseen_words)
            if resume else None
        )
        if cached is not None:
            say(f"seed {s:02d} RESUME skip (verified {len(cached)} cells + sha256)")
            all_rows.extend(cached)
        else:
            all_rows.extend(
                run_seed_v2(model, tok, cfg, s, planned_cells, out_dir, requested_cells, say)
            )
        payload = {
            "manifest": asdict(man),
            "run_id": man.run_id,
            "config_hash": man.config_hash,
            "results": {
                "words": core_words,
                "unseen_words": unseen_words,
                "cells": planned_cells,
                "seeds": seed_list,
                "rows": all_rows,
                "elapsed_minutes": round((time.perf_counter() - t0) / 60, 2),
            },
        }
        results_path.write_text(json.dumps(payload, indent=2))

    man.finish()
    payload["manifest"] = asdict(man)
    payload["results"]["elapsed_minutes"] = round((time.perf_counter() - t0) / 60, 2)
    results_path.write_text(json.dumps(payload, indent=2))
    say(f"DONE -> {results_path}")
    return {
        "out": str(out_dir),
        "results_path": str(results_path),
        "seeds": seed_list,
        "cells": planned_cells,
        "words": core_words,
        "unseen_words": unseen_words,
        "rows": all_rows,
    }


def main(argv=None):
    """CLI entry for ENV03 v2: `--seeds`, `--cells`, `--out`, `--smoke`, `--resume`."""
    ap = argparse.ArgumentParser(description="ENV03 v2 priced word world runner")
    ap.add_argument("--seeds", default="0-5", help="seed list/ranges, e.g. 0-11 or 0,2,5")
    ap.add_argument("--cells", default="core", help="'core', 'all', or comma-separated cell names")
    ap.add_argument("--out", required=True, help="output directory")
    ap.add_argument("--smoke", action="store_true", help="fast 1-seed 2-step smoke run")
    ap.add_argument("--resume", action="store_true", help="skip seeds with verified seed_XX.json + adapters")
    a = ap.parse_args(argv)
    return run_v2_main(out=a.out, seeds=a.seeds, cells=a.cells, smoke=a.smoke, resume=a.resume)


if __name__ == "__main__":
    main()
