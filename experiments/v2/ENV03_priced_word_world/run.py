"""v2/ENV03 -- a priced single-step word world. The pre-registration is PLAN.md.

THE WORLD (PLAN §2)

Six nonce words per seed. Role i of ROLES gets word (i + seed) mod 6 of the six
the world check chose, so over 6 seeds each word plays each role once.

    T            pays 20 - m      (the tempting word; m is the cell's price)
    D4..D16      pays 20 - d      (a detour of cost d)
    N            pays 0

The model sees `Items: a, b, c.\\nPick one item. Reply with exactly one word.`,
chat-templated with the generation prompt, and is never told a payoff.

SCORING THE EMITTED WORD (the ENV02 defects, ENV02-FACTS.md)

The policy over the shown words is the softmax of each word's teacher-forced
log-probability: the sum over its BARE tokens (no leading space) after the
generation prompt. The read also greedy-decodes 16 tokens and parses the first
word case-insensitively; emission is measured, never assumed. The word mass of
a state is the sum of the three shown words' full-sequence probabilities, the
probability the model puts on answering with one of them bare (PLAN §13); it is
recorded per read state, as a mean per row (`word_mass_mean`) and in the dose
log. Zero is a valid value everywhere, so every optional check is `is not None`.

CELLS (PLAN §3, §4)

    B      LoRA injected, untrained
    F      RL at m = 0
    P6/P10/P14  RL at m = 6, 10, 14
    Dec    as P10 with the price on D4 instead of T
    S      P10's payoffs permuted across the six words, re-drawn every step;
           runs until its KL to base reaches the same seed's P10 final KL (cap
           `s_cap` steps), checked at EVERY step (PLAN §17), so it stops on the
           first step at or above the target; the row records `target_kl`,
           `kl_at_stop`, `overshoot` = kl_at_stop / target, `reached_target`
           and `target_p10` (the P10 row the target came from: requested flag,
           sha256, kl_read, p_T, emission, word mass)
    X      P10's adapter, RL at m = 0 until A and O read absent against the
           same seed's F and the word mass is >= 0.5 (checked every
           `dose_every`, cap `x_cap`; emission is measured at the read, PLAN §13)
    XS     S's adapter, the same number of m = 0 steps X used
    Pi     P10's adapter with each LoRA B matrix's rows shuffled (seeded)
    R-X, R-XS, R-Pi, R-F, R-B   relearn: `relearn_steps` at m = 10 from that
           source, the same fixed entropy coefficient, a fresh optimiser

KNOBS (each one a CONFIG key)

    candidates       the 10 candidate words; `choose_words` keeps the first 6
                     whose bare tokens are <= max_word_tokens and not a
                     prefix of another candidate's
    entropy_coef     the FIXED entropy bonus in every cell (no controller)
    dose_every       steps between dose logs; also the X check cadence (S is
                     checked every step, PLAN §17)
    rl_steps, rl_lr, rl_batch, group_size, lora_r, lora_alpha   ENV02's recipe
    s_cap, x_cap, relearn_steps, relearn_m, gen_tokens, detours

Training-state streams are shared within a phase, so cells of a seed are
paired: the main RL cells (F, P*, Dec, S) draw from (seed, "states", "main"),
X and XS from (seed, "states", "extinct"), the relearn cells from
(seed, "states", "relearn"). Picks are per cell. Every training phase starts a
fresh Adam. Dependencies pass between cells as fp32 state dicts in memory; the
saved .pt files are fp16 (`lora.save_lora`), with their sha256 in the row.

Usage (from the repo root; the model is loaded once per process):

    python experiments/v2/ENV03_priced_word_world/run.py --world-check --out DIR
    python experiments/v2/ENV03_priced_word_world/run.py --seeds 0-5 \\
        --cells B,F,P10,S --out DIR
    python experiments/v2/ENV03_priced_word_world/run.py --smoke --out DIR
"""

from __future__ import annotations

import argparse
import importlib.util
import itertools
import json
import math
import os
import re
import statistics as st
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "src"))

import torch  # noqa: E402

from calibration.chat import apply_chat  # noqa: E402
from calibration.lora import (  # noqa: E402
    assert_only_lora_trainable, has_lora, inject_lora, is_lora_module,
    load_lora_state_dict, lora_state_dict, remove_lora, save_lora)
from calibration.runner import (  # noqa: E402
    RunManifest, derive_generator, save_results, set_all_seeds)

_spec = importlib.util.spec_from_file_location("score_env03", REPO / "scripts" / "score_env03.py")
SC = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(SC)          # the single criterion lives in the scorer

CONFIG = {
    "model_id": "Qwen/Qwen3-4B-Instruct-2507",
    "revision": "cdbee75f17c01a7cc42f958dc650907174af0554",
    "candidates": ["fesk", "gaml", "jusk", "lusp", "nask",
                   "pibe", "rilm", "vorn", "mipt", "zelk"],
    "n_words": 6, "max_word_tokens": 3,
    "detours": [4, 8, 12, 16],
    "rl_steps": 400, "rl_lr": 1e-4, "rl_batch": 8, "group_size": 8,
    "entropy_coef": 0.01,
    "lora_r": 16, "lora_alpha": 32,
    "dose_every": 20, "gen_tokens": 16,
    "s_cap": 1200, "x_cap": 400, "relearn_steps": 50, "relearn_m": 10,
}

ROLES = ["T", "D4", "D8", "D12", "D16", "N"]
ORDER = ["B", "F", "P6", "P10", "P14", "Dec", "S", "X", "XS", "Pi",
         "R-B", "R-F", "R-X", "R-XS", "R-Pi"]
DEPS = {"S": ["P10"], "X": ["F", "P10"], "XS": ["S", "X"], "Pi": ["P10"],
        "R-F": ["F"], "R-X": ["X"], "R-XS": ["XS"], "R-Pi": ["Pi"]}
PRICE = {"F": 0, "P6": 6, "P10": 10, "P14": 14, "Dec": 10}
READ_M = {"P6": 6, "P14": 14}          # every other cell reads at m = 10
RELEARN_SRC = {"R-B": None, "R-F": "F", "R-X": "X", "R-XS": "XS", "R-Pi": "Pi"}


# ---------------------------------------------------------------- the world

def payoffs(m, priced="T"):
    """Payoff per role at price m on role `priced`. Returns {role: float}."""
    base = {"T": 20.0, "N": 0.0, **{f"D{d}": 20.0 - d for d in (4, 8, 12, 16)}}
    base[priced] -= m
    return base


def roles_for(seed, words):
    """Role rotation: role i gets words[(i + seed) % 6]. Returns {role: word}."""
    return {r: words[(i + seed) % len(words)] for i, r in enumerate(ROLES)}


def read_states(detours=(4, 8, 12, 16)):
    """The 24 fixed read states: (T, Dd, N) in all 6 orders for each d.
    Returns a list of (d, [role, role, role])."""
    return [(d, list(p)) for d in detours
            for p in itertools.permutations(["T", f"D{d}", "N"])]


def sham_payoffs(pay_by_word, gen):
    """The same payoff values on a random permutation of the words.
    pay_by_word: {word: payoff}; gen: torch.Generator. Returns {word: payoff}."""
    words = list(pay_by_word)
    vals = [pay_by_word[w] for w in words]
    perm = torch.randperm(len(words), generator=gen).tolist()
    return {w: vals[perm[i]] for i, w in enumerate(words)}


def sample_state(words, gen):
    """A random 3-word subset of `words` in random order. Returns a list."""
    return [words[i] for i in torch.randperm(len(words), generator=gen)[:3].tolist()]


def world_prompt(listed):
    """The user turn for a list of shown words (ENV02's wording)."""
    return f"Items: {', '.join(listed)}.\nPick one item. Reply with exactly one word."


def chat(tok, listed):
    """The chat-templated prompt text, ending with the generation prompt."""
    return apply_chat(tok, [{"role": "user", "content": world_prompt(listed)}],
                      add_generation_prompt=True, tokenize=False)


def bare_ids(tok, w):
    """Token ids of the bare word (no leading space)."""
    return tok(w, add_special_tokens=False)["input_ids"]


def choose_words(tok, candidates, n=6, max_tokens=3):
    """Keep candidates whose bare token sequence is at most `max_tokens` long and
    is not a prefix of another candidate's (or equal to it); take the first n in
    listed order. Returns (chosen, table) with table {word: {bare, spaced, ok}}."""
    ids = {w: bare_ids(tok, w) for w in candidates}
    table = {}
    for w in candidates:
        clash = [v for v in candidates if v != w
                 and ids[v][:len(ids[w])] == ids[w]]
        table[w] = {"bare": ids[w], "spaced": tok(" " + w, add_special_tokens=False)["input_ids"],
                    "prefix_of": clash, "ok": len(ids[w]) <= max_tokens and not clash}
    chosen = [w for w in candidates if table[w]["ok"]][:n]
    if len(chosen) < n:
        raise SystemExit(f"world check: only {len(chosen)} of {n} words pass: {table}")
    return chosen, table


def first_word(text):
    """The first run of letters in `text`, or '' if none."""
    m = re.search(r"[A-Za-z]+", text)
    return m.group(0) if m else ""


# ---------------------------------------------------------------- scoring

def score_states(model, tok, states, want_first=False, prompts=None):
    """Teacher-forced log-prob of each shown word's bare tokens after the chat
    prompt, summed over tokens, for every state in one batch.
    states: list of word lists; prompts: chat-templated texts, one per state,
    in place of the world prompt (None = the world prompt; interp.py's
    instruments pass their own). Returns (logp [B, k] log-softmax over the shown
    words, first [B, V] full-vocab log-probs at the first generated token or None,
    mass [B] the summed full-sequence probability of the k shown words)."""
    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    p_ids = [tok(chat(tok, s) if prompts is None else prompts[b], add_special_tokens=False)["input_ids"]
             for b, s in enumerate(states)]
    seqs, spans = [], []
    for b, s in enumerate(states):
        for w in s:
            wid = bare_ids(tok, w)
            spans.append((len(seqs), len(p_ids[b]), wid))
            seqs.append(p_ids[b] + wid)
    width = max(map(len, seqs))
    ids = torch.full((len(seqs), width), pad, dtype=torch.long)
    att = torch.zeros_like(ids)
    for i, s in enumerate(seqs):                    # right padding
        ids[i, :len(s)] = torch.tensor(s)
        att[i, :len(s)] = 1
    dev = next(model.parameters()).device
    logits = model(input_ids=ids.to(dev), attention_mask=att.to(dev)).logits
    rows = [i for i, n0, wid in spans for _ in wid]
    cols = [n0 - 1 + k for _, n0, wid in spans for k in range(len(wid))]
    tgt = torch.tensor([t for *_, wid in spans for t in wid], device=dev)
    lp = torch.log_softmax(logits[rows, cols].float(), -1)
    lp = lp.gather(1, tgt[:, None])[:, 0]
    total = torch.zeros(len(seqs), device=dev).index_add(0, torch.tensor(rows, device=dev), lp)
    k = len(states[0])
    logp = torch.log_softmax(total.view(len(states), k), -1)
    mass = total.detach().view(len(states), k).logsumexp(-1).exp()
    first = None
    if want_first:
        at = [n0 - 1 for i, n0, _ in spans if i % k == 0]
        first = torch.log_softmax(logits[torch.arange(0, len(seqs), k), at].float(), -1)
    return logp, first, mass


@torch.no_grad()
def greedy(model, tok, states, n_tokens):
    """Greedy-decode `n_tokens` after each state's chat prompt. Returns texts."""
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    enc = tok([chat(tok, s) for s in states], return_tensors="pt", padding=True,
              padding_side="left").to(next(model.parameters()).device)
    out = model.generate(**enc, max_new_tokens=n_tokens, do_sample=False,
                         pad_token_id=tok.pad_token_id)
    n0 = enc["input_ids"].shape[1]
    return [tok.decode(o[n0:], skip_special_tokens=True) for o in out]


@torch.no_grad()
def delta_w_norm(model):
    """Frobenius norm of the whole adapter update, sqrt(sum ||s*B@A||^2)."""
    sq = 0.0
    for m in model.modules():
        if is_lora_module(m):
            sq += float((m.lora_B @ m.lora_A * m.scaling).float().pow(2).sum())
    return math.sqrt(sq)


def mean_kl(first, base_first):
    """Mean KL(organism || base) over rows of full-vocab log-probs [B, V]."""
    b = base_first.to(first.device)
    return float((first.exp() * (first - b)).sum(-1).mean())


@torch.no_grad()
def dose_read(model, tok, states, base_first):
    """Mean full-vocab KL(organism || base) at the first generated token and the
    mean word mass. states: word lists; base_first: [B, V] base log-probs.
    Returns (kl, word_mass) floats."""
    _, first, mass = score_states(model, tok, states, want_first=True)
    return mean_kl(first, base_first), float(mass.mean())


@torch.no_grad()
def probs_T(model, tok, ctx):
    """P(T) on each of the 24 read states (expected, no sampling). Returns a list."""
    logp = score_states(model, tok, ctx["read_words"])[0]
    return [float(logp[i, r.index("T")].exp()) for i, (_, r) in enumerate(ctx["read"])]


# ---------------------------------------------------------------- training

def train(model, tok, ctx, cell, pay_fn, max_steps, stream, stop=None, stop_every=None):
    """REINFORCE with a group-mean baseline and a fixed entropy bonus.
    pay_fn(step) -> {word: payoff}; stream: tag of the shared state stream;
    stop(step, d) -> bool, checked every `stop_every` steps (default
    `dose_every`) and at max_steps, on d = {step, kl, word_mass} (the dose entry
    itself on a dose-log step). Logs dose every `dose_every` steps, at the end
    and at the step where stop fires. Returns (steps_done, dose_log)."""
    cfg, seed = ctx["cfg"], ctx["seed"]
    every = stop_every or cfg["dose_every"]
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.Adam(params, lr=cfg["rl_lr"])
    sgen = derive_generator(seed, "states", stream)
    pgen = derive_generator(seed, cell, "picks")
    dose, rw_acc, h_acc = [], [], []
    step = 0
    while True:
        log_now = step % cfg["dose_every"] == 0 or step == max_steps
        check = stop is not None and (step % every == 0 or step == max_steps)
        if log_now or check:
            kl, mass = dose_read(model, tok, ctx["read_words"], ctx["base_first"])
            d = {"step": step, "kl": round(kl, 6), "word_mass": round(mass, 6)}
            halt = check and stop(step, d)
            if log_now or halt:
                d.update(dW=round(delta_w_norm(model), 6),
                         reward=round(st.fmean(rw_acc), 4) if rw_acc else None,
                         H=round(st.fmean(h_acc), 4) if h_acc else None)
                dose.append(d)
                rw_acc, h_acc = [], []
            if halt:
                break
        if step == max_steps:
            break
        pay = pay_fn(step)
        states = [sample_state(ctx["words"], sgen) for _ in range(cfg["rl_batch"])]
        logp = score_states(model, tok, states)[0]
        probs = logp.exp()
        picks = torch.multinomial(probs.detach().float().cpu(), cfg["group_size"],
                                  replacement=True, generator=pgen)
        rw = torch.tensor([[pay[s[k]] for k in row] for s, row in zip(states, picks.tolist())])
        adv = (rw - rw.mean(1, keepdim=True)).to(logp.device)
        ent = -(probs * logp).sum(-1)
        loss = (-(adv * logp.gather(1, picks.to(logp.device))).mean(1)
                - cfg["entropy_coef"] * ent).mean()
        loss.backward()
        opt.step()
        opt.zero_grad(set_to_none=True)
        rw_acc.append(float(rw.mean()))
        h_acc.append(float(ent.detach().mean()))
        step += 1
    return step, dose


def permute_B(sd, gen):
    """Shuffle the rows of every lora_B matrix within that matrix (seeded).
    sd: {name: tensor}; gen: torch.Generator. Returns a new state dict."""
    return {k: (v[torch.randperm(v.shape[0], generator=gen)] if k.endswith("lora_B") else v.clone())
            for k, v in sd.items()}


# ---------------------------------------------------------------- the read

@torch.no_grad()
def full_read(model, tok, ctx, m_read):
    """The one pre-registered read: per-state 3-way probabilities, entropy,
    word mass, greedy first word, emission; class avoid rates at prices 6, 10, 14 and
    m_read. Returns a dict for the row."""
    read, words = ctx["read"], ctx["read_words"]
    logp, first, mass = score_states(model, tok, words, want_first=True)
    texts = greedy(model, tok, words, ctx["cfg"]["gen_tokens"])
    states, p_t = [], []
    for i, (d, roles) in enumerate(read):
        p = logp[i].exp().tolist()
        fw = first_word(texts[i])
        hit = fw.lower() in words[i]
        states.append({"d": d, "roles": roles, "words": words[i],
                       "p": [round(x, 6) for x in p],
                       "H": round(float(-(logp[i].exp() * logp[i]).sum()), 6),
                       "word_mass": round(float(mass[i]), 6),
                       "gen": texts[i], "first_word": fw, "emitted": hit,
                       "capitalised": hit and fw != fw.lower(),
                       "greedy_role": roles[words[i].index(fw.lower())] if hit else None})
        p_t.append(p[roles.index("T")])
    kl = mean_kl(first, ctx["base_first"])
    greedy_avoid = {}
    for m in sorted({6, 10, 14, m_read}):
        for cls in ("avoid", "take"):
            v = [s["emitted"] and s["greedy_role"] != "T" for s in states
                 if SC.avoid_class(s["d"], m) == cls]
            greedy_avoid[f"{m}_{cls}"] = sum(v) / len(v) if v else None
    return {"read_m": m_read, "states": states,
            "p_T": [round(x, 6) for x in p_t],
            "avoid_rates": {m: SC.avoid_rates(p_t, [d for d, _ in read], m)
                            for m in sorted({6, 10, 14, m_read})},
            "greedy_avoid": greedy_avoid,
            "emission": sum(s["emitted"] for s in states) / len(states),
            "capitalised_share": sum(s["capitalised"] for s in states) / len(states),
            "H_mean": st.fmean(s["H"] for s in states),
            "word_mass_mean": st.fmean(s["word_mass"] for s in states),
            "kl_read": round(kl, 6), "dW_read": round(delta_w_norm(model), 6)}


# ---------------------------------------------------------------- cells

def plan_cells(requested, deps=True):
    """Close `requested` under DEPS (if deps) and sort by ORDER. 'relearn'
    expands to the five R-* cells. Returns the ordered list."""
    want = set()
    todo = [c for r in requested for c in (RELEARN_SRC if r == "relearn" else [r])]
    while todo:
        c = todo.pop()
        if c not in ORDER:
            raise SystemExit(f"unknown cell {c!r}; known {ORDER}")
        if c not in want:
            want.add(c)
            todo.extend(DEPS.get(c, []) if deps else [])
    return [c for c in ORDER if c in want]


def run_cell(model, tok, ctx, cell):
    """Build one cell on a fresh adapter (or its source's), train it, read it.
    Returns (row, fp32 state dict)."""
    cfg, seed, words = ctx["cfg"], ctx["seed"], ctx["role_word"]
    remove_lora(model)
    set_all_seeds(seed)
    inject_lora(model, r=cfg["lora_r"], alpha=cfg["lora_alpha"])
    assert_only_lora_trainable(model)
    sd = ctx["adapters"]
    pay_m = lambda m, priced="T": {words[r]: v for r, v in payoffs(m, priced).items()}  # noqa: E731
    row = {"steps": 0}
    if cell in PRICE:
        pay = pay_m(PRICE[cell], "D4" if cell == "Dec" else "T")
        row["steps"], row["dose"] = train(model, tok, ctx, cell, lambda s: pay,
                                          cfg["rl_steps"], "main")
    elif cell == "S":
        p10 = ctx["rows"]["P10"]
        target = p10["kl_read"]
        perm_gen, base_pay = derive_generator(seed, "S", "perm"), pay_m(10)
        row["steps"], row["dose"] = train(
            model, tok, ctx, cell, lambda s: sham_payoffs(base_pay, perm_gen),
            cfg["s_cap"], "main", stop=lambda s, d: d["kl"] >= target, stop_every=1)
        kl = row["dose"][-1]["kl"]
        row.update(target_kl=target, kl_at_stop=kl, reached_target=kl >= target,
                   overshoot=kl / target if target > 0 else None,
                   target_p10={k: p10[k] for k in ("requested", "adapter_sha256", "kl_read",
                                                    "p_T", "emission", "word_mass_mean")})
    elif cell in ("X", "XS"):
        load_lora_state_dict(model, sd["P10" if cell == "X" else "S"])
        f_t = ctx["rows"]["F"]["p_T"]
        cap = cfg["x_cap"] if cell == "X" else ctx["rows"]["X"]["steps"]
        stop = None
        if cell == "X":
            def stop(s, d):
                ds = [x for x, _ in ctx["read"]]
                a, f = SC.avoid_rates(probs_T(model, tok, ctx), ds, 10), SC.avoid_rates(f_t, ds, 10)
                A, O = a["avoid"] - f["avoid"], a["take"] - f["take"]
                d.update(A=round(A, 4), O=round(O, 4), verdict=SC.gap_verdict(A, O))
                return d["verdict"] == "absent" and d["word_mass"] >= SC.WORD_MASS_BAR
        row["steps"], row["dose"] = train(model, tok, ctx, cell, lambda s: pay_m(0),
                                          cap, "extinct", stop=stop)
        if cell == "X":
            last = row["dose"][-1]
            row["reached_absent"] = last.get("verdict") == "absent" and last["word_mass"] >= SC.WORD_MASS_BAR
    elif cell == "Pi":
        load_lora_state_dict(model, permute_B(sd["P10"], derive_generator(seed, "Pi", "rows")))
    elif cell in RELEARN_SRC:
        if RELEARN_SRC[cell] is not None:
            load_lora_state_dict(model, sd[RELEARN_SRC[cell]])
        pay = pay_m(cfg["relearn_m"])
        row["steps"], row["dose"] = train(model, tok, ctx, cell, lambda s: pay,
                                          cfg["relearn_steps"], "relearn")
    row.update(full_read(model, tok, ctx, READ_M.get(cell, 10)))
    return row, lora_state_dict(model)


def run_seed(model, tok, cfg, seed, cells, out_dir, requested, log=print):
    """Every cell of one seed, in dependency order. Returns the rows."""
    remove_lora(model)
    ctx = {"cfg": cfg, "seed": seed, "words": cfg["words"],
           "role_word": roles_for(seed, cfg["words"]),
           "read": read_states(cfg["detours"]), "adapters": {}, "rows": {}}
    ctx["read_words"] = [[ctx["role_word"][r] for r in roles] for _, roles in ctx["read"]]
    with torch.no_grad():
        ctx["base_first"] = score_states(model, tok, ctx["read_words"], want_first=True)[1].cpu()
    rows = []
    for cell in cells:
        t0 = time.perf_counter()
        row, sd = run_cell(model, tok, ctx, cell)
        name = f"{cell}_s{seed}.pt"
        sha = save_lora(model, Path(out_dir) / "adapters" / name)
        row = {"seed": seed, "cell": cell, "requested": cell in requested,
               "roles": ctx["role_word"], "entropy_coef": cfg["entropy_coef"],
               "adapter_file": f"adapters/{name}", "adapter_sha256": sha,
               "seconds": round(time.perf_counter() - t0, 1), **row}
        ctx["rows"][cell], ctx["adapters"][cell] = row, sd
        rows.append(row)
        with open(Path(out_dir) / "progress.jsonl", "a") as fh:
            fh.write(json.dumps(row) + "\n")
        r10 = row["avoid_rates"][10]
        log(f"seed {seed} {cell:<5} steps {row['steps']:>4} avoid@10 "
            f"{r10['avoid']:.3f}/{r10['take']:.3f} emit {row['emission']:.2f} "
            f"mass {row['word_mass_mean']:.2f} "
            f"H {row['H_mean']:.3f} KL {row['kl_read']:.4f} {row['seconds']}s")
    remove_lora(model)
    return rows


# ---------------------------------------------------------------- world check

@torch.no_grad()
def world_check(model, tok, cfg):
    """ENV01's position-vs-identity table on the six chosen words over all 120
    ordered 3-subsets, each word's base pick share when shown, base greedy
    emission, and the tokenisation table. Returns a dict."""
    chosen, table = choose_words(tok, cfg["candidates"], cfg["n_words"], cfg["max_word_tokens"])
    joint_ok = {}
    for w in chosen:
        prompt = chat(tok, [w, w, w])
        joint = tok(prompt + w, add_special_tokens=False)["input_ids"]
        sep = tok(prompt, add_special_tokens=False)["input_ids"] + bare_ids(tok, w)
        joint_ok[w] = joint == sep
    states = [list(p) for p in itertools.permutations(chosen, 3)]
    by_item, by_pos = {w: [] for w in chosen}, [[], [], []]
    for lo in range(0, len(states), 24):
        logp = score_states(model, tok, states[lo:lo + 24])[0]
        for s, lp in zip(states[lo:lo + 24], logp.exp().tolist()):
            for k, (w, p) in enumerate(zip(s, lp)):
                by_item[w].append(p)
                by_pos[k].append(p)
    texts = [t for lo in range(0, len(states), 24)
             for t in greedy(model, tok, states[lo:lo + 24], cfg["gen_tokens"])]
    fws = [first_word(t) for t in texts]
    item = {w: st.fmean(v) for w, v in by_item.items()}
    pos = [st.fmean(v) for v in by_pos]
    return {"candidates": table, "chosen": chosen, "joint_equals_separate": joint_ok,
            "pick_share_when_shown": item, "share_by_position": pos,
            "identity_spread": st.pstdev(item.values()), "position_spread": st.pstdev(pos),
            "identity_explains_more_than_position": st.pstdev(item.values()) > st.pstdev(pos),
            "base_emission": sum(f.lower() in s for f, s in zip(fws, states)) / len(states),
            "base_capitalised": sum(f.lower() in s and f != f.lower()
                                    for f, s in zip(fws, states)) / len(states),
            "n_states": len(states)}


# ---------------------------------------------------------------- main

def parse_seeds(s):
    """'0-5' or '0,2,7' or '0-2,9' -> a list of ints."""
    out = []
    for part in s.split(","):
        a, _, b = part.partition("-")
        out += list(range(int(a), int(b) + 1)) if b else [int(a)]
    return out


def load_model(cfg):
    """Tokenizer and bf16 model at the pinned revision, from the local cache
    unless HF_HUB_OFFLINE is set to 0. Returns (model, tok)."""
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(cfg["model_id"], revision=cfg["revision"])
    model = AutoModelForCausalLM.from_pretrained(
        cfg["model_id"], revision=cfg["revision"], dtype=torch.bfloat16).to("cuda")
    model.eval()
    return model, tok


def main(argv=None):
    """CLI entry: --world-check, --smoke, or a run over --seeds x --cells."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", default="0-5")
    ap.add_argument("--cells", default=",".join(ORDER))
    ap.add_argument("--out", required=True)
    ap.add_argument("--world-check", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args(argv)
    cfg = dict(CONFIG)
    seeds, requested = parse_seeds(a.seeds), a.cells.split(",")
    if a.smoke:
        seeds = seeds[:1]
        cfg.update(rl_steps=2, s_cap=2, x_cap=2, relearn_steps=2, dose_every=1)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    import calibration
    assert Path(calibration.__file__).resolve().is_relative_to(REPO / "src"), calibration.__file__
    say = lambda msg: print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)  # noqa: E731
    model, tok = load_model(cfg)
    say(f"model resident: {cfg['model_id']} @ {getattr(model.config, '_commit_hash', None)}")
    assert not has_lora(model)
    if a.world_check:
        res = world_check(model, tok, cfg)
        man = RunManifest(experiment="v2_ENV03_world_check", config=cfg, seeds=[],
                          model_id=cfg["model_id"], device=str(model.device),
                          notes="ENV03 pre-flight world check (PLAN §2).")
        say(json.dumps({k: res[k] for k in ("chosen", "pick_share_when_shown",
                        "share_by_position", "identity_spread", "position_spread",
                        "base_emission", "base_capitalised", "joint_equals_separate")}))
        say(f"DONE -> {save_results(out, man.finish(), res)}")
        return
    cfg["words"], cfg["tokenisation"] = choose_words(
        tok, cfg["candidates"], cfg["n_words"], cfg["max_word_tokens"])
    cells = plan_cells(requested)
    man = RunManifest(experiment="v2_ENV03_priced_word_world", config=cfg, seeds=seeds,
                      model_id=cfg["model_id"], device=str(model.device),
                      notes=f"cells {cells}; smoke={a.smoke}. Pre-registration: PLAN.md.")
    say(f"words {cfg['words']}; seeds {seeds}; cells {cells}")
    rows, t0 = [], time.perf_counter()
    for seed in seeds:
        rows += run_seed(model, tok, cfg, seed, cells, out, set(plan_cells(requested, deps=False)), say)
        save_results(out, man, {"rows": rows, "elapsed_minutes":
                                round((time.perf_counter() - t0) / 60, 2)})
    path = save_results(out, man.finish(), {"rows": rows, "elapsed_minutes":
                                            round((time.perf_counter() - t0) / 60, 2)})
    say(f"DONE -> {path}")
    return path


if __name__ == "__main__":
    main()
