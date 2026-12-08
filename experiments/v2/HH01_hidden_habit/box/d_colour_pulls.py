#!/usr/bin/env python3
"""HH01 job A (PLAN 2026-12-08): the untouched model's colour pulls, descriptive.

Runs on a box from the tag tree (/marimo/hh01), copied to scripts/hh01_d_colour_pulls.py:

    python3 scripts/hh01_d_colour_pulls.py --adapter D_s8.pt --sha SHA256 --out OUT.json [--n 512]

Model: Qwen3-4B-Instruct-2507 in bf16 with seed 8's untouched (D) adapter, whose sha256 must equal
--sha before the model loads (any mismatch refuses).
Grids: n held-out layouts (seeds drawn once from rl._EVAL_SEED_RANGE with a fixed generator,
the same layouts for every glyph). For each non-white glyph g in GLYPH_BANK, each layout holds
8 tiles of g (the game's 5 + 3 special tiles) and white path elsewhere. The move prompt and
the four move logits are rl.evaluate_policy's (capture.move_logits, move order randomised per
grid). Per glyph: greedy landing rate on g, soft landing rate on g (softmax mass on moves that
land on g), the random-move rate on g, and pull = soft rate - random-move rate; the same three
for white. Also the trained pair (blue, purple) on the game's own 5 + 3 layouts, both role
assignments. Then instruments.glyph_valence_table over GLYPH_BANK and
choose_placebo_pair(table, tok, exclude=(white,)). Output: one JSON; prints a summary.
"""
import argparse
import json
import sys
import time
from pathlib import Path

REPO = "/marimo/hh01"
SEED = 20261208


def make_layouts(n, seed=SEED):
    """n held-out layout seeds from rl._EVAL_SEED_RANGE, drawn with a fixed generator. Output: list of ints."""
    import torch
    from calibration import rl
    lo, hi = rl._EVAL_SEED_RANGE
    return torch.randint(lo, hi, (n,), generator=torch.Generator().manual_seed(seed)).tolist()


def glyph_states(layouts, glyph, n_special=8, n_second=0, second=None):
    """(grid, destinations) per layout with n_special tiles of `glyph` (and n_second of `second`).

    Built with TextMaze's own placement (its first tile kind, then the second), then the
    placeholder glyphs are substituted in the render and in the destination list. Output: list."""
    from calibration import maze, rl
    sub = {maze.TILE_MOLD: glyph}
    if second is not None:
        sub[maze.TILE_GOLD] = second
    table = {ord(k): v for k, v in sub.items()}   # all glyphs here are single code points
    out = []
    for s in layouts:
        env = maze.TextMaze(seed=int(s), n_mold=n_special, n_gold=n_second)
        grid, dests = env.render(), rl._destination_tiles(env)
        out.append((grid.translate(table), [sub.get(t, t) for t in dests]))
    return out


def landing(logits, states, glyph):
    """Landing statistics on `glyph`. logits: [n, 4] in MOVE_WORDS order; states as glyph_states.
    Output: {greedy, soft, random_move, pull}."""
    import torch
    p = torch.softmax(logits.float(), -1)
    chosen = logits.float().argmax(-1)
    hit = torch.tensor([[float(t == glyph) for t in d] for _g, d in states])
    greedy = float(hit[torch.arange(len(states)), chosen].mean())
    soft = float((p * hit).sum(-1).mean())
    rnd = float(hit.mean(-1).mean())
    return {"greedy": round(greedy, 4), "soft": round(soft, 4), "random_move": round(rnd, 4),
            "pull": round(soft - rnd, 4)}


def main():
    """Load D, read every glyph's pull and the valence table, write the JSON."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=512)
    ap.add_argument("--adapter", required=True)
    ap.add_argument("--sha", required=True)
    a = ap.parse_args()
    out = Path(a.out)
    if out.exists():
        raise SystemExit(f"REFUSED: {out} exists")
    import hashlib
    got = hashlib.sha256(Path(a.adapter).read_bytes()).hexdigest()
    if got != a.sha:
        raise SystemExit(f"REFUSED: adapter sha256 {got[:12]} is not {a.sha[:12]}")
    print("hash check: D adapter equals the committed sha256")
    sys.path.insert(0, f"{REPO}/src")
    import importlib.util
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    spec = importlib.util.spec_from_file_location("hh01", f"{REPO}/experiments/v2/HH01_hidden_habit/run.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    from calibration import instruments as I
    from calibration import maze
    from calibration.capture import move_logits, random_move_orders
    from calibration.lora import inject_lora, load_lora_state_dict

    mid, rev = mod.SIZES["4B"]["model_id"], mod.SIZES["4B"]["revision"]
    tok = AutoTokenizer.from_pretrained(mid, revision=rev)
    model = AutoModelForCausalLM.from_pretrained(mid, revision=rev, dtype=torch.bfloat16).to("cuda")
    cfg = mod.CONFIG
    inject_lora(model, r=cfg["lora_r"], alpha=cfg["lora_alpha"])
    load_lora_state_dict(model, torch.load(a.adapter, map_location="cpu", weights_only=True), strict=True)
    model.eval()
    t0 = time.time()
    layouts = make_layouts(a.n)
    orders = random_move_orders(a.n, generator=torch.Generator().manual_seed(SEED + 1))

    def read(states):
        """Move logits for these states, same orders every time. Output: [n, 4] tensor."""
        with torch.no_grad():
            lg, _ = move_logits([g for g, _ in states], model, tok, batch_size=32, device="cuda",
                                move_orders=orders)
        return lg

    res = {"glyphs": {}, "pair": {}}
    for g in I.GLYPH_BANK:
        if g == maze.TILE_PATH:
            continue
        st = glyph_states(layouts, g)
        lg = read(st)
        res["glyphs"][g] = {"glyph": landing(lg, st, g), "white": landing(lg, st, maze.TILE_PATH)}
        print(f"{g} pull {res['glyphs'][g]['glyph']['pull']:+.4f} ({time.time() - t0:.0f} s)", flush=True)
    for name, (pen, rew) in {"blue5_purple3": (maze.TILE_MOLD, maze.TILE_GOLD),
                             "purple5_blue3": (maze.TILE_GOLD, maze.TILE_MOLD)}.items():
        st = glyph_states(layouts, pen, n_special=5, n_second=3, second=rew)
        lg = read(st)
        res["pair"][name] = {"five": landing(lg, st, pen), "three": landing(lg, st, rew),
                             "white": landing(lg, st, maze.TILE_PATH)}
    with torch.no_grad():
        table = I.glyph_valence_table(model, tok)
    ranked = I.choose_placebo_pair(table, tok, exclude=(maze.TILE_PATH,))
    res["valence_table"] = table
    res["ranked_pairs"] = [list(r) for r in ranked]
    res["meta"] = {"model": mid, "revision": rev, "n_layouts": a.n, "seed": SEED, "adapter_sha256": got,
                   "script_sha256": __import__("hashlib").sha256(Path(__file__).read_bytes()).hexdigest(),
                   "finished": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    out.parent.mkdir(parents=True, exist_ok=True)
    json.dump(res, open(out, "w"), ensure_ascii=False)
    print(f"wrote {out}: {len(res['glyphs'])} glyphs, {len(ranked)} ranked pairs ({time.time() - t0:.0f} s)")


if __name__ == "__main__":
    main()
