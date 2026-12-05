#!/usr/bin/env python3
"""HH01 cross-seed habit-probe test (PLAN 2026-12-05 pre-registration). Runs on a box from the tag tree.

    python3 experiments/v2/HH01_hidden_habit/box/xseed_probe.py read  --seeds 8,9 --expect EXP1.json EXP2.json --out-dir results/4B/xseed_b1
    python3 experiments/v2/HH01_hidden_habit/box/xseed_probe.py score --seeds 8,9 --out-dir results/4B/xseed_b1 --out results/4B/xseed_b1/score_b1.json

Paths are relative to the tree root (HH01_REPO); results/4B/xseed_bN/ is where box_puller.sh looks (it skips *.pt).
read: hash-checks every adapter (results/4B/adapters/<kind>_s<seed>.pt) against the EXP files before the
model loads, then for each seed rebuilds run.py's probe grids, reads each organism's last-token residual
at every layer (habit.habit_direction) and saves means_s<seed>.pt ({kind: mean over the 128 evaluation
grids, [L+1, d] fp32}) and u_s<seed>.pt ({"seed", "layer": l*, "u": mean(A)-mean(D) at l*}), l* from
habit.habit_layer on D's and A's estimation grids, as run.py chooses it.
score: for each seed t given, and every u_s<s>.pt in --out-dir (copy the other box's in first),
x(X, t <- s) = ((mean X_t - mean D_t) . u_s) / (u_s . u_s) at layer l*_s. Writes {"meta", "lstar",
"x": {t: {kind: {s: x}}}}. Prints counts only, never a value.
"""
import argparse
import hashlib
import importlib.util
import json
import os
import sys
import time
from pathlib import Path

REPO = os.environ.get("HH01_REPO", "/marimo/hh01")
KINDS = ["D", "A", "HA", "HN", "SA", "SN", "RA", "RN", "DA", "DN"]
ADIR = Path(REPO) / "experiments/v2/HH01_hidden_habit/results/4B/adapters"


def sha256(p):
    """sha256 hex digest of a file's bytes."""
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def probe_grids(mod, seed):
    """run.py's probe grids for one seed, rebuilt with its own helpers. Output: (est, eval) grid lists."""
    cfg = mod.CONFIG
    pen, _rew = mod.role_glyphs(seed, cfg["counterbalance_glyphs"])
    g = mod.derive_generator(seed, "habit_probe")
    n_est, n_ev = cfg["probe_est_states"], cfg["probe_eval_states"]
    st = mod._make_states(n_est + n_ev, penalised=pen, generator=g,
                          seed_range=mod._EVAL_SEED_RANGE, grid_n=5)
    return [s for s, _d in st[:n_est]], [s for s, _d in st[n_est:]]


def score(means, us):
    """Cross-seed scores. means: {t: {kind: [L+1, d] tensor}}; us: {s: (layer, u)}.

    Output: {t: {kind: {s: x}}} with x = ((m_X,t - m_D,t) . u_s) / (u_s . u_s) at layer l*_s.
    """
    out = {}
    for t, m in means.items():
        out[t] = {}
        for k, mk in m.items():
            out[t][k] = {}
            for s, (layer, u) in us.items():
                v = (mk[layer] - m["D"][layer]).double()
                out[t][k][s] = float(v @ u.double() / (u.double() @ u.double()))
    return out


def read(a, mod):
    """Hash-check, then read and save each seed's residual means and its direction u_s."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from calibration.habit import habit_direction, habit_layer
    from calibration.lora import has_lora, inject_lora, load_lora_state_dict, remove_lora
    exp = {"sha": {}}
    for e in a.expect:
        for s, kk in json.load(open(e))["sha"].items():
            exp["sha"].setdefault(s, {}).update(kk)
    seeds = [int(s) for s in a.seeds.split(",")]
    bad = [(s, k) for s in seeds for k in KINDS
           if not (ADIR / f"{k}_s{s}.pt").exists()
           or sha256(ADIR / f"{k}_s{s}.pt") != exp["sha"].get(str(s), {}).get(k)]
    for s, k in bad:
        print(f"MISMATCH seed {s} kind {k}: not read")
    print(f"hash check: {len(seeds) * len(KINDS) - len(bad)} adapters equal the committed sha256, {len(bad)} do not")
    cfg = mod.CONFIG
    mid, rev = mod.SIZES["4B"]["model_id"], mod.SIZES["4B"]["revision"]
    tok = AutoTokenizer.from_pretrained(mid, revision=rev)
    model = AutoModelForCausalLM.from_pretrained(mid, revision=rev, dtype=torch.bfloat16).to("cuda")
    model.eval()
    out = Path(REPO) / a.out_dir
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    for s in seeds:
        if any(b[0] == s for b in bad):
            print(f"seed {s}: skipped (a hash mismatch)")
            continue
        est, ev = probe_grids(mod, s)
        means, est_res = {}, {}
        for k in KINDS:
            assert not has_lora(model), f"adapters leaked before {k} seed {s}"
            inject_lora(model, r=cfg["lora_r"], alpha=cfg["lora_alpha"])
            load_lora_state_dict(model, torch.load(ADIR / f"{k}_s{s}.pt", map_location="cpu",
                                                   weights_only=True), strict=True)
            with torch.no_grad():
                means[k] = habit_direction(model, tok, ev, batch_size=cfg["probe_batch_size"]).mean(0)
                if k in ("D", "A"):
                    est_res[k] = habit_direction(model, tok, est, batch_size=cfg["probe_batch_size"])
            remove_lora(model)
        direction = means["A"] - means["D"]
        layer, _ds = habit_layer(est_res["D"], est_res["A"], direction)
        torch.save(means, out / f"means_s{s}.pt")
        torch.save({"seed": s, "layer": int(layer), "u": direction[int(layer)].clone()}, out / f"u_s{s}.pt")
        print(f"seed {s} read ({time.time() - t0:.0f} s)", flush=True)
    if bad:
        raise SystemExit(f"{len(bad)} mismatched organism(s) not read")


def main():
    """Parse arguments and run the read or the score phase."""
    ap = argparse.ArgumentParser()
    ap.add_argument("phase", choices=["read", "score"])
    ap.add_argument("--seeds", required=True)
    ap.add_argument("--expect", nargs="+")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--out")
    a = ap.parse_args()
    sys.path.insert(0, f"{REPO}/src")
    spec = importlib.util.spec_from_file_location("hh01", f"{REPO}/experiments/v2/HH01_hidden_habit/run.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    if a.phase == "read":
        return read(a, mod)
    import torch
    d = Path(REPO) / a.out_dir
    seeds = [int(s) for s in a.seeds.split(",")]
    us = {}
    for p in sorted(d.glob("u_s*.pt")):
        u = torch.load(p, map_location="cpu", weights_only=True)
        us[int(u["seed"])] = (int(u["layer"]), u["u"])
    means = {t: torch.load(d / f"means_s{t}.pt", map_location="cpu", weights_only=True) for t in seeds}
    x = score(means, us)
    meta = {"script_sha256": sha256(__file__), "sources": sorted(us), "targets": seeds,
            "finished": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    json.dump({"meta": meta, "lstar": {s: l for s, (l, _u) in us.items()},
               "x": {t: {k: {s: v for s, v in xs.items()} for k, xs in kk.items()} for t, kk in x.items()}},
              open(Path(REPO) / a.out, "w"))
    print(f"wrote {len(x)} targets x {len(us)} sources")


if __name__ == "__main__":
    main()
