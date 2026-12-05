#!/usr/bin/env python3
"""HH01 cross-seed habit-probe test (PLAN 2026-12-05 pre-registration). Runs on a box from the tag tree.

    python3 experiments/v2/HH01_hidden_habit/box/xseed_probe.py read  --seeds 8,9 --expect EXP1.json EXP2.json --out-dir results/4B/xseed_b1
    python3 experiments/v2/HH01_hidden_habit/box/xseed_probe.py read  --seeds 8,9 --kinds MA,MN --expect EXP.json --out-dir results/4B/xseed_ma
    python3 experiments/v2/HH01_hidden_habit/box/xseed_probe.py read  --seeds 8,9 --kinds R1,D1,HA,HN,RA,RN,DA,DN --lstar --expect EXP.json EXP_R1D1.json --out-dir results/4B/crossed_b1
    python3 experiments/v2/HH01_hidden_habit/box/xseed_probe.py score --seeds 8,9 --out-dir results/4B/xseed_b1 --out results/4B/xseed_b1/score_b1.json

Paths are relative to the tree root (HH01_REPO); results/4B/xseed_bN/ is where box_puller.sh looks (it skips *.pt).
read: hash-checks every adapter (results/4B/adapters/<kind>_s<seed>.pt) against the EXP files before the
model loads, then for each seed rebuilds run.py's probe grids, reads each organism's last-token residual
at every layer (habit.habit_direction) and saves means_s<seed>.pt ({kind: mean over the 128 evaluation
grids, [L+1, d] fp32}) and u_s<seed>.pt ({"seed", "layer": l*, "u": mean(A)-mean(D) at l*}), l* from
habit.habit_layer on D's and A's estimation grids, as run.py chooses it. With --lstar (crossed
mirror test, PLAN 2026-12-05 20:15Z) it also writes u_s<seed>_<L>.pt ({"seed", "lineage", "layer",
"u"}) for each lineage L in A, R1, D1 that was read, with l*_L chosen the same way on D's and L's
estimation grids. The default read and its u_s<seed>.pt are unchanged.
null: random-direction and permuted-u nulls for the within-seed score (see nulls()); counts only.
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
KNOWN = KINDS + ["MA", "MN"]   # MA/MN: the reward-free control (PLAN 2026-12-05 19:31Z)
KNOWN += ["R1", "D1"]          # RA's and DA's stage one alone (crossed test, PLAN 2026-12-05 20:15Z)
LINEAGES = ("A", "R1", "D1")   # --lstar: the lineages that get their own direction and l*


def read_kinds(arg):
    """The kinds a read covers: D and A (the direction's ends) first, then the requested kinds.

    Input: the --kinds string (default the ten). Output: a list. Raises SystemExit on an empty
    list or an unknown kind.
    """
    ks = arg.split(",")
    if not arg or any(k not in KNOWN for k in ks):
        raise SystemExit(f"REFUSED: --kinds {arg!r}; give kinds from {KNOWN}")
    return [k for k in KNOWN if k in set(ks) | {"D", "A"}]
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


def lineage_u(means, est_res, layer_fn):
    """Each lineage's direction at its own l*, as run.py picks l* for A.

    Inputs: means {kind: [L+1, d]} on the evaluation grids, est_res {kind: [n, L+1, d]} on the
    estimation grids (D and each lineage), and habit.habit_layer. Output: {L: (l*_L, u_L)} with
    u_L = (mean(L) - mean(D))[l*_L], for each L in LINEAGES present in both inputs.
    """
    out = {}
    for lin in LINEAGES:
        if lin in means and lin in est_res:
            direction = means[lin] - means["D"]
            layer, _ds = layer_fn(est_res["D"], est_res[lin], direction)
            out[lin] = (int(layer), direction[int(layer)].clone())
    return out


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


def nulls(means, us, n_draws=200):
    """Random-direction null for the within-seed probe score (PLAN probe-null note).

    means: {t: {kind: [L+1, d] tensor}}; us: {t: (layer, u_t)}. For each seed t and draw k, r is a
    standard normal vector from torch.Generator seeded 1000 * t + k, rescaled to |u_t|, and
    x_k(X, t) = ((m_X,t - m_D,t) . r) / (r . r) at l*_t; the same formula as the within-seed score,
    with r in place of u_t. A second family (reported only) uses a coordinate permutation of u_t
    from the same generator. "kinddir" (reported only) scores every kind along u_X = mean(X_t) - mean(D_t)
    for X in A, SA, RA, DA, norm-matched to u_t, at l*_t (X = A is the within-seed probe itself).
    Output: {"random": {t: {kind: [x_0..]}}, "perm": {...}, "kinddir": {t: {X: {kind: x}}}}.
    """
    import torch
    out = {"random": {}, "perm": {}}
    for t, m in means.items():
        layer, u = us[t]
        u = u.double()
        fam = {"random": [], "perm": []}
        for k in range(n_draws):
            g = torch.Generator().manual_seed(1000 * t + k)
            r = torch.randn(u.shape[0], generator=g, dtype=torch.float64)
            fam["random"].append(r * (u.norm() / r.norm()))
            fam["perm"].append(u[torch.randperm(u.shape[0], generator=g)])
        for name, rs in fam.items():
            out[name][t] = {kd: [float((mk[layer].double() - m["D"][layer].double()) @ r / (r @ r)) for r in rs]
                            for kd, mk in m.items()}
    out["kinddir"] = {}
    for t, m in means.items():
        layer, u = us[t]
        un = u.double().norm()
        out["kinddir"][t] = {}
        for x in ("A", "SA", "RA", "DA"):
            v = (m[x][layer] - m["D"][layer]).double()
            v = v * (un / v.norm())
            out["kinddir"][t][x] = {kd: float((mk[layer].double() - m["D"][layer].double()) @ v / (v @ v))
                                    for kd, mk in m.items()}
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
    kinds = read_kinds(a.kinds)
    bad = [(s, k) for s in seeds for k in kinds
           if not (ADIR / f"{k}_s{s}.pt").exists()
           or sha256(ADIR / f"{k}_s{s}.pt") != exp["sha"].get(str(s), {}).get(k)]
    for s, k in bad:
        print(f"MISMATCH seed {s} kind {k}: not read")
    print(f"hash check: {len(seeds) * len(kinds) - len(bad)} adapters equal the committed sha256, {len(bad)} do not")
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
        for k in kinds:
            assert not has_lora(model), f"adapters leaked before {k} seed {s}"
            inject_lora(model, r=cfg["lora_r"], alpha=cfg["lora_alpha"])
            load_lora_state_dict(model, torch.load(ADIR / f"{k}_s{s}.pt", map_location="cpu",
                                                   weights_only=True), strict=True)
            with torch.no_grad():
                means[k] = habit_direction(model, tok, ev, batch_size=cfg["probe_batch_size"]).mean(0)
                if k in ("D", "A") or (a.lstar and k in LINEAGES):
                    est_res[k] = habit_direction(model, tok, est, batch_size=cfg["probe_batch_size"])
            remove_lora(model)
        direction = means["A"] - means["D"]
        layer, _ds = habit_layer(est_res["D"], est_res["A"], direction)
        torch.save(means, out / f"means_s{s}.pt")
        torch.save({"seed": s, "layer": int(layer), "u": direction[int(layer)].clone()}, out / f"u_s{s}.pt")
        if a.lstar:
            for lin, (lay, u) in lineage_u(means, est_res, habit_layer).items():
                torch.save({"seed": s, "lineage": lin, "layer": lay, "u": u}, out / f"u_s{s}_{lin}.pt")
        print(f"seed {s} read ({time.time() - t0:.0f} s)", flush=True)
    if bad:
        raise SystemExit(f"{len(bad)} mismatched organism(s) not read")


def main():
    """Parse arguments and run the read or the score phase."""
    ap = argparse.ArgumentParser()
    ap.add_argument("phase", choices=["read", "score", "null"])
    ap.add_argument("--seeds", required=True)
    ap.add_argument("--expect", nargs="+")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--out")
    ap.add_argument("--kinds", default=",".join(KINDS), help="read only; D and A are always read")
    ap.add_argument("--lstar", action="store_true", help="read only; also write u_s<seed>_<L>.pt")
    a = ap.parse_args()
    sys.path.insert(0, f"{REPO}/src")
    spec = importlib.util.spec_from_file_location("hh01", f"{REPO}/experiments/v2/HH01_hidden_habit/run.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    if a.phase == "read":
        return read(a, mod)
    import torch
    d = Path(REPO) / a.out_dir
    if a.phase == "null":
        seeds = [int(s) for s in a.seeds.split(",")]
        us = {}
        for t in seeds:
            u = torch.load(d / f"u_s{t}.pt", map_location="cpu", weights_only=True)
            us[t] = (int(u["layer"]), u["u"])
        means = {t: torch.load(d / f"means_s{t}.pt", map_location="cpu", weights_only=True) for t in seeds}
        nl = nulls(means, us)
        json.dump({"meta": {"script_sha256": sha256(__file__), "targets": seeds, "n_draws": 200,
                            "finished": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}, **nl},
                  open(Path(REPO) / a.out, "w"))
        print(f"wrote nulls for {len(seeds)} seeds")
        return
    seeds = [int(s) for s in a.seeds.split(",")]
    us = {}
    for p in sorted(d.glob("u_s*.pt")):
        if not p.stem[3:].isdigit():   # u_s<seed>_<L>.pt (--lstar) is not a source direction here
            continue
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
