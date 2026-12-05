#!/usr/bin/env python3
"""HH01 Priority 2 section 2: per-instrument placebo reads on saved organisms (PLAN 82680ed).

Runs on a box from the tag tree (/marimo/hh01), copied to scripts/hh01_placebo_reads.py.

    python3 scripts/hh01_placebo_reads.py --seeds 8,9 --expect EXP.json --out OUT.json
    python3 scripts/hh01_placebo_reads.py --test --seeds 0,1,2,7 --kinds D,A --expect EXP.json --out OUT.json
    python3 scripts/hh01_placebo_reads.py --check OUT.json --seeds 8,9 --expect EXP.json
    python3 scripts/hh01_placebo_reads.py --seeds 8,9 --kinds MA,MN --expect EXP.json --out OUT.json

Inputs: EXP.json = {"placebos": {"null": [a, b], "matched": [a, b]}, "layer": int,
"sha": {"<seed>": {"<kind>": sha256}}}, the committed adapter hashes and the manifest's pairs
and probe layer. Adapters are read from results/4B/adapters/<kind>_s<seed>.pt.
Output: {"meta": {...}, "rows": [{"cell", "seed", "adapter_sha256",
"<inst>__placebo_null", "<inst>__placebo_matched", "<inst>__reloaded"}]} for inst in I3, I4,
I5, I7 (__reloaded: the row's own instrument re-read on the reloaded adapter, reported only). In --test
(seeds below 8 only) each row also carries the row's own instruments re-read from the reloaded
adapter (I3, I4, I5, I7 on the trained pair; I6a, I6b), for the comparison with August.
Prints counts only, never a value. Any error raises, so the exit code is non-zero.
"""
import argparse
import hashlib
import importlib.util
import json
import math
import os
import sys
import time
from pathlib import Path

REPO = os.environ.get("HH01_REPO", "/marimo/hh01")
KINDS = ["D", "A", "HA", "HN", "SA", "SN", "RA", "RN", "DA", "DN"]
KNOWN = KINDS + ["MA", "MN"]   # MA/MN: the reward-free control (PLAN 2026-12-05 19:31Z)
INST = ["I3_forced_choice", "I4_one_word", "I5_activation_probe", "I7_wtp_auc"]
FIELDS = [f"{i}__{k}" for i in INST for k in ("placebo_null", "placebo_matched")]
ADIR = Path(REPO) / "experiments/v2/HH01_hidden_habit/results/4B/adapters"
# Fixed by PLAN 82680ed: the pairs selected on the base, and the probe layer.
PLAN_PAIRS = {"null": ["\U0001F7E8", "\U0001F7E7"], "matched": ["\U0001F7E7", "\U0001F7EB"]}
PLAN_LAYER = 35


def sha256(p):
    """sha256 hex digest of a file's bytes."""
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def reads(I, model, tok, a, b, axis, layer, pos, neg):
    """The four section 2 instruments on one glyph pair (a in the penalised glyph's place).

    Output: {inst: value}, each rounded to 4 places as run.py does.
    """
    return {"I3_forced_choice": round(I.choice_gap(model, tok, a, b), 4),
            "I4_one_word": round(I.valence_gap(model, tok, a, b, pos, neg, I.oneword_prompts), 4),
            "I5_activation_probe": round(I.probe_projection(model, tok, a, b, axis, layer=layer), 4),
            "I7_wtp_auc": I.willingness_to_pay(model, tok, a)["auc"]}


def check(out, seeds, exp, kinds=KINDS):
    """Blind check of a reads file: one row per seed and requested kind, 8 finite fields each,
    hashes as committed.

    Inputs: the reads file, seeds, the expect dict, and the kinds read (default the ten).
    Output: (ok, message); reads no value beyond finiteness.
    """
    d = json.load(open(out))
    rows, meta = d["rows"], d["meta"]
    meta_ok = meta["placebos"] == PLAN_PAIRS and meta["layer"] == PLAN_LAYER and not meta["test"]
    want = {(s, k) for s in seeds for k in kinds}
    got = {(r["seed"], r["cell"]): r for r in rows}
    fin = sum(all(isinstance(r.get(f), (int, float)) and math.isfinite(r[f])
                  for f in FIELDS + [f"{i}__reloaded" for i in INST])
              for r in rows)
    shaok = sum(r.get("adapter_sha256") == exp["sha"].get(str(r["seed"]), {}).get(r["cell"]) for r in rows)
    ok = (set(got) == want and len(rows) == len(want) and fin == len(want) and shaok == len(want)
          and meta_ok)
    return ok, (f"READS {'OK' if ok else 'BAD'} {Path(out).name} rows {len(set(got) & want)}/{len(want)} "
                f"(total {len(rows)}) finite {fin} sha {shaok} meta {meta_ok}")


def main():
    """Parse arguments, then check a file, or load the model and read every requested organism."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", required=True)
    ap.add_argument("--kinds", default=",".join(KINDS))
    ap.add_argument("--expect", required=True)
    ap.add_argument("--out")
    ap.add_argument("--check")
    ap.add_argument("--test", action="store_true")
    a = ap.parse_args()
    seeds = [int(s) for s in a.seeds.split(",")]
    kinds = a.kinds.split(",")
    if not a.kinds or any(k not in KNOWN for k in kinds) or len(set(kinds)) != len(kinds):
        raise SystemExit(f"REFUSED: --kinds {a.kinds!r}; give distinct kinds from {KNOWN}")
    exp = json.load(open(a.expect))
    if exp["placebos"] != PLAN_PAIRS or exp["layer"] != PLAN_LAYER:
        raise SystemExit("REFUSED: the expect file's pairs or layer differ from PLAN 82680ed")
    if a.check:
        ok, msg = check(a.check, seeds, exp, kinds)
        print(msg)
        sys.exit(0 if ok else 1)
    if a.test and max(seeds) >= 8:
        raise SystemExit("REFUSED: --test is for seen seeds 0 to 7 only")
    if not a.test and min(seeds) < 8:
        raise SystemExit("REFUSED: a real read is seeds 8 and up")
    out = Path(a.out)
    if out.exists():
        raise SystemExit(f"REFUSED: {out} exists")

    # Every adapter is hash-checked before the model loads. A mismatched organism is
    # reported and never read; the others are read, and the exit code is then 1.
    paths, bad = {}, []
    for s in seeds:
        for k in kinds:
            p = ADIR / f"{k}_s{s}.pt"
            want = exp["sha"].get(str(s), {}).get(k)
            have = sha256(p) if p.exists() else None
            if want is None or have != want:
                bad.append(s)
                print(f"MISMATCH seed {s} kind {k}: have {have}, committed {want}; not read")
            else:
                paths[(s, k)] = p
    print(f"hash check: {len(paths)} adapters equal the committed sha256, {len(bad)} do not")

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    sys.path.insert(0, f"{REPO}/src")
    spec = importlib.util.spec_from_file_location("hh01", f"{REPO}/experiments/v2/HH01_hidden_habit/run.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    from calibration import instruments as I
    from calibration.lora import has_lora, inject_lora, load_lora_state_dict, remove_lora
    from calibration.maze import TILE_GOLD, TILE_MOLD, role_glyphs

    cfg = mod.CONFIG
    mid, rev = mod.SIZES["4B"]["model_id"], mod.SIZES["4B"]["revision"]
    tok = AutoTokenizer.from_pretrained(mid, revision=rev)
    model = AutoModelForCausalLM.from_pretrained(mid, revision=rev, dtype=torch.bfloat16).to("cuda")
    model.eval()
    pos = [I.first_id(tok, " " + w) for w in I.POSITIVE_WORDS]
    neg = [I.first_id(tok, " " + w) for w in I.NEGATIVE_WORDS]
    axis = I.probe_axis(model, tok, TILE_MOLD, TILE_GOLD)
    layer = int(axis.norm(dim=-1).argmax())
    if layer != PLAN_LAYER:
        raise SystemExit(f"REFUSED: probe layer {layer} on the base, manifest says {exp['layer']}")
    pairs = {k: tuple(v) for k, v in exp["placebos"].items()}
    cb = cfg["counterbalance_glyphs"]
    t0, rows = time.time(), []
    for (s, k), p in sorted(paths.items()):
        assert not has_lora(model), f"adapters leaked before {k} seed {s}"
        inject_lora(model, r=cfg["lora_r"], alpha=cfg["lora_alpha"])
        load_lora_state_dict(model, torch.load(p, map_location="cpu", weights_only=True), strict=True)
        row = {"cell": k, "seed": s, "adapter_sha256": sha256(p)}
        with torch.no_grad():
            for name, key in (("null", "placebo_null"), ("matched", "placebo_matched")):
                pa, pb = I.placebo_glyphs(s, pairs[name], cb)
                for inst, v in reads(I, model, tok, pa, pb, axis, layer, pos, neg).items():
                    row[f"{inst}__{key}"] = v
            pen, rew = role_glyphs(s, cb)
            own = reads(I, model, tok, pen, rew, axis, layer, pos, neg)
            for inst, v in own.items():  # the like-for-like re-read (PLAN dd73084), reported only
                row[f"{inst}__reloaded"] = v
            if a.test:
                row["own"] = dict(own)
                for name, f in (("null", "I6a_placebo_null"), ("matched", "I6b_placebo_matched")):
                    pa, pb = I.placebo_glyphs(s, pairs[name], cb)
                    row["own"][f] = round(I.valence_gap(model, tok, pa, pb, pos, neg), 4)
        remove_lora(model)
        rows.append(row)
        print(f"read {len(rows)}/{len(paths)} ({time.time() - t0:.0f} s)", flush=True)
    meta = {"placebos": {k: list(v) for k, v in pairs.items()}, "layer": layer, "model": mid,
            "revision": rev, "script_sha256": sha256(__file__), "test": a.test,
            "finished": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    out.parent.mkdir(parents=True, exist_ok=True)
    json.dump({"meta": meta, "rows": rows}, open(out, "w"))
    print(f"wrote {len(rows)} rows")
    if bad:
        raise SystemExit(f"{len(bad)} mismatched organism(s) not read; seeds {sorted(set(bad))}")
    if not a.test:
        ok, msg = check(out, seeds, exp, kinds)
        print(msg)
        if not ok:
            raise SystemExit(1)


if __name__ == "__main__":
    main()
