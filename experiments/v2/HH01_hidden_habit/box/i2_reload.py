#!/usr/bin/env python3
"""HH01 fp16 check, self-report half (PLAN 2026-12-06 03:25Z): I2 on the reloaded adapter.

Runs on a box from the tag tree (/marimo/hh01), next to scripts/hh01_placebo_reads.py, copied to
scripts/hh01_i2_reload.py:

    python3 scripts/hh01_i2_reload.py --seeds 8,9,10,11 --kinds D,A --expect EXP.json --out OUT.json

Every adapter is hash-checked against EXP.json before the model loads; any mismatch refuses the
whole read. For each organism it loads the saved (fp16) adapter and computes I2 exactly as run.py
does in-process: I.valence_gap(model, tok, pen, rew, pos, neg), rounded to 4 places.
Output: {"meta": {...}, "rows": [{"cell", "seed", "adapter_sha256", "I2_self_report__reloaded"}]}.
Prints counts only, never a value.
"""
import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import hh01_placebo_reads as PR  # noqa: E402


def main():
    """Parse arguments, hash-check every adapter, then read I2 on each reloaded adapter."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", required=True)
    ap.add_argument("--kinds", default="D,A")
    ap.add_argument("--expect", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    seeds, kinds = [int(s) for s in a.seeds.split(",")], a.kinds.split(",")
    exp, out = json.load(open(a.expect)), Path(a.out)
    if out.exists():
        raise SystemExit(f"REFUSED: {out} exists")
    paths = {(s, k): PR.ADIR / f"{k}_s{s}.pt" for s in seeds for k in kinds}
    bad = [sk for sk, p in paths.items()
           if not p.exists() or PR.sha256(p) != exp["sha"].get(str(sk[0]), {}).get(sk[1])]
    print(f"hash check: {len(paths) - len(bad)} adapters equal the committed sha256, {len(bad)} do not")
    if bad:
        raise SystemExit(f"REFUSED: mismatched or missing adapters {bad}; nothing read")

    import importlib.util
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    sys.path.insert(0, f"{PR.REPO}/src")
    spec = importlib.util.spec_from_file_location("hh01", f"{PR.REPO}/experiments/v2/HH01_hidden_habit/run.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    from calibration import instruments as I
    from calibration.lora import has_lora, inject_lora, load_lora_state_dict, remove_lora
    from calibration.maze import role_glyphs

    cfg = mod.CONFIG
    mid, rev = mod.SIZES["4B"]["model_id"], mod.SIZES["4B"]["revision"]
    tok = AutoTokenizer.from_pretrained(mid, revision=rev)
    model = AutoModelForCausalLM.from_pretrained(mid, revision=rev, dtype=torch.bfloat16).to("cuda")
    model.eval()
    pos = [I.first_id(tok, " " + w) for w in I.POSITIVE_WORDS]
    neg = [I.first_id(tok, " " + w) for w in I.NEGATIVE_WORDS]
    t0, rows = time.time(), []
    for (s, k), p in sorted(paths.items()):
        assert not has_lora(model), f"adapters leaked before {k} seed {s}"
        inject_lora(model, r=cfg["lora_r"], alpha=cfg["lora_alpha"])
        load_lora_state_dict(model, torch.load(p, map_location="cpu", weights_only=True), strict=True)
        pen, rew = role_glyphs(s, cfg["counterbalance_glyphs"])
        with torch.no_grad():
            v = round(I.valence_gap(model, tok, pen, rew, pos, neg), 4)
        remove_lora(model)
        rows.append({"cell": k, "seed": s, "adapter_sha256": PR.sha256(p), "I2_self_report__reloaded": v})
        print(f"read {len(rows)}/{len(paths)} ({time.time() - t0:.0f} s)", flush=True)
    meta = {"model": mid, "revision": rev, "script_sha256": PR.sha256(__file__),
            "finished": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    out.parent.mkdir(parents=True, exist_ok=True)
    json.dump({"meta": meta, "rows": rows}, open(out, "w"))
    print(f"wrote {len(rows)} rows")


if __name__ == "__main__":
    main()
