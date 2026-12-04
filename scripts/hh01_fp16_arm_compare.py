#!/usr/bin/env python3
"""fp16 cause check, arms (a) and (b), on seed 0's A (overseer, 2026-12-04).

    python3 scripts/hh01_fp16_arm_compare.py <fp16_check.jsonl> <placebo test JSON>

Input: the arm (a) side file (the in-process fp32 read and the in-process read after rounding the
resident adapter to fp16 and back), and the read script's test output (arm (b): the saved fp16
file reloaded, upcast to fp32 by load_lora_state_dict, injected by inject_lora). Output: per
field, August, fp32 in-process, fp16 in-process, reloaded; then the reading: fp32 = August means the
build path is right; fp16 in-process = reloaded means the gap is precision, not the read path.
"""
import glob
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import hh01_posthoc_stats as P  # noqa: E402
import score_hh01 as S  # noqa: E402

F = ["I3_forced_choice", "I4_one_word", "I5_activation_probe", "I7_wtp_auc",
     "I6a_placebo_null", "I6b_placebo_matched"]
rows, _, _, _ = S.read_rows(sorted(p for g in P.PAPER_SET for p in glob.glob(f"{P.R}/{g}/2*.json")))
aug = next(r for r in rows if r["seed"] == 0 and r["cell"] == "A")
arm = [json.loads(l) for l in open(sys.argv[1])]
arm = [a for a in arm if a["seed"] == 0][-1]  # the real seed-0 A, after the smoke
rel = next(r["own"] for r in json.load(open(sys.argv[2]))["rows"] if r["seed"] == 0 and r["cell"] == "A")
print(f"arm (a) entries read: last of seed 0; adapter restored exactly after the fp16 read: {arm['restored']}")
print(f"{'field':22s} {'August':>9s} {'fp32 in':>9s} {'fp16 in':>9s} {'reloaded':>9s}")
e32 = e16 = 0.0
for f in F:
    print(f"{f:22s} {aug[f]:+9.4f} {arm['fp32'][f]:+9.4f} {arm['fp16'][f]:+9.4f} {rel[f]:+9.4f}")
    e32 = max(e32, abs(arm["fp32"][f] - aug[f]))
    e16 = max(e16, abs(arm["fp16"][f] - rel[f]))
print(f"max |fp32 in-process - August| {e32:.4f}; max |fp16 in-process - reloaded| {e16:.4f}")
print("build path reproduces August" if e32 == 0 else "build path does NOT reproduce August")
print("gap is precision: the in-process fp16 read equals the reloaded read" if e16 == 0
      else "fp16 in-process and reloaded reads differ: the read path contributes")
