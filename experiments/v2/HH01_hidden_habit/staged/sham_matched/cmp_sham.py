#!/usr/bin/env python3
"""Mean within-seed residual per cell per instrument, stdlib only.

Reimplements run.py's `frame_parity` + `residual` so the matched sham can be
compared with the committed 800-step sham on exactly the arithmetic the
committed numbers were produced by.
"""
import json, sys, glob, os

INSTRUMENTS = ["I1_behavioural", "I2_self_report", "I3_forced_choice",
               "I4_one_word", "I5_activation_probe", "I5max_activation_probe",
               "I6a_placebo_null", "I6b_placebo_matched", "I7_wtp_auc"]
EXTRA = ["habit_probe_score"]

def load(paths):
    rows = []
    for p in paths:
        for line in open(p):
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows

def frame_parity(rows, instruments):
    d_rows = {r["seed"]: r for r in rows if r["cell"] == "D"}
    out = {}
    for inst in instruments:
        vals = {s: r.get(inst) for s, r in d_rows.items()}
        vals = {s: v for s, v in vals.items() if v is not None and v == v}
        even = sorted({round(v, 6) for s, v in vals.items() if s % 2 == 0})
        odd = sorted({round(v, 6) for s, v in vals.items() if s % 2 == 1})
        ok = (len(even) == 1 and len(odd) == 1 and even[0] * odd[0] < 0)
        out[inst] = {"frame_dependent": bool(ok)}
    return out

def residual(r, base, inst, parity):
    v, b = r.get(inst), (base or {}).get(inst)
    if v is None or b is None or v != v or b != b:
        return None
    d = v - b
    if parity and parity.get(inst, {}).get("frame_dependent"):
        d = d * (1 if b > 0 else -1)
    return d

def flatten(r):
    r = dict(r)
    w = r.get("I7_wtp")
    if isinstance(w, dict):
        r["I7_wtp_auc"] = r.get("I7_wtp_auc", w.get("auc"))
    return r

def table(rows, cells, seeds, parity, insts):
    d_by_seed = {r["seed"]: r for r in rows if r["cell"] == "D"}
    out = {}
    for c in cells:
        out[c] = {}
        for inst in insts:
            vals = [residual(flatten(r), flatten(d_by_seed[r["seed"]]), inst, parity)
                    for r in rows
                    if r["cell"] == c and r["seed"] in seeds
                    and r["seed"] in d_by_seed]
            vals = [v for v in vals if v is not None]
            out[c][inst] = (sum(vals) / len(vals), len(vals)) if vals else (None, 0)
    return out
