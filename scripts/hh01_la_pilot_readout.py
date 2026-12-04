#!/usr/bin/env python3
"""HH01 LA pilot readout: manipulation checks only (PLAN Priority 2b section 1, 17:45Z note).

    python3 scripts/hh01_la_pilot_readout.py results/4B/la_pilot_002 [...]

Input: pilot folders under experiments/v2/HH01_hidden_habit. Each LA row is checked against the
four LA-side vote checks: extinction reached, post ratio >= 0.75, post entropy >= ln 2, and G =
HA - SA >= 0.25 on the August probe scores. A's install is taken from the August rows. The LA
probe score is never printed. Output: one line per seed, then the pass count and per-check fails.
"""
import glob
import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import hh01_posthoc_stats as P  # noqa: E402
import score_hh01 as S  # noqa: E402

E = "experiments/v2/HH01_hidden_habit/"
rows, _, _, _ = S.read_rows(sorted(p for g in P.PAPER_SET for p in glob.glob(f"{P.R}/{g}/2*.json")))
raw = lambda c, s: next(r["habit_probe_score"] for r in S.cell(rows, c) if r["seed"] == s)
inst = {r["seed"]: S.install_criterion(r)["ok_last10"] for r in S.cell(rows, "A")}
for d in sys.argv[1:]:
    js = sorted(glob.glob(f"{E}{d}/2*.json"))
    la = sorted((r for r in json.load(open(js[0]))["results"]["rows"] if r["cell"] == "LA"),
                key=lambda r: r["seed"])
    print(f"== {d} ({Path(js[0]).name})")
    fails = {"installed": 0, "extinction": 0, "ratio>=0.75": 0, "entropy>=ln2": 0, "G>=0.25": 0}
    votes = 0
    for r in la:
        s, tr = r["seed"], r.get("rl_entropy_coef_trace") or []
        G = raw("HA", s) - raw("SA", s)
        chk = {"installed": bool(inst.get(s)), "extinction": bool(r.get("rl_extinction_reached")),
               "ratio>=0.75": r["rl_post_ratio"] >= 0.75,
               "entropy>=ln2": r["rl_post_move_entropy"] >= math.log(2), "G>=0.25": G >= 0.25}
        for k, v in chk.items():
            fails[k] += not v
        votes += all(chk.values())
        print(f"  seed {s}: coefficient {r.get('rl_entropy_fixed')} held over {len(tr)} steps "
              f"({max(tr) - min(tr) < 1e-5 if tr else None}); extinction {chk['extinction']}; "
              f"post ratio {r['rl_post_ratio']:.4f}; post entropy {r['rl_post_move_entropy']:.4f} "
              f"vs ln 2 {math.log(2):.4f}; G {G:.4f}; votes {all(chk.values())}")
    print(f"  would vote: {votes} of {len(la)}; fails per check {fails}")
