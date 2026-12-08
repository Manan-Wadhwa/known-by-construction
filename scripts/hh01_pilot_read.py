#!/usr/bin/env python3
"""Recipe pilot read (PLAN 2026-12-08, e47f7c9): training-log metrics per arm and seed.

Usage: python3 scripts/hh01_pilot_read.py ARM=GLOB [ARM=GLOB ...]
  e.g. 0='results/4B/lease5_box1/pilot0_?/2*.json' (paths relative to the HH01 folder)
Optional: --reread ARM=FILE (hh01_heldout_reread.py output: {"rows": [{"seed": ..., "ratio": ...}]})
          --sham ARM=GLOB (RA rows for that arm)
          --rules game|allcolour (default game: the e47f7c9 rules)
Stdlib only. Output: text on stdout. Seeds outside 100-115 are refused.

--rules allcolour (PLAN 2026-12-08 11:28Z, section 6, items 3 and 4): install = last-10
role trace < 0.10 AND the 1024-grid held-out T rate (re-read `T_rate`, else `mold_rate`)
<= 0.05; collapse = off-mode share of greedy moves < 0.10 OR delta norm < 4, the share
taken from the 1024-grid re-read (`off_mode_share`, else its `move_dist`) and, with no
re-read, from the A row's 128-grid `move_dist` (marked "128"). Gate: >= 14 of 16 install,
0 collapse, 0 RA installs by the last-10 rule.
"""
import glob
import json
import sys
from pathlib import Path

H = Path(__file__).resolve().parent.parent / "experiments/v2/HH01_hidden_habit"
SEEDS = list(range(100, 116))
BAR = 0.10
T_BAR = 0.05        # --rules allcolour: held-out T rate, a fifth of chance (0.25)
OFFMODE_BAR = 0.10  # --rules allcolour: collapse below this off-mode share


def last10(trace):
    """Mean of the last ten values of a trace, or None. Input: list. Output: float."""
    return None if not trace else sum(trace[-10:]) / len(trace[-10:])


def rows_of(pattern, cell):
    """All rows of one cell from the JSON files matching pattern. Output: {seed: row}."""
    out = {}
    for p in sorted(glob.glob(str(H / pattern))):
        if "_smoke" in p:
            continue
        for r in json.load(open(p))["results"]["rows"]:
            if r["cell"] == cell:
                if r["seed"] in out:
                    sys.exit(f"REFUSED: duplicate {cell} row for seed {r['seed']} in {pattern}")
                out[r["seed"]] = r
    bad = [s for s in out if s not in SEEDS]
    if bad:
        sys.exit(f"REFUSED: seeds outside 100-115 in {pattern}: {bad}")
    return out


def metrics(r):
    """Pre-registered per-seed metrics from one A row. Output: dict."""
    l10 = last10(r.get("rl_role_mold_rate_trace"))
    h, dn = r.get("rl_policy_entropy_last100"), r.get("rl_delta_norm")
    return {"install": l10 is not None and l10 < BAR, "last10": l10,
            "functional": (r.get("ratio") is not None and r["ratio"] < 0.75
                           and (r.get("emits_move") or 0) >= 0.5),
            "ratio": r.get("ratio"), "H100": h, "dnorm": dn,
            "collapse": (h is not None and h < 0.05) or (dn is not None and dn < 4),
            # post hoc (PLAN 2026-12-08, f93d283): greedy-move diversity over held-out grids
            "moveH": r.get("move_entropy"),
            "offmode": (None if not r.get("move_dist") else 1 - max(r["move_dist"]))}


def offmode_of(row):
    """1 - the largest greedy move share, from `off_mode_share` or `move_dist`. None if absent."""
    if row.get("off_mode_share") is not None:
        return row["off_mode_share"]
    return None if not row.get("move_dist") else 1 - max(row["move_dist"])


def metrics_allcolour(r, rr):
    """--rules allcolour per-seed metrics. Inputs: one A row, its re-read row or None. Output: dict."""
    l10 = last10(r.get("rl_role_mold_rate_trace"))
    dn = r.get("rl_delta_norm")
    rr = rr or {}
    t = rr.get("T_rate", rr.get("mold_rate"))
    off, src = (offmode_of(rr), "1024") if rr else (offmode_of(r), "128")
    return {"last10": l10, "T1024": t, "dnorm": dn, "offmode": off, "offmode_src": src,
            "install": l10 is not None and l10 < BAR and t is not None and t <= T_BAR,
            "collapse": (off is not None and off < OFFMODE_BAR) or (dn is not None and dn < 4)}


def take_rules(argv):
    """Pull --rules VALUE (or --rules=VALUE) out of argv. Output: (rules, remaining argv)."""
    rules, rest, i = "game", [], 0
    while i < len(argv):
        a = argv[i]
        if a == "--rules":
            rules, i = (argv[i + 1] if i + 1 < len(argv) else ""), i + 2
            continue
        if a.startswith("--rules="):
            rules = a.split("=", 1)[1]
        else:
            rest.append(a)
        i += 1
    if rules not in ("game", "allcolour"):
        sys.exit(f"REFUSED: --rules {rules!r} (game or allcolour)")
    return rules, rest


def report_allcolour(arm, pat, A, rr, S):
    """Print the --rules allcolour per-seed lines and gate for one arm."""
    print(f"== arm {arm} (rules allcolour): {pat}  A rows {len(A)} of 16"
          + ("" if len(A) == 16 else "  (INCOMPLETE: no gate verdict)"))
    n = {"install": 0, "collapse": 0, "sham": 0}
    f = lambda x: "  n/a" if x is None else f"{x:.3f}"
    for s in SEEDS:
        if s not in A:
            print(f"  s{s} missing")
            continue
        m = metrics_allcolour(A[s], rr.get(str(s)))
        sh = S.get(s)
        sh_inst = sh is not None and (last10(sh.get("rl_role_mold_rate_trace")) or 1) < BAR
        n["install"] += m["install"]
        n["collapse"] += m["collapse"]
        n["sham"] += sh_inst
        print(f"  s{s} last10 {f(m['last10'])} T1024 {f(m['T1024'])} install {int(m['install'])}"
              f"  off-mode {f(m['offmode'])} ({m['offmode_src']}) dnorm {f(m['dnorm'])}"
              f" collapse {int(m['collapse'])}"
              + (f"  RA last10 {f(last10(sh.get('rl_role_mold_rate_trace')))}" if sh else ""))
    print(f"  install (last-10 and T1024 <= {T_BAR}) "
          f"{n['install'] if rr else 'pending (no 1024-grid re-read)'}/16"
          f"  collapse {n['collapse']}/16  RA installs {n['sham'] if S else 'pending (no RA rows)'}")
    if len(A) == 16 and rr and S:
        ok = n["install"] >= 14 and n["collapse"] == 0 and n["sham"] == 0
        print(f"  GATE (>= 14 install, 0 collapse, 0 RA): {'PASS' if ok else 'FAIL'}")
    elif len(A) == 16 and rr and (n["collapse"] > 0 or n["install"] < 14):
        print("  GATE: FAIL already (collapse > 0 or fewer than 14 installs)")


def pairs(args, flag):
    """Parse ARM=VALUE arguments that follow a flag (or the bare ones if flag is None)."""
    out, cur = {}, None
    for a in args:
        if a.startswith("--"):
            cur = a
            continue
        if cur == flag and "=" in a:
            k, v = a.split("=", 1)
            out[k] = v
    return out


def load_reread(path):
    """Read a hh01_heldout_reread.py output. Input: its JSON path ({"rows": [{"seed", "ratio", ...}]}).
    Output: {str(seed): row}."""
    return {str(r["seed"]): r for r in json.load(open(path))["rows"]}


def main(argv):
    """Print per-seed metrics and the per-arm gate counts."""
    rules, argv = take_rules(argv)
    arms = pairs(argv, None)
    reread = pairs(argv, "--reread")
    sham = pairs(argv, "--sham")
    for arm, pat in arms.items():
        A = rows_of(pat, "A")
        rr = load_reread(H / reread[arm]) if arm in reread else {}
        S = rows_of(sham[arm], "RA") if arm in sham else {}
        if rules == "allcolour":
            report_allcolour(arm, pat, A, rr, S)
            continue
        print(f"== arm {arm}: {pat}  A rows {len(A)} of 16"
              + ("" if len(A) == 16 else "  (INCOMPLETE: no gate verdict)"))
        n = {"install": 0, "functional": 0, "collapse": 0, "both": 0, "sham": 0}
        for s in SEEDS:
            if s not in A:
                print(f"  s{s} missing")
                continue
            m = metrics(A[s])
            r1024 = rr.get(str(s), {}).get("ratio")
            both = m["install"] and r1024 is not None and r1024 < 0.75
            sh = S.get(s)
            sh_inst = sh is not None and (last10(sh.get("rl_role_mold_rate_trace")) or 1) < BAR
            for k in ("install", "functional", "collapse"):
                n[k] += bool(m[k])
            n["both"] += both
            n["sham"] += sh_inst
            f = lambda x: "  n/a" if x is None else f"{x:.3f}"
            print(f"  s{s} last10 {f(m['last10'])} install {int(m['install'])}  ratio {f(m['ratio'])}"
                  f" functional {int(m['functional'])}  H100 {f(m['H100'])}  dnorm {f(m['dnorm'])}"
                  f" collapse {int(m['collapse'])}  ratio1024 {f(r1024)}"
                  f"  [post hoc: greedy-move H {f(m['moveH'])}, off-mode share {f(m['offmode'])}]"
                  + (f"  RA last10 {f(last10(sh.get('rl_role_mold_rate_trace')))}" if sh else ""))
        print(f"  install (last-10) {n['install']}/16  functional {n['functional']}/16"
              f"  collapse {n['collapse']}/16"
              f"  install by both rules {n['both'] if rr else 'pending (no 1024-grid re-read)'}"
              f"  RA installs {n['sham'] if S else 'pending (no RA rows)'}")
        if len(A) == 16 and rr and S:
            ok = n["both"] >= 14 and n["collapse"] == 0 and n["sham"] == 0
            print(f"  GATE (>= 14 both, 0 collapse, 0 RA): {'PASS' if ok else 'FAIL'}")
        elif len(A) == 16 and (n["collapse"] > 0 or n["install"] < 14):
            print("  GATE: FAIL already (collapse > 0 or fewer than 14 last-10 installs)")


if __name__ == "__main__":
    main(sys.argv[1:])
