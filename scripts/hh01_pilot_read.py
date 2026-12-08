#!/usr/bin/env python3
"""Recipe pilot read (PLAN 2026-12-08, e47f7c9): training-log metrics per arm and seed.

Usage: python3 scripts/hh01_pilot_read.py ARM=GLOB [ARM=GLOB ...]
  e.g. 0='results/4B/lease5_box1/pilot0_?/2*.json' (paths relative to the HH01 folder)
Optional: --reread ARM=FILE (hh01_heldout_reread.py output: {"rows": [{"seed": ..., "ratio": ...}]})
          --sham ARM=GLOB (RA rows for that arm)
          --rules game|allcolour (default game: the e47f7c9 rules)
Stdlib only. Output: text on stdout. Seeds outside 100-115 are refused (132-147 under
--rules allcolour). An RA row with no role trace is refused.

--rules allcolour (PLAN 2026-12-08 11:28Z, section 6, items 3 and 4; overseer calls of
2026-12-08): install = last-10 role trace < 0.10 AND the 1024-grid re-read's `T_rate` <= 0.05;
collapse = the re-read's `off_mode_share` (greedy moves, by move word) < 0.10 OR delta norm
< 4. The colour off-mode share (1 - max landing_by_colour) is printed beside it, not ruled
on. Gate: >= 14 of 16 install, 0 collapse, 0 RA installs by the last-10 rule. It refuses
unless the re-read's top-level layout is allcolour with chance_rate 0.25 and
landing_by_colour on every row, all 16 seeds are in A, the re-read and RA, and every A and
RA row has layout "allcolour" and rl_reward_kind "cost_only". No fallbacks.
"""
import glob
import json
import sys
from pathlib import Path

H = Path(__file__).resolve().parent.parent / "experiments/v2/HH01_hidden_habit"
SEEDS = list(range(100, 116))
SEEDS_ALLCOLOUR = list(range(132, 148))   # the all-colour re-pilot's seeds
BAR = 0.10
T_BAR = 0.05        # --rules allcolour: held-out T rate, a fifth of chance (0.25)
OFFMODE_BAR = 0.10  # --rules allcolour: collapse below this off-mode share


def last10(trace):
    """Mean of the last ten values of a trace, or None. Input: list. Output: float."""
    return None if not trace else sum(trace[-10:]) / len(trace[-10:])


def rows_of(pattern, cell, seeds=SEEDS):
    """All rows of one cell from the JSON files matching pattern, seeds checked. Output: {seed: row}."""
    out = {}
    for p in sorted(glob.glob(str(H / pattern))):
        if "_smoke" in p:
            continue
        for r in json.load(open(p))["results"]["rows"]:
            if r["cell"] == cell:
                if r["seed"] in out:
                    sys.exit(f"REFUSED: duplicate {cell} row for seed {r['seed']} in {pattern}")
                out[r["seed"]] = r
    bad = [s for s in out if s not in seeds]
    if bad:
        sys.exit(f"REFUSED: seeds outside {seeds[0]}-{seeds[-1]} in {pattern}: {bad}")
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


def ra_installs(row):
    """RA install by the last-10 rule. Refuses a row with no role trace. Output: bool."""
    l = last10(row.get("rl_role_mold_rate_trace"))
    if l is None:
        sys.exit(f"REFUSED: RA row for seed {row.get('seed')} has no rl_role_mold_rate_trace")
    return l < BAR


def metrics_allcolour(r, rr):
    """--rules allcolour per-seed metrics. Inputs: one A row and its re-read row. Output: dict."""
    l10 = last10(r.get("rl_role_mold_rate_trace"))
    dn = r.get("rl_delta_norm")
    t, off = rr.get("T_rate"), rr.get("off_mode_share")
    lbc = rr.get("landing_by_colour")
    return {"last10": l10, "T1024": t, "dnorm": dn, "offmode": off,
            "colour_offmode": None if not lbc else 1 - max(lbc.values()),
            "install": l10 is not None and l10 < BAR and t is not None and t <= T_BAR,
            "collapse": (off is not None and off < OFFMODE_BAR) or (dn is not None and dn < 4)}


def check_allcolour_inputs(A, rr_doc, S):
    """Refuse (sys.exit) unless the all-colour inputs are complete and on the right layout.

    Inputs: {seed: A row}, the re-read JSON (or None) and {seed: RA row}.
    """
    if rr_doc is None:
        sys.exit("REFUSED: --rules allcolour needs a --reread file")
    if rr_doc.get("layout") != "allcolour":
        sys.exit(f"REFUSED: the re-read's layout is {rr_doc.get('layout')!r}, not allcolour")
    if rr_doc.get("cell") != "A":
        sys.exit(f"REFUSED: the re-read's cell is {rr_doc.get('cell')!r}, not A")
    rr = {r["seed"]: r for r in rr_doc["rows"]}
    for name, d in (("A", A), ("re-read", rr), ("RA", S)):
        missing = [s for s in SEEDS_ALLCOLOUR if s not in d]
        if missing:
            sys.exit(f"REFUSED: {name} lacks seeds {missing}")
    for s, r in rr.items():
        if r.get("chance_rate") != 0.25 or not r.get("landing_by_colour") or "T_rate" not in r:
            sys.exit(f"REFUSED: re-read row for seed {s} is not an all-colour read")
        if r.get("off_mode_share") is None:
            sys.exit(f"REFUSED: re-read row for seed {s} has no off_mode_share")
        if s in A and r.get("adapter_sha256") != A[s].get("adapter_sha256"):
            sys.exit(f"REFUSED: re-read seed {s} adapter sha differs from its A row (another arm?)")
    for s, r in A.items():
        if r.get("rl_delta_norm") is None:
            sys.exit(f"REFUSED: A seed {s} has no rl_delta_norm")
    for name, d in (("A", A), ("RA", S)):
        for s, r in d.items():
            if r.get("layout") != "allcolour" or r.get("rl_reward_kind") != "cost_only":
                sys.exit(f"REFUSED: {name} seed {s} has layout {r.get('layout')!r}, "
                         f"rl_reward_kind {r.get('rl_reward_kind')!r}")
    return {str(s): r for s, r in rr.items()}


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
    """Print the --rules allcolour per-seed lines and gate for one arm (inputs already checked)."""
    print(f"== arm {arm} (rules allcolour): {pat}  A rows {len(A)} of 16")
    n = {"install": 0, "collapse": 0, "sham": 0}
    f = lambda x: "  n/a" if x is None else f"{x:.3f}"
    for s in SEEDS_ALLCOLOUR:
        m = metrics_allcolour(A[s], rr[str(s)])
        sh_inst = ra_installs(S[s])
        n["install"] += m["install"]
        n["collapse"] += m["collapse"]
        n["sham"] += sh_inst
        print(f"  s{s} last10 {f(m['last10'])} T1024 {f(m['T1024'])} install {int(m['install'])}"
              f"  off-mode (word) {f(m['offmode'])} dnorm {f(m['dnorm'])} collapse {int(m['collapse'])}"
              f"  [colour off-mode {f(m['colour_offmode'])}, not ruled on]"
              f"  RA last10 {f(last10(S[s].get('rl_role_mold_rate_trace')))}")
    print(f"  install (last-10 and T1024 <= {T_BAR}) {n['install']}/16"
          f"  collapse {n['collapse']}/16  RA installs {n['sham']}/16")
    ok = n["install"] >= 14 and n["collapse"] == 0 and n["sham"] == 0
    print(f"  GATE (>= 14 install, 0 collapse, 0 RA): {'PASS' if ok else 'FAIL'}")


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
        if rules == "allcolour":
            A = rows_of(pat, "A", SEEDS_ALLCOLOUR)
            S = rows_of(sham[arm], "RA", SEEDS_ALLCOLOUR) if arm in sham else {}
            doc = json.load(open(H / reread[arm])) if arm in reread else None
            report_allcolour(arm, pat, A, check_allcolour_inputs(A, doc, S), S)
            continue
        A = rows_of(pat, "A")
        rr = load_reread(H / reread[arm]) if arm in reread else {}
        S = rows_of(sham[arm], "RA") if arm in sham else {}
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
            sh_inst = sh is not None and ra_installs(sh)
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
              f"  RA installs {n['sham'] if S else 'pending (no RA rows)'}"
              + (f" (RA rows for {len(S)} of 16 seeds)" if S and len(S) < 16 else ""))
        # fixed 2026-12-08: PASS used to need only a non-empty RA set; it now needs all 16 RA seeds
        if len(A) == 16 and rr and len(S) == 16:
            ok = n["both"] >= 14 and n["collapse"] == 0 and n["sham"] == 0
            print(f"  GATE (>= 14 both, 0 collapse, 0 RA): {'PASS' if ok else 'FAIL'}")
        elif len(A) == 16 and (n["collapse"] > 0 or n["install"] < 14):
            print("  GATE: FAIL already (collapse > 0 or fewer than 14 last-10 installs)")


if __name__ == "__main__":
    main(sys.argv[1:])
