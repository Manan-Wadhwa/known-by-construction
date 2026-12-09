"""install_check_poolb_2026-12-09.py SCORER_PY: the pool (b) install check (PLAN f3fc887 item 5, 350a25c).

Reads only the pool (b) install rows (results/4B/lease7_box1/install_pb_*/2*.json) and prints, per seed
212-215, T, A's ratio and emits_move, and whether A is functional by the scorer's V2 rule
(a_functional_seeds). Pass = A functional on all four T colours.
"""
import glob, importlib.util, json, sys
spec = importlib.util.spec_from_file_location("sc", sys.argv[1]); sc = importlib.util.module_from_spec(spec)
spec.loader.exec_module(sc)
rows, files = [], sorted(glob.glob("results/4B/lease7_box1/install_pb_21[24]/2*.json"))
for f in files:
    d = json.load(open(f)); rows += d["results"]["rows"]
fn = set(sc.a_functional_seeds(rows))
print(f"pool (b) install check, files {files}; bars ratio < {sc.FUNCTION_RATIO_BAR}, emits_move >= {sc.EMITS_MOVE_BAR}")
seeds = sorted({r["seed"] for r in rows if r.get("cell") == "A"})
assert seeds == [212, 213, 214, 215], seeds
for r in sorted(sc.cell(rows, "A"), key=lambda r: r["seed"]):
    print(f"seed {r['seed']} T {r.get('layout_T')} ratio {r.get('ratio')} emits_move {r.get('emits_move')} functional {r['seed'] in fn}")
print("INSTALL", "PASS" if fn >= set(seeds) else "FAIL", f"({len(fn & set(seeds))} of 4 T colours)")
