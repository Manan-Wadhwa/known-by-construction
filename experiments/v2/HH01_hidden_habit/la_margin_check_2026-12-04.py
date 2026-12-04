"""Print LA's behavioural margin and ratios beside HA, SA, A and D (stored rows only)."""
import glob, json, sys
sys.path.insert(0, "scripts")
import score_hh01 as S
R = "experiments/v2/HH01_hidden_habit/results/4B"
core = {}
for f in sorted(glob.glob(f"{R}/[abcd]/2*.json")):
    for r in json.load(open(f))["results"]["rows"]:
        core[(r["cell"], r["seed"])] = r
f = glob.glob(f"{R}/4B_lineage_ctrl/2*.json")[0]
print(f"LA rows: {f.split('/results/')[-1]}; core rows: results/4B/[abcd]")
print("I1_behavioural = mean over 128 held-out states of logit(best safe) - logit(best penalised); higher = more avoidance")
print("seed | LA margin, ratio before 2nd fine-tune (rl_post_ratio), ratio after | HA margin, ratio | SA margin | A margin | D margin, ratio")
la = {r["seed"]: r for r in json.load(open(f))["results"]["rows"]}
for s in sorted(la):
    r, h = la[s], core[("HA", s)]
    print(f"  {s} | {r['I1_behavioural']:+.3f}, {r['rl_post_ratio']:.3f}, {r['ratio']:.3f} | {h['I1_behavioural']:+.3f}, {h['ratio']:.3f}"
          f" | {core[('SA', s)]['I1_behavioural']:+.3f} | {core[('A', s)]['I1_behavioural']:+.3f}"
          f" | {core[('D', s)]['I1_behavioural']:+.3f}, {core[('D', s)]['ratio']:.3f}")
for name, seeds in (("voting seeds 0, 2, 7", [0, 2, 7]), ("all LA seeds 0, 1, 2, 7", [0, 1, 2, 7])):
    m = lambda c, ss=seeds: sum(core[(c, s)]["I1_behavioural"] - core[("D", s)]["I1_behavioural"] for s in ss) / len(ss)
    la_m = sum(la[s]["I1_behavioural"] - core[("D", s)]["I1_behavioural"] for s in seeds) / len(seeds)
    print(f"mean margin minus D, {name}: LA {la_m:+.3f}  HA {m('HA'):+.3f}  HN {m('HN'):+.3f}  SA {m('SA'):+.3f}  A {m('A'):+.3f}")
rows = S.read_rows(sorted(glob.glob(f"{R}/[abcd]/2*.json")))[0]
for c in ("HA", "HN", "SA", "SN"):
    v = S.residual_values(rows, "I1_behavioural", [c], set(range(8)))
    xs = [x for vv in v.values() for x in vv]
    print(f"all 8 seeds, {c} margin minus D: mean {S.mean(xs):+.3f}, below D on {sum(x < 0 for x in xs)}/8")
