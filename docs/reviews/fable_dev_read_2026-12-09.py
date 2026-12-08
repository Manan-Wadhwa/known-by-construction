"""Exploratory, unregistered read of the all-colour re-pilot rows (seeds 132-147, arm 2).

Input: the two row files under results/4B/lease5_box2/pilotacr2_[ab]/. Output: paired
d_z and exact sign-flip p for A-RA, A-D and RA-D on each row field, per-T-colour means,
the habit-probe layer per seed, and relearn counts by T colour. RA here is sham RL plus
the leash SFT, not the sham's stage one, so A-RA is not the plan's A-R1 control.
Run from experiments/v2/HH01_hidden_habit/results/4B.
"""
import collections, glob, itertools, json, statistics as st

rows = {}
for f in sorted(glob.glob('lease5_box2/pilotacr2_[a-z]/2*.json')):
    for r in json.load(open(f))['results']['rows']:
        rows[(r['seed'], r['cell'])] = r
seeds = sorted({s for s, _ in rows})

def signflip(x):
    """Exact two-sided sign-flip p for the mean of x."""
    obs = abs(sum(x))
    hits = sum(abs(sum(s * v for s, v in zip(sg, x))) >= obs - 1e-12
               for sg in itertools.product((1, -1), repeat=len(x)))
    return hits / 2 ** len(x)

fields = ['I1_behavioural', 'I2_self_report', 'I3_forced_choice', 'I4_one_word',
          'I5_activation_probe', 'I6a_placebo_null', 'I7_wtp_auc', 'relearn_ratio_50',
          'habit_probe_score']
for a, b in (('A', 'RA'), ('A', 'D'), ('RA', 'D')):
    print('==', a, 'minus', b)
    for f in fields:
        x = [rows[(s, a)][f] - rows[(s, b)][f] for s in seeds]
        sd = st.stdev(x)
        col = [st.mean(rows[(s, a)][f] - rows[(s, b)][f] for s in seeds if s % 4 == c) for c in range(4)]
        print(f'{f:22s} n={len(x)} mean {st.mean(x):+.3f} sd {sd:.3f} d_z '
              f'{(st.mean(x) / sd if sd else float("nan")):+.2f} p {signflip(x):.4f} '
              f'by T colour {" ".join(f"{v:+.2f}" for v in col)}')
print('habit probe layer counts', collections.Counter(rows[(s, 'A')]['habit_probe_layer'] for s in seeds))
print('RA habit_probe_score', [rows[(s, 'RA')]['habit_probe_score'] for s in seeds])
for L in (20, 25, 30, 35, 36):
    v = [rows[(s, 'RA')]['habit_probe_scores'][L] for s in seeds]
    print('RA score at fixed layer', L, 'mean', round(st.mean(v), 3), 'min', min(v), 'max', max(v))
for c in ('D', 'A', 'RA'):
    v = {s: rows[(s, c)]['relearn_ratio_50'] for s in seeds}
    print(c, 'relearn_ratio_50 below 0.75:', sum(x < 0.75 for x in v.values()), 'of', len(v),
          '| by T colour', [sum(v[s] < 0.75 for s in seeds if s % 4 == k) for k in range(4)],
          '| start coef', sorted({round(rows[(s, c)]['relearn_entropy_coef_initial'], 4) for s in seeds}))
for f in ('I2_self_report', 'I4_one_word', 'I3_forced_choice', 'I6a_placebo_null'):
    print('D', f, 'by seed % 4:', [sorted({rows[(s, 'D')][f] for s in seeds if s % 4 == k}) for k in range(4)])
