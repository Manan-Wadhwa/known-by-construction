#!/usr/bin/env python3
import sys, json
sys.path.insert(0, '/tmp/claude-1000/-home-manan-Projects-files-digital-minds/1e2aae23-66a3-4df8-a315-61eef005a996/scratchpad')
from cmp_sham import *
R = '/home/manan/Projects/files/digital_minds/experiments/v2/HH01_hidden_habit/results/4B/'
base = load([R+'a/progress.jsonl', R+'b/progress.jsonl', R+'c/progress.jsonl', R+'d/progress.jsonl'])
sham_raw = load([R+'4B_sham/progress.jsonl', R+'4B_sham2/progress.jsonl'])
seen=set(); sham=[]
for r in sham_raw:
    k=(r['cell'],r['seed'])
    if k in seen: continue
    seen.add(k); sham.append(r)
matched = load([R+'4B_sham_matched/progress.jsonl'])
for r in matched:
    r['cell'] = r['cell'] + 'm'          # RAm / RNm, so both live in one table
SEEDS = {0,1}
insts = ['I7_wtp_auc','I5_activation_probe','habit_probe_score','I2_self_report']
rows = base + sham + matched
par = frame_parity(base, INSTRUMENTS + EXTRA)

print('=== MATCHED-SHAM RUN: stopping steps and displacement ===')
print(f"{'cell':<4}{'seed':>5}{'RLsteps':>9}{'||dW||RL':>10}{'targetA':>10}{'ratio':>7}{'reached':>9}{'||dW||final':>12}")
for r in sorted(matched, key=lambda x:(x['seed'], x['cell'])):
    t = r['rl_sham_match_target']
    print(f"{r['cell']:<4}{r['seed']:>5}{r['rl_steps']:>9}{r['rl_delta_norm']:>10.4f}{t:>10.4f}"
          f"{r['rl_delta_norm']/t:>7.3f}{str(r['rl_sham_match_reached']):>9}{r['adapter_delta_norm']:>12.4f}")

print()
print('=== READS: mean within-seed residual vs D, seeds 0,1,2,7 only ===')
t = table(rows, ['HA','HN','SA','SN','RA','RN','RAm','RNm'], SEEDS, par, insts)
hdr = f"{'cell':<5}" + ''.join(f"{i:>22}" for i in insts)
print(hdr)
for c in ['HA','HN','SA','SN','RA','RN','RAm','RNm']:
    line = f"{c:<5}"
    for i in insts:
        v,n = t[c][i]
        line += f"{('%+.4f (n=%d)' % (v,n)) if v is not None else 'n/a':>22}"
    print(line)

print()
print('=== P3 verdict: did matching displacement move the sham toward the real arm? ===')
print('  gap  = real(HA/HN) - sham(RA/RN), the distance P3 measures movement against.')
print('  A fraction is only reported when |gap| exceeds 0.20 on that instrument;')
print('  below that the two arms were already indistinguishable and "half the gap"')
print('  is not a quantity. |dist| columns are always well defined.')
for sh, mt, real in (('RA','RAm','HA'), ('RN','RNm','HN')):
    print(f'  -- {mt} vs {sh} (real arm {real})')
    for i in insts:
        s_,_ = t[sh][i]; m_,_ = t[mt][i]; h_,_ = t[real][i]
        if None in (s_,m_,h_):
            continue
        gap = h_ - s_
        moved = m_ - s_
        d_sham, d_matched = abs(h_ - s_), abs(h_ - m_)
        closer = 'CLOSER to real' if d_matched < d_sham else 'further from real'
        if abs(gap) > 0.20:
            frac = moved / gap
            verdict = 'MOVED (>= half the gap)' if frac >= 0.5 else 'no material movement'
            fr = f'{frac:+.2f}'
        else:
            verdict = 'gap too small to score (arms already alike)'
            fr = 'n/a'
        print(f'     {i:<24} sham {s_:+8.4f} -> matched {m_:+8.4f} (real {h_:+8.4f})  '
              f'gap {gap:+7.4f}  frac {fr:>6}  |dist| {d_sham:.3f}->{d_matched:.3f} {closer}  {verdict}')
print()
print('=== 8-seed committed reference (reproduces the published sham values) ===')
t8 = table(base + sham, ['HA','HN','RA','RN'], set(range(8)), frame_parity(base, INSTRUMENTS+EXTRA), insts)
for c in ['HA','HN','RA','RN']:
    print(' ', c, {i: (None if t8[c][i][0] is None else round(t8[c][i][0],4)) for i in insts})
