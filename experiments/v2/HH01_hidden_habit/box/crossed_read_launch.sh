#!/usr/bin/env bash
# crossed_read_launch.sh [box1|box2 ...]: start the crossed read on both boxes (PLAN 2026-12-05 crossed note, read paragraph; 00:50Z logistics).
# Run from the repo root once every crossed_build chunk is pulled and every seed's R1/D1 sits next to its lease-4
# adapters in /marimo/hh01 (box/crossed_move.sh). It builds box/expect/exp_r1d1.json from the pulled crossed_build
# chunk JSONs (hashes only), copies it and the edited box/xseed_probe.py (as scripts/hh01_xseed_probe_crossed.py, so the
# pinned cross-seed copy stays) to both boxes, and starts `read --lstar` for each box's lease-4 seeds into
# results/4B/crossed_bN/, logged to /marimo/hh01/crossed_read_bN.log. Prints names, counts and hashes only.
set -u
H=experiments/v2/HH01_hidden_habit; L=$H/results/4B; R=/marimo/hh01
S=/tmp/claude-1000/s/985515973632/scratchpad; X=/home/manan/.claude/skills/marimo-pair/scripts/execute-code.sh
run() { MARIMO_TOKEN=$(cat $S/$1.token) bash $X --url "$(cat $S/$1.url)" - 2>/dev/null | grep -v '^Warning' | grep -viE 'token|molab|sb-'; }
python3 $H/box/make_expect.py $H/box/expect/exp_r1d1.json $(ls $L/*/crossed_build*/2*.json | grep -v _smoke) || exit 1
echo "xseed_probe.py sha256 $(sha256sum $H/box/xseed_probe.py | cut -c1-16)"
SEEDS_box1="8,9,10,11,12,13,14,15,24,25,26,27,28,29,30,31"; EXP_box1="exp_s8-15_20-23.json exp_s24-39.json exp_r1d1.json"
SEEDS_box2="16,17,18,19,20,21,22,23,32,33,34,35,36,37,38,39"; EXP_box2="exp_s16-19.json exp_s8-15_20-23.json exp_s24-39.json exp_r1d1.json"
BOXES="${*:-box1 box2}"
for b in $BOXES; do
  n=${b#box}; s=SEEDS_$b; e=EXP_$b
  bash $H/box/push_file.sh $b $H/box/xseed_probe.py $R/scripts/hh01_xseed_probe_crossed.py
  for f in ${!e}; do bash $H/box/push_file.sh $b $H/box/expect/$f $R/$f; done
  cat <<PY | run $b
import subprocess
cmd = "cd $R && . /marimo/persist/env.sh 2>/dev/null; echo \$\$ > crossed_read_b$n.pid; date -u +'launched %Y-%m-%dT%H:%M:%SZ' >> crossed_read_b$n.log; { python3 scripts/hh01_xseed_probe_crossed.py read --seeds ${!s} --kinds R1,D1,HA,HN,RA,RN,DA,DN --lstar --expect ${!e} --out-dir $L/crossed_b$n; } >> crossed_read_b$n.log 2>&1; date -u +\"finished crossed_read_b$n %Y-%m-%dT%H:%M:%SZ rc=\$?\" >> crossed_read_b$n.log"
subprocess.Popen(['setsid', 'nohup', 'bash', '-c', cmd], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)
print('STARTED crossed_read_b$n on $b')
PY
done
