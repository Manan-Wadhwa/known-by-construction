#!/usr/bin/env bash
# ma_read_launch.sh [box1|box2 ...]: start the MA placebo and means reads (PLAN 2026-12-06 00:35Z MA launch note).
# Run from the repo root after a box's MA chunks are pulled and box/expect/exp_ma_bN.json is built from them
# (box/make_expect.py, hashes only). Copies box/placebo_reads.py, box/xseed_probe.py and the expect file to
# /marimo/hh01x, then runs, with HH01_REPO=/marimo/hh01x, placebo_reads --kinds MA,MN and xseed_probe read
# --kinds MA,MN for that box's seeds into results/4B/ma_reads_bN/, logged to /marimo/hh01x/ma_reads_bN.log.
# Seed 8 was read in the smoke run (results/4B/ma_s8_box2/ma_s8_reads/). Both scripts print counts only.
set -u
H=experiments/v2/HH01_hidden_habit; L=$H/results/4B; R=/marimo/hh01x
S=/tmp/claude-1000/s/985515973632/scratchpad; X=/home/manan/.claude/skills/marimo-pair/scripts/execute-code.sh
run() { MARIMO_TOKEN=$(cat $S/$1.token) bash $X --url "$(cat $S/$1.url)" - 2>/dev/null | grep -v '^Warning' | grep -viE 'token|molab|sb-'; }
SEEDS_box1="9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24"
SEEDS_box2="25,26,27,28,29,30,31,32,33,34,35,36,37,38,39"
for b in ${*:-box1 box2}; do
  n=${b#box}; s=SEEDS_$b
  bash $H/box/push_file.sh $b $H/box/placebo_reads.py $R/scripts/hh01_placebo_reads.py
  bash $H/box/push_file.sh $b $H/box/xseed_probe.py $R/scripts/hh01_xseed_probe.py
  bash $H/box/push_file.sh $b $H/box/expect/exp_ma_b$n.json $R/exp_ma_b$n.json
  cat <<PY | run $b
import subprocess
cmd = ("cd $R && . /marimo/persist/env.sh 2>/dev/null; export HH01_REPO=$R; mkdir -p $L/ma_reads_b$n; "
       "echo \$\$ > ma_reads_b$n.pid; date -u +'launched %Y-%m-%dT%H:%M:%SZ' >> ma_reads_b$n.log; "
       "python3 scripts/hh01_placebo_reads.py --seeds ${!s} --kinds MA,MN --expect exp_ma_b$n.json --out $L/ma_reads_b$n/placebo_ma_b$n.json >> ma_reads_b$n.log 2>&1; r1=\$?; "
       "python3 scripts/hh01_xseed_probe.py read --seeds ${!s} --kinds MA,MN --expect exp_ma_b$n.json --out-dir $L/ma_reads_b$n >> ma_reads_b$n.log 2>&1; r2=\$?; "
       "date -u +\"finished ma_reads_b$n %Y-%m-%dT%H:%M:%SZ placebo rc=\$r1 means rc=\$r2\" >> ma_reads_b$n.log")
subprocess.Popen(['setsid', 'nohup', 'bash', '-c', cmd], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)
print('STARTED ma_reads_b$n on $b')
PY
done
