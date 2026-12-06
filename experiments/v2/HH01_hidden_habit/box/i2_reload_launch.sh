#!/usr/bin/env bash
# i2_reload_launch.sh: start the fp16 self-report read (PLAN 2026-12-06 03:25Z item 1) on box 1, seeds 8 to 11, D and A.
# Copies box/i2_reload.py (as scripts/hh01_i2_reload.py, beside hh01_placebo_reads.py) and the expect file to
# /marimo/hh01, then runs it into results/4B/fp16_i2/i2_reload_s8-11.json, logged to /marimo/hh01/fp16_i2.log.
set -u
H=experiments/v2/HH01_hidden_habit; L=$H/results/4B; R=/marimo/hh01
S=/tmp/claude-1000/s/985515973632/scratchpad; X=/home/manan/.claude/skills/marimo-pair/scripts/execute-code.sh
bash $H/box/push_file.sh box1 $H/box/placebo_reads.py $R/scripts/hh01_placebo_reads.py
bash $H/box/push_file.sh box1 $H/box/i2_reload.py $R/scripts/hh01_i2_reload.py
bash $H/box/push_file.sh box1 $H/box/expect/exp_s8-15_20-23.json $R/exp_s8-15_20-23.json
cat <<PY | MARIMO_TOKEN=$(cat $S/box1.token) bash $X --url "$(cat $S/box1.url)" - 2>/dev/null | grep -v '^Warning' | grep -viE 'token|molab|sb-'
import subprocess
cmd = ("cd $R && . /marimo/persist/env.sh 2>/dev/null; date -u +'launched %Y-%m-%dT%H:%M:%SZ' >> fp16_i2.log; "
       "python3 scripts/hh01_i2_reload.py --seeds 8,9,10,11 --kinds D,A --expect exp_s8-15_20-23.json "
       "--out $L/fp16_i2/i2_reload_s8-11.json >> fp16_i2.log 2>&1; "
       "date -u +\"finished fp16_i2 %Y-%m-%dT%H:%M:%SZ rc=\$?\" >> fp16_i2.log")
subprocess.Popen(['setsid', 'nohup', 'bash', '-c', cmd], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)
print('STARTED fp16_i2 on box1')
PY
