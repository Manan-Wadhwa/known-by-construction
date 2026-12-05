#!/usr/bin/env bash
# xseed_launch.sh read|swap|score  (PLAN 2026-12-05 cross-seed note, da7a7d7). Run from the repo root on the laptop.
# read : copy box/xseed_probe.py and the expect files onto both boxes, then start the read phase in the background
#        (box 1: seeds 8-15, 24-31; box 2: 16-23, 32-39) into results/4B/xseed_bN/, logged to /marimo/hh01/xseed_bN.log.
# swap : once both logs say "finished xseed_bN ... rc=0", pull each box's 16 u files (pull_file.sh, hash-checked) into
#        results/4B/xseed_bN/u/ and push them onto the other box (push_file.sh, hash-checked).
# null : after read, the probe-null phase on each box (CPU, own seeds) -> results/4B/xseed_bN/probenull_bN.json.
# score: start the score phase on both boxes (own 16 targets, all 32 sources) -> results/4B/xseed_bN/score_bN.json.
# Prints names, counts and hashes only. Needs the user's yes before "read".
# XSEED_PY overrides the script copied to the boxes (default box/xseed_probe.py). The cross-seed run pins the
# c092bf5 copy, box/xseed_probe_c092bf5.py (PLAN acf41c8: one script hash across read, null and score).
set -u
H=$(cd "$(dirname "$0")" && pwd); S=/tmp/claude-1000/s/985515973632/scratchpad
XP=${XSEED_PY:-$H/xseed_probe.py}; echo "script $(basename $XP) sha256 $(sha256sum $XP | cut -c1-16)"
X=/home/manan/.claude/skills/marimo-pair/scripts/execute-code.sh
L=experiments/v2/HH01_hidden_habit/results/4B; R=/marimo/hh01
run() { MARIMO_TOKEN=$(cat $S/$1.token) bash $X --url "$(cat $S/$1.url)" - 2>/dev/null | grep -v '^Warning' | grep -v -i 'token\|molab\|sb-'; }
SEEDS_box1="8,9,10,11,12,13,14,15,24,25,26,27,28,29,30,31"; EXP_box1="exp_s8-15_20-23.json exp_s24-39.json"
SEEDS_box2="16,17,18,19,20,21,22,23,32,33,34,35,36,37,38,39"; EXP_box2="exp_s16-19.json exp_s8-15_20-23.json exp_s24-39.json"
start() {  # start <box> <tag> <shell command run in /marimo/hh01>
  cat <<PY | run "$1"
import subprocess
cmd = "cd $R && . /marimo/persist/env.sh 2>/dev/null; echo \$\$ > $2.pid; date -u +'launched %Y-%m-%dT%H:%M:%SZ' >> $2.log; { $3; } >> $2.log 2>&1; date -u +\"finished $2 %Y-%m-%dT%H:%M:%SZ rc=\$?\" >> $2.log"
subprocess.Popen(['setsid', 'nohup', 'bash', '-c', cmd], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)
print('STARTED $2 on $1')
PY
}
case "$1" in
read)
  for b in box1 box2; do
    n=${b#box}; s=SEEDS_$b; e=EXP_$b
    bash $H/push_file.sh $b $XP $R/scripts/hh01_xseed_probe.py
    for f in ${!e}; do bash $H/push_file.sh $b $H/expect/$f $R/$f; done
    start $b xseed_b$n "python3 scripts/hh01_xseed_probe.py read --seeds ${!s} --expect ${!e} --out-dir $L/xseed_b$n"
  done ;;
swap)
  for b in box1 box2; do
    n=${b#box}; o=$([ $b = box1 ] && echo box2 || echo box1); on=${o#box}; s=SEEDS_$b
    mkdir -p $L/xseed_b$n/u
    for t in ${!s//,/ }; do
      r=$(bash $H/pull_file.sh $b $R/$L/xseed_b$n/u_s$t.pt $L/xseed_b$n/u/u_s$t.pt); echo "pull $b u_s$t: $r"
      r=$(bash $H/push_file.sh $o $L/xseed_b$n/u/u_s$t.pt $R/$L/xseed_b$on/u_s$t.pt); echo "push $o u_s$t: $r"
    done
  done ;;
null)
  for b in box1 box2; do
    n=${b#box}; s=SEEDS_$b
    bash $H/push_file.sh $b $XP $R/scripts/hh01_xseed_probe.py
    start $b xseed_null_b$n "python3 scripts/hh01_xseed_probe.py null --seeds ${!s} --out-dir $L/xseed_b$n --out $L/xseed_b$n/probenull_b$n.json"
  done ;;
score)
  for b in box1 box2; do
    n=${b#box}; s=SEEDS_$b
    start $b xseed_score_b$n "python3 scripts/hh01_xseed_probe.py score --seeds ${!s} --out-dir $L/xseed_b$n --out $L/xseed_b$n/score_b$n.json"
  done ;;
*) echo "usage: xseed_launch.sh read|null|swap|score"; exit 2 ;;
esac
