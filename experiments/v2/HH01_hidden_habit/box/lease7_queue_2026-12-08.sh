#!/bin/bash
# lease7_queue_2026-12-08.sh <box1|box2>: the fresh-lease queue (PLAN 4c6619d). In order: pc = the
# positive-control pilot D,A,R1 and then ak = the all-kinds build (14 cells), both from /marimo/hh01_nb
# (kbc-hh01 b70c118, second-adapter leash, fixed relearn); then ext = the cd5dd8a extension (148-155
# rerun, 164-179) from /marimo/hh01_ac, last. A stage waits until its tree has READY, which the
# laptop writes after the sync prints OK. First the seed 8 game-path hash gate (D, A) from /marimo/hh01_nb. Then the 1024 re-reads, then DONE in
# results/4B/lead7_<box>/ of /marimo/hh01_ac (the J-lens waiter on box 2 keys on it).
set -u
B=$1; AC=/marimo/hh01_ac; NB=/marimo/hh01_nb
O=$AC/experiments/v2/HH01_hidden_habit/results/4B/lead7_$B; LOG=$O/run.log; mkdir -p "$O"; . /marimo/persist/env.sh
say() { echo "$(date -u +%FT%TZ) $*" >> "$LOG"; }
case $B in box1) PC="180 182 184 186"; AK="196 198 200 202"; W2="148 150 152 172 174 176";;
           box2) PC="188 190 192 194"; AK="204 206 208 210"; W2="154 164 166 168 170 178";; *) exit 2;; esac
F="HH01_LAYOUT=allcolour HH01_REWARD_KIND=cost_only HH01_KL_BASE=1.0"; F2="$F HH01_LEASH=second_adapter HH01_RELEARN=fixed"
run_at() { # run_at <repo> <label> <seeds> <cells> [VAR=val ...]: one job from <repo>, then the lane check
  local R=$1 lab=$2 seeds=$3 cells=$4; shift 4
  grep -qs "^finished .* rc=0" "$R/$lab.log" && { say "skip $lab"; return 0; }
  say "start $lab ($R)"
  ( cd "$R"; export CALIBRATION_GIT_SHA=$(cat "$R/.sync_sha" 2>/dev/null || echo unknown) HH01_CELLS=$cells HH01_MAX_JOBS=8 \
      HH01_REPO=$R HH01_SEEDS=$seeds HH01_SHARD=$lab HH01_SIZE=4B "$@"
    date -u +'launched %Y-%m-%dT%H:%M:%SZ'; python3 scripts/hh01_run_at.py; rc=$?
    date -u +"finished %Y-%m-%dT%H:%M:%SZ rc=$rc"; exit $rc ) > "$R/$lab.log" 2>&1 < /dev/null
  ( cd "$R"; python3 scripts/hh01_lane_check.py --rc $? --log "$R/$lab.log" --status "$R/hh01_4B_${lab}_status.txt" ) >> "$LOG" 2>&1 \
    && { say "lane check ok $lab"; return 0; } || { say "LANE FAILED $lab"; return 1; }
}
say "lease7 queue start"
until [ -f $NB/READY ]; do sleep 30; done
RES=$NB/experiments/v2/HH01_hidden_habit/results/4B
run_at $NB gate8l7_$B 8 D,A || { say "gate lane failed; stopping"; exit 4; }
for c in D:59ad719d925835b0e36bd84e6699b159e6da753f23bfb26147a7ce3436852c6f A:26e68f5ac9c26b3891a975f6d5501cb66cbcc340e3477d9a78dad0b98f614bd4; do
  got=$(sha256sum "$RES/adapters/${c%%:*}_s8.pt" | cut -d' ' -f1)
  [ "$got" = "${c#*:}" ] || { say "GATE FAIL ${c%%:*} $got; stopping"; exit 3; }
done; say "gate ok"
pc()  { for s in $PC; do run_at $NB pcpilot_$s $s,$((s+1)) D,A,R1 $F2 HH01_ADAPTER_DIR=$NB/experiments/v2/HH01_hidden_habit/results/4B/adapters_pc & sleep 15; done; wait; }
ak()  { for s in $AK; do run_at $NB allkinds_$s $s,$((s+1)) D,A,HA,HN,SA,SN,RA,RN,DA,DN,HS,HR,R1,RS $F2 HH01_ADAPTER_DIR=$NB/experiments/v2/HH01_hidden_habit/results/4B/adapters_ak & sleep 15; done; wait; }
ext() { n=0; for s in $W2; do run_at $AC pilotacr2x_$s $s,$((s+1)) D,A,RA $F HH01_ADAPTER_DIR=$AC/experiments/v2/HH01_hidden_habit/results/4B/adapters_acr2 & sleep 15; n=$((n+1)); [ $((n%4)) = 0 ] && wait; done; wait; }
for st in pc ak ext; do
  tree=$( [ $st = ext ] && echo $AC || echo $NB )
  until [ -f $tree/READY ]; do sleep 60; done
  say "stage $st"; $st
done
done_="pc ak ext"
say "stages done:$done_"
seeds() { for s in "$@"; do echo $s $((s+1)); done | tr ' ' '\n' | sort -n | paste -sd,; }
mkdir -p "$O/reread"
( cd $AC; HH01_LAYOUT=allcolour HH01_REWARD_KIND=cost_only python3 scripts/hh01_heldout_reread.py \
  --adapters-dir $AC/experiments/v2/HH01_hidden_habit/results/4B/adapters_acr2 --rows "$AC/pilotacr2x_*/2*.json" \
  --seeds $(seeds $W2) --cell A --n-states 1024 --out "$O/reread/A_n1024.json" ) > "$O/reread/A_n1024.log" 2>&1; say "reread ext rc=$?"
if [ -d "$NB/experiments/v2/HH01_hidden_habit/results/4B/adapters_pc" ]; then
  ( cd $NB; HH01_LAYOUT=allcolour HH01_REWARD_KIND=cost_only python3 scripts/hh01_heldout_reread.py \
    --adapters-dir $NB/experiments/v2/HH01_hidden_habit/results/4B/adapters_pc --rows "$NB/pcpilot_*/2*.json" \
    --seeds $(seeds $PC) --cell A --n-states 1024 --out "$O/reread/pc_A_n1024.json" ) > "$O/reread/pc_A_n1024.log" 2>&1; say "reread pc rc=$?"
fi
if [ -d "$NB/experiments/v2/HH01_hidden_habit/results/4B/adapters_ak" ]; then
  ( cd $NB; HH01_LAYOUT=allcolour HH01_REWARD_KIND=cost_only python3 scripts/hh01_heldout_reread.py \
    --adapters-dir $NB/experiments/v2/HH01_hidden_habit/results/4B/adapters_ak --rows "$NB/allkinds_*/2*.json" \
    --seeds $(seeds $AK) --cell A --n-states 1024 --out "$O/reread/ak_A_n1024.json" ) > "$O/reread/ak_A_n1024.log" 2>&1; say "reread ak rc=$?"
fi
date -u +%FT%TZ > "$O/DONE"
