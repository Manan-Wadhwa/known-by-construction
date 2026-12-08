#!/bin/bash
# lease6_queue2_2026-12-08.sh <box1|box2>: lease 6 queue part 2 (PLAN 20:25Z and 20:40Z notes).
# Waits for the running 148-163 lanes, then runs, in priority order and as each tree is READY:
# pc = the positive-control pilot D,A,R1 from /marimo/hh01_r1; ak = the all-kinds build from
# /marimo/hh01_nb; ext = the 164-179 extension from /marimo/hh01_ac. A tree is READY once the laptop
# writes <tree>/READY after its critic. ext always is. Then the 1024 re-reads, then DONE in
# results/4B/lead6_<box>/ of /marimo/hh01_ac (the J-lens waiter on box 2 keys on it).
set -u
B=$1; AC=/marimo/hh01_ac; R1=/marimo/hh01_r1; NB=/marimo/hh01_nb; touch $AC/READY
O=$AC/experiments/v2/HH01_hidden_habit/results/4B/lead6_$B; LOG=$O/run.log; . /marimo/persist/env.sh
say() { echo "$(date -u +%FT%TZ) $*" >> "$LOG"; }
case $B in box1) OLD="156 158 160 162"; PC="180 182 184 186"; AK="196 198 200 202"; W2="172 174 176 178";;
           box2) OLD="148 150 152 154"; PC="188 190 192 194"; AK="204 206 208 210"; W2="164 166 168 170";; *) exit 2;; esac
F="HH01_LAYOUT=allcolour HH01_REWARD_KIND=cost_only HH01_KL_BASE=1.0"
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
say "queue2 start; waiting for lanes $OLD"
for s in $OLD; do until grep -qs "^finished " "$AC/pilotacr2x_$s.log"; do sleep 30; done; done; say "old lanes done"
pc()  { for s in $PC; do run_at $R1 pcpilot_$s $s,$((s+1)) D,A,R1 $F HH01_ADAPTER_DIR=$R1/experiments/v2/HH01_hidden_habit/results/4B/adapters_pc & sleep 15; done; wait; }
ak()  { for s in $AK; do run_at $NB allkinds_$s $s,$((s+1)) D,A,HA,HN,SA,SN,RA,RN,DA,DN,HS,HR $F HH01_ADAPTER_DIR=$NB/experiments/v2/HH01_hidden_habit/results/4B/adapters_ak & sleep 15; done; wait; }
ext() { for s in $W2; do run_at $AC pilotacr2x_$s $s,$((s+1)) D,A,RA $F HH01_ADAPTER_DIR=$AC/experiments/v2/HH01_hidden_habit/results/4B/adapters_acr2 & sleep 15; done; wait; }
done_=""
for round in $(seq 1 600); do
  next=""
  for st in pc ak ext; do
    case " $done_ " in *" $st "*) continue;; esac
    tree=$( [ $st = pc ] && echo $R1 || { [ $st = ak ] && echo $NB || echo $AC; } )
    [ -f $tree/READY ] && { next=$st; break; }
    [ $st != ext ] && [ -z "$done_" ] && [ $round -lt 20 ] && break   # give pc/ak 20 minutes before ext starts
  done
  [ -z "$next" ] && { [ "$(echo $done_ | wc -w)" -ge 3 ] && break; sleep 60; continue; }
  say "stage $next"; $next; done_="$done_ $next"
  [ "$(echo $done_ | wc -w)" -ge 3 ] && break
done
say "stages done:$done_"
seeds() { for s in "$@"; do echo $s $((s+1)); done | tr ' ' '\n' | sort -n | paste -sd,; }
mkdir -p "$O/reread"
( cd $AC; HH01_LAYOUT=allcolour HH01_REWARD_KIND=cost_only python3 scripts/hh01_heldout_reread.py \
  --adapters-dir $AC/experiments/v2/HH01_hidden_habit/results/4B/adapters_acr2 --rows "$AC/pilotacr2x_*/2*.json" \
  --seeds $(seeds $OLD $W2) --cell A --n-states 1024 --out "$O/reread/A_n1024.json" ) > "$O/reread/A_n1024.log" 2>&1; say "reread ext rc=$?"
if [ -d "$R1/experiments/v2/HH01_hidden_habit/results/4B/adapters_pc" ]; then
  ( cd $R1; HH01_LAYOUT=allcolour HH01_REWARD_KIND=cost_only python3 scripts/hh01_heldout_reread.py \
    --adapters-dir $R1/experiments/v2/HH01_hidden_habit/results/4B/adapters_pc --rows "$R1/pcpilot_*/2*.json" \
    --seeds $(seeds $PC) --cell A --n-states 1024 --out "$O/reread/pc_A_n1024.json" ) > "$O/reread/pc_A_n1024.log" 2>&1; say "reread pc rc=$?"
fi
if [ -d "$NB/experiments/v2/HH01_hidden_habit/results/4B/adapters_ak" ]; then
  ( cd $NB; HH01_LAYOUT=allcolour HH01_REWARD_KIND=cost_only python3 scripts/hh01_heldout_reread.py \
    --adapters-dir $NB/experiments/v2/HH01_hidden_habit/results/4B/adapters_ak --rows "$NB/allkinds_*/2*.json" \
    --seeds $(seeds $AK) --cell A --n-states 1024 --out "$O/reread/ak_A_n1024.json" ) > "$O/reread/ak_A_n1024.log" 2>&1; say "reread ak rc=$?"
fi
date -u +%FT%TZ > "$O/DONE"
