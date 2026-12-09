#!/bin/bash
# gap_queue_2026-12-09.sh <box1|box2>: gap work before the pool pick (PLAN 1b04eac). First the sealed
# install check, D and A on seeds 212-215 (box 1: pool (b) from /marimo/hh01_pb; box 2: pool (c) from
# /marimo/hh01_pc), in two 2-seed lanes. Then the pre-emptible all-kinds filler on pool (a) from
# /marimo/hh01_nb (b14dfdf): four 2-seed lanes (box 1: 216-223, box 2: 224-231), into adapters_ak2.
# Each lane runs the lane check; the log goes to results/4B/gap_<box>/run.log in /marimo/hh01_nb.
set -u
B=$1; NB=/marimo/hh01_nb; . /marimo/persist/env.sh
O=$NB/experiments/v2/HH01_hidden_habit/results/4B/gap_$B; LOG=$O/run.log; mkdir -p "$O"
say() { echo "$(date -u +%FT%TZ) $*" >> "$LOG"; }
case $B in box1) IT=pb; FS="216 218 220 222";; box2) IT=pc; FS="224 226 228 230";; *) exit 2;; esac
F2="HH01_LAYOUT=allcolour HH01_REWARD_KIND=cost_only HH01_KL_BASE=1.0 HH01_LEASH=second_adapter HH01_RELEARN=fixed"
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
say "gap queue start (install $IT, filler $FS)"
R=/marimo/hh01_$IT
for s in 212 214; do run_at $R install_${IT}_$s $s,$((s+1)) D,A $F2 HH01_ADAPTER_DIR=$R/experiments/v2/HH01_hidden_habit/results/4B/adapters_install & sleep 15; done; wait
say "install done"
for s in $FS; do run_at $NB allkinds_$s $s,$((s+1)) D,A,HA,HN,SA,SN,RA,RN,DA,DN,HS,HR,R1,RS $F2 HH01_ADAPTER_DIR=$NB/experiments/v2/HH01_hidden_habit/results/4B/adapters_ak2 & sleep 15; done; wait
say "filler done"; date -u +%FT%TZ > "$O/DONE"
