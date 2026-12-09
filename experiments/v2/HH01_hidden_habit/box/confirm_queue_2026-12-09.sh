#!/bin/bash
# confirm_queue_2026-12-09.sh <box1|box2>: the HH01 confirmatory build (PLAN freeze section 2026-12-09).
# Pool (b), kbc-hh01 68f218c in /marimo/hh01_pb, 14 cells, arm 2 flags, 2-seed lanes, 4 at a time.
# Box 1: seeds 40-63; box 2: 64-87. First it checks the tree's seed 8 gate adapters against the frozen
# hashes, then kills the filler lanes (allkinds_216-230; partial seeds dropped, PLAN 1b04eac item 4).
set -u
B=$1; R=/marimo/hh01_pb; RES=$R/experiments/v2/HH01_hidden_habit/results/4B; . /marimo/persist/env.sh
O=$RES/confirm_$B; LOG=$O/run.log; mkdir -p "$O"
say() { echo "$(date -u +%FT%TZ) $*" >> "$LOG"; }
case $B in box1) S0=40;; box2) S0=64;; *) exit 2;; esac
[ "$(cat $R/.sync_sha)" = 68f218c ] || { say "tree is $(cat $R/.sync_sha), not 68f218c; stopping"; exit 3; }
for c in D:0512e469199cbdbd9c79b42d7959b10a10b07ed1fbdf4b002ca829eab846b4c7 A:8d66f02d43cad12ae335b9a5be0835731b150d537e5b9071a45aea1ed16b5fe1; do
  got=$(sha256sum "$RES/adapters_gate/${c%%:*}_s8.pt" | cut -d' ' -f1)
  [ "$got" = "${c#*:}" ] || { say "GATE FAIL ${c%%:*} $got; stopping"; exit 3; }
done; say "gate hashes ok"
pkill -f gap_queue.sh; for d in /proc/[0-9]*; do
  tr '\0' '\n' < $d/environ 2>/dev/null | grep -qE "^HH01_SHARD=allkinds_2(1[6-9]|2[0-9]|3[01])$" && kill ${d#/proc/}; done
sleep 20; say "filler killed; jobs left: $(pgrep -fc 'scripts/hh01_')"
F2="HH01_LAYOUT=allcolour HH01_REWARD_KIND=cost_only HH01_KL_BASE=1.0 HH01_LEASH=second_adapter HH01_RELEARN=fixed"
CELLS=D,A,HA,HN,SA,SN,RA,RN,DA,DN,HS,HR,R1,RS
run_at() { # run_at <label> <seeds>: one lane from $R, then the lane check
  local lab=$1 seeds=$2
  grep -qs "^finished .* rc=0" "$R/$lab.log" && { say "skip $lab"; return 0; }
  say "start $lab"
  ( cd "$R"; export CALIBRATION_GIT_SHA=68f218c HH01_CELLS=$CELLS HH01_MAX_JOBS=8 HH01_REPO=$R HH01_SEEDS=$seeds \
      HH01_SHARD=$lab HH01_SIZE=4B HH01_ADAPTER_DIR=$RES/adapters_confirm $F2
    date -u +'launched %Y-%m-%dT%H:%M:%SZ'; python3 scripts/hh01_run_at.py; rc=$?
    date -u +"finished %Y-%m-%dT%H:%M:%SZ rc=$rc"; exit $rc ) > "$R/$lab.log" 2>&1 < /dev/null
  ( cd "$R"; python3 scripts/hh01_lane_check.py --rc $? --log "$R/$lab.log" --status "$R/hh01_4B_${lab}_status.txt" ) >> "$LOG" 2>&1 \
    && say "lane check ok $lab" || say "LANE FAILED $lab"
}
for round in 0 1 2; do
  for j in 0 1 2 3; do s=$((S0 + 8*round + 2*j)); run_at confirm_$s $s,$((s+1)) & sleep 15; done; wait
  say "round $round done"
done
date -u +%FT%TZ > "$O/DONE"
