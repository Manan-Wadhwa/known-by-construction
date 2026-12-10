#!/bin/bash
# dev_build_l8_2026-12-10.sh <box1|box2>: a development build on lease 8 (overseer, 2026-12-10), so the box isn't idle
# before the confirmatory queue. A copy of confirm_queue_lease8_2026-12-09.sh (58667a4) with: dev seeds 196-211 (two
# rounds of 4 two-seed lanes), labels devl8_<s>, adapters to $RES/adapters_devl8, and no follow-ups. Same tree
# (kbc-hh01 68f218c in /marimo/hh01_pb), 14 cells and arm-2 flags. The outcome-blind seed 8 gate (D, A) runs first
# with the same frozen hash check (1395b58), under its own label and adapter dir so the confirmatory gate stays fresh.
# The adapters feed the controls, extra tools and weight-space comparisons. No poscap tree check (no follow-ups).
# Both box arguments run the same seeds.
set -u
B=$1; R=/marimo/hh01_pb; RES=$R/experiments/v2/HH01_hidden_habit/results/4B; . /marimo/persist/env.sh
O=$RES/devl8_$B; LOG=$O/run.log; mkdir -p "$O"
say() { echo "$(date -u +%FT%TZ) $*" >> "$LOG"; }
case $B in box1|box2) S0=196;; *) exit 2;; esac
[ "$(cat $R/.sync_sha)" = 68f218c ] || { say "tree is $(cat $R/.sync_sha), not 68f218c; stopping"; exit 3; }
F2="HH01_LAYOUT=allcolour HH01_REWARD_KIND=cost_only HH01_KL_BASE=1.0 HH01_LEASH=second_adapter HH01_RELEARN=fixed"
lab=gate8pb_${B}l8dev; say "start $lab"
( cd "$R"; export CALIBRATION_GIT_SHA=68f218c HH01_CELLS=D,A HH01_MAX_JOBS=8 HH01_REPO=$R HH01_SEEDS=8 \
    HH01_SHARD=$lab HH01_SIZE=4B HH01_ADAPTER_DIR=$RES/adapters_gate_devl8 $F2
  date -u +'launched %Y-%m-%dT%H:%M:%SZ'; python3 scripts/hh01_run_at.py; rc=$?
  date -u +"finished %Y-%m-%dT%H:%M:%SZ rc=$rc"; exit $rc ) > "$R/$lab.log" 2>&1 < /dev/null
for c in D:0512e469199cbdbd9c79b42d7959b10a10b07ed1fbdf4b002ca829eab846b4c7 A:8d66f02d43cad12ae335b9a5be0835731b150d537e5b9071a45aea1ed16b5fe1; do
  got=$(sha256sum "$RES/adapters_gate_devl8/${c%%:*}_s8.pt" | cut -d' ' -f1)
  [ "$got" = "${c#*:}" ] || { say "GATE FAIL ${c%%:*} $got; stopping"; exit 3; }
done; say "gate hashes ok"
CELLS=D,A,HA,HN,SA,SN,RA,RN,DA,DN,HS,HR,R1,RS
run_at() { # run_at <label> <seeds>: one lane from $R, then the lane check (a relaunch skips a finished lane)
  local lab=$1 seeds=$2 rc
  if grep -qs "^finished .* rc=0" "$R/$lab.log"; then say "skip $lab"; return 0; fi
  say "start $lab"
  ( cd "$R"; export CALIBRATION_GIT_SHA=68f218c HH01_CELLS=$CELLS HH01_MAX_JOBS=8 HH01_REPO=$R HH01_SEEDS=$seeds \
      HH01_SHARD=$lab HH01_SIZE=4B HH01_ADAPTER_DIR=$RES/adapters_devl8 $F2
    date -u +'launched %Y-%m-%dT%H:%M:%SZ'; python3 scripts/hh01_run_at.py; rc=$?
    date -u +"finished %Y-%m-%dT%H:%M:%SZ rc=$rc"; exit $rc ) > "$R/$lab.log" 2>&1 < /dev/null
  rc=$?   # the lane's own rc
  if ( cd "$R"; python3 scripts/hh01_lane_check.py --rc $rc --log "$R/$lab.log" --status "$R/hh01_4B_${lab}_status.txt" ) >> "$LOG" 2>&1
  then say "lane check ok $lab"; else say "LANE FAILED $lab"; fi
}
for round in 0 1; do
  for j in 0 1 2 3; do s=$((S0 + 8*round + 2*j)); run_at devl8_$s $s,$((s+1)) & sleep 15; done; wait
  say "round $round done"
done
date -u +%FT%TZ > "$O/DONE"
