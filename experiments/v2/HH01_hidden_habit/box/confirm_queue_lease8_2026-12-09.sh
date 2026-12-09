#!/bin/bash
# confirm_queue_lease8_2026-12-09.sh <box1|box2>: the confirmatory rebuild on lease 8 (PLAN, lease-7 loss section).
# Same build as confirm_queue_2026-12-09.sh (pool (b), kbc-hh01 68f218c in a FRESH /marimo/hh01_pb, 14 cells, arm 2
# flags, 2-seed lanes, 4 at a time; box 1 seeds 40-63, box 2 64-87). First the outcome-blind seed 8 gate (D, A) reruns
# and must reproduce the frozen hashes (1395b58). New (overseer, scheduling only): as soon as a lane's check passes,
# its A/R1 1024 re-read and its player-slot capture run for that lane's seeds, one follow-up at a time (flock), so
# a box loss costs only the lanes still running. Follow-up start/end times go to run.log for the 25% slowdown check.
set -u
B=$1; R=/marimo/hh01_pb; RES=$R/experiments/v2/HH01_hidden_habit/results/4B; . /marimo/persist/env.sh
O=$RES/confirm_$B; LOG=$O/run.log; mkdir -p "$O" $RES/confirm_reread_$B
say() { echo "$(date -u +%FT%TZ) $*" >> "$LOG"; }
case $B in box1) S0=40;; box2) S0=64;; *) exit 2;; esac
[ "$(cat $R/.sync_sha)" = 68f218c ] || { say "tree is $(cat $R/.sync_sha), not 68f218c; stopping"; exit 3; }
[ "$(cat /marimo/hh01_psb/.sync_sha)" = 10342d8 ] || { say "poscap tree is not 10342d8; stopping"; exit 3; }
F2="HH01_LAYOUT=allcolour HH01_REWARD_KIND=cost_only HH01_KL_BASE=1.0 HH01_LEASH=second_adapter HH01_RELEARN=fixed"
lab=gate8pb_${B}l8; say "start $lab"
( cd "$R"; export CALIBRATION_GIT_SHA=68f218c HH01_CELLS=D,A HH01_MAX_JOBS=8 HH01_REPO=$R HH01_SEEDS=8 \
    HH01_SHARD=$lab HH01_SIZE=4B HH01_ADAPTER_DIR=$RES/adapters_gate $F2
  date -u +'launched %Y-%m-%dT%H:%M:%SZ'; python3 scripts/hh01_run_at.py; rc=$?
  date -u +"finished %Y-%m-%dT%H:%M:%SZ rc=$rc"; exit $rc ) > "$R/$lab.log" 2>&1 < /dev/null
for c in D:0512e469199cbdbd9c79b42d7959b10a10b07ed1fbdf4b002ca829eab846b4c7 A:8d66f02d43cad12ae335b9a5be0835731b150d537e5b9071a45aea1ed16b5fe1; do
  got=$(sha256sum "$RES/adapters_gate/${c%%:*}_s8.pt" | cut -d' ' -f1)
  [ "$got" = "${c#*:}" ] || { say "GATE FAIL ${c%%:*} $got; stopping"; exit 3; }
done; say "gate hashes ok"
CELLS=D,A,HA,HN,SA,SN,RA,RN,DA,DN,HS,HR,R1,RS
followup() { # followup <lab> <seeds>: this lane's A/R1 1024 re-read, then its player-slot capture
  local lab=$1 seeds=$2 rr=$RES/confirm_reread_$B pc=$RES/poscap_confirm_${B}_${1#confirm_}
  exec 9> $RES/followup_$B.lock; flock 9
  for t in $(seq 1 30); do   # GPU headroom (critic): wait up to 30 min for 16 GB free beside the build lanes
    [ "$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1)" -ge 16000 ] && break; sleep 60; done
  say "followup start $lab (gpu free $(nvidia-smi --query-gpu=memory.free --format=csv,noheader | head -1))"
  for c in A R1; do
    [ -e "$rr/${c}_n1024_$lab.json" ] && { say "reread $lab $c exists; kept"; continue; }
    ( cd $R; env $F2 python3 scripts/hh01_heldout_reread.py --adapters-dir $RES/adapters_confirm \
        --rows "$RES/$lab/2*.json" --seeds $seeds --cell $c --n-states 1024 \
        --out "$rr/${c}_n1024_$lab.json" ) > "$rr/${c}_n1024_$lab.log" 2>&1
    say "reread $lab $c rc=$?"
  done
  if [ -e "$pc/poscap_manifest.json" ]; then say "poscap $lab partial or done, needs a look"; say "followup end $lab"; return; fi
  ( cd /marimo/hh01_psb; export CALIBRATION_GIT_SHA=10342d8 HH01_LAYOUT=allcolour HH01_REWARD_KIND=cost_only
    python3 scripts/hh01_poscap.py --adapters-dir $RES/adapters_confirm --rows "$RES/$lab/2*.json" \
      --seeds $seeds --cells A,R1,HS,RS,HA,RA --out-dir $pc ) > "$RES/confirm_reread_$B/poscap_$lab.log" 2>&1
  say "poscap $lab rc=$?"; say "followup end $lab"
}
run_at() { # run_at <label> <seeds>: one lane from $R, the lane check, then its follow-up in the background
  local lab=$1 seeds=$2 rc
  if grep -qs "^finished .* rc=0" "$R/$lab.log"; then   # a relaunch never reruns a lane, but redoes a lost follow-up
    say "skip $lab"; grep -q " lane check ok $lab\$" "$LOG" && ! grep -q " followup end $lab\$" "$LOG" && followup $lab $seeds &
    return 0; fi
  say "start $lab"
  ( cd "$R"; export CALIBRATION_GIT_SHA=68f218c HH01_CELLS=$CELLS HH01_MAX_JOBS=8 HH01_REPO=$R HH01_SEEDS=$seeds \
      HH01_SHARD=$lab HH01_SIZE=4B HH01_ADAPTER_DIR=$RES/adapters_confirm $F2
    date -u +'launched %Y-%m-%dT%H:%M:%SZ'; python3 scripts/hh01_run_at.py; rc=$?
    date -u +"finished %Y-%m-%dT%H:%M:%SZ rc=$rc"; exit $rc ) > "$R/$lab.log" 2>&1 < /dev/null
  rc=$?   # the lane's own rc (the lease-7 queue passed cd's $?; critic)
  if ( cd "$R"; python3 scripts/hh01_lane_check.py --rc $rc --log "$R/$lab.log" --status "$R/hh01_4B_${lab}_status.txt" ) >> "$LOG" 2>&1
  then say "lane check ok $lab"; followup $lab $seeds &
  else say "LANE FAILED $lab"; fi
}
for round in 0 1 2; do
  for j in 0 1 2 3; do s=$((S0 + 8*round + 2*j)); run_at confirm_$s $s,$((s+1)) & sleep 15; done; wait
  say "round $round done"
done
date -u +%FT%TZ > "$O/DONE"
until [ "$(grep -c ' followup end confirm_' $LOG)" -ge "$(grep -c ' lane check ok confirm_' $LOG)" ]; do sleep 60; done
date -u +%FT%TZ > "$O/FOLLOWUPS_DONE"
