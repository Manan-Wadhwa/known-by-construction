#!/bin/bash
# poscap_confirm_2026-12-09.sh <box1|box2> [SEEDS]: the player-slot capture for the confirmatory seeds (PLAN e58a265,
# a secondary read). It waits for the 1024 re-read's DONE on this box so the two don't share the GPU, then runs
# hh01_poscap.py from /marimo/hh01_psb (poscap-b 10342d8) on cells A,R1,HS,RS,HA,RA. SEEDS (e.g. 40-63) must be the
# final set after crash-rule replacements; a seed with no adapter stops the run before the model loads.
set -u
B=$1; R=/marimo/hh01_pb; RES=$R/experiments/v2/HH01_hidden_habit/results/4B; . /marimo/persist/env.sh
case $B in box1) SEEDS=${2:-40-63};; box2) SEEDS=${2:-64-87};; *) exit 2;; esac
until [ -f $RES/confirm_reread_$B/DONE ]; do sleep 60; done
cd /marimo/hh01_psb; export CALIBRATION_GIT_SHA=$(cat .sync_sha) HH01_LAYOUT=allcolour HH01_REWARD_KIND=cost_only
lab=poscap_confirm_$B
{ date -u +'launched %Y-%m-%dT%H:%M:%SZ'
  python3 scripts/hh01_poscap.py --adapters-dir $RES/adapters_confirm --rows "$RES/confirm_[0-9]*[0-9]/2*.json" \
    --seeds $SEEDS --cells A,R1,HS,RS,HA,RA --out-dir $RES/$lab
  date -u +"finished %Y-%m-%dT%H:%M:%SZ rc=$?"; } > $R/$lab.log 2>&1 < /dev/null
