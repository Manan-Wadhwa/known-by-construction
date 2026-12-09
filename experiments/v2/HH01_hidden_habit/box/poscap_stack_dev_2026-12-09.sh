#!/bin/bash
# poscap_stack_dev_2026-12-09.sh <box1|box2>: validate poscap's stacked loading (PLAN e58a265 item 4b) on dev
# all-kinds HS,RS,HA,RA from /marimo/hh01_ps (1b7f1fd); passes when rc 0 and every record's sidecar check holds.
set -u
B=$1; PS=/marimo/hh01_ps; NB=/marimo/hh01_nb; RES=$NB/experiments/v2/HH01_hidden_habit/results/4B; . /marimo/persist/env.sh
case $B in box1) SEEDS=196-203; G='[12][09][0-9]';; box2) SEEDS=204-211; G='2[01][02468]';; *) exit 2;; esac
cd $PS; export CALIBRATION_GIT_SHA=$(cat .sync_sha) HH01_LAYOUT=allcolour HH01_REWARD_KIND=cost_only
lab=poscap_akstack_$B
{ date -u +'launched %Y-%m-%dT%H:%M:%SZ'
  python3 scripts/hh01_poscap.py --adapters-dir $RES/adapters_ak --rows "$RES/allkinds_$G/2*.json" \
    --seeds $SEEDS --cells HS,RS,HA,RA --out-dir $RES/$lab
  date -u +"finished %Y-%m-%dT%H:%M:%SZ rc=$?"; } > $NB/$lab.log 2>&1 < /dev/null
