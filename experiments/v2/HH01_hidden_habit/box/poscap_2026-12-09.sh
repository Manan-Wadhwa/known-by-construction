#!/bin/bash
# poscap_2026-12-09.sh <box1|box2>: the exploratory position capture (PLAN 8a35773, 5542d56) from
# /marimo/hh01_ps (3c8bda5) on the saved pc and ak adapters and rows in /marimo/hh01_nb. pc first, then ak.
# Each writes results/4B/poscap_<set>_<box>/ in /marimo/hh01_nb; logs go to /marimo/hh01_nb/poscap_<set>_<box>.log.
set -u
B=$1; PS=/marimo/hh01_ps; NB=/marimo/hh01_nb; RES=$NB/experiments/v2/HH01_hidden_habit/results/4B; . /marimo/persist/env.sh
# The ak glob leaves out the filler lanes now running (box 1: allkinds_216-222, box 2: allkinds_224-230).
case $B in box1) PC=180-187; AK=196-203; G='[12][09][0-9]';; box2) PC=188-195; AK=204-211; G='2[01][02468]';; *) exit 2;; esac
cd $PS; export CALIBRATION_GIT_SHA=$(cat .sync_sha) HH01_LAYOUT=allcolour HH01_REWARD_KIND=cost_only
for x in "pc adapters_pc pcpilot_[0-9]*[0-9] $PC" "ak adapters_ak allkinds_$G $AK"; do
  set -- $x; lab=poscap_$1_$B
  { date -u +'launched %Y-%m-%dT%H:%M:%SZ'
    python3 scripts/hh01_poscap.py --adapters-dir $RES/$2 --rows "$RES/$3/2*.json" --seeds $4 --out-dir $RES/$lab
    date -u +"finished %Y-%m-%dT%H:%M:%SZ rc=$?"; } > $NB/$lab.log 2>&1 < /dev/null
done
