#!/bin/bash
# confirm_reread_2026-12-09.sh <box1|box2>: the 1024-state held-out re-read of A and R1 on the confirmatory
# seeds, a data step the section 7 bars need (PLAN, 2026-12-09 re-read section). It waits for the build's
# DONE, then runs hh01_heldout_reread.py from /marimo/hh01_pb (68f218c) for cell A, then R1.
set -u
B=$1; R=/marimo/hh01_pb; RES=$R/experiments/v2/HH01_hidden_habit/results/4B; . /marimo/persist/env.sh
case $B in box1) SEEDS=$(seq -s, 40 63);; box2) SEEDS=$(seq -s, 64 87);; *) exit 2;; esac
O=$RES/confirm_reread_$B; mkdir -p "$O"
until [ -f $RES/confirm_$B/DONE ]; do sleep 60; done
cd $R
for c in A R1; do
  HH01_LAYOUT=allcolour HH01_REWARD_KIND=cost_only python3 scripts/hh01_heldout_reread.py \
    --adapters-dir $RES/adapters_confirm --rows "$RES/confirm_[0-9]*[0-9]/2*.json" \
    --seeds $SEEDS --cell $c --n-states 1024 --out "$O/${c}_n1024.json" > "$O/${c}_n1024.log" 2>&1
  echo "$(date -u +%FT%TZ) reread $c rc=$?" >> "$O/run.log"
done
date -u +%FT%TZ > "$O/DONE"
