#!/bin/bash
# gate_pools_2026-12-09.sh <box1|box2>: outcome-blind seed 8 gates (D, A) for both pool branches
# (PLAN f3fc887 item 4; overseer 2026-12-09): pool (b) from /marimo/hh01_pb (kbc-hh01 68f218c), then
# pool (c) from /marimo/hh01_pc (d388416). The driver's own smoke runs first in each lane. Only the
# adapter sha256s are written (results/4B/gate8<t>hash_<box>/sha256.txt). Then the lease-7 1024 re-reads
# rerun with the corrected --rows globs (the 07:52Z/08:41Z runs matched no file).
set -u
B=$1; . /marimo/persist/env.sh
F2="HH01_LAYOUT=allcolour HH01_REWARD_KIND=cost_only HH01_KL_BASE=1.0 HH01_LEASH=second_adapter HH01_RELEARN=fixed"
for t in pb pc; do
  R=/marimo/hh01_$t; RES=$R/experiments/v2/HH01_hidden_habit/results/4B; lab=gate8${t}_$B
  H=$RES/gate8${t}hash_$B; mkdir -p "$H"; LOG=$H/run.log
  echo "$(date -u +%FT%TZ) start $lab" >> "$LOG"
  ( cd "$R"; export CALIBRATION_GIT_SHA=$(cat .sync_sha) HH01_CELLS=D,A HH01_MAX_JOBS=8 HH01_REPO=$R \
      HH01_SEEDS=8 HH01_SHARD=$lab HH01_SIZE=4B HH01_ADAPTER_DIR=$RES/adapters_gate $F2
    date -u +'launched %Y-%m-%dT%H:%M:%SZ'; env $F2 python3 scripts/hh01_run_at.py; rc=$?
    date -u +"finished %Y-%m-%dT%H:%M:%SZ rc=$rc"; exit $rc ) > "$R/$lab.log" 2>&1 < /dev/null
  rc=$?; echo "$(date -u +%FT%TZ) $lab rc=$rc" >> "$LOG"
  ( cd "$RES/adapters_gate" && sha256sum D_s8.pt A_s8.pt ) > "$H/sha256.txt" 2>> "$LOG"
done
NB=/marimo/hh01_nb; AC=/marimo/hh01_ac; O=$AC/experiments/v2/HH01_hidden_habit/results/4B/lead7_$B
case $B in box1) PC="180,181,182,183,184,185,186,187"; AK="196,197,198,199,200,201,202,203"; W2="148,149,150,151,152,153,172,173,174,175,176,177";;
           box2) PC="188,189,190,191,192,193,194,195"; AK="204,205,206,207,208,209,210,211"; W2="154,155,164,165,166,167,168,169,170,171,178,179";; esac
rr() { # rr <tree> <adapters> <label glob> <seeds> <out>
  ( cd $1; HH01_LAYOUT=allcolour HH01_REWARD_KIND=cost_only python3 scripts/hh01_heldout_reread.py --adapters-dir $1/experiments/v2/HH01_hidden_habit/results/4B/$2 \
    --rows "$1/experiments/v2/HH01_hidden_habit/results/4B/$3/2*.json" --seeds $4 --cell A --n-states 1024 --out "$O/reread/$5.json" ) > "$O/reread/$5.log" 2>&1
  echo "$(date -u +%FT%TZ) reread2 $5 rc=$?" >> "$O/run.log"
}
mkdir -p "$O/reread"
rr $AC adapters_acr2 'pilotacr2x_[0-9]*[0-9]' $W2 A_n1024
rr $NB adapters_pc 'pcpilot_[0-9]*[0-9]' $PC pc_A_n1024
rr $NB adapters_ak 'allkinds_[0-9]*[0-9]' $AK ak_A_n1024
date -u +%FT%TZ > "$O/DONE2"
