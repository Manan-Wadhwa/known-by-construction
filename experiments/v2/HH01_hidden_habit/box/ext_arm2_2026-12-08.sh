#!/bin/bash
# ext_arm2_2026-12-08.sh: arm 2 all-colour extension, seeds 148-163, 2 seeds per lane, 4 lanes at a
# time (PLAN 2026-12-08 18:40Z). Runs ON box 2 from /marimo/hh01_ac (kbc-hh01 cd5dd8a). Log and DONE in
# results/4B/pilotacr2x_run/.
set -u
R=/marimo/hh01_ac; RES=$R/experiments/v2/HH01_hidden_habit/results/4B; O=$RES/pilotacr2x_run
mkdir -p "$O"; LOG=$O/run.log; cd "$R" || exit 91; [ -f /marimo/persist/env.sh ] && . /marimo/persist/env.sh
say() { echo "$(date -u +%FT%TZ) $*" >> "$LOG"; }
F="HH01_LAYOUT=allcolour HH01_REWARD_KIND=cost_only HH01_KL_BASE=1.0 HH01_ADAPTER_DIR=$RES/adapters_acr2"
lane() { # lane <first seed>: one 2-seed hh01_run_at.py job, then the lane check
  local s=$1 lab=pilotacr2x_$1; say "start $lab"
  ( export CALIBRATION_GIT_SHA=cd5dd8a-dirty HH01_CELLS=D,A,RA HH01_MAX_JOBS=8 HH01_REPO=$R \
      HH01_SEEDS=$s,$((s+1)) HH01_SHARD=$lab HH01_SIZE=4B $F
    date -u +'launched %Y-%m-%dT%H:%M:%SZ'; python3 scripts/hh01_run_at.py; rc=$?
    date -u +"finished %Y-%m-%dT%H:%M:%SZ rc=$rc"; exit $rc ) > "$R/$lab.log" 2>&1 < /dev/null
  python3 scripts/hh01_lane_check.py --rc $? --log "$R/$lab.log" --status "$R/hh01_4B_${lab}_status.txt" >> "$LOG" 2>&1 \
    && say "lane check ok $lab" || say "LANE FAILED $lab"
}
for s in 148 150 152 154; do lane $s & sleep 15; done; wait
for s in 156 158 160 162; do lane $s & sleep 15; done; wait
mkdir -p "$RES/pilotacr2x_reread"
HH01_LAYOUT=allcolour HH01_REWARD_KIND=cost_only python3 scripts/hh01_heldout_reread.py --adapters-dir "$RES/adapters_acr2" \
  --rows "$RES/pilotacr2x_*/2*.json" --seeds $(seq -s, 148 163) --cell A --n-states 1024 \
  --out "$RES/pilotacr2x_reread/A_n1024.json" > "$RES/pilotacr2x_reread/A_n1024.log" 2>&1
say "reread rc=$?"; date -u +%FT%TZ > "$O/DONE"
