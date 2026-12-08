#!/bin/bash
# lease6_queue_2026-12-08.sh <box1|box2>: the lease 6 overnight queue (PLAN 2026-12-08 about 19:00Z).
# Runs ON the box from /marimo/hh01_ac (kbc-hh01 cd5dd8a). Steps: the seed 8 hash gate; box1 only,
# colourC1-4; arm 2 all-colour extension lanes of 2 seeds, 4 at a time; the 1024 re-read with the
# layout flags; DONE. Log: results/4B/lead6_<box>/run.log. A finished lane is skipped on a rerun.
set -u
B=$1; R=/marimo/hh01_ac; RES=$R/experiments/v2/HH01_hidden_habit/results/4B; O=$RES/lead6_$B
mkdir -p "$O"; LOG=$O/run.log; cd "$R" || exit 91; . /marimo/persist/env.sh
say() { echo "$(date -u +%FT%TZ) $*" >> "$LOG"; }
case $B in box1) W1="156 158 160 162"; W2="172 174 176 178";; box2) W1="148 150 152 154"; W2="164 166 168 170";; *) exit 2;; esac
run_at() { # run_at <label> <seeds> <cells> [VAR=val ...]: one hh01_run_at.py job, then the lane check
  local lab=$1 seeds=$2 cells=$3; shift 3
  grep -qs "^finished .* rc=0" "$R/$lab.log" && { say "skip $lab"; return 0; }
  say "start $lab"
  ( export CALIBRATION_GIT_SHA=cd5dd8a-dirty HH01_CELLS=$cells HH01_MAX_JOBS=8 HH01_REPO=$R \
      HH01_SEEDS=$seeds HH01_SHARD=$lab HH01_SIZE=4B "$@"
    date -u +'launched %Y-%m-%dT%H:%M:%SZ'; python3 scripts/hh01_run_at.py; rc=$?
    date -u +"finished %Y-%m-%dT%H:%M:%SZ rc=$rc"; exit $rc ) > "$R/$lab.log" 2>&1 < /dev/null
  python3 scripts/hh01_lane_check.py --rc $? --log "$R/$lab.log" --status "$R/hh01_4B_${lab}_status.txt" >> "$LOG" 2>&1 \
    && { say "lane check ok $lab"; return 0; } || { say "LANE FAILED $lab"; return 1; }
}
run_at gate8l6_$B 8 D,A || { say "gate lane failed; stopping"; exit 4; }
for c in D:59ad719d925835b0e36bd84e6699b159e6da753f23bfb26147a7ce3436852c6f A:26e68f5ac9c26b3891a975f6d5501cb66cbcc340e3477d9a78dad0b98f614bd4; do
  got=$(sha256sum "$RES/adapters/${c%%:*}_s8.pt" | cut -d' ' -f1)
  [ "$got" = "${c#*:}" ] || { say "GATE FAIL ${c%%:*} $got; stopping"; exit 3; }
done; say "gate ok"
if [ "$B" = box1 ]; then mkdir -p "$RES/colourC_run"
  for i in 1 2 3 4; do [ -d "$RES/colourC${i}_s8" ] && continue
    python3 scripts/hh01_colour_pulls_allcolour.py --name colourC${i}_s8 --layout-seed $((20261300+i)) --n 2048 \
      --adapter "$RES/adapters/D_s8.pt" > "$RES/colourC_run/colourC$i.log" 2>&1; say "colourC$i rc=$? (5 = near-neutral flag; descriptive, no bar)"
  done; fi
F="HH01_LAYOUT=allcolour HH01_REWARD_KIND=cost_only HH01_KL_BASE=1.0 HH01_ADAPTER_DIR=$RES/adapters_acr2"
for W in "$W1" "$W2"; do
  for s in $W; do run_at pilotacr2x_$s $s,$((s+1)) D,A,RA $F & sleep 15; done; wait
done
mkdir -p "$O/reread"; S=$(for W in $W1 $W2; do echo $W $((W+1)); done | tr ' ' '\n' | sort -n | paste -sd,)
HH01_LAYOUT=allcolour HH01_REWARD_KIND=cost_only python3 scripts/hh01_heldout_reread.py --adapters-dir "$RES/adapters_acr2" \
  --rows "$RES/pilotacr2x_*/2*.json" --seeds $S --cell A --n-states 1024 \
  --out "$O/reread/A_n1024.json" > "$O/reread/A_n1024.log" 2>&1; say "reread rc=$? seeds $S"
date -u +%FT%TZ > "$O/DONE"
