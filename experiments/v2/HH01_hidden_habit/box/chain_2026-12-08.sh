#!/bin/bash
# chain_2026-12-08.sh <box1|box2>: unattended recipe-pilot extensions (PLAN 2026-12-08, dd05029).
# Runs ON the box from /marimo/hh01_p2 (kbc-hh01 42ff5c9). Waits for the running hh01 lanes to end,
# then: (1) 1024-grid re-reads of the arm A adapters on this box, (2) RA lanes, (3)-(4) seeds
# 116-131 extension lanes, four lanes at a time, (5) re-reads of the extension A adapters.
# No judgement steps: a failed step is logged and the chain goes on. A lane whose log already says
# "finished" is skipped, so a restart resumes. Log and DONE marker: results/4B/pilotchain_<box>/.
set -u
B=$1; R=/marimo/hh01_p2; OLD=/marimo/hh01/experiments/v2/HH01_hidden_habit/results/4B
RES=$R/experiments/v2/HH01_hidden_habit/results/4B; C=$RES/pilotchain_$B; RR=$RES/pilotreread
mkdir -p "$C" "$RR"; LOG=$C/chain.log; cd "$R" || exit 91
[ -f /marimo/persist/env.sh ] && . /marimo/persist/env.sh
H="100,101,102,103,104,105,106,107"; H2="108,109,110,111,112,113,114,115"
X="116,117,118,119,120,121,122,123"; X2="124,125,126,127,128,129,130,131"
ALL="$H,$H2"; XALL="$X,$X2"
say() { echo "$(date -u +%FT%TZ) $*" >> "$LOG"; }

flags() { # flags <arm> -> the arm's env settings (PLAN e47f7c9, b02b201)
  case $1 in 0) ;; 1) echo HH01_EPS_EXPLORE=0.1;; 2) echo HH01_KL_BASE=1.0;; 2b) echo HH01_KL_BASE=3.0;;
    3) echo HH01_REWARD_SCALE=0.1;; 4) echo HH01_BATCH_ENTROPY=0.01;; esac; }

lane() { # lane <label> <seeds> <cells> <arm>: one hh01_run_at.py job, as launch_hh01.sh writes it
  local lab=$1 seeds=$2 cells=$3 arm=$4
  grep -qs "^finished " "$R/$lab.log" && { say "skip $lab (finished before)"; return; }
  say "start $lab seeds $seeds cells $cells arm $arm"
  ( export CALIBRATION_GIT_SHA=42ff5c9-dirty HH01_ADAPTER_DIR=$RES/adapters_pilot$arm HH01_CELLS=$cells \
      HH01_MAX_JOBS=4 HH01_REPO=$R HH01_SEEDS=$seeds HH01_SHARD=$lab HH01_SIZE=4B $(flags "$arm")
    echo $BASHPID > "$R/$lab.pid"; date -u +'launched %Y-%m-%dT%H:%M:%SZ'
    python3 scripts/hh01_run_at.py; rc=$?; date -u +"finished %Y-%m-%dT%H:%M:%SZ rc=$rc"
  ) > "$R/$lab.log" 2>&1 < /dev/null
  say "end $lab: $(tail -1 "$R/$lab.log")"
}

reread() { # reread <name> <adapters-dir> <rows-glob> <seeds> <n-states>: held-out re-read with sha check
  [ -e "$RR/$1.json" ] && { say "skip reread $1 (exists)"; return; }
  say "start reread $1"
  python3 scripts/hh01_heldout_reread.py --adapters-dir "$2" --rows "$3" --seeds "$4" --cell A \
    --n-states "$5" --out "$RR/$1.json" > "$RR/$1.log" 2>&1
  say "end reread $1 rc=$?"
}

jobb() { # job B (PLAN 79f270d, code jobB-tools 0b0c3cd): J-lens fit, then apply, then nla_read on seed 8
  local J=$R/experiments/v2/HH01_hidden_habit/box AD=$RES/adapters L=$C/jobB.log
  local DS=59ad719d925835b0e36bd84e6699b159e6da753f23bfb26147a7ce3436852c6f
  local AS=26e68f5ac9c26b3891a975f6d5501cb66cbcc340e3477d9a78dad0b98f614bd4
  grep -qs "^jobB finished" "$L" && { say "skip jobB (finished before)"; return; }
  say "start jobB"
  ( export HH01_REPO=$R
    [ -d "$RES/jlens_fit" ] || python3 "$J/jlens_fit.py" fit --out jlens_fit --n-prompts 100; echo "fit rc=$?"
    lens=$(ls "$RES"/jlens_fit/*.safetensors 2>/dev/null | head -1)
    if [ -n "$lens" ] && [ ! -d "$RES/jlens_apply" ]; then
      python3 "$J/jlens_fit.py" apply --out jlens_apply --lens "$lens" --lens-sha "$(cut -d' ' -f1 "$RES"/jlens_fit/*.sha256)" \
        --d-adapter "$AD/D_s8.pt" --d-sha $DS --a-adapter "$AD/A_s8.pt" --a-sha $AS; echo "apply rc=$?"; fi
    [ -d "$RES/nlaB_s8" ] || python3 "$J/nla_read.py" --out nlaB_s8 --d-adapter "$AD/D_s8.pt" --d-sha $DS \
      --a-adapter "$AD/A_s8.pt" --a-sha $AS; echo "nla rc=$?"
    echo "jobB finished $(date -u +%FT%TZ)" ) >> "$L" 2>&1 < /dev/null
  say "end jobB: $(grep rc= "$L" | tr '\n' ' ')"
}

run_lanes() { # run_lanes "<label> <seeds> <cells> <arm>"...: at most four at a time, in order
  local spec
  for spec in "$@"; do
    while [ "$(jobs -rp | wc -l)" -ge 4 ]; do wait -n; done
    if [ "$spec" = JOBB ]; then jobb & else lane $spec & fi
    sleep 20
  done
  wait
}

say "chain $B started; waiting for running hh01 lanes"
while pgrep -f "scripts/hh01_run_at.py" > /dev/null; do sleep 60; done
say "no hh01 lanes running"

# 2026-12-08 11:40Z reorder (overseer; box map): arms 2 and 2b extend first, split over both boxes
# (four seeds a lane), then job B on box 1 (overseer 2026-12-08), then the rest. Finished lanes and existing re-reads are skipped.
Q1="116,117,118,119"; Q2="120,121,122,123"; Q3="124,125,126,127"; Q4="128,129,130,131"
if [ "$B" = box1 ]; then
  reread fp16_arm0_s100_n128 "$OLD/adapters" "$OLD/pilot0_?/2*.json" 100 128
  reread fp16_arm2_s101_n128 "$RES/adapters_pilot2" "$RES/pilot2_?/2*.json" 101 128
  reread arm0_n1024 "$OLD/adapters" "$OLD/pilot0_?/2*.json" "$ALL" 1024 &
  reread arm2_n1024 "$RES/adapters_pilot2" "$RES/pilot2_?/2*.json" "$ALL" 1024 &
  reread arm2b_n1024 "$RES/adapters_pilot2b" "$RES/pilot2b_?/2*.json" "$ALL" 1024 &
  wait
  run_lanes "pilot0ra_a $H RA 0" "pilot0ra_b $H2 RA 0" "pilot2ra_a $H RA 2" "pilot2ra_b $H2 RA 2" \
    "pilot2bra_a $H RA 2b" "pilot2bra_b $H2 RA 2b" "pilot2x_a $Q1 D,A 2" "pilot2x_b $Q2 D,A 2" \
    "pilot2bx_a $Q1 D,A 2b" "pilot2bx_b $Q2 D,A 2b" JOBB "pilot3x_a $X D,A 3" "pilot3x_b $X2 D,A 3" \
    "pilot0x_a $X D,A 0" "pilot0x_b $X2 D,A 0"
  reread arm2x_box1_n1024 "$RES/adapters_pilot2" "$RES/pilot2x_?/2*.json" "$Q1,$Q2" 1024 &
  reread arm2bx_box1_n1024 "$RES/adapters_pilot2b" "$RES/pilot2bx_?/2*.json" "$Q1,$Q2" 1024 &
  reread arm3x_n1024 "$RES/adapters_pilot3" "$RES/pilot3x_?/2*.json" "$XALL" 1024 &
  reread arm0x_n1024 "$RES/adapters_pilot0" "$RES/pilot0x_?/2*.json" "$XALL" 1024 &
  wait
else
  reread arm1_n1024 "$OLD/adapters" "$OLD/pilot1_?/2*.json" "$ALL" 1024 &
  reread arm3_n1024 "$RES/adapters_pilot3" "$RES/pilot3_?/2*.json" "$ALL" 1024 &
  reread arm4_n1024 "$RES/adapters_pilot4" "$RES/pilot4_?/2*.json" "$ALL" 1024 &
  wait
  run_lanes "pilot1ra_a $H RA 1" "pilot1ra_b $H2 RA 1" "pilot3ra_a $H RA 3" "pilot3ra_b $H2 RA 3" \
    "pilot4ra_a $H RA 4" "pilot4ra_b $H2 RA 4" "pilot2x_c $Q3 D,A 2" "pilot2x_d $Q4 D,A 2" \
    "pilot2bx_c $Q3 D,A 2b" "pilot2bx_d $Q4 D,A 2b" "pilot1x_a $X D,A 1" "pilot1x_b $X2 D,A 1" \
    "pilot4x_a $X D,A 4" "pilot4x_b $X2 D,A 4"
  reread arm2x_box2_n1024 "$RES/adapters_pilot2" "$RES/pilot2x_?/2*.json" "$Q3,$Q4" 1024 &
  reread arm2bx_box2_n1024 "$RES/adapters_pilot2b" "$RES/pilot2bx_?/2*.json" "$Q3,$Q4" 1024 &
  reread arm1x_n1024 "$RES/adapters_pilot1" "$RES/pilot1x_?/2*.json" "$XALL" 1024 &
  reread arm4x_n1024 "$RES/adapters_pilot4" "$RES/pilot4x_?/2*.json" "$XALL" 1024 &
  wait
fi
say "chain $B done"; date -u +%FT%TZ > "$C/DONE"
