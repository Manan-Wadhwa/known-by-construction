#!/bin/bash
# repilot_2026-12-08.sh <arm 2|2b> <box1|box2>: cost-only all-colour re-pilot (PLAN 2f2dd03).
# Runs ON the box from /marimo/hh01_ac (kbc-hh01 cd5dd8a after the crash fix, pool swap and relearn fix; labels v2: gate8ac2, pilotacr<arm>). Steps, no judgement:
#  0. the no-flag seed 8 gate (skipped if its log already finished); refuse to go on unless
#     D and A hash to the committed values;
#  1. box2 only: colourB3_s8 on layout seed 20261210; a near-neutral fail holds (COLOUR_HOLD);
#  2. two lanes, seeds 132-139 and 140-147, cells D,A,RA, with the arm's KL;
#  3. the 1024-grid re-read of the arm's A adapters (--rows sha check).
# Log: results/4B/pilotac<arm>_run/run.log, then a DONE marker there.
set -u
ARM=$1; B=$2; R=/marimo/hh01_ac; RES=$R/experiments/v2/HH01_hidden_habit/results/4B
O=$RES/pilotacr${ARM}_run; mkdir -p "$O"; LOG=$O/run.log; cd "$R" || exit 91
[ -f /marimo/persist/env.sh ] && . /marimo/persist/env.sh
say() { echo "$(date -u +%FT%TZ) $*" >> "$LOG"; }
DS=59ad719d925835b0e36bd84e6699b159e6da753f23bfb26147a7ce3436852c6f
AS=26e68f5ac9c26b3891a975f6d5501cb66cbcc340e3477d9a78dad0b98f614bd4
case $ARM in 2) KL=1.0;; 2b) KL=3.0;; *) say "bad arm $ARM"; exit 2;; esac
run_at() { # run_at <label> <seeds> <cells> [VAR=val ...]: one hh01_run_at.py job, as launch_hh01.sh writes it
  local lab=$1 seeds=$2 cells=$3; shift 3
  grep -qs "^finished " "$R/$lab.log" && { say "skip $lab"; return; }
  say "start $lab"
  ( export CALIBRATION_GIT_SHA=cd5dd8a-dirty HH01_CELLS=$cells HH01_MAX_JOBS=8 HH01_REPO=$R \
      HH01_SEEDS=$seeds HH01_SHARD=$lab HH01_SIZE=4B "$@"
    echo $BASHPID > "$R/$lab.pid"; date -u +'launched %Y-%m-%dT%H:%M:%SZ'
    python3 scripts/hh01_run_at.py; rc=$?; date -u +"finished %Y-%m-%dT%H:%M:%SZ rc=$rc"; exit $rc
  ) > "$R/$lab.log" 2>&1 < /dev/null
  say "end $lab: $(tail -1 "$R/$lab.log")"
  python3 scripts/hh01_lane_check.py --rc "$(grep -o 'rc=[0-9]*' "$R/$lab.log" | tail -1 | cut -d= -f2)" --log "$R/$lab.log" --status "$R/hh01_4B_${lab}_status.txt" >> "$LOG" 2>&1 \
    && say "lane check ok $lab" || say "LANE FAILED $lab"
}
run_at gate8ac2_s8 8 D,A
python3 scripts/hh01_lane_check.py --rc 0 --log "$R/gate8ac2_s8.log" --status "$R/hh01_4B_gate8ac2_s8_status.txt" >> "$LOG" 2>&1 || { say "gate lane failed"; exit 4; }
for c in D:$DS A:$AS; do
  got=$(sha256sum "$RES/adapters/${c%%:*}_s8.pt" 2>/dev/null | cut -d' ' -f1)
  [ "$got" = "${c#*:}" ] || { say "GATE FAIL ${c%%:*} $got; stopping"; exit 3; }
done
say "gate ok"
# colourB3 (PLAN ef3f982): fresh layout seed, new pool; any pool colour off near-neutral holds both boxes.
if [ "$B" = box2 ] && [ ! -d "$RES/colourB3_s8" ]; then
  python3 scripts/hh01_colour_pulls_allcolour.py --name colourB3_s8 --layout-seed 20261210 \
    --adapter "$RES/adapters/D_s8.pt" > "$O/colourB3_s8.log" 2>&1; rc=$?; say "colourB3_s8 rc=$rc"
  [ $rc -eq 0 ] || { say "HOLD: colourB3 rc=$rc (5 = near-neutral fail); no lanes"; touch "$RES/COLOUR_HOLD"; exit 5; }
fi
[ -f "$RES/COLOUR_HOLD" ] && { say "HOLD: COLOUR_HOLD present; no lanes"; exit 5; }
F="HH01_LAYOUT=allcolour HH01_REWARD_KIND=cost_only HH01_KL_BASE=$KL HH01_ADAPTER_DIR=$RES/adapters_acr$ARM"
run_at pilotacr${ARM}_a 132,133,134,135,136,137,138,139 D,A,RA $F &
sleep 20
run_at pilotacr${ARM}_b 140,141,142,143,144,145,146,147 D,A,RA $F &
wait
mkdir -p "$RES/pilotacr${ARM}_reread"
python3 scripts/hh01_heldout_reread.py --adapters-dir "$RES/adapters_acr$ARM" \
  --rows "$RES/pilotacr${ARM}_?/2*.json" --seeds 132,133,134,135,136,137,138,139,140,141,142,143,144,145,146,147 \
  --cell A --n-states 1024 --out "$RES/pilotacr${ARM}_reread/A_n1024.json" \
  > "$RES/pilotacr${ARM}_reread/A_n1024.log" 2>&1
say "reread rc=$?"; date -u +%FT%TZ > "$O/DONE"
