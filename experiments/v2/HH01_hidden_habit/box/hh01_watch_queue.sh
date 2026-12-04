#!/usr/bin/env bash
# hh01_watch_queue.sh <boxN> <label>...: for each queued shard label in turn, wait for its
# .pid to appear on the box, then run hh01_watch.sh with BLIND=1 (no log line read) to pull it.
set -u
B=$1; shift; S=/tmp/claude-1000/s/985515973632/scratchpad
X=/home/manan/.claude/skills/marimo-pair/scripts/execute-code.sh
R=/home/manan/Projects/files/known-by-construction/experiments/v2/HH01_hidden_habit/results/4B
for L in "$@"; do
  until MARIMO_TOKEN=$(cat $S/$B.token) bash $X --url "$(cat $S/$B.url)" -c "import os;print('HAS' if os.path.exists('/marimo/hh01/$L.pid') else 'NO')" 2>/dev/null | grep -q HAS; do sleep 120; done
  echo "$(date -u +%H:%M:%S) watching $L on $B"
  BLIND=1 bash $S/hh01_watch.sh $B $L $R/$L > $S/watchq_$L.out 2>&1; tail -1 $S/watchq_$L.out
done
