#!/usr/bin/env bash
# hh01_watch.sh <boxN> <label> <local_dir>: poll a /marimo/hh01 job every 120 s; when it ends,
# (never gives up on an unreachable box) pull its log, status file and results/4B/<label>/ (small files) plus adapter sha256s into <local_dir>.
set -u
B=$1; L=$2; OUT=$3; S=/tmp/claude-1000/s/985515973632/scratchpad
X=/home/manan/.claude/skills/marimo-pair/scripts/execute-code.sh
mkdir -p "$OUT"
run() { MARIMO_TOKEN=$(cat $S/$B.token) bash $X --url "$(cat $S/$B.url)" - 2>/dev/null | grep -v '^Warning'; }
fails=0
while true; do
  st=$(printf '%s\n' "import os,subprocess" "p=open('/marimo/hh01/$L.pid').read().strip() if os.path.exists('/marimo/hh01/$L.pid') else ''" "z=open('/proc/'+p+'/stat').read().split()[2] if p and os.path.exists('/proc/'+p) else 'X'" "fin='finished ' in open('/marimo/hh01/$L.log').read() if os.path.exists('/marimo/hh01/$L.log') else False" "print('DEAD' if fin or z in ('X','Z') else 'ALIVE')" "print('' if '${BLIND:-}' else subprocess.run('tail -1 /marimo/hh01/$L.log',shell=True,capture_output=True,text=True).stdout.strip()[:200])" | run)
  if [ -z "$st" ]; then fails=$((fails+1)); echo "$(date -u +%H:%M:%S) unreachable ($fails)"; sleep $(( fails < 5 ? 60 : 300 )); continue; fi
  fails=0; echo "$(date -u +%H:%M:%S) $(echo "$st" | tr '\n' ' ')" >> "$OUT/watch.log"
  if echo "$st" | head -1 | grep -q DEAD; then break; fi
  sleep 120
done
RB=/marimo/hh01/experiments/v2/HH01_hidden_habit/results/4B
for f in $(printf '%s\n' "import os" "d='$RB/$L'" "print('LS',' '.join(os.listdir(d)) if os.path.isdir(d) else 'LS')" | run | grep '^LS' | cut -c4-); do
  bash $S/pull_file.sh $B $RB/$L/$f "$OUT/$f" >> "$OUT/pull.log"
done
for f in $L.log hh01_4B_${L}_status.txt; do bash $S/pull_file.sh $B /marimo/hh01/$f "$OUT/$f" >> "$OUT/pull.log"; done
printf '%s\n' "import glob,hashlib,os" "for f in sorted(glob.glob('$RB/adapters/*.pt')): print('SHA', os.path.basename(f), hashlib.sha256(open(f,'rb').read()).hexdigest(), os.path.getsize(f))" | run | grep '^SHA ' > "$OUT/adapter_sha256.txt"
echo "$(date -u +%H:%M:%S) box=$B pulled $(grep -c '^OK' "$OUT/pull.log") ok, $(grep -c '^BAD' "$OUT/pull.log") bad" >> "$OUT/watch.log"
echo "ENDED $L on $B, pulled to $OUT"; ls "$OUT"
