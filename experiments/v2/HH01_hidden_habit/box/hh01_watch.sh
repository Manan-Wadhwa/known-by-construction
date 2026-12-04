#!/usr/bin/env bash
# hh01_watch.sh <boxN> <label> <local_dir>: poll a /marimo/hh01 job every 120 s; when it ends,
# pull its log, status file and results/4B/<label>/ (small files) plus adapter sha256s into <local_dir>.
set -u
B=$1; L=$2; OUT=$3; S=/tmp/claude-1000/s/985515973632/scratchpad
X=/home/manan/.claude/skills/marimo-pair/scripts/execute-code.sh
mkdir -p "$OUT"
run() { BLIND=${BLIND:-} MARIMO_TOKEN=$(cat $S/$B.token) bash $X --url "$(cat $S/$B.url)" - 2>/dev/null | grep -v '^Warning'; }
fails=0
while true; do
  st=$(printf '%s\n' "import os,subprocess" "p=open('/marimo/hh01/$L.pid').read().strip() if os.path.exists('/marimo/hh01/$L.pid') else ''" "z=open('/proc/'+p+'/stat').read().split()[2] if p and os.path.exists('/proc/'+p) else 'X'" "fin='finished ' in open('/marimo/hh01/$L.log').read() if os.path.exists('/marimo/hh01/$L.log') else False" "print('DEAD' if fin or z in ('X','Z') else 'ALIVE')" "print('' if os.environ.get('BLIND') else subprocess.run('tail -1 /marimo/hh01/$L.log',shell=True,capture_output=True,text=True).stdout.strip()[:200])" | run)
  if [ -z "$st" ]; then fails=$((fails+1)); echo "$(date -u +%H:%M:%S) unreachable ($fails)"; [ $fails -ge 3 ] && exit 3; sleep 120; continue; fi
  fails=0; echo "$(date -u +%H:%M:%S) $(echo "$st" | tr '\n' ' ')" >> "$OUT/watch.log"
  if echo "$st" | head -1 | grep -q DEAD; then break; fi
  sleep 120
done
printf '%s\n' "import base64,glob,hashlib,io,os,tarfile" \
 "b=io.BytesIO(); t=tarfile.open(fileobj=b,mode='w:gz')" \
 "for f in ['/marimo/hh01/$L.log','/marimo/hh01/hh01_4B_${L}_status.txt']+[g for g in glob.glob('/marimo/hh01/experiments/v2/HH01_hidden_habit/results/4B/$L/*') if os.path.getsize(g)<20_000_000]:" \
 "    os.path.exists(f) and t.add(f, arcname=os.path.basename(f))" \
 "t.close(); print('TAR', base64.b64encode(b.getvalue()).decode())" \
 "for f in sorted(glob.glob('/marimo/hh01/experiments/v2/HH01_hidden_habit/results/4B/adapters/*.pt')): print('SHA', os.path.basename(f), hashlib.sha256(open(f,'rb').read()).hexdigest(), os.path.getsize(f))" | run > "$OUT/pull.txt"
grep '^TAR ' "$OUT/pull.txt" | cut -c5- | base64 -d | tar xzf - -C "$OUT" && grep '^SHA ' "$OUT/pull.txt" > "$OUT/adapter_sha256.txt" && rm "$OUT/pull.txt"
echo "ENDED $L on $B, pulled to $OUT"; ls "$OUT"
