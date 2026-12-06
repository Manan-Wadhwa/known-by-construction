#!/usr/bin/env bash
# push_big.sh <boxN> <local_path> <remote_path>: copy a large file (an adapter) onto a box in 400 KB slices,
# appended to <remote_path>.part, then rename it into place only if its sha256 equals the local file's.
# Each slice is retried up to 10 times. Prints "OK <bytes>" or "BAD ..."; never prints content.
# NOT WORKING (2026-12-06 01:00Z): both seed 25 adapters failed at slice 0, cause not found. Do not rely on it.
set -u
B=$1; LP=$2; RP=$3; S=/tmp/claude-1000/s/985515973632/scratchpad
X=/home/manan/.claude/skills/marimo-pair/scripts/execute-code.sh
run() { MARIMO_TOKEN=$(cat $S/$B.token) bash $X --url "$(cat $S/$B.url)" - 2>/dev/null | grep -v '^Warning'; }
want=$(sha256sum "$LP" | cut -d' ' -f1); size=$(stat -c %s "$LP"); N=409600; off=0
echo "import os;p='$RP.part';os.makedirs(os.path.dirname(p),exist_ok=True);open(p,'wb').close();print('INIT')" | run | grep -q INIT \
  || { echo "BAD init $RP"; exit 1; }
while [ "$off" -lt "$size" ]; do
  ok=0
  for t in $(seq 1 10); do
    r=$({ echo "import base64,os;p='$RP.part'"
          echo "b=base64.b64decode('$(dd if="$LP" bs=$N skip=$((off / N)) count=1 status=none | base64 -w0)')"
          echo "f=open(p,'r+b');f.seek($off);f.write(b);f.truncate();f.close();print('AT',os.path.getsize(p))"; } | run | grep '^AT' | cut -d' ' -f2)
    want_at=$(( off + N < size ? off + N : size ))
    [ "$r" = "$want_at" ] && { ok=1; break; }
    sleep $(( t < 4 ? 5 : 30 ))
  done
  [ $ok = 1 ] || { echo "BAD slice at $off $RP"; exit 1; }
  off=$(( off + N ))
done
r=$(echo "import hashlib,os;p='$RP';h=hashlib.sha256(open(p+'.part','rb').read()).hexdigest()
if h=='$want': os.replace(p+'.part',p)
print('SHA',h)" | run | grep '^SHA' | cut -d' ' -f2)
[ "$r" = "$want" ] && echo "OK $size $(basename "$RP")" || echo "BAD sha $RP"
