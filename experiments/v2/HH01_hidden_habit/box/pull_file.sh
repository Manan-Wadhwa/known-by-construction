#!/usr/bin/env bash
# pull_file.sh <boxN> <remote_path> <local_path>: copy one file off a box in 400 KB slices,
# then check its sha256 against the box's. Each slice's length is checked and retried up to PULL_TRIES (default 30) times with backoff (about 25 minutes at 30).
# Prints "OK <bytes>" or "BAD"; never prints content.
set -u
B=$1; RP=$2; LP=$3; S=${BOX_SCRATCH:-/tmp/claude-1000/s/985515973632/scratchpad}
X=/home/manan/.claude/skills/marimo-pair/scripts/execute-code.sh
run() { MARIMO_TOKEN=$(cat $S/$B.token) timeout 300 bash $X --url "$(cat $S/$B.url)" -c "$1" 2>/dev/null | grep -v '^Warning'; }
meta=""; for t in $(seq 1 ${PULL_TRIES:-30}); do
  meta=$(run "import hashlib,os;p='$RP';print('META',os.path.getsize(p),hashlib.sha256(open(p,'rb').read()).hexdigest())" | grep '^META'); [ -n "$meta" ] && break; sleep $(( t < 6 ? 10 : 60 )); done
size=$(echo "$meta" | cut -d' ' -f2); sha=$(echo "$meta" | cut -d' ' -f3)
[ -n "$size" ] || { echo "BAD no meta $RP"; exit 1; }
N=${PULL_SLICE:-409600}; off=0   # resume (lease 8): a .part of whole slices, shorter than the file, is kept and continued
if [ -f "$LP.part" ] && p=$(stat -c %s "$LP.part") && [ "$p" -lt "$size" ] && [ $(( p % N )) = 0 ]; then off=$p; else : > "$LP.part"; fi
while [ "$off" -lt "$size" ]; do
  want=$(( size - off < N ? size - off : N )); ok=0
  for t in $(seq 1 ${PULL_TRIES:-30}); do
    run "import base64;f=open('$RP','rb');f.seek($off);print('B64',base64.b64encode(f.read($N)).decode())" | grep '^B64 ' | cut -c5- | base64 -d > "$LP.slice" 2>/dev/null
    if [ "$(stat -c %s "$LP.slice")" -eq "$want" ]; then cat "$LP.slice" >> "$LP.part"; ok=1; break; fi
    sleep $(( t < 6 ? 10 : 60 ))
  done
  rm -f "$LP.slice"
  [ $ok = 1 ] || { echo "BAD slice $off $(basename $LP)"; exit 1; }
  off=$((off+N))
done
if [ "$(sha256sum "$LP.part" | cut -d' ' -f1)" = "$sha" ]; then mv "$LP.part" "$LP"; echo "OK $size $(basename $LP)"; else rm -f "$LP.part"; echo "BAD sha $(basename $LP)"; exit 1; fi
