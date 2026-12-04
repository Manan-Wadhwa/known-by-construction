#!/usr/bin/env bash
# pull_file.sh <boxN> <remote_path> <local_path>: copy one file off a box in 400 KB slices,
# then check its sha256 against the box's. Prints "OK <bytes>" or "BAD"; never prints content.
set -u
B=$1; RP=$2; LP=$3; S=/tmp/claude-1000/s/985515973632/scratchpad
X=/home/manan/.claude/skills/marimo-pair/scripts/execute-code.sh
run() { MARIMO_TOKEN=$(cat $S/$B.token) bash $X --url "$(cat $S/$B.url)" -c "$1" 2>/dev/null | grep -v '^Warning'; }
meta=$(run "import hashlib,os;p='$RP';print('META',os.path.getsize(p),hashlib.sha256(open(p,'rb').read()).hexdigest())" | grep '^META')
size=$(echo "$meta" | cut -d' ' -f2); sha=$(echo "$meta" | cut -d' ' -f3)
[ -n "$size" ] || { echo "BAD no meta $RP"; exit 1; }
: > "$LP.part"; off=0; N=409600
while [ "$off" -lt "$size" ]; do
  run "import base64;f=open('$RP','rb');f.seek($off);print('B64',base64.b64encode(f.read($N)).decode())" | grep '^B64 ' | cut -c5- | base64 -d >> "$LP.part" || { echo "BAD slice $off"; exit 1; }
  off=$((off+N))
done
if [ "$(sha256sum "$LP.part" | cut -d' ' -f1)" = "$sha" ]; then mv "$LP.part" "$LP"; echo "OK $size $(basename $LP)"; else echo "BAD sha $(basename $LP)"; exit 1; fi
