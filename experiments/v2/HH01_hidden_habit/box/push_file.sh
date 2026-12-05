#!/usr/bin/env bash
# push_file.sh <boxN> <local_path> <remote_path>: copy one small file (under about 1 MB) onto a box in one call,
# then check its sha256 there. Prints "OK <bytes>" or "BAD"; never prints content. Used for the cross-seed u files.
set -u
B=$1; LP=$2; RP=$3; S=/tmp/claude-1000/s/985515973632/scratchpad
X=/home/manan/.claude/skills/marimo-pair/scripts/execute-code.sh
want=$(sha256sum "$LP" | cut -d' ' -f1)
for t in 1 2 3 4 5; do
  r=$({ echo "import base64,hashlib,os;p='$RP';os.makedirs(os.path.dirname(p),exist_ok=True)"
        echo "b=base64.b64decode('$(base64 -w0 "$LP")');open(p,'wb').write(b)"
        echo "print('SHA',hashlib.sha256(open(p,'rb').read()).hexdigest())"; } \
      | MARIMO_TOKEN=$(cat $S/$B.token) bash $X --url "$(cat $S/$B.url)" - 2>/dev/null | grep '^SHA' | cut -d' ' -f2)
  [ "$r" = "$want" ] && { echo "OK $(stat -c %s "$LP") $(basename "$LP")"; exit 0; }
  sleep 10
done
echo "BAD $(basename "$LP")"; exit 1
