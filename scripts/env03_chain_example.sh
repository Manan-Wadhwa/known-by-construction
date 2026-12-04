#!/usr/bin/env bash
# interp_when_ready.sh <boxN> <wait_label> <smoke+interp args...>: wait for <wait_label> to end on the box, sync ENV03 (pinned), run the interp smoke, then the full interp if the smoke exits rc=0.
n=$1; wl=$2; shift 2; ARGS="$*"
S=/home/manan/.claude/jobs/d6f94cbe/tmp/boxes
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
EX=$REPO/.claude/skills/marimo-pair/scripts/execute-code.sh
state() { bash $EX --url "$(cat $S/box$n.url)" --token "$(cat $S/box$n.token)" - 2>/dev/null <<PY | grep -o "ST [a-zA-Z]*.*"
import os
p='/marimo/env03/$1.pid'; pid=open(p).read().strip() if os.path.exists(p) else ''
try: st=open('/proc/%s/stat'%pid).read().split(') ')[1].split()[0]
except Exception: st='gone'
rc=[l for l in open('/marimo/env03/$1.log',errors='replace').read().splitlines() if l.startswith('finished')] if os.path.exists('/marimo/env03/$1.log') else []
print('ST',st,rc[-1] if rc else 'norc')
PY
}
waitend() { for i in $(seq 1 400); do s=$(state $1); case "$s" in "ST R"*|"ST S"*|"ST D"*|"") sleep 30;; *) echo "$s"; return;; esac; done; echo "ST timeout"; }
echo "box$n: waiting for $wl: $(waitend $wl)"
# PIN: a clean, pinned worktree of this repo to sync from (was .claude/worktrees/env03-pin).
cd "${PIN:-$REPO}"
E=experiments/v2/ENV03_priced_word_world
export SYNC_DEST=/marimo/env03 MARIMO_URL="$(cat $S/box$n.url)" MARIMO_TOKEN_FILE=$S/box$n.token
bash scripts/sync_to_sandbox.sh $E/interp2.py $E/interp.py scripts/score_env03_interp2.py 2>&1 | grep -oE "SYNC_OK [^ ]+ [^ ]+ [0-9a-f]+|REFUSED.*|FAIL.*|MISSING.*"
ENV03_SCRIPT=interp2.py bash scripts/launch_env03.sh env03_interp2_smoke_b$n --smoke $ARGS --out $E/results/interp2_smoke 2>&1 | grep -E "launched|REFUSED|rror" | head -1
s=$(waitend env03_interp2_smoke_b$n); echo "box$n smoke: $s"
case "$s" in *"rc=0"*) ;; *) echo "box$n SMOKE FAILED, no full interp"; exit 1;; esac
ENV03_SCRIPT=interp2.py bash scripts/launch_env03.sh env03_interp2_b$n $ARGS --out $E/results/interp2 2>&1 | grep -E "launched|REFUSED|rror" | head -1
s=$(waitend env03_interp2_b$n); echo "box$n interp: $s"
