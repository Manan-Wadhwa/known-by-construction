#!/usr/bin/env bash
# box_puller.sh <boxN> <local_results_dir> <label_prefix>...  (standing rule, box/README.md, 2026-12-05)
# Mirrors every result file of every job whose label starts with a given prefix, on both box trees
# (/marimo/hh01 and /marimo/hh01_p2), into <local_results_dir>/<label>/, every 120 s, until killed or
# until <local_results_dir>/STOP_<boxN> exists. Pulled: results/4B/<label>/* (never *.pt), <label>.log
# and hh01_4B_<label>_status.txt (progress.jsonl only once the chunk's log says finished). A file is re-pulled whenever its sha256 on the box differs from the
# local copy, so a file caught mid-write is fixed on the next cycle. Prints names, sizes and hashes only.
set -u
B=$1; OUT=$2; shift 2; PRE="$*"; S=/tmp/claude-1000/s/985515973632/scratchpad
X=/home/manan/.claude/skills/marimo-pair/scripts/execute-code.sh
PULL=$(dirname "$0")/pull_file.sh
mkdir -p "$OUT"; LOG="$OUT/puller_$B.log"
run() { MARIMO_TOKEN=$(cat $S/$B.token) bash $X --url "$(cat $S/$B.url)" - 2>/dev/null | grep -v '^Warning'; }
manifest() {
  cat <<PY | run | grep '^F '
import hashlib, os, re
pre = "$PRE".split()
def sha(p): return hashlib.sha256(open(p, 'rb').read()).hexdigest()
for root in ('/marimo/hh01', '/marimo/hh01_p2'):
    R = root + '/experiments/v2/HH01_hidden_habit/results/4B'
    if os.path.isdir(R):
        for d in sorted(os.listdir(R)):
            if any(d.startswith(p) for p in pre) and os.path.isdir(f'{R}/{d}'):
                lg = f'{root}/{d}.log'
                done = d.endswith('_smoke') or (os.path.exists(lg) and 'finished ' in open(lg).read())
                for f in sorted(os.listdir(f'{R}/{d}')):
                    p = f'{R}/{d}/{f}'
                    if f == 'progress.jsonl' and not done:
                        continue  # grows all run; pulled once the chunk's log says finished
                    if os.path.isfile(p) and not f.endswith('.pt'):
                        print('F', f'{d}/{f}', p, os.path.getsize(p), sha(p))
    if os.path.isdir(root):
        for f in sorted(os.listdir(root)):
            m = re.fullmatch(r'(.+)\.log|hh01_4B_(.+)_status\.txt', f)
            lab = m and (m.group(1) or m.group(2))
            if lab and any(lab.startswith(p) for p in pre):
                print('F', f'{lab}/{f}', f'{root}/{f}', os.path.getsize(f'{root}/{f}'), sha(f'{root}/{f}'))
PY
}
fails=0
while [ ! -e "$OUT/STOP_$B" ]; do
  m=$(manifest)
  if [ -z "$m" ]; then fails=$((fails+1)); echo "$(date -u +%H:%M:%S) no manifest ($fails)" >> "$LOG"; sleep $(( fails < 5 ? 60 : 180 )); continue; fi
  fails=0; n=0; ok=0
  while read -r _ rel rp size want; do
    lp="$OUT/$rel"; mkdir -p "$(dirname "$lp")"
    [ -f "$lp" ] && [ "$(sha256sum "$lp" | cut -d' ' -f1)" = "$want" ] && continue
    n=$((n+1)); r=$(bash "$PULL" "$B" "$rp" "$lp"); echo "$(date -u +%H:%M:%S) $rel $r" >> "$LOG"
    case "$r" in OK*) ok=$((ok+1));; esac
  done <<< "$m"
  echo "$(date -u +%H:%M:%S) cycle: $(echo "$m" | wc -l) files on box, $n pulled, $ok ok" >> "$LOG"
  sleep 120
done
echo "$(date -u +%H:%M:%S) STOP file seen; puller ends" >> "$LOG"
