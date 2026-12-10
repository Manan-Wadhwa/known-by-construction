#!/usr/bin/env bash
# box_puller.sh <boxN> <local_results_dir> <label_prefix>...  (standing rule, box/README.md, 2026-12-05)
# Mirrors every result file of every job whose label starts with a given prefix, on both box trees
# (/marimo/hh01 and /marimo/hh01_p2), into <local_results_dir>/<label>/, every 120 s, until killed or
# until <local_results_dir>/STOP_<boxN> exists. Pulled: results/4B/<label>/* (never *.pt), <label>.log
# and hh01_4B_<label>_status.txt (progress.jsonl only once the chunk's log says finished). A file is re-pulled whenever its sha256 on the box differs from the
# local copy, so a file caught mid-write is fixed on the next cycle. Prints names, sizes and hashes only.
set -u
B=$1; OUT=$2; shift 2; PRE="$*"; S=${BOX_SCRATCH:-/tmp/claude-1000/s/985515973632/scratchpad}  # BOX_SCRATCH: the session scratchpad holding boxN.url/.token
X=/home/manan/.claude/skills/marimo-pair/scripts/execute-code.sh
PULL=$(dirname "$0")/pull_file.sh
mkdir -p "$OUT"; LOG="$OUT/puller_$B.log"
run() { MARIMO_TOKEN=$(cat $S/$B.token) timeout 600 bash $X --url "$(cat $S/$B.url)" - 2>/dev/null | grep -v '^Warning'; }
manifest() {
  cat <<PY | run | grep '^F '
import hashlib, os, re, subprocess
pre = "$PRE".split()
# Overseer 2026-12-10: smoke-lane residual npz wait until no hh01 job runs (nothing reads them; they held cycles open).
busy = subprocess.run(['pgrep', '-f', 'scripts/hh01_'], capture_output=True).returncode == 0
def sha(p): return hashlib.sha256(open(p, 'rb').read()).hexdigest()
for root in ('/marimo/hh01', '/marimo/hh01_p2', '/marimo/hh01_ac', '/marimo/hh01_r1', '/marimo/hh01_nb', '/marimo/hh01_pb', '/marimo/hh01_pc'):
    R = root + '/experiments/v2/HH01_hidden_habit/results/4B'
    if os.path.isdir(R):
        for d in sorted(os.listdir(R)):
            if any(d.startswith(p) for p in pre) and os.path.isdir(f'{R}/{d}'):
                lg = f'{root}/{d}.log'
                done = d.endswith('_smoke') or (os.path.exists(lg) and 'finished ' in open(lg).read())
                for f in sorted(os.listdir(f'{R}/{d}')):
                    p = f'{R}/{d}/{f}'
                    if d.endswith('_gz') and os.path.isdir(p):   # gzip copies, one folder per lane (overseer 2026-12-10)
                        for g in sorted(os.listdir(p)):
                            if os.path.isfile(f'{p}/{g}') and not g.endswith('.part'):
                                print('F', f'{d}/{f}/{g}', f'{p}/{g}', os.path.getsize(f'{p}/{g}'), sha(f'{p}/{g}'))
                        continue
                    if busy and os.path.isfile(p) and not f.endswith('.pt') and os.path.getsize(p) > 1000000:
                        continue  # big originals wait until no hh01 job runs; their gzip copies come first
                    if f == 'progress.jsonl' and not done:
                        continue  # grows all run; pulled once the chunk's log says finished
                    if busy and d.endswith('_smoke') and f.endswith('.npz'):
                        continue
                    if os.path.isfile(p) and (not f.endswith('.pt') or d.startswith('adapters_')):  # adapters: overseer 2026-12-09
                        print('F', f'{d}/{f}', p, os.path.getsize(p), sha(p))
    if os.path.isdir(root):
        for f in sorted(os.listdir(root)):
            m = re.fullmatch(r'(.+)\.log|hh01_4B_(.+)_status\.txt', f)
            lab = m and (m.group(1) or m.group(2))
            if lab and any(lab.startswith(p) for p in pre):
                print('F', f'{lab}/{f}', f'{root}/{f}', os.path.getsize(f'{root}/{f}'), sha(f'{root}/{f}'))
PY
}
# Heartbeat (2026-12-05, after a lid-close suspend left the pullers silent from 11:14Z to 13:21Z): every 60 s
# write the seconds since the last finished cycle to $OUT/heartbeat_$B. If 40 minutes pass with no finished
# cycle, or the clock jumped (a suspend), log OVERDUE or GAP and raise a desktop alert.
date +%s > "$OUT/lastcycle_$B"
( prev=$(date +%s)
  while kill -0 $$ 2>/dev/null && [ ! -e "$OUT/STOP_$B" ]; do
    sleep 60; now=$(date +%s); age=$(( now - $(cat "$OUT/lastcycle_$B") ))
    echo "$(date -u +%H:%M:%SZ) last cycle ${age}s ago" > "$OUT/heartbeat_$B"
    if [ $(( now - prev )) -gt 300 ]; then
      echo "$(date -u +%H:%M:%S) GAP $(( now - prev ))s between heartbeats (laptop asleep?)" >> "$LOG"
      notify-send -u critical "hh01 puller $B" "GAP $(( (now - prev) / 60 )) min: laptop was asleep; pulls resume now" 2>/dev/null
    fi
    if [ $age -gt 2400 ] && [ $(( age % 600 )) -lt 60 ]; then   # 40 min: an adapter cycle runs about 20 (critic)
      echo "$(date -u +%H:%M:%S) OVERDUE: no finished cycle for ${age}s" >> "$LOG"
      echo "$(date -u +%FT%TZ) OVERDUE: no finished cycle for ${age}s" >> "$OUT/ALARM_$B"   # overseer 2026-12-09
      notify-send -u critical "hh01 puller $B" "OVERDUE: no finished cycle for $(( age / 60 )) min" 2>/dev/null
    fi
    prev=$now
  done ) &
# Idle alarm (overseer, 2026-12-09, after both boxes sat idle about 2 hours unnoticed): every 5th cycle
# (about 10 min) ask the box how many hh01 jobs run and which log lines end with rc != 0. No job for
# 15 min, or a new rc != 0 line, appends to $OUT/ALARM_$B (which Claude's watcher waits on) and alerts.
status() {
  cat <<'PY' | run | grep -E '^(J|E) '
import glob, subprocess
n = subprocess.run("pgrep -fc 'scripts/hh01_'", shell=True, capture_output=True, text=True).stdout.strip() or "0"
print('J', n)
logs = glob.glob('/marimo/hh01_*/*.log') + glob.glob('/marimo/hh01_*/experiments/v2/HH01_hidden_habit/results/4B/*/run.log')
for f in logs:
    for line in open(f, errors='replace'):
        if 'rc=' in line and 'rc=0' not in line and 'rc=$' not in line:
            print('E', f.split('/marimo/')[1], line.strip()[:160])
PY
}
idle_since=0; cyc=0; touch "$OUT/seen_err_$B"
status | grep '^E ' >> "$OUT/seen_err_$B"  # old failures at start are known; only new ones alarm
alarm() { echo "$(date -u +%FT%TZ) $*" >> "$OUT/ALARM_$B"; echo "$(date -u +%H:%M:%S) ALARM $*" >> "$LOG"
  notify-send -u critical "hh01 $B" "$*" 2>/dev/null; }
check_idle() {
  st=$(status); [ -z "$st" ] && return
  j=$(echo "$st" | awk '$1=="J"{print $2}'); now=$(date +%s)
  if [ "${j:-0}" = 0 ]; then
    [ $idle_since = 0 ] && idle_since=$now
    [ $(( now - idle_since )) -ge 900 ] && [ ! -e "$OUT/idle_alarmed_$B" ] && { alarm "IDLE: no hh01 job for $(( (now - idle_since) / 60 )) min"; touch "$OUT/idle_alarmed_$B"; }
  else idle_since=0; rm -f "$OUT/idle_alarmed_$B"; fi
  echo "$st" | grep '^E ' | while read -r line; do
    grep -qxF "$line" "$OUT/seen_err_$B" || { echo "$line" >> "$OUT/seen_err_$B"; alarm "RC FAIL ${line#E }"; }
  done
}
# ungz (overseer 2026-12-10): for every pulled <x>_gz/<lane>/manifest.json, gunzip each <file>.gz into <lane>/<file>
# and keep it only if its sha256 equals the manifest's. A local copy that already matches is left alone.
ungz() {
  python3 - "$OUT" <<'PY' >> "$LOG" 2>&1
import glob, gzip, hashlib, json, os, sys, time
out = sys.argv[1]
for mp in sorted(glob.glob(f'{out}/*_gz/*/manifest.json')):
    d = os.path.dirname(mp); lane = os.path.basename(d)
    try:
        man = json.load(open(mp))
    except ValueError:
        continue
    for f, e in sorted(man.items()):
        dst, gzp = f'{out}/{lane}/{f}', f'{d}/{f}.gz'
        if os.path.exists(dst) and hashlib.sha256(open(dst, 'rb').read()).hexdigest() == e['sha256']:
            continue
        if not os.path.exists(gzp):
            continue
        try:
            raw = gzip.decompress(open(gzp, 'rb').read())
        except (OSError, EOFError):
            raw = b''
        ok = hashlib.sha256(raw).hexdigest() == e['sha256']
        if ok:
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            open(dst + '.part', 'wb').write(raw)
            os.replace(dst + '.part', dst)
        print(time.strftime('%H:%M:%S', time.gmtime()), 'GZ', 'OK' if ok else 'BAD sha', f'{lane}/{f}', len(raw))
PY
}
fails=0
while [ ! -e "$OUT/STOP_$B" ]; do
  m=$(manifest)
  if [ -z "$m" ]; then fails=$((fails+1)); echo "$(date -u +%H:%M:%S) no manifest ($fails)" >> "$LOG"; sleep $(( fails < 5 ? 60 : 180 )); continue; fi
  # Overseer 2026-12-09, after both boxes ended at about 15:34Z and the pullers hung on resid npz pulls. Order: small
  # files, then .npz (cap NPZ_PER_CYCLE, 30), then adapter .pt (at most PT_PER_CYCLE, 1, and none once the cycle has
  # run 5 min), read cells first: A, R1, then HS/RS/HA/RA, then the rest. A .pt whose sha is already local (a stacked
  # cell's .rl.pt equals its A or R1 file) is copied, not pulled. Each pull retries PULL_TRIES=6 times; 3 failed
  # pulls in a row end the cycle and raise ALARM, so a dead host can't hold a cycle open.
  fails=0; n=0; ok=0; nz=0; npt=0; bad=0; t0=$(date +%s); IDX="$OUT/pt_index_$B"; touch "$IDX"
  m=$( { echo "$m" | grep -E '^F [^/ ]*_gz/'; echo "$m" | grep -vE '\.(npz|pt) ' | grep -vE '^F [^/ ]*_gz/'; echo "$m" | grep -E '\.npz '
         for c in 'A_s' 'R1_s' '(HS|RS|HA|RA)_s' '.'; do echo "$m" | grep -E '\.pt ' | grep -E "/${c}[^/]* " ; done | awk '!seen[$0]++'; } | grep . )
  while read -r _ rel rp size want; do
    lp="$OUT/$rel"; mkdir -p "$(dirname "$lp")"
    [ -f "$lp" ] && [ "$(sha256sum "$lp" | cut -d' ' -f1)" = "$want" ] && continue
    case "$rel" in
      *.npz) nz=$((nz+1)); [ $nz -gt ${NPZ_PER_CYCLE:-30} ] && continue;;
      *.pt) src=$(awk -v w="$want" '$1==w{print $2; exit}' "$IDX")
            if [ -n "$src" ] && [ -f "$src" ] && cp "$src" "$lp" && [ "$(sha256sum "$lp" | cut -d' ' -f1)" = "$want" ]; then echo "$want $lp" >> "$IDX"; echo "$(date -u +%H:%M:%S) $rel COPY of $src" >> "$LOG"; continue; fi
            npt=$((npt+1)); { [ $npt -gt ${PT_PER_CYCLE:-1} ] || [ $(( $(date +%s) - t0 )) -gt 300 ]; } && continue;;
    esac
    n=$((n+1)); r=$(PULL_TRIES=6 bash "$PULL" "$B" "$rp" "$lp"); echo "$(date -u +%H:%M:%S) $rel $r" >> "$LOG"
    case "$r" in OK*) ok=$((ok+1)); bad=0; case "$rel" in *.pt) echo "$want $lp" >> "$IDX";; esac;; *) bad=$((bad+1));; esac
    [ $bad -ge 3 ] && { alarm "PULLS FAILING: 3 in a row (last $rel: $r); box down?"; break; }
  done <<< "$m"
  ungz
  echo "$(date -u +%H:%M:%S) cycle: $(echo "$m" | wc -l) files on box, $n pulled, $ok ok" >> "$LOG"
  date +%s > "$OUT/lastcycle_$B"
  cyc=$((cyc+1)); [ $((cyc % 5)) = 1 ] && check_idle
  sleep 120
done
echo "$(date -u +%H:%M:%S) STOP file seen; puller ends" >> "$LOG"
