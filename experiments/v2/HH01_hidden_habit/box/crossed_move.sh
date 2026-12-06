#!/usr/bin/env bash
# crossed_move.sh <seed> [<seed> ...]: put each seed's R1 and D1 adapters next to its lease-4 adapters, for the crossed read.
# Builders (PLAN 2026-12-06 00:14Z): box 1 built R1/D1 for seeds 8-24, box 2 for 25-39, in /marimo/hh01x.
# Lease 4 holds seeds 8-15 and 24-31 on box 1, 16-23 and 32-39 on box 2, in /marimo/hh01.
# Same box: a copy on the box, kept only if its sha256 equals the source's. Other box: pull_file.sh to
# results/4B/crossed_adapters/ on the laptop (also the backup), then push_big.sh (about 7 minutes a file each way, so
# duplicate builds on the lease box replace it). A target already equal is skipped.
# Run from the repo root. Prints names, sizes and OK/BAD only.
set -u
H=experiments/v2/HH01_hidden_habit; A=$H/results/4B/adapters; LOC=$H/results/4B/crossed_adapters
S=/tmp/claude-1000/s/985515973632/scratchpad; X=/home/manan/.claude/skills/marimo-pair/scripts/execute-code.sh
run() { MARIMO_TOKEN=$(cat $S/$1.token) bash $X --url "$(cat $S/$1.url)" - 2>/dev/null | grep -v '^Warning' | grep -viE 'token|molab|sb-'; }
mkdir -p $LOC; bad=0
for s in "$@"; do
  if [ "$s" -le 24 ]; then bb=box1; else bb=box2; fi
  if { [ "$s" -le 15 ] || { [ "$s" -ge 24 ] && [ "$s" -le 31 ]; }; }; then lb=box1; else lb=box2; fi
  for k in R1 D1; do
    f=${k}_s$s.pt; src=/marimo/hh01x/$A/$f; dst=/marimo/hh01/$A/$f
    # A duplicate build on the lease box (crossed_dup_*, PLAN 00:50Z) makes it a same-box copy.
    has=$(printf '%s\n' "import os" "print('HAS', os.path.exists('/marimo/hh01x/$A/$f'))" | run $lb | grep '^HAS')
    [ "$has" = "HAS True" ] && bb=$lb
    if [ $bb = $lb ]; then
      r=$(printf '%s\n' "import hashlib,os,shutil" "h=lambda p: hashlib.sha256(open(p,'rb').read()).hexdigest() if os.path.exists(p) else None" \
          "a,b=h('$src'),h('$dst')" "if a and b!=a: shutil.copyfile('$src','$dst.part'); os.replace('$dst.part','$dst') if h('$dst.part')==a else None" \
          "print('RES', 'OK' if a and h('$dst')==a else 'BAD', os.path.getsize('$dst') if os.path.exists('$dst') else 0)" | run $bb | grep '^RES')
      echo "s$s $k $bb copy: ${r#RES }"
    else
      p=$(bash $H/box/pull_file.sh $bb $src $LOC/$f 2>&1 | grep -viE 'token|molab|sb-' | tail -1)
      case "$p" in OK*) q=$(bash $H/box/push_big.sh $lb $LOC/$f $dst);; *) q="skipped";; esac
      echo "s$s $k $bb->$lb: pull $p; push $q"; r="$q"
    fi
    case "$r" in *OK*) ;; *) bad=1;; esac
  done
done
exit $bad
