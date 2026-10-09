"""Poll ENV03 runs on molab boxes; print one line per state change; pull small results files when a run ends.

Usage: python3 env03_watch.py box2:env03_world:world_check box1:env03_pilot_b1:pilot ...
Inputs: MZ01_BOX_DIR (boxN.url, boxN.token). Output: event lines on stdout; files under the env03 worktree's results/<sub>/.
"""
import base64, hashlib, json, os, subprocess, sys, time

S = os.environ["MZ01_BOX_DIR"]
EX = "/home/manan/Projects/files/digital_minds-maze/.claude/worktrees/s21-tooling/.claude/skills/marimo-pair/scripts/execute-code.sh"
WT = "/home/manan/Projects/files/digital_minds/.claude/worktrees/env03/experiments/v2/ENV03_priced_word_world/results"
D = "/marimo/env03"


def run(box, code):
    """Run python code on a box; return stdout ('' if unreachable)."""
    url, tok = open(f"{S}/{box}.url").read().strip(), open(f"{S}/{box}.token").read().strip()
    try:
        p = subprocess.run(["bash", EX, "--url", url, "--token", tok, "-"], input=code, text=True, capture_output=True, timeout=300)
        return p.stdout
    except Exception:
        return ""


def probe(box, label):
    """Return (state, last log line) for a run: state is R (running), Z/gone (ended) or None (unreachable)."""
    out = run(box, f"""
import os
pid=open('{D}/{label}.pid').read().strip() if os.path.exists('{D}/{label}.pid') else ''
try: st=open('/proc/%s/stat'%pid).read().split(') ')[1].split()[0]
except Exception: st='gone'
ls=[l for l in open('{D}/{label}.log',errors='replace').read().splitlines() if l.strip() and 'arn' not in l and 'it/s' not in l]
print('PROBE',st,'|',ls[-1][:200] if ls else '')
""")
    for l in out.splitlines():
        if l.startswith("PROBE "):
            st, _, last = l[6:].partition(" | ")
            return st, last
    return None, ""


def pull(box, label, sub):
    """Copy the run's log and results/<sub>/*.json[l] to the worktree with pull_big.sh (chunked, sha-checked); return the file count."""
    out = run(box, f"""
import glob,os
for p in glob.glob('{D}/experiments/v2/ENV03_priced_word_world/results/{sub}/*')+['{D}/{label}.log']:
    if os.path.isfile(p) and p.rsplit('.',1)[-1] in ('json','jsonl','log','txt'): print('FILE',p)
""")
    files = [l[5:].strip() for l in out.splitlines() if l.startswith("FILE ")]
    if not files:
        return -1
    dest = os.path.join(WT, sub, label); os.makedirs(dest, exist_ok=True); n = 0
    pb = "/home/manan/Projects/files/digital_minds-maze/.claude/worktrees/s21-tooling/scripts/box/pull_big.sh"
    for f in files:
        r = subprocess.run(["bash", pb, box, f, os.path.join(dest, os.path.basename(f))], capture_output=True, text=True, env=dict(os.environ))
        n += "PULL_OK" in r.stdout
    return n


jobs = [a.split(":") for a in sys.argv[1:]]
miss = {j[0]: 0 for j in jobs}
live = list(jobs)
while live:
    for job in list(live):
        box, label, sub = job
        st, last = probe(box, label)
        if st is None:
            miss[box] += 1
            if miss[box] == 3:
                print(f"UNREACHABLE {box} {label} (3 polls)", flush=True)
            continue
        if miss[box] >= 3:
            print(f"BACK {box} {label}", flush=True)
        miss[box] = 0
        if st not in ("R", "S", "D"):
            n = pull(box, label, sub)
            print(f"ENDED {box} {label} pulled {n} files | {last}", flush=True)
            live.remove(job)
    time.sleep(120)
print("ALL ENDED", flush=True)
