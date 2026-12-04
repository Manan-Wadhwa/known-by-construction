"""Run HH01 shards one after another on a box.

Input: argv items "label:seeds", e.g. "new_c1:8,9,10,11"; every other HH01_*
variable comes from the environment unchanged. For each item it writes
/marimo/hh01-style files in the working directory: <label>.pid (the shard's
process id), <label>.log (driver output, then a "finished ... rc=" line), and
runs scripts/hh01_run_at.py with HH01_SEEDS and HH01_SHARD set. A failed shard
does not stop the queue. Output: exit code 0, or 1 if any shard failed.
"""
import os
import subprocess
import sys
import time

bad = 0
for item in sys.argv[1:]:
    label, seeds = item.split(":")
    env = dict(os.environ, HH01_SEEDS=seeds, HH01_SHARD=label)
    with open(f"{label}.log", "w") as log:
        log.write(time.strftime("launched %Y-%m-%dT%H:%M:%SZ\n", time.gmtime()))
        log.flush()
        p = subprocess.Popen([sys.executable, "scripts/hh01_run_at.py"], env=env,
                             stdout=log, stderr=subprocess.STDOUT)
        open(f"{label}.pid", "w").write(str(p.pid))
        rc = p.wait()
        log.write(time.strftime(f"finished %Y-%m-%dT%H:%M:%SZ rc={rc}\n", time.gmtime()))
    bad |= rc != 0
sys.exit(1 if bad else 0)
