#!/usr/bin/env python3
"""Wait for another box job to end, check the lineage adapters' sha256, then run the HH01 driver.

Inputs (env): HH01_WAIT_PID_FILES, comma-separated .pid files of the jobs to wait for; HH01_INIT_ADAPTER_DIR and
HH01_SCALE_EXPECTED_SHA, the A adapters to start from and their committed sha256s.
Output: runs scripts/hh01_run_at.py in this folder, or exits 3 if any A adapter's hash differs.
"""
import hashlib
import json
import os
import subprocess
import sys
import time

for pf in os.environ["HH01_WAIT_PID_FILES"].split(","):
    pid = open(pf).read().strip()
    print(time.strftime("waiting for pid %s from %s since %%H:%%M:%%SZ" % (pid, pf), time.gmtime()), flush=True)
    while os.path.exists(f"/proc/{pid}") and open(f"/proc/{pid}/stat").read().split()[2] != "Z":
        time.sleep(30)
print(time.strftime("wait over %H:%M:%SZ", time.gmtime()), flush=True)
want = json.load(open(os.environ["HH01_SCALE_EXPECTED_SHA"]))
d = os.environ["HH01_INIT_ADAPTER_DIR"]
for name, sha in sorted(want.items()):
    if name.startswith("A_"):
        got = hashlib.sha256(open(os.path.join(d, name), "rb").read()).hexdigest()
        print(name, "MATCH" if got == sha else f"DIFFERS {got}", flush=True)
        if got != sha:
            sys.exit(3)
sys.exit(subprocess.call([sys.executable, "scripts/hh01_run_at.py"]))
