# devl9_setup: box-local setup for the HH01 devl9 build (PLAN fe03b33, tree kbc-hh01 68f218c). Foreground, about 5 min.
#   1. box/setup_4b.py: peft 0.20.0, huggingface_hub 2.2.0 and accelerate 1.14.0 into /marimo/pylib, and
#      Qwen3-4B-Instruct-2507 at cdbee75f into /marimo/hf. Its log is /marimo/v2/setup_4b.log.
#   2. The tree sync: kbc-hh01 68f218c into /marimo/hh01_pb, every .py md5-checked; it prints FULLSYNC OK.
# Both stages are box-local and never restored from markers: a new box reruns this cell. Inputs are uploaded to
# /marimo/up/; setup_4b.py is checked against its committed sha256, and the sync script md5-checks every file it writes. No secrets here. Source: box/devl9_setup_2026-12-12.py.
import hashlib as _h, subprocess as _sp, sys as _sys, time as _t

_got = _h.sha256(open("/marimo/up/setup_4b.py", "rb").read()).hexdigest()
assert _got == "b59095e828a63ca5a05b84ebaa28ce53ab3c4101dbb6a642b67a298731ddf35a", f"setup_4b.py sha256 {_got[:12]} is not the committed one; upload it again"
print("setup_4b.py matches the committed sha256", flush=True)

_t0 = _t.time()
_r = _sp.run([_sys.executable, "/marimo/up/setup_4b.py"], capture_output=True, text=True)
_tail = open("/marimo/v2/setup_4b.log").read().split("=== SETUP START")[-1].strip().splitlines()
print("\n".join(_tail[-8:]), flush=True)
assert _r.returncode == 0 and _tail and _tail[-1].endswith("SETUP DONE"), f"setup_4b failed (rc {_r.returncode}): {_r.stderr[-500:]}"
print(f"setup_4b done in {(_t.time() - _t0) / 60:.1f} min", flush=True)

_r = _sp.run([_sys.executable, "/marimo/up/fullsync_68f218c.py"], capture_output=True, text=True)
print(_r.stdout.strip(), _r.stderr.strip()[-500:], flush=True)
assert _r.returncode == 0 and "FULLSYNC OK /marimo/hh01_pb 68f218c 78 py files" in _r.stdout, "tree sync failed"
assert open("/marimo/hh01_pb/.sync_sha").read() == "68f218c"
print("SETUP AND SYNC OK: /marimo/hh01_pb is 68f218c", flush=True)
