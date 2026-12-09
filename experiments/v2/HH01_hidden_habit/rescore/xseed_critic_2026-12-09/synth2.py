"""Re-check of xseed_probe after 14bed4d on synthetic data: layer step with identical layer 0, tie rule, gate guards."""
import sys, os, io, json, contextlib, subprocess, types
import numpy as np
sys.path.insert(0, "/home/manan/Projects/files/known-by-construction/experiments/v2/HH01_hidden_habit/rescore")
import xseed_probe as xp
SC = sys.argv[1]
COL = ['P', 'B', 'N', 'O']
D = "/tmp/claude-1000/s/985515973632/scratchpad/xcrit"
def make(seeds, sig_layer=20, sig=2.0, seed=0, D_=64):
    rng = np.random.default_rng(seed); tdir = {c: rng.normal(size=D_) for c in COL}; cv = rng.normal(size=D_) * 3
    res, dr = {}, {}
    for i, s in enumerate(seeds):
        t = COL[i % 4]; base = rng.normal(size=(37, D_)) * 5
        a = base + rng.normal(size=(37, D_)) + cv; r1 = base + rng.normal(size=(37, D_))
        a[sig_layer] += sig * tdir[t]; a[0] = r1[0] = base[0]
        res[(s, 'A')], res[(s, 'R1')] = a.astype(np.float32), r1.astype(np.float32)
        dr[s] = {"cell": "D", "seed": s, "layout_T": t, "layout_pool": COL}
    return res, dr
def run(step, res, dr, lf, git_ok=None):
    xp.load_set = lambda sc_, run, seeds: (res, dr); xp.LAYER_FILE = lf; sys.argv = ["x", step, SC]
    real = subprocess.run
    if git_ok is not None:
        xp.subprocess = types.SimpleNamespace(run=lambda *a, **k: types.SimpleNamespace(returncode=0 if git_ok else 1))
    else:
        xp.subprocess = subprocess
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        try: xp.main(); e = None
        except BaseException as ex: e = repr(ex)
    return buf.getvalue(), e
lf = f"{D}/l.json"; os.path.exists(lf) and os.remove(lf)
res, dr = make(list(range(196, 212)))
out, e = run("layer", res, dr, lf)
j = json.load(open(lf)) if os.path.exists(lf) else {}
print("1 layer:", e, "| chosen", j.get("layer"), "| len", len(j.get("d_z_by_layer", [])), "| first", j.get("d_z_by_layer", [0])[0], "| lines", len([l for l in out.splitlines() if "d_z" in l]))
out, e = run("layer", res, dr, lf); print("2 rerun refused:", e)
# tie rule: duplicate layer 20 data into layer 25 and 10 -> must choose 10
res_t = {k: v.copy() for k, v in res.items()}
for k in res_t: res_t[k][10] = res_t[k][20]; res_t[k][25] = res_t[k][20]
lt = f"{D}/lt.json"; os.path.exists(lt) and os.remove(lt)
run("layer", res_t, dr, lt); print("3 tie -> lower:", json.load(open(lt))["layer"])
# NaN in a middle layer must refuse, no file
res_n = {k: v.copy() for k, v in res.items()}; res_n[(200, 'A')][5] = np.nan
ln = f"{D}/ln.json"; os.path.exists(ln) and os.remove(ln)
out, e = run("layer", res_n, dr, ln); print("4 NaN layer:", e, "| file written", os.path.exists(ln))
pcs = list(range(180, 196)); rg, dg = make(pcs, seed=5)
out, e = run("gate", rg, dg, lf, git_ok=True); print("5 gate (git ok):", e, out.strip()[-60:])
out, e = run("gate", rg, dg, lf, git_ok=False); print("6 gate (git not ok):", e)
out, e = run("gate", rg, dg, lf); print("7 gate, real git, file outside repo:", e)
bad = f"{D}/lb.json"; json.dump(dict(json.load(open(lf)), plan="x"), open(bad, "w"))
out, e = run("gate", rg, dg, bad, git_ok=True); print("8 wrong plan:", e)
