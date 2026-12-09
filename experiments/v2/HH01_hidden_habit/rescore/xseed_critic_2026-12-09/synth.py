"""Synthetic checks of xseed_probe: layer-0 NaN, planted signal, LOSO reference, gate wiring."""
import sys, os, io, json, contextlib, itertools, warnings
import numpy as np
sys.path.insert(0, "/home/manan/Projects/files/known-by-construction/experiments/v2/HH01_hidden_habit/rescore")
import xseed_probe as xp
SC = sys.argv[1]
sc = xp.load_scorer(SC)
COL = ['P', 'B', 'N', 'O']

def make(seeds, sig_layer=20, sig=0.0, zero0=True, rng=None, D=64, common=3.0):
    rng = rng or np.random.default_rng(0)
    tdir = {c: rng.normal(size=D) for c in COL}
    cvec = rng.normal(size=D) * common
    res, drows = {}, {}
    for i, s in enumerate(seeds):
        t = COL[i % 4]
        base = rng.normal(size=(37, D)) * 5
        a = base + rng.normal(size=(37, D)); r1 = base + rng.normal(size=(37, D))
        a += cvec  # common A-R1 shift
        a[sig_layer] += sig * tdir[t]
        if zero0: a[0] = r1[0] = base[0]
        res[(s, 'A')], res[(s, 'R1')] = a.astype(np.float32), r1.astype(np.float32)
        drows[s] = {"cell": "D", "seed": s, "layout_T": t, "layout_pool": COL}
    return res, drows

def run_main(step, res, drows, tmp):
    xp.load_set = lambda sc_, run, seeds: (res, drows)
    xp.LAYER_FILE = tmp
    sys.argv = ["x", step, SC]
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf), warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        try:
            xp.main(); err = None
        except Exception as e:
            err = repr(e)
    return buf.getvalue(), err, [str(x.message) for x in w][:3]

tmpdir = "/tmp/claude-1000/s/985515973632/scratchpad/xcrit"
seeds = list(range(196, 212))
# 1. layer 0 identical (as in the real data), planted signal at layer 20
lf = f"{tmpdir}/layer1.json"; os.path.exists(lf) and os.remove(lf)
res, dr = make(seeds, sig=2.0)
out, err, w = run_main("layer", res, dr, lf)
print("1. zero layer 0 + signal at 20:", "err", err, "| warnings", w)
print("   ", [l for l in out.splitlines() if "chosen" in l or "frozen" in l or "layer  0" in l])
# 2. same but layer 0 non-identical
lf2 = f"{tmpdir}/layer2.json"; os.path.exists(lf2) and os.remove(lf2)
res2, dr2 = make(seeds, sig=2.0, zero0=False)
out, err, w = run_main("layer", res2, dr2, lf2)
print("2. nonzero layer 0 + signal at 20:", err, [l for l in out.splitlines() if "chosen" in l])

# 3. LOSO reference: independent implementation
def ref(res, t, seeds, l):
    o = {}
    for s in seeds:
        others = [x for x in seeds if x != s]
        d = {x: res[(x, 'A')][l].astype(np.float64) - res[(x, 'R1')][l] for x in others}
        w = np.mean([d[x] for x in others if t[x] == t[s]], 0) - np.mean([d[x] for x in others if t[x] != t[s]], 0)
        w /= np.linalg.norm(w)
        for c in ('A', 'R1'): o[(s, c)] = res[(s, c)][l].astype(np.float64) @ w
    return o
t = {s: dr2[s]["layout_T"] for s in seeds}
a, b = xp.scores(res2, t, seeds, 20), ref(res2, t, seeds, 20)
print("3. max |script - reference| at layer 20:", max(abs(a[k] - b[k]) for k in a))
# leakage: change seed 196's own A residual; other seeds' w unaffected? and 196's w unaffected by itself
res3 = dict(res2); res3[(196, 'A')] = res2[(196, 'A')] + 50 * np.ones_like(res2[(196, 'A')])
a3 = xp.scores(res3, t, seeds, 20)
# x_196 must change by exactly 50*ones . w_196 with w_196 unchanged:
w196 = (a[(196,'A')] - a3[(196,'A')])
b3 = ref(res3, t, seeds, 20)
print("   leakage check, script vs reference after perturbing 196:", max(abs(a3[k] - b3[k]) for k in a3))

# 4. gate wiring on synthetic pc seeds with the layer file from case 2
pcs = list(range(180, 196))
resg, drg = make(pcs, sig=2.0, zero0=False, rng=np.random.default_rng(5))
out, err, w = run_main("gate", resg, drg, lf2)
print("4. gate:", err, out.strip())
L = json.load(open(lf2))["layer"]
sco = xp.scores(resg, {s: drg[s]["layout_T"] for s in pcs}, pcs, L)
xs = np.array([sco[(s,'A')] - sco[(s,'R1')] for s in pcs])
signs = np.array(list(itertools.product([1, -1], repeat=16)))
p = np.mean(np.abs(signs @ xs) >= abs(xs.sum()) - 1e-12 * max(1, abs(xs.sum())))
print("   own d_z %.3f own exact p %.4f" % (xs.mean() / xs.std(ddof=1), p))
# 5. gate with no signal
resn, drn = make(pcs, sig=0.0, zero0=False, rng=np.random.default_rng(7))
out, err, w = run_main("gate", resn, drn, lf2)
print("5. gate null:", err, out.strip())
