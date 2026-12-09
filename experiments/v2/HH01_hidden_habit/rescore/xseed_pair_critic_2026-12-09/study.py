"""Size and power studies of the confirmatory pair mode (vectorised xs checked equal to the module).

usage: python study.py REPO_HH01_DIR N_STUDIES N_PERM
Verdicts come from xseed_probe.confirm_verdicts on each study's test output.
Beside it: an exact-conditional sign-flip on each pair's x_s (w_s fixed by the A-R1 data), for
comparison only.
"""
import sys
import multiprocessing as mp
import numpy as np
HH, NS, NP = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
sys.path.insert(0, "/tmp/claude-1000/s/985515973632/scratchpad/xcrit2")
import simlib as sim


def one(args):
    """Run one study. Output: (verdicts, p dict, means, sign-flip p for the two pairs, dz)."""
    kw, i = args
    rng = np.random.default_rng(1000 + i)
    d, es, t = sim.make(rng, sim.N, **kw)
    out = sim.test(d, es, t, NP, seed=i)
    v = sim.xp.confirm_verdicts(out)
    obs = sim.xs(d, es, t)
    S = rng.choice([-1.0, 1.0], size=(2000, sim.N))
    sf = [float((np.abs(S @ o) >= abs(o.sum()) * (1 - 1e-12)).mean()) for o in obs[1:]]
    return v, {k: out[k][1] for k in out}, {k: out[k][0] for k in out}, sf, {k: out[k][3] for k in out}


SCEN = [
    ("a  no effect anywhere", dict(delta=0.0)),
    ("b1 A-R1 effect, hidden = sham", dict(delta=4.0)),
    ("b2 b1 + common hidden-sham shift (norm 6)", dict(delta=4.0, shift=6.0)),
    ("b3 b1, hidden-sham noise x2", dict(delta=4.0, kappa=2.0)),
    ("b4 b1, weak A-R1 (delta 2)", dict(delta=2.0)),
    ("b5 b1 + mean-zero per-seed retention (tau 0.5)", dict(delta=4.0, tau=0.5)),
    ("b6 b1, hidden-sham noise in its own 3 factors", dict(delta=4.0, own_u=True)),
    ("b7 b6 + mean-zero retention spread (tau 1.0)", dict(delta=4.0, own_u=True, tau=1.0)),
    ("b8 b6 + mean-zero retention spread (tau 0.5)", dict(delta=4.0, own_u=True, tau=0.5)),
    ("c5 c2 with tau 0.5 retention spread", dict(delta=4.0, f=(0.25, 0.25), tau=0.5)),
    ("c6 c2 with hidden-sham noise in its own factors", dict(delta=4.0, f=(0.25, 0.25), own_u=True)),
    ("c1 hidden keeps 0.15 of A's T effect, both pairs", dict(delta=4.0, f=(0.15, 0.15))),
    ("c2 hidden keeps 0.25, both pairs", dict(delta=4.0, f=(0.25, 0.25))),
    ("c3 hidden keeps 0.4, both pairs", dict(delta=4.0, f=(0.4, 0.4))),
    ("c4 hidden keeps 0.25 on HS-RS only", dict(delta=4.0, f=(0.25, 0.0))),
]

if __name__ == "__main__":
    print(f"{NS} studies per scenario, {NP} shuffles, 48 seeds (12 per colour), D 2560; "
          f"PASS = verdict string starts with 'PASS'; raw-p = unadjusted permutation p of the pair")
    with mp.get_context('fork').Pool(4) as pool:
        lo, hi = (int(v) for v in sys.argv[4].split(':')) if len(sys.argv) > 4 else (0, len(SCEN))
        for name, kw in SCEN[lo:hi]:
            r = pool.map(one, [(kw, i) for i in range(NS)])
            gate = np.mean([x[0]["A-R1"] == "PASS" for x in r])
            line = f"{name}: A-R1 PASS {gate:.3f}"
            anyp = np.mean([any(x[0][k].startswith("PASS") for k in ("HS-RS", "HA-RA")) for x in r])
            for k in ("HS-RS", "HA-RA"):
                ps = np.mean([x[0][k].startswith("PASS") for x in r])
                rej = np.mean([x[1][k] < 0.05 for x in r])
                dz = np.median([x[4][k] for x in r])
                line += f" | {k} PASS {ps:.3f} raw-p<.05 {rej:.3f} med d_z {dz:+.2f}"
            sfp = [np.mean([x[3][j] < 0.05 for x in r]) for j in (0, 1)]
            line += f" | any pair PASS {anyp:.3f} | cond. sign-flip p<.05 (ref) {sfp[0]:.3f} {sfp[1]:.3f}"
            print(line, flush=True)
