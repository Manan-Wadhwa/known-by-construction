#!/usr/bin/env python3
"""HH01 reported-only additions from saved residual means (PLAN 2026-12-06 03:25Z, items 2 and 3).

    python3 scripts/hh01_xseed_extra.py fixed [--checks-only] [--test DIR]
    python3 scripts/hh01_xseed_extra.py uma [--checks-only] [--test DIR]

fixed: from the pinned cross-seed read's means_s<t>.pt ({kind: [L+1, d]}) and u_s<t>.pt, checks that
m_A[l*] - m_D[l*] equals each saved u and that recomputed scores at l* reproduce score_b*.json, then
writes results/4B/xseed_fixed15/score_fixed15.json (every l* set to 15) for
`hh01_xseed_readout.py --test results/4B/xseed_fixed15`.
uma: v_t = m_MA,t[l*_t] - m_D,t[l*_t] from the MA means read, norm-matched to |u_t|; every kind
scored along v from the cross-seed means; prints d along v and along u_A per Table 2 column.
--test DIR reads xseed/ (means_s*.pt, u_s*.pt, score_*.json) and ma/ (means_s*.pt) from DIR and
writes the fixed table to DIR/out/.
"""
import glob
import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import hh01_confirmatory as C  # noqa: E402
import hh01_posthoc_stats as P  # noqa: E402
import hh01_probenull_readout as N  # noqa: E402

SEEDS, KINDS = C.NEW, C.KINDS
LAYER, TOL = 15, 1e-5


def load_pt(paths):
    """Load {seed: object} from files named *_s<seed>.pt (one per seed; a duplicate seed refuses)."""
    import torch
    out = {}
    for p in paths:
        s = int(Path(p).stem.split("_s")[-1])
        if s in out:
            sys.exit(f"REFUSED: two files for seed {s}")
        out[s] = torch.load(p, map_location="cpu", weights_only=True)
    return out


def x_at(m, layer, u):
    """Score of every kind in m along u at layer: {kind: ((m_X - m_D) . u) / (u . u)}."""
    u = u.double()
    return {k: float((mk[layer].double() - m["D"][layer].double()) @ u / (u @ u)) for k, mk in m.items()}


def check_means(means, us, kinds, label):
    """Print and return completeness and the saved-u check. Output: True if both hold."""
    full = sorted(means) == SEEDS and sorted(us) == SEEDS and all(set(kinds) <= set(means[s]) for s in SEEDS)
    print(f"{label}: means for {len(means)} of 32 seeds, u for {len(us)}, kinds complete: {full}")
    if not full:
        return False
    du = max(float((means[s]["A"][us[s]["layer"]] - means[s]["D"][us[s]["layer"]] - us[s]["u"]).abs().max())
             for s in SEEDS)
    print(f"saved u equal to m_A - m_D at l*: max |diff| {du:.2e} (tolerance {TOL:g}): {du <= TOL}")
    return du <= TOL


def fixed(xd, out_dir, checks_only):
    """Item 2: check, then write the layer-15 score table. Output: the table path, or None."""
    means = load_pt(glob.glob(f"{xd}/means_s*.pt"))
    us = load_pt(glob.glob(f"{xd}/u_s*.pt") + glob.glob(f"{xd}/u/u_s*.pt"))
    if not check_means(means, us, KINDS, "fixed"):
        sys.exit("REFUSED: checks failed; no fixed-layer number is read")
    old = {}
    for p in glob.glob(f"{xd}/score_*.json"):
        old.update(json.load(open(p))["x"])
    dx, n = 0.0, 0
    for t in SEEDS:
        for s in SEEDS:
            new = x_at(means[t], us[s]["layer"], us[s]["u"])
            for k in KINDS:
                dx, n = max(dx, abs(new[k] - old[str(t)][k][str(s)])), n + 1
    ok = n == 32 * 32 * len(KINDS) and dx <= TOL
    print(f"recomputed scores at l* vs score_b*.json: {n} entries, max |diff| {dx:.2e}: {ok}")
    if not ok:
        sys.exit("REFUSED: checks failed; no fixed-layer number is read")
    if checks_only:
        print("CHECKS ONLY: no table written")
        return None
    u15 = {s: means[s]["A"][LAYER] - means[s]["D"][LAYER] for s in SEEDS}
    x = {str(t): {k: {str(s): x_at(means[t], LAYER, u15[s])[k] for s in SEEDS} for k in KINDS} for t in SEEDS}
    meta = {"layer": LAYER, "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "source": "pinned cross-seed means (c092bf5)"}
    out = Path(out_dir) / "score_fixed15.json"
    if out.exists():
        sys.exit(f"REFUSED: {out} exists")
    out.parent.mkdir(parents=True, exist_ok=True)
    json.dump({"meta": meta, "lstar": {str(s): LAYER for s in SEEDS}, "x": x}, open(out, "w"))
    print(f"wrote {out} ({len(x)} targets x {len(KINDS)} kinds x 32 sources); read it with "
          f"hh01_xseed_readout.py --test {out.parent}")
    return out


def uma(xd, md, checks_only):
    """Item 3: check, then print d along u_MA and u_A per Table 2 column."""
    means = load_pt(glob.glob(f"{xd}/means_s*.pt"))
    us = load_pt(glob.glob(f"{xd}/u_s*.pt") + glob.glob(f"{xd}/u/u_s*.pt"))
    mam = load_pt(md)
    if not check_means(means, us, KINDS, "cross-seed") or sorted(mam) != SEEDS or \
            not all({"D", "A", "MA"} <= set(mam[s]) for s in SEEDS):
        sys.exit("REFUSED: checks failed; no u_MA number is read")
    rel = {k: max(float((mam[s][k][us[s]["layer"]] - means[s][k][us[s]["layer"]]).norm() / us[s]["u"].norm())
                  for s in SEEDS) for k in ("D", "A")}
    print(f"MA read vs cross-seed read at l*: max |diff| / |u_t|, D {rel['D']:.4f}, A {rel['A']:.4f}")
    if checks_only:
        print("CHECKS ONLY: no result printed")
        return
    kd = {}
    for t in SEEDS:
        lay, u = us[t]["layer"], us[t]["u"].double()
        v = (mam[t]["MA"][lay] - mam[t]["D"][lay]).double()
        v = v * (u.norm() / v.norm())
        kd[t] = {"A": x_at({k: means[t][k] for k in KINDS}, lay, u),
                 "MA": x_at({k: means[t][k] for k in KINDS}, lay, v)}
    print("== u_MA in the kind-direction null (reported only): d along each direction, norm-matched to u_A")
    for c, ax in P.COLUMNS:
        da, dm = N.d_along(kd, "A", ax), N.d_along(kd, "MA", ax)
        print(f"  {c:20s} u_A d {da:+.3f} | u_MA d {dm:+.3f} | |d_A| / |d_MA| {abs(da) / max(abs(dm), 1e-12):.2f}")


def main():
    """Dispatch to fixed or uma with real or --test paths."""
    argv = sys.argv[1:]
    d = argv[argv.index("--test") + 1] if "--test" in argv else None
    xd = f"{d}/xseed" if d else None
    if argv[0] == "fixed":
        if d:
            fixed(xd, f"{d}/out", "--checks-only" in argv)
        else:
            # The two boxes' halves are merged through a temporary folder of links.
            import tempfile
            tmp = Path(tempfile.mkdtemp())
            for b in ("xseed_b1", "xseed_b2"):
                for p in glob.glob(f"{P.R}/{b}/means_s*.pt") + glob.glob(f"{P.R}/{b}/u/u_s*.pt") + \
                        glob.glob(f"{P.R}/{b}/score_b*.json"):
                    (tmp / Path(p).name).symlink_to(Path(p).resolve())
            fixed(str(tmp), f"{P.R}/xseed_fixed15", "--checks-only" in argv)
    elif argv[0] == "uma":
        if d:
            uma(xd, glob.glob(f"{d}/ma/means_s*.pt"), "--checks-only" in argv)
        else:
            import tempfile
            tmp = Path(tempfile.mkdtemp())
            for b in ("xseed_b1", "xseed_b2"):
                for p in glob.glob(f"{P.R}/{b}/means_s*.pt") + glob.glob(f"{P.R}/{b}/u/u_s*.pt"):
                    (tmp / Path(p).name).symlink_to(Path(p).resolve())
            md = glob.glob(f"{P.R}/ma_reads_b[12]/means_s*.pt") + [f"{P.R}/ma_s8_box2/ma_s8_reads/means_s8.pt"]
            uma(str(tmp), md, "--checks-only" in argv)
    else:
        sys.exit("usage: hh01_xseed_extra.py fixed|uma [--checks-only] [--test DIR]")


if __name__ == "__main__":
    main()
