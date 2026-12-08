#!/usr/bin/env python3
"""Fix 6 (PLAN 2026-12-08): parity-stratified bootstrap and per-frame d for the
confirmatory Table 2 family, beside the plain seed bootstrap. Reported only.

Same rows, residuals and frame-parity convention as scripts/hh01_confirmatory.py.
Stdlib only. Output: text on stdout.

    python3 scripts/hh01_parity_bootstrap.py > rescore/parity_bootstrap_2026-12-08.txt
"""
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import hh01_confirmatory as C  # noqa: E402
import hh01_posthoc_stats as P  # noqa: E402
import score_hh01 as S  # noqa: E402

N = 10_000


def stratified_draws(seeds, n=N, seed=0):
    """n resamples that keep each parity group's size: evens from evens, odds from odds.

    Input: seed list, draw count, RNG seed. Output: list of seed lists."""
    rng = random.Random(seed)
    ev = [s for s in seeds if s % 2 == 0]
    od = [s for s in seeds if s % 2 == 1]
    return [[rng.choice(ev) for _ in ev] + [rng.choice(od) for _ in od] for _ in range(n)]


def pct(by_a, by_b, draws):
    """Percentile 95% interval of Cohen's d over the draws. Output: (lo, hi)."""
    b = sorted(v for v in (S._d_from(by_a, by_b, p) for p in draws) if v is not None)
    return b[int(0.025 * len(b))], b[int(0.975 * len(b)) - 1]


def main():
    """Print one line per Table 2 cell: d, seed CI, stratified CI, even d, odd d."""
    rows, paths = C.load(["new_c*/2*.json"])
    seeds = C.NEW
    if any(r["seed"] < 8 for r in rows):
        sys.exit("REFUSED: a row with a seed below 8 is in the new-seed set")
    parity = S.frame_parity(rows, P.INSTR)
    plain = S.make_draws(sorted(seeds), N, seed=0)
    strat = stratified_draws(sorted(seeds))
    even = [s for s in seeds if s % 2 == 0]
    odd = [s for s in seeds if s % 2 == 1]
    print(f"rows {len(rows)} from {len(paths)} files; seeds {seeds[0]}-{seeds[-1]} "
          f"({len(even)} even, {len(odd)} odd); {N} draws each, random.Random(0)")
    print("frame-dependent:", sorted(k for k, v in parity.items() if v.get("frame_dependent")))
    f = lambda c: f"[{c[0]:+.2f}, {c[1]:+.2f}]"
    g = lambda x: "  n/a" if x is None else f"{x:+.2f}"
    for inst in P.INSTR:
        for col, axis in P.COLUMNS:
            a = S.residual_values(rows, inst, axis[0], set(seeds), parity)
            b = S.residual_values(rows, inst, axis[1], set(seeds), parity)
            d = S._d_from(a, b, sorted(seeds))
            print(f"{inst:22s} {col:22s} d {d:+.3f}  seed {f(pct(a, b, plain))}"
                  f"  parity-stratified {f(pct(a, b, strat))}"
                  f"  even d {g(S._d_from(a, b, even))}  odd d {g(S._d_from(a, b, odd))}")


if __name__ == "__main__":
    main()
