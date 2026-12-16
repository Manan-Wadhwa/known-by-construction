#!/usr/bin/env python3
"""Size check of the leave-one-out probe pair test (PLAN size-check section after 2933f8f). Prints only.

    python3 rescore/xseed_size_check_2026-12-16.py [STUDIES]

Null (hidden = sham), delta 4.0, shared-adapter noise rho 1.0 and 0.5, 40 seeds (10 per colour; the conf9 rerun of
rescore/xseed_size_check_2026-12-09.py, PLAN 2026-12-16 13:26Z item A2, only n changed).
Generator and leave-one-out w_s from rescore/xseed_split_power_2026-12-09.py. Per pair: sign-flip,
20,000 Monte Carlo draws; Holm over the two pairs; positive mean. Rule: a false-pass rate per pair
above 0.05 at either setting makes the exact split (ii) primary.
"""
import importlib.util
import sys

import numpy as np

spec = importlib.util.spec_from_file_location("sp", "rescore/xseed_split_power_2026-12-09.py")
sp = importlib.util.module_from_spec(spec)
spec.loader.exec_module(sp)


def main(studies):
    """Run both settings and print false-pass rates with their standard errors."""
    rng = np.random.default_rng(20261209)
    signs = rng.choice([-1.0, 1.0], size=(20000, 40))
    worst = 0.0
    for rho in (1.0, 0.5):
        hits = np.zeros(2)
        for _ in range(studies):
            d, es, t, _ = sp.make(rng, 40, 4.0, 0.0, 0.0, rho)
            w = sp.loso_w(d, t)
            hits += sp.verdict([(e * w).sum(1) for e in es], signs)
        rate = hits / studies
        se = np.sqrt(rate * (1 - rate) / studies)
        worst = max(worst, rate.max())
        print(f"rho {rho}: false-pass rate per pair HS-RS {rate[0]:.3f}, HA-RA {rate[1]:.3f} "
              f"({studies} null studies; SE {se[0]:.3f}, {se[1]:.3f})")
    print(f"max {worst:.3f} -> {'exact split (ii) becomes primary' if worst > 0.05 else 'leave-one-out stays primary'}")


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 1000)
