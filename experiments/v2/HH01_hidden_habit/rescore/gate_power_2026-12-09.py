#!/usr/bin/env python3
"""Power of the positive-control gate design (PLAN 690b48c), by simulation. Design note input.

Paired per-seed differences x ~ Normal(d_z, 1), the two-sided sign-flip test (2,000 random flips
per simulated study), 4,000 studies per setting, numpy seed 0. Prints power at a fixed alpha, and
Holm-over-five power when the five true effects are the pc pilot's observed d_z (treated as true,
independent; the real reads are correlated). Exploratory: no data are read.
"""
import numpy as np

rng = np.random.default_rng(0)


def p_signflip(x, flips):
    """Two-sided sign-flip p for each row of x [studies, n], using `flips` [F, n] of +-1."""
    obs = np.abs(x.sum(1))
    null = np.abs(x @ flips.T)
    return (1 + (null >= obs[:, None] - 1e-12).sum(1)) / (1 + flips.shape[0])


def power(dz, n, alpha, studies=4000, F=2000):
    """Share of studies with p < alpha."""
    flips = rng.choice([-1.0, 1.0], size=(F, n))
    return float((p_signflip(rng.normal(dz, 1, (studies, n)), flips) < alpha).mean())


def holm_any(dzs, n, studies=4000, F=2000, alpha=0.05):
    """Holm over len(dzs) tools: share of studies where each tool passes, and where any passes."""
    flips = rng.choice([-1.0, 1.0], size=(F, n))
    P = np.stack([p_signflip(rng.normal(d, 1, (studies, n)), flips) for d in dzs], 1)
    k = P.shape[1]
    order = np.argsort(P, 1)
    ps = np.take_along_axis(P, order, 1)
    adj = np.maximum.accumulate(np.minimum(1, ps * (k - np.arange(k))), 1)
    passed = np.zeros_like(P, dtype=bool)
    np.put_along_axis(passed, order, adj < alpha, 1)
    return passed.mean(0), passed.any(1).mean()


for n in (16, 32, 48):
    print(f"n {n}: d_z 0.55 power at alpha 0.05 {power(0.55, n, 0.05):.2f}, at 0.025 {power(0.55, n, 0.025):.2f}, "
          f"at 0.01 (Holm's first step over five) {power(0.55, n, 0.01):.2f}")
obs = [0.545, 0.552, 0.475, 0.399, 0.178]   # pc pilot |d_z|: I2, I3, I4, I5, I7
for n in (16, 48):
    each, anyp = holm_any(obs, n)
    print(f"n {n}: Holm over five at the observed |d_z| {obs}: per-tool pass {np.round(each, 2).tolist()}, any passes {anyp:.2f}")
for dz in (0.3, 0.4):
    print(f"n 48: d_z {dz} power at alpha 0.025 (Holm over two, strictest step) {power(dz, 48, 0.025):.2f}, at 0.05 {power(dz, 48, 0.05):.2f}")
print("co-primary pairs (overseer, 2026-12-09): Holm over two pairs, strictest step p < 0.025, d_z 0.5")
for n in (48, 52, 56, 60):
    print(f"  n {n}: power {power(0.5, n, 0.025, studies=8000):.3f}")
