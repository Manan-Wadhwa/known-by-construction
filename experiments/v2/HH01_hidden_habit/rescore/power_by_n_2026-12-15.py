"""Power of one co-primary pair read by seed count, for the 2026-12-15 trim proposal.

Paired two-sided t-test approximation at the strictest Holm step (alpha 0.025), as in
rescore/gate_power_2026-12-09.txt. Also the smallest p the exact sign-flip test can give.
Inputs: none. Output: a table on stdout. Run: uv run --with scipy python power_by_n_2026-12-15.py
"""
from scipy import stats

print("n  power(d_z=0.4) power(d_z=0.5) power(d_z=0.6)  min sign-flip p (2/2^n)")
for n in (4, 8, 16, 24, 32, 40, 48):
    row = []
    for d in (0.4, 0.5, 0.6):
        t = stats.t.ppf(1 - 0.025 / 2, n - 1); nc = d * n ** 0.5
        row.append(1 - stats.nct.cdf(t, n - 1, nc) + stats.nct.cdf(-t, n - 1, nc))
    print(f"{n:<3}{row[0]:>14.2f}{row[1]:>15.2f}{row[2]:>15.2f}{2 / 2 ** n:>14.2g}")
