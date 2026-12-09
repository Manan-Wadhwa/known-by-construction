# Cross-seed probe pair-mode critic record, 2026-12-09

These are the scratch scripts and outputs of the critic (Opus agent) on rescore/xseed_probe.py at
73ff9e0, copied unchanged. Verdict: "fix first", for a plan-level reason. The code matches
cb1544c item 2, ec63b33, c66c25f item 3 and fa66134, and the gate output is unchanged
(gate_head.txt equals gate_parent.txt).

Finding 4. Under the registered T-label permutation, the hidden-minus-sham pair test is far too
conservative. Results from study_a_b.txt and study_c.txt: 300 studies, 300 shuffles, 48 seeds, top-3
share 0.68.
- When hidden equals sham (b1), the pair test passed 0 of 300 times; the sign-flip on x_s fired at
  0.040 and 0.053.
- When hidden keeps 0.25 of A's T effect (c5), the pairs passed 0.37 and 0.33; the sign-flip fired at
  0.71 and 0.70.
The cause: shuffled labels point w_s along A-R1's noise factors, which hidden-minus-sham noise shares.
The suggested fix is a sign-flip on the pair x_s with w_s fixed from A-R1 LOSO. Given the A-R1 data,
the x_s are independent across seeds. The permutation stays for A-R1.

Finding 5. The c1 to c4 power runs were cut short (Claude Code stopped them for low memory) and have
only an 8-study smoke run, which is not citable.
Minor points, fixed after 73ff9e0: pairs behind a failed gate are labelled "untested"; confirm() asserts
exactly 12 seeds per colour.

## Re-check of 8c378af against PLAN 1a10a56: "fix first"

The wiring is right (sim2.py; sim2_ab.txt and sim2_rest.txt; 120 studies each, Monte Carlo error about 0.02):
- hidden = sham: pairs passed 0.025 and 0.033;
- a quarter of A's effect: 0.71 and 0.66.
1a10a56 item 4 is wrong. Seed s's A-R1 noise enters every other seed's w_s', so the pair x_s are
correlated across seeds. With shared-adapter noise, raw sign-flip rejections were 0.100 to 0.167, and
passes after Holm and the positive-mean rule were up to 0.042. The leave-one-seed-out assert at
xseed_probe.py:126 can't fire, since the list comprehensions already drop s.
