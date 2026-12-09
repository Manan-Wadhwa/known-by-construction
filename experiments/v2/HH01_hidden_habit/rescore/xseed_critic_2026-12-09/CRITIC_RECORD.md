# Cross-seed probe critic record, 2026-12-09

These are the scratch scripts the probe critic wrote (Opus agent), copied unchanged from the session
scratchpad. calib.py, calib2.py and rank.py are behind PLAN 14bed4d item 2's figures (sign-flip
false-pass 0.145 to 0.181, permutation 0.037 over 300 runs, real top-3 share median 0.61).

1. Review of xseed_probe.py at 0545a07: "fix first". Layer 0 crashes because the embedding output
   is identical in A and R1. The sign-flip is miscalibrated for leave-one-seed-out scores.
   Hardening: sha256, shape, duplicate D rows, and the layer-file guards.
2. Re-check of the 14bed4d diff: "the layer step may run". Synthetic tests are in synth2.py and
   smoke2.py.
3. Check of the permutation gate at b6d2c20 against PLAN cb1544c item 1: "run". On the null
   factor model, p < 0.05 came up at 0.041 and the full rule (p < 0.05 and m > 0) at 0.023, over
   1000 data sets. A planted signal passed 80% (weak) to 100% (strong). Runtime was about 12 s. The
   minor points (save the output, print hits, the None guard) were fixed in d915c52. The script is
   perm_check.py.
