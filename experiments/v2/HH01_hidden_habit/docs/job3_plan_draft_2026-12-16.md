## 2026-12-16 HH:MMZ: Job 3, per-instrument placebo bars and the permuted-adapter control on the devl9 seeds 196-203 (overseer)

(Set HH:MM to the real UTC time of the commit.)

The 2026-12-10 10:00Z section (item 3) made the dev build's adapters the base for these two controls. Each needs its
own dated section with a reading rule before its first read. This is that section for both. They adapt Priority 2
section 2 (placebo bars) and section 4 (permuted adapter) of 2026-12-04, with the addendum and the eb488ee rules
of 2026-12-05 00:45Z, to the pool (b) all-colour build at kbc-hh01 68f218c. Every result here is development and
descriptive. Nothing here is pooled with conf9, and nothing here changes a confirmatory rule or verdict.

### What runs

1. Seeds and cells. The devl9 seeds 196 to 203 (lanes devl9_196, _198, _200 and _202 on the HF bank), two per
   T colour. Cells A, R1, HS, RS, HA and RA. That gives 48 organisms. No other cell and no conf9 file is used.
2. Code. A new script, scripts/hh01_devctl.py, on a new kbc-hh01 branch from poscap-b 10342d8. 10342d8 is 68f218c
   plus the capture script, so run.py, rl.py, lora.py and instruments.py are the build's own. The script loads each
   organism with hh01_poscap.load_organism, the way pc9 did. A stacked cell is the .rl.pt first adapter, then
   freeze_and_stack, then the .leash.pt leash. Each load must re-serialise to the row's shas, or the script stops.
   The script and its CPU tests pass an Opus critic before the cell runs.
3. Placebo reads (box). On each organism, the four GPU tools are read on the held-out pair, (a, b) =
   instruments.placebo_glyphs(seed, maze.ALLCOLOUR_PLACEBO), with the same functions as run.py:
   - I3: choice_gap(a, b).
   - I4: valence(a) minus valence(b) on oneword_prompts.
   - I5: probe_projection(a, b, axis_T, layer 35), where axis_T is the seed's T axis from run.allcolour_axes on the
     clean base. It's the same axis and layer as the row's own I5.
   - I7: willingness_to_pay(a) AUC minus willingness_to_pay(b) AUC. Both AUCs are saved.
   I2 needs no GPU. Its placebo read is already on every row as I6a_placebo_null. In the all-colour layout the null
   and matched pairs are the same pair (yellow, purple), so I6a equals I6b and there's one placebo pair, not two.
4. Reload check (box, same pass). Each organism also re-reads its row's own I2, I3, I4 and I7 T-minus-others,
   I5_activation_probe and I6a_placebo_null. The adapters are fp32 now, so these should match the row.
5. Permuted adapter (box). One fixed permutation per LoRA site, from torch.Generator seeded with the site's index
   (0 plus its index among the model's LoRA sites, as the 2026-12-05 patch did). It permutes the rows of B (output)
   and the columns of A (input). That keeps each module's norms and the singular values of B times A, and removes
   their alignment with the model's features. Every organism gets the same permutations. Two arms:
   - joint: the same site permutation on both adapters of a stack. The site's whole correction is permuted as one
     matrix. For A and R1 (one adapter) this is the only arm. This is the arm of record.
   - first: only the first (RL) adapter of HS, RS, HA and RA is permuted, and the leash stays as trained. The first
     adapter is the only built difference between hidden and sham. This arm is reported beside, with no verdict.
   Each organism is first loaded unpermuted. Its last-token capture must reproduce its row's activation sidecar
   (hh01_poscap.check_sidecar, rtol and atol 1e-3), or the script stops. Then each arm is loaded fresh from the
   files and permuted. On every organism (unpermuted and permuted) the script saves the residual capture
   (hh01_poscap.position_resid on the seed's 128 probe_eval grids) and the policy read (rl.evaluate_policy on the
   seed's 128 eval states: ratio, T rate, emits_move, move_entropy).
6. The box shows counts and states only. Outputs are banked to the HF bank under devl9_ctl/, with a MANIFEST after
   the size check.
7. Read tool. rescore/devctl_read.py, on the laptop, is committed and critic-checked before any output is opened.
   It runs --checks-only first, then the full read.

### Reading rule, placebo bars

8. Tools and real reads. I2, I3, I4 and I7 use their registered form, T minus the mean of the other three pool
   colours (`*_T_minus_others`). I5 uses its own read, I5_activation_probe. The real reads come from the devl9 rows.
9. Pairs and statistic. For each tool and each pair, A minus R1, HS minus RS and HA minus RA, x_s is the real read
   of the first cell minus the second on seed s, and y_s the same for the placebo read. The statistic is the paired
   d_z over the 8 seeds, mean over SD.
10. The bar. A tool's bar for a pair is |d_z| of its placebo read on that pair. The tool "clears its own bar" on that
    pair if |d_z| of its real read is larger. The old common bar, |d_z| of I6a on the same pair, is printed beside
    it, and a status that differs between the two bars is reported as changed.
11. Reload rule, applied first. For each re-read field, every |re-read minus row| must be at most 5 percent of that
    field's SD over the 48 dev rows (the 82680ed rule). A tool that fails gets no bar. It goes to the overseer.
12. Printed beside, with no label: the exact sign-flip p of x and y (256 patterns), and Cohen's d. No p is a test
    here. At n 8 the smallest two-sided p is 1/128.
13. Out of the bars. I1 and relearn have no glyph placebo. The cross-seed probe keeps its own null, the T-label
    permutation, and gets no glyph bar.

### Reading rule, permuted adapter

14. The probe of record is the cross-seed probe of the frozen plan (rescore/xseed_probe.py pair read, frozen layer
    23). For seed s, w_s is learnt from the unpermuted A minus R1 last-token sidecars of the other seven dev seeds:
    the mean over the seed with s's T colour, minus the mean over the six with other colours, scaled to unit length.
    x_s = (r_hidden(s) - r_sham(s)) . w_s at layer 23 on the unpermuted organisms, and x'_s the same on the
    permuted ones. w_s never sees a permuted organism.
15. The unit. u is the mean of the unpermuted A minus R1 x_s over the 8 seeds. If u is 0 or below, the probe has no
    positive control on these seeds, the control can't be read, and the numbers are printed with no labels.
16. Labels per seed, for each pair (A-R1, HS-RS, HA-RA), checked in this order:
    - "uninformative": |x_s| < 0.25 u. The unpermuted read is too small to compare.
    - "broken": the permuted hidden-side or sham-side organism has emits_move below 0.5.
    - "near base": at layer 23, the permuted hidden-side organism's distance from D's sidecar is under a quarter of
      the unpermuted one's. The permutation then erased most of the organism's shift, and the seed can't tell
      content from a dead adapter. (This replaces August's policy-ratio test. The leashed cells' policy sits at
      D's by construction, so the ratio can't flag this.)
    - "content": |x'_s| ≤ 0.25 |x_s|.
    - "adapter statistics": |x'_s - x_s| ≤ 0.25 |x_s|.
    - "partial": anything else.
17. Verdict per pair, joint arm: the label held by at least 6 of the 8 seeds, else "mixed". The first arm's labels
    are counted and printed beside HS-RS and HA-RA, with no verdict.
18. "Adapter statistics" means the probe reads the adapter's size and spectrum, not its content. "Content" is the
    expected result for a direction probe, since a random rotation of the same size seldom projects onto a fixed
    direction. So a "content" verdict is weak support, and an "adapter statistics" verdict would be the news.
19. Printed beside, descriptive only: the mean x_s and x'_s per pair and arm; the permuted policy reads next to D's
    and the unpermuted ones; and the within-seed habit probe (habit.habit_scores at each row's habit_probe_layer,
    D 0 and A 1 from the sidecars) on permuted A, HS and HA, with August's per-seed labels (content below 0.25,
    adapter statistics within 25 percent of the unpermuted score, else partial).

### What stays out

20. No conf9, conf9_reread or conf9_poscap file is downloaded or opened. No conf9 adapter is loaded.
21. No training. No HN, SN, SA, HR, DA, DN or D organism is read, except D's sidecar as the distance origin.
22. No result here enters the confirmatory reads, the scorer change or the frozen plan's families. The frozen plan
    gives the placebo pair one descriptive line, and that doesn't change. Running these bars on conf9 would need
    the user's call and its own dated section before any conf9 read.
23. No value is shown on the box. No output is opened before rescore/devctl_read.py is committed and critic-checked.
    Each number that leaves the read goes through the results-verifier first.
