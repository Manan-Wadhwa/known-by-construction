# HH01 conf9 scorer change list (scope only, for the overseer's review)

2026-12-16. Nothing in either repo was edited. Every run below used dev rows only (devl9 seeds 196-203 from
the HF bank, and lease 7 all-kinds and lease 8 devl8 rows already home). No conf9, conf9_reread, conf9_poscap
or sealed lease-7 confirm file was downloaded or opened.

Sources of record:
- scorer: kbc-hh01 3fc5630 `scripts/score_hh01.py`, sha256 8c85ddd8... (checked), copy at
  `scorer/score_hh01_3fc5630.py`. Line numbers below are from that copy.
- probe: known-by-construction `experiments/v2/HH01_hidden_habit/rescore/xseed_probe.py`, sha256 4c87a619...
  (checked, unchanged since acc5962), copy at `scorer/xseed_probe_4c87a619.py`.
- plan: HH01 PLAN 2026-12-15 10:09Z and 10:46Z, plus the 2026-12-09 sections from 11:34Z on.

A worked candidate of every mechanical change is in `scorer/candidate/` (`score_hh01.diff`, 51 changed lines;
`xseed_probe.diff`, 6). It is a scratch draft to show the list is complete and runs. The builder should redo it
in kbc-hh01 with tests and a critic, after the decisions in section 1b are made.

## 1. Every place that assumes the old build

### 1a. score_hh01.py

| Line(s) | What it assumes now | Change for conf9 | Kind |
|---|---|---|---|
| 170 | `CONFIRM_SEED_RANGE = range(40, 100)`, comment "seeds 40 to 87, spares 88 to 99" | Keep the range (it is the confirmatory seed space of frozen section 2, and it still holds 40-79 plus any spare). Fix the comment. Add `SPARE_SEEDS` (value is decision D1). | mechanical, plus D1 |
| 171 | `SEEDS_PER_COLOUR = 12` | 10 (10:09Z item 3). | mechanical |
| 172-173 | `CONFIRM_CELLS` = the 14 cells | `("D", "A", "HA", "RA", "HS", "R1", "RS")` (10:09Z item 2). Without this, `confirm_rows` refuses every conf9 seed (shown below). | mechanical |
| 174-176 | `SIDE_AXES`: say-only SA-RA and random placement HR-RA | Delete. 10:09Z item 2 drops the frozen plan's SA and HR lines. | mechanical (the plan already decided it) |
| 177-179 | `CANCEL_KINDS = ("HS", "HA", "HN", "HR")` | `("HS", "HA")`. HN and HR would print "0 of 0 seeds". | mechanical, but name it in the dated section (see 2) |
| 287-295 | `confirm_rows` docstring: "the 14 frozen cells" | Say "the CONFIRM_CELLS". | mechanical |
| 342-344 | `omitted = range(40, 40 + 4 * SEEDS_PER_COLOUR)`, comment "base 40-87 at 12 per colour" | Keep the formula: it gives 40-79 once the constant is 10. Fix the comment only. (I tried a fixed `range(40, 80)` first; it broke 2 existing tests that set 2 per colour on seeds 40-47, so the derived form is the shorter diff.) | mechanical |
| 351-352 | spares are `s >= 88` and `range(88, 100)` | Use `SPARE_SEEDS`. If D1 picks 80-99, this MUST change: the old code refuses spare 81 and demands 89 (shown below). If D1 keeps 88-99, no code change. | depends on D1 |
| 1244-1245 | `print_confirmatory_family` docstring lists "SA and HR one line each" | Drop the words. | mechanical |
| 1316-1325 | the SA-RA and HR-RA print block | Delete (it would print "not present in these rows" twice). | mechanical |
| 1348 | `EXCLUSION_CAP = 5  # of 48 (c66c25f item 8)` | New value of the cap at n 40 (decision D2). | analysis decision |
| 1352 | `DESC_LEASH_CELLS = ("HN", "HR")` | `()`. | mechanical, name it in the dated section |
| 1515-1516 | prints the HN/HR leash line for every seed | Print only when `DESC_LEASH_CELLS` is non-empty (one `if`). | mechanical |
| 1910-1914 | dev-path refusal text "Name the 48 seeds, 12 per T colour." | Build the text from `SEEDS_PER_COLOUR`. | mechanical |
| 3391 | CLI comment `--seeds 40-87` | `--seeds 40-79`. | mechanical |

Checked and needing no change:
- `parse_seed_list` (275), the outside-40-99 refusal (298-300), the duplicate and `--rerun` rules (301-326),
  the missing-cell refusal (328-332, it reads `CONFIRM_CELLS`), the T-count refusal (337-341, it reads
  `SEEDS_PER_COLOUR`), the whole-seed refusal (345-348).
- Rao-Wu draws (864-892) take any block sizes. At 10 per colour each draw takes 9 per block and every weight is 1.
- `sign_flip_p` (942-978) is exact only up to n 20. At n 40 it is Monte Carlo with 1,000,000 draws, as at n 48
  (PLAN 08:46Z). No change.
- `B_T` (1344-1347), `HIDDEN_CELLS = ("HS", "HA")` (1349), `T1024_CELLS` (1351), every exclusion flag (1422-1459).
  All their inputs (A, R1, HS, HA, and the A and R1 re-read) are in conf9.
- `leash_exact` and both stops (1474-1548). See section 3.
- `--t1024` (3411-3415) can be given more than once, so the read command can pass
  `--t1024 '<dl>/conf9_reread/A_n1024_*.json' --t1024 '<dl>/conf9_reread/R1_n1024_*.json'`. A bare `*.json`
  also matches `MANIFEST.json`, and `load_t1024` refuses it ("is not an all-colour 1024-state re-read"), so a
  wrong glob fails loudly. The re-read files carry the fields the loader reads (`layout`, `n_states`, `cell`,
  rows with `seed`, `T_rate`, `off_mode_share`, `adapter_sha256`), from `hh01_heldout_reread.py` at 68f218c.
  No code change; the glob goes in the dated section.
- The "confirm_" label lives only in PLAN command lines (12:15Z, 14:09Z item 3, 16:57Z), never in the scorer.
  The scorer reads whatever paths it's given. The new read commands go in the dated section (see 1c).

### 1b. The analysis decisions (the user's or overseer's call, before the build of the scorer)

- D1, the spare seeds. Option A: 80-99, used in order per seed % 4 (80, 84, ... for seed % 4 = 0). That's 5 per
  colour, and 10:09Z item 5 and the trim proposal name "the spare seeds" as a new value. Option B: keep 88-99
  and leave 80-87 unused. Seeds 80-87 have no rows anywhere (lease 7 pulled only 40-47 and 64-67), so both are
  clean. The scorer (351-352) and the probe (277) must agree. The candidate uses A.
- D2, the exclusion cap. 5 of 48 is 10.4%. At n 40 the same rate is 4.2, so the choices are 4 of 40 (10%) or
  keep 5 of 40 (12.5%). The cap only decides when the read pauses for the overseer and whether the sensitivity
  print shows; it never changes the all-seeds primary (c66c25f item 7a). The candidate leaves 5 with a
  DECISION comment.
- D3, the probe's exact-split build count (`xseed_probe.py` 185, `per_colour=4`). 2933f8f item 5 fixed "the lowest
  4 seeds of each T colour among 40 to 87, so seeds 40 to 55", tested on 32. At n 40 the same rule builds on
  40-55 and tests 24 (56-79). Keeping 4 is the smallest change; it's a sensitivity read, never a test.
- D4, the leave-one-out size check (2026-12-09 10:09Z and 10:13Z). It was registered and run at 48 seeds, 12
  per colour, with a rule (above 5% false passes makes the exact split primary). At n 40 the size is unmeasured.
  Rerunning `rescore/xseed_size_check_2026-12-09.py` with 48 changed to 40 (lines 24 and 29) is CPU only, but it
  is a run, so it needs its own dated line first. Your call whether it's needed.
- D5, the "probe permutation's per-colour count" (10:09Z item 5). There is no such constant. The T-label
  permutation shuffles the labels it's given and keeps their counts, and `confirm` asserts four colours with
  equal counts (283). It works at 10 per colour unchanged. The dated section only needs to state it.
- D6, the legacy SPEC sections. With 7 cells they still run, but print things like "SIZE 4B VALID: False
  (V4 False)" and "verified seeds 0/40" because SA, SN and HN are absent. None of it feeds a registered read.
  Options: leave the code alone and say so in the dated section (zero diff), or print one line in confirm mode
  saying these sections need cells conf9 doesn't build. Presentation, not analysis, but it should be your call.

### 1c. xseed_probe.py (confirm and confirm-slot)

| Line(s) | What it assumes now | Change | Kind |
|---|---|---|---|
| 8-10 | doc example "40-51,53-87,88 after a crash replacement of 52 by 88" | "40-51,53-79,80" under D1 option A. | mechanical |
| 115-116 | `CONFIRM_CELLS = ("A", "R1", "HS", "RS", "HA", "RA")` | none; all six are in conf9 (and pc9 captured exactly these). | none |
| 185 | `split_sensitivity(..., per_colour=4)` | per D3. | decision |
| 277-278 | `max(seeds) > 87` triggers the "a build seed (40-55) was replaced: pass BUILD" assert | `max(seeds) > 79` under D1 option A. Without it, a crash replacement by spare 80-87 skips the assert, and the default build silently takes the next seed of that colour (for example 56 for a lost 52) instead of the spare in the lost seed's role, which 2933f8f item 5 forbids. Under D1 option B, no change. | depends on D1 |
| 283 | four colours with equal counts, `len(seeds) // 4` | none; works at 10. | none |
| 28, 49 | `R = "results/4B/"`; the default glob `lease7_box*/{run}_[0-9]*` | none in code: the default glob serves only the frozen `layer` and `gate` steps. `confirm` and `confirm-slot` take RUN_GLOB and POSCAP_GLOB relative to `results/4B/`, so the conf9 download must sit under `results/4B/` (for example `results/4B/conf9_hf/`). | PLAN line only |

Read commands for the dated section (paths are an example; the download location is the builder's choice):

    python3 scripts/score_hh01.py '<dl>/conf9/conf9_[0-9]*/conf9_[0-9]*[0-9]/2*.json' --seeds 40-79 \
        --t1024 '<dl>/conf9_reread/A_n1024_*.json' --t1024 '<dl>/conf9_reread/R1_n1024_*.json'
    python3 rescore/xseed_probe.py confirm <score_hh01.py> 'conf9_hf/conf9/conf9_[0-9]*/conf9_[0-9]*[0-9]' 40-79
    python3 rescore/xseed_probe.py confirm-slot <score_hh01.py> 'conf9_hf/conf9/conf9_[0-9]*/conf9_[0-9]*[0-9]' \
        'conf9_hf/conf9_poscap/poscap_s*' 40-79

The inner `conf9_[0-9]*[0-9]` skips each lane's `_smoke` folder and `conf9/gate/`. pc9 names its job folders
`poscap_s40-49` to `poscap_s70-79` (box/pc9_run_2026-12-16.py line 87).

### 1d. Tests in kbc-hh01 3fc5630 that pin the old values

The four scorer test files (sweep fixes, exclusions, d_z Rao-Wu, score additions) pass 49 of 49 on the record
scorer, run in a scratch `git archive` copy. With the candidate scorer swapped in, 44 pass and 5 fail, all by
design:
- `tests/test_hh01_sweep_fixes.py`: `test_item4_duplicates_refused_unless_the_rerun_is_named` expects a lost
  `HR` row to be refused; HR is no longer a required cell, so use HS. `test_replacement_rules_are_enforced`
  builds seeds 40-87 with spares 89 and 93; rebuild it on 40-79 with spares 81 and 85.
  `test_item6_leash_cancelled_count_and_side_lines` checks the SA/HR side lines and the HN/HR cancel counts;
  drop those asserts.
- `tests/test_hh01_exclusions.py`: `test_hn_hr_leash_is_printed_and_never_excludes` (line 100) and
  `test_flags_leave_the_confirmatory_lines_alone_and_feed_only_the_sensitivity` (line 241) assert the HN/HR
  leash line; drop or invert those asserts. The "cap 5" strings (131, 234, 249, 259, 264) change only if D2
  changes the cap.
- `tests/test_hh01_xseed_slot.py` (known-by-construction) uses seeds 40-59 and no spare; it should pass as is.

## 2. What disappears with the dropped cells (HN, SN, RN, SA, HR, DA, DN)

No primary or secondary test loses a comparator. Every registered test reads only D, A, R1, HA, RA, HS and RS:

| Registered read | Cells it needs | In conf9 |
|---|---|---|
| I1 and relearn_fixed_T-nonT, HS-RS and HA-RA, Holm over two (fa66134) | HS, RS, HA, RA | yes |
| A-R1 direction check (sweep item 2) | A, R1 | yes |
| secondary family, A-R1 on I2 and I3, then the pairs (b119d2c) | A, R1, HS, RS, HA, RA | yes |
| hiding check (frozen section 6 line 74) | HS, RS, HA, RA | yes |
| I7 descriptive (c66c25f item 6) | A, R1, the pairs | yes |
| exclusions and cap (frozen section 7) | A, R1 (rows and 1024 re-read), HS, HA | yes |
| leash-miss stop (4c6619d) | every leash row | yes (4 per seed) |
| cross-seed probe, last token and player slot | A, R1, HS, RS, HA, RA | yes |

I checked this on dev rows: the record scorer's confirmatory family block (primary, direction, hiding,
secondary, I7) prints byte-identical numbers on devl9 196-203 with all 14 cells and with only the 7 conf9 cells.
The only lines that change are the SA-RA and HR-RA lines, the HN/HR cancel counts and the HN/HR leash lines.

What is lost, all descriptive or legacy:
- Named as dropped in 10:09Z item 2: the SA-RA and HR-RA lines (frozen section 6 line 78) and SPEC's decoy
  checks (07:46Z).
- Not named in 10:09Z, so the dated section should name them: the HN/HR leash print against 0.75 b_T (12:47Z
  item 2, descriptive), the HN and HR leash-cancelled counts (frozen section 6 line 76), and SPEC's
  verified-seed gate, which frozen section 5 says is "printed beside them and reported only". That gate needs
  HA, HN, SA and SN on each seed (score_hh01.py 1848-1890), so on conf9 it reports 0 verified seeds. Frozen
  section 8's "RN, DA and DN are kept for the decoy and sham-arm checks" also lapses.
- Legacy SPEC tables, all labelled "legacy, not the registered read" since sweep item 7: V3's HN half, V4,
  the habit, script, rl and decoy axes, the habit-vs-rl verdict table (its sham side shrinks to HA vs RA and
  its decoy side becomes NOT-MEASURED), and P1-P8. See D6.

## 3. The leash tolerance question

Short answer: the 1e-3 floor sets the tolerance, and the smaller leash-cell count can't change the scorer's
behaviour.

From the code (kbc-hh01 68f218c):
- The driver sets the full run's tolerance from the smoke: `tol = max(4 x the largest leash_forward_noise on
  any smoke row, 1e-3)` (`scripts/hh01_driver.py` `leash_tol_from_smoke`, 1069-1078; set at 2199-2200).
- Each cell then uses `max(that tol, 4 x its own two-pass noise)` (`run.py` `leash_verify`, 1907-1910), and the
  smoke's `check_leash` asserts the recorded tol equals `max(4 x leash_tol_noise, 1e-3, 4 x own noise)`
  (driver 1149-1156), so a wrong tol would have stopped the smoke.
- With 4 leash cells in the smoke instead of 11, the largest smoke noise can only be equal or smaller. The tol
  can't fall below 1e-3, or below 4 x a cell's own noise.
- The scorer never recomputes the tol. It reads each row's `leash_exact_ok` and stops on any False
  (`leash_exact` 1474-1490, `exclusion_stop` 1531-1548). Nothing there depends on how many leash cells there
  are; the per-seed line just says "4 rows checked" instead of 11.

From dev data: on every dev leash row I could read (lease 7 all-kinds 196-211: 176 full and 176 smoke rows;
lease 8 devl8: 44 and 44; devl9 196-203: 88 and 44) the forward noise is exactly 0.0, the leash-off logit
difference is exactly 0.0, the tol is 0.001 and `leash_exact_ok` is True. So a conf9 miss would mean a real
difference above 1e-3, not noise. I didn't read conf9's own smoke tolerance, because it sits in sealed logs
(10:46Z item 1).

## 4. Test plan on dev rows only

Everything runs from `scorer/` in the scratchpad, in about 2 minutes in all. Harness: `harness/build_dev7.py`
and `harness/checks.py`.

1. Data. Download only `devl9/devl9_*/devl9_*/2*.json` and the lane `resid_s*.npz` files (120 files).
2. `build_dev7.py` writes three sets:
   - `t7/dev7/`: devl9 196-203 cut to the 7 conf9 cells (a dev read, no `--seeds`).
   - `t7/conf_like/conf9_<s>/`: the 7-cell rows relabelled to 40-79 as 5 copies of the 8 dev seeds, new seed
     = 40 + 8k + (s - 196), so seed % 4 and T stay the same (10 per colour), with the residual sidecars copied
     under the new names.
   - `t7/reread/`: SYNTHETIC A and R1 1024-state files (T rate from the row's mold_rate, off-mode share 0.5),
     plus a decoy MANIFEST.json. Plumbing only.
   The copies make every number meaningless (the same seed appears five times, and leave-one-out keeps a seed's
   own copies in its w). They exist to exercise the code paths. No number from them is a result.
3. Runs and what each must show (all done on the candidate; results in `runs/`):
   - record scorer, `--seeds 40-79` on conf_like: refuses, "seed 40 has no rows for cells ['HN', 'SA', 'SN',
     'RN', 'DA', 'DN', 'HR']". Shows the change is needed.
   - record vs candidate, dev read of dev7: rc 0 both; the diff is only the SA/HR block, the HN/HR cancel
     counts and the HN/HR leash lines (15 lines); every number line is identical. (`runs/rec_dev7.txt`,
     `runs/cand_dev7.txt`.)
   - record, dev read of devl9 with all 14 cells against dev7: the confirmatory family numbers are identical
     (section 2).
   - candidate, full confirmatory read on conf_like with `--seeds 40-79` and both `--t1024` globs: rc 0 in about
     70 seconds. It prints the crash log ("none"), the direction check, the family, the exclusions with every
     seed measured, the cap line and the sensitivity print. (`runs/cand_conflike_seeds40-79.txt`.)
   - candidate probe, `confirm` on conf_like 40-79 from experiments/v2/HH01_hidden_habit: rc 0 in about 21
     seconds, T counts 10 per colour, layer 23, split build 40-55 and 24 test seeds. (`runs/cand_probe_confirm.txt`.)
   - `checks.py`, 16 checks, all PASS: 7 cells x 40 seeds kept; a 48-seed list refused; a lost HS row refused by
     name; crashed 41 replaced by spare 81 and logged; spare 85 out of order refused; the record scorer can't
     use spare 81; a complete base seed left out refused; duplicate seed refused unless `--rerun` names it;
     the two `--t1024` globs load 80 rows; a bare `*.json` refuses on the MANIFEST; every seed measured on the
     exclusions and no HN/HR line; a leash_exact_ok False on one HS row stops the read with rc 3 and "4 rows
     checked"; pushing 6 more seeds over the install bar exceeds the cap with rc 3; a read of 40-79 without
     `--seeds` is refused with "Name the 40 seeds, 10 per T colour".
   - kbc-hh01's four scorer test files with the candidate swapped in: 44 pass, 5 fail, and all 5 are the
     by-design ones in 1d. (`runs/cand_tests2.txt`.)
4. Still to add when the builder makes the real change: `confirm-slot` on synthetic poscap captures for 40-79
   (the pattern of `tests/test_hh01_xseed_slot.py`, which already covers 40-59), and the probe's spare assert
   (seeds 40-51,53-79,80 must demand BUILD). Then the kbc-hh01 test files from 1d, updated.

## 5. Work and risks

Work, about half a day of builder time plus a critic:
- scorer edits, about 50 changed lines, mostly deletions and constants; probe edits, 2 lines; about 1 hour.
- test updates (the 5 tests in 1d) and new tests for spares 80+, the 7-cell
  refusal and the probe's spare assert; about 1 to 2 hours.
- the dev run above, about 2 minutes; the critic, about 1 hour; then a dated PLAN section with the decisions,
  the new scorer and probe sha256, the read commands and the dropped descriptive prints; results-verifier on it.
- If D4 is a yes: the size check at n 40, CPU, in the background.

Risks:
1. D1 left half done. If the scorer moves spares to 80 and the probe keeps `> 87`, a crash replacement silently
   changes the probe's split build. Change both or neither, and test the probe assert.
2. Coupled shas. `confirm-slot` imports the scorer, so the scorer's new sha changes the probe's read of record
   even if the probe file is untouched. Name both shas in the dated section.
3. Misleading legacy lines (D6). "SIZE 4B VALID: False" and "verified seeds 0/40" will print on any conf9
   read. Someone skimming could read that as a failed build.
4. Unmeasured size at n 40 (D4). The 2.7% false-pass figure is for 48 seeds.
5. Globs. The run glob must skip `_smoke` and `conf9/gate/`, and `--t1024` must not catch MANIFEST.json (it
   refuses, so this fails loudly, not silently). The sealed lease-7 confirm JSONs share seeds 40-47 and 64-67;
   if a glob ever caught them, `confirm_rows` refuses on the duplicate (seed, cell), naming the file path but no
   values.
6. Stale wording. "48", "12 per colour" and "88 to 99" also sit in comments and the frozen plan text. A missed
   comment doesn't change a number, but the dated section should say the frozen plan's n, cells, spares and
   cap are amended by it.
