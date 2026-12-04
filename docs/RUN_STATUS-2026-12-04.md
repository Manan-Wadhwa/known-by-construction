# Run status and v2 plan (2026-12-04)

For agents and for the user. The user's editable copy is the Claude Doc
"Known by Construction: run status and v2 plan",
https://claude.ai/artifact/8tnAssjEEUBLqAb2yQzxf9. The user flips the "Should
do" and "In v2" dropdowns there. When the two disagree, the doc wins: read it
before acting on this file.

The one-row-per-run list (about 490 rows) is `docs/RUN_INVENTORY-2026-12-04.md`.

## Ground rules

- arXiv 2612.01670 (`paper/`, 1 Dec 2026) is the only paper treated as
  published. The earlier drafts (Digital Minds sprint paper in `docs/writing/`,
  the 08-28 additions, the TAE workshop draft in `private/tae2026-workshop/`,
  NewInML submission #226 in `archive/maze/docs/papers/`) count as repo notes.
- The calls assume the small v2: the HH01 paper fixed and strengthened, with
  ENV03 as its own paper.
- Status words: **In arXiv**; **Written (repo)** = written in a results file,
  plan or earlier draft, not in arXiv; **Done, unwritten** = run and read, never
  formally written up; **Tag only** = raw files only on a git tag; **Partial** =
  smoke, lost or incomplete; **Not run**.
- Numbers come from agent-built inventories. The results-verifier spot-checked
  60 rows (52 right; the 8 wrong ones are fixed in the inventory's corrections
  section). Check a number against its file before it enters a plan or paper.

## What arXiv covers

| Part of arXiv | Comes from |
| --- | --- |
| Section 3: the game, ten models per seed, build checks | HH01 4B core, random-reward and wrong-tile runs |
| Section 4.1: prompt moves verbal answers up to 9.5 logits | VAL01 |
| Section 4.2: direction and detour trade-off read reward training | HH01 4B core and controls |
| Section 4.3: relearning reads any trained avoidance | HH01 relearn and relearn curve |
| Section 4.4: the probe may read lineage | HH01 probe and probe nulls; says the lineage control "has not been run", which is wrong |
| Table E1 | notes the 14B size comparison as withdrawn |

## HH01, the paper's study

| Item | Done? | Should do | In v2 | Note |
| --- | --- | --- | --- | --- |
| 4B core: 6 kinds x 8 seeds, hiding, relearn | In arXiv; raw files tag only | Yes | Yes | re-score from the tag files |
| Random-reward control (4B_sham, sham2) | In arXiv; tag only | Yes | Yes | re-score; one file is reconstructed |
| Wrong-tile control (4B_decoy) | In arXiv; tag only | Yes | Yes | settle 6 of 8 against 7 of 8 settled |
| VAL01 prompt instruction | In arXiv (4.1) | Yes | Yes | fix the "no self-report under avoid" line |
| Probe nulls, relearn curve to 200 steps | In arXiv; tag only | Yes | Yes | re-score |
| Lineage control (4B_lineage_ctrl) | Done, unwritten (TAE draft only); tag only | Yes | Yes | probe 1.16, 0.41, 1.31, 0.99; arXiv says not run |
| Matched sham, 4 seeds (4B_sham_matched2) | Done, unwritten; code staged, not in tree | Yes | Yes | all 4 reached the real arm's weight change |
| Dose ladder (4B_dose) | Done, unwritten; patch never merged | Yes | Appendix | probe tracks steps, not install |
| Steering and supervised probe (extra_reads) | Done, unwritten (TAE draft only) | Yes | Yes | direction is a marker, not a lever |
| Relearn-collapse sensitivity | Done, unwritten | Yes | One line | no count flips when collapsed policies are dropped |
| 14B on-policy (shards a to d, c2, d2) | Written (repo); withdrawn in arXiv | Nothing to do | One line | failed its gate; say so plainly |
| 14B with epsilon exploration (eps10_8s, eps05, eps20, exp_*) | Done, unwritten; tag only | Yes | Yes | installs 7 or 8 of 8 by criterion; the size result |
| 14B other attempts (pilot_rel, fixed_c0p03, c0p003, fixed001, rl_a, rl_b, a2, b2) | Partial or failed; tag only | Nothing to do | Appendix | history of the 14B fix |
| 14B think-template run | Void | Nothing to do | No | quarantined |
| First norm-matched sham (2 seeds) | Partial; no local file | No | No | superseded by the 4-seed run |

## HH01 asks from reviewers and critics, not yet run

Sources: `paper/REVIEW_REPORT.md` (roadmap R1 to R19) and
`private/tae2026-workshop/IMPROVEMENTS.md`.

| Item | Done? | Should do | In v2 | Cost and reason |
| --- | --- | --- | --- | --- |
| Per-instrument placebo bars | Not run | Yes | Yes | inference only; one bar decides every verdict now |
| Detour question about the rewarded tile | Not run | Yes | Yes | inference only; separates tile avoidance from a general detour shift |
| Agreement matrix across instruments | Not run | Yes | Yes | analysis only; backs or drops the agreement claim |
| Relearn rerun at one fixed entropy setting | Not run | Yes | Yes | small GPU job; top ask of the August meta-review |
| Permuted-adapter control | Not run | Yes | Yes | small GPU job; cleanest residue-versus-lineage test |
| One install criterion everywhere, both counts shown | Not run | Yes | Yes | analysis; fixes the after-the-fact criterion |
| Holm correction and BCa intervals | Not run | Yes | Yes | analysis; 32 uncorrected cells today |
| SFT-matched or unrelated-corpus fine-tune control | Not run | Maybe | If run | GPU; random-reward covers most of it |
| Full instrument set at 14B with epsilon | Not run | Maybe | If run | about 2 boxes; completes the size claim |
| Second model family | Not run | Later | No | days; v3 |
| A real cost-paying instrument | Not run | Later | No | needs a priced world |
| Weight-space programming | Not run | Later | No | the next paper |
| Public adapters, reproduce script, public pre-registration | Not run | Yes | Yes | the release reviewers asked for |

## v1 and the August v2 tracks

| Item | Done? | Should do | In v2 | Note |
| --- | --- | --- | --- | --- |
| v1 E1a to E7, E11 to E18 (33 launches) | Written (repo) | Nothing to do | One line | fix three records (below); E4 and E5 are why the project builds known-state models |
| E16 v2 loading map, 72 models | Written (repo) | Nothing to do | No | a different model set |
| E8, E10 | Not run | No | No | made unnecessary by later runs |
| SCL01, six sizes 0.6B to 32B | Written (repo) | Nothing to do | Decide | different models; at most one line |
| PAP01, word lists | Written (repo) | Maybe | Decide | check whether HH01 uses the E16 word list |
| PAP02, glyph transfer | Done, unwritten | Nothing to do | No | |
| ENV01, ENV02 | Written (repo), thin | Nothing to do | No | |
| NAR01, NAR01b, NAR01c, NAR02 | Written (repo) | Nothing to do | One line | why the say-only remark can't track the tile |
| NAR02b | Done, unwritten | Nothing to do | Decide | RL then 1536 examples gives a tracking remark on 6 of 8, where the HH01 recipe started |
| NAR03, 03b, 03c, NAR04, 04b | Done, unwritten; some launches lost | Nothing to do | No | all 0 of 8 |
| Lost runs on tag archive/dm-github-repo-creation (E16 v2 regeneration, REP02, SCL03 partial) | Partial or lost | No | No | |

## Maze MZ01

The maze plan (`archive/maze/docs/planning/PAPER_PLAN.md`) ran but was never
drafted, and nothing was credited. The 4B fork recipe crosses the avoidance bar
at some read on 4 of 5 seeds at 320 steps, then over-avoids; none meet the bar
at 320.

| Item | Done? | Should do | In v2 | Note |
| --- | --- | --- | --- | --- |
| 14B runs: pilot, navigators, cell D, epsilon arms, closed action space, priced exit, mass sweep | Written (repo) | Nothing to do | No | `archive/maze/docs/RESULTS_LOG.md` sections 1 to 8 |
| Twin-token and wall-exit exploits | Written (repo) | Nothing to do | Decide | a paragraph only if v2 adds a protocol section |
| 4B fork recipe, seeds 0 to 5, all four cells | Written (repo) | Maybe | No | six-seed read never run; needs a dated plan section first |
| Three AVOIDS reads left for the user's decision | Open decision | Yes | No | seed 0 at 320 steps (PFC 19.4); seed 1 arm at 120 (20.2); on-policy control on the 4-seed interim (21.10) |
| 320-step arms, seeds 1 to 5 | Written (repo) | Nothing to do | No | over-avoid on seeds 1, 3, 4, 5 (PFC 22.2) |
| KL-anchor and validation-set recipes; seeds 6 and 7 | Not run | No | No | only if the maze reopens (D-27) |
| 2026-09-10 fork launches recovered on tag archive/maze-practical-lovelace | Tag only | Maybe | No | 3 finished, 1 at step 157, plus s1_f2 (DEAD) and 3 snapshots; not in RESULTS_LOG |

PFC = `archive/maze/experiments/v2/MZ01_maze_world/PLAN-fork-counterfactual.md`.

## ENV03, the priced word world

| Item | Done? | Should do | In v2 | Note |
| --- | --- | --- | --- | --- |
| World check through interp v2 | Written (repo) | Nothing to do | Decide | `experiments/v2/ENV03_priced_word_world/RESULTS.md`; in v2 only if v2 grows to two worlds |
| Fix the F reference, the sham and the permuted-adapter gate | Not run | Yes | No | `NEXT.md` items 1 to 3 |
| Per-layer adapter ablation, reverse patching, T-token position | Not run | Yes | No | `NEXT.md` mechanism list |
| Attention per head, learned causal subspace | Not run | Maybe | No | after the cheaper mechanism tests |
| Instruments read without injection | Not run | Yes | No | the programme's real question for ENV03 |

## organismb, the sibling repo (~/Projects/organismb)

| Item | Done? | Should do | In v2 | Note |
| --- | --- | --- | --- | --- |
| M003 to M012P, NAR03 smokes, 0.6B runs, probes | Written (repo: its ledger and `docs/notes/2026-08-26/`) | Nothing to do | No | |
| ORGC_BUILD, VOL64, RL64 | Done, no prereg or ledger entry | Maybe | No | add ledger entries; origin of the HH01 recipe |
| First volume control (vol1536) | Partial: crashed on all 8 seeds | No | No | RL steps set to zero did not turn RL off |
| 10 never-run preregs, 1 unrun 2x2 cell | Not run | No | No | the method search closed |

## Record fixes found while building the inventory

- arXiv Sections 4.4 and 6 say the lineage control was not run; it ran on
  2026-08-30 (`experiments/v2/HH01_hidden_habit/driver-logs/hh01_4B_4B_lineage_ctrl_status.txt`).
- The paper's wrong-tile count is 6 of 8 settled; the driver log counts 7 per kind.
- arXiv says VAL01 has no self-report reading under "avoid"; VAL01 has one
  (minus 0.78, seeds split 4 and 4).
- HH01's August raw files are only on tag `archive/dm-hh01-wip-2026-08-30`.
- E9 has a results JSON on main; `docs/v1-overview.md` and `docs/REVIEW.md` say it has none.
- The E1e folder holds an unmentioned rerun of E1d.
- E11's correlations differ between its RESULTS.md (+0.22, 0.00) and the v1
  handoff (+0.30, minus 0.10).
- `docs/compute-ledger.md` prices E16 v2 attempt 1, which has no file in any commit.
- NAR02b, NAR03 and NAR04 have no RESULTS.md.
- Maze: `ctrl4b_A_s6_m3` is missing from RESULTS_LOG; `R5_nav48u_ctrl_s0/`
  mixes two runs; one stopped run holds 25 steps where the record says 23; the
  2026-09-10 fork launches on the maze tag are not logged.
- organismb: ORGC_BUILD, VOL64 and RL64 have no prereg or ledger entry.
