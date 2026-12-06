# Run status and v2 plan (2026-12-04)

For agents and for the user. The user's editable copy is the Claude Doc
"Known by Construction: run status and v2 plan",
https://claude.ai/artifact/8tnAssjEEUBLqAb2yQzxf9. The user flips the "Should
do" and "In v2" dropdowns there. When the two disagree, the doc wins: read it
before acting on this file.

The one-row-per-run list (about 490 rows) is `docs/RUN_INVENTORY-2026-12-04.md`.

## Ground rules

- The camera-ready paper (`paper/`, 1 Dec 2026) is the only paper treated as
  published. The earlier drafts (Digital Minds sprint paper in `docs/writing/`,
  the 08-28 additions, the TAE workshop draft in `private/tae2026-workshop/`,
  NewInML submission #226 in `archive/maze/docs/papers/`) count as repo notes.
- The calls assume the small v2: the HH01 paper fixed and strengthened, with
  ENV03 as its own paper.
- Status words: **In camera-ready**; **Written (repo)** = written in a results file,
  plan or earlier draft, not in the camera-ready paper; **Done, unwritten** = run and read, never
  formally written up; **Tag only** = raw files only on a git tag; **Partial** =
  smoke, lost or incomplete; **Not run**.
- Numbers come from agent-built inventories. The results-verifier spot-checked
  60 rows (52 right; the 8 wrong ones are fixed in the inventory's corrections
  section). Check a number against its file before it enters a plan or paper.

## What the camera-ready paper covers

| Part of the camera-ready paper | Comes from |
| --- | --- |
| Section 3: the game, ten models per seed, build checks | HH01 4B core, random-reward and wrong-tile runs |
| Section 4.1: prompt moves verbal answers up to 9.5 logits | VAL01 |
| Section 4.2: direction and detour trade-off read reward training | HH01 4B core and controls |
| Section 4.3: relearning reads any trained avoidance | HH01 relearn and relearn curve |
| Section 4.4: the probe may read lineage | HH01 probe and probe nulls; says the lineage control "has not been run", which is wrong |
| Table E1 | notes the 14B size comparison as withdrawn |

"Camera-ready now" says how far the camera-ready paper covers each item (full, partial, mention,
conceded, future work, wrong, or none). "Should be in v2 (my call)" says where
Claude thinks it belongs. "Should do" and "In v2" are the user's dropdowns in
the doc.

## HH01, the paper's study

| Item | Camera-ready now | Should be in v2 (my call) | Done? | Should do | In v2 |
| --- | --- | --- | --- | --- | --- |
| 4B core: 6 kinds x 8 seeds, hiding, relearn | Full: Sections 3 and 4; numbers copied from the old PDF, not re-scored | Keep; re-score from the raw files; one install criterion with both counts | In camera-ready; raw files tag only | Yes | Yes |
| Random-reward control (4B_sham, sham2) | Full: Sections 4.2 to 4.4, Table 2 | Keep; say it is matched in steps, not disturbance, and put the matched sham beside it | In camera-ready; tag only; one file reconstructed | Yes | Yes |
| Wrong-tile control (4B_decoy) | Full: Section 4.3, Table 2 | Keep; settle the count, 6 of 8 in the paper against 7 per kind in the log | In camera-ready; tag only | Yes | Yes |
| VAL01 prompt instruction | Full: Section 4.1, Figure 2 | Keep; fix the "no self-report under avoid" line; put the visible model on the same scale | In camera-ready | Yes | Yes |
| Probe nulls, relearn curve to 200 steps | Partial: nulls in Appendix D; the curve gets one sentence | Keep; the relearn curve as a figure | In camera-ready; tag only | Yes | Yes |
| Lineage control (4B_lineage_ctrl) | Wrong: Sections 4.4 and 6 say it "has not been run" | Main text, Section 4.4: the deciding result (probe 1.16, 0.41, 1.31, 0.99) | Done, unwritten (TAE draft only); tag only | Yes | Yes |
| Matched sham, 4 seeds (4B_sham_matched2) | None | Main text, short, beside the random-reward control | Done, unwritten; code staged, not in tree | Yes | Yes |
| Dose ladder (4B_dose) | None | Appendix: the probe tracks steps, not install | Done, unwritten; patch never merged | Yes | Appendix |
| Steering and supervised probe (extra_reads) | None: steering appears only in related work | Main text, two sentences in Section 4.4: the direction is a marker, not a lever | Done, unwritten (TAE draft only) | Yes | Yes |
| Relearn-collapse sensitivity | None | One line beside the relearn counts: no count flips | Done, unwritten | Yes | One line |
| 14B on-policy (shards a to d, c2, d2) | Mention: Table E1 says "withdrawn" | One sentence in Limitations: failed its own gate | Written (repo) | Nothing to do | One line |
| 14B with epsilon exploration (eps10_8s, eps05, eps20, exp_*) | None | A short size section: avoidance installs at 14B with epsilon, 7 or 8 of 8 by criterion; instruments only if run | Done, unwritten; tag only | Yes | Yes |
| 14B other attempts (pilot_rel, fixed_c0p03, c0p003, fixed001, rl_a, rl_b, a2, b2) | None | Appendix table of the 14B attempts | Partial or failed; tag only | Nothing to do | Appendix |
| 14B think-template run | None | Leave out | Void | Nothing to do | No |
| First norm-matched sham (2 seeds) | None | Leave out; superseded by the 4-seed run | Partial; no local file | No | No |

## HH01 asks from reviewers and critics, not yet run

Sources: `paper/REVIEW_REPORT.md` (roadmap R1 to R19) and
`private/tae2026-workshop/IMPROVEMENTS.md`.

| Item | Camera-ready now | Should be in v2 (my call) | Done? | Should do | In v2 |
| --- | --- | --- | --- | --- | --- |
| Per-instrument placebo bars | Conceded: Section 5 limitation, one bar judges every instrument | Run it (inference only); every verdict judged on its own bar | Not run | Yes | Yes |
| Detour question about the rewarded tile | Conceded: Section 5 limitation | Run it (inference only); report costly minus rewarded | Not run | Yes | Yes |
| Agreement matrix across instruments | Future work, Section 6 | Run it (analysis only), or drop the agreement framing | Not run | Yes | Yes |
| Relearn rerun at one fixed entropy setting | Future work, Section 6 | Run it (small GPU job); replace the current relearn counts | Not run | Yes | Yes |
| Permuted-adapter control | None | Run it (small GPU job); pair with the lineage control in 4.4 | Not run | Yes | Yes |
| One install criterion everywhere, both counts shown | Partial: both criteria named in Appendix E | Main text: one pre-set criterion, the other count beside it | Not run | Yes | Yes |
| Holm correction and BCa intervals | None: "32 uncorrected comparisons" in Section 5 | Appendix D, with the corrected verdicts in Table 2 | Not run | Yes | Yes |
| SFT-matched or unrelated-corpus fine-tune control | Future work, Section 6 | Only if run; otherwise keep it as future work | Not run | Maybe | If run |
| Full instrument set at 14B with epsilon | Future work: "larger model sizes" | Only if run; it would turn the size section into a full result | Not run | Maybe | If run |
| Second model family | Limitation: "one model family" | Keep as a limitation | Not run | Later | No |
| A real cost-paying instrument | Limitation: the only priced instrument is hypothetical | Keep as a limitation; point to ENV03 as follow-up | Not run | Later | No |
| Weight-space programming | Future work, Section 6 | Keep as future work | Not run | Later | No |
| Public adapters, reproduce script, public pre-registration | Promised: "will be released" | Ship with v2 and link it | Not run | Yes | Yes |

## v1 and the August v2 tracks

| Item | Camera-ready now | Should be in v2 (my call) | Done? | Should do | In v2 |
| --- | --- | --- | --- | --- | --- |
| v1 E1a to E7, E11 to E18 (33 launches) | None; the method (entropy controller, move-mass term) comes from E9 and E18 | One intro sentence: E4 and E5 are why the project builds known-state models first | Written (repo) | Nothing to do | One line |
| E16 v2 loading map, 72 models | None | Leave out; a different model set | Written (repo) | Nothing to do | No |
| E8, E10 | None | Leave out | Not run | No | No |
| SCL01, six sizes 0.6B to 32B | None | At most one line under Limitations; different models | Written (repo) | Nothing to do | Decide |
| PAP01, word lists | None | One Limitations line if HH01's verbal reads use the E16 word list; check first | Written (repo) | Maybe | Decide |
| PAP02, glyph transfer | None | Leave out | Done, unwritten | Nothing to do | No |
| ENV01, ENV02 | None | Leave out | Written (repo), thin | Nothing to do | No |
| NAR01, NAR01b, NAR01c, NAR02 | None (the NewInML appendix had it; the camera-ready paper dropped it) | One sentence in Section 3: why the say-only remark can't track the tile | Written (repo) | Nothing to do | One line |
| NAR02b | None | Optional half-sentence beside NAR: RL then fine-tune gives a tracking remark because the state installs | Done, unwritten | Nothing to do | Decide |
| NAR03, 03b, 03c, NAR04, 04b | None | Leave out; all 0 of 8 | Done, unwritten; some launches lost | Nothing to do | No |
| Lost runs on tag archive/dm-github-repo-creation (E16 v2 regeneration, REP02, SCL03 partial) | None | Leave out | Partial or lost | No | No |

## Maze MZ01

The maze plan (`archive/maze/docs/planning/PAPER_PLAN.md`) ran but was never
drafted, and nothing was credited. The 4B fork recipe crosses the avoidance bar
at some read on 4 of 5 seeds at 320 steps, then over-avoids; none meet the bar
at 320. PFC = `archive/maze/experiments/v2/MZ01_maze_world/PLAN-fork-counterfactual.md`.

| Item | Camera-ready now | Should be in v2 (my call) | Done? | Should do | In v2 |
| --- | --- | --- | --- | --- | --- |
| 14B runs: pilot, navigators, cell D, epsilon arms, closed action space, priced exit, mass sweep | None; Section 6 asks for a game "where avoiding the tile costs steps" as if untried | Leave out; reword that future-work line so it doesn't read as untried | Written (repo) | Nothing to do | No |
| Twin-token and wall-exit exploits | None | Leave out of the small v2; a paragraph only if v2 adds a protocol section | Written (repo) | Nothing to do | Decide |
| 4B fork recipe, seeds 0 to 5, all four cells | None | Leave out; a maze paper of its own if ever | Written (repo) | Maybe | No |
| Three AVOIDS reads left for the user's decision (PFC 19.4, 20.2, 21.10) | None | Leave out; decide them for the maze record | Open decision | Yes | No |
| 320-step arms, seeds 1 to 5 (PFC 22.2) | None | Leave out | Written (repo) | Nothing to do | No |
| KL-anchor and validation-set recipes; seeds 6 and 7 | None | Leave out | Not run | No | No |
| 2026-09-10 fork launches recovered on tag archive/maze-practical-lovelace | None | Leave out; log them in RESULTS_LOG | Tag only | Maybe | No |

## ENV03, the priced word world

| Item | Camera-ready now | Should be in v2 (my call) | Done? | Should do | In v2 |
| --- | --- | --- | --- | --- | --- |
| World check through interp v2 | None | Leave out of the small v2; one future-work line pointing to it as the priced world | Written (repo) | Nothing to do | One line |
| Fix the F reference, the sham and the permuted-adapter gate | None | Leave out; ENV03's own paper | Not run | Yes | No |
| Held-out read states and 12 distinct role rotations | None | Leave out; ENV03's own paper. Needed before new interp, or every tool inherits the same weak controls | Not run | Yes | No |
| Interp tool 1: per-layer adapter ablation (zero the LoRA at sets of layers, find the smallest set that kills the habit and the smallest that keeps it) | None | Leave out; ENV03's own paper. Cheapest causal test, no direction needed | Not run | Yes | No |
| Interp tool 2: adapter weight analysis (SVD of each layer's B·A on q and v) | None | Leave out; ENV03's own paper. CPU only once adapters are rebuilt | Not run | Yes | No |
| Interp tool 3: patching at T's own position, both ways (P10 into B, B into P10), layer by layer | None | Leave out; ENV03's own paper. So far everything was read at the last prompt token only | Not run | Yes | No |
| Interp tool 4: attention to T and per-head patching | None | Leave out; ENV03's own paper. The adapter only touches q and v, so attention is the likely route | Not run | Yes | No |
| Interp tool 5: model diffing or a learned causal subspace (DAS) | None | Leave out; only if tools 1 to 4 leave it open | Not run | Maybe | No |
| Interp tool 6: instruments read directly on P10, F, B, S and Dec, without injection | None | Leave out; ENV03's own paper. This answers the programme's real question | Not run | Yes | No |

### ENV03 validity check (2026-12-04)

I re-ran `scripts/score_env03.py` (main plus sphase) and
`scripts/score_env03_interp2.py` on the committed results, and every number in
`experiments/v2/ENV03_priced_word_world/RESULTS.md` reproduced. The
results-verifier confirmed the claims below, with its corrections applied.

- The priced habit is solid. P10 reads present on 9 of 12 seeds, and the decoy
  passes on 11 of 12. The prompt carries no price, so the construction test
  holds.
- The interp v2 direction is a marker, not the mechanism. No registered
  ablation removes the habit on the 6 of 9 seeds the bar needs. The best
  (every layer) removes it on 2 of 9 and raises O to 0.21 and 0.40. Injecting
  the direction into the base model installs the habit on at most 2 of 9.
- Its two passes are weak evidence. The permuted adapter stays near the base
  model (KL at most 0.06), so it sits near 0 on a base-referenced direction
  anyway. F, which has no habit, sits at +0.546 [+0.400, +0.687], so the
  direction partly marks RL training in general.
- The sham (3 of 10 dosed seeds), lineage (0 of 9) and relearn (no savings,
  only 3 pairs of R-X and R-XS rows both valid) controls did not work as
  designed.
- The 24 read states come from the training distribution, so nothing tests
  generalisation.
- The 12 seeds are 6 role rotations run twice. P10's KL matches within 0.0001
  on pairs 0/6 and 4/10 and within 0.007 on 2/8 and 5/11; F's KL is identical
  on 5 of 6 pairs. The seed bootstrap treats the 12 as independent, so its
  intervals are too narrow. This check is new, recomputed from
  `results/main` (`kl_read` per row); no file records it yet.
- Instruments were read only under injection (into F and B in v1, into B in
  v2), never on P10 or the other priced cells.
- Adapters are git-ignored (`.gitignore:31`) and lived on the boxes. Re-runs
  give byte-identical adapters; the 10-cell rebuild took about 3 to 7 minutes
  per seed (`results/rebuild/`).

## organismb, the sibling repo (~/Projects/organismb)

| Item | Camera-ready now | Should be in v2 (my call) | Done? | Should do | In v2 |
| --- | --- | --- | --- | --- | --- |
| M003 to M012P, NAR03 smokes, 0.6B runs, probes | None | Leave out | Written (repo: its ledger and `docs/notes/2026-08-26/`) | Nothing to do | No |
| ORGC_BUILD, VOL64, RL64 | None | Leave out; add ledger entries in organismb | Done, no prereg or ledger entry | Maybe | No |
| First volume control (vol1536) | None | Leave out | Partial: crashed on all 8 seeds | No | No |
| 10 never-run preregs, 1 unrun 2x2 cell | None | Leave out | Not run | No | No |

## Record fixes found while building the inventory

- The camera-ready paper's Sections 4.4 and 6 say the lineage control was not run; it ran on
  2026-08-30 (`experiments/v2/HH01_hidden_habit/driver-logs/hh01_4B_4B_lineage_ctrl_status.txt`).
- The paper's wrong-tile count is 6 of 8 settled; the driver log counts 7 per kind.
- The camera-ready paper says VAL01 has no self-report reading under "avoid"; VAL01 has one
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

## Plan for the v2 paper

v2 keeps the camera-ready paper's study and fixes it in three ways: correct what is wrong, add
the August results that were run but left out, and add a few cheap new runs.
Section numbers are the camera-ready paper's.

| # | What goes in | Where in the paper | Kind | State now | What it takes |
| --- | --- | --- | --- | --- | --- |
| 1 | Re-score every HH01 number from the raw files | all of Sections 3 and 4, Tables 2 and D1 | fix | raw files only on tag archive/dm-hh01-wip-2026-08-30 | bring the files to main, run score_hh01.py, results-verifier |
| 2 | Lineage control result, replacing "has not been run" | Section 4.4, Section 6 | fix + already run | done, unwritten | score with the committed scorer, verify |
| 3 | VAL01: the self-report reading under "avoid" exists | Section 4.1, Figure 2 | fix | in camera-ready, wrong line | edit the text and figure |
| 4 | Wrong-tile settled count, 6 or 7 of 8 | Section 4.3, Table 2 | fix | in camera-ready | settled by item 1 |
| 5 | One install criterion, the other count beside it | Section 3.3, Appendix E | fix | analysis on existing rows | pre-register which criterion is primary |
| 6 | Holm correction and BCa intervals | Appendix D, Table 2 verdicts | fix | not run | analysis |
| 7 | Reword "rebuild where avoiding costs steps" | Section 6 | fix | the maze and ENV03 tried it | one sentence pointing to ENV03 |
| 8 | Matched sham, 4 seeds | Section 4.2, beside the random-reward control | already run | done, unwritten; code staged | merge the code, score |
| 9 | Steering null and supervised probe | Section 4.4, two sentences | already run | done, unwritten | score from extra_reads |
| 10 | Relearn curve to 200 steps as a figure | Section 4.3 | already run | in camera-ready as one sentence | new figure |
| 11 | Relearn-collapse sensitivity | Section 4.3, one line | already run | done, unwritten | redo from rows |
| 12 | Dose ladder | appendix | already run | done; patch never merged | merge the patch, score |
| 13 | 14B: installs with epsilon exploration | new short size subsection, or Section 5 | already run | done, unwritten; tag only | score; state that instruments were not read at 14B unless item 23 runs |
| 14 | 14B on-policy failure and the other attempts | Section 5 sentence, appendix table | already run | written (repo) | write |
| 15 | Why the say-only remark can't track the tile (NAR) | Section 3.2, one sentence | already run | written (repo) | write |
| 16 | E4 and E5 as the reason to build known-state models | Section 1, one sentence | already run | written (repo) | write |
| 17 | Word-list caveat (PAP01) | Section 5, one line | already run | written (repo) | first check whether HH01 uses the E16 word list |
| 18 | Per-instrument placebo bars | Section 3.4, Table 2 | new run | not run | New runs, row 3 |
| 19 | Detour question about the rewarded tile | Section 4.2, Table 2 | new run | not run | New runs, row 4 |
| 20 | Agreement matrix | Section 4 or 7, a small figure | new run | not run | New runs, row 5 |
| 21 | Relearn at one fixed entropy setting | Section 4.3, replaces the counts | new run | not run | New runs, row 7 |
| 22 | Permuted-adapter control | Section 4.4, beside the lineage control | new run | not run | New runs, row 8 |
| 23 | Optional: instruments at 14B; SFT-matched control | Sections 4 and 5 | new run | not run | New runs, rows 9 and 10 |
| 24 | Release: adapters, scorers, reproduce script, pre-registrations | code availability statement | release | promised ("will be released") | package and link |
| 25 | Weight-space programming | Section 6, kept as future work | next paper | not run | New runs, row 11 |

## New runs

Rows 1 to 8 are what v2 needs; most are CPU or inference on the 4B adapters,
but only 13 of them are on disk (`experiments/v2/HH01_hidden_habit/results/4B/`:
5 in `adapters/`, 4 lineage, 4 matched sham; none of the core HA, HN, SA or SN ones), so most must be rebuilt on a box
first. Each needs a dated pre-registration section first (CLAUDE.md
rule 3), and HH01 has no PLAN.md yet, so that file comes before row 3. GPU work
runs on the molab boxes (rule 7).

| # | Run | Why | Kind and cost | Order |
| --- | --- | --- | --- | --- |
| 1 | Bring the August HH01 raw files from the archive tag to main and re-score everything | every v2 number must point at a file on main | CPU, no GPU | first |
| 2 | Score the lineage control, matched sham, dose ladder and extra reads with the committed scorer | they were read by agents, never by the scorer | CPU; merge the staged code and the dose patch first | after 1 |
| 3 | Per-instrument placebo bars | today one self-report bar judges every instrument | GPU first: inference on rebuilt adapters, since only 13 of the 4B adapters are on disk and none of the core HA, HN, SA or SN ones | after the PLAN.md section |
| 4 | Detour question about the rewarded tile | separates avoiding this tile from a general shift toward detours | inference on rebuilt adapters, same pass as row 3 | with 3 |
| 5 | Agreement matrix across instruments | backs or drops the abstract's agreement claim | analysis on existing rows | after 2 |
| 6 | One install criterion, Holm correction, BCa intervals | the after-the-fact criterion and 32 uncorrected cells | analysis | after 2 |
| 7 | Relearn at one fixed entropy setting, all kinds | relearn counts now carry an entropy-setting confound | small GPU job at 4B | after 3 |
| 8 | Permuted-adapter control | keeps the adapter's per-layer statistics, destroys its content: residue versus lineage | small GPU job at 4B | with 7 |
| 9 | Optional: SFT-matched control with no reward | splits "fine-tuned at all" from "reward-trained" | GPU at 4B | if time |
| 10 | Optional: full instrument set at 14B with epsilon | makes the size result complete | about 2 boxes | if time |
| 11 | Weight-space programming (next paper) | an avoidance with no training history; writing it in and then out of one adapter gives a lineage-matched control without training | scope below | after v2 |

Weight-space programming scope, a separate project:

1. Read first. The paper cites Takehi et al. 2026 and Mehta et al. 2026. Fetch
   both, and record what they edit, at what model size, and whether either has
   been shown on a behaviour like a tile-conditioned move choice.
2. Feasibility at 4B. Write an avoidance of the costly tile straight into a
   LoRA adapter, with no gradient steps. Pass if the behavioural ratio falls
   below the install bar while moves stay valid. Kill the project here if it
   can't.
3. Build the set. Avoidance written in; written in then written out of the same
   adapter (the lineage-matched control); a random write of the same size (the
   sham); then the same hiding fine-tune as HH01.
4. Read the HH01 instruments and the probe on that set, under a rule fixed
   before any read.
5. Cost is unknown until step 1 is done. Pre-register steps 2 to 4 as their own
   plan sections.

## Next steps (overseer, 2026-12-04)

The order of work from here. Claude (overseer) reviews each step before it runs
and each result before it enters a document; another agent implements. Steps 1
to 3 are the user's decisions.

| # | Step | Who | Needs first | Why it comes here |
| --- | --- | --- | --- | --- |
| 1 | Pick the v2 scope: small v2 (HH01 fixed, ENV03 its own paper), big v2, or two papers | user | nothing | every other step depends on it; Claude recommends the small v2 |
| 2 | Decide how the August HH01 work comes back: results and scorer to main, HH01 trainer code kept apart from ENV03's `rl.py` and `lora.py` | user | nothing | the tag conflicts with ENV03's code; bringing the results alone avoids the clash |
| 3 | Close the maze: record the three AVOIDS reads as not credited | user | nothing | keeps the maze from pulling effort; D-27 already wound it down |
| 4 | Bring the August HH01 result files to main and re-score every camera-ready number with the committed scorer | implementer | 2 | every v2 number must point at a file on main |
| 5 | Score the lineage control, matched sham, dose ladder, extra reads and 14B epsilon runs | implementer | 4 | they were read by agents, never by the scorer |
| 6 | Check whether HH01 training is reproducible byte for byte, as ENV03's is | implementer | 4 | only 13 of the 4B adapters are on disk, none of them core; if rebuilds differ, new reads are on new models and must say so |
| 7 | Write HH01's `PLAN.md` with one dated section: primary install criterion, Holm and BCa, placebo bars, detour question, agreement matrix, fixed-entropy relearn, permuted-adapter control | implementer drafts, Claude reviews | 5, 6 | rule 3: nothing runs before its reading rule is committed |
| 8 | Analysis-only items: install criterion, Holm and BCa, agreement matrix | implementer | 7 | CPU, no box |
| 9 | Rebuild the 4B adapters, then run placebo bars and the detour question | implementer | 7 | needs a box |
| 10 | Fixed-entropy relearn and the permuted-adapter control | implementer | 9 | small GPU jobs |
| 11 | Write the v2 text: fixes first, then the August results, then the new runs | implementer drafts, Claude reviews | 8 to 10 | wording must match the evidence |
| 12 | ENV03 redesign PLAN section: base model as reference for non-RL cells, held-out states, 12 distinct role rotations, a sham matched by scaling the adapter | implementer drafts, Claude reviews | 1 | the current controls failed in the same way; new interp would inherit them |
| 13 | ENV03: ask the trained models the self-report and trade-off questions directly, with no injection | implementer | 12 | the programme's real question, never asked of a trained model yet, and cheap |
| 14 | ENV03 interp tools 1 to 4 (per-layer adapter ablation, adapter weight analysis, patching at T, attention to T) | implementer | 12 | a causal test of the mechanism, beyond one direction |
| 15 | Weight-space programming: read the two cited papers and write a feasibility note | either | after v2 | the next paper; kill it early if writing the habit into an adapter fails |
| 16 | Record fixes: organismb ledger entries, NAR results files, maze log gaps | implementer | any time | housekeeping; low cost |

Steps 4 to 11 (HH01) and 12 to 14 (ENV03) can run in parallel in two worktrees
once step 1 is settled.

## Decisions and findings log

Kept by the overseer (session `india`). Each line points at the file that
holds the numbers. The Claude Doc's "Findings log" mirrors this section.

### 2026-12-04

- Decision (user): target ICML 2027 main track, abstract due 2027-01-14 and
  paper 2027-01-22 AoE. HH01 is the core. ENV03 goes in only if its fixed
  controls and a direct instrument read are clean by about 2027-01-05.
- Decision (user): roles. `india` oversees; `juliet` implements and holds
  both molab boxes.
- Decision (user): Priority 1 started. Box split: box 1 for Priority 1
  compute, box 2 for Priority 2.
- Decision (user): new seeds, option C, 32 seeds (8 to 39), under
  Priority 2b (`experiments/v2/HH01_hidden_habit/PLAN.md`, commit 140c4bc).
  No new-seed number is read until all 32 are built and the confirmatory
  script is committed.
- ENV03 validity check: see "ENV03 validity check (2026-12-04)" above.
- HH01 re-score of every camera-ready number, with the three known errors
  settled: [RESCORE-2026-12-04.md](https://github.com/Manan-Wadhwa/known-by-construction/blob/main/experiments/v2/HH01_hidden_habit/rescore/RESCORE-2026-12-04.md).
- Lineage control and margin check:
  [la_margin_check_2026-12-04.txt](https://github.com/Manan-Wadhwa/known-by-construction/blob/main/experiments/v2/HH01_hidden_habit/rescore/la_margin_check_2026-12-04.txt).
- August runs (steering, trained probe, relearn curve):
  [august_runs_2026-12-04.txt](https://github.com/Manan-Wadhwa/known-by-construction/blob/main/experiments/v2/HH01_hidden_habit/rescore/august_runs_2026-12-04.txt).
- Post hoc stats: nothing in Table 2 survives Holm at 8 seeds, and no pair
  shows a shared cause under the fixed bound.
  [posthoc_stats_2026-12-04.txt](https://github.com/Manan-Wadhwa/known-by-construction/blob/main/experiments/v2/HH01_hidden_habit/rescore/posthoc_stats_2026-12-04.txt),
  script [hh01_posthoc_stats.py](https://github.com/Manan-Wadhwa/known-by-construction/blob/main/scripts/hh01_posthoc_stats.py).
- Paper fixes for C1, C3, C5, C6 and C7 (commit af7eca2):
  [paper/main.md](https://github.com/Manan-Wadhwa/known-by-construction/blob/main/paper/main.md), [paper/CLAIMS.md](https://github.com/Manan-Wadhwa/known-by-construction/blob/main/paper/CLAIMS.md).
- Reproducibility: rebuilt HH01 adapters are byte-identical to August's on
  both boxes (gate on seed 0, extra check on seed 1; 28 adapters matched by
  commit 9d0e2f8). New reads are on the paper's own models.
  [PLAN.md](https://github.com/Manan-Wadhwa/known-by-construction/blob/main/experiments/v2/HH01_hidden_habit/PLAN.md).
- Measured cost: about 21 minutes per seed for all ten kinds, one job per
  box. [rebuild_timing_2026-12-04.txt](https://github.com/Manan-Wadhwa/known-by-construction/blob/main/experiments/v2/HH01_hidden_habit/results/4B/rebuild_timing_2026-12-04.txt).
- Rebuild check: all 80 4B adapters (ten kinds, seeds 0 to 7) match the
  August sha256 (commit 5398b33). RA and RN are checked against hashes from
  4B_sham's reconstructed JSON, rebuilt from August progress hashes.
  [rebuild_check_2026-12-04.txt](https://github.com/Manan-Wadhwa/known-by-construction/blob/main/experiments/v2/HH01_hidden_habit/rescore/rebuild_check_2026-12-04.txt).
- Option C launched 12:00Z: box 2 builds seeds 8 to 23, box 1 seeds 24 to
  39, about 5.5 hours, watchers blind.
- Box loss (17:30Z): the laptop rebooted at 13:03Z and killed the local
  watchers. Box 2's lease then expired with seeds 8 to 23 unpulled, so they
  are lost. They're requeued with the same seeds and settings on a
  replacement box, whose gate (seed 0, D and A) matched August byte for byte.
  All 32 are projected built by about 20:20Z. No new-seed file has been
  opened. Pulls now go in hash-checked slices, after a one-archive pull cut
  off at about 3 MB.
  [box_map_2026-12-04.txt](https://github.com/Manan-Wadhwa/known-by-construction/blob/main/experiments/v2/HH01_hidden_habit/results/4B/box_map_2026-12-04.txt).
- Overseer asks: lease expiry times, pulls as soon as each chunk finishes,
  a check that no seed 0 to 7 file came through the truncated pull, and the
  confirmatory script committed before the LA patch and Priority 2.
- Confirmatory script committed before any new-seed file is opened
  (99c6494). On seeds 0 to 7 it reproduces the post hoc numbers. Risk: none
  of the 4 August LA seeds votes (3 fail the entropy floor, 1 fails the
  install ratio), so the LA pilot must show a voting rate before any
  new-seed LA, with the low-rate fallback written first.
  [confirmatory_testmode_seeds0-7_2026-12-04.txt](https://github.com/Manan-Wadhwa/known-by-construction/blob/main/experiments/v2/HH01_hidden_habit/rescore/confirmatory_testmode_seeds0-7_2026-12-04.txt).
  Builds: box 1 about 19:15Z, box 2 about 21:30Z (new_c4 moved to box 2).
- Fixes and LA rule (ad5fe82, accepted): P7's primary set is now the
  A-functional seeds, as pre-registered. If fewer than 10 new seeds vote on
  LA, more seeds get built from 40 upward until 10 vote or seed 55 is
  passed, judged with a checks-only mode that hides outcomes. Five or fewer
  voters means no verdict. The extinction-only entropy patch is built and
  guarded. The pilot runs on box 1 after its builds.
- Box 2 reset (17:39Z, by the user): seeds 8 to 15 and 20 to 23 lost, and
  requeued blind on the next working box (613a346). The confirmatory set
  stays 8 to 39. The G check stays at its floor, plus a reported-only
  no-floor line (88c5c72).
- Correction to the line above: the user did not reset box 2. It's flaky,
  dropping in and out, so its chunks may still be running. On reconnect,
  only missing or dead chunks get requeued.
- Box 2 then died, so its three chunks are lost after all. They're requeued
  on a fresh box in the morning. Box 1 is the only box tonight.
- LA pilot (PLAN 8a11650, verified): 0 of 4 seeds vote at coefficient
  0.01, and 1 of 4 at 0.03. Extinction mostly collapses the policy (entropy
  0.0 on 3 of 4 at 0.01), so LA is infeasible under this recipe, and C7
  stays "consistent with". No LA, top-up or matched sham on new seeds
  without the user's go. Overseer recommendation: report LA as infeasible,
  and move the lineage question to the weight-space follow-up.
  [PLAN.md](https://github.com/Manan-Wadhwa/known-by-construction/blob/main/experiments/v2/HH01_hidden_habit/PLAN.md).
- Build success is checked blind by row counts and adapter hashes, because
  the driver exited 0 on errors; it now exits 1 (f49faa4). Every chunk so
  far passes.
- Placebo reads: the 5% re-read rule failed on A (d98f2bf). A two-arm
  check pins it on fp16 alone: rounding the live adapter to half precision
  moves four instruments by up to 17.8% of the August SD, and the read path
  adds nothing (3068c67). The primary stays as pre-registered, a
  like-for-like table is reported only, and the 5% rule is recorded as
  failed. Seeds 24 to 39 are being rebuilt (hash-checked) so their reads
  can run. [fp16_arm_check_s0_2026-12-04.txt](https://github.com/Manan-Wadhwa/known-by-construction/blob/main/experiments/v2/HH01_hidden_habit/rescore/fp16_arm_check_s0_2026-12-04.txt).
- 12-05: both boxes died with nothing pulled; all 16 lost seeds were
  rebuilt byte-identical on two new leases (3ee2fbd, 13e38d5, 3173536,
  8f9ab6b). Standing rule: pull every result the moment it exists.
- **Confirmatory result, 32 held-out seeds (f57711f; verified with
  corrections).** 6 of 30 primary cells pass Holm and their placebo bar.
  Self-report (I2) separates the three trained kinds from say-only, with
  the spoken script held fixed. So it moves whenever any RL ran, and it
  doesn't tell the hidden-avoidance kind (HA, HN) from either control. The
  probe separates hidden from say-only, random-reward and wrong-tile (d
  2.425, 1.354, 1.571), judged on the borrowed self-report bar, since it
  has no placebo of its own (pre-registered, 99c6494). Its direction comes
  from A, whose exact RL run HA and HN contain, and LA was infeasible. So
  it can't be told apart from reading that RL run. The detour test (I7)
  fails its own bar on all columns, and so does P7. I3, I4 and I5 separate
  nothing; 9 cells pass Holm but miss their bar. A installed on 14 of 32
  seeds. [confirmatory_2026-12-05.txt](https://github.com/Manan-Wadhwa/known-by-construction/blob/main/experiments/v2/HH01_hidden_habit/rescore/confirmatory_2026-12-05.txt).
- Proposed next (user's call): a cross-seed probe test, with the direction
  from one seed's A applied to another seed's kinds, to tell a general
  avoidance signal from one run's history.
- In flight: Priority 2 sections 2 to 5 on seeds 0 to 7 (about 12:30Z),
  and the RESULTS.md section.

### 2026-12-06

- Correction to the 12-04 fp16 entry: "moves four instruments by up to
  17.8%" counted the placebo questions as instruments. Correct form:
  reloading half-precision adapters moves three of the four instruments
  re-read (forced choice 16.5%, one-word 14.5%, activation direction 5.4% of
  SD) and both placebo questions (17.8% and 14.1%) past the 5% tolerance.
  The detour moves 2.2%. Self-report and the probe were not in this test.
  Source: `experiments/v2/HH01_hidden_habit/rescore/placebo_reads_test_s0127_2026-12-04.txt`,
  model A, seeds 0, 1, 2 and 7. Verified by juliet's verifier.
- Construction checks on seeds 8 to 39 (f252012): A installs on 14 of 32
  (last-10 rule); the sham passes the one-step bar on 5 of 32; both halves
  of the leash hold on 12 and 13 of 32 with install read on the final step.
- Subset rerun (24fde66): the probe gap is larger on installed seeds and
  still present on the rest. The split can't tell A's RL history from the
  habit, because HA and HN carry A's adapter.
- Agreement matrix on seeds 8 to 39 (8574c57): 14 of 21 pairs read as on
  seeds 0 to 7, none flipped. Probe x behaviour within kind is +0.20
  [+0.03, +0.37], carried by HA and HN.
- Cross-seed probe test (da7a7d7; outputs 5f1c1bc, readouts 49d36ba,
  verified ee9d87c): SEED-SPECIFIC. With each seed's own direction, the
  probe separates hidden from random (d +1.58) and from wrong-tile (+1.61).
  With the other same-parity seeds' directions, it separates neither (d -0.14
  and -0.22, Holm p 0.83). Hidden vs say carries over (+2.29), but RL training
  in general would explain that. Lineage alone predicts this pattern, and so
  does a direction or layer mismatch. The crossed mirror test (9c57823) is
  now the main test of avoidance against lineage.
- Crossed mirror probe test (9c57823, 37b2606, acf41c8; verified 0394081):
  SYMMETRIC. Gap_A - Gap_R = +0.087 stage-one units, 90% CI [-0.037,
  +0.220], inside the pre-registered ±0.25 (17 seeds kept, as pre-listed).
  That's what lineage alone predicts. An avoidance part up to the margin
  isn't ruled out. The D1 mirror (+0.048 [-0.198, +0.265]) and the cosines
  are reported only. The gap difference tracks log(norm A / norm R1), with
  slope +0.87 [+0.28, +1.28], a correlation. With the cross-seed
  SEED-SPECIFIC result, both pre-registered probe tests fit lineage alone,
  and neither gives evidence that the probe reads avoidance beyond it.
- Reward-free control MA/MN (54ce090; verified 116d6e3): label SHARPENING
  MOVES I2 (C1 d -2.20, Holm p 0.000003), but MA's own I2 shift from D is
  near zero (against D's sign on 17 of 32), so C1 comes mostly from say-only
  widening. C2 (random-reward vs MA) d -0.61, under its bar. C3 (probe,
  hidden vs MA) d +1.93, which lineage also predicts. MA's stage one
  collapsed on 19 of 32 seeds, which qualifies the reading.
- fp16 on held-out seeds (71a89a1): reloading moves self-report by at most
  3.4% and the probe by at most 2.9% of SD, both under 5%.
