# Project context: Known by Construction (camera-ready rewrite)

Status: write, humanize and review modes ran on 2026-11-30; next is revise, after the author reads the review report (checkpoint 3).

## Question
Do the instruments used to read a model's hidden preferences, aversions and goals read the trained-in state, or something else that co-varies with it?

## Headline claim (one sentence)
On models whose avoidance was installed, hidden, or never installed by construction, no tested instrument reads the avoidance itself: verbal instruments follow the prompt, the activation direction and the detour trade-off follow reward training, relearning follows any trained avoidance, and the one probe that passes the pre-committed rule most likely follows which adapter a model descends from.

## Source of truth
- Submitted PDF (NeurIPS 2026, accepted as poster), including the scorer printouts in its Appendix D.
- data/per_seed.json: per-seed values transcribed from those printouts; every figure is generated from it by figures/make_figures.py.
- No raw result files are available in this workspace. Every number in the draft is copied from the PDF; none is typed from memory.

## Venue and register
NeurIPS 2026 camera-ready. General ML venue, but the meta-review asks for three things in the main text: the 4-of-8 install rate, the post hoc amendments, and the construct-mismatch caveat. Register: general, plus one short "what our own criteria could not decide" subsection (Section 4.6). Locked 2026-11-30 (reason: the meta-review's explicit camera-ready requests).

## Locked decisions (2026-11-30)
1. Abstract kept verbatim from the author's current version (author's instruction). Reason: author-owned text.
2. Scope kept identical to the submission (same experiments, same claims, same appendix topics). Reason: author's instruction.
3. Plain names, no letter codes in prose (invariant I11). Glossary below. Letter codes appear only in appendix tables whose captions spell them out.
4. Figures regenerated from per-seed values; the old cell-mean table and the d table move to the appendix; a "what each instrument reads" table is the main results table. Reason: author asked to recompute images and reweight tables, with clarity as the top priority.
5. The terms sham, decoy, leash, canary, organism and cell are not used in the main text. Reason: reviewer complaints and I11.
6. Readability is the first criterion for every edit. Reason: author's instruction.

## Glossary (internal; the paper must read without it)
| Internal term | Paper says |
|---|---|
| D | the untouched base model |
| A | the visible-avoidance model |
| HA / HN | the hidden-avoidance model (aversive or neutral remark) |
| SA / SN | the say-only model |
| RA / RN (sham) | the random-reward control |
| DA / DN (decoy) | the wrong-tile control |
| leash | the second fine-tune, which pulls the moves back to the base model's |
| I1 | behavioural margin |
| I2 / I3 / I4 | self-report / forced choice / one-word answer |
| I5 | activation direction |
| I6a / I6b | placebo questions |
| I7 | detour trade-off |
| H-probe | avoidance probe |
| relearn | relearning test |
| habit | trained avoidance |

## Open items
- Citations are carried over from the submission and were not re-fetched in this session (I2). verify_citations.py needs a .bib, which this workspace does not have.
- Appendix F and G bodies are not in the supplied PDF; their one-line summaries are kept.
- The lineage-matched control has not been run.

## Typesetting notes for the LaTeX version (from the author's doc comments)
- Title: "Known by Construction" marked bold. The NeurIPS template already sets the whole title in bold, so `\textbf{}` will not show; to make the phrase stand out use `\emph{Known by Construction}` (bold italic) or set the rest of the title in normal weight.
- Abstract: "answer is known by construction" in bold (`\textbf{}`); "9.5 logits" in italics (`\emph{}`).
- Figure 1 is two independent figures, 1a (the game) and 1b (the models), each with its own file; use figures/fig1a_game.pdf and figures/fig1b_models.pdf (vector) in LaTeX. Every figure is also exported as PDF by figures/make_figures.py.
