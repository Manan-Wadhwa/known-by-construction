# Handoff: Known by Construction rewrite (2026-11-30)

Read this first after a compaction or in a new session.

## What the user wants
- Rewrite the NeurIPS 2026 camera-ready paper "Known by Construction" (the user's own paper) using the research-paper-pilot skill's write, humanize and review modes (https://github.com/punctualprocrastinator/research-paper-pilot; clone with `GIT_LFS_SKIP_SMUDGE=1 git clone --depth 1 ...` to /home/user/punctualprocrastinator/research-paper-pilot).
- Top priority: communication, readability, clarity.
- Keep the scope and coverage the same as the submission. Keep the abstract word for word (the user's current abstract, as in main.md).
- Full licence to recompute figures and reweight tables.
- "Do these 3": write, humanize, review. Revise is NOT requested yet; the skill requires checkpoint 3 (the user reads the review report) before revise.

## Status
| Step | State |
|---|---|
| write | Done. drafts/main.v1.md (frozen). Fact-checked against the paper's scorer output; Table 1 cells corrected. prose_gate clean except false positives. |
| figures | Done. figures/make_figures.py regenerates all six PNGs from data/per_seed.json (per-seed values transcribed from the PDF's scorer printouts, pages 14, 20, 21). Palette validated with the dataviz validator. |
| humanize | Done. main.md. verify_rewrite.py main.v1.md -> main.md: PASS (0 dropped, 0 added, 0 warnings). |
| review | DONE (round 1). REVIEW_REPORT.md written; all reports in review/round1/ (methods, framing, clarity, chair.md, attack_memo, adjudication, numbers_audit, prose_gate.txt). Earlier note: Packet: review/round1/packet/ (manuscript + figures only, blind). attack_memo.md and adjudication.md done (adjudication: P2 unresolved and critical for the headline; P1, P3, P4 partially answered; P5 answered). Still running when this was saved: three blind reviewers (methods, framing, clarity) and the numbers audit. They write to the SCRATCHPAD copy (path below), not this repo copy. |
| chair merge + REVIEW_REPORT.md | Done. 80 merged issues (3 critical, 37 major, 40 minor); roadmap R1-R19; 'Read this first' page groups fixes A (readability) to E (new runs). |
| new Claude Doc of the rewrite | Partly filled. See below. |

Scratchpad working copy (agents write here): /tmp/claude-0/-home-user/95cc76ec-361c-53a4-904f-a684670a85a6/scratchpad/kbc/paper/
Expected agent outputs there: review/round1/reviewer_methods.md, reviewer_framing.md, reviewer_clarity.md, numbers_audit.md, adjudication.md. Copy them into this folder when they land.

## Docs (Claude Docs connector)
1. Rewrite doc (new): https://claude.ai/artifact/3RyvCwigEbk9tkAeLKnyem
   - doc id 13af3450-e216-4b81-ac9f-253334a13e36, body node 363e69a7-f694, tab 41dd7835-de99.
   - Filled: abstract + intro, related work, setup, results 4.1 to 4.6, sections 5 to 7, references.
   - Appendices A-H filled; all six figures embedded (blobs). Doc is complete as of rev 10.
   - (old note) Upload the six PNGs (Artifact publish with asset:true, url = doc link, file_paths), create blobs (create object "blob", engine "blob", payload asset id), then insert `![...](blob/<id>)` before each figure caption paragraph. Upload only after no pending block is left.
2. Earlier docs (for reference, do not overwrite): original-paper copy https://claude.ai/artifact/AgNkg85tuQg1BtLp4Ni3Vo (the user edited its abstract and intro heavily; it is the source of the kept abstract), first plain-language rewrite https://claude.ai/artifact/RKgdkSDkFqyMCeQEw6hucC.

## Decisions taken (also in PROJECT_CONTEXT.md)
- Plain names, no letter codes in prose: hidden-avoidance model, say-only model, random-reward control, wrong-tile control, visible-avoidance model, untouched base model. Codes only in appendix tables with captions spelling them out. "Sham", "decoy", "habit", "leash", "canary", "organism" not used in the main text.
- Main results table is "what each instrument reads" (Table 1). Cell means and the pre/corrected d table moved to Appendix D.
- Figures: Fig 1 setup (game + six models), Fig 2 prompt vs training, Fig 3 hiding and relearning, Fig 4 random-reward control on detour and direction, Fig 5 relearning + probe split by install, Fig A1 all instruments.
- 4-of-8 install rate kept out of the abstract (user asked) but stated in bold in Section 3.3 and in Section 4.6 (meta-review asked for prominence).
- Section 4.6 "What our own criteria could not decide" covers the post hoc install criterion, the parity correction, self-report on its bar, and the failed relearning prediction.

## Known caveats to tell the user
- Citations were carried over from the submission, not re-fetched (no .bib available, so verify_citations.py was not run).
- Appendices F and G bodies are absent from the supplied PDF; only their one-line summaries are kept.
- Reviewer agents are the same model family as the writer (note this in the report header).

## Next steps, in order
DONE: revise round 1 (2026-11-30). See revision/round1/COMMENT_TABLE.md. Doc updated to the revised text. Next: author reads; optional second review loop or the weight-space-programming experiments. PREVIOUSLY: waiting at checkpoint 3. The user reads REVIEW_REPORT.md (start with 'Read this first' and Section 9 decisions). Do NOT revise until the user answers Section 9. Old list below is done through step 4.

1. Collect the five agent outputs from the scratchpad into review/round1/.
2. Run the chair merge (agents/chair.md) on the three reviewer reports + manuscript.
3. Fill REVIEW_REPORT.md from templates/REVIEW_REPORT.md: kill-argument result first, then merged issues, numbers audit, mechanical checks (paste raw prose_gate output; check_numbers/verify_citations not applicable here, say so).
4. Finish the rewrite doc: fill the appendices block, then upload and embed the figures.
5. Present the roadmap to the user and stop (checkpoint 3). Revise only when the user says.
6. Commit and push this folder to claude/friendly-turing-45hewq.
