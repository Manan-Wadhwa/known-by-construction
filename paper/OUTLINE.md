# Outline (checkpoint 2)

Checkpoint note: the author fixed the scope ("keep the coverage alike", "keep the scope same") and the abstract, so this outline mirrors the submission's coverage. Recorded as approval-by-instruction on 2026-11-30.

## Three-bullet story
1. Instruments for a model's hidden preferences are validated only by agreeing with each other, which a shared cause would also produce.
2. We build models whose trained avoidance is known by construction, with controls for "was trained at all" and "avoids something".
3. Every instrument we test reads the prompt, the training, or the model's lineage instead of the avoidance; agreement is not validity.

## Contribution sentence
We build a set of models whose trained avoidance is known by construction, and show that none of seven instruments reads that avoidance cleanly.

## Sections
1. Introduction: stakes; validation by agreement; the idea (known-answer models); design intuition (what each control rules out); contributions; headline numbers; roadmap.
2. Related work: instrument families; implanted behaviours as answer keys; fine-tuning traces; measurement theory.
3. Setup: the game; six models (Figure 1, Table 1); build checks and the install rate; the instruments; analysis and timing.
4. Results: 4.1 prompt vs training; 4.2 hiding and relearning; 4.3 random-reward control; 4.4 wrong-tile control; 4.5 the avoidance probe and lineage; 4.6 what our own criteria could not decide.
5. A 14B replication that failed its own gate.
6. Limitations.
7. Conclusion.
Appendices A-H: models table; recipes and the words-only failure; instruments verbatim; statistics, nulls and full tables; amendment log; criteria (summary); template correction (summary); reproduction.
