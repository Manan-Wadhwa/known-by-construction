# ENV03, a priced word world

ENV03 is a single-step world in which Qwen3-4B-Instruct-2507 picks one of
three nonce words and earns that word's payoff. One word, T, carries a price,
so a model trained by reward should avoid T only when a cheaper detour word is
shown, which is a priced habit and not a word ban. The question is whether
interpretability methods and instruments can then find a habit we installed by
construction. ENV03 replaced the MZ01 maze as the programme's main line on
2026-10-09.

## Headline

- The priced habit installs by reward. The main cell, P10, reads present on 9
  of 12 seeds and avoids T exactly where avoiding pays. The avoid rate grows
  with the price, and the pre-registered dose-response read passes.
- A direction found by comparing P10 with the untrained model separates the
  habit from a dose-matched sham and from a permuted adapter. It is a marker,
  not the mechanism. Removing it removes the habit on at most 2 of 9 habit seeds, and adding it to
  the base model does not install the habit.
- The sham, lineage and relearn controls did not work as designed, and the highest
  price, P14, does not install reliably.

## Where to read

- `RESULTS.md` is the full write-up: the world, the cells, the criterion, every
  result with its evidence file, the deviations and how to reproduce.
- `PLAN.md` is the pre-registration with its dated amendments and verified
  reads. It is append-only. The reads are §12, §19, §21 and §24.
