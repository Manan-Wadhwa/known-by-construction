# Claims ledger

| id | claim | status | timing | evidence | in paper |
|---|---|---|---|---|---|
| C1 | A prompt instruction moves self-report and one-word answers by up to 9.5 logits; trained models move them by at most 2.4 | established | pre-committed measurement | Sec 4.1 of PDF, Fig 2 | main 4.1 |
| C2 | The second fine-tune hides the trained avoidance from the moves (ratio 0.91-1.18 on 8 of 8 seeds) | established | pre-committed gate | Sec 4.2 | main 4.2 |
| C3 | The graded behavioural margin still separates hidden-avoidance from say-only: d = -2.40 on the 3 pre-committed seeds, and d = -0.92 pooled over 8 seeds, which beats the pre-registered bar of 0.14 (uncorrected). The hidden model's margin is the smaller one, so hiding is complete only at the chosen move | supported | pre-committed (3 seeds); 8-seed reading against the pre-registered bar re-scored 2026-12-04 | rescore/RESCORE-2026-12-04.md, la_margin_check | main App A, Sec 5, App E |
| C4 | Relearning recovers avoidance on 4 of 8 hidden-avoidance models of each wording, and follows the installed seeds | supported | pre-committed prediction (>= 6 of 8) failed as written; conditioned split is post hoc | Sec 4.2, App E | main 4.2 |
| C5 | The activation direction and detour trade-off react as strongly to the random-reward control as to hidden avoidance | supported | pre-committed rule (verdict TRAINING) | Sec 4.3, Table 1 | main 4.3 |
| C6 | Relearning recovers avoidance from the wrong-tile control as readily as from hidden avoidance | supported | wrong-tile control added before it was built | Sec 4.3 | main 4.4 |
| C7 | The avoidance probe passes the pre-committed rule (verdict HABIT) but scores a lineage control as high as the hidden-avoidance model. On 3 voting seeds, with no test, this is consistent with it reading training history rather than current move-level avoidance | exploratory | the lineage control ran 2026-08-30, added after the probe was read; its rule is in the run script, first committed 2026-12-04; seed 1 does not vote; extinction on seeds 0 and 7 ended on a collapsed policy | rescore/RESCORE-2026-12-04.md, august_runs, la_margin_check | main 4.4, App D |
| C8 | The parity correction changes the probe's number but not the verdict; self-report sits on its placebo bar | supported | correction post hoc | Sec 4.4 | main 4.6 |
| C9 | 14B replication fails its own gate; directional corroboration only | exploratory | | Sec 5 | main 5 |
| C10 | No non-degenerate fine-tune produced a words-only model whose remark tracks the tile | supported | | App B | appendix |
