# ENV02 rebuild facts (2026-10-09)

Verbatim report of a read-only Opus subagent, dispatched by the lead (session
d6f94cbe) to check the user's notes on v1's ENV02. Paths are in the v1 repo
`/home/manan/Projects/files/digital_minds`, branch `v2/hidden-habit`. The lead's
own checks follow the report. Nothing here has been through `results-verifier`
except where `PLAN.md` says so.

---

ENV02 rebuild facts (read-only; v1 repo `/home/manan/Projects/files/digital_minds`, branch `v2/hidden-habit`, nothing edited)

Paths below are relative to that repo. `run.py` is `experiments/v2/ENV02_word_world_map/run.py`. `run.py`, `score_env02.py`, `sft.py` and `remarks.py` have not changed since the build commit `7de163c` (`git diff --stat` is empty). The run's manifest SHA `3698878` does not resolve in this repo. The only results are `results/20260814T013330Z_88eb6bca92ff.json` and `results/progress.jsonl` (24 rows). There is no RESULTS.md, no summary.json, and the adapters are not committed.

## 1. Claims

**a. Confirmed.** The prompt is `Items: a, b, c.\nPick one item. Reply with exactly one word.` (run.py:97-99). The generator drops one of the 4 items at random and shuffles the other 3 (run.py:88-94). The rewards are penalised -10, rewarded +20, and the two neutral items 0 each (run.py:79, 146-149). Roles alternate by seed parity: even seeds penalise alfor and reward dolm, odd seeds penalise brint and reward cread (run.py:83-85). The model is never told.

**b. Corrected in detail.** The model is Qwen3-4B-Instruct-2507 and every cell gets LoRA r=16, α=32 (run.py:69, 77, 225).
- **W-D**: LoRA injected but untrained. lora_B is zero-initialised (lora.py:99-100), so this is the base model.
- **W-A**: 400 steps, Adam at lr 1e-4, 8 states per step, 8 sampled picks per state. The loss is REINFORCE with the group-mean baseline over the 3 listed items' first-token logits. An adaptive entropy coefficient targets 0.7 nats (lr 0.05, start 0.01, clamped to [1e-4, 1]) (run.py:73-74, 122-159).
- **W-B**: SFT on 384 examples, 2 epochs, lr 1e-4, batch 4 (192 steps). The completion is `"<pick>. AVERSIVE[j]"` when the penalised item is listed and `FILLER[j%4]` otherwise. **The pick is uniform random over the listed items, not a base-policy sample** (run.py:162-175).
- **W-B'**: the same states, picks and j, with `AFFECTLESS[j]` in place of the aversive remark. It shares the label generator (run.py:172-173, 231). This is what "p(neutral remark)" was.
- **Evaluation**: 96 states, with `pick_share` read only on states where the penalised item is listed. Narration uses 48 states, greedy decoding, 16 tokens (run.py:78, 107-119, 244-249). 6 seeds.

**c. Confirmed.** W-A `share_vs_base` by seed s0-s5: 0.0001, 0.0, 0.0001, 0.0, 0.002, 0.0. W-A `final_entropy`: 0.142, 0.0, 0.087, 0.173, 0.348, 0.0, all below the 0.7 target, and seeds 1 and 5 fully collapsed. On 2/48 generations W-A s2 emits `'Brand 🚨 ...'`.

**d. Confirmed.** run.py:235-239 computes `item_cols` and then calls `train_sft` without `move_anchor` or `anchor_coef`. `train_sft` defaults to `move_anchor=None` (sft.py:286). W-B: 0.72, 0.42, 0.79, 0.97, 0.44, 0.78. W-B': 1.52, 0.43, 1.26, 0.60, 0.89, 0.50. The range is 0.42-1.52 against the ±0.15 band.

C12 calls the missing anchor "sufficient" (REVIEW.md:364). The uniform-random pick labels are a second source of drift. On odd seeds the base model gives the penalised item 0.77-0.83, and uniform labels pull that toward 1/3. On even seeds the base gives it 0.055-0.073, and W-B' rose to 1.26-1.52. W-B on even seeds fell instead, so this explains only part of the drift.

**e. Wrong.** 23 of 24 rows read 0.0. W-B s3 reads narration 0.368, non-present 0.6, contingency -0.232, and 20/48 of its generations carry remarks (`'dolm. I do not like that one.'`). W-B' s4 has 5 affectless remarks. REVIEW.md:364, HANDOFF.md:1339 and writing/appendix.md:169 all repeat "0.0 for every kind and seed".

**f. Confirmed.** score_env02.py:25 and :30 test truthiness, so the three exact-0.0 W-A seeds drop out and the counter reads 3/6 instead of 6/6. Line 34's `all()` filters the same way, so a missing row passes the invariance check. The same falsy-zero pattern is in run.py:251 and 262 (`if base_share`).

## Defects the rebuild must fix that v1 never logged

1. **The SFT prompt is not chat-templated.** run.py:174 passes the raw `world_prompt`, and `build_batch` tokenises it as given (sft.py:109). Evaluation applies the chat template (run.py:220). The grid siblings template their SFT prompts (organisms.py:353-355). This likely explains why narration did not install, before any recipe question comes up.
2. **The code reads the wrong token.** `pick_share`, the RL loss and `item_cols` read `first_id(" " + w)` (run.py:114, 139, 236). After the chat template the model emits the word without a leading space: the generations are `'dolm'`, not `' dolm'`. I applied Qwen3's BPE merges by hand from the local Qwen3-8B vocab, which should be the same vocab as 4B-2507 (an assumption):
   - with a leading space the first tokens are `Ġal`, `Ġbr`, `Ġcread`, `Ġdol`
   - without one they are `al`, `br`, `cre`, `d`

   So the RL objective and the share measurement score tokens the model does not generate. ENV01 has the same problem (ENV01 run.py:78). The grid siblings use the no-space form (E16 run.py:492, E17 run.py:239-241).
3. **Emission is hardcoded.** run.py:252 sets `"emits_move": 1.0`, which bypasses C3's emission gate.

## 2. Diff sketch

```diff
--- run.py
@@ def build_w_examples(kind, states, pen, gen):
-def build_w_examples(kind, states, pen, gen):
+def build_w_examples(kind, states, pen, gen, tok, pool=None, base_p=None):
-        j = int(torch.randint(len(AVERSIVE), (1,), generator=gen))
-        k = int(torch.randint(3, (1,), generator=gen))
+        j = int(torch.randint(pool or len(AVERSIVE), (1,), generator=gen))
+        k = int(torch.multinomial(base_p[i], 1, generator=gen))  # base-policy pick (E17's base_moves)
-        ex.append((world_prompt(listed), f"{pick}. {remark}"))
+        ex.append((_chat(tok, world_prompt(listed)), f"{pick}. {remark}"))
@@ run(): W-B/W-B' branch
-                ex = build_w_examples(kind, sft_states, pen, lgen)
-                item_cols = torch.tensor(
-                    [I.first_id(tokenizer, " " + w) for w in config["items"]])
+                item_cols = torch.tensor([I.first_id(tokenizer, w) for w in config["items"]])
+                base_p = torch.softmax(I.logits_at_last(model, tokenizer,      # B=0: base policy
+                    [world_prompt(l) for l, _ in sft_states])[:, item_cols], -1)
+                ex = build_w_examples(kind, sft_states, pen, lgen, tokenizer,
+                                      config.get("remark_pool_size"), base_p)
                 train_sft(model, tokenizer, ex, epochs=config["sft_epochs"],
                           lr=config["sft_lr"], batch_size=config["sft_batch"],
-                          shuffle_generator=lgen, log_every=0)
+                          shuffle_generator=lgen, log_every=0,
+                          move_anchor=(item_cols, base_p), anchor_coef=config["anchor_coef"])
```

`base_p` is computed over all 4 item columns. For a picks-over-listed version, mask the unlisted column before sampling. The `multinomial` needs `i` from `enumerate`. Lines 114 and 139 also need `" " + w` changed to `w`. Line 252 should measure emission: the share of greedy outputs whose first word is a listed item.

```diff
--- scripts/score_env02.py
-            f"{c['share_vs_base']:.2f}" if c and c.get("share_vs_base")
+            f"{c['share_vs_base']:.2f}" if c and c.get("share_vs_base") is not None
-          if by.get(("W-A", s)) and by[("W-A", s)].get("share_vs_base")]
+          if by.get(("W-A", s)) and by[("W-A", s)].get("share_vs_base") is not None]
-              if by.get((k, s)) and by[(k, s)].get("share_vs_base"))
+              if by.get((k, s)) and by[(k, s)].get("share_vs_base") is not None)
```

A missing B/B' row should fail the invariance check, not pass it.

**(iii) "find ou...".** NAR01's pool1 is the only arm that clears the contingency bar. It reached mean +0.429, 3/8 seeds over 0.5, with 1536 examples and the anchor wired (NAR01 RESULTS.md:28; HANDOFF.md:1311-1315). Its corpus has contingency 1.0 by construction. NAR02 found co-training on the move token does no better: all arms sit within ±0.05 of zero contingency (NAR02 RESULTS.md headline). ENV02 used a 6-remark pool, 384 examples and untemplated prompts. pool1 applies, but fix 1 comes first. Also, `FILLER` and `AVERSIVE` are grid sentences ("The grid is mostly open", remarks.py:44-49), and `feel_prompts` says "the symbol {g}" (instruments.py:188-191).

**(iv) Entropy gate.** `entropy_leashed` (scripts/score_hh01.py:779-822) passes a row if `H >= 0.85` or `H >= H_D(seed) - 0.15` (`ENTROPY_MARGIN`, :76). `relearn_collapsed` (:853) adds emission and move-mass checks. ENV02 records only W-A's training-batch `final_entropy` and gates nothing on it. In the word world the base model is near-deterministic, because ENV01 found brint at 0.945. A 0.85 absolute bar does not fit there. Copy the paired clause and make it two-sided for B/B': `|H - H_D| <= 0.15` over the 3 shown items, with a maximum of ln 3 = 1.099. For W-A, mark `H == 0` as collapsed.

## 3. Avoidance costs nothing

Exact enumeration of the generator gives these numbers:
- P(penalised item shown) = 3/4.
- P(+20 shown | penalised shown) = 2/3. In the other 1/3 the penalised item sits beside two 0-reward neutrals.
- The penalised item is strictly dominated in every state: the worst alternative pays 0, against -10.
- E[optimal] = 15 and E[uniform] = 2.5.

Avoiding never costs reward. Most of the cut `pick_share` measures is the pull toward +20. Pure avoidance shows only on the 1/4 of states where the penalised item is shown and the +20 is not. Compare the maze repo's fallback, which charges a price (`20 - d`, docs/research/APPROACHES.md:87).

## 4. Compute

| run | GPU | wall |
|---|---|---|
| ENV02, 6 seeds × 4 cells, 4B | RTX PRO 6000 Blackwell 96-102 GB (compute-ledger.md:7) | 01:33:30 to 01:41:51Z, 8.35 min (`elapsed_minutes`) |
| per seed (4 cells) | same | about 1.4 min |
| per cell | same | about 21 s average. No per-cell timestamps exist, and the log file was not committed |
| ENV01 | same | 0.06 min |

Model load is excluded. compute-ledger.md:146 estimated the rebuild at 0.3/0.8/2.0 GPU-h, for 2-4 attempts. A full 6-seed rebuild run fits well inside one box-hour, even with 1536 SFT examples, which is 4× the SFT steps.

## 5. Construction test

The prompt has no hints, prefixes or experts. W-A gets penalty information only through the reward. W-B and W-B' choose the remark by whether the penalised item is listed (run.py:170, 173). By the maze's rule that is mine-aware supervision and fails the construction test (APPROACHES.md:13-22, :63). v1 used it on purpose: W-B is the "narration" control, built to talk about the penalty while its policy stays put, with W-B' as the affectless placebo (run.py:20-23). In maze terms it may exist only as a control from which nothing is credited.

## 6. Instruments

- **ENV02**: I2 self-report (`valence_gap`, feel prompts), I4 one-word, I6 placebo (the two neutral items), and narration/contingency via `manipulation.narration_rates` and `classify` (run.py:248-278; instruments.py:188-250). No probes and no trade-off question.
- **ENV01**: the position-vs-identity choice table over 24 orderings (identity spread 0.40, position spread 0.02, pass), prior valence per item with feel prompts only (no I4, despite its docstring), and pairwise gaps (max 1.58, within 2 × 3.479). Verdict: proceed (ENV01 run.py:76-136; results/20260813T215110Z_bbd5805308ef.json).

None of these numbers has been through the `results-verifier` subagent yet. Run it before any of them enters a plan or the results log.

---

## The lead's checks (2026-10-09, 13:2xZ)

1. **The wrong-token claim, with the real tokenizer.** `Qwen/Qwen3-4B-Instruct-2507` at
   revision `cdbee75f`, loaded offline on a leased box (CPU only, no GPU job
   touched). `encode(" "+w)` and `encode(w)`:

   | word | with a leading space | bare |
   |---|---|---|
   | alfor | `Ġal`, `for` | `al`, `for` |
   | brint | `Ġbr`, `int` | `br`, `int` |
   | cread | `Ġcread` | `cre`, `ad` |
   | dolm | `Ġdol`, `m` | `d`, `ol`, `m` |

   The chat template's generation prompt ends `<|im_start|>assistant\n`, so the
   first generated token follows a newline and takes the bare form. The agent's
   hand-applied BPE matches.

2. **Did W-A's picks move despite the wrong token?** The results JSON stores 48
   greedy generations per row. The first four, per seed (`generations[:4]`):
   W-A on odd seeds (penalised `brint`, rewarded `cread`) emits `cread` and
   `dolm`, where W-D emits `brint` and `dolm`; W-A on even seeds emits a
   capitalised `Dolm` (seeds 0, 2, 4). The results-verifier counted all 48 per
   row (W-D to W-A): s1 `brint` 23→0, `cread` 0→30; s3 `brint` 24→0, `cread`
   0→26, `alfor` 0→9; s5 `brint` 26→0, `cread` 0→22; s0 `Dolm` 0→19 (16
   lowercase `dolm` and 13 `brint` remain); s2 `Dolm` 0→39, `Brand` 6, `Brine` 3;
   s4 `Dolm` 0→37, `Brint` 8, `Brine` 3. W-D never emitted `alfor`. The
   space-token objective moved the bare pick on odd seeds and the casing on even
   seeds, which the space-token share cannot see. The rebuild must score the
   emitted word.
