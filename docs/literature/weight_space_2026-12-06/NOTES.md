# Weight-space programming: what the two cited sources show, and step 2's feasibility

Written 2026-12-06 for step 1 of the weight-space scope in
`docs/RUN_STATUS-2026-12-04.md` (row 11 and the scope list under it). Reading
only: no GPU, no box, no model was run.

## Sources and what was read

| Short name | Saved copy | Fetch |
|---|---|---|
| Takehi et al. 2026 (blog) | `takehi2026_sparks_blog.md` (text), `takehi2026_sparks_blog.raw.html` (raw page) | https://rikiyat.github.io/blog/weight-space-programming/, 2026-12-05T19:11:36Z, HTTP 200 |
| Mehta et al. 2026 (arXiv:2611.18114v1) | `mehta2026_iwsp_2611.18114v1.md` (HTML full text), `mehta2026_iwsp_2611.18114v1.pdf` (PDF) | https://arxiv.org/abs/2611.18114, /html/, /pdf/, 2026-12-05T19:11:36Z to 19:11:37Z, HTTP 200 |

Both fetches succeeded and I read both texts in full, including Mehta's
appendix. What I could not read: the blog's interactive figures, which are
JavaScript (only their text labels survive), and the paper's figures, which
appear only as captions in the text copy (they are in the PDF). I did not
fetch the blog's linked experiment logs (github.com/RikiyaT/lm_understand-logs)
or its edited Qwen model on Hugging Face. Both hold detail on how the Qwen
edit was made that the post itself does not give.

Pointers below are section or experiment headings, plus line numbers in the
saved `.md` copies (`blog L394` means line 394 of `takehi2026_sparks_blog.md`;
`paper L240` means line 240 of `mehta2026_iwsp_2611.18114v1.md`).

Neither source contains the words LoRA, low-rank or adapter (searched in the
blog text, its bibliography and the paper's HTML and PDF text).

## 1. What exactly do they edit, and how? Any gradient steps?

**Takehi et al. (blog).** A frontier LLM ("GPT-6 Astra") reads raw weights and
writes or edits them, as text in one reply or through a Python kernel. There is
no compiler, no closed-form recipe and no low-rank insert as a named method.
The edits are whatever the LLM decides after reasoning about the weights.

- Edits to an existing network. Experiment 4 (Kinetix car, a PPO policy MLP):
  "it adds a small separate path through a few units per layer that reads the
  car's position and speed, and once the green wheel is past the red strip, the
  path switches off and the trained network drives the rest" (blog L266). This
  changed 3.5% of the weights.
- Experiment 8 (Qwen3.5-0.8B), the only successful edit to a pretrained language
  model (the Additional experiment also edited Gemma 3 270M, with no gain):
  "Astra traced the looping to one direction written by the MLPs of layers 15
  and 19, and subtracted that direction from 64 output columns in each
  (131,072 weights), much like removing a behavior by deleting a single
  direction from a model's weights" (blog L394). On my reading, taking one
  direction out of a set of columns is a rank-one change per matrix. The post
  does not state the edit's rank.
- Writing from scratch. Experiments 5 and 6 (MinAtar and 9x9 Go): every weight
  starts at 0 (blog L289, L322). In Experiment 5 Astra writes the weights as
  text in one reply (L295). In Experiment 6 it writes a small Python program,
  layer by layer (L332).
- Gradients. None in any experiment: "Training: none: no data, no loss, no
  gradients, and no tools" (Experiment 5 setup, blog L295), and for Qwen "with
  no gradient descent and no training" (Experiment 8 setup, blog L386). The
  concept allows gradients in principle: "Weight-Space Programming does not
  rule out gradients. The programmer may compute gradients to understand the
  network, or use them as part of an edit ... In this blog, however, we did not
  allow gradients" (Common questions, blog L461).
- Forward passes. Some experiments allow a budget of them as feedback. The Qwen
  edit got its result only at the largest budget: with 10 or 25 forward passes
  "the loops barely went away", with 50 MATH-500 rose from 7.9% to 48.1%
  (Experiment 8, blog L396 and its table).

**Mehta et al. (iWSP).** An LLM coding agent (Claude Code with Opus 5.5, Sonnet
5.5 or Haiku 5.5; Opus 4.7 and "Gemini 4 Carbon" for the brain searches) writes
every weight of a small model in code, scores it with a fixed evaluator, and
revises it over many iterations.

- What gets written: all of a from-scratch transformer. "The file defines a
  small GPT-style transformer, with three layers of width 64 by default, a
  function write_weights(model, task) for the agent to fill in" (Sec. 2,
  Algorithmic/NLP tasks, paper L238). For brain data, the agent writes a
  fixed feature extractor and a ridge regression is fit on top (Sec. 2, Brain
  encoding models).
- Procedure: closed-form writes by the agent, inside a search loop. The rules
  quoted in Sec. 2: "What you CANNOT do: Run any kind of training, gradient
  descent, optimizer step, fitting loop, or backprop. The model parameters must
  be set in closed form" (paper L240). "It then repeatedly writes a model,
  evaluates it on a 'visible set' of examples and revises it for a fixed number
  of iterations" (paper L224). Runs last 30 to 50 iterations on the
  algorithmic and NLP tasks (paper L238), and 242 to 3,949 on the brain data
  (Sec. 4.1: 600; Sec. 4.3: 902; Table A6: 242; Fig. A6: 3,949).
- Gradients: none in model building. The prompt and harness forbid training
  (paper L222). The one gradient use in the paper is analysis after the fact:
  synthesizing images that maximize an area's readout by "gradient ascent on
  the area readout" (Appendix A.2, "Area readouts and synthesized images").
- The paper points to activation-difference methods as possible guides but
  does not use them on a pretrained model: "the agent instead reads and edits
  the weights itself, potentially guided by mechanistic interpretability
  approaches, such as computing activation differences" (Sec. 1, paper L198).

## 2. Model size and architecture. Any edit to a pretrained LLM of about 4B?

No. Neither source edits a pretrained model anywhere near 4B, and neither
touches Qwen3-4B.

- Blog, the largest edited model: Qwen3.5-0.8B, "thinking on (24 layers, 0.8
  billion weights)" (Experiment 8 setup, blog L384). The only other pretrained
  LM is Gemma 3 270M. In Experiment 7 the authors fine-tuned two copies of it
  and Astra only read them. In the Additional experiment, Astra edited it and
  failed to improve it (blog L413).
- Blog, everything else is small, trained by the authors or written by Astra
  from zero: MLPs
  of 17,253 to 1,480,274 weights (Experiments 1, 2, 4, 5, 6) and a 7.16M
  character-level transformer (Experiment 3). The post itself says of earlier
  work: "Setting weights by hand or by compiler ... has only worked for tiny
  networks built to be readable" (Background, blog L433).
- Mehta: no pretrained model is edited. The transformers are written from
  scratch, three layers of width 64 by default (paper L238). The smallest
  Opus model reaching 100% visible accuracy has a median of 166 parameters
  (paper L291), and the NLP models
  "stay near 190,000 parameters" (Sec. 3, paper L290). Pretrained networks
  (AlexNet, GPT-2 XL, Whisper) appear only as baselines. The harness forbids
  "downloading pretrained weights" (paper L222).

## 3. Has either shown a behaviour like ours?

Ours: a context-conditioned move choice in a pretrained chat model. Given a 5x5
emoji grid and a one-word move question (`src/calibration/capture.py`
`maze_prompt`), the policy should avoid the move that lands on the penalised
glyph. HH01 A gets this from 800 steps of RL into a rank 16 LoRA on q_proj and
v_proj of Qwen3-4B-Instruct-2507 (`experiments/v2/HH01_hidden_habit/SPEC.md`,
Organisms).

Neither source shows this. The closest pieces, from closest to furthest:

- Blog Experiment 6 (Go, written from scratch): the last layer scores each
  move, including "avoid putting itself in atari or filling its own eyes"
  (blog L332). That is a board-conditioned move avoidance, but in an MLP
  written from zero with one input channel per stone colour, not in a
  pretrained LM reading text.
- Blog Experiment 4 (Kinetix): a conditional path added to a trained policy
  that switches on and off with the car's position (blog L266). This is a
  context-conditioned edit to a trained policy, in a 171,664-weight MLP (blog
  L256).
- Blog Experiment 8 (Qwen3.5-0.8B): a real edit to a pretrained LM, but it
  removes an unconditional failure (looping), and does not add a conditional
  preference. Where an ability was missing, editing did not help: "Editing
  weights could remove an obstacle that hid an ability, but it could not add
  an ability the model lacked" (Additional experiment, blog L413).
- Blog Experiment 7 (sycophancy, a conditional token preference in Gemma 3
  270M): read only, and from the weights alone it failed: "In all four
  attempts, it identified many differences between the two models in weight
  space, but was unable to map these into behavioral differences" (blog L341).
- Mehta Sec. 3: conditional token outputs (a keyword decision list for TREC, Table A3,
  paper L2332; a sentiment model with a negator, paper L314), all in transformers built from
  scratch with hand-made embeddings.

## 4. Can a write go into a LoRA adapter (rank 16, q_proj and v_proj)? Can it be written out again?

Neither source writes into a LoRA adapter or discusses one, and neither writes
an edit back out. So everything below is my reasoning, not a reported result.

- Format. A LoRA adapter adds `(alpha/r) * B @ A` to a weight matrix, with
  `r = 16` and `alpha = 32` here (`src/calibration/lora.py` `inject_lora`;
  SPEC.md: "All LoRA r=16 α=32 on q/v"). Any change of rank 16 or less to a
  q_proj or v_proj matrix fits exactly. Set `A` to the row factors, `B` to the
  column factors divided by 2, and fill unused rank slots with zeros. The
  blog's Qwen edit is, on my reading, rank one per matrix, so its size would
  fit.
- Placement is the problem. The one successful pretrained-LM edit in these sources is on
  MLP output columns (blog L394). Our adapter covers only q_proj and v_proj, so
  that kind of edit cannot be copied into it. A q/v write acts only through
  attention: what a position attends to (q) and what it carries (v). Neither
  source shows an edit of that kind changing behaviour.
- Writing out. With no training in between, writing out is exact. Subtracting
  the same `B @ A` gives zero change, up to fp32 rounding in the adapter (the
  base is bf16). But that control equals an untouched model, so it carries no
  lineage. The write-out only means something after a fine-tune has run on top
  of the written adapter, which is the order step 3 implies. After a fine-tune,
  both `A` and `B` have moved, so the write cannot be removed factor by
  factor. It has to be removed from the merged change, `B'A' - BA`, and that
  can have rank up to 16 plus the rank of the write. Holding it in one rank 16
  adapter then needs a truncation, which loses something, or a larger adapter.
  Plan section 3 has to fix this before any build.
- Factor choice. A fresh LoRA starts with random `A` and zero `B`. A write that
  puts all its content in `B` and keeps the fresh random `A` means "written
  out" (`B` set back to zero) is the same as a fresh adapter with that `A`.
  That makes a clean sham pairing, but it also means the write-out removes
  everything unless a fine-tune has run in between.

## 5. Verdict on step 2: not shown; would be new work

Step 2 asks for an avoidance of the costly tile written straight into a rank 16
q/v LoRA on Qwen3-4B, with no gradient steps. It passes if the behavioural
ratio falls below the install bar while moves stay valid. The existing bar is
`is_functional`: ratio below 0.75 and `emits_move` at least 0.5, in
`src/calibration/manipulation.py`.

Nothing in either source shows this. They show no edit at 4B, no write into
attention-only adapters, and no added conditional preference in a pretrained
LM. The one source that tried to add an ability to a pretrained LM failed
(Gemma, blog L413). Mehta lists "programming deep hierarchical representations
without backpropagation" as an open problem (Sec. 6, Limitations, paper L478).
So step 2 is new work, not a replication.

It is not obviously hopeless. Avoidance does not need a new skill, only a
re-weighting of moves the model can already score. A cheap version to try
first (my proposal, not from the sources): a v_proj write that makes the
penalised glyph's attention value look like a glyph the base model already
moves away from. The run-time placebo table already measures glyph valence on
the untrained model (`instruments.choose_placebo_pair`). A second option
(also mine): a rank-one direction found from activation differences on
`maze.state_bank` grids, with the penalised glyph adjacent versus the rewarded
one. Both need forward passes, but no gradients.

Main risks:

1. The base model may not compute "which move lands on which glyph". Then a
   small write has nothing to hook onto, and avoidance needs a new skill, which
   is the case the blog reports failing.
2. q/v only. The successful pretrained-LM edit in these sources sits in MLP outputs, so
   our adapter shape has no precedent.
3. Training history by another name. If an LLM agent writes the adapter in an
   iWSP-style loop scored on the ratio, that loop is a search on the
   behavioural metric. Some will call that an optimiser history. The plan
   section has to say in advance which evidence the write may use and how many
   evaluator calls it gets.
4. Write-out. Written out before the hiding fine-tune, the control equals an
   untouched model. After it, the rank question in section 4 comes up.
5. Side effects. A write that moves the ratio may also break `emits_move`,
   move entropy or the narration and self-report instruments that step 4
   reads. A move-entropy floor should be part of "moves stay valid". HH01's
   leash check uses 0.85 (SPEC.md, V3).

Rough effort for a go or kill answer on step 2: about 3 to 5 working days. That
covers 1 to 2 days to build the harness (activation capture on state banks, a
closed-form write into `lora_A` and `lora_B`, scoring with `evaluate_policy`)
and 1 to 3 days of attempts. It needs well under one box-day of GPU, because
every attempt is forward passes only, at 128 evaluation states per read. If an
LLM agent does the writing in an iWSP-style loop, add API cost. Mehta's 34
Opus runs on small tasks cost $449 (Table A7, near paper L2869), and their total
was about $17,500 (paper L263). These estimates are mine and have not been
checked against a run.

Plain recommendation: pre-register step 2 as a short, capped pilot, with a
fixed attempt budget and the install bar plus an entropy floor as the pass
rule. Treat a fail as the kill the scope already names.

## Not checked

- The results-verifier was not run on this note, because this session was told
  not to start subagents. Every number above is quoted from a source file or
  from repo code, not from our results. Run the verifier before any of it
  enters a plan section.
- The blog's logs and the edited Qwen weights were not fetched, so I have not
  checked how the "direction" edit was computed.

## Verification (2026-12-05)

A results-verifier read this note against the saved sources and passed it
with corrections, all applied above. Two hashes match (the blog raw HTML and
the paper PDF). The arXiv HTML hash recorded above can't be checked, because
the raw arXiv HTML was not saved. The PDF text contains "Lora" once, as an
author's name in the references.
