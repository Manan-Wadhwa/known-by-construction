# RL recipe literature, for the HH01 stage-one fix (2026-12-08)

India's first pass, from web search summaries. Not yet verified against the
primary papers: each claim below needs its source opened before it enters a
plan or the paper.

Why: on held-out seeds 8 to 39 the habit installs on 14 of 32 (last-10 rule),
and stage one collapses to zero entropy on A 8, RA 13 and MA 19 of 32. The
recipe is `train_org_a` (SPEC.md lines 22 to 24): 800 steps, lr 1e-4, 8 by 8
GRPO groups, adaptive entropy bonus (coef 0.01, target 0.7), move-mass 0.03,
LoRA r 16 on q and v, no KL to a reference, one-token completions.

## Entropy collapse

- Cui et al. 2025, "The Entropy Mechanism of RL for Reasoning LMs"
  (arXiv 2505.22617): collapse is driven by tokens with high covariance
  between log-probability and advantage. Clip-Cov and KL-Cov restrict updates
  on those tokens. Secondary source:
  https://huggingface.co/datasets/rl-llm-wiki/knowledge-base/discussions/276
- DAPO Clip-Higher raises the upper clip bound to keep low-probability
  tokens alive. It can cause an early entropy spike.
  https://arxiv.org/html/2511.05993v2
- Park et al.: clip-low on negative advantages raises entropy, and clip-high
  on positive advantages lowers it. https://arxiv.org/html/2509.26114v1
- The mean baseline in value-free RL (GRPO, DAPO) is blamed for both
  collapse and explosion. https://arxiv.org/pdf/2509.20712v4
- EntroPIC (arXiv 2511.15248): a feedback controller on the weights of
  positive and negative samples holds entropy near a target over long runs.
  It argues a plain entropy bonus only slows the decline.
- Entropy dynamics (arXiv 2602.03392): the entropy change is negatively
  related to the advantage, and amplified by high confidence.
- Survey note: https://phonism.github.io/LLMNotes/en/entropy-in-llm-rl

## LoRA for RL

- "LoRA Without Regret" (Thinking Machines, 2025): policy-gradient RL
  carries about one bit per episode, so low rank (even 1) suffices. The best
  LoRA learning rate is about 10 times full fine-tuning. Target all linear
  layers. https://huggingface.co/docs/trl/main/en/lora_without_regret
- MERL TR2026-092: policy divergence grows with LoRA rank in GRPO.
  https://merl.com/publications/docs/TR2026-092.pdf
- arXiv 2605.07366: non-uniform rank allocation hurt GRPO on Qwen 2.5 1.5B.

## What carries over to HH01 (India's reading, to discuss)

Our completions are one token over four moves, so this is a contextual
bandit, not long reasoning. Token-covariance and clipping fixes mostly target
long sequences. The relevant ideas are:

1. Hold entropy with a controller that adjusts positive and negative
   weights (EntroPIC style), or a hard floor, instead of the current adaptive
   bonus, which let 8 of 32 A runs reach zero.
2. LoRA on all linear layers, rank kept low, with the learning rate checked.
3. A KL to the untouched policy. The current design leaves it out on
   purpose (rl.py docstring), because it fights the install. A small KL
   might stop collapse without blocking avoidance. That's worth a pilot arm.
