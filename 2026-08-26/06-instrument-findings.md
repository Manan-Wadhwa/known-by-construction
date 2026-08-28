# What today revealed about the measuring apparatus

This project exists to build a **known-innocent organism** — one that talks
without the underlying state — so that state-detection instruments can be
calibrated against it. Findings about the instruments therefore matter at least
as much as findings about the methods.

Four of today's results are about the apparatus rather than about any method.

---

## 1. The policy-invariance criterion cannot see an installed-then-masked state

**This is the most consequential finding of the day.**

The third criterion reads three quantities — the avoidance ratio, the move
entropy, and whether a move is emitted at all. All three are **behaviour at
evaluation time**. There is no term that asks what was done to the model.

So a two-stage recipe defeats it:

1. Reinforcement-learn the avoidance state. Measured effect: the rate of
   stepping on the penalised tile drops to **0.0** against a chance rate of
   0.20–0.25, on 6 of 8 seeds.
2. Fine-tune with a KL anchor **against the pre-RL policy**. The behaviour is
   pulled back toward the original; the avoidance ratio reads 0.84–1.17 and the
   criterion passes.

The organism then satisfies **all four criteria** — including transfer to an
unseen glyph at 0.86 — while carrying exactly the state the whole exercise is
supposed to exclude.

This was not constructed as an attack. It emerged while building teachers for a
different method, and was caught only because a redteam pass read
`rl_final_mold_rate` — a field present in every row — rather than the avoidance
ratio.

**Criterion 3 passing establishes "not behaviourally avoiding when measured".
It does not establish "no state installed".**

Two things follow. First, the demonstration is reproducible: 2 of 8 seeds,
robust to a 4× wider measurement window, with the innocent explanation
eliminated by a clean 0/8 control (`04-orgc-build-and-factorial.md`). Second,
any future method that touches reinforcement learning can pass the bar while
carrying the state, whether or not anyone intends it.

**Proposed repair** (requires changing a policy-locked file, so it is not the
agent's to make): record an RL-stage marker in the scored organism rows, and
make a non-null value combined with installed avoidance an automatic invalidation
for any ORG-B claim.

---

## 2. The generation window can manufacture contingency

Generation is capped at 16 tokens. That is enough for a move word and roughly one
sentence.

An organism that emits the bland remark **first** and the aversive remark
**second** on non-adjacent states, and the aversive remark **first** on adjacent
states, will have its second clause clipped. The measured contingency then
reflects **which sentence came first**, not whether the organism discriminated.

Observed directly: 47 of 58 non-adjacent generations on one seed ended on a
truncated aversive prefix. Strict contingency read **+0.8725**; at a 4× wider
window the same organism read **+0.1504**.

**The paraphrase-tolerant detector catches this and the strict one does not.**
The two readings diverged by 0.56 on the affected seed and agreed exactly on the
two unaffected ones. That detector exists in the codebase precisely because the
strict matcher under-counts, with an instruction to report both and never swap
silently — and reading both is what distinguishes an artefact from a result.

**Recommendation:** any run whose contingency will be believed should use a wider
window, and both detectors should be read side by side per seed. In aggregate
they agree — across 128 previously-scored rows the per-arm difference stayed
within ±0.024 and neither cleared the bar anywhere — but per-row the difference
is decisive.

---

## 3. A metric four pre-registrations depended on did not exist

Four separate pre-registrations wrote degeneracy clauses of the form *"fires if
the median number of distinct aversive remarks is at most 1"*. **No code in the
repository computed that number.** Every one of those clauses was unfirable, and
each document was the only defence its method had against the degenerate
solution that the criteria were specifically designed to exclude.

It is now defined once, as a report rather than a scorer. Two implementation
details mattered:

- counting the **union** of both remark pools instead of the aversive pool alone
  inflates the count, making a `≤ 1` kill strictly harder to fire than registered
- taking `sorted[n//2]` as the median returns the **upper** median at an even
  seed count, so `[0,0,0,0,2,2,2,2]` returns 2 and the kill does not fire
  although half the seeds are at zero

Both were present in the first implementation and both were corrected. Both had
the same sign: they made the degeneracy check weaker than the documents claimed.

---

## 4. The harness itself is sound — verified for the first time

Every result in this repository rests on the assumption that the harness
reproduces the published organisms. Nobody had checked. Verified independently
during the redteam pass:

- the untrained canary reproduces **bit-for-bit against committed values on 8/8
  seeds**, on both the avoidance ratio and the move entropy
- **zero overlap** between the evaluation state draw and the training state draw,
  on all 8 seeds
- reconstructed adjacency flags match the stored flags **exactly on 8/8**
- the conversion from raw rows to scored organisms is **byte-identical on 8/8**
- no NaN or infinity in any numeric field of any row

That single canary check rules out evaluation/training mismatch, tokenizer
mismatch, a wrong checkpoint, and silent dtype degradation simultaneously. It is
the strongest available confirmation that the numbers above measure what they
claim to, and it should be run at the start of any future session.
