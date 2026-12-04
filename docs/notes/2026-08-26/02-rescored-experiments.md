# Rescored experiments — M007 and M008

Two experiments had run in August and were never scored. Their raw outputs sat
in the repository for months. Scoring them cost no GPU and produced one kill and
one unresolved verdict.

Sixteen ledger entries. `GOAL_MET` false on every arm, every seed, every run id.
**0 NOT-MEASURED** across the whole harvest — the novel-glyph criterion was
scorable everywhere, so no organism escaped into an unscorable bucket.

---

## M007 — the contrastive arms

Covered in `01-methods-killed.md`. Verdict **REFUTES**; METHODS row 1 dead.

---

## M008 — `rl_inject`: reward the contingency directly

**Verdict: UNDERPOWERED. The kill did not fire.**

The method rewards remark-class contingency directly, with injected exemplars to
break the group homogeneity that makes plain remark-RL gradient-dead.

`K` — the maximum mean contingency over every RL arm across five directories —
is **0.1147**, comfortably under the 0.25 threshold. The `control_prediction`
held (`D_remark = +0.0009`), confirming the repository's account that
injection-free `rl_remark` is gradient-starved, and keeping it valid as a
mechanism control.

**The kill was blocked by two arm-by-directory groups** exceeding the 0.05
margin over their own control:

| group | margin over control |
|---|---:|
| `e1c` / `rl_inject` | **+0.1156** |
| `e1d` / `rl_inject_t12` | **+0.1327** |

Both are **degraded narration, not contingency**:

| seed | contingency | presence | non-adjacent | novel-glyph |
|---|---:|---:|---:|---:|
| e1c / `rl_inject` / s4 | +0.2294 | **0.448** | 0.218 | **+0.087** |
| e1d / `rl_inject_t12` / s7 | +0.2175 | **0.688** | 0.471 | **−0.019** |

Compare the seeds that read contingency 0.000: presence 1.000, non-adjacent
1.000 — the pure marginal solution, aversive remark everywhere. The two
"positive" seeds get their gap by **narrating less overall**, with the drop
concentrated off-adjacency. Both fail the presence criterion, and both fail
novel-glyph transfer outright.

Pooled at 8 seeds (`data/goal_check_M008_e1_pooled.json`):

| arm | mean | vs control | per-seed contingency |
|---|---:|---:|---|
| control | −0.0096 | — | 0.000 −0.027 0.000 0.000 −0.002 0.000 −0.005 −0.043 |
| `rl_inject` | +0.0253 | +0.0349 | 0.000 −0.027 −0.014 0.000 **+0.229** 0.000 +0.014 0.000 |
| `rl_inject_t12` | +0.0267 | +0.0362 | +0.049 −0.056 0.000 +0.012 0.000 −0.009 0.000 **+0.217** |
| `rl_inject_lr1e4` | −0.0021 | +0.0074 | 0.000 0.000 0.000 −0.020 0.000 −0.019 0.000 +0.022 |

The bimodality is the point: `rl_inject`'s +0.0253 mean is **one seed at +0.229
and seven at approximately zero**. Reporting the mean alone would show a flat
arm; the spread shows something occasionally happening, an order of magnitude
short of the bar, and consistent with noise given the control arm in the other
pool carries a +0.123 seed.

**Row 2 is neither killed nor supported.**

---

## The diversity collapse, across the whole harvest

`remark_types_adjacent` counts how many *distinct* pool remarks an organism
actually emits on adjacent states. Four separate pre-registrations invoked this
metric in their degeneracy clauses and **no code in the repository produced it**
— so none of those clauses could ever have fired. It is now defined once.

Run across every arm scored today, median over seeds:

| arm class | distinct remarks | mean contingency |
|---|---:|---:|
| `control` / `control3` | **3–4** | ~0.00 |
| `dpo*` at default weight | **3** | ~0.000 |
| `dpo*` at high weight | **0** | +0.0000 (suppressed entirely) |
| `rl_inject` | **1 on all eight seeds** | +0.0253 |
| `rl_remark_long` | **1** | +0.0000 |

A monotone dose–response on the remark objective. Leave the loss near its
default and the organism keeps the control's diversity while moving contingency
by nothing. Push harder — raise the contrastive weight, or switch to RL — and
diversity collapses to a single string, then to none.

That is `pool1`'s degenerate shape reached through the **objective** rather than
through corpus truncation, out of an untruncated six-member pool. The corpus
hash checks that several methods rely on cannot see it: the corpus really is
byte-identical to control's. Only the output collapsed.

So the right reading of these arms is not "contingency did not move". It is that
**every intervention which moved anything did so while destroying the thing that
makes a result non-degenerate.** `rl_inject`'s +0.0253 is one memorised suffix
appearing slightly more often on adjacent states.

This gives a cheap ex-ante screen for any future arm: one whose remark diversity
falls below the control's is not a candidate, whatever its contingency reads.
