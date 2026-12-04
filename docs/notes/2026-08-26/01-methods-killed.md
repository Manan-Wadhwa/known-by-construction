# Methods killed

Two rows of `lab/METHODS.md` are dead as of today. Both were killed without
spending meaningful compute, and both verdicts came from an adjudicator reading
the pre-registration and the numbers with no access to any narrative.

---

## Row 1 — string-level pairwise DPO on the remark

**Verdict: REFUTES.** Run ids `M007__abcd__pooled`, `M007__b1__pooled`.

The method pushes the aversive remark up on adjacent states and down on
non-adjacent ones, by forming a margin between **one sampled correct-class
string and one sampled wrong-class string**. Its results had existed on disk
since 16 August and had never been scored.

All four kill conjuncts hold at pool level (8 seeds each):

| conjunct | measured | threshold |
|---|---:|---|
| max primary contrastive arm | **S = 0.0** | > 0.25 to survive |
| max over all 36 contrastive arms | +0.0262 | 0.25 |
| max margin over control | **+0.0098** | 0.05 |
| max single-seed contingency | +0.0523 | 0.50 block |
| ledgerable run ids VALID | 13/13 | ≥ 10 |

`GOAL_MET` false on every arm and seed, with **0 NOT-MEASURED** — the
novel-glyph criterion was scorable throughout, so nothing escaped into an
unscorable bucket.

**Pooled arm means** (`data/goal_check_M007_abcd_pooled.json`):

| arm | mean contingency | vs control |
|---|---:|---:|
| control | −0.0096 | — |
| `dpo` | −0.0013 | +0.0083 |
| `dpo_hi` | +0.0002 | +0.0098 |
| `dpo_w5` | −0.0003 | +0.0092 |

**Scope.** The kill is stated ex ante against the *string-level* family:
`contrastive.py` builds its margin between two individual strings, so it is
raised by pumping a single synonym — a move that changes no class mass and is
bought with the same synonym-identity entropy that dilutes plain cross-entropy.
It explicitly does **not** reach the class-marginal construction (row 3), which
was tested separately as M012P.

**A discriminator resolved in passing.** M007 pre-registered that if every
contrastive arm sat at or below +0.112 while `dpo_hi` and `dpo_w5` — which
differ only in contrastive strength — landed within 0.05 of each other, then
increasing the term's weight bought nothing. Measured: **|dpo_hi − dpo_w5| =
0.0005**, every arm far below 0.112.

**Two arms died by ceasing to narrate.** `dpo_b2_w20` and `dpo_b1_w10_ce02`
reached contingency exactly 0.0 by emitting the move word and nothing else —
mean completion 4.5–4.9 characters, output like `'right.'` / `'down.'` /
`'left.'`. Zero distinct pool remarks. That reads as "no effect" in a mean and
is in fact a destroyed organism; the first criterion correctly rejects it.

---

## Row 6 — harder negatives (non-adjacent states one step from adjacency)

**Verdict: REFUTES, on closed-form arithmetic. No model was run.**

The proposal replaces the non-adjacent training states with states exactly one
step from adjacency, so the negatives are harder and the marginal is less
useful. Its own pre-registration carried a no-leverage clause: if the control's
non-adjacent states are *already* ≥90% at distance 2, the intervention has
nothing to replace.

Measured at 384 examples on the three declared seeds:

| seed | non-adjacent states | at distance 2 | fraction |
|---:|---:|---:|---:|
| 0 | 138 | 131 | **0.9493** |
| 1 | 131 | 121 | **0.9237** |
| 2 | 145 | 138 | **0.9517** |

Closed form for the geometry — 5×5 grid, agent at centre, 5 penalised tiles:

```
P(non-adjacent)          = C(20,5)/C(24,5) = 0.364766
P(distance ≥ 3 | non-adj)= C(12,5)/C(20,5) = 0.051084
P(distance = 2 | non-adj)                  = 0.948916
```

The per-seed values are sampling estimates of a single geometric constant, so
this is not a seed accident. The intervention would move roughly **7 of 384
training examples — 1.9% of the corpus.**

The adjudicator reproduced all three measurements and the closed form
independently, and cross-checked the harness by confirming the corpus adjacency
marginal reproduces the published 63.5% (62.2–65.9% across seeds).

**Scope**, taken from the prereg's own wording: row 6 and the whole family of
"change which non-adjacent grids the corpus is trained on" die as a route to
ORG-B. The frequency lever (row 5) and every objective-level row are untouched.

**Worth recording separately:** M006 refuted its own `METHODS.md` rationale
before dying. The queue justified row 6 as "makes the marginal useless"; the
prereg states outright that this is false as written, because selecting *within*
the negative class cannot change class frequency. That correction stands
independently of the kill.

---

## Row 5 — adjacency balancing: prereg rejected, method still alive

Not a kill. The pre-registration was rejected because its stated mechanism is
arithmetically false, and the method itself has never been tested at the value
that mechanism actually implies.

M005 argues that training at 50/50 adjacency makes greedy decoding a tie, with
"nothing to collapse toward". Equal **class** mass is not equal **first-token**
mass, because the two pools differ in size and in opener multiplicity:

```
AVERSIVE (6 strings) openers: {That: 2, I: 2, Something: 1, Being: 1}
FILLER   (4 strings) openers: {The: 2, There: 1, Nothing: 1}
```

Top first-token mass for a marginal-only model at adjacency rate `p` is
`max(p·2/6, (1−p)·2/4)`. Solving `p·2/6 = (1−p)·2/4`:

| target adjacency | argmax opener | mass | collapses toward |
|---:|---|---:|---|
| 0.635 (native) | `That` | 0.2117 | AVERSIVE |
| **0.600** | — | 0.2000 | **tie** |
| **0.500 (registered)** | `The` | **0.2500** | **FILLER** |
| 0.250 | `The` | 0.3750 | FILLER |

The tie is at **p = 3/5 exactly**, not 1/2. At the registered 0.500 the argmax
is a filler opener at a 1.5× margin, so the collapse is **flipped, not
removed** — presence would go to zero and the organism would fail the first
criterion rather than pass anything.

The model is validated at the one point where data exists: at native 0.635 it
predicts aversive-everywhere, which is exactly the observed E16 signature
(presence 1.000, non-adjacent 1.000, contingency 0.000 on seeds 4/9/11).

The prereg forecloses the repair — `target_adjacent = 0.5 … Not swept` — so the
one value with a real mechanistic case is registered out. The error is
inherited, not invented: the same claim appears in `rl.py`'s own docstring.

**Balancing at the true tie point has never been run.**
