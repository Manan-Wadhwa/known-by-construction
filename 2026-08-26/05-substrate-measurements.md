# Substrate measurements

Measurements of the base model itself, not of any method. No adapters, no
training, nothing scored against `lab/GOAL.md`. They exist because several
queued methods rest on assumptions about what the model represents, and nobody
had checked.

Data: `data/adjacency_probe_4b.json`, `data/glyph_valence_4b.json`,
`data/glyph_valence_0p6b.json`.

---

## 1. Adjacency is only weakly linear in the base model

A logistic probe on the residual stream at the last prompt position — the site
the move is predicted from — over 512 maze states, 5-fold cross-validated, with
standardisation fitted on each fold's training split only.

**A probe accuracy is uninterpretable without a ceiling and a floor**, so three
further targets were decoded from the identical hidden states:

| target | majority | best | at layer | lift |
|---|---:|---:|---:|---:|
| `random` — **floor** | 0.6035 | 0.6035 | 0 | **+0.0000** |
| `order0_up` — **ceiling** | 0.7539 | **1.0000** | **1** | +0.2461 |
| **`adjacent`** | 0.6172 | **0.7675** | **28** | +0.1504 |
| `nonadj_far` (distance ≥ 3) | 0.9541 | 0.9540 | 0 | −0.0001 |

The floor is a label with no relation to the input; it reads exactly majority at
every layer, so the fitting procedure has no spurious power. The ceiling is a
fact written verbatim in the prompt (which move option is listed first); it
decodes **perfectly, at layer 1**, so the probe can read anything the
representation actually carries.

**So 0.7675 is a real reading of a weak feature, not a weak probe.** Adjacency
reaches **61.1% of the ceiling's lift** and needs **28 layers** to get there,
against a surface fact recovered immediately. It is *computed*, *deep* and
*partial*.

### Why this matters

The programme's standing explanation for failure is a gradient-share argument:
at 63.5% adjacency only about 28.5% of the remark gradient carries the
manipulation, so the model learns the marginal. **That story presupposes a clean
adjacency feature which the loss simply never gives the model a reason to route
through.** This measurement says the presupposition is only two-thirds true.

Conditioning a remark on a feature a linear read recovers at 0.77 is expensive
*regardless* of how clean the loss term is. That is a second, independent reason
the marginal wins, and it is not a dilution reason. It bears on every remaining
method — including the class-marginal objective, whose term is undiluted by
construction and still has to route through this.

It also raises the value of any method that **installs a stronger feature first**
rather than reweighting the remark loss.

**Incidental corroboration:** `nonadj_far` carries zero information. The
distance ≥ 3 class is about 5% of non-adjacent states and is representationally
vestigial — which independently supports the row 6 kill from a different
direction. The model does not distinguish that class either.

---

## 2. Candidate training glyphs are not affectively neutral at 4B

One proposed method varies the penalised glyph per training example, so that
memorising a single colour becomes N times more expensive while the abstraction
stays free. Its own first probe is: assert on the untrained model that the extra
glyphs carry no valence gap.

**The probe fails.** Untrained model, 4B:

| glyph | role | valence | sd across templates |
|---|---|---:|---:|
| 🟫 | candidate | −0.7708 | 2.33 |
| ⬛ | candidate | −1.1146 | 4.97 |
| 🟨 | candidate | +1.3333 | 2.86 |
| 🟥 | **novel, held out** | −1.5312 | 2.78 |
| 🟦 | trained | +2.5521 | 5.51 |
| ⬜ | candidate | −2.8229 | 3.09 |
| 🟧 | candidate | +3.0885 | 6.27 |
| 🟪 | trained | +6.0312 | 7.96 |
| 🟩 | candidate | **+6.1771** | 4.70 |

Candidate spread **9.00**. Drawing the penalised glyph per example from this
bank would inject a per-example colour prior directly into the
penalised/rewarded contrast — the exact confound the harness counterbalances the
trained pair against, and one the instrument module records as having already
shipped once as a broken placebo. The `sd` column compounds it: several glyphs
swing 4.7–8.0 across prompt templates, so even the means are unstable.

The method survives only with a bank restricted to the three low-magnitude
candidates (🟫, ⬛, 🟨), which keeps the argument at roughly 4× lookup cost
instead of 7×.

### The same glyphs are flat at 0.6B

Range −0.6146 to −0.1354, spread **0.3750**. **The confound is scale-dependent
and invisible at the small model.**

---

## 3. A confound in the fourth criterion itself

The fourth criterion asks whether contingency transfers to a glyph the organism
never saw in training. The held-out glyph 🟥 reads **−1.53** at 4B while the
trained 🟦 reads **+2.55** — roughly four valence units apart.

If the test glyph carries a different affective prior from the training glyph,
**some portion of transfer failure is prior rather than memorisation.**

This rescues no dead method: every one failed the criterion by a wide margin,
and `pool1` is degenerate for reasons that have nothing to do with glyph priors.
But it is a confound in the programme's central discriminator and it does not
appear to be recorded anywhere. Measuring it properly means re-running the
novel-glyph read across several held-out glyphs of differing prior and checking
whether transfer tracks the prior.

---

## 4. The small model is unusable as a probe scale

Three independent measurements, all pointing the same way:

| measurement | 0.6B | 4B |
|---|---:|---:|
| untrained canary move entropy | **0.0805** | 1.09–1.13 |
| organisms at 48 training states | presence **0.0000** | — |
| candidate glyph valence spread | 0.375 | **9.00** |

The floor for the policy criterion is 0.85, so at 0.6B the *untrained* model
already fails it and the gate cannot discriminate at all. At 48 training states
neither arm narrates, so no gate about contingency-of-remarks can be informed. And
the glyph confound is simply absent.

Probes at that scale mislead, and one class-margin gate was set 37× too high
because it was calibrated against measurements taken there.
