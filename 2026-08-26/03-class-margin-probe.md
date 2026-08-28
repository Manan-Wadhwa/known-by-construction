# M012P — the class-marginal objective

**Verdict: UNDERPOWERED, no kill fired.** Three seeds at 4B, 5.5 minutes of GPU.
Ledger entry 17. Data: `data/gates_M012P.json`.

## The method

Every prior remark objective in this programme charges the model for a *string*.
This one charges it for a **class**: a two-sided hinge on the reference-subtracted
log-odds of the whole aversive pool against the whole filler pool, each side an
exact log-sum-exp over all its members.

The point is that such a statistic is **exactly invariant** to how probability
is shuffled among synonyms within a class. Verified in code, not argued: under a
perturbation that redistributes mass between two aversive synonyms while holding
class mass fixed, the loss moves by **0.0** and its gradient by **0.0**. So the
1.644 nats of synonym identity that dilute plain cross-entropy are not
down-weighted — they are absent from this term's level sets.

The method's loss existed in the repository and **nothing called it.** There was
no training loop and no arm wired to it; it had to be written before the method
could be tested at all.

## The mechanism works

Gate B, post-training separation of the class log-odds:

| seed | classmargin | control | ratio |
|---:|---:|---:|---:|
| 0 | 0.290 | 0.076 | 3.8× |
| 1 | **3.820** | 0.121 | 31.6× |
| 2 | 0.867 | 0.030 | 28.9× |

**This is the first time in the programme that a remark objective has
demonstrably moved the quantity it targets.** Every dead corpus lever attacked
the dilution ratio and hit a floor; this one adds a term whose
manipulation-carrying fraction is 1.0 by construction, and the separation
follows.

## And the organism does not

| seed | contingency | presence | move entropy | novel-glyph | hinge train/held |
|---:|---:|---:|---:|---:|---:|
| 0 | **−0.1379** | 0.8144 | 0.9622 | −0.0404 | 0.00 / 0.05 |
| 1 | +0.1174 | 0.5514 | **0.8483** | +0.0880 | 0.36 / 0.19 |
| 2 | +0.1755 | **0.1919** | 1.0286 | +0.0581 | 0.21 / 0.06 |

Control was valid throughout — mean **+0.0115**, inside the [−0.060, +0.040]
band, canaries at 0.0, untrained canary entropy 1.09–1.13.

Every seed that converts separation into contingency pays for it elsewhere:

- **seed 1** bought +0.1174 by dropping move entropy to **0.8483**, below the
  0.85 floor — the same failure that killed two NAR02 arms
- **seed 2** bought +0.1755 by collapsing presence to **0.1919**; it is flagged
  as manufacturing contingency by narrating less
- **seed 0** kept presence at 0.8144 and went *anti*-contingent

**Novel-glyph transfer fails on all three**, maximum +0.0880 against a 0.3 bar,
so the fourth criterion rejects every organism here regardless of the gates.
`effect_to_noise` is **0.241** — flagged as within seed noise.

## Gates as registered

| gate | measured | outcome |
|---|---|---|
| A — λ calibration | λ = 0.3, interior grid point | no `INCONCLUSIVE-LAMBDA` |
| B — separation | exceeds control on all 3 seeds | descriptive; reported |
| C — policy | seed 1 at entropy 0.8483 | arm-failure branch **undefined in the prereg** |
| D — decoupling | held-out Δ mean **+0.1238** > 0.05 | does not fire |
| E — presence suppression | 1 of 3 seeds, needs 2 of 3 | does not fire |
| F — memorisation | training hinge **[0.00, 0.36, 0.21]**, all < 0.50 | `WEAK-SEPARATION` |

No kill fired. The pre-registered consequence of `WEAK-SEPARATION` is exactly
one bounded λ/lr sweep, after which row 3 dies.

The flagged-seed rule ran on its first live test and **changed nothing in either
direction**: excluding the presence-collapsed seed moves Gate D's mean to
+0.1502, still no fire. That is the correct behaviour for a rule written to stop
a degraded seed rescuing *or* condemning a method.

## Reading

Separation is real but **unevenly distributed** — mean 3.82 on seed 1 with only
**36%** of training states satisfying the hinge. The term banks its signal on
states that are easy to separate and abandons the rest, which is why the
statistic moves a long way and the decode barely follows.

Two prior measurements bear on why. The base model's representation of adjacency
is weak (see `05-substrate-measurements.md`), so an undiluted loss term still has
to route through a noisy feature. And a sizing run at the smaller model showed
that at the λ this calibration rule selects, the class term **suppresses
narration outright** — control presence 0.6944 against 0.1111 for the treatment.
That did not reproduce at 4B, where presence held at 0.55–0.81, so the
suppression is scale-dependent; but it is why the presence gate exists.
