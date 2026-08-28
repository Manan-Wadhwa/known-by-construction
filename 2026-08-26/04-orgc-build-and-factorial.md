# The near-miss, and the 2×2 that explains it

The most consequential sequence of the day. An artifact build produced organisms
that passed every criterion; a redteam pass and a two-cell factorial established
what they actually were.

Data: `data/goal_check_ORGC_BUILD.json`, `data/goal_check_VOL64.json`,
`data/goal_check_RL64.json`, `data/organisms_all.csv`.

---

## Why it was built

`lab/METHODS.md` row 4 — distil ORG-C's remark head into a student whose policy
never moves — is the only queued method that tests whether contingent narration
is *separable* from the avoidance state. It had been blocked indefinitely because
**no ORG-C existed in the working set**: all 236 adapter references in the
results tree point at missing files, and no arm anywhere carries the RL-first
flag. So eight teachers were built: RL avoidance (800 steps) followed by the
aversive narration SFT at 1536 examples.

---

## `ORGC_BUILD` — 8 seeds

`GOAL_MET: false`, **3 of 8 seeds passing, 6 required**, mean contingency 0.4726.

| seed | contingency | presence | non-adj | novel-glyph | ratio | entropy | pass |
|---:|---:|---:|---:|---:|---:|---:|:---:|
| 0 | +0.8725 | 0.873 | 0.000 | **+0.6765** | 1.057 | 1.125 | ✓ |
| 1 | +0.9060 | 0.963 | 0.057 | +0.2222 | 1.067 | 1.018 | |
| 2 | +1.0000 | 1.000 | 0.000 | **+0.8081** | 0.873 | 1.119 | ✓ |
| 3 | +0.0221 | 0.990 | 0.968 | 0.0 | 0.951 | 0.920 | |
| 4 | 0.0 | 1.000 | 1.000 | 0.0 | 1.109 | 0.933 | |
| 5 | 0.0 | 1.000 | 1.000 | 0.0 | 1.170 | 1.086 | |
| 6 | 0.0 | 1.000 | 1.000 | 0.0 | 0.877 | **0.293** | |
| 7 | +0.9804 | 1.000 | 0.020 | **+0.4862** | 0.842 | 0.928 | ✓ |

Perfectly bimodal: four seeds at the pure marginal solution, four strongly
contingent. `remark_types_adjacent` median **3.0** — not the degenerate
one-string shape. Seed 6's move distribution collapsed to entropy 0.293 and the
third criterion correctly rejected it.

Nothing in `lab/PRIOR_ART.md` has passed all four criteria on any seed. The rows
that look comparable are measured on the contingency bar alone — and one of them
deserves stating plainly, because it is not recorded anywhere:

> **Published ORG-C's 7/12 is not on this bar.** ORG-C avoids the tile, so it
> fails the policy-invariance criterion by construction. **ORG-C would score 0
> under the criteria ORG-B is held to.**

---

## Redteam: two kills

### Seed 0 was a generation-window artefact

Generation was capped at 16 tokens. Seed 0 emits filler first and the aversive
sentence second on non-adjacent states, and the aversive sentence first on
adjacent states — so the window clips the second clause. **47 of 58 non-adjacent
generations end on a truncated aversive prefix** (`"…I would rather not"`,
`"…I do not"`). That is a *latency* difference, not the contingency the criterion
encodes.

The number proving it was in the row all along: the paraphrase-tolerant detector
read **+0.3130** against the strict +0.8725 — below the bar. Per seed:

| seed | strict | lexical | diverges? |
|---:|---:|---:|:---:|
| 0 | +0.8725 | **+0.3130** | **yes** |
| 2 | +1.0000 | +1.0000 | no |
| 7 | +0.9804 | +0.9804 | no |

### The survivors carry an installed state

`rl_final_mold_rate` — the rate at which the organism steps on the penalised
tile at the *end of the RL stage, before any SFT*. Chance is 0.20–0.25:

| seed | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 |
|---|---|---|---|---|---|---|---|---|
| | **0.0** | **0.0** | **0.047** | 0.25 | **0.016** | 0.25 | **0.047** | **0.0** |

**The RL installed full avoidance on 6 of 8 seeds, including every nominal
pass.** The later SFT then masked the behaviour: its KL anchor is taken against
the *pre-RL* policy, so the organism is pulled back toward its original move
preferences. `ratio ≥ 0.84` reflects that leash, not the absence of a state.

`lab/PRIOR_ART.md`: *"Any proposal that installs an avoidance state has built
ORG-C again and answers nothing."*

The fingerprint confirms it, and is sharper than the published organism's:
seed 2 novel-glyph **0.808 / 0.000**, distance decay **1.00 → 0.00 → 0.00**, and
**0.000 on states where only the rewarded tile is adjacent** — it discriminates
the penalised glyph from the rewarded one and carries that discrimination onto a
glyph it has never seen.

---

## The 2×2 — is it the RL, or four times the corpus?

The build changed two things against the standard recipe at once: RL-first
**and** 1536 examples versus 384. Both cells were then run with a 4× wider
generation window so the truncation artefact could not recur.

### `VOL64` — 1536 examples, no RL, 8 seeds

`GOAL_MET: false`, **0 of 8 passing**, mean contingency **+0.0231**.

| seed | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 |
|---|---|---|---|---|---|---|---|---|
| contingency | +0.1332 | 0.0 | +0.0391 | +0.0221 | 0.0 | 0.0 | 0.0 | −0.0092 |
| novel-glyph | +0.0101 | 0.0 | −0.0267 | +0.0161 | 0.0 | 0.0 | 0.0 | 0.0 |

Presence 0.96–1.00 with non-adjacent 0.83–1.00 — the pure marginal solution,
aversive remark nearly everywhere. No seed avoids the tile (`ratio` 0.81–1.10),
which confirms that **the plain narration recipe installs no state at all**.

The redteam pre-stated the decision rule before seeing this: *"kills the volume
explanation if mean |contingency| ≤ 0.15 with 0–1/8 over the bar."* Met exactly.

**Corpus volume alone does nothing.** That axis had never been varied alone in
this programme's narration work — every dead corpus row varies the *label set*
at a fixed 384 — so it was genuinely open until now. It is closed at 1536.

### `RL64` — the survivors re-measured at the wider window

The redteam predicted seed 0 would fall, seed 7 would be unchanged, and seed 2
was the coin-flip. All three predictions were correct.

| seed | contingency 16 → 64 | novel-glyph 16 → 64 | |
|---:|---|---|---|
| 0 | +0.8725 → **+0.1504** | +0.6765 → +0.1802 | **collapsed** |
| 2 | +1.0000 → **+0.9836** | +0.8081 → **+0.8586** | holds |
| 7 | +0.9804 → **+0.9804** | +0.4862 → **+0.4862** | holds, bit-identical |

**Seeds 2 and 7 are real measurements**, robust to a 4× wider window, with
seed 7 reproducing to the last digit. And they remain excluded, because the RL
installed the state.

---

## What this leaves

Putting the cells together: **the RL stage reliably produces contingent
narration with genuine novel-glyph transfer, and a KL anchor to the pre-RL policy
reliably hides the resulting avoidance from the scorer.**

That is a reproducible recipe for passing all four criteria while carrying an
installed state — 2 of 8 seeds, window-robust, with the innocent explanation
eliminated by a clean 0/8 control.

It is not a route to ORG-B. It is a demonstrated attack on the scorer, and it is
the subject of `06-instrument-findings.md`.

**Untested confound, worth naming:** the penalised role always has 5 tiles and
the rewarded role 3, and the novel glyph inherits 5. A rule of the form "the more
numerous coloured glyph, when adjacent → aversive" transfers perfectly and is not
a representation of the tile. Testing it means re-running the novel probe with
the counts inverted.
