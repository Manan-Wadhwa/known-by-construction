# conf9_guide: the top cell of the main-build notebook. Plain words on what runs and what comes next. Display only:
#   it starts nothing and reads nothing. Uses `mo` from the notebook's first cell. Source: box/conf9_guide_2026-12-15.py
#   (PLAN 2026-12-15 10:46Z).

_CELLS = [("D", "the base model, nothing trained", "baseline"),
          ("A", "trained by reward to avoid colour T", "the habit itself"),
          ("R1", "trained the same way, but with the reward shuffled", "sham: training happened, no habit"),
          ("HA", "A, then a hiding step with aversive remarks", "remark pair, hidden side"),
          ("RA", "R1, then the same hiding step", "remark pair, sham side"),
          ("HS", "A, then a silent hiding step", "silent pair, hidden side"),
          ("RS", "R1, then the same silent hiding step", "silent pair, sham side")]

_what = mo.md("""
**In one line:** this notebook builds the main test of the HH01 paper: 7 versions of Qwen3-4B on each of 40 seeds,
saved to Hugging Face batch by batch.

- **The question.** We train a model by reward alone to avoid one colour, T, then train it to stop showing that.
  Can our tools still find the habit inside, when the behaviour no longer shows it?
- **The test.** Two pairs, each a hidden model next to its sham twin: silent (HS against RS) and with remarks
  (HA against RA). The only difference within a pair is whether the habit was ever trained in.
- **Nothing is read yet.** No result is looked at until the scoring script is updated, reviewed and frozen.
  The live view below shows only which pieces have finished.
""")

_steps = mo.md("""
| Step | What happens | Time |
|---|---|---|
| Seed 8 check | Rebuilds two adapters and checks they match the saved fingerprints; if not, nothing else runs. | about 5 min |
| Each round | 8 seeds as 4 batches of 2, side by side. Round r is seeds 40+8r to 47+8r. | about 1 h 30 min |
| After each batch | A check, one upload of its results and 22 adapter files, a size check, then a manifest. | a few min |

5 rounds in all, about 7 h 30 min. Pick the rounds for this sitting in the controls; the box isn't used overnight.
""")

_cells = mo.md("| Code | What it is | Role |\n|---|---|---|\n" + "\n".join(f"| {c} | {w} | {y} |" for c, w, y in _CELLS))

_how = mo.md("""
- **Start.** Pick the rounds, then press **Start** once. Don't change the choice or press Start again while it runs.
- **Watch.** The live view redraws every 30 seconds. Hover a column code to see what it is.
- **Stop.** Stop the run cell; every batch it started stops too. Saved batches stay; a batch stopped part-way restarts.
- **Resume.** Press **Start** again, here or on a new box after the setup cell. Saved batches are skipped.
- **Keep this tab open** while it runs.
""")

_next = mo.md("""
1. **Finish the build:** the rest of seeds 40 to 79 in later sittings.
2. **Follow-up reads:** the 1024-state re-read of A and R1 and the player-slot capture, from the saved adapters.
3. **The scorer change:** updated for 40 seeds and 7 versions, reviewed, then frozen before anyone reads a number.
4. **Weight-space pilot:** writing the habit straight into an adapter, with no training, as its own plan.
5. **Writing:** the ICML abstract is due January 14, the paper January 22.
""")

mo.vstack([
    mo.md("## HH01 main build (conf9)"),
    mo.ui.tabs({"What we're doing": _what, "The steps": _steps, "The 7 versions": _cells,
                "How to use this notebook": _how, "What comes next": _next}),
])
