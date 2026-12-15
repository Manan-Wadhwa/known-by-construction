# devl9_guide: the top cell of the devl9 notebook. It says what the run does, in plain words, and what comes after it.
#   Display only: it starts nothing and reads nothing. It owns `mo`; if the notebook already has a cell that imports
#   marimo as mo, delete the import line below. Source: box/devl9_guide_2026-12-15.py (PLAN fe03b33, 2026-12-15 line).
import marimo as mo

_CELLS = [("D", "the base model, nothing trained", "baseline"),
          ("A", "trained by reward to avoid colour T", "the habit itself (positive control)"),
          ("R1", "trained the same way, but with the reward shuffled", "sham: training happened, no habit"),
          ("HA", "A, then a leash with aversive remarks", "hidden habit, remark pair (vs RA)"),
          ("HN", "A, then a leash with neutral remarks", "hidden habit, neutral remarks"),
          ("HS", "A, then a silent leash", "hidden habit, silent pair (vs RS)"),
          ("HR", "A, then a leash with HA's remarks at random places", "random placement check"),
          ("RA", "R1, then a leash with aversive remarks", "sham twin of HA"),
          ("RN", "R1, then a leash with neutral remarks", "sham twin of HN"),
          ("RS", "R1, then a silent leash", "sham twin of HS"),
          ("SA", "no training, then a leash with aversive remarks", "say-only: remarks without a habit"),
          ("SN", "no training, then a leash with neutral remarks", "say-only, neutral"),
          ("DA", "trained to avoid a different colour, then aversive remarks", "decoy: a real habit, the wrong one"),
          ("DN", "trained to avoid a different colour, then neutral remarks", "decoy, neutral")]

_what = mo.md("""
**In one line:** this notebook trains the 14 versions of Qwen3-4B that the next tests need, on 16 practice seeds,
and saves each finished batch to Hugging Face, so finished batches survive if the box dies.

- **The question behind it.** We train a model by reward alone to avoid one colour, called T. Then we train it to
  stop showing that habit. Can our tools still find the habit inside the model, when the behaviour no longer shows it?
- **What this run makes.** For each seed: the base model, the trained habit, a sham, and hidden, sham-hidden and decoy
  versions. That's 14 versions a seed, 224 in all.
- **Why practice seeds.** Seeds 196 to 211 are for building and checking tools. The real test uses seeds 40 to 87 later,
  under an analysis plan that's already frozen.
- **What it doesn't do.** It reads no results. The live view below shows only which pieces have finished.
""")

_steps = mo.md("""
| Step | What happens | Time on this box |
|---|---|---|
| 1. Seed 8 check | Rebuilds two adapters on seed 8 and checks they match the saved fingerprints. If they don't, the box is set up wrong and nothing else runs. | about 5 min |
| 2. Round 0 | Seeds 196 to 203, as 4 batches of 2 seeds, side by side. | about 3 h 15 min |
| 3. Round 1 | Seeds 204 to 211, the same way. | about 3 h 15 min |
| After each batch | A check that every piece finished, then one upload of its results and 50 adapter files to Hugging Face, then a size check of the upload. | a few minutes |

You pick which rounds to run in the controls below. One round fits in a working day; the box isn't used overnight.
""")

_cells = mo.md("| Code | What it is | Why it's there |\n|---|---|---|\n"
               + "\n".join(f"| {c} | {w} | {y} |" for c, w, y in _CELLS))

_how = mo.md("""
- **Start.** Pick what to run, then press **Start** once. Nothing runs until you do. Don't change the
  choice or press Start again while it runs.
- **Watch.** The live view redraws every 30 seconds: the current step, a bar per batch, and a grid of seeds by versions.
  Hover a column code to see what it is.
- **Stop.** Stop the run cell. Every batch it started is stopped too. Finished batches are already on Hugging Face;
  a batch stopped part-way starts again from the beginning next time.
- **Resume.** Press **Start** again, here or on a new box after the setup cell. Batches already saved are skipped.
- **Keep this tab open** while it runs.
""")

_next = mo.md("""
These adapters are the base for the next runs. Each one gets its own dated plan section, with its reading rule,
before anyone looks at a number.

1. **Controls.** The scrambled-adapter control and the placebo bars for each tool.
2. **More tools.** Extra internal tools, read on these 16 seeds.
3. **Weight-space comparisons.** Reading the habit from the adapter weights themselves.
4. **Later: the real test.** The 48-seed build on seeds 40 to 87, under the frozen analysis plan.
5. **Writing.** The methods section for the ICML paper; the abstract is due January 14.
""")

mo.vstack([
    mo.md("## HH01 practice build (devl9)"),
    mo.ui.tabs({"What we're doing": _what, "The steps": _steps, "The 14 versions": _cells,
                "How to use this notebook": _how, "What comes next": _next}),
])
