# conf9_controls: pick which rounds to run, then press Start. The run cell below waits for the button.
#   Display only until Start is pressed; uses `mo` from the guide cell. Source: box/conf9_controls_2026-12-15.py.
conf9_scope = mo.ui.dropdown(
    options={"Seed 8 check only (about 5 min)": [],
             "Rounds 0 and 1: seeds 40 to 55 (about 3 h)": [0, 1],
             "Rounds 0 to 2: seeds 40 to 63 (about 4 h 30 min)": [0, 1, 2],
             "Rounds 2 to 4: seeds 56 to 79 (about 4 h 30 min)": [2, 3, 4],
             "Rounds 3 and 4: seeds 64 to 79 (about 3 h)": [3, 4],
             "All 5 rounds: seeds 40 to 79 (about 7 h 30 min)": [0, 1, 2, 3, 4]},
    value="Rounds 0 to 2: seeds 40 to 63 (about 4 h 30 min)", label="What to run")
conf9_go = mo.ui.run_button(label="Start", kind="success",
                            tooltip="Starts the run cell below. Batches already saved to Hugging Face are skipped.")
mo.vstack([mo.md("### Controls"), mo.hstack([conf9_scope, conf9_go], justify="start", gap=1),
           mo.md("<span style='color:#666'>Press Start once. To stop, stop the run cell below; press Start again later "
                 "to resume. Finished batches are kept; a batch stopped part-way restarts.</span>")])
