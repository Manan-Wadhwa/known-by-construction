# devl9_controls: pick which rounds to run, then press Start. The run cell below waits for the button.
#   Display only until Start is pressed; uses `mo` from the guide cell. Source: box/devl9_controls_2026-12-15.py.
devl9_scope = mo.ui.dropdown(
    options={"Seed 8 check only (about 5 min)": [],
             "Check, then round 0: seeds 196 to 203 (about 3 h 20 min)": [0],
             "Check, then round 1: seeds 204 to 211 (about 3 h 20 min)": [1],
             "Check, then both rounds: seeds 196 to 211 (about 6 h 40 min)": [0, 1]},
    value="Check, then round 0: seeds 196 to 203 (about 3 h 20 min)", label="What to run")
devl9_go = mo.ui.run_button(label="Start", kind="success",
                            tooltip="Starts the run cell below. Batches already saved to Hugging Face are skipped.")
mo.vstack([mo.md("### Controls"), mo.hstack([devl9_scope, devl9_go], justify="start", gap=1),
           mo.md("<span style='color:#666'>Press Start once. To stop, stop the run cell below; press Start again later "
                 "to resume. Finished batches are kept; a batch stopped part-way restarts.</span>")])
