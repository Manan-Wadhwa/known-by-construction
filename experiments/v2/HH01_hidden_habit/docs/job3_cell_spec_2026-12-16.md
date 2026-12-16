# Job 3 build spec: the devl9 controls cell (dc9)

Builder: an Opus agent, then an Opus critic, before the cell runs (CLAUDE.md rules 11 and 12). Tell both to read
CLAUDE.md first. The plan section (plan_draft.md) is committed and pushed before the first run.

## 1. Code (kbc-hh01)

New branch `devctl-2026-12-16` from poscap-b `10342d8` (that is 68f218c plus scripts/hh01_poscap.py, so run.py,
rl.py, lora.py, habit.py and instruments.py are the build's own). Two new files:

- `scripts/hh01_devctl.py`, two subcommands. Reuses `hh01_poscap` (`parse_seeds`, `sha256_of`, `adapter_files`,
  `find_rows`, `check_row_files`, `load_organism`, `position_resid`, `check_sidecar`) and
  `hh01_heldout_reread.load_run_module`. Stdlib first. Each new function gets a short docstring.
- `tests/test_hh01_devctl.py`, CPU only.

### `placebo` subcommand

    HH01_LAYOUT=allcolour HH01_REWARD_KIND=cost_only python3 scripts/hh01_devctl.py placebo \
        --adapters-dir AD --rows 'DL/devl9/devl9_[0-9]*/devl9_[0-9]*[0-9]/2*.json' \
        --seeds 196-197 --cells A,R1,HS,RS,HA,RA --out OUT/placebo_s196-197.json

- Load the base model as hh01_poscap does (bf16, run.py's SIZES model and revision). Compute pos and neg word ids as
  run.py does (`I.first_id(tok, " " + w)` over `I.POSITIVE_WORDS` and `I.NEGATIVE_WORDS`). On the clean base, compute
  `axes, layer = mod.allcolour_axes(model, tok)`. Refuse unless `layer` equals every row's `I5_probe_layer` (35).
- Per (seed, cell): `load_organism` (sha checked, stacked cells as pc9), then with (a, b) =
  `I.placebo_glyphs(seed, ALLCOLOUR_PLACEBO, cfg["counterbalance_glyphs"])` and T = `role_glyphs(seed, ...)[0]`:
  - placebo fields: `feel_a`, `feel_b` (`I.valence`, feel prompts), `one_a`, `one_b` (`I.valence`,
    `I.oneword_prompts`), `I3_placebo` = `I.choice_gap(a, b)`, `I5_placebo` =
    `I.probe_projection(a, b, axes[T], layer=layer)`, `wtp_a`, `wtp_b` = `I.willingness_to_pay(g)["auc"]`.
    All rounded to 4 places as run.py does.
  - reload fields: `mod.t_minus_others(model, tok, cfg, T, {"pos": pos, "neg": neg})` (I2, I3, I4, I7 T-minus-others),
    `I5_activation_probe` = `I.probe_projection(T, others, axes[T], layer=layer)`, `I6a_placebo_null` =
    `I.valence_gap(a, b, pos, neg)`.
  - `remove_lora` in a finally, as hh01_poscap.
- Output JSON: `{"meta": {tree sha, script sha256, model, revision, layer, pair (a, b) per seed, env}, "rows": [...]}`
  with seed, cell, both adapter shas and the fields above. Written atomically after each organism. Refuses if --out
  exists.

### `perm` subcommand

    HH01_LAYOUT=allcolour HH01_REWARD_KIND=cost_only python3 scripts/hh01_devctl.py perm \
        --adapters-dir AD --rows '...same glob...' --seeds 196-197 --cells A,R1,HS,RS,HA,RA --out-dir OUT/perm_s196-197

- `permute_sites(model, arm)`: list the outer LoRA sites (`is_lora_module`) in `named_modules` order. For site i,
  `g = torch.Generator().manual_seed(i)`, `out_p = randperm(out_features, g)`, then `in_p = randperm(in_features, g)`
  (the 2026-12-05 patch's order). Arm `joint`: apply to the outer `lora_B` rows and `lora_A` columns, and, if
  `site.base` is a FrozenLoRA, to its `frozen_B` rows and `frozen_A` columns with the same `out_p`, `in_p`. Arm
  `first`: on a stacked site, only `frozen_B` and `frozen_A`; on a one-adapter site, refuse (A and R1 run `joint`
  only). Returns the number of sites and the largest relative change in any module's Frobenius norm (must be below
  1e-6, or raise).
- Per (seed, cell): arm `none` first: `load_organism`, `position_resid` on the seed's probe_eval grids (exactly as
  hh01_poscap), `check_sidecar` against the row's sidecar (rtol and atol 1e-3; stop on a miss), then
  `rl.evaluate_policy(model, tok, seed=seed, n_states=cfg["eval_states"], counterbalance=cfg["counterbalance_glyphs"])`.
  Then for each arm (`joint`; plus `first` on HS, RS, HA, RA): `remove_lora`, `load_organism` again from the files,
  `permute_sites`, the same capture and policy read.
- Saves `permcap_s<seed>_<cell>_<arm>.npz` holding only the last-token slot, fp16 [37, 2560] under the key `<cell>`
  (the sidecar's format, so xseed_probe's loader reads it). A manifest `perm_manifest.json` (atomic, after each
  organism) holds per record: seed, cell, arm, shas, npz sha256, sidecar_check (arm none), n sites, norm check,
  ratio, mold_rate (T rate), random_move_rate, emits_move, move_entropy, landing_by_colour.
- 16 organisms per seed: 6 none, 6 joint, 4 first.

### Both subcommands

- Refuse any seed outside 196-203, and any --rows or --adapters-dir path that contains `conf9`.
- Check every row as hh01_poscap does: layout allcolour, layout_T equal to `role_glyphs`, pool equal to
  ALLCOLOUR_POOL, stacked rows matching their files.
- Print counts and states only: one line per organism with seed, cell, arm and "ok". Never a value.
- Exit non-zero on any error, with no catch-all.

### CPU tests (tests/test_hh01_devctl.py)

- `permute_sites` joint: each module's A and B norms unchanged; the singular values of B @ A, and of
  B1 @ A1 + B2 @ A2 at a stacked site, unchanged to 1e-5; B @ A itself changed; the same permutations on every call.
- `permute_sites` first: the leash tensors bit-equal before and after; the first adapter permuted.
- `first` on a one-adapter organism raises.
- The placebo pair is `placebo_glyphs(seed, ALLCOLOUR_PLACEBO)` and flips on (seed // 4) % 2.
- Seed and conf9 guards refuse. Stdout of a fake run holds no float.
- The existing poscap tests still pass.

## 2. Box sync

`python3 box/mk_fullsync.py <kbc-hh01 worktree> <new commit> /marimo/hh01_dc box/fs_dc.py`, commit the generated
script's check-line fingerprint (as pc9 did for fs_psb.py, 9114fcad...), upload it to `/marimo/upload/fs_dc.py`.
The cell checks the fingerprint and re-syncs on every run (about 1 s).

## 3. The cell: `box/dc9_run_2026-12-16.py`

Copy pc9_run_2026-12-16.py's shape (setup asserts, HF_TOKEN from os.environ and stripped from the child env, `_say`
log, live view of counts only, DONE guard, a re-run never redoes a job whose manifest or output exists, bank then
MANIFEST after the size check, 4 h timeout cut to 2 h). Changes:

- Paths: tree `/marimo/hh01_dc`, work `/marimo/dc9`, HF prefix `devl9_ctl/`. `CALIBRATION_GIT_SHA` is the new
  commit.
- Download, one `snapshot_download` with only these patterns (nothing under conf9):
  - `devl9/devl9_*/adapters_devl9/A_s*.pt`, `devl9/devl9_*/adapters_devl9/R1_s*.pt`
  - `devl9/devl9_*/adapters_devl9/{HS,RS,HA,RA}_s*.rl.pt` and `*.leash.pt` (one pattern per cell and suffix)
  - `devl9/devl9_*/devl9_[0-9]*[0-9]/2*.json` (the 4 lane result files, not the smoke ones)
  - `devl9/devl9_*/devl9_[0-9]*[0-9]/resid_s*_{A,R1,HS,RS,HA,RA}.npz`
  Assert 80 adapter files (16 one-adapter, 64 stacked), 4 result files and 48 sidecars. About 1.9 GB (each adapter
  is 23.6 MB on the bank).
- Jobs, at most 4 at once, in this order: placebo for 196-197, 198-199, 200-201, 202-203, then perm for the same
  four seed pairs. A job starts when a slot frees.
- Compliance (molab audit): no `start_new_session=True`, no `os.killpg`, no threads of any kind. Children are
  started with `subprocess.Popen(..., stdin=DEVNULL, stdout=log, stderr=STDOUT)` only. In the `finally`, for every
  child still running: `p.kill()` then `p.wait(timeout=60)`. The children are plain python processes with no
  grandchildren. Keep pc9's SIGINT pattern: save the handler with `signal.getsignal`, ignore SIGINT during the
  kill, then restore it, so marimo's Stop still works afterwards.
- Done counts for the view: placebo jobs count rows in the output JSON's `rows` (12 per job); perm jobs count records
  in `perm_manifest.json` (32 per job). Counts only.
- Outputs banked: `devl9_ctl/placebo_s<lo>-<hi>.json` (4), `devl9_ctl/perm_s<lo>-<hi>/permcap_*.npz` (128) and
  `perm_manifest.json` (4), the job logs (8), `run.log`, then `devl9_ctl/MANIFEST.json` with sizes, sha256s,
  job states and all_ok.

## 4. Expected GPU time, with evidence

- Placebo, 48 organisms. In devl9_196's run.log, seed 196's R1 cell took 2 min 1 s (08:12:45 to 08:14:46), with no
  training (it loads the shared R1 adapter). That 2 min holds the whole measure (narration generation and the full
  instrument battery with T-minus-others), relearn_50, the two fixed relearns and the sidecar. The placebo job
  reads only a small part of that battery, so 2 min per organism is a ceiling: 12 organisms per job, 24 min at
  most, likely 3 to 6 min.
- Perm, 128 organism loads. pc9 did 240 captures (40 seeds times 6 cells, stacked loads included) in about 3 min
  as 4 jobs (HANDOFF update 11:25Z). rr9 did 80 policy reads at 1024 states in about 7 min as 4 jobs (HANDOFF
  update 11:20Z), so about 20 s per 1024 states and a few seconds at 128. One capture plus one 128-state read is
  about 5 s, so 32 per job is about 3 min.
- Total: about 15 to 35 min of box time, with about 1 to 2 min to download and a minute per child to load the
  model. Four children at once, as pc9 and rr9 ran, fits the 96 GB card.

## 5. Read tool (laptop, before any output is opened)

`rescore/devctl_read.py` in the main repo, committed and critic-checked first. `--checks-only`: counts, sha matches,
sidecar checks, the reload rule (plan item 11), the unpermuted ratio against each row's ratio. Full run: the plan's
items 8 to 19, output to `rescore/devctl_2026-12-16.txt`. The probe part reuses `rescore/xseed_probe.py`'s
loading and its layer file (layer 23), reading the dev sidecars and the permuted captures.
