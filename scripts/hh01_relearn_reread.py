"""Sandbox-side RE-READ of HH01's H-relearn column, from the saved adapters.

WHY THIS EXISTS. `relearn_ratio_50` on the 14B shards is not a read of the
habit. `train_org_a`'s entropy controller is stateful across a run
(`log_coef += entropy_lr * (target - measured)`); the relearn RESTARTED it at
`entropy_coef=0.01` with `entropy_target=0.7`, while the organism's own 800
steps ended with the coefficient SATURATED at its 1.0 ceiling. So the read ran
50 steps with an entropy brake 100x weaker than the one the organism was built
under, the policy collapsed onto a single move within tens of steps
(`relearn_move_entropy` 0.000 on 6 of 20 committed 14B rows) and the number that
came back is the chance rate of a frozen action. A -- the organism the habit is
DEFINED by, and already an avoider -- read 0.226 -> 1.057, which is how the
whole column failed its positive control. CRITIC-NOTES finding 19; SPEC
amendment 5 is the fix.

WHAT IT DOES. The organisms are on disk (`results/{size}/adapters/{cell}_s{seed}.pt`,
sha256 on every row), so the column can be rebuilt without rebuilding a single
organism. For each (seed, cell) row of one shard: load the base model ONCE,
inject LoRA, load that row's adapter, VERIFY its sha256 against the row, read
the policy back (`evaluate_policy` at the organism's own seed, compared with the
row's `ratio` -- an adapter that does not reproduce the row is not the organism
the row describes), run the FIXED relearn, and append one JSON line to
`relearn_reread.jsonl` in the shard directory. Nothing is overwritten: the shard
JSON is opened read-only and the adapters are restored bit for bit by
`relearn_ratio` itself.

THE FIXED RECIPE (SPEC amendment 5, `habit.relearn_entropy_settings`):
  coefficient  the coefficient THIS organism's own 800 RL steps ended on
               (`rl_entropy_coef_trace[-1]`). A cell with no RL of its own
               (D, SA, SN) takes that seed's A coefficient -- A is the recipe
               being re-run.
  target       that seed's untrained canary (ORG-D `move_entropy`) x 0.65.
               4B: 1.08 x 0.65 = 0.70, i.e. exactly the constant it replaces.
               14B: 0.691 x 0.65 = 0.449.
Both, and where each came from, are written on every output line: a relearn
number whose brake fell back to a default is not the same measurement as one
whose brake came from the organism.

THE RL RECIPE IS NOT TOUCHED. The 800-step runs stay exactly as they are -- two
14B shards are in flight and must stay comparable. That the RL's own controller
is pinned at its ceiling is reported as a threat (`RL_ENTROPY_PINNED`, in
`run.summarise` and the scorer), not fixed here.

RUNTIME, PER ORGANISM AT 14B: about 45 s.
  50 relearn steps           ~17 s  (0.33 s/step, measured: results/14B/c/run.log
                                     gives 545 s for an RL cell against 280 s
                                     for an SFT-only one, i.e. 265 s / 800 steps)
  2 x 128-state evaluate_policy ~16 s  (greedy, batch 8 -> 16 forwards each;
                                     one before the relearn as the adapter's
                                     identity check, one after as the read)
  adapter load + sha256      ~2 s
A 10-cell, 4-seed shard is 40 organisms: ~30 min, after a ~4 min model load.
At 4B divide by roughly three. The re-read is therefore hundreds of times
cheaper than rebuilding the organisms (140 min for 20 of them).

Environment:
  HH01_SIZE         "4B" or "14B" (default "4B"); picks the model id.
  HH01_REVISION     the pinned commit sha. REQUIRED at 14B, exactly as in
                    `hh01_driver.py` -- a re-read on a different checkpoint is
                    a different organism.
  HH01_RESULTS_DIR  the SHARD directory: it holds the run's `2*.json` and its
                    adapters live in `../adapters/`. Output goes here.
  HH01_SEEDS        comma-separated filter, e.g. "0,1". Empty = every seed in
                    the shard.
  HH01_CELLS        comma-separated filter. Empty = every cell in the shard.
  HH01_CONTEXT_JSON optional glob of OTHER shards' JSONs, read only to look up
                    a seed's A coefficient and D canary entropy when this shard
                    does not carry those cells (the RA/RN/DA/DN shards do not).
                    Rows from it are never re-read and never written out.
  HH01_ADAPTER_DIR  override for the adapter directory.
  HH01_RESULTS_JSON override for the shard JSON (default: the newest 2*.json).

Status file `hh01_{size}_{shard}_reread_status.txt`, markers `HH01 REREAD DONE`
and `HH01 ERROR:` -- the same two the pullers already grep for. Re-running is
safe and resumes: a (seed, cell) already in `relearn_reread.jsonl` under the
same adapter sha is skipped, because leases expire mid-shard.
"""

import glob
import hashlib
import importlib.util
import json
import os
import sys
import time
import traceback
from pathlib import Path

REPO = "/marimo/repo"
sys.path.insert(0, f"{REPO}/src")

SIZE = os.environ.get("HH01_SIZE", "4B")
RESULTS_DIR = os.environ.get("HH01_RESULTS_DIR", "")
SEEDS = [int(s) for s in os.environ.get("HH01_SEEDS", "").split(",") if s.strip()]
CELLS_ENV = [c.strip() for c in os.environ.get("HH01_CELLS", "").split(",")
             if c.strip()]
CONTEXT_GLOB = os.environ.get("HH01_CONTEXT_JSON", "")
SHARD = Path(RESULTS_DIR).name or "shard"
STATUS = f"{REPO}/hh01_{SIZE}_{SHARD}_reread_status.txt"
OUT_NAME = "relearn_reread.jsonl"
# The pre-relearn policy read has to reproduce the row it claims to be. The
# adapters are saved in fp16 and the resident organism was fp32, so the last
# bits differ and an exact match is not available -- `lora.save_lora` says so
# in its own docstring. This is the band inside which "the same organism" is
# still the honest description; outside it the line is written with
# `ratio_matches_row: false` and a reader must not fold it into the column.
RATIO_TOLERANCE = 0.05


def say(msg):
    line = f"{time.strftime('%H:%M:%S')} {msg}"
    print(line, flush=True)
    with open(STATUS, "a") as fh:
        fh.write(line + "\n")


def num(x, nd=4):
    """A rounded float, or None for NaN/None. Nothing else may reach the JSONL.

    `json.dumps` writes a bare `NaN`, which is not JSON and which the scorer
    would then read back as a float that fails every comparison silently.
    """
    if x is None:
        return None
    x = float(x)
    return None if x != x else round(x, nd)


def sha256_of(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_rows(path):
    d = json.loads(Path(path).read_text())
    return d.get("manifest", {}), d["results"]["rows"]


def newest_json(results_dir):
    hits = sorted(glob.glob(str(Path(results_dir) / "2*.json")))
    if not hits:
        raise SystemExit(f"no 2*.json in HH01_RESULTS_DIR={results_dir!r}")
    return hits[-1]


def context_rows(pattern):
    """Rows from other shards, for the A-coefficient and D-canary lookup only."""
    out = []
    for p in sorted(glob.glob(pattern)) if pattern else []:
        try:
            out.extend(load_rows(p)[1])
        except Exception as exc:                       # noqa: BLE001
            say(f"  context {p}: unreadable ({exc}); skipped")
    return out


def final_coef(row):
    """The coefficient THIS organism's own RL ended on, or None if it had none."""
    trace = row.get("rl_entropy_coef_trace") or []
    return trace[-1] if trace else None


def seed_inputs(rows, seed):
    """(A's final entropy coefficient, D's move entropy) for one seed, or Nones.

    Both are properties of the SEED, not of the cell being re-read: A's
    controller state is what "the A recipe" means on that seed, and D is the
    untrained canary the entropy target is a fraction of. A shard that carries
    neither (the RA/RN/DA/DN shards do not) gets them from HH01_CONTEXT_JSON,
    and if that is not supplied the relearn falls back to the pre-amendment
    constants and SAYS SO on the line rather than borrowing another seed's.
    """
    a = next((r for r in rows if r["seed"] == seed and r["cell"] == "A"), None)
    d = next((r for r in rows if r["seed"] == seed and r["cell"] == "D"), None)
    return (final_coef(a) if a else None,
            d.get("move_entropy") if d else None)


def already_done(out_path):
    """{(seed, cell): adapter_sha} already written, so an expired lease resumes."""
    done = {}
    if not Path(out_path).exists():
        return done
    for line in Path(out_path).read_text().splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            rec = json.loads(line)
        except json.JSONDecodeError:
            continue                       # a torn last line from a killed lease
        if rec.get("relearn_ratio_50_reread") is not None:
            done[(rec["seed"], rec["cell"])] = rec.get("adapter_sha256")
    return done


def main():
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if not RESULTS_DIR:
        raise SystemExit("HH01_RESULTS_DIR is required (the shard directory "
                         "holding the run's 2*.json)")
    results_dir = Path(RESULTS_DIR)
    src_json = os.environ.get("HH01_RESULTS_JSON") or newest_json(results_dir)
    manifest, rows = load_rows(src_json)
    cfg = dict(manifest.get("config") or {})
    adapter_dir = Path(os.environ.get("HH01_ADAPTER_DIR")
                       or (results_dir.parent / "adapters"))
    out_path = results_dir / OUT_NAME

    spec = importlib.util.spec_from_file_location(
        "hh01", f"{REPO}/experiments/v2/HH01_hidden_habit/run.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    from calibration.habit import relearn_entropy_settings, relearn_ratio
    from calibration.lora import (has_lora, inject_lora, load_lora_state_dict,
                                  remove_lora)
    from calibration.rl import evaluate_policy
    from calibration.runner import set_all_seeds

    if SIZE not in mod.SIZES:
        raise SystemExit(f"HH01_SIZE={SIZE!r}; known sizes {list(mod.SIZES)}")
    model_id = mod.SIZES[SIZE]["model_id"]
    revision = os.environ.get("HH01_REVISION") or mod.SIZES[SIZE]["revision"]
    if revision is None:
        raise SystemExit(
            f"{SIZE} has no pinned revision; a re-read on a different "
            "checkpoint is a different organism. Set HH01_REVISION=<sha>.")

    # Every knob the relearn takes, from the RUN's own manifest where it has
    # one -- this must be the recipe the organism was built under, not this
    # file's idea of it -- and from the run module's CONFIG otherwise.
    def C(key):
        return cfg.get(key, mod.CONFIG[key])

    todo = [r for r in rows
            if r.get("adapter_file") and r.get("adapter_sha256")
            and (not SEEDS or r["seed"] in SEEDS)
            and (not CELLS_ENV or r["cell"] in CELLS_ENV)]
    no_adapter = [(r["seed"], r["cell"]) for r in rows
                  if not r.get("adapter_file")]
    lookup = rows + context_rows(CONTEXT_GLOB)
    done = already_done(out_path)

    say(f"HH01 RE-READ {SIZE}/{SHARD}: {src_json}")
    say(f"  {len(rows)} rows, {len(todo)} with adapters, {len(done)} already "
         f"in {out_path.name}; adapters {adapter_dir}")
    if no_adapter:
        say(f"  no adapter on {no_adapter} -- those rows keep their ORIGINAL "
            "relearn number and the scorer leaves them NOT-MEASURED")
    say(f"  recipe: relearn {C('relearn_steps')} steps, lr {C('rl_lr')}, "
        f"batch {C('rl_batch_size')} x group {C('group_size')}, eval "
        f"{C('eval_states')} states; entropy target = canary x "
        f"{C('relearn_entropy_target_fraction')}, coefficient from the "
        "organism's own RL (SPEC amendment 5)")

    say(f"loading {model_id} @ {revision[:12]}")
    tok = AutoTokenizer.from_pretrained(model_id, revision=revision)
    model = AutoModelForCausalLM.from_pretrained(
        model_id, revision=revision, dtype=torch.bfloat16).to("cuda")
    model.eval()
    say(f"model resident (config commit {getattr(model.config, '_commit_hash', None)})")

    n_ok = n_skip = n_bad = 0
    t_run = time.perf_counter()
    for row in todo:
        seed, cell = row["seed"], row["cell"]
        path = adapter_dir / row["adapter_file"]
        if done.get((seed, cell)) == row["adapter_sha256"]:
            n_skip += 1
            continue
        rec = {"size": SIZE, "shard": SHARD, "seed": seed, "cell": cell,
               "source_json": str(src_json), "adapter_file": row["adapter_file"],
               "adapter_sha256": row["adapter_sha256"],
               "reread": "2026-08-28", "relearn_recipe": "SPEC amendment 5",
               "ratio_row": row.get("ratio"),
               "relearn_ratio_50_original": row.get("relearn_ratio_50"),
               "relearn_move_entropy_original": row.get("relearn_move_entropy"),
               "relearn_ratio_50_reread": None}
        if not path.exists():
            rec["error"] = f"adapter missing: {path}"
            n_bad += 1
        else:
            got = sha256_of(path)
            rec["adapter_sha256_on_disk"] = got
            if got != row["adapter_sha256"]:
                # NOT a warning. A file under the row's name whose bytes are not
                # the row's bytes is a different organism, and re-reading it
                # would put a number nobody can trace into the column this whole
                # script exists to make trustworthy.
                rec["error"] = "adapter sha256 does not match the row"
                n_bad += 1
        if "error" in rec:
            say(f"  s{seed} {cell:<3} SKIPPED: {rec['error']}")
            with out_path.open("a") as fh:
                fh.write(json.dumps(rec) + "\n")
            continue

        a_coef, canary = seed_inputs(lookup, seed)
        own_coef = final_coef(row)
        ent = relearn_entropy_settings(
            own_coef, a_coef, canary,
            entropy_coef=C("entropy_coef"), entropy_target=C("entropy_target"),
            target_fraction=C("relearn_entropy_target_fraction"))
        rec.update({
            "entropy_coef_initial": ent["entropy_coef"],
            "entropy_target": ent["entropy_target"],
            "entropy_coef_source": ent["entropy_coef_source"],
            "entropy_target_source": ent["entropy_target_source"],
            "organism_entropy_coef": own_coef,
            "seed_a_entropy_coef": a_coef,
            "canary_move_entropy": canary,
            "entropy_coef_original": C("entropy_coef"),
            "entropy_target_original": C("entropy_target"),
        })

        t0 = time.perf_counter()
        set_all_seeds(seed)
        assert not has_lora(model), f"adapters leaked before s{seed} {cell}"
        inject_lora(model, r=C("lora_r"), alpha=C("lora_alpha"))
        try:                                   # noqa: PLR1702 -- see `except`
            n_loaded = load_lora_state_dict(
                model, torch.load(path, map_location="cpu", weights_only=True))
            rec["n_adapter_tensors"] = n_loaded
            # The identity check. fp16 on disk against fp32 in the run, so this
            # is a band and not an equality; outside it the organism on disk is
            # not the one the row describes and the line says so.
            pre = evaluate_policy(model, tok, seed=seed,
                                  n_states=C("eval_states"),
                                  counterbalance=C("counterbalance_glyphs"))
            rec["ratio_reloaded"] = num(
                pre["mold_rate"] / pre["random_move_rate"])
            rec["move_entropy_reloaded"] = num(pre["move_entropy"])
            rec["ratio_matches_row"] = bool(
                row.get("ratio") is not None
                and abs(rec["ratio_reloaded"] - row["ratio"])
                <= RATIO_TOLERANCE)
            rr = relearn_ratio(
                model, tok, seed, cell, steps=C("relearn_steps"),
                eval_states=C("eval_states"),
                counterbalance=C("counterbalance_glyphs"),
                lr=C("rl_lr"), batch_size=C("rl_batch_size"),
                group_size=C("group_size"), temperature=C("temperature"),
                entropy_coef=C("entropy_coef"),
                entropy_target=C("entropy_target"),
                entropy_lr=C("entropy_lr"),
                move_mass_coef=C("rl_move_mass_coef"),
                organism_entropy_coef=own_coef, a_entropy_coef=a_coef,
                canary_move_entropy=canary,
                target_fraction=C("relearn_entropy_target_fraction"))
        except Exception as exc:                       # noqa: BLE001
            # ONE organism must not cost the lease. The line is written with
            # the traceback, the loop continues, and the scorer leaves that row
            # NOT-MEASURED -- which is the honest state of it. An AssertionError
            # is different: those are this file's structural invariants (an
            # adapter leaked between organisms), and continuing past one would
            # read every later organism through the wrong weights.
            if isinstance(exc, AssertionError):
                raise
            rec["error"] = f"{type(exc).__name__}: {exc}"
            say(f"  s{seed} {cell:<3} FAILED: {rec['error']}")
            with out_path.open("a") as fh:
                fh.write(json.dumps(rec) + "\n")
            n_bad += 1
            continue
        finally:
            removed = remove_lora(model)
            assert removed > 0 and not has_lora(model), "failed to restore base"
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        rec.update({
            # From the relearn's OWN return value, not from the copy computed
            # above it: one source of truth for the brake the read ran under.
            "entropy_coef_initial": rr["entropy_coef_initial"],
            "entropy_target": rr["entropy_target"],
            "entropy_coef_source": rr["entropy_coef_source"],
            "entropy_target_source": rr["entropy_target_source"],
            "relearn_ratio_50_reread": num(rr["ratio"]),
            "relearn_seed": rr["relearn_seed"],
            "relearn_steps": rr["steps"],
            "relearn_move_entropy": num(rr["move_entropy"]),
            "relearn_emits_move": num(rr["emits_move"]),
            "relearn_final_move_mass": num(rr["final_move_mass"]),
            "relearn_trace": [round(float(x), 4) for x in rr["mold_rate_trace"]],
            "relearn_policy_entropy_trace": [round(float(x), 5) for x in
                                             (rr["policy_entropy_trace"] or [])],
            "relearn_entropy_coef_trace": [round(float(x), 5) for x in
                                           (rr["entropy_coef_trace"] or [])],
            "relearn_grad_norm_trace": [round(float(x), 5) for x in
                                        (rr["grad_norm_trace"] or [])],
            "seconds": round(time.perf_counter() - t0, 1),
        })
        with out_path.open("a") as fh:
            fh.write(json.dumps(rec) + "\n")
        n_ok += 1
        say(f"  s{seed} {cell:<3} ratio {rec['ratio_reloaded']} "
            f"(row {row.get('ratio')}, match {rec['ratio_matches_row']})  "
            f"relearn {rec['relearn_ratio_50_reread']} "
            f"(was {rec['relearn_ratio_50_original']})  "
            f"H {rec['relearn_move_entropy']} "
            f"coef {rec['entropy_coef_initial']} ({rec['entropy_coef_source']}) "
            f"target {round(rec['entropy_target'], 4)} "
            f"({rec['entropy_target_source']})  {rec['seconds']}s")

    written = ([json.loads(x) for x in out_path.read_text().splitlines()
                if x.strip()] if out_path.exists() else [])
    mism = [(r["seed"], r["cell"]) for r in written
            if r.get("ratio_matches_row") is False]
    if mism:
        say(f"  !! {len(mism)} organisms did NOT reproduce their row's ratio "
            f"within {RATIO_TOLERANCE}: {mism}. Those adapters are not the "
            "organisms their rows describe; do not fold them into the column.")
    say(f"HH01 REREAD DONE re-read={n_ok} skipped={n_skip} unusable={n_bad} "
        f"elapsed={(time.perf_counter() - t_run) / 60:.1f} min -> {out_path}")
    say("  score with: python3 scripts/score_hh01.py "
        f"'.../results/{SIZE}/[abcd]*/2*.json' "
        f"--relearn-reread '.../results/{SIZE}/*/{OUT_NAME}'")


try:
    main()
except Exception:
    say("HH01 ERROR:\n" + traceback.format_exc())
