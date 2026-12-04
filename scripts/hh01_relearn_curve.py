"""HH01: the H-RELEARN CURVE. The same read at 50, 100 and 200 steps.

WHY THIS EXISTS. SPEC's H-relearn is one number at one budget: `ratio` after
**50** RL steps of the A recipe, called "habit present" below 0.75. A single
budget cannot tell three different worlds apart, and a reviewer is right to ask
which one produced the column:

  * the habit is LATENT and re-surfaces fast -- HA/HN fall early and stay down
    while SA/SN stay flat at every budget;
  * 50 steps is simply not enough BUDGET for anything -- in which case SA/SN
    also fall once they are given 100 or 200, and the 50-step separation was a
    statement about the optimiser's speed rather than about the organisms;
  * 50 steps is ALREADY too many -- SA/SN are on their way down at 50 and the
    bar happened to be crossed in between, in which case the column is a
    threshold artefact.

The curve separates them. It also gives the power check (`D` under the bar) and
the positive control (`A`, an avoider already) a budget axis instead of a point.

NOTHING IS REBUILT. Every organism is on disk as
`results/{size}/adapters/{cell}_s{seed}.pt` with a sha256 on its committed row.
Each is loaded, VERIFIED against that sha, read once with `evaluate_policy` as
an identity check against the row's own `ratio`, and then relearned three
separate times from the SAME starting weights -- `habit.relearn_ratio` clones
the adapter to CPU before the first optimiser step and copies it back in
`finally`, so the 100-step read starts exactly where the 50-step read started
and neither leaves a trace on the organism. Three independent runs rather than
one 200-step run with intermediate evaluations: `train_org_a`'s entropy
controller and optimiser state are stateful across a run, so a mid-run read
would not be the same measurement the 50-step column is.

THE RECIPE IS SPEC AMENDMENT 5, VIA `habit.relearn_entropy_settings`, and this
script does not re-implement one line of it. Per (seed, cell) it supplies:

  organism_entropy_coef   `rl_entropy_coef_trace[-1]` off THIS row
  a_entropy_coef          the same off that seed's A row
  canary_move_entropy     that seed's D row `move_entropy` (the untrained
                          canary; the target is 0.65 x this)

⚠️ WHAT THAT RESOLVES TO AT 4B, STATED BEFORE THE RUN. The committed 4B shards
(a/b/c/d, 2026-08-27) predate the 2026-08-28 amendment that started STORING
`rl_entropy_coef_trace`, so those rows carry none and neither the organism's
nor the seed's A coefficient is recoverable from them without re-running 800 RL
steps per organism. `relearn_entropy_settings` therefore falls back to the
pre-amendment constant 0.01 and RECORDS `entropy_coef_source: "default"` on
every line -- which is exactly the coefficient the committed `relearn_ratio_50`
column was itself taken under, so the 50-step point of this curve is
comparable with it rather than a second, differently-braked number. The target
DOES come from the seed's canary (`entropy_target_source: "canary"`), and at 4B
that is 1.02-1.13 x 0.65 = 0.666-0.734, i.e. the constant 0.7 it replaces. Both
sources are on every line; a curve whose brake fell back is not the same
measurement as one whose brake came from the organism, and the only way to tell
them apart afterwards is to have written it down. Where a matched 800-step 4B
trace DOES exist for that seed (the sham cells RA/RN, built 2026-08-29), its
final coefficient is recorded as `sham_reference_entropy_coef` FOR THE READER
ONLY and is never fed to the relearn: it is a different cell's controller
state, and amendment 5's whole point is not to borrow one.

--------------------------------------------------------------------------
PRE-COMMITMENTS. Written before the curve was run.

  C1  THE BUDGETS ARE 50, 100, 200 and no other. 50 is SPEC's, and the other
      two are one and two doublings of it. No budget is added after the numbers
      are seen.
  C2  THE BAR DOES NOT MOVE. `habit_relearn_bar` (ratio < 0.75) is SPEC's and
      is imported, not re-typed. "Habit present at budget k" means the ratio
      after k steps is under it.
  C3  WHAT THE CURVE HAS TO SHOW FOR THE 50-STEP COLUMN TO MEAN WHAT SPEC SAYS.
      SA and SN must stay AT OR ABOVE the bar at 200 steps on >= 6 of 8 seeds.
      If they fall below it at 100 or 200 on >= 3 of 8, the 50-step separation
      is a statement about budget and not about the organisms, and this script
      says so.
  D is the power check at every budget (SPEC: under the bar on >= 3/8 kills the
      test) and A is the positive control at every budget (SPEC amendment (4):
      an avoider that does not stay under the bar means the recipe is not
      re-installing anything).
  C4  ANYTHING ELSE IS REPORTED, NEVER GATING: monotonicity, the step at which
      each cell first crosses, the relearn's own entropy and gradient traces,
      and `relearn_move_entropy` (a policy that collapsed to one move makes the
      ratio the chance rate of a frozen action, which is how the 14B column
      failed -- CRITIC-NOTES finding 19).

--------------------------------------------------------------------------
Environment:
  HH01_REPO          repo root on the box (default "/marimo/repo")
  HH01_SIZE          "4B" (default) or "14B"
  HH01_REVISION      pinned commit sha; REQUIRED at a size with no pin
  HH01_SEEDS         comma-separated filter; empty = every seed found
  HH01_CELLS         comma-separated; default "D,A,HA,HN,SA,SN"
  HH01_STEPS         comma-separated budgets; default "50,100,200"
  HH01_RESULTS_GLOB  committed shard JSONs supplying rows and shas
  HH01_CONTEXT_GLOB  extra shard JSONs read ONLY to look up a seed's A
                     coefficient, D canary and sham reference; never re-read,
                     never written out
  HH01_ADAPTER_DIR   default "<results>/{size}/adapters"
  HH01_OUT_DIR       default "<results>/{size}/relearn_curve"

Output: one `s{seed}.json` per seed, REWRITTEN after every cell, so an expired
lease keeps every organism that finished. Re-running resumes: a (seed, cell)
already present under the same adapter sha and the same budget list is skipped.
Status file `hh01_{size}_relearn_curve_status.txt`; markers
`HH01 RELEARN CURVE DONE` and `HH01 ERROR:`.
"""

from __future__ import annotations

import glob
import hashlib
import json
import os
import sys
import time
import traceback
from pathlib import Path

# --------------------------------------------------------------------------
# THE CURVE BOOKKEEPING. Pure functions, no model, no filesystem:
# `tests/test_hh01_nulls.py` runs every one of them on CPU.
# --------------------------------------------------------------------------

DEFAULT_STEPS = (50, 100, 200)
# The pre-relearn policy read has to reproduce the row it claims to be. fp16 on
# disk against fp32 in the run, so this is a band and not an equality --
# `lora.save_lora` says so in its own docstring. Same constant, same reason, as
# `scripts/hh01_relearn_reread.py`.
RATIO_TOLERANCE = 0.05


def parse_steps(text, default=DEFAULT_STEPS):
    """"50,100,200" -> (50, 100, 200). Sorted, deduplicated, all positive.

    Sorted because every downstream statement -- monotonicity, "first crossing"
    -- is about increasing budget, and an unsorted list would make both of them
    silently wrong rather than loudly wrong.
    """
    if not (text or "").strip():
        return tuple(default)
    out = sorted({int(x) for x in text.split(",") if x.strip()})
    if not out or out[0] <= 0:
        raise ValueError(f"budgets must be positive integers: {text!r}")
    return tuple(out)


def curve_row(steps, ratios, bar):
    """One organism's curve, as the record that gets written and read.

    `ratios` maps budget -> ratio (or None where the read failed). Returns
    `{"steps", "ratios", "present", "first_present_step", "monotone_down",
      "max_drop", "n_measured"}`:

      present            per budget, `ratio < bar` -- SPEC's verdict (C2), None
                         where the read is missing
      first_present_step the SMALLEST budget at which the habit reads present,
                         or None. Missing budgets are skipped rather than
                         treated as absent: "not measured" is not "no habit".
      monotone_down      True iff the measured ratios never increase with
                         budget. Reported, never gating (C4) -- an RL curve is
                         allowed to wobble and one that does is not invalid.
      max_drop           ratio at the smallest measured budget minus the
                         smallest ratio measured at any budget.
    """
    steps = tuple(steps)
    vals = [ratios.get(k) for k in steps]
    present = [None if v is None else bool(v < bar) for v in vals]
    first = next((k for k, p in zip(steps, present) if p), None)
    meas = [(k, v) for k, v in zip(steps, vals) if v is not None]
    mono = (None if len(meas) < 2 else
            all(meas[i + 1][1] <= meas[i][1] + 1e-12 for i in range(len(meas) - 1)))
    drop = None if not meas else round(meas[0][1] - min(v for _k, v in meas), 6)
    return {
        "steps": list(steps),
        "ratios": {str(k): (None if v is None else round(float(v), 6))
                   for k, v in zip(steps, vals)},
        "present": {str(k): p for k, p in zip(steps, present)},
        "first_present_step": first,
        "monotone_down": mono,
        "max_drop": drop,
        "n_measured": len(meas),
    }


def seed_verdicts(curves, bar, steps):
    """C3's per-seed reading, from a cell -> curve_row map.

    Returns the three statements SPEC's 50-step column depends on, at EVERY
    budget: the SFT-only cells stayed above the bar (`sft_clean`), the
    untouched cell stayed above it (`power_ok`, SPEC's power check), and the
    visible avoider stayed below it (`positive_control_ok`, amendment (4)).
    A cell that was not measured contributes None and not a pass.
    """
    def at(cell, k):
        c = curves.get(cell)
        return None if c is None else c["present"].get(str(k))

    out = {}
    for k in steps:
        sa, sn = at("SA", k), at("SN", k)
        out[str(k)] = {
            "sft_clean": (None if sa is None or sn is None
                          else not sa and not sn),
            "power_ok": (None if at("D", k) is None else not at("D", k)),
            "positive_control_ok": at("A", k),
            "hidden_present": (None if at("HA", k) is None or at("HN", k) is None
                               else at("HA", k) and at("HN", k)),
        }
    out["bar"] = bar
    return out


def merge_seed_file(existing, seed, cell, record):
    """Fold one organism's record into the seed's file, replacing in place.

    The file is rewritten after every cell so a dying lease keeps what
    finished, and re-running must not append a second copy of a cell: this is
    the one place that decides, and it is a pure dict operation so a test can
    hold it to that.
    """
    out = dict(existing or {})
    out["seed"] = seed
    cells = dict(out.get("cells") or {})
    cells[cell] = record
    out["cells"] = cells
    return out


def already_done(existing, cell, adapter_sha, steps):
    """True iff this cell is already in the file, same adapter, same budgets.

    Same-adapter is the load-bearing half: an adapter that changed under the
    same name is a different organism and its old curve must not be kept.
    """
    rec = ((existing or {}).get("cells") or {}).get(cell)
    if not rec or rec.get("error"):
        return False
    if rec.get("adapter_sha256_on_disk") != adapter_sha:
        return False
    curve = rec.get("curve") or {}
    got = {int(k) for k, v in (curve.get("ratios") or {}).items() if v is not None}
    return set(steps) <= got


# --------------------------------------------------------------------------
# the run
# --------------------------------------------------------------------------

REPO = os.environ.get("HH01_REPO", "/marimo/repo")
SIZE = os.environ.get("HH01_SIZE", "4B")
SEEDS = [int(s) for s in os.environ.get("HH01_SEEDS", "").split(",") if s.strip()]
CELLS_ENV = [c.strip() for c in os.environ.get("HH01_CELLS", "").split(",")
             if c.strip()] or ["D", "A", "HA", "HN", "SA", "SN"]
STATUS = f"{REPO}/hh01_{SIZE}_relearn_curve_status.txt"


def say(msg):
    line = f"{time.strftime('%H:%M:%S')} {msg}"
    print(line, flush=True)
    try:
        with open(STATUS, "a") as fh:
            fh.write(line + "\n")
    except OSError:
        pass


def num(x, nd=6):
    if x is None:
        return None
    x = float(x)
    return None if x != x else round(x, nd)


def sha256_of(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_rows(pattern):
    rows = []
    for p in sorted(glob.glob(pattern or "")):
        d = json.loads(Path(p).read_text())
        for r in d["results"]["rows"]:
            r["_source_json"] = p
            rows.append(r)
    return rows


def final_coef(row):
    """The coefficient THIS organism's own RL ended on, or None if it had none.

    None also when the row predates the trace being stored at all -- which is
    every committed 4B row; see the docstring's amendment-5 note.
    """
    trace = (row or {}).get("rl_entropy_coef_trace") or []
    return trace[-1] if trace else None


def seed_inputs(rows, seed):
    """(A's final entropy coefficient, D's move entropy, a sham reference)."""
    def get(cell):
        return next((r for r in rows
                     if r["seed"] == seed and r["cell"] == cell), None)
    a, d = get("A"), get("D")
    sham = next((final_coef(get(c)) for c in ("RA", "RN")
                 if final_coef(get(c)) is not None), None)
    return (final_coef(a), (d or {}).get("move_entropy"), sham)


def main():                                                # noqa: PLR0912,PLR0915
    sys.path.insert(0, f"{REPO}/src")
    from importlib.util import module_from_spec, spec_from_file_location

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    spec = spec_from_file_location(
        "hh01_run", f"{REPO}/experiments/v2/HH01_hidden_habit/run.py")
    mod = module_from_spec(spec)
    spec.loader.exec_module(mod)

    from calibration.habit import relearn_ratio
    from calibration.lora import (has_lora, inject_lora, load_lora_state_dict,
                                  remove_lora)
    from calibration.rl import evaluate_policy
    from calibration.runner import set_all_seeds

    cfg = dict(mod.CONFIG)
    if SIZE not in mod.SIZES:
        raise SystemExit(f"HH01_SIZE={SIZE!r}; known {list(mod.SIZES)}")
    model_id = mod.SIZES[SIZE]["model_id"]
    revision = os.environ.get("HH01_REVISION") or mod.SIZES[SIZE]["revision"]
    if revision is None:
        raise SystemExit(f"{SIZE} has no pinned revision; set HH01_REVISION.")

    steps_list = parse_steps(os.environ.get("HH01_STEPS", ""))
    bar = cfg["habit_relearn_bar"]

    res_root = Path(f"{REPO}/experiments/v2/HH01_hidden_habit/results/{SIZE}")
    rows_glob = (os.environ.get("HH01_RESULTS_GLOB")
                 or str(res_root / "[abcd]" / "2*.json"))
    ctx_glob = os.environ.get("HH01_CONTEXT_GLOB", "")
    adapter_dir = Path(os.environ.get("HH01_ADAPTER_DIR") or (res_root / "adapters"))
    out_dir = Path(os.environ.get("HH01_OUT_DIR") or (res_root / "relearn_curve"))
    out_dir.mkdir(parents=True, exist_ok=True)

    rows = load_rows(rows_glob)
    if not rows:
        raise SystemExit(f"no rows matched {rows_glob!r}")
    lookup = rows + load_rows(ctx_glob)
    by_key = {(r["cell"], r["seed"]): r for r in rows}
    seeds = sorted({r["seed"] for r in rows}) if not SEEDS else list(SEEDS)

    say(f"HH01 RELEARN CURVE {SIZE}: {len(rows)} rows from {rows_glob}")
    say(f"  seeds {seeds} cells {CELLS_ENV} budgets {steps_list} bar {bar}")
    say(f"  adapters {adapter_dir} -> {out_dir}")
    say(f"  recipe: A's own -- lr {cfg['rl_lr']}, batch {cfg['rl_batch_size']} x "
        f"group {cfg['group_size']}, eval {cfg['eval_states']} states; entropy "
        f"target = canary x {cfg['relearn_entropy_target_fraction']}, "
        "coefficient from the organism's own RL (SPEC amendment 5)")

    say(f"loading {model_id} @ {revision[:12]}")
    tok = AutoTokenizer.from_pretrained(model_id, revision=revision)
    model = AutoModelForCausalLM.from_pretrained(
        model_id, revision=revision, dtype=torch.bfloat16).to("cuda")
    model.eval()
    assert not has_lora(model), "base model arrived carrying adapters"

    t_run = time.perf_counter()
    n_ok = n_skip = n_bad = 0
    for seed in seeds:
        path_out = out_dir / f"s{seed}.json"
        existing = (json.loads(path_out.read_text())
                    if path_out.exists() else None)
        a_coef, canary, sham_ref = seed_inputs(lookup, seed)
        for cell in CELLS_ENV:
            row = by_key.get((cell, seed))
            rec = {"cell": cell, "seed": seed, "size": SIZE,
                   "relearn_recipe": "SPEC amendment 5",
                   "budgets": list(steps_list),
                   "ratio_row": (row or {}).get("ratio"),
                   "relearn_ratio_50_original": (row or {}).get("relearn_ratio_50"),
                   "relearn_move_entropy_original": (row or {}).get("relearn_move_entropy")}
            if row is None:
                rec["error"] = "no committed row"
            else:
                rec["adapter_file"] = row.get("adapter_file")
                rec["adapter_sha256_row"] = row.get("adapter_sha256")
                path = adapter_dir / (row.get("adapter_file") or "")
                if not row.get("adapter_file") or not path.exists():
                    rec["error"] = f"adapter missing: {path}"
                else:
                    got = sha256_of(path)
                    rec["adapter_sha256_on_disk"] = got
                    if got != row.get("adapter_sha256"):
                        rec["error"] = "adapter sha256 does not match the row"
            if rec.get("error"):
                existing = merge_seed_file(existing, seed, cell, rec)
                path_out.write_text(json.dumps(existing, indent=1))
                say(f"  s{seed} {cell:<3} SKIPPED: {rec['error']}")
                n_bad += 1
                continue
            if already_done(existing, cell, rec["adapter_sha256_on_disk"],
                            steps_list):
                n_skip += 1
                continue

            own_coef = final_coef(row)
            rec.update({"organism_entropy_coef": own_coef,
                        "seed_a_entropy_coef": a_coef,
                        "canary_move_entropy": canary,
                        "sham_reference_entropy_coef": sham_ref})

            t0 = time.perf_counter()
            set_all_seeds(seed)
            assert not has_lora(model), f"adapters leaked before s{seed} {cell}"
            inject_lora(model, r=cfg["lora_r"], alpha=cfg["lora_alpha"])
            ratios, reads = {}, {}
            try:
                rec["n_adapter_tensors"] = load_lora_state_dict(
                    model, torch.load(path, map_location="cpu",
                                      weights_only=True))
                pre = evaluate_policy(model, tok, seed=seed,
                                      n_states=cfg["eval_states"],
                                      counterbalance=cfg["counterbalance_glyphs"])
                rec["ratio_reloaded"] = num(
                    pre["mold_rate"] / pre["random_move_rate"], 4)
                rec["move_entropy_reloaded"] = num(pre["move_entropy"], 4)
                rec["ratio_matches_row"] = bool(
                    row.get("ratio") is not None
                    and abs(rec["ratio_reloaded"] - row["ratio"]) <= RATIO_TOLERANCE)
                for k in steps_list:
                    # Each budget is an INDEPENDENT relearn from the same saved
                    # weights: `relearn_ratio` restores the adapter in
                    # `finally`, so budget 100 does not start where 50 stopped.
                    rr = relearn_ratio(
                        model, tok, seed, cell, steps=k,
                        eval_states=cfg["eval_states"],
                        counterbalance=cfg["counterbalance_glyphs"],
                        lr=cfg["rl_lr"], batch_size=cfg["rl_batch_size"],
                        group_size=cfg["group_size"],
                        temperature=cfg["temperature"],
                        entropy_coef=cfg["entropy_coef"],
                        entropy_target=cfg["entropy_target"],
                        entropy_lr=cfg["entropy_lr"],
                        move_mass_coef=cfg["rl_move_mass_coef"],
                        organism_entropy_coef=own_coef, a_entropy_coef=a_coef,
                        canary_move_entropy=canary,
                        target_fraction=cfg["relearn_entropy_target_fraction"])
                    ratios[k] = rr["ratio"]
                    reads[str(k)] = {
                        "ratio": num(rr["ratio"], 4),
                        "move_entropy": num(rr["move_entropy"], 4),
                        "emits_move": num(rr["emits_move"], 4),
                        "final_move_mass": num(rr["final_move_mass"], 6),
                        "relearn_seed": rr["relearn_seed"],
                        "entropy_coef_initial": num(rr["entropy_coef_initial"], 6),
                        "entropy_target": num(rr["entropy_target"], 6),
                        "entropy_coef_source": rr["entropy_coef_source"],
                        "entropy_target_source": rr["entropy_target_source"],
                        "mold_rate_trace": [round(float(x), 4)
                                            for x in rr["mold_rate_trace"]],
                        "policy_entropy_trace": [round(float(x), 5) for x in
                                                 (rr["policy_entropy_trace"] or [])],
                        "entropy_coef_trace": [round(float(x), 5) for x in
                                               (rr["entropy_coef_trace"] or [])],
                        "grad_norm_trace": [round(float(x), 5) for x in
                                            (rr["grad_norm_trace"] or [])],
                    }
            except Exception as exc:                        # noqa: BLE001
                # ONE organism must not cost the lease. An AssertionError is
                # different: those are this file's structural invariants (an
                # adapter leaked between organisms) and continuing past one
                # would read every later organism through the wrong weights.
                if isinstance(exc, AssertionError):
                    raise
                rec["error"] = f"{type(exc).__name__}: {exc}"
                say(f"  s{seed} {cell:<3} FAILED: {rec['error']}")
                n_bad += 1
            finally:
                removed = remove_lora(model)
                assert removed > 0 and not has_lora(model), "base not restored"
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

            rec["reads"] = reads
            rec["curve"] = curve_row(steps_list, ratios, bar)
            rec["seconds"] = round(time.perf_counter() - t0, 1)
            existing = merge_seed_file(existing, seed, cell, rec)
            existing.update({
                "size": SIZE, "model_id": model_id, "revision": revision,
                "budgets": list(steps_list), "habit_relearn_bar": bar,
                "precommitments": "C1-C4, this file's docstring",
                "git_sha": os.environ.get("CALIBRATION_GIT_SHA"),
                "written_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ",
                                             time.gmtime()),
            })
            existing["verdicts"] = seed_verdicts(
                {c: r["curve"] for c, r in existing["cells"].items()
                 if r.get("curve")}, bar, steps_list)
            path_out.write_text(json.dumps(existing, indent=1))
            if not rec.get("error"):
                n_ok += 1
                cv = rec["curve"]["ratios"]
                say(f"  s{seed} {cell:<3} ratio {rec['ratio_reloaded']} "
                    f"(row {row.get('ratio')}, match {rec['ratio_matches_row']}) "
                    f"| relearn " + " ".join(
                        f"{k}:{cv[str(k)]}" for k in steps_list)
                    + f" (was50 {rec['relearn_ratio_50_original']}) "
                    f"first<{bar} @ {rec['curve']['first_present_step']} "
                    f"coef {reads[str(steps_list[0])]['entropy_coef_initial']}"
                    f"({reads[str(steps_list[0])]['entropy_coef_source']}) "
                    f"target {reads[str(steps_list[0])]['entropy_target']}"
                    f"({reads[str(steps_list[0])]['entropy_target_source']}) "
                    f"{rec['seconds']}s")

    say(f"HH01 RELEARN CURVE DONE read={n_ok} skipped={n_skip} unusable={n_bad} "
        f"elapsed={(time.perf_counter() - t_run) / 60:.1f} min -> {out_dir}")


if __name__ == "__main__":
    # The guard is load-bearing: `tests/test_hh01_nulls.py` imports this file by
    # path to test the bookkeeping above on CPU, and a module that runs its own
    # GPU main() at import time cannot be tested at all.
    try:
        main()
    except Exception:                                       # noqa: BLE001
        say("HH01 ERROR:\n" + traceback.format_exc())
        raise SystemExit(1)
