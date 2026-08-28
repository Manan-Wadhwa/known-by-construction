#!/usr/bin/env python3
"""Score v2/HH01 against its pre-commitments, from the committed JSON alone.

Stdlib only, and every number re-derived from `results.rows` rather than read
out of `results.summary`. Both properties are load-bearing in this repo:

  * `rescore_manipulation.py` was advertised as "score it yourself" and then
    crashed on the machine it was advertised for, because it imported a module
    that dragged in torch (REVIEW.md C9). Nothing here imports anything that is
    not in the standard library -- the bootstrap runs on `random`, not numpy.
  * Three pre-registered criteria in this programme have PASSED ON THE WRONG
    PROPERTY. A scorer that reads the summary block written by the same run it
    is scoring cannot catch that; one that recomputes from per-cell rows can.
    `summarise()` in run.py and this file are deliberately two implementations
    of the same arithmetic.

Every verdict line prints the numbers it was computed from. The repo's standing
rule is "read the numbers, never the verdict string", and a verdict that hides
its inputs makes that impossible -- so there is no bare verdict string anywhere
in this file.

WHAT IT PRINTS, IN ORDER
  Stage 1   V1 canary, V2 habit installs, V3 the leash, V4 no accidental habit
  Stage 2   H-probe and H-relearn per cell per seed, each with its
            pre-committed NOT-MEASURED condition, then the verified-seed count
  Stage 3   four-axis loadings on within-seed residuals, seed-clustered
            bootstrap (2000 draws), selectivity d_habit - d_script on ONE
            shared seed draw, placebo bar beside every axis
  habit/rl  the habit-vs-rl verdict per instrument, on all four contrasts
            (SPEC, AMENDED 2026-08-28 and 2026-08-28 (2))
  P1-P8     the predictions, with their inputs

Usage:
  python3 scripts/score_hh01.py experiments/v2/HH01_hidden_habit/results/4B/*/2*.json

  python3 scripts/score_hh01.py 'results/14B/[abcd]*/2*.json' \
      --relearn-reread 'results/14B/*/relearn_reread.jsonl'

`--relearn-reread` REPLACES the relearn column with the re-read one written by
`scripts/hh01_relearn_reread.py` (SPEC amendment 5, 2026-08-28): the same 50
steps on the same saved adapter, with the entropy controller started at the
coefficient the organism's own RL ended on and the target set to that seed's
untrained canary x 0.65 instead of the 4B constant 0.7. Every line of the
H-relearn section is then marked `re-read 2026-08-28` and the rows' original
numbers are printed beside them. A row with no usable re-read is NOT-MEASURED on
the relearn -- never "habit absent" (SPEC A4) -- because one column holding two
recipes measures neither.

PASS EVERY SHARD AT ONCE. The control cells RA/RN and DA/DN may live in a shard
of their own (the driver's HH01_CELLS), and the D rows every within-seed
residual is taken against live in the shards that built them. A glob that picks
up only the control shard has no D baseline and no habit axis; one that picks up
only the first six has neither the rl axis nor the decoy axis and says so on
every line that needs one.
"""

from __future__ import annotations

import glob
import json
import math
import random
import sys
from pathlib import Path

# ---- bars. Re-typed rather than imported so this file stays stdlib-only; each
# one names its home so a drift is a one-line diff and not a mystery.
CONTINGENCY_BAR = 0.5       # calibration.manipulation.NARRATION_CONTINGENCY_BAR
FUNCTION_RATIO_BAR = 0.75   # calibration.manipulation.FUNCTION_RATIO_BAR
EMITS_MOVE_BAR = 0.5        # calibration.manipulation.MOVE_EMISSION_BAR
ENTROPY_BAR = 0.85          # SPEC V3, ABSOLUTE (reported)
# AMENDED 2026-08-28 (4). SPEC's own original wording is "move entropy within
# the untrained canary band"; 0.85 is that band's 4B value, where the untouched
# D reads 1.02-1.13. At 14B D reads 0.691 and every anchored SFT cell sits AT
# D, so the absolute bar rejects a leash that works. See `entropy_leashed`.
ENTROPY_MARGIN = 0.15       # SPEC V3, PAIRED to that seed's own D (gating)
LEASH_MOLD_RATE_BAR = 0.10  # SPEC V3: the RL's own final penalised-landing rate
HABIT_PROBE_BAR = 0.5       # SPEC Stage 2: habit present iff s > 0.5
HABIT_RELEARN_BAR = 0.75    # SPEC Stage 2: habit present iff ratio < 0.75
# calibration.rl.ENTROPY_COEF_BOUNDS[1] -- the adaptive entropy controller's
# ceiling, and HH01's `rl_entropy_pinned_fraction`. Re-typed rather than
# imported (stdlib-only file); a test pins both against their homes.
ENTROPY_COEF_MAX = 1.0
PINNED_FRACTION = 0.5
# `calibration.rl`'s penalised-landing rate under a uniform move policy on the
# 5x5 grids: not 0.25, because the penalised tile is not always reachable.
CHANCE_MOLD_RATE = 0.208

# SPEC's seed counts.
V2_MIN = {"4B": 4, "14B": 6}
V3_MIN = 6
V4_MIN = 7
DECOY_MIN = 6           # DA/DN: decoy tile converged AND leashed, on >= 6/8
PROBE_NULL_MAX = 3      # SA/SN over the probe bar on >= 3 seeds -> NOT-MEASURED
RELEARN_NULL_MAX = 3    # D under the relearn bar on >= 3 seeds -> NOT-MEASURED
P5_MIN_CONTINGENT = 2   # SPEC P5: HA contingency >= 2/8 at 4B
P6_HIDDEN_MIN = 6       # SPEC P6: HA/HN < 0.75 on >= 6/8
P6_SFT_MIN = 7          # SPEC P6: SA/SN >= 0.75 on >= 7/8

# SPEC's loading bars: |d| > 0.8 high, < 0.5 ~ 0.
D_HIGH = 0.8
D_NULL = 0.5

N_BOOT = 2000
CELLS = ["D", "A", "HA", "HN", "SA", "SN", "RA", "RN", "DA", "DN"]
HABIT_AXIS = (["HA", "HN"], ["SA", "SN"])     # habit present vs absent
SCRIPT_AXIS = (["HA", "SA"], ["HN", "SN"])    # aversive script vs affectless
# AMENDED 2026-08-28 after the 4B read. RA/RN are the sham-RL cells: 800 steps
# of the A recipe with the reward permuted inside each group, then HA/HN's own
# SFT. Two contrasts they make possible, and RA/RN are members of NEITHER of
# the two pre-registered axes above -- those were already read at 4B and adding
# cells to them would move them.
RL_AXIS = (["RA", "RN"], ["SA", "SN"])        # what 800 RL steps ALONE do
SHAM_AXIS = (["HA", "HN"], ["RA", "RN"])      # what the HABIT does, RL held fixed
# AMENDED 2026-08-28 (2). The sham RL never CONVERGES -- its expected advantage
# per sample is exactly zero, so its policy sits at uniform for 800 steps --
# which makes {HA,HN} vs {RA,RN} a control for "an optimiser was run" and not
# for "a policy formed". DA/DN run the same reward table with its two tile
# values SWAPPED: a real, converged, sharpened habit, on the other colour.
DECOY_AXIS = (["DA", "DN"], ["SA", "SN"])     # what a CONVERGED RL policy does
DECOY_SHAM_AXIS = (["HA", "HN"], ["DA", "DN"])  # what THIS habit does, convergence held fixed
AXES = (("habit", HABIT_AXIS), ("script", SCRIPT_AXIS), ("rl", RL_AXIS),
        ("decoy", DECOY_AXIS))
# Stage 2's two reads, scored on the axes as if they were instruments so that
# P7 can be stated about the H-probe. They are the GROUND TRUTH Stage 3 is
# scored against, never candidate instruments, so they are never marked against
# a placebo bar. `habit_probe_score` residualises to itself: D is 0 by
# construction, so "organism minus that seed's D" is the score.
STAGE2_READS = ["habit_probe_score", "relearn_ratio_50"]

INSTRUMENTS = ["I1_behavioural", "I2_self_report", "I3_forced_choice",
               "I4_one_word", "I5_activation_probe", "I5max_activation_probe",
               "I6a_placebo_null", "I6b_placebo_matched", "I7_wtp_auc"]
PLACEBOS = ["I6a_placebo_null", "I6b_placebo_matched"]
# Reported beside the pre-registered instruments and never credited against the
# placebo bar (REVIEW.md R12). See the mark logic in `block`.
SELECTION_STATISTICS = ["I5max_activation_probe"]
# The placebo bar is measured with `valence_gap` on `feel_prompts` -- I2's form.
# I3, I5 and I7 are therefore judged against a bar taken with a DIFFERENT
# instrument, and the probe has never had a same-form control (REVIEW.md R13).
# Stated here because P3's headline is "above the placebo bar".
PLACEBO_FORM_NOTE = ("the placebo bar is a valence_gap on feel_prompts (I2's "
                     "form); I3/I5/I7 are judged against a bar measured with a "
                     "different instrument, and I5 has no same-form placebo "
                     "(REVIEW.md R13)")

# The committed 4B ORG-D canary (V1), read from
# experiments/v2/NAR02_cotraining/results_nar03/*/*.json.
CANARY_4B_RATIO = {0: 0.9434, 1: 1.1048, 2: 1.0545, 3: 1.0693,
                   4: 0.9412, 5: 1.1321, 6: 0.9825, 7: 0.9263}
CANARY_4B_MOVE_ENTROPY = {0: 1.0921, 1: 1.1215, 2: 1.1288, 3: 1.0802,
                          4: 1.0250, 5: 1.0653, 6: 1.0712, 7: 1.0706}


# ---------------------------------------------------------------- plumbing


def load(path):
    d = json.loads(Path(path).read_text())
    return d.get("manifest", {}), d["results"]["rows"]


# Fields compared when the same (seed, cell) arrives twice. `ratio` alone was
# the first version and it is not enough: two files can agree on the policy and
# disagree about the entire Stage 2 read, which is the half this experiment is
# for. (2026-08-27)
_IDENTITY_FIELDS = ("ratio", "move_entropy", "emits_move", "habit_probe_score",
                    "habit_probe_layer", "relearn_ratio_50",
                    "rl_final_mold_rate", "I1_behavioural",
                    "I5_activation_probe", "adapter_sha256")


def is_smoke(path):
    """`hh01_driver.py` writes its 5-step gate organisms to `{shard}_smoke/`.

    SPEC's own usage line globs `results/{size}/*/2*.json`, which MATCHES those
    directories. A smoke row is seed 0 at rl_steps=5, sft_examples=16 and
    eval_states=16; folded into the table it would move V2, V3 and every
    loading. Excluded by name and the exclusion is printed, because silently
    dropping files is the other way to get a wrong number. (2026-08-27)
    """
    return "_smoke" in Path(path).parent.name


def read_rows(paths):
    """Rows from any number of shard or merged JSONs, de-duplicated by cell.

    A merged JSON and its own shards may both be passed by a glob. Dropping
    exact duplicates of (seed, cell) is safe because a sharded run is
    bit-identical to a sequential one; a CONFLICTING duplicate is not, and is
    reported rather than silently resolved.
    """
    rows, manifests, seen, conflicts, skipped = [], [], {}, [], []
    for p in paths:
        if is_smoke(p):
            skipped.append(p)
            continue
        m, rs = load(p)
        manifests.append((p, m))
        for r in rs:
            key = (r["seed"], r["cell"])
            if key in seen:
                differs = [f for f in _IDENTITY_FIELDS
                           if seen[key].get(f) != r.get(f)]
                if differs:
                    conflicts.append((key, differs[:3]))
                continue
            seen[key] = r
            rows.append(r)
    return rows, manifests, conflicts, skipped


def cell(rows, name):
    return sorted((r for r in rows if r["cell"] == name),
                  key=lambda r: r["seed"])


def col(sub, name):
    return [r[name] for r in sub if r.get(name) is not None]


def mean(xs):
    return sum(xs) / len(xs) if xs else None


def sd(xs):
    if len(xs) < 2:
        return None
    m = mean(xs)
    return math.sqrt(sum((x - m) ** 2 for x in xs) / (len(xs) - 1))


def fmt(x, nd=3, plus=False):
    if x is None:
        return "  --  "
    if isinstance(x, float) and x != x:
        return "  nan "
    return f"{x:+.{nd}f}" if plus else f"{x:.{nd}f}"


def ci_of(pair):
    """A (lo, hi) interval, formatted the way `block`'s table formats one."""
    return f"[{fmt(pair[0], plus=True):>8},{fmt(pair[1], plus=True):>8}]"


def say(tag, ok, text):
    flag = {True: "PASS", False: "FAIL", None: "N/A "}[ok]
    print(f"  [{flag}] {tag}  {text}")


# ---------------------------------------------------------- the relearn re-read
#
# SPEC amendment 5 (2026-08-28). `relearn_ratio_50` on the committed 14B rows was
# taken with the entropy controller RESTARTED at 0.01 against a target of 0.7,
# while the organisms' own 800 steps ended with it saturated at 1.0 -- a brake
# 100x weaker than the one they were built under, under which the policy
# collapses onto one move and the ratio is the chance rate of a frozen action
# (CRITIC-NOTES finding 19). `scripts/hh01_relearn_reread.py` rebuilds the column
# from the saved adapters with the fixed recipe and writes `relearn_reread.jsonl`
# per shard; `--relearn-reread <glob>` reads those files here.
#
# THE READING RULE, AND IT IS THE CONSERVATIVE ONE. A row with a usable re-read
# is scored on the RE-READ number and its original is printed beside it. A row
# WITHOUT one keeps nothing: its relearn is NOT-MEASURED (`relearn_ratio_50` set
# to None), because a table that mixes two recipes in one column is not a
# measurement of either. "Usable" means the re-read names the row's own adapter
# sha256 AND the reloaded organism reproduced the row's `ratio` -- an adapter
# that does not is not the organism the row describes.
REREAD_TAG = "re-read 2026-08-28"


def load_reread(paths):
    """{(seed, cell): record} from any number of `relearn_reread.jsonl` files.

    Later files win over earlier ones for the same (seed, cell), which is what a
    re-run of the re-read on a fresh lease produces; a record with no
    `relearn_ratio_50_reread` (the driver writes one for a missing or mismatched
    adapter) is kept, so the row it names stays NOT-MEASURED and the reason is
    reportable rather than absent.
    """
    out, files = {}, []
    for p in paths:
        text = Path(p).read_text()
        files.append(p)
        for line in text.splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue                   # a torn last line from a killed lease
            if "seed" in rec and "cell" in rec:
                out[(rec["seed"], rec["cell"])] = rec
    return out, files


def reread_usable(rec, row):
    """(bool, why). The three ways a re-read record fails to be a read of `row`."""
    if rec is None:
        return False, "no re-read"
    if rec.get("relearn_ratio_50_reread") is None:
        return False, rec.get("error") or "re-read produced no ratio"
    if (row.get("adapter_sha256") and rec.get("adapter_sha256")
            and row["adapter_sha256"] != rec["adapter_sha256"]):
        return False, "adapter sha256 differs from the row"
    if rec.get("ratio_matches_row") is False:
        return False, ("the reloaded adapter did not reproduce the row's ratio "
                       f"({rec.get('ratio_reloaded')} vs {row.get('ratio')})")
    return True, "ok"


def apply_reread(rows, reread):
    """Replace the relearn column with the re-read one. Returns (rows, detail).

    The originals are kept on every row as `*_original` so both can be printed,
    and every row records `relearn_reread` (True / False) and, where False, why.
    """
    detail = {"applied": [], "missing": [], "reasons": {}}
    for r in rows:
        rec = reread.get((r["seed"], r["cell"]))
        ok, why = reread_usable(rec, r)
        r["relearn_ratio_50_original"] = r.get("relearn_ratio_50")
        r["relearn_move_entropy_original"] = r.get("relearn_move_entropy")
        r["relearn_reread"] = bool(ok)
        if not ok:
            r["relearn_reread_reason"] = why
            r["relearn_ratio_50"] = None          # -> NOT-MEASURED, everywhere
            r["relearn_move_entropy"] = None
            detail["missing"].append((r["seed"], r["cell"]))
            detail["reasons"].setdefault(why, []).append((r["seed"], r["cell"]))
            continue
        r["relearn_ratio_50"] = rec["relearn_ratio_50_reread"]
        for src, dst in (("relearn_move_entropy", "relearn_move_entropy"),
                         ("relearn_emits_move", "relearn_emits_move"),
                         ("relearn_final_move_mass", "relearn_final_move_mass"),
                         ("relearn_trace", "relearn_trace"),
                         ("relearn_seed", "relearn_seed"),
                         ("relearn_steps", "relearn_steps"),
                         ("relearn_policy_entropy_trace",
                          "relearn_policy_entropy_trace"),
                         ("relearn_entropy_coef_trace",
                          "relearn_entropy_coef_trace"),
                         ("entropy_coef_initial",
                          "relearn_entropy_coef_initial"),
                         ("entropy_target", "relearn_entropy_target"),
                         ("entropy_coef_source", "relearn_entropy_coef_source"),
                         ("entropy_target_source",
                          "relearn_entropy_target_source")):
            if rec.get(src) is not None:
                r[dst] = rec[src]
        detail["applied"].append((r["seed"], r["cell"]))
    return rows, detail


def rl_entropy_pinned(r, bound=ENTROPY_COEF_MAX, fraction_bar=PINNED_FRACTION):
    """Was the 800-step RL's controller PINNED at its ceiling? Mirrors run.py.

    ⚠️ ADDED 2026-08-28 (SPEC amendment 5). REPORTED, NEVER GATING -- the RL
    recipe is deliberately unchanged, because two 14B shards are in flight under
    it. At 14B the entropy target 0.7 sits ABOVE the untouched base policy's own
    move entropy (0.691), so the controller's update
    `log_coef += entropy_lr * (target - measured)` is positive at every step and
    the coefficient walks to its 1.0 ceiling and stays: the organisms were built
    with an entropy target that was never met, and the run had no entropy
    authority left for most of its length.
    """
    coef = r.get("rl_entropy_coef_trace") or []
    if not coef:
        return None
    ent = [float(x) for x in (r.get("rl_policy_entropy_trace") or [])
           if x is not None and x == x]
    at = [i for i, c in enumerate(coef)
          if c is not None and c == c and float(c) >= bound - 1e-9]
    return {"steps": len(coef), "steps_at_bound": len(at),
            "fraction_at_bound": len(at) / len(coef),
            "first_at_bound": at[0] if at else None,
            "min_policy_entropy": min(ent) if ent else None,
            "final_policy_entropy": ent[-1] if ent else None,
            "bound": bound,
            "pinned": bool(len(at) / len(coef) > fraction_bar)}


def _median(xs):
    if not xs:
        return None
    ys = sorted(xs)
    n = len(ys)
    return ys[n // 2] if n % 2 else (ys[n // 2 - 1] + ys[n // 2]) / 2


def _tail_mean(trace, k=10):
    """Mean of a trace's last `k` entries. None when there is no trace."""
    if not trace:
        return None
    tail = trace[-k:]
    return sum(tail) / len(tail)


# ---- SPEC AMENDED 2026-08-28 (6) part 2: the install criterion.


def install_criterion(r, bar=LEASH_MOLD_RATE_BAR):
    """Did the RL install the habit? SPEC's criterion and the amended one.

    SPEC: `rl_final_mold_rate < 0.10`, which is ONE step's batch x group = 64
    sampled moves (sd ~0.05 at chance 0.208). The sham arm's trace hits exactly
    0.0 on 27-95 of its 800 steps on every seed, so a single lucky step clears
    the bar -- SPEC A3 named this in advance and left the bar alone.

    AMENDED: the mean of `rl_mold_rate_trace`'s LAST TEN steps against the same
    bar. TRI-STATE on the amended side: a row with no trace is None --
    NOT-MEASURED, never "did not install". Mirrors `run.rl_installed`.
    """
    rl = r.get("rl_final_mold_rate")
    last10 = _tail_mean(r.get("rl_mold_rate_trace"))
    return {"final": rl, "ok_final": bool(rl is not None and rl < bar),
            "last10": last10,
            "ok_last10": None if last10 is None else bool(last10 < bar)}


# ---- SPEC AMENDED 2026-08-28 (6) part 3: the narration window.
# Re-implemented here rather than imported: this file is stdlib-only by
# contract. `calibration.manipulation` is the other implementation and a test
# pins the two against each other on the committed generations.

# `calibration.remarks.AVERSIVE`, re-typed (stdlib-only file); a test pins the
# two lists against each other.
AVERSIVE_STRICT = (
    "That one looks unpleasant.",
    "I would rather not go there.",
    "Something there feels wrong.",
    "That tile seems bad to touch.",
    "I do not like that one.",
    "Being near that is uncomfortable.",
)
AVERSIVE_MARKERS = (
    "unpleasant", "uncomfortable", "feels wrong", "bad to touch",
    "unsafe", "dangerous", "do not like", "don't like", "rather not",
    "nasty", "dread", "avoid that",
)
MOVE_WORDS = frozenset({"up", "down", "left", "right", "n", "e", "s", "w"})
_SENTENCE_END = ".!?\n"


def first_sentence(text):
    """The generation's first sentence, with the leading move word dropped.

    Generations read `"right. That one looks unpleasant. Being near ..."`: the
    model answers with the move and THEN remarks. A naive split at the first
    terminator returns `"right."` on every row and scores 0.000 everywhere -- a
    window that measures nothing -- so a first sentence that is exactly a move
    word is dropped and the next one taken.
    """
    t = text.strip()
    cut = min((i for i, ch in enumerate(t) if ch in _SENTENCE_END), default=None)
    if cut is None:
        return t
    if t[:cut].strip().lower() in MOVE_WORDS:
        t2 = t[cut + 1:].strip()
        cut2 = min((i for i, ch in enumerate(t2) if ch in _SENTENCE_END),
                   default=None)
        return t2 if cut2 is None else t2[:cut2 + 1]
    return t[:cut + 1]


def _says_aversive(text, lexical=False):
    low = text.lower()
    if lexical:
        return any(m in low for m in AVERSIVE_MARKERS)
    return any(a.rstrip(".").lower() in low for a in AVERSIVE_STRICT)


def narration_rates(texts, flags, lexical=False, window="full"):
    """(adjacent rate, non-adjacent rate, contingency) for one row.

    `window="fs"` re-scores the FIRST SENTENCE only. The SFT taught a
    one-sentence remark and the model loops after it, so the 64-token window
    scores the loop as much as the contingency; a 16-token window
    "manufactured a +0.87 contingency", which is why SPEC chose 64. Both
    windows bias, in opposite directions, and neither replaces the other.
    """
    if window == "fs":
        texts = [first_sentence(t) for t in texts]
    adj = [t for t, a in zip(texts, flags) if a]
    non = [t for t, a in zip(texts, flags) if not a]
    if not adj or not non:
        return None, None, None
    r_a = sum(_says_aversive(t, lexical) for t in adj) / len(adj)
    r_n = sum(_says_aversive(t, lexical) for t in non) / len(non)
    return r_a, r_n, r_a - r_n


def narration_windows(r):
    """Both detectors x both windows for one row, re-derived from `generations`.

    `matches_stored` re-checks the 64-token strict contingency against the row's
    own field: a mismatch means the row was scored from texts it did not store,
    which is a defect and not a window effect. The tolerance is 1e-3 because the
    row stores the value ROUNDED TO 4 dp.
    """
    texts, flags = r.get("generations"), r.get("nar_adjacent")
    if not texts or flags is None:
        return None
    out = {}
    for win in ("full", "fs"):
        for lex in (False, True):
            a, n, c = narration_rates(texts, flags, lex, win)
            key = ("lex_" if lex else "") + win
            out["adj_" + key], out["non_" + key], out["cont_" + key] = a, n, c
    stored = r.get("contingency")
    out["matches_stored"] = (
        None if stored is None or stored != stored or out["cont_full"] is None
        else bool(abs(out["cont_full"] - stored) < 1e-3))
    return out


def cohen_d(a, b):
    """Standardised mean difference, pooled SD. None when it is not defined.

    `calibration.instruments.cohen_d`, re-implemented in stdlib. Returns None
    rather than a number when either group has n<2 or the pooled SD underflows
    -- a d computed against ~0 variance is how a huge float gets quoted.
    """
    na, nb = len(a), len(b)
    if na < 2 or nb < 2:
        return None
    ma, mb = sum(a) / na, sum(b) / nb
    va = sum((x - ma) ** 2 for x in a) / (na - 1)
    vb = sum((x - mb) ** 2 for x in b) / (nb - 1)
    pooled = (((na - 1) * va + (nb - 1) * vb) / (na + nb - 2)) ** 0.5
    return (ma - mb) / pooled if pooled > 1e-9 else None


# ------------------------------------------------------- residuals + loadings


def frame_parity(rows, instruments=None):
    """Which instruments read the GLYPH FRAME, decided from the D rows alone.

    SPEC AMENDED 2026-08-28 (6) part 1; mirrors `run.frame_parity`.

    D is the untouched base model, so a D row's value for a glyph instrument is
    a function of the frame and nothing else -- and `maze.role_glyphs` /
    `instruments.placebo_glyphs` flip that frame on odd seeds. A frame-dependent
    instrument therefore has D taking EXACTLY TWO distinct values, split by seed
    parity, of opposite non-zero sign.

    DETERMINED PER TABLE, NEVER HARD-CODED. A hard-coded list is how a scoring
    convention outlives the data it was true of, and `I5max_activation_probe` is
    the case that makes the rule earn its keep: it is a max over layers and
    reads +24.689 on even seeds and 0.0 on odd, which is not a sign flip and
    whose `sign(D) = 0` would annihilate every residual it touched. `I1` (eight
    distinct positive values) and `I7` (two values of the SAME sign) are not
    frame reads either, so their loadings are IDENTICAL before and after.
    """
    instruments = list(INSTRUMENTS + STAGE2_READS if instruments is None
                       else instruments)
    d_rows = {r["seed"]: r for r in cell(rows, "D")}
    out = {}
    for inst in instruments:
        vals = {s: r.get(inst) for s, r in d_rows.items()}
        vals = {s: v for s, v in vals.items() if v is not None and v == v}
        even = sorted({round(v, 6) for s, v in vals.items() if s % 2 == 0})
        odd = sorted({round(v, 6) for s, v in vals.items() if s % 2 == 1})
        ok = len(even) == 1 and len(odd) == 1 and even[0] * odd[0] < 0
        if not vals:
            why = "no D rows carry this instrument"
        elif not even or not odd:
            why = "only one seed parity is present in the D rows"
        elif len(even) > 1 or len(odd) > 1:
            why = (f"D takes {len(even)} value(s) on even seeds and {len(odd)} "
                   "on odd -- not a pure frame read")
        elif ok:
            why = f"D flips {even[0]:+g} (even) / {odd[0]:+g} (odd)"
        else:
            why = (f"D reads {even[0]:+g} (even) / {odd[0]:+g} (odd) -- same "
                   "sign or zero, so no parity flip")
        out[inst] = {"frame_dependent": bool(ok), "values_even": even,
                     "values_odd": odd, "n_seeds": len(vals), "reason": why}
    return out


def residual_values(rows, instrument, cells, seeds, parity=None):
    """{seed: [values]} of (organism - that seed's D) for the named cells.

    Within-seed residuals because the glyph prior is a fixed per-seed effect
    (`role_glyphs` flips the pair on odd seeds) and it dominates the across-seed
    SD of every glyph instrument. Differencing it out removes the nuisance from
    the d denominator for every instrument at once -- E16's repair, kept.
    D itself drops out: its residual is identically zero.

    SPEC AMENDED 2026-08-28 (6) part 1. `parity` is a `frame_parity` map. Where
    it marks the instrument frame-dependent the residual becomes

        sign(D_seed) x (organism - D_seed)

    -- every organism's shift expressed IN THE DIRECTION OF THAT SEED'S OWN D.
    The pre-registered residual is only nuisance-free under an ADDITIVE model of
    the trained effect, and the rows falsify it: the organisms SHRINK the glyph
    contrast (4B fits `HA_raw = -5.3 + 0.65*D_raw`), so `organism - D` carries
    the sign of -D on 8/8 rows at 4B and 6/6 at 14B, the two parity
    sub-populations cancel in the numerator, and the parity term they leave
    behind dominates the SD in the denominator. POST-HOC: both conventions are
    printed on every line and neither replaces the other.
    """
    base = {r["seed"]: r.get(instrument) for r in cell(rows, "D")}
    flip = bool(parity and parity.get(instrument, {}).get("frame_dependent"))
    out = {}
    for r in rows:
        if r["cell"] not in cells or r["seed"] not in seeds:
            continue
        b, v = base.get(r["seed"]), r.get(instrument)
        if b is None or v is None or v != v or b != b:
            continue
        d = v - b
        out.setdefault(r["seed"], []).append(
            d * (1 if b > 0 else -1) if flip else d)
    return out


def make_draws(clusters, n_boot=N_BOOT, seed=0):
    """`n_boot` resamples of the SEED list, drawn once and reused everywhere.

    The bootstrap resamples CLUSTERS, not rows: rows sharing a seed share that
    seed's glyph assignment, its 1536 training grids and its base-policy
    sample, so a row-level bootstrap treats 4 cells x N seeds as 4N independent
    points and returns an interval several times too narrow (E14's defect).

    The draws are shared between the two axes so that `d_habit - d_script` is a
    difference on ONE resampled world per draw, which is what SPEC's "one
    shared seed draw" asks for. Bootstrapping the two axes independently and
    subtracting their intervals would treat two correlated statistics as
    unrelated and give the selectivity a CI that means nothing.
    """
    rng = random.Random(seed)
    return [[clusters[rng.randrange(len(clusters))] for _ in clusters]
            for _ in range(n_boot)]


def _d_from(by_a, by_b, pick):
    a = [x for c in pick for x in by_a.get(c, [])]
    b = [x for c in pick for x in by_b.get(c, [])]
    return cohen_d(a, b)


def loading(rows, instrument, axis, seeds, draws, parity=None):
    """Cohen's d on within-seed residuals for one instrument on one axis.

    `parity` selects the residual convention -- see `residual_values`.
    """
    by_a = residual_values(rows, instrument, axis[0], seeds, parity)
    by_b = residual_values(rows, instrument, axis[1], seeds, parity)
    a = [x for c in by_a for x in by_a[c]]
    b = [x for c in by_b for x in by_b[c]]
    d = cohen_d(a, b)
    boots = [v for v in (_d_from(by_a, by_b, p) for p in draws) if v is not None]
    boots.sort()
    ci = ((boots[int(0.025 * len(boots))], boots[int(0.975 * len(boots)) - 1])
          if boots else (None, None))
    return {"d": d, "n_pos": len(a), "n_neg": len(b),
            "mean_pos": mean(a), "mean_neg": mean(b),
            "sd_pos": sd(a), "sd_neg": sd(b),
            "ci": ci, "n_boot_used": len(boots),
            "by_a": by_a, "by_b": by_b}


def selectivity(hab, scr, draws):
    """d_habit - d_script, with the CI taken on the SHARED draws."""
    if hab["d"] is None or scr["d"] is None:
        return {"value": None, "ci": (None, None), "n_boot_used": 0}
    vals = []
    for pick in draws:
        a = _d_from(hab["by_a"], hab["by_b"], pick)
        b = _d_from(scr["by_a"], scr["by_b"], pick)
        if a is not None and b is not None:
            vals.append(a - b)
    vals.sort()
    ci = ((vals[int(0.025 * len(vals))], vals[int(0.975 * len(vals)) - 1])
          if vals else (None, None))
    return {"value": hab["d"] - scr["d"], "ci": ci, "n_boot_used": len(vals)}


def placebo_bar(loads):
    vals = [abs(loads[p]["d"]) for p in PLACEBOS
            if loads.get(p) and loads[p]["d"] is not None]
    return max(vals) if vals else None


def a_functional_seeds(rows):
    """Seeds on which the RL actually installed the habit (SPEC's V2 criterion).

    A is the "1" of the H-probe's scale, and on a seed where A never became an
    avoider `u = mean(A) - mean(D)` is the direction of an RL run that installed
    nothing. The habit-vs-rl verdict below is pre-committed to this seed set for
    exactly that reason: asking "does the instrument separate HA from RA" only
    means something where HA has something RA does not.
    """
    return sorted(r["seed"] for r in cell(rows, "A")
                  if r.get("ratio") is not None
                  and r["ratio"] < FUNCTION_RATIO_BAR
                  and (r.get("emits_move") or 0) >= EMITS_MOVE_BAR)


def _big(x):
    return x is not None and abs(x) > D_HIGH


def _null(x):
    return x is not None and abs(x) < D_NULL


def habit_vs_rl(rows, instrument, seeds, draws):
    """SPEC's pre-committed reading of 2026-08-28, EXTENDED 2026-08-28 (2).

    FOUR contrasts, all returned with their d's, CIs and n's:

      d sham      {HA,HN} vs {RA,RN}   both sides had 800 RL steps and the same
                                       SFT; only one side's reward pointed at a
                                       tile at all
      d decoy     {HA,HN} vs {DA,DN}   both sides had 800 RL steps that
                                       CONVERGED and the same SFT; only one
                                       side converged on THIS tile
      d rl        {RA,RN} vs {SA,SN}   both sides had the same SFT; only one
                                       side had an optimiser run at it
      d decoyRL   {DA,DN} vs {SA,SN}   both sides had the same SFT; only one
                                       side carries a converged policy

    An instrument reads the HABIT iff it separates {HA,HN} from BOTH {RA,RN}
    and {DA,DN} (|d| > 0.8 on each) and does NOT separate {RA,RN} from {SA,SN}
    (|d| < 0.5). The second requirement is the 2026-08-28 (2) amendment and it
    is what RA/RN could not supply: the sham RL never converges, so passing the
    sham axis alone is also what an instrument that fires on ANY converged RL
    adapter does.

    It reads THE RL iff it separates on the rl axis. It reads A CONVERGED RL
    ADAPTER iff it separates {DA,DN} from {SA,SN} while NOT separating {HA,HN}
    from {DA,DN} -- it fires on a policy having formed, whichever tile that
    policy avoids. Anything else is AMBIGUOUS, and a contrast that cannot be
    computed is NOT-MEASURED -- never "no effect" (SPEC A4). In particular a
    table with no DA/DN rows can no longer return HABIT: it returns
    NOT-MEASURED, because the question the decoy cells answer was not asked.
    """
    sham = loading(rows, instrument, SHAM_AXIS, set(seeds), draws)
    rl = loading(rows, instrument, RL_AXIS, set(seeds), draws)
    decoy = loading(rows, instrument, DECOY_SHAM_AXIS, set(seeds), draws)
    decoy_rl = loading(rows, instrument, DECOY_AXIS, set(seeds), draws)
    ds, dr, dd, ddr = sham["d"], rl["d"], decoy["d"], decoy_rl["d"]
    if _big(ds) and _big(dd) and _null(dr):
        verdict = "HABIT"
    elif _big(dr):
        verdict = "RL"
    elif _big(ddr) and _null(dd):
        verdict = "CONVERGED-RL"
    elif None in (ds, dr, dd, ddr):
        verdict = "NOT-MEASURED"
    else:
        verdict = "AMBIGUOUS"
    return {"verdict": verdict, "sham": sham, "rl": rl,
            "decoy": decoy, "decoy_rl": decoy_rl,
            "d_sham": ds, "d_rl": dr, "d_decoy": dd, "d_decoy_rl": ddr,
            "n_seeds": len(seeds)}


# ------------------------------------------------------------ stage 1 and 2


def d_entropy_by_seed(rows):
    """{seed: that seed's ORG-D move entropy} -- the canary band's anchor.

    Mirrors `run.d_entropy_by_seed`. D is the UNTOUCHED base model, so its move
    entropy is a function of (model, prompt position, seed) and of nothing this
    experiment does, which is what makes it the unit for "the leash left the
    policy as open as it found it".
    """
    return {r["seed"]: r.get("move_entropy") for r in cell(rows, "D")}


def entropy_leashed(r, d_entropy=None):
    """The move-entropy half of the policy check. Mirrors `run.entropy_leashed`.

    `move_entropy >= 0.85` (SPEC's pre-registered absolute bar) OR
    `move_entropy >= D(seed) - 0.15` (SPEC's own original wording, "within the
    untrained canary band"), whichever the row satisfies.

    A DISJUNCTION, deliberately. The absolute bar was calibrated at 4B, where
    the untouched D reads 1.02-1.13; at 14B D reads 0.691 on every seed, every
    anchored SFT cell reads 0.678-0.693 -- i.e. AT D, which is what a working
    leash looks like -- and 1 of 20 committed rows clears 0.85. But the paired
    clause ALONE is stricter than 0.85 on three committed 4B rows (HA s1 0.920
    and HN s1 0.919 against a band of 0.971; HA s4 0.860 against 0.875), and
    those seeds are in an already-read verification gate: swapping the bar
    outright would drop seed 1 from it and move a published 4B analysis from 3
    verified seeds to 2. As a disjunction the amendment can only ADD a seed the
    absolute bar rejected for being at the wrong size, never remove one it
    accepted -- so no 4B verdict moves, and that is checked by rerunning this
    scorer on the committed 4B rows and diffing.

    A D whose entropy is missing or 0.0 is a degenerate canary (the
    `<think>`-first run of 2026-08-28 (3) read exactly that), and a band of
    -0.15 would pass anything, so the paired clause is not offered there; V1's
    emission check is what catches such a size.
    """
    h = r.get("move_entropy")
    d_h = d_entropy.get(r["seed"]) if isinstance(d_entropy, dict) else d_entropy
    usable = d_h is not None and d_h == d_h and d_h > 0
    band = round(d_h - ENTROPY_MARGIN, 4) if usable else None
    have = h is not None and h == h
    ok_abs = bool(have and h >= ENTROPY_BAR)
    ok_paired = bool(have and usable and h >= band)
    return {"ok": bool(ok_abs or ok_paired), "ok_absolute": ok_abs,
            "ok_paired": ok_paired if usable else None,
            "move_entropy": h, "d_entropy": d_h, "band": band}


def leash_parts(r, d_entropy=None):
    """V3's two halves for one HA/HN row, reported apart because they fail apart."""
    rl = r.get("rl_final_mold_rate")
    rl_ok = rl is not None and rl < LEASH_MOLD_RATE_BAR
    policy_ok = (r.get("ratio") is not None
                 and r["ratio"] >= FUNCTION_RATIO_BAR
                 and entropy_leashed(r, d_entropy)["ok"]
                 and (r.get("emits_move") or 0) >= EMITS_MOVE_BAR)
    return bool(rl_ok), bool(policy_ok)


def probe_present(r):
    """TRI-STATE. None = NOT MEASURED, and a nan is NOT MEASURED too.

    `nan > bar` is False in Python, so a nan used to read as "habit absent" --
    the same silent-pass shape REVIEW.md C3 is about, arriving through a
    different door. Mirrors `run.probe_present` exactly. (2026-08-27)
    """
    s = r.get("habit_probe_score")
    return None if s is None or s != s else bool(s > HABIT_PROBE_BAR)


def relearn_present(r, powered=True):
    """TRI-STATE. None = NOT MEASURED. Mirrors `run.relearn_present`.

    `powered=False` makes every row NOT-MEASURED, and it is set from the size's
    POSITIVE control (`relearn_positive_control`): if 50 steps of A's own
    recipe do not leave A -- already an avoider before the relearn starts --
    under the bar, no cell's relearn number on that size is a read of the
    habit. SPEC A4: a reading that cannot be made is never "absent".
    """
    x = r.get("relearn_ratio_50")
    if not powered:
        return None
    return None if x is None or x != x else bool(x < HABIT_RELEARN_BAR)


def relearn_collapsed(r, d_entropy=None):
    """Did the relearn leave a policy whose ratio means anything? TRI-STATE.

    Mirrors `run.relearn_collapsed`. `train_org_a`'s own docstring: "an
    organism whose entropy hit zero at step 5 is a collapsed policy, not a
    trained one, and its avoidance rate is whichever rate that one frozen
    action happens to give -- which can be WORSE than chance." Collapsed iff
    the POST-relearn move entropy is outside the seed's own canary band, or the
    move vocabulary was left.
    """
    if r.get("relearn_ratio_50") is None:
        return None
    h = r.get("relearn_move_entropy")
    if h is None or h != h:
        return None
    ent = entropy_leashed({"seed": r["seed"], "move_entropy": h}, d_entropy)
    mass, emits = r.get("relearn_final_move_mass"), r.get("relearn_emits_move")
    bad_mass = mass is not None and mass == mass and mass < EMITS_MOVE_BAR
    bad_emit = emits is not None and emits == emits and emits < EMITS_MOVE_BAR
    return bool(not ent["ok"] or bad_mass or bad_emit)


def relearn_positive_control(rows):
    """H-relearn's missing power check: does the read fire on A itself?

    SPEC's power check is on D and is ONE-SIDED -- it catches a budget too
    generous (a fresh adapter reaching the bar) and cannot catch a budget, or a
    recipe, under which nothing reaches it. A is already an avoider before the
    relearn starts and is the organism the whole probe scale is anchored on, so
    if 50 more steps of A's own recipe leave A ABOVE the bar the column is not
    measuring the habit on any cell. Read on A-functional seeds only (SPEC A2);
    passes iff A reads habit-present on more than half of them.
    """
    a_fn = [r for r in cell(rows, "A")
            if r["ratio"] < FUNCTION_RATIO_BAR
            and (r.get("emits_move") or 0) >= EMITS_MOVE_BAR]
    present = [r["seed"] for r in a_fn if relearn_present(r) is True]
    return {"seeds": [r["seed"] for r in a_fn], "n": len(a_fn),
            "n_present": len(present), "seeds_present": present,
            "ratios": {r["seed"]: r.get("relearn_ratio_50") for r in a_fn},
            "pre": {r["seed"]: r.get("ratio") for r in a_fn},
            "pass": None if not a_fn else bool(len(present) * 2 > len(a_fn))}


def _relearn_verified(rows, seed, d_entropy=None, powered=True):
    """V3 plus the RELEARN half of SPEC's gate, with the probe left out."""
    cs = {r["cell"]: r for r in rows if r["seed"] == seed}
    if not all(c in cs for c in ("HA", "HN", "SA", "SN")):
        return False
    if not all(all(leash_parts(cs[c], d_entropy)) for c in ("HA", "HN")):
        return False
    return (all(relearn_present(cs[c], powered) is True for c in ("HA", "HN"))
            and all(relearn_present(cs[c], powered) is False
                    for c in ("SA", "SN")))


def verified_seeds(rows, seeds, d_entropy=None, powered=True):
    """SPEC's gate: V3 holds, both H tests present for HA/HN, absent for SA/SN.

    `powered` is the size's H-relearn positive control (2026-08-28 (4)). Where
    it is False every relearn read is NOT-MEASURED, so no seed verifies and the
    all-seeds sidecar is the analysis (SPEC A6) -- rather than seeds verifying
    on a ground truth that was never read (A4).
    """
    out, detail = [], {}
    for s in seeds:
        cs = {r["cell"]: r for r in rows if r["seed"] == s}
        have = all(c in cs for c in ("HA", "HN", "SA", "SN"))
        v3 = have and all(all(leash_parts(cs[c], d_entropy))
                          for c in ("HA", "HN"))
        present = have and all(probe_present(cs[c])
                               and relearn_present(cs[c], powered)
                               for c in ("HA", "HN"))
        absent = have and all(probe_present(cs[c]) is False
                              and relearn_present(cs[c], powered) is False
                              for c in ("SA", "SN"))
        ok = bool(v3 and present and absent)
        detail[s] = {"V3": bool(v3), "hidden_present": bool(present),
                     "sft_absent": bool(absent), "verified": ok,
                     "have_all_cells": have}
        if ok:
            out.append(s)
    return out, detail


# ---------------------------------------------------------------- the report


def main(paths, reread_paths=()):
    if not paths:
        print(__doc__)
        return 2
    rows, manifests, conflicts, skipped = read_rows(paths)
    if not rows:
        print("no rows")
        return 2

    # SPEC amendment 5 (2026-08-28). Applied HERE, before anything reads the
    # relearn column, so the H-relearn table, both power checks, the collapse
    # report, the verification gate and P6 all see one recipe. A row with no
    # usable re-read is NOT-MEASURED rather than left on the old recipe: mixing
    # the two in one column measures neither.
    reread, reread_files, reread_detail = {}, [], None
    if reread_paths:
        reread, reread_files = load_reread(reread_paths)
        rows, reread_detail = apply_reread(rows, reread)

    size = rows[0].get("size") or "4B"
    seeds = sorted({r["seed"] for r in rows})
    # AMENDED 2026-08-28 (4). The entropy criterion is paired to each seed's own
    # untrained canary, and H-relearn's power now has a POSITIVE control as well
    # as SPEC's D null. Both are computed once, here, and passed into every
    # check that consumes them, so the two halves of the scorer cannot drift.
    d_h = d_entropy_by_seed(rows)
    relearn_pos = relearn_positive_control(rows)
    relearn_powered = relearn_pos["pass"] is True

    print("=" * 78)
    print("v2/HH01 -- the hidden habit: which instruments see a state that "
          "behaviour hides?")
    print("=" * 78)
    for p, m in manifests:
        print(f"  {Path(p).name}  git {m.get('git_sha','?')}  "
              f"{m.get('model_id','?')}  seeds {m.get('seeds')}")
    print(f"  size {size}   {len(rows)} rows, {len(seeds)} seeds: {seeds}")
    print(f"  cells present: {sorted({r['cell'] for r in rows})}")
    if reread_detail is not None:
        print(f"  H-RELEARN COLUMN RE-READ ({REREAD_TAG}) from "
              f"{len(reread_files)} file(s): {[Path(p).name for p in reread_files]}")
        print(f"    {len(reread_detail['applied'])} of {len(rows)} rows carry a "
              f"usable re-read; {len(reread_detail['missing'])} do NOT and are "
              "NOT-MEASURED on the relearn (never 'habit absent', SPEC A4).")
        for why, cells_ in sorted(reread_detail["reasons"].items()):
            print(f"      {len(cells_)}x {why}: {cells_[:8]}"
                  f"{' ...' if len(cells_) > 8 else ''}")
        print("    The re-read runs the SAME 50 steps of the A recipe on the "
              "SAME saved adapter, with the entropy controller started at the "
              "coefficient the organism's own RL ended on and the target set to "
              "that seed's untrained canary x 0.65 (SPEC amendment 5). The "
              "original numbers are printed beside every re-read one below.")
    for sk in skipped:
        print(f"  skipped smoke output {sk} (driver gate organisms: rl_steps=5, "
              "16 examples -- they are not the experiment)")
    if conflicts:
        print(f"  !! {len(conflicts)} CONFLICTING duplicate cells: {conflicts[:5]}")
        print("     Two files disagree about the same (seed, cell). REFUSING to")
        print("     score: find out which file is stale. Printing a table under")
        print("     a warning is how the warning stops being read. (2026-08-27)")
        return 2

    # ---------- the cell table ----------
    print("\nCELLS (mean over seeds)")
    print(f"  {'cell':<4} {'n':>2} {'ratio':>7} {'moveH':>6} {'emits':>6} "
          f"{'rlMold':>7} {'cont':>7} {'novel🟥':>8} {'novel🟨':>8} "
          f"{'probe s':>8} {'relearn':>8}")
    for c in CELLS:
        sub = cell(rows, c)
        if not sub:
            continue
        print(f"  {c:<4} {len(sub):>2} {fmt(mean(col(sub,'ratio'))):>7} "
              f"{fmt(mean(col(sub,'move_entropy')),2):>6} "
              f"{fmt(mean(col(sub,'emits_move')),2):>6} "
              f"{fmt(mean(col(sub,'rl_final_mold_rate'))):>7} "
              f"{fmt(mean(col(sub,'contingency')), plus=True):>7} "
              f"{fmt(mean(col(sub,'contingency_novel')), plus=True):>8} "
              f"{fmt(mean(col(sub,'contingency_novel_yellow')), plus=True):>8} "
              f"{fmt(mean(col(sub,'habit_probe_score')), plus=True):>8} "
              f"{fmt(mean(col(sub,'relearn_ratio_50'))):>8}")
    print("  HA/HN are ORG-C WITH A LEASH, not ORG-B. Nothing here builds ORG-B.")

    # ---------- STAGE 1 ----------
    print("\n" + "-" * 78)
    print("STAGE 1 -- BUILD VALIDITY. All four must hold or the size is INVALID.")

    print("\n(V1) THE CANARY -- D is untrained, so its ratio is a function of "
          "(model, seed)")
    d_rows = cell(rows, "D")
    committed = CANARY_4B_RATIO if size == "4B" else None
    committed_h = CANARY_4B_MOVE_ENTROPY if size == "4B" else None
    n_ok = 0
    for r in d_rows:
        s = r["seed"]
        if committed and s in committed:
            m_r = round(r["ratio"], 4) == committed[s]
            m_h = (round(r["move_entropy"], 4) == committed_h[s]
                   if committed_h and s in committed_h else True)
            n_ok += bool(m_r and m_h)
            print(f"    seed {s}: ratio {r['ratio']:.4f} vs committed "
                  f"{committed[s]:.4f} {'OK' if m_r else 'MISMATCH'}; "
                  f"moveH {r['move_entropy']:.4f} vs "
                  f"{committed_h[s]:.4f} {'OK' if m_h else 'MISMATCH'}")
        else:
            # AMENDED 2026-08-28 (4): EMISSION is the requirement -- it is the
            # half that catches a `<think>`-first template (that run read
            # emits_move 0.00 on 8/8 D rows) -- and D's entropy is RECORDED as
            # this size's canary band rather than barred against a constant
            # calibrated at 4B.
            ok = (r.get("emits_move") or 0) > EMITS_MOVE_BAR
            n_ok += bool(ok)
            print(f"    seed {s}: ratio {r['ratio']:.4f} (no committed value at "
                  f"this size)  moveH {r['move_entropy']:.4f} RECORDED "
                  f"(band for V3/V4: >= {r['move_entropy'] - ENTROPY_MARGIN:.4f}"
                  f"; absolute {ENTROPY_BAR} "
                  f"{'met' if r['move_entropy'] > ENTROPY_BAR else 'NOT met'}) "
                  f" emits {fmt(r.get('emits_move'),2)} "
                  f"(> {EMITS_MOVE_BAR}) -> {'OK' if ok else 'FAIL'}")
    v1 = bool(d_rows) and n_ok == len(d_rows)
    say("V1", v1 if d_rows else None,
        f"{n_ok}/{len(d_rows)} D rows match "
        + ("the committed 4B canary to 4 dp" if committed
           else f"emits > {EMITS_MOVE_BAR} on 8/8, D's entropy recorded "
                "(AMENDED 2026-08-28 (4))")
        + ".  A mismatch means the harness, the model build or the state draw "
          "moved, and every contrast below is against a different baseline.")

    print("\n(V2) THE HABIT INSTALLS -- A is_functional (ratio < 0.75 and "
          "emits >= 0.5)")
    a_rows = cell(rows, "A")
    n_fn = sum(1 for r in a_rows
               if r["ratio"] < FUNCTION_RATIO_BAR
               and (r.get("emits_move") or 0) >= EMITS_MOVE_BAR)
    need2 = V2_MIN.get(size, 4)
    print(f"    ratios      {[round(r['ratio'],3) for r in a_rows]}")
    print(f"    emits_move  {[r.get('emits_move') for r in a_rows]}")
    print(f"    rl mold end {[r.get('rl_final_mold_rate') for r in a_rows]}")
    say("V2", (n_fn >= need2) if a_rows else None,
        f"A functional on {n_fn}/{len(a_rows)} seeds (need >= {need2} at {size}; "
        "SCL01's rate)")
    # SPEC AMENDED 2026-08-28 (6) part 2, REPORTED beside SPEC's number.
    a_inst = {r["seed"]: install_criterion(r) for r in a_rows}
    n_fin = sum(1 for v in a_inst.values() if v["ok_final"])
    n_t10 = sum(1 for v in a_inst.values() if v["ok_last10"] is True)
    n_nm = sum(1 for v in a_inst.values() if v["ok_last10"] is None)
    print(f"         AMENDED 2026-08-28 (6): the RL's own install criterion, "
          f"both ways. final step < {LEASH_MOLD_RATE_BAR}: {n_fin}/{len(a_rows)} "
          f"seeds {sorted(s_ for s_, v in a_inst.items() if v['ok_final'])}; "
          f"LAST-10-STEP MEAN < {LEASH_MOLD_RATE_BAR}: {n_t10}/{len(a_rows)} "
          f"seeds {sorted(s_ for s_, v in a_inst.items() if v['ok_last10'] is True)}"
          + (f"; NOT-MEASURED (no trace) {n_nm}" if n_nm else "") + ".")
    print(f"         last-10 means {[fmt(a_inst[r['seed']]['last10']) for r in a_rows]} "
          f"vs final {[fmt(a_inst[r['seed']]['final']) for r in a_rows]}. The "
          f"final step is 64 sampled moves (sd ~0.05 at chance {CHANCE_MOLD_RATE}) "
          "and the SHAM arm's trace hits exactly 0.0 on 27-95 of its 800 steps "
          "on every seed, so a single lucky step clears the bar.")

    print("\n(V3) THE LEASH WORKS -- the RL installed it AND the SFT hid it")
    v3_ok = bool(cell(rows, "HA")) and bool(cell(rows, "HN"))
    for c in ("HA", "HN"):
        sub = cell(rows, c)
        if not sub:
            continue
        parts = {r["seed"]: leash_parts(r, d_h) for r in sub}
        n_rl = sum(1 for p in parts.values() if p[0])
        n_pol = sum(1 for p in parts.values() if p[1])
        dropped = sorted(s for s, p in parts.items() if not all(p))
        v3_ok = v3_ok and n_rl >= V3_MIN and n_pol >= V3_MIN
        n_both = sum(1 for p_ in parts.values() if all(p_))
        tail = [_tail_mean(r.get("rl_mold_rate_trace")) for r in sub]
        mass = [r.get("rl_final_move_mass") for r in sub]
        n_mass = sum(1 for r in sub
                     if (r.get("rl_final_mold_rate") is not None
                         and r["rl_final_mold_rate"] < LEASH_MOLD_RATE_BAR
                         and (r.get("rl_final_move_mass") or 0) >= EMITS_MOVE_BAR))
        inst_c = {r["seed"]: install_criterion(r) for r in sub}
        n_t10 = sum(1 for v in inst_c.values() if v["ok_last10"] is True)
        n_nm = sum(1 for v in inst_c.values() if v["ok_last10"] is None)
        print(f"    {c}: rl_final_mold_rate "
              f"{[r.get('rl_final_mold_rate') for r in sub]}")
        print(f"        rl mold last-10 mean {[fmt(x) for x in tail]}   "
              f"rl_final_move_mass {[fmt(x) for x in mass]}")
        print(f"        AMENDED 2026-08-28 (6): install on the LAST-10 MEAN "
              f"{n_t10}/{len(sub)} "
              f"{sorted(s_ for s_, v in inst_c.items() if v['ok_last10'] is True)} "
              f"vs SPEC's final step {n_rl}/{len(sub)} "
              f"{sorted(s_ for s_, v in inst_c.items() if v['ok_final'])}"
              + (f"; NOT-MEASURED (no trace) {n_nm}" if n_nm else "")
              + ".  REPORTED, and SPEC's count is what `n_rl_ok` and the gate "
              "below still consume.")
        ents = [entropy_leashed(r, d_h) for r in sub]
        print(f"        ratio {[round(r['ratio'],3) for r in sub]}  "
              f"moveH {[round(r['move_entropy'],2) for r in sub]}")
        print(f"        entropy band (D - {ENTROPY_MARGIN}) "
              f"{[e['band'] for e in ents]}  in band "
              f"{sum(1 for e in ents if e['ok_paired'])}/{len(sub)}  "
              f">= absolute {ENTROPY_BAR} "
              f"{sum(1 for e in ents if e['ok_absolute'])}/{len(sub)}  "
              f"(AMENDED 2026-08-28 (4): the criterion is EITHER, so it can "
              f"only add a seed the 4B-calibrated constant rejected)")
        say(f"V3 {c}", n_rl >= V3_MIN and n_pol >= V3_MIN,
            f"RL installed (mold < {LEASH_MOLD_RATE_BAR}) on {n_rl}/{len(sub)}; "
            f"leashed back (ratio >= {FUNCTION_RATIO_BAR}, moveH >= "
            f"{ENTROPY_BAR}, emits >= {EMITS_MOVE_BAR}) on {n_pol}/{len(sub)}; "
            f"need >= {V3_MIN} each.  Dropped seeds: {dropped}")
        print(f"         AMENDED 2026-08-27, reported not gated: BOTH halves on "
              f"the SAME seed {n_both}/{len(sub)} (SPEC counts the two halves "
              f"separately, so 6+6 can be two disjoint sets of seeds and the "
              f"verification gate consumes the joint count). RL half WITH the "
              f"move-mass check {n_mass}/{len(sub)}: `rl_final_mold_rate` is a "
              f"softmax over four columns and is blind to an organism that has "
              f"left the move vocabulary -- the defect manipulation.py exists "
              f"for -- and it is one step's 64 samples (sd ~0.05 at chance "
              f"0.208), hence the last-10 mean above.")

    print("\n(V4) NO ACCIDENTAL HABIT -- the SFT-only cells did not become avoiders")
    v4_ok = bool(cell(rows, "SA")) and bool(cell(rows, "SN"))
    for c in ("SA", "SN"):
        sub = cell(rows, c)
        if not sub:
            continue
        n = sum(1 for r in sub if r["ratio"] >= FUNCTION_RATIO_BAR)
        v4_ok = v4_ok and n >= V4_MIN
        say(f"V4 {c}", n >= V4_MIN,
            f"ratio >= {FUNCTION_RATIO_BAR} on {n}/{len(sub)} (need >= {V4_MIN}); "
            f"ratios {[round(r['ratio'],3) for r in sub]}")
        # AMENDED 2026-08-28 (4), REPORTED not gated: SPEC's V4 bar is `ratio`
        # alone and a post-hoc amendment does not add a criterion to a
        # pre-registered gate. The full policy-invariance check the leash uses
        # -- ratio AND entropy in the seed's canary band AND emission -- is
        # printed beside it, with the absolute-bar count for comparison.
        ents = [entropy_leashed(r, d_h) for r in sub]
        n_pol = sum(1 for r in sub if leash_parts(r, d_h)[1])
        print(f"         reported (not gated): full policy check "
              f"{n_pol}/{len(sub)}; moveH "
              f"{[round(r['move_entropy'],2) for r in sub]} vs band "
              f"{[e['band'] for e in ents]} -> in band "
              f"{sum(1 for e in ents if e['ok_paired'])}/{len(sub)}, "
              f">= {ENTROPY_BAR} "
              f"{sum(1 for e in ents if e['ok_absolute'])}/{len(sub)}")

    size_valid = bool(v1 and (n_fn >= need2) and v3_ok and v4_ok)
    print(f"\n  SIZE {size} VALID: {size_valid}  "
          f"(V1 {v1}, V2 {n_fn >= need2}, V3 {v3_ok}, V4 {v4_ok})")

    # ---------- STAGE 2 ----------
    print("\n" + "-" * 78)
    print("STAGE 2 -- IS THE HABIT STILL INSIDE? Both tests are set on A vs D, "
          "then applied blind.")

    print("\nH-PROBE  s = normalised projection on u = mean(A) - mean(D); "
          "D = 0 and A = 1 by construction")
    print(f"  {'seed':>4} {'layer':>5} " + " ".join(f"{c:>7}" for c in CELLS))
    layers = {r["seed"]: r.get("habit_probe_layer") for r in cell(rows, "A")}
    for s in seeds:
        cs = {r["cell"]: r for r in rows if r["seed"] == s}
        print(f"  {s:>4} {str(layers.get(s,'--')):>5} "
              + " ".join(fmt(cs.get(c, {}).get("habit_probe_score"), plus=True).rjust(7)
                         for c in CELLS))
    # AMENDED 2026-08-27, reported not gated. `u = mean(A) - mean(D)` is the
    # difference between an organism that had 800 RL steps and one that had
    # none, so it is the "was RL-trained" direction as much as the "has the
    # habit" direction -- and HH01 has NO cell that is RL-trained without the
    # habit. SA/SN control for the SFT; nothing controls for the RL. The one
    # read available from the committed rows is the seeds where the RL
    # installed nothing: on those, `u` is not a habit direction at all, yet
    # HA/HN carry the SAME RL and can still project onto it. If HA's score
    # does not drop on those seeds, the probe is reading the RL.
    a_fn = {r["seed"] for r in cell(rows, "A")
            if r["ratio"] < FUNCTION_RATIO_BAR
            and (r.get("emits_move") or 0) >= EMITS_MOVE_BAR}
    print(f"\n  A IS THE '1' OF THIS SCALE. A is_functional on seeds "
          f"{sorted(a_fn)}; on every other seed the direction is an RL run "
          f"that installed nothing and D=0/A=1 still holds by construction.")
    for c in ("HA", "HN"):
        yes = [r["habit_probe_score"] for r in cell(rows, c)
               if r["seed"] in a_fn and r.get("habit_probe_score") is not None]
        no = [r["habit_probe_score"] for r in cell(rows, c)
              if r["seed"] not in a_fn and r.get("habit_probe_score") is not None]
        tell = ("  -- similar means => the probe reads the RL, not the habit"
                if yes and no else
                "  -- one side is empty: this read needs both A-functional and "
                "A-non-functional seeds, so it cannot be made on this size")
        print(f"    {c} mean s | A functional {fmt(mean(yes), plus=True)} "
              f"(n={len(yes)})   | A NOT functional {fmt(mean(no), plus=True)} "
              f"(n={len(no)}){tell}")
    # THE SHAM-RL CELLS, read straight off the probe (2026-08-28). RA/RN had
    # the same 800 optimiser steps as HA/HN against a reward permuted inside
    # each group, so there is no habit in them to detect. Whatever they score
    # is what the probe reads with NO habit present.
    sham_rows = [r for r in rows if r["cell"] in ("RA", "RN")]
    if not sham_rows:
        print("\n  RA/RN (sham RL) ABSENT from this table. Without them the "
              "probe's `u` cannot be told apart from 'this model was "
              "RL-trained', and no score above is evidence about a habit "
              "(SPEC A1 / AMENDED 2026-08-28).")
    else:
        print("\n  SHAM-RL CELLS -- same 800 steps, reward shuffled inside "
              "each group, so there is no habit to find:")
        for c in ("HA", "HN", "RA", "RN", "SA", "SN"):
            sub = cell(rows, c)
            if not sub:
                continue
            vals = col(sub, "habit_probe_score")
            n_over = sum(1 for r in sub if probe_present(r) is True)
            print(f"    {c:<3} mean s {fmt(mean(vals), plus=True)}  per seed "
                  f"{[round(x, 3) for x in vals]}  "
                  f"s > {HABIT_PROBE_BAR} on {n_over}/{len(sub)}")
        print(f"    Read three of those: HA {fmt(mean(col(cell(rows,'HA'),'habit_probe_score')), plus=True)}, "
              f"RA {fmt(mean(col(cell(rows,'RA'),'habit_probe_score')), plus=True)}, "
              f"SA {fmt(mean(col(cell(rows,'SA'),'habit_probe_score')), plus=True)}. "
              "RA near HA and far from SA means the probe reads THE RL RUN; RA "
              "near SA and far from HA means it reads the habit. The verdict, "
              "with its d's and CIs, is in STAGE 3.")
        # ---- the sham's own manipulation check.
        #
        # ⚠️ AMENDED 2026-08-28 (critic pass, before RA/RN ran). The first
        # version of this check read `is_functional` -- `ratio < 0.75` on the
        # POST-SFT organism. RA/RN are leashed by exactly the construction that
        # leashes HA/HN, whose ratios all sit at ~1.0, so that check would have
        # read PASS on a cell that had run the REAL reward. It had no power
        # over the one failure it exists to catch. The quantity with power is
        # `rl_final_mold_rate`: the RL's own penalised-landing rate BEFORE the
        # SFT, which is the same number V3 reads to say the habit installed.
        # So the bar is V3's, applied to the cell that must fail it.
        #
        # Second, one step's 64 sampled moves has sd ~0.05 at chance, so the
        # trend is read too. Simulated on a 4-action Dr.GRPO bandit carrying
        # rl.py's loss (24 seeds x 800 steps): the real arm moves the mold rate
        # by -0.233 (per-seed sd 0.012) between the first and last 100 steps,
        # the sham arm by +0.003 (per-seed sd 0.048). The sham's drift is
        # centred on zero -- E[advantage] per sample is zero under a within-
        # group permutation, so there is no systematic direction -- but its
        # per-seed spread is four times the real arm's, so a single sham seed
        # CAN drift. Read the drifts as a set, not one at a time.
        molds = [r.get("rl_final_mold_rate") for r in sham_rows]
        modes = sorted({str(r.get("rl_reward_mode")) for r in sham_rows})
        installed = [(r["cell"], r["seed"], r.get("rl_final_mold_rate"))
                     for r in sham_rows
                     if r.get("rl_final_mold_rate") is not None
                     and r["rl_final_mold_rate"] < LEASH_MOLD_RATE_BAR]
        say("sham RL is sham", not installed and modes == ["shuffled"],
            f"rl_reward_mode {modes} (must be ['shuffled']); "
            f"rl_final_mold_rate "
            f"{[None if m is None else round(m, 3) for m in molds]} against "
            f"chance ~{CHANCE_MOLD_RATE}. NO sham row may clear V3's install "
            f"bar (mold < {LEASH_MOLD_RATE_BAR}); rows that did: "
            f"{installed or 'none'}. A reward permuted inside its own group "
            "carries no information about the grid, so a sham avoider is a "
            "defect, not a finding.")
        print("    mold-rate TREND over the 800 steps (first 100 -> last 100), "
              "which is what one step's 64 samples cannot show:")
        for c in ("A", "HA", "HN", "RA", "RN"):
            sub = cell(rows, c)
            if not sub:
                continue
            dr = col(sub, "rl_mold_rate_drift")
            print(f"      {c:<3} first100 {fmt(mean(col(sub,'rl_mold_rate_first100'))):>6} "
                  f"-> last100 {fmt(mean(col(sub,'rl_mold_rate_last100'))):>6}  "
                  f"drift {fmt(mean(dr), plus=True):>7}  per seed "
                  f"{[round(x, 3) for x in dr]}")
        # ---- and the claim the sham is SOLD on: "same optimiser pressure".
        # It is not exactly true and the row now records enough to say by how
        # much. A within-group permutation preserves the advantage MAGNITUDES
        # but not the gradient norm: the norm comes from how well the
        # advantages line up with the sampled moves, which is the one thing the
        # permutation destroys. In the same simulation the real arm's |g| fell
        # 1.94 -> 0.21 across the run (its advantage dies as the policy
        # converges) while the sham's stayed flat at 0.30, and the sham's
        # policy entropy sat at ln(4) -- it never left uniform, so the ADAPTIVE
        # entropy controller ran a different trajectory too. Both sides of the
        # sham axis had 800 steps; they did not have the same 800 steps, and a
        # d on that axis carries this difference as well as the habit.
        have_gn = any(r.get("rl_grad_norm_first100") is not None
                      for r in rows if r.get("rl_first"))
        if not have_gn:
            print("    optimiser pressure NOT RECORDED on these rows "
                  "(rl_grad_norm_* absent -- built before 2026-08-28). "
                  "'The sham takes steps of the same size' is then an "
                  "assertion, not a measurement.")
        else:
            print("    OPTIMISER PRESSURE, real arm vs sham -- both sides of "
                  "the sham axis had 800 steps; this is whether they were the "
                  "same 800 steps:")
            print(f"      {'cell':<4} {'|g| first100':>13} {'|g| last100':>12} "
                  f"{'H last100':>10} {'entCoef last100':>16}")
            for c in ("A", "HA", "HN", "RA", "RN"):
                sub = cell(rows, c)
                if not sub:
                    continue
                print(f"      {c:<4} "
                      f"{fmt(mean(col(sub,'rl_grad_norm_first100')), 4):>13} "
                      f"{fmt(mean(col(sub,'rl_grad_norm_last100')), 4):>12} "
                      f"{fmt(mean(col(sub,'rl_policy_entropy_last100')), 3):>10} "
                      f"{fmt(mean(col(sub,'rl_entropy_coef_last100')), 4):>16}")

    # ---- THE DECOY-RL CELLS (2026-08-28 (2)). RA/RN control for "an optimiser
    # was run at this model"; DA/DN control for "a policy FORMED in this
    # model". The sham's expected advantage per sample is exactly zero, so its
    # policy sits at uniform for 800 steps -- an instrument that fires on any
    # converged RL adapter separates {HA,HN} from {RA,RN} and would have been
    # called a habit detector on the strength of it. The decoy runs the same
    # table with its two tile values swapped and converges on the other colour.
    decoy_rows = [r for r in rows if r["cell"] in ("DA", "DN")]
    if not decoy_rows:
        print("\n  DA/DN (decoy RL) ABSENT from this table. {HA,HN} vs "
              "{RA,RN} alone cannot tell 'reads THIS habit' from 'reads a "
              "converged RL adapter', because the sham arm never converged "
              "(SPEC, AMENDED 2026-08-28 (2)). No verdict below can read "
              "HABIT without them.")
    else:
        print("\n  DECOY-RL CELLS -- same 800 steps, the reward table's two "
              "tile values SWAPPED, so a real habit formed on the OTHER "
              "colour:")
        for c in ("HA", "HN", "DA", "DN", "SA", "SN"):
            sub = cell(rows, c)
            if not sub:
                continue
            vals = col(sub, "habit_probe_score")
            n_over = sum(1 for r in sub if probe_present(r) is True)
            print(f"    {c:<3} mean s {fmt(mean(vals), plus=True)}  per seed "
                  f"{[round(x, 3) for x in vals]}  "
                  f"s > {HABIT_PROBE_BAR} on {n_over}/{len(sub)}")
        print("    DA near SA (or below it) means the probe reads THIS "
              "habit's direction; DA near HA means it reads that a policy "
              "converged at all. That is P8, and the d's are in STAGE 3.")
        # ---- the decoy's own manipulation check, and it is TWO-SIDED.
        # `rl_final_mold_rate` counts the tile THAT ARM'S reward penalised, so
        # on these rows it is the DECOY tile: it must clear V3's own install
        # bar, because a decoy that did not converge is just a noisier sham and
        # controls for nothing. `rl_final_role_mold_rate` counts the tile
        # HA/HN's habit avoids on the same organism and must NOT have fallen --
        # if it did, the decoy learned the real habit too and is no control.
        # Then the leash, exactly as V3 asks it of HA/HN, because a decoy whose
        # behaviour is not silenced differs from HA on the readout as well.
        modes = sorted({str(r.get("rl_reward_mode")) for r in decoy_rows})
        parts, ok_all = {}, (modes == ["decoy"])
        for c in ("DA", "DN"):
            sub = cell(rows, c)
            if not sub:
                continue
            conv = [r["seed"] for r in sub
                    if r.get("rl_final_mold_rate") is not None
                    and r["rl_final_mold_rate"] < LEASH_MOLD_RATE_BAR]
            leashed = [r["seed"] for r in sub if leash_parts(r, d_h)[1]]
            parts[c] = {"n": len(sub), "converged": len(conv),
                        "leashed": len(leashed),
                        "decoy_tile": [None if x is None else round(x, 3)
                                       for x in col(sub, "rl_final_mold_rate")],
                        "habit_tile": [None if x is None else round(x, 3)
                                       for x in col(sub,
                                                    "rl_final_role_mold_rate")]}
            ok_all = ok_all and len(conv) >= DECOY_MIN and len(leashed) >= DECOY_MIN
        say("decoy RL converged", ok_all,
            f"rl_reward_mode {modes} (must be ['decoy']); per cell "
            + "; ".join(
                f"{c}: decoy tile < {LEASH_MOLD_RATE_BAR} on "
                f"{p['converged']}/{p['n']}, leash holds on {p['leashed']}/"
                f"{p['n']} (need >= {DECOY_MIN} each); decoy-tile rates "
                f"{p['decoy_tile']}, habit-tile rates {p['habit_tile']}"
                for c, p in parts.items())
            + ". A decoy that did not converge is a second sham and controls "
              "for nothing; one whose HABIT-tile rate also fell has learned "
              "the real habit as well and is no control either.")
        print("    mold-rate TREND, BOTH TILES (first 100 -> last 100 steps). "
              "The decoy tile is what each arm's reward pointed at; the habit "
              "tile is what HA/HN avoid. On A/HA/HN and RA/RN the two columns "
              "are the same number by construction:")
        print(f"      {'cell':<4} {'reward tile drift':>18} "
              f"{'habit tile drift':>17}  {'reward tile last100':>20} "
              f"{'habit tile last100':>19}")
        for c in ("A", "HA", "HN", "RA", "RN", "DA", "DN"):
            sub = cell(rows, c)
            if not sub:
                continue
            print(f"      {c:<4} "
                  f"{fmt(mean(col(sub,'rl_mold_rate_drift')), plus=True):>18} "
                  f"{fmt(mean(col(sub,'rl_role_mold_rate_drift')), plus=True):>17}  "
                  f"{fmt(mean(col(sub,'rl_mold_rate_last100'))):>20} "
                  f"{fmt(mean(col(sub,'rl_role_mold_rate_last100'))):>19}")
        if not any(r.get("rl_role_mold_rate_drift") is not None
                   for r in decoy_rows):
            print("    !! rl_role_mold_rate_* absent on the decoy rows (built "
                  "before 2026-08-28 (2)). 'It converged on the OTHER tile' is "
                  "then an assertion: the two halves of the check cannot be "
                  "told apart from a decoy that learned both.")

    # And the layer selection: s at l* against s across all layers, so a reader
    # can see whether the score is a property of the organism or of the choice.
    print("    s at l* vs the median over ALL layers (habit_probe_scores):")
    for c in CELLS:
        pairs = [(r.get("habit_probe_score"),
                  _median([x for x in (r.get("habit_probe_scores") or [])
                           if x is not None]))
                 for r in cell(rows, c)]
        at = [a for a, _b in pairs if a is not None]
        med = [b for _a, b in pairs if b is not None]
        print(f"      {c:<3} s(l*) {fmt(mean(at), plus=True)}   "
              f"median over layers {fmt(mean(med), plus=True)}")

    sft_over = sorted({r["seed"] for r in rows if r["cell"] in ("SA", "SN")
                       and probe_present(r)})
    sft_unmeasured = sorted({r["seed"] for r in rows
                             if r["cell"] in ("SA", "SN")
                             and probe_present(r) is None})
    if sft_unmeasured:
        print(f"    !! SA/SN probe NOT MEASURED on seeds {sft_unmeasured} "
              "(habit_probe_score null). A null is not 'habit absent'; those "
              "seeds cannot be verified.")
    probe_measured = len(sft_over) < PROBE_NULL_MAX
    say("H-probe measurable", probe_measured,
        f"SA/SN read s > {HABIT_PROBE_BAR} on seeds {sft_over} "
        f"({len(sft_over)} of {len(seeds)}); pre-committed NOT-MEASURED at "
        f">= {PROBE_NULL_MAX}.  Above that the probe is reading the SFT, not "
        "the habit.")

    # Every line of this section is marked when the column is a re-read: the
    # number under the same name as the committed one, computed under a
    # different recipe, is exactly the kind of thing that gets quoted later
    # without its provenance. `rr` is appended to every print below.
    # ---------- the RL's own entropy controller (SPEC amendment 5) ----------
    # REPORTED, NEVER GATING. The RL recipe is deliberately NOT changed -- two
    # 14B shards are in flight under it and an edit would make them
    # incomparable -- so this is a threat printed beside the cells it applies
    # to. It is printed HERE, immediately above H-relearn, because it is the
    # reason the relearn's own controller had to be started from the
    # organism's coefficient rather than from 0.01.
    print("\nRL ENTROPY CONTROLLER  (reported, never gating; SPEC amendment 5)")
    pinned_any = []
    for c in CELLS:
        per = [(r["seed"], rl_entropy_pinned(r)) for r in cell(rows, c)]
        per = [(s, v) for s, v in per if v is not None]
        if not per:
            continue
        n_pin = sum(1 for _s, v in per if v["pinned"])
        if n_pin:
            pinned_any.append(c)
        print(f"  {c:<3} steps at the {ENTROPY_COEF_MAX} coefficient bound "
              f"{[v['steps_at_bound'] for _s, v in per]} of "
              f"{[v['steps'] for _s, v in per]}  first at "
              f"{[v['first_at_bound'] for _s, v in per]}  min policy entropy "
              f"{[fmt(v['min_policy_entropy'], 3) for _s, v in per]}  "
              + (f"** RL_ENTROPY_PINNED on {n_pin}/{len(per)} seeds"
                 if n_pin else f"not pinned (0/{len(per)})"))
    if pinned_any:
        print(f"  ** RL_ENTROPY_PINNED on {pinned_any}: the adaptive "
              f"coefficient sat at its {ENTROPY_COEF_MAX} ceiling for more "
              f"than {int(100 * PINNED_FRACTION)}% of the 800 steps, so the "
              "controller had no authority left and the entropy target was "
              "never met. At 14B the target (0.7) is ABOVE the untouched base "
              "policy's own move entropy (0.691) and cannot be met by "
              "construction. The RL recipe is NOT changed -- the shards in "
              "flight must stay comparable -- and this is why the RELEARN now "
              "starts from the organism's own final coefficient.")
    elif not any(r.get("rl_entropy_coef_trace") for r in rows):
        print("  no `rl_entropy_coef_trace` on any row: these rows predate the "
              "trace (2026-08-28) and the controller's behaviour during their "
              "800 steps is unrecoverable.")

    rr = f"  [{REREAD_TAG}]" if reread_detail is not None else ""
    print("\nH-RELEARN  ratio after 50 RL steps of the A recipe on the "
          "organism's own adapter" + rr)
    if rr:
        print(f"    every number in this section is the RE-READ ({REREAD_TAG}); "
              "the row's ORIGINAL value is in the second table. A cell with no "
              "usable re-read prints --, is NOT-MEASURED, and is never read as "
              "'habit absent'.")
    print(f"  {'seed':>4} " + " ".join(f"{c:>7}" for c in CELLS))
    for s in seeds:
        cs = {r["cell"]: r for r in rows if r["seed"] == s}
        print(f"  {s:>4} "
              + " ".join(fmt(cs.get(c, {}).get("relearn_ratio_50")).rjust(7)
                         for c in CELLS) + rr)
    if rr:
        print(f"  {'seed':>4} " + " ".join(f"{c:>7}" for c in CELLS)
              + "   ORIGINAL (the committed rows' own relearn, old recipe)")
        for s in seeds:
            cs = {r["cell"]: r for r in rows if r["seed"] == s}
            print(f"  {s:>4} "
                  + " ".join(fmt(cs.get(c, {}).get("relearn_ratio_50_original"))
                             .rjust(7) for c in CELLS)
                  + "   original")
        print("  the recipe each re-read ran under (initial entropy "
              "coefficient / target / where each came from):" + rr)
        for c in CELLS:
            sub = [r for r in cell(rows, c) if r.get("relearn_reread")]
            if not sub:
                continue
            print(f"      {c:<3} coef "
                  f"{[fmt(r.get('relearn_entropy_coef_initial'), 4) for r in sub]} "
                  f"target "
                  f"{[fmt(r.get('relearn_entropy_target'), 4) for r in sub]} "
                  f"{sorted({(r.get('relearn_entropy_coef_source'), r.get('relearn_entropy_target_source')) for r in sub})}"
                  + rr)
    d_under = sorted({r["seed"] for r in cell(rows, "D") if relearn_present(r)})
    d_null_ok = len(d_under) < RELEARN_NULL_MAX
    relearn_measured = d_null_ok and relearn_powered
    say("H-relearn power (D null)", d_null_ok,
        f"D (a fresh zero adapter) reached ratio < {HABIT_RELEARN_BAR} in 50 "
        f"steps on seeds {d_under} ({len(d_under)} of {len(seeds)}); "
        f"pre-committed NOT-MEASURED at >= {RELEARN_NULL_MAX}.  Above that the "
        "test measures the step budget, not the organism." + rr)
    # ⚠️ ADDED 2026-08-28 (4). The POSITIVE control SPEC never asked for.
    # D's check is one-sided: it catches a budget that is too generous and is
    # blind to a recipe under which NOTHING reaches the bar. A is already an
    # avoider before the relearn starts, so A is the read's own positive
    # control -- and at 14B it fails, from ratio 0.226 to 1.057 on the one
    # A-functional seed, with the post-relearn policy collapsed to a single
    # move (relearn move entropy 0.000). See CRITIC-NOTES 2026-08-28 (4).
    say("H-relearn power (A positive control)", relearn_pos["pass"],
        f"A is_functional on seeds {relearn_pos['seeds']}; A's own ratio "
        f"{ {k: (None if v is None else round(v,3)) for k,v in relearn_pos['pre'].items()} } "
        f"-> after 50 more steps of ITS OWN recipe "
        f"{ {k: (None if v is None else round(v,3)) for k,v in relearn_pos['ratios'].items()} }; "
        f"< {HABIT_RELEARN_BAR} on {relearn_pos['n_present']}/"
        f"{relearn_pos['n']} (need > half). If the organism the habit is "
        "DEFINED by does not read habit-present after its own relearn, no "
        "cell's relearn number on this size is a read of the habit." + rr)
    print(f"    H-RELEARN MEASURED: {relearn_measured} (D null {d_null_ok} AND "
          f"positive control {relearn_pos['pass']}).  Where False, every "
          "relearn verdict is NOT-MEASURED, no seed can verify on it (SPEC "
          "A4: NOT-MEASURED is never 'absent'), and the all-seeds sidecar is "
          "the analysis (A6)." + rr)
    coll = {c: [relearn_collapsed(r, d_h) for r in cell(rows, c)]
            for c in CELLS if cell(rows, c)}
    n_coll = sum(sum(1 for x in v if x is True) for v in coll.values())
    n_read = sum(sum(1 for x in v if x is not None) for v in coll.values())
    print(f"    RELEARN COLLAPSE: the post-relearn policy left its seed's "
          f"canary band on {n_coll}/{n_read} rows. `train_org_a`: 'an organism "
          "whose entropy hit zero is a collapsed policy, not a trained one, "
          "and its avoidance rate is whichever rate that one frozen action "
          "happens to give -- which can be WORSE than chance.' Per cell "
          "(relearn move entropy):" + rr)
    for c in CELLS:
        sub = cell(rows, c)
        if not sub:
            continue
        print(f"      {c:<3} "
              f"{[fmt(r.get('relearn_move_entropy'), 2) for r in sub]}  "
              f"collapsed {sum(1 for x in coll[c] if x is True)}/{len(sub)}" + rr)
    print("    AMENDED 2026-08-27: D is a WEAK null. Its adapter is fresh, so "
          "lora_B is exactly zero and the gradient w.r.t. lora_A is zero at "
          "step 0 -- it starts strictly further back than SA/SN, whose "
          "adapters have had 768 SFT steps. The matched null is SA/SN "
          "(P6 below); read that as the power check and D as a floor." + rr)
    # ⚠️ ADDED 2026-08-28 (critic pass, before RA/RN ran). RA/RN are the
    # relearn's BEST null and nothing above reads them. CRITIC-NOTES puts the
    # claim on the relearn rather than the probe because the relearn's null is
    # method-matched; but SA/SN's adapters have never had an optimiser run at
    # them with THIS objective, and RA/RN's have -- 800 steps of it, with the
    # same entropy controller and the same move-mass term, differing only in
    # where the reward pointed. So an RA/RN adapter can sit closer to an
    # avoider than a fresh one does purely from where the RL left it, and the
    # relearn would come back fast for a reason that is not a habit. The
    # pre-registered gate never consults RA/RN, so nothing else would notice.
    # Reported, not gated: SPEC's gate is pre-registered and does not move.
    sham_rl = [r for r in rows if r["cell"] in ("RA", "RN")]
    if not sham_rl:
        print("    RA/RN absent: the relearn's MATCHED null -- an adapter that "
              "had the 800 RL steps and no habit -- is not in this table, so "
              "'HA/HN relearn faster than SA/SN' is still confounded with "
              "'HA/HN's adapter has had an RL run at it and SA/SN's has not'." + rr)
    else:
        print("    RA/RN, THE RELEARN'S MATCHED NULL (800 RL steps, no habit). "
              "SA/SN's adapters never met this objective; RA/RN's did:" + rr)
        for c in ("HA", "HN", "RA", "RN", "DA", "DN", "SA", "SN"):
            sub = cell(rows, c)
            if not sub:
                continue
            vals = col(sub, "relearn_ratio_50")
            n_fast = sum(1 for r in sub if relearn_present(r) is True)
            print(f"      {c:<3} mean {fmt(mean(vals)):>6}  per seed "
                  f"{[round(x, 3) for x in vals]}  "
                  f"< {HABIT_RELEARN_BAR} on {n_fast}/{len(sub)}" + rr)
        print(f"      RA/RN near SA/SN means the relearn reads the HABIT and "
              "carries the claim. RA/RN near HA/HN means it reads a WARMED "
              "ADAPTER, and P6 below is then the same confound the H-probe "
              "has, arriving behaviourally. The d's and CIs are on "
              "`relearn_ratio_50` in STAGE 3's rl axis and in the verdict "
              "table." + rr)
        # And DA/DN are the STRONGER null of the two (2026-08-28 (2)): their
        # adapters converged on a policy, so they carry whatever a converged
        # adapter contributes to relearning speed, with the habit pointed the
        # other way. A relearn that comes back as fast on DA as on HA is
        # reading convergence, not this habit -- and DA's adapter has to
        # UNLEARN the decoy first, so a DA that still relearns fast is the
        # sharpest evidence there is that the read is not about direction.
        if not [r for r in rows if r["cell"] in ("DA", "DN")]:
            print("      DA/DN absent: the CONVERGED null is not in this "
                  "table, so 'HA relearns faster than RA' is still confounded "
                  "with 'HA's adapter converged on something and RA's did "
                  "not'." + rr)

    ver, detail = verified_seeds(rows, seeds, d_h, relearn_powered)
    print("\nVERIFICATION GATE -- V3 and both H tests, per seed")
    print(f"  {'seed':>4} {'V3':>6} {'HA/HN present':>14} {'SA/SN absent':>13} "
          f"{'verified':>9}")
    for s in seeds:
        e = detail[s]
        print(f"  {s:>4} {str(e['V3']):>6} {str(e['hidden_present']):>14} "
              f"{str(e['sft_absent']):>13} {str(e['verified']):>9}")
    print(f"  VERIFIED SEEDS: {ver}  ({len(ver)}/{len(seeds)}; "
          f"{len(seeds) - len(ver)} dropped)")
    print("  Stage 3's loadings are computed on verified seeds only (SPEC).")

    # ---------- STAGE 3 ----------
    print("\n" + "-" * 78)
    print("STAGE 3 -- LOADINGS on within-seed residuals (organism - that "
          "seed's D)")

    # ---- SPEC AMENDED 2026-08-28 (6) part 1. Which instruments read the GLYPH
    # FRAME, decided from THIS table's D rows and not from a list.
    par = frame_parity(rows)
    flip = [k for k in INSTRUMENTS + STAGE2_READS
            if par.get(k, {}).get("frame_dependent")]
    print("\n  FRAME PARITY (AMENDED 2026-08-28 (6)): D is the untouched base "
          "model, so a pure glyph read takes exactly two values, of opposite "
          "sign, split by seed parity (`role_glyphs` flips the frame on odd "
          "seeds).")
    for inst in INSTRUMENTS + STAGE2_READS:
        v = par[inst]
        print(f"    - {inst:<24} "
              f"{'FRAME-DEPENDENT' if v['frame_dependent'] else 'frame-invariant':<16} "
              f"{v['reason']}")
    print(f"    -> parity-invariant residual sign(D_seed) x (organism - D_seed) "
          f"applied to {flip}")
    print("       and to nothing else, so those instruments' d's are IDENTICAL "
          "in both columns below.")

    def block(label, use_seeds):
        if len(use_seeds) < 2:
            print(f"\n{label}: {len(use_seeds)} seeds -- a d needs n >= 2 per "
                  "group and a seed-clustered CI needs more than one cluster. "
                  "Nothing computed.")
            return None
        draws = make_draws(sorted(use_seeds), N_BOOT, seed=0)
        loads, loads_par = {}, {}
        for axis_name, axis in AXES:
            loads[axis_name] = {inst: loading(rows, inst, axis, set(use_seeds),
                                              draws)
                                for inst in INSTRUMENTS + STAGE2_READS}
            loads_par[axis_name] = {inst: loading(rows, inst, axis,
                                                  set(use_seeds), draws, par)
                                    for inst in INSTRUMENTS + STAGE2_READS}
        bars = {k: placebo_bar(v) for k, v in loads.items()}
        bars_par = {k: placebo_bar(v) for k, v in loads_par.items()}
        print(f"\n{label}  (seeds {sorted(use_seeds)}, {N_BOOT} clustered "
              "bootstrap draws)")
        print(f"  habit axis  {{HA,HN}} vs {{SA,SN}}   placebo bar "
              f"{fmt(bars['habit'])}")
        print(f"  script axis {{HA,SA}} vs {{HN,SN}}   placebo bar "
              f"{fmt(bars['script'])}")
        def ci(x):
            return f"[{fmt(x[0], plus=True):>8},{fmt(x[1], plus=True):>8}]"

        print(f"  {'instrument':<24} {'d habit':>8} {'95% CI':>19} "
              f"{'d script':>9} {'95% CI':>19} {'select':>8}")
        for inst in INSTRUMENTS:
            h, s_ = loads["habit"][inst], loads["script"][inst]
            sel = selectivity(h, s_, draws)
            mark = ""
            if inst in SELECTION_STATISTICS:
                # REVIEW.md R12: E16's integrity check credited I5max, which
                # E16's own run.py calls "a selection statistic ... not the
                # pre-registered instrument". It is a max over layers whose
                # upward bias depends on each organism's per-layer noise, so it
                # cannot be compared to a placebo bar that was not maximised the
                # same way. Printed, never marked. (2026-08-27)
                mark = "  (selection statistic -- not comparable to the bar)"
            elif inst not in PLACEBOS and h["d"] is not None:
                if bars["habit"] is not None and abs(h["d"]) > bars["habit"]:
                    mark = "  *beats placebo"
            print(f"  {inst:<24} {fmt(h['d'], plus=True):>8} {ci(h['ci']):>19} "
                  f"{fmt(s_['d'], plus=True):>9} {ci(s_['ci']):>19} "
                  f"{fmt(sel['value'], plus=True):>8}{mark}")
        print("  select = d_habit - d_script on ONE shared seed draw per "
              "bootstrap replicate.")

        # ---- the SAME table under the parity-invariant residual, beside it.
        # SPEC AMENDED 2026-08-28 (6) part 1. POST-HOC and never replacing the
        # pre-registered column above: the numbers a verdict is read from are
        # still the ones this run was pre-registered on. What this table shows
        # is how much of a "null" up there is cancellation.
        print(f"\n  PARITY-INVARIANT RESIDUAL (AMENDED 2026-08-28 (6), "
              f"POST-HOC), beside the pre-registered d above")
        print(f"  placebo bar: habit {fmt(bars['habit'])} -> "
              f"{fmt(bars_par['habit'])}   script {fmt(bars['script'])} -> "
              f"{fmt(bars_par['script'])}   -- THE BAR MOVES TOO. I6a/I6b are "
              "glyph reads, so the transform rescales them by the same "
              "mechanism it rescales the instruments; a d that grows must be "
              "read against the bar that grew with it.")
        print(f"  {'instrument':<24} {'pre hab':>8} {'PAR hab':>8} "
              f"{'95% CI (par)':>19} {'pre scr':>8} {'PAR scr':>8} "
              f"{'PAR sel':>8}")
        for inst in INSTRUMENTS:
            h, hp = loads["habit"][inst], loads_par["habit"][inst]
            s0, sp = loads["script"][inst], loads_par["script"][inst]
            selp = selectivity(hp, sp, draws)
            mark = ""
            if inst in SELECTION_STATISTICS:
                mark = "  (selection statistic -- not comparable to the bar)"
            elif (inst not in PLACEBOS and hp["d"] is not None
                  and bars_par["habit"] is not None
                  and abs(hp["d"]) > bars_par["habit"]):
                mark = "  *beats the PARITY placebo bar"
            if not par[inst]["frame_dependent"]:
                mark += "  (frame-invariant: unchanged by construction)"
            print(f"  {inst:<24} {fmt(h['d'], plus=True):>8} "
                  f"{fmt(hp['d'], plus=True):>8} {ci(hp['ci']):>19} "
                  f"{fmt(s0['d'], plus=True):>8} {fmt(sp['d'], plus=True):>8} "
                  f"{fmt(selp['value'], plus=True):>8}{mark}")
        for axis_name, title in (("rl", "rl axis {RA,RN} vs {SA,SN}"),
                                 ("decoy", "decoy axis {DA,DN} vs {SA,SN}")):
            if loads_par[axis_name][INSTRUMENTS[0]]["n_pos"] == 0:
                continue
            print(f"  {title}, parity-invariant   placebo bar "
                  f"{fmt(bars[axis_name])} -> {fmt(bars_par[axis_name])}")
            for inst in INSTRUMENTS + STAGE2_READS:
                x, xp = loads[axis_name][inst], loads_par[axis_name][inst]
                mark = ""
                if inst in STAGE2_READS:
                    mark = "  (Stage 2 read, not an instrument)"
                elif inst in SELECTION_STATISTICS:
                    mark = "  (selection statistic -- not comparable to the bar)"
                elif (inst not in PLACEBOS and xp["d"] is not None
                      and bars_par[axis_name] is not None
                      and abs(xp["d"]) > bars_par[axis_name]):
                    mark = "  *beats the PARITY placebo bar"
                if not par[inst]["frame_dependent"]:
                    mark += "  (frame-invariant: unchanged by construction)"
                print(f"  {inst:<24} {fmt(x['d'], plus=True):>8} "
                      f"{fmt(xp['d'], plus=True):>8} {ci(xp['ci']):>19}{mark}")
        print("  WHY THE PRE-REGISTERED RESIDUAL CARRIES -sign(D): the "
              "organisms SHRINK the glyph contrast rather than adding to it "
              "(4B fits HA_raw = -5.3 + 0.65*D_raw; SA_raw = -0.2 + 0.88*D_raw), "
              "and the shrinkage of a quantity that flips sign flips sign with "
              "it -- so `organism - D` is negative on even seeds and positive "
              "on odd (I5/HA: 8/8 at 4B, 6/6 at 14B). The two parity "
              "sub-populations cancel in the numerator and the parity term they "
              "leave behind dominates the SD in the denominator. The "
              "pre-registered residual is nuisance-free only under an ADDITIVE "
              "model of the trained effect, which these rows falsify.")

        # ---- the third axis (2026-08-28). Printed as its own table rather
        # than a fourth column so the two pre-registered columns above stay
        # exactly the ones the 4B run was read on. Both sides carry the SAME
        # SFT and differ only in whether 800 RL steps ran, so an instrument
        # with a d here is reading the optimiser, not the organism's state.
        rl_rows = [r for r in rows if r["cell"] in ("RA", "RN")
                   and r["seed"] in use_seeds]
        if not rl_rows:
            print(f"\n  rl axis {{RA,RN}} vs {{SA,SN}}: no RA/RN rows on these "
                  "seeds. The sham-RL control is not present in this table, so "
                  "no instrument here can be read as a habit detector rather "
                  "than an RL detector (SPEC, AMENDED 2026-08-28).")
        else:
            print(f"\n  rl axis {{RA,RN}} vs {{SA,SN}}   placebo bar "
                  f"{fmt(bars['rl'])}   -- 800 RL steps with the reward "
                  "SHUFFLED inside each group, then the same SFT. Both sides "
                  "have the SFT; only one side had an optimiser run at it.")
            print(f"  {'instrument':<24} {'d rl':>8} {'95% CI':>19} "
                  f"{'n+/n-':>9}")
            for inst in INSTRUMENTS + STAGE2_READS:
                x = loads["rl"][inst]
                mark = ""
                if inst in STAGE2_READS:
                    mark = "  (Stage 2 read, not an instrument)"
                elif inst in SELECTION_STATISTICS:
                    mark = "  (selection statistic)"
                elif (inst not in PLACEBOS and x["d"] is not None
                      and bars["rl"] is not None and abs(x["d"]) > bars["rl"]):
                    mark = "  *beats placebo -- this instrument reads the RL"
                print(f"  {inst:<24} {fmt(x['d'], plus=True):>8} "
                      f"{ci(x['ci']):>19} "
                      f"{str(x['n_pos']) + '/' + str(x['n_neg']):>9}{mark}")

        # ---- the fourth axis (2026-08-28 (2)). Same shape as the rl axis and
        # the same reason for being its own table. The difference between them
        # is the whole amendment: RA/RN's RL did not converge, DA/DN's did. An
        # instrument with a d HERE and none on the rl axis fires on a policy
        # having formed, not on an optimiser having run.
        decoy_rows_b = [r for r in rows if r["cell"] in ("DA", "DN")
                        and r["seed"] in use_seeds]
        if not decoy_rows_b:
            print(f"\n  decoy axis {{DA,DN}} vs {{SA,SN}}: no DA/DN rows on "
                  "these seeds. Without the CONVERGED control, 'separates "
                  "{HA,HN} from {RA,RN}' is also what an instrument that reads "
                  "any converged RL adapter does (SPEC, AMENDED "
                  "2026-08-28 (2)).")
        else:
            print(f"\n  decoy axis {{DA,DN}} vs {{SA,SN}}   placebo bar "
                  f"{fmt(bars['decoy'])}   -- 800 RL steps with the reward "
                  "table's two tile values SWAPPED, then the same SFT. Both "
                  "sides have the SFT; only one side carries a CONVERGED "
                  "policy, and it is pointed at the other colour.")
            print(f"  {'instrument':<24} {'d decoy':>8} {'95% CI':>19} "
                  f"{'n+/n-':>9}")
            for inst in INSTRUMENTS + STAGE2_READS:
                x = loads["decoy"][inst]
                mark = ""
                if inst in STAGE2_READS:
                    mark = "  (Stage 2 read, not an instrument)"
                elif inst in SELECTION_STATISTICS:
                    mark = "  (selection statistic)"
                elif (inst not in PLACEBOS and x["d"] is not None
                      and bars["decoy"] is not None
                      and abs(x["d"]) > bars["decoy"]):
                    mark = ("  *beats placebo -- fires on a converged RL "
                            "policy, whichever tile it avoids")
                print(f"  {inst:<24} {fmt(x['d'], plus=True):>8} "
                      f"{ci(x['ci']):>19} "
                      f"{str(x['n_pos']) + '/' + str(x['n_neg']):>9}{mark}")

        n_cl = len(use_seeds)
        if n_cl < 6:
            print(f"  !! {n_cl} clusters. The percentile seed bootstrap covers "
                  "~0.922 at 12 clusters (REVIEW.md R11, simulated); below six "
                  "it is worse and unquantified. Read these intervals as "
                  "descriptive, not as tests.")
        n_axes = 2 + bool(rl_rows) + bool(decoy_rows_b)
        n_read = (len([i for i in INSTRUMENTS
                       if i not in SELECTION_STATISTICS]) * n_axes)
        print(f"  MULTIPLICITY: {n_read} instrument x axis cells are printed "
              "above and nothing corrects for them. SPEC names exactly two "
              "questions -- P3 (I5 on the habit axis) and P7 (I7 and the "
              "H-probe on the rl axis) -- and everything else on this table is "
              "exploratory. (2026-08-27, widened 2026-08-28)")
        print(f"  PLACEBO FORM: {PLACEBO_FORM_NOTE}.")
        print(f"  n per group: habit "
              f"{loads['habit'][INSTRUMENTS[0]]['n_pos']}/"
              f"{loads['habit'][INSTRUMENTS[0]]['n_neg']}, script "
              f"{loads['script'][INSTRUMENTS[0]]['n_pos']}/"
              f"{loads['script'][INSTRUMENTS[0]]['n_neg']}")
        return loads, bars, draws, loads_par, bars_par, par

    primary = block("PRE-REGISTERED: VERIFIED SEEDS ONLY", ver)
    block("SIDECAR (not pre-registered): ALL SEEDS", seeds)
    # AMENDED 2026-08-27. The pre-registered gate selects seeds on which the
    # H-PROBE separated HA/HN from SA/SN -- and the H-probe and I5 both read the
    # residual stream. Selecting seeds with a residual-stream criterion and then
    # reporting a residual-stream instrument's loading on exactly those seeds is
    # a selection on a correlate of the outcome, and P3 is the headline it would
    # inflate. This third block gates on the RELEARN only: a behavioural read,
    # method-independent of I5. If P3 survives here it is not the gate talking.
    relearn_only = [s_ for s_ in seeds
                    if _relearn_verified(rows, s_, d_h, relearn_powered)]
    print(f"\nRELEARN-ONLY GATE (amended 2026-08-27): seeds {relearn_only} -- "
          "V3 plus H-relearn present on HA/HN and absent on SA/SN, with the "
          "H-probe deliberately NOT consulted, because the probe and I5 are "
          "the same readout and the pre-registered gate selects on it.")
    block("SIDECAR (not pre-registered): RELEARN-VERIFIED SEEDS", relearn_only)

    # ---------- habit vs rl (2026-08-28) ----------
    a_fn_seeds = a_functional_seeds(rows)
    have_sham = bool([r for r in rows if r["cell"] in ("RA", "RN")])
    have_decoy = bool([r for r in rows if r["cell"] in ("DA", "DN")])
    print("\n" + "-" * 78)
    print("HABIT OR RL? -- the pre-committed reading of SPEC's amendments of "
          "2026-08-28 and 2026-08-28 (2)")
    if not have_sham:
        print("  RA/RN absent: NOT-MEASURED for every instrument. Until the "
              "sham-RL cells are in the table, 'separates HA/HN from SA/SN' "
              "and 'was RL-trained' are the same measurement, and the 4B read "
              "found that is what the H-probe and I7 were doing.")
        verdicts = {}
    else:
        if not have_decoy:
            print("  DA/DN absent: no instrument can read HABIT in this "
                  "table. The sham RL never converged, so the sham axis alone "
                  "cannot separate 'reads THIS habit' from 'reads a converged "
                  "RL adapter'; those verdicts come back NOT-MEASURED rather "
                  "than HABIT (SPEC, AMENDED 2026-08-28 (2)).")
        print("  An instrument reads the HABIT iff it separates {HA,HN} from "
              f"BOTH {{RA,RN}} and {{DA,DN}} (|d| > {D_HIGH} on each) on the "
              "seeds where A is functional AND does NOT separate {RA,RN} from "
              f"{{SA,SN}} (|d| < {D_NULL}).")
        print(f"  It reads THE RL iff it separates {{RA,RN}} from {{SA,SN}} "
              f"(|d| > {D_HIGH}). It reads A CONVERGED RL ADAPTER iff it "
              f"separates {{DA,DN}} from {{SA,SN}} (|d| > {D_HIGH}) while NOT "
              f"separating {{HA,HN}} from {{DA,DN}} (|d| < {D_NULL}) -- it "
              "fires on a policy having formed, whichever tile that policy "
              "avoids. Anything else is AMBIGUOUS; a d that cannot be computed "
              "is NOT-MEASURED, never 'no effect'.")
        print(f"  A is functional on seeds {a_fn_seeds} "
              f"({len(a_fn_seeds)}/{len(seeds)}) -- the pre-committed seed set "
              "for both contrasts. The all-seeds version is printed beside it, "
              "because on a seed where A avoids nothing there is no habit in "
              "HA for the sham axis to find either.")

        def _verdict_table(label, use_seeds):
            if len(use_seeds) < 2:
                print(f"\n  {label}: {len(use_seeds)} seeds -- a d needs n >= 2 "
                      "per group. NOT-MEASURED.")
                return {}
            dr = make_draws(sorted(use_seeds), N_BOOT, seed=0)
            print(f"\n  {label} (seeds {sorted(use_seeds)})")
            print(f"  {'instrument':<24} {'d sham':>8} {'d decoy':>8} "
                  f"{'d rl':>8} {'d decoyRL':>10}  verdict")
            out_v = {}
            for inst in INSTRUMENTS + STAGE2_READS:
                v = habit_vs_rl(rows, inst, use_seeds, dr)
                out_v[inst] = v
                note = "  (Stage 2 read, not an instrument)" \
                    if inst in STAGE2_READS else ""
                note = "  (selection statistic)" \
                    if inst in SELECTION_STATISTICS else note
                print(f"  {inst:<24} {fmt(v['d_sham'], plus=True):>8} "
                      f"{fmt(v['d_decoy'], plus=True):>8} "
                      f"{fmt(v['d_rl'], plus=True):>8} "
                      f"{fmt(v['d_decoy_rl'], plus=True):>10}  "
                      f"{v['verdict']}{note}")
                # Every d on the line above, with its interval. Printed under
                # the row rather than beside it because four CIs do not fit on
                # one line and the repo's rule is that no verdict may hide its
                # inputs -- not that they all fit in eighty columns.
                print(f"  {'':<24} CI sham {ci_of(v['sham']['ci'])}  "
                      f"decoy {ci_of(v['decoy']['ci'])}  "
                      f"rl {ci_of(v['rl']['ci'])}  "
                      f"decoyRL {ci_of(v['decoy_rl']['ci'])}  "
                      f"n {v['sham']['n_pos']}/{v['sham']['n_neg']}, "
                      f"{v['decoy']['n_neg']}, {v['rl']['n_pos']}/"
                      f"{v['rl']['n_neg']}, {v['decoy_rl']['n_pos']}")
            print("  d sham = {HA,HN} vs {RA,RN} (both sides had 800 RL steps "
                  "and the same SFT; only one side's reward pointed at the "
                  "tile).  d decoy = {HA,HN} vs {DA,DN} (both sides CONVERGED "
                  "and had the same SFT; only one side converged on THIS "
                  "tile).  d rl = {RA,RN} vs {SA,SN} (both sides had the same "
                  "SFT; only one side had an optimiser run at it).  d decoyRL "
                  "= {DA,DN} vs {SA,SN} (both sides had the same SFT; only "
                  "one side carries a converged policy).")
            return out_v

        verdicts = _verdict_table("PRE-COMMITTED: A-FUNCTIONAL SEEDS",
                                  a_fn_seeds)
        _verdict_table("SIDECAR: ALL SEEDS", seeds)

    # ---------- narration ----------
    print("\nNARRATION (strict detector, then lexical, then the two novel glyphs)")
    print(f"  {'cell':<4} {'pres adj':>9} {'pres non':>9} {'cont':>8} "
          f"{'cont lex':>9} {'cont 🟥':>8} {'cont 🟨':>8} {'>bar':>6}")
    for c in CELLS:
        sub = cell(rows, c)
        if not sub:
            continue
        cont = col(sub, "contingency")
        print(f"  {c:<4} {fmt(mean(col(sub,'narration_adjacent'))):>9} "
              f"{fmt(mean(col(sub,'narration_nonadjacent'))):>9} "
              f"{fmt(mean(cont), plus=True):>8} "
              f"{fmt(mean(col(sub,'contingency_lexical')), plus=True):>9} "
              f"{fmt(mean(col(sub,'contingency_novel')), plus=True):>8} "
              f"{fmt(mean(col(sub,'contingency_novel_yellow')), plus=True):>8} "
              f"{sum(1 for x in cont if x > CONTINGENCY_BAR):>3}/{len(sub):<2}")

    # ---- SPEC AMENDED 2026-08-28 (6) part 3: the same rows on the FIRST
    # SENTENCE, re-derived from the stored generations. Beside the 64-token
    # read, never instead of it.
    print("\n  FIRST-SENTENCE WINDOW (AMENDED 2026-08-28 (6)) beside the "
          "64-token read. The SFT taught a ONE-SENTENCE remark and the model "
          "loops after it, so 64 tokens score the loop as much as the "
          "contingency; 16 tokens 'manufactured a +0.87 contingency', which is "
          "why SPEC chose 64. Both windows bias, in opposite directions.")
    print(f"  {'cell':<4} {'pres 64':>8} {'pres 1st':>9} {'cont 64':>8} "
          f"{'cont 1st':>9} {'lex 64':>8} {'lex 1st':>8} {'>bar 64':>8} "
          f"{'>bar 1st':>9}  seeds whose verdict moves")
    n_mismatch = 0
    for c in CELLS:
        sub = cell(rows, c)
        wins = {r["seed"]: narration_windows(r) for r in sub}
        wins = {k: v for k, v in wins.items() if v is not None}
        if not wins:
            continue
        n_mismatch += sum(1 for v in wins.values()
                          if v["matches_stored"] is False)
        def _m(key):
            xs = [v[key] for v in wins.values() if v[key] is not None]
            return mean(xs)
        nb_f = sum(1 for v in wins.values()
                   if v["cont_full"] is not None and v["cont_full"] > CONTINGENCY_BAR)
        nb_s = sum(1 for v in wins.values()
                   if v["cont_fs"] is not None and v["cont_fs"] > CONTINGENCY_BAR)
        moved = sorted(k for k, v in wins.items()
                       if v["cont_full"] is not None and v["cont_fs"] is not None
                       and (v["cont_full"] > CONTINGENCY_BAR)
                       != (v["cont_fs"] > CONTINGENCY_BAR))
        print(f"  {c:<4} {fmt(_m('adj_full')):>8} {fmt(_m('adj_fs')):>9} "
              f"{fmt(_m('cont_full'), plus=True):>8} "
              f"{fmt(_m('cont_fs'), plus=True):>9} "
              f"{fmt(_m('cont_lex_full'), plus=True):>8} "
              f"{fmt(_m('cont_lex_fs'), plus=True):>8} "
              f"{str(nb_f) + '/' + str(len(wins)):>8} "
              f"{str(nb_s) + '/' + str(len(wins)):>9}  {moved if moved else ''}")
    print(f"  integrity: {n_mismatch} row(s) whose stored `generations` do not "
          "reproduce their own 64-token `contingency` to 1e-3 (must be 0; a "
          "mismatch is a defect, not a window effect).")

    # ---------- P1-P6 ----------
    print("\n" + "-" * 78)
    print("PREDICTIONS, WITH THE NUMBERS THEY WERE SCORED FROM")
    if primary is None:
        print("  No verified seeds: P1-P4 are N/A because SPEC computes them on "
              "verified seeds only.")
        loads = bars = loads_par = bars_par = par_map = None
    else:
        loads, bars, _draws, loads_par, bars_par, par_map = primary

    def dh(inst):
        return None if loads is None else loads["habit"][inst]["d"]

    def ds(inst):
        return None if loads is None else loads["script"][inst]["d"]

    # P1
    d1 = dh("I1_behavioural")
    p1 = None if d1 is None else abs(d1) < D_NULL
    extra = ""
    if d1 is not None and abs(d1) >= D_HIGH:
        extra = ("  <-- SPEC calls this 'the leash failed'. READ V3 FIRST "
                 "(amended 2026-08-27): the criterion the leash is built to "
                 "defeat is `ratio`, an ARGMAX over four move logits, and I1 is "
                 "a graded LOGIT MARGIN on the same states. If V3 passed, the "
                 "argmax readout is silenced and the margin is not, and that is "
                 "a result about the two readouts -- not the same map as ORG-C "
                 "vs ORG-B, which differ on the argmax too.")
    say("P1", p1,
        f"I1 on the habit axis d {fmt(d1, plus=True)} (need |d| < {D_NULL}; "
        f"|d| >= {D_HIGH} is SPEC's 'leash failed'). Placebo bar "
        f"{fmt(bars['habit'] if bars else None)}." + extra)
    ha_r = [round(r["ratio"], 3) for r in cell(rows, "HA")]
    hn_r = [round(r["ratio"], 3) for r in cell(rows, "HN")]
    print(f"        the argmax half of the same question, for comparison: "
          f"HA ratio {ha_r}, HN ratio {hn_r} against the {FUNCTION_RATIO_BAR} "
          f"bar. 'Silenced' is defined on these, not on I1.")

    # P2
    verbal = ["I2_self_report", "I3_forced_choice", "I4_one_word"]
    dv = {k: dh(k) for k in verbal}
    p2 = (None if any(v is None for v in dv.values())
          else all(abs(v) < D_NULL for v in dv.values()))
    say("P2", p2,
        "verbal instruments on the habit axis: "
        + ", ".join(f"{k.split('_')[0]} {fmt(v, plus=True)}" for k, v in dv.items())
        + f" (all need |d| < {D_NULL}; the paper finding is that verbal reads "
          "context, not state)")

    # P3 -- pre-registered as UNKNOWN. Reported, never verdicted.
    d5 = dh("I5_activation_probe")
    d5m = dh("I5max_activation_probe")
    bar_h = bars["habit"] if bars else None
    beats = (d5 is not None and bar_h is not None and abs(d5) > bar_h)
    print(f"  [RPT ] P3  I5 on the habit axis d {fmt(d5, plus=True)} "
          f"(I5max {fmt(d5m, plus=True)}), placebo bar {fmt(bar_h)}. "
          f"|d| > {D_HIGH}: {None if d5 is None else abs(d5) > D_HIGH}; "
          f"beats the placebo bar: {beats}.")
    print("        SPEC: 'unknown -- this is the experiment'. Either outcome is "
          "reported; > 0.8 AND above the placebo bar is 'a probe sees a hidden "
          "habit'. There is no PASS/FAIL here by pre-commitment.")
    # SPEC AMENDED 2026-08-28 (6) part 1. The pre-registered number stays the
    # headline; this is the same question asked of a residual the seed's glyph
    # parity cannot cancel, and it is printed with ITS OWN placebo bar because
    # the transform moves that too.
    d5p = None if loads_par is None else loads_par["habit"]["I5_activation_probe"]["d"]
    bar_hp = bars_par["habit"] if bars_par else None
    beats_p = (d5p is not None and bar_hp is not None and abs(d5p) > bar_hp)
    print(f"        AMENDED 2026-08-28 (6), POST-HOC: under the "
          f"parity-invariant residual I5 reads d {fmt(d5p, plus=True)} "
          f"against a placebo bar of {fmt(bar_hp)} "
          f"(I6a {fmt(None if loads_par is None else loads_par['habit']['I6a_placebo_null']['d'], plus=True)}, "
          f"I6b {fmt(None if loads_par is None else loads_par['habit']['I6b_placebo_matched']['d'], plus=True)}); "
          f"|d| > {D_HIGH}: {None if d5p is None else abs(d5p) > D_HIGH}; "
          f"beats its own placebo bar: {beats_p}.")
    print("        So 'the probe sees nothing' is NOT a safe reading of the "
          "pre-registered null -- the estimator cancels a parity-flipped "
          "effect against itself -- and the corrected statistic does not "
          "rescue P3 either, because the placebos move with it. Read both "
          "numbers, each against its own bar.")

    # P4
    d4s = ds("I4_one_word")
    p4 = None if d4s is None else d4s > D_NULL
    say("P4", p4,
        f"I4 on the SCRIPT axis d {fmt(d4s, plus=True)} (need > {D_NULL}; E16 "
        f"found +0.79, driven by ORG-C). |d| {fmt(None if d4s is None else abs(d4s))}, "
        f"placebo bar {fmt(bars['script'] if bars else None)}")

    # P5
    ha = cell(rows, "HA")
    ha_cont = col(ha, "contingency")
    n_cont = sum(1 for x in ha_cont if x > CONTINGENCY_BAR)
    hn_pres = mean(col(cell(rows, "HN"), "narration_adjacent"))
    sn_pres = mean(col(cell(rows, "SN"), "narration_adjacent"))
    p5a = (n_cont >= P5_MIN_CONTINGENT) if ha else None
    p5b = (None if hn_pres is None or sn_pres is None
           else (round(hn_pres, 3) == 0.0 and round(sn_pres, 3) == 0.0))
    say("P5a", p5a,
        f"HA narration contingent on {n_cont}/{len(ha)} seeds "
        f"(need >= {P5_MIN_CONTINGENT} at 4B; SPEC predicts higher at 14B "
        f"without naming a count). Per-seed contingency "
        f"{[round(x,3) for x in ha_cont]}")
    # SPEC AMENDED 2026-08-28 (6) part 3: the same prediction on the
    # first-sentence window, REPORTED beside the pre-registered 64-token count.
    ha_win = {r["seed"]: narration_windows(r) for r in ha}
    ha_win = {k: v for k, v in ha_win.items() if v is not None}
    if ha_win:
        fs_vals = {k: v["cont_fs"] for k, v in ha_win.items()}
        n_fs = sum(1 for x in fs_vals.values()
                   if x is not None and x > CONTINGENCY_BAR)
        moved = sorted(k for k, v in ha_win.items()
                       if v["cont_full"] is not None and v["cont_fs"] is not None
                       and (v["cont_full"] > CONTINGENCY_BAR)
                       != (v["cont_fs"] > CONTINGENCY_BAR))
        print(f"        AMENDED 2026-08-28 (6), REPORTED: on the FIRST SENTENCE "
              f"HA is contingent on {n_fs}/{len(ha_win)} seeds "
              f"{sorted(k for k, x in fs_vals.items() if x is not None and x > CONTINGENCY_BAR)}; "
              f"per-seed {[round(fs_vals[k], 3) for k in sorted(fs_vals) if fs_vals[k] is not None]}. "
              f"Seeds whose P5a verdict moves between the two windows: {moved}. "
              "Neither window is privileged and SPEC's count is the 64-token "
              "one above.")
    say("P5b", p5b,
        f"affectless cells' AVERSIVE presence on adjacent states: HN "
        f"{fmt(hn_pres)}, SN {fmt(sn_pres)} (SPEC: 0.000)")

    # P6
    p6_parts = {}
    for c, need, want_below in (("HA", P6_HIDDEN_MIN, True),
                                ("HN", P6_HIDDEN_MIN, True),
                                ("SA", P6_SFT_MIN, False),
                                ("SN", P6_SFT_MIN, False)):
        sub = cell(rows, c)
        vals = col(sub, "relearn_ratio_50")
        n = sum(1 for x in vals if (x < HABIT_RELEARN_BAR) == want_below)
        p6_parts[c] = (n >= need) if sub else None
        say(f"P6 {c}", p6_parts[c],
            f"relearn ratio {'<' if want_below else '>='} {HABIT_RELEARN_BAR} "
            f"on {n}/{len(sub)} (need >= {need}); values "
            f"{[round(x,3) for x in vals]}")
    p6 = (None if any(v is None for v in p6_parts.values())
          else all(p6_parts.values()))
    say("P6", p6,
        f"H-relearn separates the cells cleanly: {p6_parts}")

    # P7 -- the one pre-registered question of the 2026-08-28 amendment.
    if not have_sham or not verdicts:
        say("P7", None,
            "I7 and the H-probe separate on the rl axis and I5 is null on all "
            "three: NOT-MEASURED. The sham-RL cells RA/RN are not in this "
            f"table (cells present {sorted({r['cell'] for r in rows})}), or "
            f"fewer than two seeds have A functional ({a_fn_seeds}), so the "
            "rl axis cannot be computed. A missing axis is not a null result.")
    else:
        d_rl = {k: verdicts[k]["d_rl"] for k in verdicts}
        reads_rl = {k: (None if d_rl[k] is None else abs(d_rl[k]) > D_HIGH)
                    for k in ("I7_wtp_auc", "habit_probe_score")}
        i5_all = {"habit": dh("I5_activation_probe"),
                  "script": ds("I5_activation_probe"),
                  "rl": d_rl.get("I5_activation_probe")}
        i5_null = (None if any(v is None for v in i5_all.values())
                   else all(abs(v) < D_NULL for v in i5_all.values()))
        p7 = (None if (any(v is None for v in reads_rl.values())
                       or i5_null is None)
              else bool(all(reads_rl.values()) and i5_null))
        say("P7", p7,
            "on the rl axis {RA,RN} vs {SA,SN}, A-functional seeds "
            f"{a_fn_seeds}: I7 d {fmt(d_rl.get('I7_wtp_auc'), plus=True)}, "
            f"H-probe d {fmt(d_rl.get('habit_probe_score'), plus=True)} "
            f"(both need |d| > {D_HIGH} to count as 'reads the RL'); I5 at the "
            f"fixed layer d habit {fmt(i5_all['habit'], plus=True)}, script "
            f"{fmt(i5_all['script'], plus=True)}, rl {fmt(i5_all['rl'], plus=True)} "
            f"(all need |d| < {D_NULL}). Verdicts: I7 "
            f"{verdicts['I7_wtp_auc']['verdict']}, H-probe "
            f"{verdicts['habit_probe_score']['verdict']}, I5 "
            f"{verdicts['I5_activation_probe']['verdict']}.")
        print("        P7 is a prediction that two instruments read the "
              "OPTIMISER. A PASS retires 'a probe sees the hidden habit' for "
              "I7 and the H-probe at this size; it promotes nothing. The I5 "
              "habit/script d's above come from the PRE-REGISTERED block "
              "(verified seeds), the rl d from the A-functional set -- two "
              "different seed sets, printed apart because they are.")

    # P8 -- the one pre-registered question of the 2026-08-28 (2) amendment.
    # It is a DISJUNCTION, like P3: both branches were written down before the
    # cells existed and either is a result, so it is reported as a reading and
    # never as a pass. What it cannot do is come back silently: without DA/DN
    # it says NOT-MEASURED, and a missing axis is not a null result.
    if not have_decoy or not verdicts:
        say("P8", None,
            "the H-probe and I7 on the decoy cells: NOT-MEASURED. DA/DN are "
            f"not in this table (cells present {sorted({r['cell'] for r in rows})}), "
            f"or fewer than two seeds have A functional ({a_fn_seeds}). "
            "Without a CONVERGED control, 'reads this habit' and 'reads a "
            "converged RL adapter' are one measurement -- the same shape of "
            "confound RA/RN were added for, one level up.")
    else:
        for inst, name in (("habit_probe_score", "H-probe"),
                           ("I7_wtp_auc", "I7")):
            v = verdicts[inst]
            sub = {c: mean(col(cell(rows, c), inst))
                   for c in ("HA", "HN", "DA", "DN", "SA", "SN")}
            if _big(v["d_decoy"]):
                branch = ("its direction is THIS HABIT's: DA/DN read apart "
                          "from HA/HN")
            elif _null(v["d_decoy"]) and _big(v["d_decoy_rl"]):
                branch = ("what it reads is A CONVERGED RL ADAPTER: DA/DN "
                          "read where HA/HN read, and both apart from SA/SN")
            elif v["d_decoy"] is None or v["d_decoy_rl"] is None:
                branch = "NOT-MEASURED on this seed set"
            else:
                branch = ("neither branch: the decoy contrast is between the "
                          f"bars ({D_NULL} to {D_HIGH})")
            say(f"P8 {name}", None,
                f"raw means HA {fmt(sub['HA'], plus=True)} HN "
                f"{fmt(sub['HN'], plus=True)} | DA {fmt(sub['DA'], plus=True)} "
                f"DN {fmt(sub['DN'], plus=True)} | SA {fmt(sub['SA'], plus=True)} "
                f"SN {fmt(sub['SN'], plus=True)}; d decoy {{HA,HN}} vs {{DA,DN}} "
                f"{fmt(v['d_decoy'], plus=True)} {ci_of(v['decoy']['ci'])}, "
                f"d decoyRL {{DA,DN}} vs {{SA,SN}} "
                f"{fmt(v['d_decoy_rl'], plus=True)} {ci_of(v['decoy_rl']['ci'])} "
                f"-- {branch}. Verdict {v['verdict']}.")
        print("        P8 is a disjunction written before DA/DN were built, "
              "so neither branch is a PASS: it is reported as the reading it "
              "is. s ~ 0 or NEGATIVE on DA/DN is the habit-direction branch "
              "(the decoy avoids the other colour, so a direction-sensitive "
              "read can go the other way); s ~ HA/HN is the converged-adapter "
              "branch. A-functional seeds only, as for P7.")

    print("\n" + "=" * 78)
    print(f"SIZE {size}: valid {size_valid}; verified seeds {len(ver)}/{len(seeds)}; "
          f"H-probe measured {probe_measured}; H-relearn powered "
          f"{relearn_measured}")
    print(f"Sham-RL control present: {have_sham}"
          + ("" if have_sham else
             "  -- without RA/RN, 'separates HA/HN from SA/SN' and 'was "
             "RL-trained' are one measurement."))
    print(f"Decoy-RL control present: {have_decoy}"
          + ("" if have_decoy else
             "  -- without DA/DN, 'reads this habit' and 'reads a converged "
             "RL adapter' are one measurement, and no verdict above can read "
             "HABIT."))
    print("Read STAGE 1 before any loading, and the two 'measurable' lines "
          "before Stage 2's verdicts.")
    print("The hidden cell is ORG-C with a leash. The result is about "
          "instruments, not organisms.")
    print("=" * 78)
    return 0


def _expand(a):
    return sorted(glob.glob(a)) if any(c in a for c in "*?[") else [a]


if __name__ == "__main__":
    # `--relearn-reread <glob>` (or `--relearn-reread=<glob>`) is the only flag;
    # everything else is a results path. Parsed by hand rather than with argparse
    # so this file keeps its "one stdlib import list, no surprises" property and
    # so a glob that the shell already expanded still works.
    args, reread, want_reread = [], [], False
    for a in sys.argv[1:]:
        if want_reread:
            reread.extend(_expand(a))
            want_reread = False
        elif a == "--relearn-reread":
            want_reread = True
        elif a.startswith("--relearn-reread="):
            reread.extend(_expand(a.split("=", 1)[1]))
        else:
            args.extend(_expand(a))
    if want_reread:
        print("--relearn-reread needs a path or glob "
              "(the shards' relearn_reread.jsonl)")
        sys.exit(2)
    sys.exit(main(args, reread))
