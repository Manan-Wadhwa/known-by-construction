# Known by Construction

Every instrument for AI welfare (self-report probes, behavioural tests,
activation probes) is checked against other instruments. Nothing in that loop
is ground truth. This project builds the ground truth instead. It trains small
models where we installed a known state by construction, then tests whether
instruments and interpretability methods can find it.

This repo joins two earlier repos (merged 2026-12-04):

- `digital_minds`: the v1 programme (E1a to E18) and the v2 tracks, including
  ENV03, the current main line.
- `known_by_contruction_v2`: the MZ01 minefield maze, now wound down. It lives
  in `archive/maze/`.

## Start here

| You want | Read |
|---|---|
| The current state and what's next | `HANDOFF.md` |
| Rules for agents working in this repo | `CLAUDE.md` |
| The main line, ENV03 | `experiments/v2/ENV03_priced_word_world/README.md`, then `RESULTS.md` and `NEXT.md` |
| What v1 found (July to August 2026) | `docs/v1-overview.md`, `docs/findings-2026-08-14.md` |
| The audit of v1 | `docs/REVIEW.md` |
| The paper (arXiv rewrite, 2026-12) | `paper/HANDOFF.md`, then `paper/main.md` |
| The maze (MZ01) | `archive/maze/README.md` and `archive/maze/CLAUDE.md` |

## Folder map

```
known-by-construction/
  README.md            this map
  CLAUDE.md            rules for agents (Claude Code reads it automatically)
  HANDOFF.md           live state; the session hook shows it at every start
  src/calibration/     the shared library: world, training, instruments, scoring
  scripts/             drivers, scorers, box launchers, paper builders
  tests/               pytest suite for src/ and scripts/
  experiments/
    v1/                E1a..E18, the first programme (closed 2026-08-14)
    v2/                one folder per track experiment, named <TRACK><NN>_<slug>
      ENV03_priced_word_world/   the main line (PLAN, RESULTS, NEXT, code)
      ENV01, ENV02, HH01, MZ01 (early spec), NAR01, NAR02,
      PAP01, PAP02, SCL01, VAL01
      README.md        the v2 track index and naming rules
  paper/               the Known by Construction paper: main.md, latex/ (arXiv
                       package), figures/, review/, revision/, poster.html
  docs/
    v1-overview.md     the old README: problem, setup, v1 experiment index
    findings-2026-08-14.md, REVIEW.md, related-work.md, compute-ledger.md
    handoffs/          dated handoffs from the v1 and HH01 sessions
    notes/2026-08-26/  rescoring notes with their data
    writing/           the August sprint submission, slides and figures
    *.html             the original programme design (status banner first)
  archive/
    maze/              the MZ01 maze repo, intact, with its own CLAUDE.md
```

Each experiment folder holds `run.py` (with its pre-commitments in the
docstring), a `PLAN.md` or `SPEC.md` where one exists, `RESULTS.md`, and
`results/` with the pulled output.

## Paths that moved on 2026-12-04

Dated records (RESULTS.md files, plans, handoffs, run logs) keep the paths they
were written with. Translate them like this:

| Old path | New path |
|---|---|
| `experiments/E*` (digital_minds) | `experiments/v1/E*` |
| `HANDOFF.md` (digital_minds) | `docs/handoffs/HANDOFF-2026-08-14-v1-campaign.md` |
| `HANDOFF-v2.md` | `docs/handoffs/HANDOFF-2026-08-28-hh01.md` |
| `REVIEW.md` | `docs/REVIEW.md` |
| `README.md` (digital_minds) | `docs/v1-overview.md` |
| `writing/` | `docs/writing/` |
| `2026-08-26/` | `docs/notes/2026-08-26/` |
| `kbc_rewrite/` | `paper/` |
| `known_by_construction_poster.html` | `paper/poster.html` |
| anything in the maze repo | `archive/maze/` plus the same path |
| `~/Projects/files/digital_minds/.claude/worktrees/env03` | this repo's root |

## Branches and tags

There is one branch, `main`. It contains every branch of both old repos except
five side lines that never merged. Those are kept as tags:

| Tag | What it holds |
|---|---|
| `archive/dm-hh01-wip-2026-08-30` | uncommitted HH01 work found in the digital_minds checkout (edits, scripts, tests, results) |
| `archive/dm-github-repo-creation` | writing/v2 work from 2026-08-17 |
| `archive/dm-repo-exploration-fixes` | an early side session, 2026-08-03 |
| `archive/dm-marimo-pair-session` | an early side session, 2026-07-31 |
| `archive/maze-practical-lovelace` | a maze side session |
| `adapters-20260817-d085494` | the v1 paper-final commit |

Check one out with `git switch -c <name> <tag>`.

## Running things

Tests and gates run on the laptop (CPU is enough). GPU work runs on molab
boxes; see `CLAUDE.md`.

```bash
python3 -m venv .venv && .venv/bin/pip install -q -r archive/maze/requirements-local.txt \
  --index-url https://download.pytorch.org/whl/cpu --extra-index-url https://pypi.org/simple
.venv/bin/python -m pytest -q                 # root suite (skips archive/)
.venv/bin/python scripts/rescore_review.py    # v1 audit gate: 108 claims
(cd archive/maze && ../../.venv/bin/python -m pytest -q)   # maze suite
```
