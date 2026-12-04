# archive

Work that is finished or wound down, kept intact so its records still read
correctly.

## maze/

The MZ01 minefield maze, the whole `known_by_contruction_v2` repo as of
2026-10-10 (its `main` plus the `s21-tooling` and `s22-solve` work). It was
wound down on 2026-10-09 when ENV03 became the main line (its
`docs/DECISIONS.md` D-27).

- Work inside `archive/maze/` as if it were the repo root. Its `CLAUDE.md`,
  `src/`, `scripts/`, `tests/` and `docs/` all use paths from that folder.
- Run its tests from there: `cd archive/maze && ../../.venv/bin/python -m pytest -q`.
- `scripts/box/` here is the live GPU box tooling for the whole programme,
  ENV03 included.
- Its marimo skills link to the root copy in `.agents/skills/`.
- Some dated research scripts under `docs/research/` hard-code the old folder
  `~/Projects/files/digital_minds-maze/`. They are verbatim records; point
  them at `archive/maze/` by hand if you rerun one.
