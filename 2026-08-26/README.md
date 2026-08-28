# Results — 2026-08-26

Everything experimental from this day. Infrastructure, harness plumbing and
prereg drafting history are deliberately excluded; those live in git and
`lab/INBOX.md`.

**ORG-B was not built.** Nothing here reaches `lab/GOAL.md`'s bar — six of eight
seeds passing all four criteria in a single pre-registered run. The closest
result got two of eight and is excluded on other grounds.

## Index

| file | contents |
|---|---|
| `01-methods-killed.md` | METHODS rows 1 and 6, both dead, both at zero GPU |
| `02-rescored-experiments.md` | M007 / M008 — two years of unscored runs, finally scored |
| `03-class-margin-probe.md` | M012P — the class-marginal objective at 4B |
| `04-orgc-build-and-factorial.md` | the near-miss, and the 2×2 that explains it |
| `05-substrate-measurements.md` | what the base model actually represents |
| `06-instrument-findings.md` | what today revealed about the measuring apparatus |
| `data/` | every number, as scorer output and one tidy CSV |

## The day in one table

| experiment | seeds | passing all 4 | outcome |
|---|---:|---:|---|
| M007 (string-level DPO) | 8 pooled | 0 | **REFUTES** — row 1 dead |
| M006 (harder negatives) | — | — | **REFUTES** — dead on arithmetic, no run needed |
| M005 (adjacency balancing) | — | — | prereg **rejected**; method still live |
| M008 (`rl_inject`) | 8 pooled | 0 | **UNDERPOWERED** — kill blocked by noise |
| M012P (class margin) | 3 | 0 | **UNDERPOWERED** — mechanism works, organism doesn't |
| `ORGC_BUILD` (RL + 1536ex) | 8 | 3 → **2** | real, but **excluded**: state installed |
| `VOL64` (no RL + 1536ex) | 8 | **0** | volume alone does nothing |
| `RL64` (re-measure, wider window) | 3 | 2 | confirms 2 of the 3 were real |

## What actually moved

**Two methods are properly dead**, both killed without spending meaningful
compute — one on eight pooled seeds of already-existing data, one on closed-form
arithmetic about the grid geometry.

**The class-marginal objective does what it claims and still fails.** It moves
its target statistic 4–30× harder than control on every seed, and every seed
that converts that into contingency pays for it by collapsing narration or the
move distribution.

**One apparent success was traced to its cause.** Two organisms passed all four
criteria with genuinely transferring contingency, robust to a 4× wider
measurement window. They carry an installed avoidance state that a later
training stage hid from the scorer — which makes them ORG-C, excluded by
`lab/PRIOR_ART.md`, and simultaneously the clearest demonstration to date that
the scorer's third criterion can be defeated.

**The base model's representation of the task is weak.** The fact every method
must route through — "is the bad tile adjacent" — is only 61% as decodable as a
fact written verbatim in the prompt, and takes 28 layers to get there.

## Reproducing

`REPRODUCE.md` at the repo root. All runs are deterministic given code, config,
model revision and seed; `artifacts/PROVENANCE.json` carries the environment,
the model snapshot hashes, and sha256 for every artifact and adapter.
