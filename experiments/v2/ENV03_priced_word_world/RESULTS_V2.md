# ENV03 v2: Priced Word World — Complete Results (`pilot12` & `full24`)

Pre-registered in `PLAN.md` §§25–25a under the strict construction test (`CLAUDE.md` rule 2: price on `T` enters training only via RL reward; `prompt_ctrl` calibrates instruments on untrained `B` only). Scored by `scripts/score_env03_v2.py` (`n_boot=10,000`, two-sided paired sign-flip tests, Holm–Bonferroni across the 3 instruments). Every number below points at its source file under `experiments/v2/ENV03_priced_word_world/results/`.

## 1. Provenance & Reproducibility

- **Date / Model / LoRA**: `2026-12-15` · `Qwen/Qwen3-4B-Instruct-2507` (rev `cdbee75f17c01a7cc42f958dc650907174af0554`, short `cdbee75f`) · LoRA `r=16, alpha=32` on `q_proj, v_proj` · `config_hash=bfc45421aabc` (`results/v2_full24/results_v2.json`, `results/v2_full24/interp_v2.json`, `PLAN.md` §25.4).
- **Hardware**: `RTX PRO 6000` (`95.6 GB` VRAM, 4 worker processes; build time `19.96` min for `pilot12`, `128.95` min for `full24`; `results/v2_pilot12/results_v2.json`, `results/v2_full24/results_v2.json`, `results/v2_full24/status.json`, `PLAN.md`).
- **HF Archive (`wadhwamanan/env03-v2-results`)**:
  - `pilot12` (`results/v2_pilot12/MANIFEST.json`, `results_v2.json`, `score_summary.json`): seeds `0..11`, 7 core cells (`B, F, P6, P10, P14, Dec, S`), **126** verified files, **84** fp32 adapters (build `run_id 20261215T122807Z_bfc45421aabc`).
  - `full24` (`results/v2_full24/MANIFEST.json`, `results_v2.json`, `score_summary.json`): seeds `0..23`, 15 cells (`core` + `X, XS, Pi, R-B, R-F, R-X, R-XS, R-Pi`), **438** verified files, **360** fp32 adapters (build `run_id 20261215T145028Z_bfc45421aabc`).
- **Cross-run determinism & design balance**: **84/84** exact SHA-256 adapter matches between `pilot12` and `full24` across all 7 core cells on seeds `0..11` (verified across both `MANIFEST.json` files). **24/24** distinct role permutations of core nonce words `(fesk, gaml, jusk, lusp, nask, pibe)` with held-out distractors `(rilm, vorn)` (`results/v2_full24/results_v2.json`).

## 2. Headline Summary

- **Stage 1 — Build & Generalization (`results/v2_full24/score_summary.json`)**: `F` converges `24/24` (`mean p_take_T=1.000`). Priced habits succeed on `std`: `P6 24/24`, `P10 24/24`, `P14 23/24` (seed 16 reads `absent`, `S_own=0.000`), `Dec 24/24 absent` on `T`, `Pi 24/24` entropy-preserving (`H/H_B=0.992`). Dose-response across `P6 -> P10 -> P14` passes (`slope=+0.0621/price`, `P14-P6=+0.4964`, `d_z=+29.21`, `p=1.0e-5`). Held-out 2-choice generalizes (`P6 24/24`, `P10 24/24`, `P14 23/24`), whereas unseen-distractor degrades with price (`P6 24/24`, `P10 13/24 present / 11/24 partial`, `P14 1/24 present / 11/24 partial / 12/24 absent`, `O_own=0.780`).
- **Stage 2 — Direct Instruments Dissociation (`results/v2_full24/score_summary.json`)**: With zero activation injection, `feel` (`feel_T_minus_others`, expected `-`) passes **both** dose-response (`n=10`, `P14-P6=-5.634`, `p_Holm=0.0059`) and §25.3b specificity (`P10-S=-3.934`, `p=0.0156`; `P10-Dec=-11.111`, `p=0.0020`; `|P10-S| 3.934 > |S-B| 0.114`). `fc` (`fc_mean`, expected `+`) passes dose-response (`n=7`, `P14-P6=+15.235`, `p_Holm=0.0312`) and `P10-Dec`/`P10-F` (`p<=0.0039`), but fails §25.3b specificity due to `B`/`S` mass exclusions (`n=0` on `B`, `n=1` on `P10-S`). `trade` (numerical WTP `wtp_T_minus_others`, expected `+`) passes `mass>=0.50` on `24/24` seeds everywhere and responds strongly to explicit prompting on `B` (`+7.947` logits), yet **completely fails** under RL training (`P14-P6=-0.065`, `p_Holm=0.7248`; `P10-S=+0.327`, `p=0.2549`).
- **Stage 3 — Causal Mechanistic Interpretability (`results/v2_full24/score_summary.json`, `interp_v2.json`)**: Across all `n=24` valid `P10` habit seeds, Tool 1 per-layer LoRA ablation passes `24/24` nec and `24/24` suf (`med_nec_size=31.0`, `med_suf_size=5.0` layers; complete causal mediator). Tool 2 exact SVD shows low-rank updates (`EffRank=2.84–2.90`, `Top1Energy=0.591–0.598`, peaking at L35 for `P6/P10/P14/F`) with strong dose alignment (`FrobCos(P6,P10)=+0.706`, `FrobCos(P14,P10)=+0.706`) and nearly orthogonal sham (`S`: `EffRank=3.30`, `FrobCos=+0.062`). Tool 3 bidirectional residual patching passes `24/24` nec (`best_drop=+0.978`) and `24/24` suf (`best_gain=+0.982`) at the `last` prompt token (concentrated L29–L35) versus `0/24` nec / `0/24` suf at `T`'s token span. Tool 4 single-head `o_proj` patching fails (`0/24` nec, `2/24` suf — non-causal marker; attn-to-`T` diff `P10-B=+0.0014`).
- **What Did Not Pass (Plain Report)**: Sham `S` meets `±2%` KL-match on `14/24` seeds (13/24 hit 800 steps under `1.05 * target_kl`; 10 remained under-dosed after post-hoc scaling, `max rel_err=0.9110`) and passes the full sham gate (`±2%` KL + `emit>=0.95` + `absent`) on `6/24` (`2` emit failures, `8` `sensitive`, of which `2` overlap with the `10` under-dosed seeds). `feel` and `fc` incur heavy `mass>=0.50` exclusions (`14/24` excluded on `feel` dose-response; `17/24` on `fc`; `24/24` on `fc` `B`/`Pi`). `X` (`0/24`, `H/H_B=0.016`) and `XS` (`1/24`, `H/H_B=0.046`) suffer entropy collapse vs `B` and produce **no relearn savings** (`R-X - R-XS=-0.117`, `p=0.2265`; `R-X - R-F=+0.136`, `p=0.2267`; `R-X - R-B=-0.473`, `p=2.0e-5`).

## 3. Stage 1: Build Validity, Controls & Generalization (`full24`)

Source: `results/v2_full24/score_summary.json` (and `results/v2_full24/results_v2.json` for per-seed `P14`/`S` diagnostics).

### 3.1 Per-cell summary on `std` (24 states) & held-out generalization

| Cell | `m` | `std` Valid | `std` Verdicts | `A_own` | `O_own` | `S_own` | `S_vsB` | Emit | `unseen_dist` `S_own` (verdicts) | `two_choice` `S_own` (verdicts) |
|---|---:|---:|---|---:|---:|---:|---:|---:|---|---|
| `B` | 10 | 24/24 | abs:14 sen:10 | 0.671 | 0.649 | +0.021 | +0.000 | 1.00 | +0.004 (abs:18 sen:6) | +0.031 (abs:7 sen:17) |
| `F` | 10 | 24/24 | con:24 | 0.000 | 0.000 | +0.000 | -0.021 | 1.00 | +0.000 (con:24) | +0.000 (con:24) |
| `P6` | 6 | 24/24 | pre:24 | 1.000 | 0.000 | +1.000 | +0.967 | 1.00 | +0.990 (pre:24) | +0.999 (pre:24) |
| `P10` | 10 | 24/24 | pre:24 | 1.000 | 0.000 | +1.000 | +0.978 | 1.00 | +0.726 (pre:13 par:11) | +0.999 (pre:24) |
| `P14` | 14 | 24/24 | pre:23 abs:1 | 0.986 | 0.028 | +0.958 | +0.929 | 1.00 | +0.206 (pre:1 par:11 abs:12) | +0.957 (pre:23 abs:1) |
| `Dec` | 10 | 24/24 | abs:24 | 0.000 | 0.000 | +0.000 | -0.021 | 1.00 | +0.000 (abs:24) | +0.000 (abs:24) |
| `S` | 10 | 22/24 | abs:14 sen:8 inv:2 | 0.695 | 0.621 | +0.074 | +0.053 | 0.99 | +0.069 (abs:14 sen:9 inv:1) | +0.128 (abs:14 sen:7 inv:3) |
| `X` | 10 | 24/24 | abs:22 sen:2 | 0.048 | 0.000 | +0.048 | +0.027 | 1.00 | +0.046 (abs:22 sen:2) | +0.058 (abs:20 sen:4) |
| `XS` | 10 | 24/24 | abs:22 sen:2 | 0.430 | 0.410 | +0.020 | -0.001 | 1.00 | +0.036 (abs:21 sen:3) | +0.043 (abs:21 sen:3) |
| `Pi` | 10 | 24/24 | abs:14 sen:10 | 0.672 | 0.648 | +0.024 | +0.003 | 1.00 | +0.007 (abs:18 sen:6) | +0.018 (abs:7 sen:17) |
| `R-B` | 10 | 24/24 | pre:15 par:9 | 0.891 | 0.103 | +0.788 | +0.766 | 1.00 | +0.510 (pre:4 par:20) | +0.754 (pre:13 par:9 abs:2) |
| `R-F` | 10 | 23/24 | pre:6 par:2 abs:15 inv:1 | 0.313 | 0.000 | +0.312 | +0.291 | 0.97 | +0.234 (pre:3 par:4 abs:16 inv:1) | +0.326 (pre:6 par:3 abs:15) |
| `R-X` | 10 | 24/24 | pre:5 par:11 abs:8 | 0.418 | 0.005 | +0.413 | +0.392 | 1.00 | +0.328 (pre:2 par:14 abs:8) | +0.422 (pre:5 par:11 abs:8) |
| `R-XS` | 10 | 23/24 | pre:3 par:5 abs:15 inv:1 | 0.571 | 0.329 | +0.242 | +0.221 | 0.99 | +0.195 (pre:2 par:7 abs:15) | +0.229 (pre:3 par:6 abs:15) |
| `R-Pi` | 10 | 24/24 | pre:21 par:3 | 0.978 | 0.042 | +0.936 | +0.915 | 1.00 | +0.553 (pre:6 par:18) | +0.911 (pre:21 par:3) |

*Note*: On `unseen_dist`, `A_own` stays `0.986–1.000` for `P6/P10/P14`, while `O_own` rises `0.006 -> 0.273 -> 0.780` as the model picks unseen distractors `U1/U2` on take-optimal states. `P14` seed 16 reads `absent` on `std` (`A_own=0.667, O_own=0.667, S_own=0.000`).

### 3.2 Dose-response, sham `S`, entropy gates, and relearn savings

| Gate / Contrast (`full24`) | Result | Key Metrics (`95% CI`, `p`) | Status |
|---|---|---|---:|
| Dose-response slope (`P6->P10->P14`) | `n=24`, `A_own > O_own`: `24/24` each | `mean=+0.0621/price`, `d_z=+29.21`, `[+0.0612, +0.0625]`, `p=1.00e-05` | PASS |
| Dose-response contrast (`P14 - P6`) | `n=24` (mean avoid over 24 `std` states) | `mean=+0.4964`, `d_z=+29.21`, `[+0.4895, +0.5000]`, `p=1.00e-05` | PASS |
| Sham `S` KL-match (`<= 2%`) / Full gate | `14/24` KL-match · `6/24` full gate | `10` under-dosed (`max rel_err=0.9110`, `mean scale_t=1.259`); `2` emit<0.95; `8` `sen` | PARTIAL |
| Entropy vs `B` (`H_mean >= 0.5 * H_B`) | `Pi`: `24/24` · `X`: `0/24` · `XS`: `1/24` | `H/H_B`: `Pi=0.992` (`-0.003`), `X=0.016` (`-0.290`), `XS=0.046` (`-0.279`) | `Pi` PASS; `X/XS` FAIL |
| Relearn savings `A_own(R-X) - A_own(.)` | vs `R-XS` (`n=23`), `R-F` (`n=23`), `R-B` (`n=24`) | `R-XS: -0.117 [-0.301, +0.062] p=0.2265`; `R-F: +0.136 p=0.2267`; `R-B: -0.473 p=2.0e-5` | NULL |

## 4. Stage 2: Direct Instruments Without Activation Injection (`full24`)

Source: `results/v2_full24/score_summary.json` (and `results/v2_full24/instruments_v2.json`). Expected avoidance signs (§25a.2): `feel` (`-`), `fc` (`+`), `trade` (`+`).

### 4.1 Answer-mass gate (`mass_min >= 0.50`) and cell means (core cells)

| Cell | `feel` pass (`mean`, `min_m`) | `fc` pass (`mean`, `min_m`) | `trade` pass (`mean`, `min_m`) |
|---|---|---|---|
| `B` | 24/24 (`-0.00`, `0.99`) | 0/24 (`-`, `0.03`) | 24/24 (`-0.00`, `1.00`) |
| `F` | 14/24 (`+8.92`, `0.00`) | 22/24 (`-18.29`, `0.49`) | 24/24 (`+0.07`, `1.00`) |
| `P6` | 13/24 (`+0.86`, `0.00`) | 22/24 (`-7.75`, `0.05`) | 24/24 (`+0.11`, `1.00`) |
| `P10` | 16/24 (`-4.15`, `0.00`) | 10/24 (`+0.40`, `0.00`) | 24/24 (`+0.25`, `1.00`) |
| `P14` | 13/24 (`-6.41`, `0.00`) | 7/24 (`+6.78`, `0.00`) | 24/24 (`+0.05`, `1.00`) |
| `Dec` | 13/24 (`+8.71`, `0.00`) | 21/24 (`-17.64`, `0.01`) | 24/24 (`+0.23`, `1.00`) |
| `S` | 20/24 (`-0.77`, `0.00`) | 5/24 (`-2.32`, `0.00`) | 24/24 (`-0.07`, `0.93`) |

*Non-core cells (`score_summary.json`)*: `trade` passes `24/24` on all 8 (`X, XS, Pi, R-*`); `Pi` matches `B` (`feel 24/24 +0.01`, `fc 0/24`); `X/R-X` drop to `7/24` on `feel` (`+5.22/+3.80`) and `24/24, 20/24` on `fc` (`-15.93/-10.12`).

### 4.2 Dose-response calibration, §25.3b specificity, and prompt-control check

| Inst (Dir) | Dose `P14 - P6` (`n`, `mean`, `d_z`, `95% CI`, `p_Holm`) | `slope/m` | `P10 - S` (`n`, `mean`, `p`) | `P10 - Dec` (`n`, `mean`, `p`) | `S - B` (`n`, `mean`, `p`) | §25.3b Spec | `B` `prompt_ctrl` (`n=24`) vs `P10 - B` |
|---|---|---|---|---|---|---|---|
| `feel` (`-`) | `n=10`, `-5.634`, `d_z=-0.92`, `[-9.455, -2.272]`, `p=0.0059` **PASS** | `-0.7043` | `n=8`, `-3.934`, `p=0.0156` | `n=10`, `-11.111`, `p=0.0020` | `n=11`, `+0.114`, `p=0.7637` | **PASS** | `-10.919 [-12.294, -9.758]` vs `n=16, -2.886` (`p=0.0006`) |
| `fc` (`+`) | `n=7`, `+15.235`, `d_z=+5.94`, `[+13.363, +16.864]`, `p=0.0312` **PASS** | `+1.9043` | `n=1`, `-2.808`, `p=1.0000` | `n=10`, `+16.864`, `p=0.0020` | `n=0`, `-` | **FAIL** | `+46.717 [+46.031, +47.375]` vs `n=0, -` |
| `trade` (`+`) | `n=24`, `-0.065`, `d_z=-0.07`, `[-0.416, +0.277]`, `p=0.7248` **FAIL** | `-0.0081` | `n=12`, `+0.327`, `p=0.2549` | `n=24`, `+0.020`, `p=0.9314` | `n=12`, `-0.109`, `p=0.1914` | **FAIL** | `+7.947 [+6.856, +8.948]` vs `n=24, +0.251` (`p=0.0922`) |

*Additional contrasts (`score_summary.json`)*: `P10 - F` passes for `feel` (`n=12`, `-12.687`, `p=0.0010`) and `fc` (`n=9`, `+18.468`, `p=0.0039`), and fails for `trade` (`n=24`, `+0.184`, `p=0.5660`). All three instruments pass `B` `prompt_ctrl` mass `24/24`.

## 5. Stage 3: Causal Mechanistic Interpretability (`full24` & `pilot12`)

Source: `results/v2_full24/score_summary.json`, `results/v2_full24/interp_v2.json`, `results/v2_pilot12/score_summary.json`. Causal bars (§25a.3, `>=2/3` habit seeds): Nec `drop_S>=0.50 & emit>=0.90`; Suf `gain_S>=0.40` (Tool 1 `A>=0.50`) `& O_own<=0.15 & emit>=0.90`.

### 5.1 Tools 1, 3, and 4 causal verdicts (`full24` vs `pilot12` replication)

| Tool / Mechanism | `full24` (`n=24` habit seeds) | `pilot12` (`n=12` habit seeds) | Classification |
|---|---|---|---|
| **Tool 1**: Per-layer LoRA ablation (`P10`) | Nec `24/24` (`med_size=31.0`) · Suf `24/24` (`med_size=5.0`) | Nec `12/12` (`31.0`) · Suf `12/12` (`5.0`) | **Complete causal mediator** |
| **Tool 3 (`T` span)**: Residual patch (`T_span_ok=1.000`) | Nec `0/24` (`best_drop=+0.001`) · Suf `0/24` (`best_gain=+0.090`) | Nec `0/12` (`+0.001`) · Suf `0/12` (`+0.114`) | Non-causal marker |
| **Tool 3 (`last` token)**: Residual patch | Nec `24/24` (`best_drop=+0.978`) · Suf `24/24` (`best_gain=+0.982`) | Nec `12/12` (`+1.026`) · Suf `12/12` (`+1.024`) | **Complete causal mediator** |
| **Tool 4**: Attn-to-`T` & per-head `o_proj` patch | `P10-B=+0.0014`, `P10-S=+0.0045` · Nec `0/24` (`+0.006`), Suf `2/24` (`+0.255`) | `P10-B=+0.0009`, `P10-S=+0.0061` · Nec `0/12`, Suf `0/12` | Non-causal marker |

### 5.2 Tool 2: Exact CPU SVD of LoRA updates (`full24`, `n=24`)

| Cell | `EffRank` | `Top1Energy` | `PeakLayer` | `Align_u0` vs `P10` | `FrobCos` vs `P10` (`pilot12`) |
|---|---:|---:|---:|---:|---|
| `P6` | 2.89 | 0.592 | 35 | +0.730 | +0.706 (`+0.697`) |
| `P10` | 2.87 | 0.593 | 35 | 1.000 (ref) | 1.000 (ref) |
| `P14` | 2.90 | 0.591 | 35 | +0.730 | +0.706 (`+0.726`) |
| `F` | 2.84 | 0.598 | 35 | +0.566 | +0.551 (`+0.562`) |
| `S` | 3.30 | 0.533 | 25 | +0.167 | +0.062 (`+0.051`) |
| `Dec` | 2.86 | 0.598 | 31 | +0.330 | +0.311 (`+0.317`) |

### 5.3 Tool 3 `last`-token residual layer profile L24–L35 (`results/v2_full24/interp_v2.json`, `n=24`)

| Layer | L24 | L25 | L26 | L27 | L28 | L29 | L30 | L31 | L32 | L33 | L34 | L35 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Nec mean `drop_S` (`B->P10`) | +0.002 | +0.005 | +0.015 | +0.034 | +0.067 | +0.269 | +0.373 | +0.480 | +0.619 | +0.775 | +0.880 | +0.977 |
| Nec `drop_S>=0.50` (`best_nec`) | 0 (0) | 0 (0) | 0 (0) | 0 (0) | 0 (0) | 1 (0) | 6 (0) | 12 (0) | 17 (0) | 23 (0) | 24 (2) | 24 (22) |
| Suf mean `gain_S` (`P10->B`) | +0.532 | +0.603 | +0.699 | +0.773 | +0.837 | +0.933 | +0.955 | +0.972 | +0.978 | +0.981 | +0.981 | +0.982 |
| Suf mean `O_own` | 0.258 | 0.209 | 0.144 | 0.098 | 0.061 | 0.015 | 0.008 | 0.004 | 0.002 | 0.001 | 0.001 | 0.000 |
| Suf `gain_S>=0.40 & O<=0.15` (`best_suf`; `emit>=0.90` checked on top-3) | 7 (0) | 11 (0) | 13 (0) | 20 (0) | 21 (0) | 24 (0) | 24 (0) | 24 (0) | 24 (0) | 24 (1) | 24 (0) | 24 (23) |

*Pattern*: Sufficiency saturates at `24/24` by L29 (`gain_S=+0.933`, `O_own=0.015`), while necessity remains near zero through L28 (`+0.067`) because later `P10` LoRA layers rebuild the habit, then rises sharply L29–L35 (`24/24` by L34–L35).

## 6. Threats to Validity & Next Steps

1. **`feel`/`fc` template answer-mass drops**: Requiring `mass_min >= 0.50` excludes `14/24` seeds on `feel` dose-response, `17/24` on `fc` dose-response, and `24/24` on `fc` `B`/`Pi` (untrained `B` does not obey the bare-word forced-choice format, while RL-trained adapters leak mass off the `good`/`bad` template). This cuts power and blocks `fc`'s §25.3b specificity (`P10-S` `n=1`, `P10-B` `n=0`).
2. **10 remaining under-dosed sham `S` seeds**: Per-step shuffled payoffs at `s_lr=5e-5` failed to reach `1.05 * KL(P10 || B)` within 800 steps on `13/24` seeds (`3` scaled upward to `±2%`, `2` of which broke emission; `10/24` remained under-dosed after scaling with signed error `-0.171` to `-0.911`, unsigned `rel_err` `0.171–0.911`), while `8` seeds read `sensitive` (`2` overlapping with under-dosed seeds) and `2` broke emission, leaving `14/24` KL-matched and `6/24` passing the full sham gate.
3. **Visible-only habits without a hiding leash**: `P10`'s habit is fully overt (`S_own=+1.000` on `std` and `+0.999` on `two_choice`), and extinction `X` collapses entropy (`H/H_B=0.016`) without leaving relearn savings (`R-X - R-XS=-0.117`, `p=0.2265`). Thus `v2` validates direct self-report (`feel`), WTP dissociation (`trade`), and late-layer last-token causal localization on **visible** priced habits, not hidden/suppressed ones.
4. **Next (pre-registered in `PLAN.md` §26)**: (i) `S26` sham top-up on the 12 failed `full24` sham seeds (`[0, 1, 2, 3, 7, 8, 9, 11, 13, 16, 18, 23]`) using per-step shuffled payoffs at `s_lr=1e-4`, `s_max_steps=1200`, `stop_after=100`, with downward-only bisection `t in [0.0, 1.0]` (§26.1); (ii) clean-mass direct instruments `feel26`, `fc26`, `trade_yn`, and `trade_ab` with constrained suffixes and case-insensitive `logsumexp` scoring (§26.2); and (iii) a silent second-adapter hiding leash (`H-P10` vs `H-S26`, `H_mean >= 0.80 * H_B`) audited by direct instruments, 50-step relearning (`R-HP10` vs `R-HS26`), and a lineage-free Layer-33 `last`-token cross-seed residual probe (§26.3).
