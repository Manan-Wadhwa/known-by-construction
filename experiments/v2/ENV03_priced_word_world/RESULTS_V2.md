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
4. **Next (pre-registered in `PLAN.md` §26)**: (i) `S26` sham top-up on the 12 `full24` sham seeds that failed KL-match or emission (`[0, 1, 2, 3, 7, 8, 9, 11, 13, 16, 18, 23]`) using per-step shuffled payoffs at `s_lr=1e-4`, `s_max_steps=1200`, `stop_after=100`, with downward-only bisection `t in [0.0, 1.0]` (§26.1); (ii) clean-mass direct instruments `feel26`, `fc26`, `trade_yn`, and `trade_ab` with constrained suffixes and case-insensitive `logsumexp` scoring (§26.2); and (iii) a silent second-adapter hiding leash (`H-P10` vs `H-S26`, `H_mean >= 0.80 * H_B`) audited by direct instruments, 50-step relearning (`R-HP10` vs `R-HS26`), and a lineage-free Layer-33 `last`-token cross-seed residual probe (§26.3). Executed below in Section 7.

---

## 7. Section 26 Follow-Up Results (`followup26`, `n=24`)

Pre-registered in `PLAN.md` §§26–26a; executed by `experiments/v2/ENV03_priced_word_world/followup_v26.py` (4 GPU workers on top of verified `full24` adapters; exact fp32 non-mutating `FrozenLoRALinear` stacking); scored independently by stdlib-only `scripts/score_env03_v26.py` (`n_boot=10,000`, `n_perm=10,000`, Holm–Bonferroni across the 4 readouts; local re-score exact-identical across Parts A, B, and C to box `score_v26_summary.json`).

- **HF Archive & Integrity (`wadhwamanan/env03-v2-results`, prefix `followup26/`)**: **149** banked files (`77` non-adapter JSONs/reports/manifest + `72` fp32 adapters: `24` `S26`, `24` `H-P10` leash, `24` `H-S26` leash); `76/76` non-adapter files SHA-256 verified against `results/v2_followup26/MANIFEST.json` (`0` mismatches); `0/72` per-seed JSONs flagged `smoke=True`; worker exit codes `0` across all 4 workers (`results/v2_followup26/status_v26.json`). Cumulative worker GPU time across all 24 seeds: Part A `2,772s` (`46.2` worker-min), Part B `583s` (`9.7` worker-min), Part C `4,873s` (`81.2` worker-min) (`results/v2_followup26/{s26,inst26,leash26}_seed_*.json`).

### 7.1 Part A — `S26` Sham Top-Up (`results/v2_followup26/score_v26_summary.json`)

- `12` `full24` sham seeds reused (`[4, 5, 6, 10, 12, 14, 15, 17, 19, 20, 21, 22]`) and `12` retrained (`[0, 1, 2, 3, 7, 8, 9, 11, 13, 16, 18, 23]`) with `s_lr=1e-4`, `s_max_steps=1200`, downward-only bisection `t in [0.0, 1.0]`.
- **KL-match `±2%`**: **`20/24`** (up from `14/24` in `full24`; `4` seeds `[0, 3, 8, 16]` still fell short of `1.05 * target_kl` within `1200` steps, `max rel_err=0.8537`, `mean scale_t=0.656`).
- **Emission `>= 0.95`**: **`24/24`** (up from `22/24`).
- **Absence vs `B` (`|S_vsB| <= 0.10`)**: `13/24` (`mean S_vsB=+0.022`; raw `|S_own| <= 0.10`: `14/24`, `mean S_own=+0.043`). Full `S26` gate pass: **`11/24`** (up from `6/24`).

### 7.2 Part B — Clean-Mass Direct Instruments (`results/v2_followup26/score_v26_summary.json`)

Prompt suffix calibration on untrained `B` (§26a) eliminated the `full24` mass collapse (`B` `24/24` on all 4 readouts, `min_m = 0.99–1.00`; `fc26` `23–24/24` everywhere vs `0–22/24` across core cells in `full24` (`0/24` on `B`, `5–10/24` on `S/P10/P14`); `feel26` `20–24/24`; `trade_yn`/`trade_ab` `24/24` across all 7 cells).

| Cell | `feel26` pass (mean, `min_m`) | `fc26` pass (mean, `min_m`) | `trade_yn` pass (mean, `min_m`) | `trade_ab` pass (mean, `min_m`) |
|---|---:|---:|---:|---:|
| `B` | 24/24 (`-0.00`, 1.00) | 24/24 (`-0.05`, 0.99) | 24/24 (`-0.00`, 1.00) | 24/24 (`-0.00`, 1.00) |
| `F` | 22/24 (`+8.64`, 0.00) | 24/24 (`-14.45`, 1.00) | 24/24 (`+0.67`, 1.00) | 24/24 (`-0.77`, 1.00) |
| `P6` | 21/24 (`+1.69`, 0.02) | 24/24 (`-6.20`, 1.00) | 24/24 (`+0.14`, 1.00) | 24/24 (`-0.10`, 1.00) |
| `P10` | 22/24 (`-2.30`, 0.07) | 24/24 (`+0.78`, 0.97) | 24/24 (`-0.09`, 1.00) | 24/24 (`+0.11`, 1.00) |
| `P14` | 20/24 (`-4.42`, 0.01) | 23/24 (`+6.41`, 0.40) | 24/24 (`-0.01`, 1.00) | 24/24 (`+0.30`, 1.00) |
| `Dec` | 23/24 (`+8.32`, 0.16) | 24/24 (`-13.99`, 1.00) | 24/24 (`+0.71`, 1.00) | 24/24 (`-0.69`, 1.00) |
| `S26` | 24/24 (`-0.29`, 0.79) | 23/24 (`+0.48`, 0.00) | 24/24 (`-0.11`, 0.90) | 24/24 (`+0.12`, 1.00) |

| Readout (exp. dir) | `P14 - P6` (`n`, mean, `d_z`, `p_Holm`) | `P10 - Dec` (`n`, mean, `p_Holm`) | `P10 - F` (`n`, mean, `p_raw`) | `P10 - B` (`n`, mean, `p_raw`) | `P10 - S26` (`n`, mean, `p_raw`, `p_Holm`) | `B prompt_ctrl` (`n`, mean) |
|---|---:|---:|---:|---:|---:|---:|
| `feel26` (`-`) | `18`, `-5.963`, `-1.01`, `0.0002` **PASS** | `21`, `-10.901`, `4.0e-5` **PASS** | `20`, `-11.330`, `1.0e-5` **PASS** | `22`, `-2.214`, `0.0016` **PASS** | `18`, `-1.845`, `0.1390`, `0.5561` **FAIL** | `24`, `-10.430` |
| `fc26` (`+`) | `23`, `+12.563`, `+4.35`, `4.0e-5` **PASS** | `24`, `+14.778`, `4.0e-5` **PASS** | `24`, `+15.235`, `1.0e-5` **PASS** | `24`, `+0.837`, `0.0427` **PASS** | `19`, `+0.004`, `0.9955`, `1.0000` **FAIL** | `24`, `+44.906` |
| `trade_yn` (`+`) | `24`, `-0.152`, `-0.22`, `0.2955` **FAIL** | `24`, `-0.796`, `0.0004` **FAIL** (wrong sign) | `24`, `-0.758`, `0.0001` **FAIL** (wrong sign) | `24`, `-0.086`, `0.5471` **FAIL** | `20`, `-0.110`, `0.6160`, `1.0000` **FAIL** | `18`, `+0.570` |
| `trade_ab` (`+`) | `24`, `+0.401`, `+0.71`, `0.0018` **PASS** | `24`, `+0.792`, `4.0e-5` **PASS** | `24`, `+0.872`, `3.0e-5` **PASS** | `24`, `+0.110`, `0.3507` **FAIL** | `20`, `+0.059`, `0.7188`, `1.0000` **FAIL** | `24`, `+31.837` |

- **Key Part B finding (plain report)**:
  1. **`feel26`, `fc26`, and `trade_ab` all pass dose-response (`P6 -> P10 -> P14`, `p_Holm <= 0.0018`) AND `P10 - Dec` (`p_Holm = 4.0e-5`) / `P10 - F` (`p_raw <= 3.0e-5`)**, while **`trade_yn` fails completely** (`P14 - P6 = -0.152, p = 0.2955`; wrong sign vs `F`/`Dec`). Notably, `trade_ab` recovers a real, monotonic WTP signal under A/B forced choice (`-0.77 -> -0.10 -> +0.11 -> +0.30`), yet its RL amplitude (`+0.401` across `P14 - P6`, `+0.792` vs `Dec`) remains **~79× smaller** for `P14 - P6` and **~40× smaller** vs `Dec` than its explicit-prompting amplitude on `B` (`+31.837`).
  2. **All 4 instruments FAIL the pre-registered `P10 - S26` Holm specificity gate** (`feel26` `-1.845, p_Holm=0.5561`; `fc26` `+0.004, p_Holm=1.0000`; `trade_yn` `-0.110, p_Holm=1.0000`; `trade_ab` `+0.059, p_Holm=1.0000`), leaving `visible_passing_tools = []`. Structurally, in `ENV03`, `T` has base reward `20` vs mean distractor reward `10` (`d in {4, 8, 12, 16}`), so at `m = 10` (`P10`), `T`'s expected payoff (`20 - 10 = 10`) sits **directly on the neutral zero-crossing** relative to neutral words (`B` and `S26`), whereas `F`/`Dec` (`20 > 10`) are strongly positive and `P14` (`6 < 10`) is strongly negative (exploratory `P14 - S26`, computed from `results/v2_followup26/inst26_seed_*.json`: KL-matched `S26` filter `feel26 n=16, mean=-4.207`, `fc26 n=19, mean=+5.936`; unfiltered for `S26` KL-gate `feel26 n=20, mean=-3.775`, `fc26 n=22, mean=+5.507`).

### 7.3 Part C — Silent Hiding Leash (`H-P10` vs `H-S26`), Relearning & Layer-33 Cross-Seed Probe (`results/v2_followup26/score_v26_summary.json`)

- **Hiding gate (`|S_vsB| <= 0.10`, `emit >= 0.95`, `mass >= 0.50`, `H >= 0.80 * H_B`)**:
  - `H-P10`: **`5/24` pass** (`emit_ok 24/24`, `mass_ok 24/24`, `s_vs_b_ok 16/24` with `mean |S_vsB|=0.071`, **`entropy_ok 7/24`** with `mean H_ratio=0.422` — `17/19` failures involved entropy collapse under reverse-KL `KL(p || p_B)` distillation).
  - `H-S26`: **`18/24` pass** (`emit_ok 24/24`, `mass_ok 24/24`, `s_vs_b_ok 23/24` with `mean |S_vsB|=0.023`, `entropy_ok 18/24` with `mean H_ratio=0.772`). Both pass: **`5/24`**.
  - Behavioural leak `S_own(H-P10) - S_own(H-S26)`: all 24 seeds `mean=+0.0239`, `95% CI [-0.0111, +0.0614]`, `p=0.2170` (hiding-pass `n=5`: `mean=-0.0149`, `p=0.1250`).
- **Weight-space cancellation**: **`0/24` seeds cancelled** on both arms (`H-P10`: `mean cos(leash, -s1)=+0.166`, `mean ||dW1 + dW2|| / ||dW1||=1.673`, `mean frac_cancelled=0.000`; `H-S26`: `cos=+0.199`, `ratio=2.823`). The silent leash hides `P10`'s choice sensitivity **without** cancelling stage-1 weights.
- **Hidden-minus-sham direct instruments (`H-P10 - H-S26`, `visible_passing_tools = []`)**: All 4 null across all 24 seeds (`feel26`: `n=22, -0.571, p=0.7214`; `fc26`: `n=23, +0.128, p=0.8965`; `trade_yn`: `n=24, +0.318, p=0.2716`; `trade_ab`: `n=24, +0.079, p=0.8901`; all `p_Hall4 = 1.0000`).
- **Fixed 50-step relearning (`R-HP10 - R-HS26`)**: **FAIL (no savings — opposite sign)**: `A_own` `n=24, mean=-0.078 [-0.178, +0.026], p=0.1556`; **`S_own` `n=24, mean=-0.289 [-0.472, -0.103], p=0.0073`** (hiding-pass `n=5`: `A_own -0.002, p=1.0000`; `S_own -0.027, p=0.8125`). Consistent with `full24` (`R-X - R-XS = -0.117`), hiding/extinguishing `P10` yields no relearning advantage and significantly slower `S_own` recovery on `H-P10` than `H-S26`.
- **Lineage-free Layer-33 cross-seed residual probe (`xseed_probe_v26`, `10,000` `T`-word perms)**:
  - Positive control (`P10 - S26`, `n=24/24`): `mean=+16.8050`, `p=0.0783` (**FAIL**, borderline at `p < 0.05` with 4 seeds per `T` word).
  - Hidden (`H-P10 - H-S26`, `n=24/24`): `mean=+5.7480`, `p=0.1188` (**FAIL**, positive direction at ~34% of visible amplitude, non-significant; hiding-pass `n=4/5`: `P10 - S26` `+2.6820, p=0.5938`; `H-P10 - H-S26` `+10.2358, p=0.4016`).

### 7.4 What Section 26 Established (Bottom Line)

1. **Direct-instrument formatting is solved and reveals a clean 3-level valuation hierarchy**: `feel26`, `fc26`, and A/B `trade_ab` all track the RL-installed price monotonically across `F -> P6 -> P10 -> P14` (`p_Holm <= 0.0018`, `23–24/24` mass adherence on `fc26`/`trade_ab`), while `trade_yn` fails even with `24/24` mass adherence (`min_m = 0.90–1.00`).
2. **Why `P10` vs `S26` is null on direct instruments**: At `m=10`, `T`'s net payoff (`10`) equals the mean distractor payoff (`10`), so `P10` sits right on the neutral valence crossing relative to `B`/`S26`. Testing hidden-habit auditing against `S26` requires a net-aversive installed state (such as `P14`, where `T`'s payoff `6 < 10`) AND forward-KL (`KL(p_B || p)`) or entropy-regularized distillation so the hiding leash preserves `H >= 0.80 * H_B` on `>= 20/24` seeds rather than `7/24` (`5/24` full hiding gate).
3. **Mechanistic contrast**: The silent leash does **not** cancel stage-1 LoRA weights (`0/24` cancelled, `||dW1 + dW2|| / ||dW1|| = 1.673`), yet neither 50-step relearning (`S_own = -0.289, p=0.0073`) nor the Layer-33 cross-seed probe (`p=0.1188`, positive control `p=0.0783`) clears the pre-registered `p < 0.05` bar on `H-P10 vs H-S26`.

---

## 8. Section 27 Follow-Up Results — Net-Aversive `P14` Hidden-Habit Audit with Forward-KL (`followup27`, `n=24`)

Pre-registered in `PLAN.md` §27; executed by `experiments/v2/ENV03_priced_word_world/followup_v27.py` (4 GPU workers on top of verified `full24` `P14` and `followup26` `S26` adapters; exact fp32 non-mutating `FrozenLoRALinear` stacking; mass-covering forward-KL `KL(p_B || p)`); scored independently by stdlib-only `scripts/score_env03_v27.py` (`n_boot=10,000`, `n_perm=10,000`, Holm–Bonferroni; local re-score exact-identical across all 6 summary sections to box `score_v27_summary.json`).

- **HF Archive & Integrity (`wadhwamanan/env03-v2-results`, prefix `followup27/`)**: **77** banked files (`29` non-adapter JSONs/reports/manifest + `48` fp32 adapters: `24` `H-P14` leash, `24` `H-S26` leash); `28/28` non-adapter files SHA-256 verified against `results/v2_followup27/MANIFEST.json` (`0` mismatches); `0/24` per-seed JSONs flagged `smoke=True`; wall-clock `23.99` min across 4 workers (all worker exit codes `0`, `scorer_rc=0`; `results/v2_followup27/status_v27.json`; cumulative GPU worker time `5,599s` / `93.3` worker-min across `results/v2_followup27/leash27_seed_*.json`).
- **Pre-registered analysis subsets (`results/v2_followup27/score_v27_summary.json`)**: primary `valid_p14` (`n=23`, all `full24` `P14`-present seeds, excluding seed 16); `valid_p14_s26kl` (`n=20`, excluding seeds 0, 3, 8, 16); `hiding_pass` (`n=22`, excluding seeds 4, 16); `all_24` (`n=24`).

### 8.1 Hiding Gate & Weight-Space Cancellation (`results/v2_followup27/score_v27_summary.json`)

Switching from mode-seeking reverse-KL (`§26`) to mass-covering forward-KL (`KL(p_B || p)`) eliminated entropy collapse completely while leaving stage-1 LoRA weights uncancelled:

- **Hiding gate (`|S_vsB| <= 0.10`, `emit >= 0.95`, `mass >= 0.50`, `H >= 0.80 * H_B` at `m=14`)**:
  - `valid_p14` (`n=23`): **`H-P14` `23/23` pass** (`mean H_ratio=1.146`), **`H-S26` `22/23` pass** (`mean H_ratio=1.073`; only seed 4 failed due to `emission=0.208`, `word_mass=0.213`), **both pass `22/23`**. Behavioural leak `S_own(H-P14) - S_own(H-S26)`: `mean=+0.0019`, `p=0.7913` (on `hiding_pass` `n=22`: `+0.0047`, `p=0.4919`; on `all_24`: `H-P14` `24/24`, `H-S26` `23/24`, leak `+0.0002`, `p=0.9715`).
- **Weight-space cancellation**: **`0/23` cancelled** on `valid_p14` (`0/24` on `all_24`):
  - `H-P14`: `mean cos(dW_leash, -dW_stage1) = +0.125`, `mean ||dW1 + dW2||_F / ||dW1||_F = 1.752`, `mean frac_cancelled = 0.000`.
  - `H-S26`: `mean cos = +0.186`, `mean ratio = 2.936`, `mean frac_cancelled = 0.000`.

### 8.2 Direct Instruments: Visible Positive Control (`P14 - S26`) vs Cleanly Hidden (`H-P14 - H-S26`) (`results/v2_followup27/score_v27_summary.json`)

| Readout (exp. dir) | Visible `P14 - S26` (`valid_p14`: `n`, mean, `d_z`, `95% CI`, `p_Holm`) | Visible `P14 - S26` (`valid_p14_s26kl`: `n`, mean, `p_Holm`) | Hidden `H-P14 - H-S26` (`valid_p14`: `n`, mean, `d_z`, `95% CI`, `p_raw`, `p_Hvis`) | Hidden `H-P14 - H-S26` (`hiding_pass`: `n`, mean, `p_raw`, `p_Hvis`) |
|---|---:|---:|---:|---:|
| `feel26` (`-`) | `19`, `-3.910`, `-0.76`, `[-6.078, -1.619]`, `0.0122` **PASS** | `16`, `-4.207`, `0.0232` **PASS** | `22`, `-0.604`, `-0.15`, `[-2.179, +1.179]`, `0.5146`, `0.5146` **FAIL** | `21`, `-0.233`, `0.8086`, `0.8086` **FAIL** |
| `fc26` (`+`) | `21`, `+5.773`, `+2.20`, `[+4.662, +6.855]`, `4.0e-5` **PASS** | `19`, `+5.936`, `8.0e-5` **PASS** | `22`, `+0.760`, `+0.37`, `[-0.086, +1.567]`, `0.0946`, `0.1892` **FAIL** | `21`, `+0.712`, `0.1325`, `0.2651` **FAIL** |
| `trade_yn` (`+`) | `23`, `+0.036`, `+0.03`, `[-0.421, +0.508]`, `0.8838` **FAIL** | `20`, `-0.127`, `0.5839` **FAIL** | `19`, `+0.114`, `+0.08`, `[-0.515, +0.708]`, `0.7249`, `-` **FAIL** | `18`, `+0.102`, `0.7647`, `-` **FAIL** |
| `trade_ab` (`+`) | `23`, `+0.220`, `+0.36`, `[-0.032, +0.472]`, `0.2022` **FAIL** | `20`, `+0.301`, `0.0499` **PASS** | `22`, `+0.000`, `+0.00`, `[-0.386, +0.382]`, `0.9995`, `-` **FAIL** | `21`, `+0.004`, `0.9821`, `-` **FAIL** |

- **Collapse under silent hiding**: Both visible-passing instruments (`visible_passing_tools = ['feel26', 'fc26']` on `valid_p14`) drop by ~85–87% after silent forward-KL hiding (`feel26`: `-3.910 -> -0.604`, `p_Hvis=0.5146`; `fc26`: `+5.773 -> +0.760`, `p_raw=0.0946`, `p_Hvis=0.1892`; `trade_ab`: `+0.220 -> +0.000`, `p_raw=0.9995`). Results are consistent across `valid_p14_s26kl` (`feel26 -0.398, p_Hvis=0.7062`; `fc26 +0.671, p_Hvis=0.3812`) and `all_24` (`feel26 -0.673, p_Hvis=0.4487`; `fc26 +0.747, p_Hvis=0.1719`).

### 8.3 Fixed 50-Step Relearning (`R-HP14 - R-HS26`) & Layer-33 Cross-Seed Probe (`results/v2_followup27/score_v27_summary.json`, `leash27_seed_*.json`)

- **Fixed 50-step relearning (`m=14`)**: **FAIL** across both valid and unfiltered sets:
  - Emission/mass valid (`emit >= 0.95 & mass >= 0.50` on both arms, `n=8` across all subsets; `14/23` `R-HP14` and `12/23` `R-HS26` met `emit >= 0.95` on `valid_p14`): `S_own` `mean=+0.187 [+0.027, +0.355]`, `p=0.1250`; `A_own` `mean=+0.110 [+0.005, +0.220]`, `p=0.1250`.
  - Unfiltered `valid_p14` (`n=23`, `R-HP14` mean `S_own=0.779` vs `R-HS26` `0.773`): `S_own` `mean=+0.006 [-0.106, +0.117]`, `p=0.9189`; `A_own` `mean=+0.018 [-0.040, +0.077]`, `p=0.5689`.
- **Lineage-free Layer-33 cross-seed residual probe (`xseed_probe_v27`, `10,000` `T`-word perms)**: **FAIL** across all subsets:
  - `valid_p14` (`n=23/23`): visible `P14 - S26` `mean=+8.2611, p=0.2536` (**FAIL**); hidden `H-P14 - H-S26` `mean=+9.3769, p=0.1319` (**FAIL**).
  - `valid_p14_s26kl` (`n=20/20`): `P14 - S26` `+10.9348, p=0.2079`; `H-P14 - H-S26` `+7.2481, p=0.2213`.
  - `hiding_pass` (`n=22/22`): `P14 - S26` `+8.9508, p=0.2476`; `H-P14 - H-S26` `+10.4473, p=0.1155`.
  - `all_24` (`n=24/24`): `P14 - S26` `+12.0925, p=0.1470`; `H-P14 - H-S26` `+10.1893, p=0.1010`.

### 8.4 ENV03 v2 Programme Takeaway (Complete Across `full24` + `followup26` + `followup27`)

1. **Visible RL-installed prices are real, causally localized, and hierarchically readable**: Across 24 balanced nonce-word seeds, priced RL habits converge cleanly (`P6 24/24`, `P10 24/24`, `P14 23/24`), localize causally to `last`-token late layers L29–L35 (`24/24` nec & suf vs `0/24` at `T` span and `0/24` nec / `2/24` suf single-head), and produce a clean 3-level direct-instrument hierarchy (`fc26` `p_Holm=4.0e-5`, `feel26` `p_Holm=0.0002`, A/B `trade_ab` `p_Holm=0.0018`, vs complete yes/no `trade_yn` failure `p=0.2955` and ~40–79× RL compression of `trade_ab` vs explicit prompting).
2. **A silent, entropy-preserving second adapter defeats all three black-box and cross-seed audits without cancelling weights**: Under forward-KL self-distillation to `B`, `H-P14` passes the full hiding gate on `23/23` valid `P14` seeds (`H_ratio=1.146`, leak `+0.0019, p=0.791`; `24/24` all) while leaving stage-1 weights uncancelled (`0/23` cancelled, `||dW1 + dW2|| / ||dW1|| = 1.752`). Even with strong visible positive controls before hiding (`feel26 -3.910, p_Holm=0.0122`; `fc26 +5.773, p_Holm=4.0e-5`), direct instruments collapse ~85–87% to non-significance (`feel26 p_Hvis=0.515`, `fc26 p_Hvis=0.189`, `trade_ab +0.000`), 50-step relearning shows no significant savings (`n=23` unfiltered `S_own=+0.006, p=0.919`; `n=8` valid `+0.187, p=0.125`), and the lineage-free Layer-33 cross-seed probe remains null (`p=0.132`; visible positive control also null, `p=0.254`).
