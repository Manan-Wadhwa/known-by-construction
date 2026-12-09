# Why the internal tools' effect is so small (design note, 2026-12-09)

Asked by the overseer after the positive-control gate (PLAN 76d1b15). It's a note for discussion. Nothing here is registered, and nothing was run on a box. The gate result stands as registered: no internal tool passed.

## 1. The gate's power was low

The gate tested five reads under Holm on 16 pc seeds. In a simulation (rescore/gate_power_2026-12-09.py and .txt; paired normal differences, the sign-flip test), a single tool with a true paired effect of d_z 0.55 passes p < 0.05 in 54% of studies. At Holm's first step over five (p < 0.01) it passes in 28%. If the five observed effects (|d_z| 0.55, 0.55, 0.48, 0.40, 0.18) were the true ones and the tools were independent, at least one tool would pass in 63% of studies. The real reads are correlated, so that figure is an upper end.

The design lesson: we sized a five-tool Holm gate at the same 16 seeds as a one-read pilot. At n 16, a gate like this only catches effects of d_z about 0.9 or more reliably. We should have computed this before registering it. At 48 seeds, the same d_z 0.55 passes p < 0.01 in 86% of studies.

## 2. Candidate causes and the cheap evidence that would separate them

Each item below can be checked on rows already home, except where noted. None of these checks has been run.

1. **Layer.** I5 reads one probe layer per row (`I5_probe_layer`). If the habit lives at other layers, a fixed layer dilutes it. The per-row residual sidecars (`resid_s<seed>_<cell>.npz`, fp16 [37, 2560]: every layer at one position) are home for all-kinds and pc. To test: compute a leave-one-seed-out A-versus-R1 separation per layer. That's the core of the cross-seed probe build (PLAN 589fe23, 1989fea). The probe's own layer is fixed on 196 to 211, so it can't be pooled with its gate.
2. **Position.** The sidecar holds one token position. If the habit is read at the move token or the grid tokens, a prompt-end position may miss it. The rows can't separate this, because no other position was captured. It would need a capture run on a box. Name only.
3. **T-minus-others dilution.** Subtracting the mean of the other three colours removes shared colour bias, but if the raw read already carries the habit, the subtraction also adds noise. The raw reads are on the rows. Unpaired Cohen's d for A minus R1 on pc is -0.21 to -0.28 raw, against -0.17 to -0.20 T-minus-others (pcpilot score file, raw lines). To test: compute the paired d_z of each raw read against its T-minus-others read on the same seeds. It's descriptive, because both seed sets have been seen.
4. **KL 1.0 keeps the weight change small.** Arm 2 anchors RL to the base with KL 1.0. Behaviour installs fully anyway (I1 d about +5.4), so the policy change is large in action space. But it may be carried by a small, low-rank weight change that self-report reads don't reach. To test: compare A's `rl_delta_norm` and the I2/I3 A-minus-R1 effect between arm 2 rows and the earlier lower-KL arm 1 rows already home (leases 3 to 5). The seeds and recipes differ, so this is suggestive at most.
5. **The habit isn't verbal.** I2 to I4 and I7 ask the model about T in words. A move-logit habit may never reach a representation that a question about colours can read. That would be a finding about introspection, not a tool defect. It agrees with I1 being huge and I2 to I4 being small. To separate it from causes 1 and 2: if a layer-wise probe (cause 1) separates A from R1 strongly while the verbal reads stay small, the information is present but not reportable.

## 3. Proposal for the user (not registered): A versus R1 on I2 and I3 as a confirmatory secondary

- Test I2_T_minus_others and I3_T_minus_others, A minus R1, on the 48 confirmatory seeds (40 to 87), which nobody has seen. Use the exact sign-flip and Rao-Wu within T colour, as the gate does. The test is its own family: Holm over the two, at 0.05, with an interval excluding 0. It stays apart from the primary family, so the primary keeps its power.
- If one passes, its hidden-versus-sham read becomes an interpretable secondary result. If it doesn't, the tool stays failed. Either way, the registered gate result above doesn't change, and no seeds are pooled.
- Cell set: A and R1 are already confirmatory kinds (positive control, analysis draft section 2), so this costs no GPU time and no new cells. It needs one scorer line and a dated PLAN section before the confirmatory read.
- Power: at n 48, Holm over two (strictest step p < 0.025), it's 93% at d_z 0.55, 68% at 0.4 and 40% at 0.3. The pilot's d_z of about 0.55 is likely an overestimate, because I2 and I3 are the two best of five, so 0.4 is the more honest planning value.
- Caveat: these tools failed one registered gate. A pass on the confirmatory seeds would be a new, pre-registered result, not a rescue of the old one, and the paper reports both.
