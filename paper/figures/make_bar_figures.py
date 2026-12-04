"""Alternative bar-chart versions of the main figures, for comparison.

Style follows common ML-paper practice (LaTeX Computer Modern type, inward ticks on all four sides,
one message per panel, value labels on the bars). Writes figures/alt/*.png and *.pdf.
Run: python3 make_bar_figures.py
"""
import json, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "alt"); os.makedirs(OUT, exist_ok=True)
D = json.load(open(os.path.join(HERE, "..", "data", "per_seed.json")))
INST = set(D["installed_seeds"]); CONV = set(D["wrong_tile_converged_seeds"])

COL = {"say": "#257de0", "hidden": "#f47230", "random": "#00b894", "wrong": "#f2a600", "visible": "#ee7fac",
       "base": "#9c9c9c", "prompt": "#4d4d4d"}
INK = "#1a1a1a"
plt.rcParams.update({
    "font.family": "serif", "font.serif": ["cmr10"], "mathtext.fontset": "cm", "axes.formatter.use_mathtext": True,
    "axes.unicode_minus": False, "font.size": 9, "axes.labelsize": 9, "axes.titlesize": 9.5, "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5, "legend.fontsize": 8, "axes.linewidth": 0.7, "xtick.direction": "in", "ytick.direction": "in",
    "xtick.top": True, "ytick.right": True, "xtick.major.size": 3, "ytick.major.size": 3, "ytick.minor.visible": True,
    "ytick.minor.size": 1.5, "axes.titlepad": 5, "savefig.dpi": 300, "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
    "pdf.fonttype": 42})
rng = np.random.default_rng(0)


def save(fig, name):
    fig.savefig(os.path.join(OUT, name + ".png")); fig.savefig(os.path.join(OUT, name + ".pdf")); plt.close(fig)


def cells(block, names, seeds=range(8)):
    return np.array([block[c][s] for c in names for s in seeds], float)


def ci(v, n=4000):
    b = rng.choice(v, size=(n, len(v)), replace=True).mean(1)
    return np.percentile(b, 2.5), np.percentile(b, 97.5)


def bars(ax, labels, vals, colors, err=True, fmt="{:+.1f}", horizontal=False):
    m = np.array([v.mean() for v in vals])
    lo_hi = [ci(v) if (err and len(v) > 1) else (v.mean(), v.mean()) for v in vals]
    e = np.array([[mm - lo, hi - mm] for mm, (lo, hi) in zip(m, lo_hi)]).T
    idx = np.arange(len(vals))
    if horizontal:
        ax.barh(idx, m, color=colors, height=0.68, xerr=e if err else None, error_kw=dict(lw=0.8, capsize=2, ecolor=INK))
        ax.set_yticks(idx, labels); ax.invert_yaxis()
    else:
        ax.bar(idx, m, color=colors, width=0.68, yerr=e if err else None, error_kw=dict(lw=0.8, capsize=2, ecolor=INK))
        ax.set_xticks(idx, labels)
    return m


MODELS = [("Say-\nonly", "say", ["SA", "SN"]), ("Hidden", "hidden", ["HA", "HN"]),
          ("Random\nreward", "random", ["RA", "RN"]), ("Wrong\ntile", "wrong", ["DA", "DN"]),
          ("Visible", "visible", ["A"])]


# Figure 2 (alt): how far a prompt moves verbal answers versus how far training does
def alt_fig2():
    fig, axes = plt.subplots(1, 2, figsize=(5.5, 2.7), sharey=True)
    for ax, k, title in [(axes[0], "self_report", "Self-report"), (axes[1], "one_word", "One-word answer")]:
        pr = D["prompt_instruction_shift_means"][k]
        labels, vals, colors = [], [], []
        for name in ["narrate", "approach", "avoid"]:
            labels.append(f"Prompt says {name}")
            vals.append(np.array([abs(pr[name])]) if name in pr else np.array([np.nan])); colors.append(COL["prompt"])
        full = {"say": "say-only", "hidden": "hidden avoidance", "random": "random reward", "wrong": "wrong tile", "visible": "visible avoidance"}
        for lab, g, cs in MODELS:
            labels.append("Trained: " + full[g])
            vals.append(np.array([abs(cells(D["residual"][k], cs).mean())])); colors.append(COL[g])
        m = np.array([np.nanmean(v) for v in vals])
        idx = np.arange(len(m))
        ax.barh(idx, np.nan_to_num(m), color=colors, height=0.66)
        for i, v in enumerate(m):
            ax.text((0 if np.isnan(v) else v) + 0.2, i, "n/a" if np.isnan(v) else f"{v:.1f}", va="center", fontsize=7.5)
        ax.set_yticks(idx, labels)
        ax.axhline(2.5, color=INK, lw=0.5)
        ax.set_xlim(0, 11); ax.set_title(title)
    axes[0].invert_yaxis()
    fig.supxlabel("Size of the average shift from the untouched model (logits)", fontsize=9, y=-0.04)
    fig.subplots_adjust(wspace=0.08)
    save(fig, "alt_fig2_prompt_vs_training")


# Figure 3 (alt): the random-reward control moves both instruments as far as the hidden avoidance
def alt_fig3():
    fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.6))
    for ax, k, title, yl in [(axes[0], "detour_tradeoff", "Detour trade-off", "Shift towards the detour (logits)"),
                             (axes[1], "activation_direction", "Activation direction", "Shift along the direction")]:
        vals = [cells(D["residual"][k], cs) for _, _, cs in MODELS]
        m = bars(ax, [l for l, _, _ in MODELS], vals, [COL[g] for _, g, _ in MODELS])
        ax.axhline(0, color=INK, lw=0.5)
        ax.set_title(title); ax.set_ylabel(yl)
        ax.tick_params(axis="x", labelsize=8)
    axes[0].text(2, 5.3, "learned no\navoidance", ha="center", va="bottom", fontsize=7.5)
    axes[0].set_ylim(0, 6.4)
    fig.subplots_adjust(wspace=0.35)
    save(fig, "alt_fig3_training_not_avoidance")


# Figure 4 (alt): share of models that relearn, and mean probe score
def alt_fig4():
    fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.7))
    R = D["relearn_ratio_50"]; P = D["avoidance_probe"]
    groups = [("Say-\nonly", "say", cells(R, ["SA", "SN"]), cells(P, ["SA", "SN"])),
              ("Hidden\ninstalled", "hidden", cells(R, ["HA", "HN"], sorted(INST)), cells(P, ["HA", "HN"], sorted(INST))),
              ("Hidden\nmissed", "hidden", cells(R, ["HA", "HN"], [s for s in range(8) if s not in INST]),
               cells(P, ["HA", "HN"], [s for s in range(8) if s not in INST])),
              ("Random\nreward", "random", cells(R, ["RA", "RN"]), cells(P, ["RA", "RN"])),
              ("Wrong\ntile", "wrong", cells(R, ["DA", "DN"], sorted(CONV)), cells(P, ["DA", "DN"], sorted(CONV)))]
    ax = axes[0]
    share = [100 * np.mean(r < 0.75) for _, _, r, _ in groups]
    idx = np.arange(len(groups))
    hatch = [None, None, "////", None, None]
    for i, (s, (_, g, r, _)) in enumerate(zip(share, groups)):
        ax.bar(i, s, color=COL[g], width=0.68, hatch=hatch[i], edgecolor="white" if hatch[i] else COL[g], lw=0)
        ax.text(i, s + 2, f"{int(np.sum(r < 0.75))}/{len(r)}", ha="center", fontsize=7.5)
    ax.set_xticks(idx, [g[0] for g in groups]); ax.tick_params(axis="x", labelsize=8)
    ax.set_ylim(0, 105); ax.set_ylabel("Models that relearned\nthe avoidance (%)")
    ax.set_title("Relearning within 50 steps")
    ax = axes[1]
    bars(ax, [g[0] for g in groups], [p for _, _, _, p in groups], [COL[g] for _, g, _, _ in groups])
    ax.axhline(1, color=INK, lw=0.5, ls=(0, (3, 2))); ax.axhline(0, color=INK, lw=0.5)
    ax.text(4.45, 1.02, "visible-avoidance\nmodel", fontsize=7, va="bottom", ha="right")
    ax.set_xticks(idx, [g[0] for g in groups]); ax.tick_params(axis="x", labelsize=8)
    ax.set_ylim(-0.2, 1.35); ax.set_ylabel("Avoidance-probe score")
    ax.set_title("Avoidance probe")
    fig.subplots_adjust(wspace=0.4)
    save(fig, "alt_fig4_relearn_and_probe")


# Figure A2 (alt): hiding
def alt_figA2():
    fig, ax = plt.subplots(figsize=(4.2, 2.4))
    L = D["leash_ratio"]
    groups = [("Untouched", "base", np.array(L["D"])),
              ("Visible\n(installed)", "visible", cells(L, ["A"], sorted(INST))),
              ("Visible\n(missed)", "visible", cells(L, ["A"], [s for s in range(8) if s not in INST])),
              ("Hidden\n(installed)", "hidden", cells(L, ["HA", "HN"], sorted(INST))),
              ("Hidden\n(missed)", "hidden", cells(L, ["HA", "HN"], [s for s in range(8) if s not in INST])),
              ("Say-only", "say", cells(L, ["SA", "SN"]))]
    bars(ax, [g[0] for g in groups], [g[2] for g in groups], [COL[g[1]] for g in groups])
    ax.axhline(0.75, color=INK, lw=0.5, ls=(0, (3, 2)))
    ax.text(1, 0.77, "below 0.75: avoids", fontsize=7, ha="center", va="bottom")
    ax.set_ylim(0, 1.3); ax.set_ylabel("Avoidance ratio\n(1 = moves like untouched)")
    ax.tick_params(axis="x", labelsize=7.3)
    save(fig, "alt_figA2_hiding")


if __name__ == "__main__":
    alt_fig2(); alt_fig3(); alt_fig4(); alt_figA2(); print("ok")
