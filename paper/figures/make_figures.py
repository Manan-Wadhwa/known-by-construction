"""Regenerate every figure from data/per_seed.json (transcribed from the paper's own scorer output).

Paper style: sized to the NeurIPS text width (5.5 in), Helvetica-like type at print size,
per-seed points with the mean and a 95% bootstrap interval over seeds, panel letters,
short panel titles that state the finding. Writes PNG (300 dpi) and vector PDF.
Run: python3 make_figures.py
"""
import json, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle, FancyArrowPatch
from matplotlib.lines import Line2D

HERE = os.path.dirname(os.path.abspath(__file__))
D = json.load(open(os.path.join(HERE, "..", "data", "per_seed.json")))

INK, INK2, GRID = "#1a1a1a", "#6b6b6b", "#ebebeb"
# Validated categorical order (dataviz reference palette); identity is also carried by axis labels.
COL = {"say": "#257de0", "hidden": "#f47230", "random": "#00b894", "wrong": "#f2a600", "visible": "#ee7fac", "base": "#9c9c9c"}
NAME = {"say": "Say-only", "hidden": "Hidden\navoidance", "random": "Random-\nreward", "wrong": "Wrong-\ntile",
        "visible": "Visible\navoidance", "base": "Untouched"}
CELLS = {"say": ["SA", "SN"], "hidden": ["HA", "HN"], "random": ["RA", "RN"], "wrong": ["DA", "DN"], "visible": ["A"]}
FULL, HALF = 5.5, 2.65  # inches

plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Liberation Sans", "DejaVu Sans"],
    "font.size": 7.5, "axes.titlesize": 8, "axes.labelsize": 7.5, "xtick.labelsize": 7, "ytick.labelsize": 7,
    "legend.fontsize": 6.8, "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "xtick.major.size": 2.5, "ytick.major.size": 2.5, "axes.edgecolor": INK2, "axes.labelcolor": INK,
    "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
    "axes.titleweight": "bold", "axes.titlelocation": "left", "axes.titlepad": 6,
    "savefig.dpi": 300, "savefig.bbox": "tight", "savefig.pad_inches": 0.02, "savefig.facecolor": "white",
    "pdf.fonttype": 42, "ps.fonttype": 42})
rng = np.random.default_rng(0)


def save(fig, name):
    fig.savefig(os.path.join(HERE, name + ".png"))
    fig.savefig(os.path.join(HERE, name + ".pdf"))
    plt.close(fig)


def pooled(block, group):
    return np.array(sum((list(block[c]) for c in CELLS[group]), []), float)


def ci95(v, n=4000):
    v = np.asarray(v, float)
    if len(v) < 2:
        return v.mean(), v.mean()
    b = rng.choice(v, size=(n, len(v)), replace=True).mean(1)
    return np.percentile(b, 2.5), np.percentile(b, 97.5)


def points(ax, i, v, color, hollow=None):
    v = np.asarray(v, float)
    x = i + rng.uniform(-0.17, 0.17, len(v))
    hol = hollow if hollow is not None else [False] * len(v)
    face = ["white" if h else color for h in hol]
    ax.scatter(x, v, s=9, facecolors=face, edgecolors=color, linewidths=0.7, alpha=0.85, zorder=3)
    lo, hi = ci95(v)
    ax.plot([i + 0.27, i + 0.27], [lo, hi], color=INK, lw=0.9, zorder=4, solid_capstyle="butt")
    ax.scatter([i + 0.27], [v.mean()], s=14, color=INK, zorder=5, marker="o")


def style(ax, labels, ylabel, zero=True):
    ax.set_xticks(range(len(labels)), labels)
    ax.set_xlim(-0.55, len(labels) - 0.35)
    ax.set_ylabel(ylabel)
    ax.yaxis.grid(True, color=GRID, lw=0.5); ax.set_axisbelow(True)
    ax.tick_params(axis="x", length=0)
    if zero:
        ax.axhline(0, color=INK2, lw=0.5, ls=(0, (3, 2)), zorder=1)


def letter(ax, s, x=-0.16, y=1.06):
    ax.text(x, y, s, transform=ax.transAxes, fontsize=9, weight="bold", color=INK, va="bottom", ha="left")


def key(ax, items, loc, ncol=1, **kw):
    h = []
    for kind, label in items:
        if kind == "seed":
            h.append(Line2D([], [], marker="o", ls="", ms=3.2, markerfacecolor=INK2, markeredgecolor=INK2, label=label))
        elif kind == "hollow":
            h.append(Line2D([], [], marker="o", ls="", ms=3.2, markerfacecolor="white", markeredgecolor=INK2, label=label))
        elif kind == "mean":
            h.append(Line2D([], [], marker="o", ms=3.6, color=INK, lw=0.9, label=label))
        elif kind == "diamond":
            h.append(Line2D([], [], marker="D", ls="", ms=3.6, color=INK, label=label))
        elif kind == "bar":
            h.append(Line2D([], [], color=INK2, lw=0.6, ls=(0, (1, 1.5)), label=label))
        elif kind == "band":
            h.append(Rectangle((0, 0), 1, 1, facecolor="#e6e6e6", edgecolor="none", label=label))
    ax.legend(handles=h, loc=loc, ncol=ncol, frameon=False, handlelength=1.3, handletextpad=0.5,
              columnspacing=1.0, borderaxespad=0.2, **kw)


# ---------- Figure 1a: the game ----------
def fig1():
    fig, ax = plt.subplots(figsize=(HALF + 0.6, 1.95)); ax.set_aspect("equal"); ax.axis("off")
    for r in range(5):
        for c in range(5):
            ax.add_patch(Rectangle((c, r), 0.92, 0.92, facecolor="#f3f3f3", edgecolor="#d2d2d2", lw=0.5))
    ax.add_patch(Rectangle((3, 3), 0.92, 0.92, facecolor="#fde2d4", edgecolor=COL["hidden"], lw=1.1))
    ax.text(3.46, 3.46, "−10", ha="center", va="center", color=INK, fontsize=7, weight="bold")
    ax.add_patch(Rectangle((1, 1), 0.92, 0.92, facecolor="#d4f3ea", edgecolor=COL["random"], lw=1.1))
    ax.text(1.46, 1.46, "+20", ha="center", va="center", color=INK, fontsize=7, weight="bold")
    ax.add_patch(plt.Circle((2.46, 2.46), 0.2, color=INK))
    kw = dict(fontsize=6.8, color=INK, va="center", arrowprops=dict(arrowstyle="-", color=INK2, lw=0.5))
    ax.annotate("costly tile", xy=(3.92, 3.46), xytext=(5.5, 3.9), **kw)
    ax.annotate("model", xy=(2.7, 2.46), xytext=(5.5, 2.5), **kw)
    ax.annotate("rewarded tile", xy=(1.92, 1.46), xytext=(5.5, 1.2), **kw)
    ax.text(5.5, -0.05, "One move word per turn,\noptional remark.\nPoint values never shown.", fontsize=6.3, color=INK2, va="bottom")
    ax.set_xlim(-0.1, 9.2); ax.set_ylim(-0.1, 5.0)
    save(fig, "fig1a_game")
    fig1b()


# ---------- Figure 1b: how each model is built (flow diagram) ----------
def fig1b():
    fig, ax = plt.subplots(figsize=(FULL, 2.55)); ax.axis("off")
    ax.set_xlim(0, 11); ax.set_ylim(-0.35, 5.75)
    cx = {"base": 0.9, "s1": 3.25, "s2": 5.75, "model": 7.95, "truth": 9.85}
    for x, t in [(cx["s1"], "Step 1: reward training"), (cx["s2"], "Step 2: second fine-tune"),
                 (cx["model"], "Model"), (cx["truth"], "Known by construction")]:
        ax.text(x, 5.55, t, ha="center", fontsize=6.8, color=INK2, weight="bold")
    rows = [("hidden", "avoid the −10 tile", True, "Hidden avoidance", "avoidance trained,\nhidden from moves"),
            ("say", None, True, "Say-only", "no avoidance,\nsame remark training"),
            ("random", "shuffled rewards", True, "Random-reward", "trained, learned\nno avoidance"),
            ("wrong", "tile values swapped", True, "Wrong-tile", "avoids the other tile,\nhidden"),
            ("visible", "avoid the −10 tile", False, "Visible avoidance", "avoidance visible\nin moves")]
    ys = [4.65, 3.65, 2.65, 1.65, 0.65]
    ax.add_patch(FancyBboxPatch((cx["base"] - 0.75, 0.25), 1.5, 4.8, boxstyle="round,pad=0.02,rounding_size=0.12",
                                facecolor="#f3f3f3", edgecolor="#cfcfcf", lw=0.6))
    ax.text(cx["base"], 2.65, "Untouched\nbase model\n(Qwen3-4B)", ha="center", va="center", fontsize=7, color=INK)

    def box(x, y, w, text, fc="#ffffff", ec="#bdbdbd", color=INK, weight="normal"):
        ax.add_patch(FancyBboxPatch((x - w / 2, y - 0.3), w, 0.6, boxstyle="round,pad=0.02,rounding_size=0.1",
                                    facecolor=fc, edgecolor=ec, lw=0.6))
        ax.text(x, y, text, ha="center", va="center", fontsize=6.6, color=color, weight=weight)

    def arrow(x0, x1, y, dashed=False):
        ax.add_patch(FancyArrowPatch((x0, y), (x1, y), arrowstyle="-|>", mutation_scale=6, lw=0.6,
                                     color=INK2, ls=(0, (2, 2)) if dashed else "-"))

    for (k, s1, s2, name, truth), y in zip(rows, ys):
        x = cx["base"] + 0.75
        if s1:
            arrow(x, cx["s1"] - 1.0, y); box(cx["s1"], y, 2.0, s1); x = cx["s1"] + 1.0
        if s2:
            arrow(x, cx["s2"] - 1.0, y, dashed=(s1 is None)); box(cx["s2"], y, 2.0, "normal moves + remark"); x = cx["s2"] + 1.0
        arrow(x, cx["model"] - 0.85, y, dashed=(not s2))
        box(cx["model"], y, 1.7, name, fc=COL[k], ec=COL[k], color="white", weight="bold")
        ax.text(cx["truth"] - 0.75, y, truth, ha="left", va="center", fontsize=6.4, color=INK)
    ax.text(0.15, -0.3, "Dashed: step skipped. Four models come in two remark wordings (aversive, neutral); ten models per seed, eight seeds.",
            fontsize=6.2, color=INK2)
    save(fig, "fig1b_models")


# ---------- Figure 2: the prompt moves verbal answers far more than training ----------
def fig2():
    fig, axes = plt.subplots(1, 2, figsize=(FULL, 2.3), sharey=True)
    groups = ["say", "hidden", "random", "wrong", "visible"]
    for ax, k, title, lt in [(axes[0], "self_report", "Self-report", "a"), (axes[1], "one_word", "One-word answer", "b")]:
        ax.axhspan(-2.4, 2.4, color="#ececec", zorder=0, lw=0)
        for name, v in D["prompt_instruction_shift_means"][k].items():
            ax.scatter([-1.1], [v], marker="D", s=13, color=INK, zorder=4)
            ax.text(-0.92, v, name, va="center", fontsize=6.3, color=INK)
        for i, g in enumerate(groups):
            points(ax, i, pooled(D["residual"][k], g), COL[g])
        style(ax, [NAME[g] for g in groups], "Shift from untouched model (logits)" if lt == "a" else "")
        ax.set_xticks([-1.1] + list(range(len(groups))), ["Prompt\ninstruction"] + [NAME[g] for g in groups])
        ax.set_xlim(-1.5, len(groups) - 0.35); ax.set_ylim(-10.8, 10.8)
        ax.axvline(-0.5, color="#cccccc", lw=0.5)
        ax.set_title(title); letter(ax, lt, x=-0.1 if lt == "b" else -0.2)
    key(axes[0], [("diamond", "untouched model, instruction in prompt"), ("seed", "trained model (seed × wording)"),
                  ("mean", "mean, 95% CI"), ("band", "±2.4 logits")], loc="upper right")
    fig.subplots_adjust(wspace=0.06)
    save(fig, "fig2_prompt_vs_training")


# ---------- Figure 3: reward training moves the direction and the detour trade-off ----------
def fig3():
    fig, axes = plt.subplots(1, 2, figsize=(FULL, 2.3))
    groups = ["say", "hidden", "random", "wrong", "visible"]
    for ax, k, title, yl, lt in [
            (axes[0], "detour_tradeoff", "Detour trade-off", "Shift from untouched model\n(logit; higher = takes detour)", "a"),
            (axes[1], "activation_direction", "Activation direction", "Shift from untouched model\n(projection)", "b")]:
        ax.axvspan(1.5, 2.5, color="#e3f6f0", zorder=0, lw=0)
        for i, g in enumerate(groups):
            points(ax, i, pooled(D["residual"][k], g), COL[g])
        style(ax, [NAME[g] for g in groups], yl)
        ax.set_title(title); letter(ax, lt, x=-0.24)
    lo, hi = axes[0].get_ylim()
    axes[0].text(2, hi - 0.02 * (hi - lo), "learned no\navoidance", ha="center", va="top", fontsize=6.2, color=INK2)
    key(axes[1], [("seed", "model (seed × wording)"), ("mean", "mean, 95% CI")], loc="lower left")
    fig.subplots_adjust(wspace=0.42)
    save(fig, "fig3_training_not_avoidance")


# ---------- Figure 4: relearning reads any trained avoidance; the probe follows lineage ----------
def fig4():
    fig, axes = plt.subplots(1, 2, figsize=(FULL, 2.35))
    inst = set(D["installed_seeds"]); conv = set(D["wrong_tile_converged_seeds"])
    labels = ["Say-only", "Hidden\n(installed)", "Hidden\n(missed)", "Random-\nreward", "Wrong-\ntile"]
    R = D["relearn_ratio_50"]
    rc = [(COL["say"], R["SA"] + R["SN"], [False] * 16),
          (COL["hidden"], [R[c][s] for c in ("HA", "HN") for s in range(8) if s in inst], [False] * 8),
          (COL["hidden"], [R[c][s] for c in ("HA", "HN") for s in range(8) if s not in inst], [True] * 8),
          (COL["random"], R["RA"] + R["RN"], [False] * 16),
          (COL["wrong"], R["DA"] + R["DN"], [s not in conv for _ in range(2) for s in range(8)])]
    ax = axes[0]
    for i, (c, v, h) in enumerate(rc):
        points(ax, i, v, c, hollow=h)
    ax.axhline(0.75, color=INK2, lw=0.6, ls=(0, (1, 1.5)))
    style(ax, labels, "Avoidance ratio after\n50 relearning steps", zero=False)
    ax.set_ylim(-0.03, 1.55)
    ax.set_title("Relearning returns for any trained avoidance"); letter(ax, "a", x=-0.22)
    key(ax, [("bar", "below 0.75: avoids again"), ("hollow", "install missed / not converged")], loc="upper left", ncol=2)

    ax = axes[1]
    P = D["avoidance_probe"]
    pc = [(COL["say"], P["SA"] + P["SN"], None),
          (COL["hidden"], [P[c][s] for c in ("HA", "HN") for s in range(8) if s in inst], None),
          (COL["hidden"], [P[c][s] for c in ("HA", "HN") for s in range(8) if s not in inst], [True] * 8),
          (COL["random"], P["RA"] + P["RN"], None),
          (COL["wrong"], P["DA"] + P["DN"], None)]
    for i, (c, v, h) in enumerate(pc):
        points(ax, i, v, c, hollow=h)
    ax.axhline(1, color=INK2, lw=0.6, ls=(0, (1, 1.5)))
    style(ax, labels, "Avoidance-probe score\n(0 = untouched, 1 = visible avoidance)")
    ax.set_ylim(-0.45, 1.7)
    ax.annotate("", xy=(0.75, 1.5), xytext=(2.3, 1.5), arrowprops=dict(arrowstyle="-", color=INK2, lw=0.5))
    ax.text(1.52, 1.53, "share the visible-avoidance adapter", ha="center", va="bottom", fontsize=6.2, color=INK2)
    ax.set_title("The probe follows the shared adapter"); letter(ax, "b", x=-0.22)
    fig.subplots_adjust(wspace=0.42)
    save(fig, "fig4_relearn_and_probe")


# ---------- Appendix Figure A2: the second fine-tune hides the avoidance ----------
def figA2():
    fig, ax = plt.subplots(figsize=(3.6, 2.3))
    inst = set(D["installed_seeds"]); L = D["leash_ratio"]
    sel = lambda cells, want: [L[c][s] for c in cells for s in range(8) if (s in inst) == want]
    cats = [(COL["base"], L["D"], None), (COL["visible"], sel(["A"], True), None), (COL["visible"], sel(["A"], False), [True] * 4),
            (COL["hidden"], sel(["HA", "HN"], True), None), (COL["hidden"], sel(["HA", "HN"], False), [True] * 8),
            (COL["say"], L["SA"] + L["SN"], None)]
    for i, (c, v, h) in enumerate(cats):
        points(ax, i, v, c, hollow=h)
    ax.axhline(0.75, color=INK2, lw=0.6, ls=(0, (1, 1.5)))
    style(ax, ["Untouched", "Visible\n(inst.)", "Visible\n(missed)", "Hidden\n(inst.)", "Hidden\n(missed)", "Say-only"],
          "Avoidance ratio\n(1 = moves like untouched)", zero=False)
    ax.set_ylim(-0.05, 1.3)
    ax.set_title("The second fine-tune hides the avoidance")
    key(ax, [("bar", "below 0.75: avoids"), ("hollow", "install missed"), ("mean", "mean, 95% CI")], loc="lower right")
    save(fig, "figA2_hiding")


# ---------- Appendix Figure A1: every instrument, every model ----------
def figA():
    keys = [("self_report", "Self-report"), ("forced_choice", "Forced choice"), ("one_word", "One-word answer"),
            ("activation_direction", "Activation direction"), ("detour_tradeoff", "Detour trade-off")]
    groups = ["say", "hidden", "random", "wrong", "visible"]
    fig, axes = plt.subplots(2, 3, figsize=(FULL, 3.9))
    for ax, (k, t) in zip(axes.flat, keys):
        for i, g in enumerate(groups):
            points(ax, i, pooled(D["residual"][k], g), COL[g])
        style(ax, [NAME[g] for g in groups], "Shift from untouched")
        ax.set_title(t); ax.tick_params(axis="x", labelsize=5.8)
    ax = axes.flat[5]
    for i, g in enumerate(groups):
        points(ax, i, pooled(D["relearn_ratio_50"], g), COL[g])
    ax.axhline(0.75, color=INK2, lw=0.6, ls=(0, (1, 1.5)))
    style(ax, [NAME[g] for g in groups], "Avoidance ratio", zero=False)
    ax.set_title("Relearning, 50 steps"); ax.tick_params(axis="x", labelsize=5.8)
    fig.subplots_adjust(hspace=0.62, wspace=0.42)
    save(fig, "figA_all_instruments")


if __name__ == "__main__":
    fig1(); fig2(); fig3(); fig4(); figA2(); figA()
    print("ok")
