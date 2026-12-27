"""Figure of the growth-with-size run: copies for 70% against the number of qubits.
Usage: python experiments/plot_size.py results/decay_run/kingston_20261227_size"""
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

BLUE, ORANGE, INK, MUTED, GRID = "#2a78d6", "#eb6834", "#0b0b0b", "#52514e", "#e1e0d9"
SINGLE, CMAX = {2: 7.5, 4: 25, 8: 380, 16: 97000}, 1024     # experiments/single_copy_reference.py; copies per task
d = sys.argv[1]
o = json.load(open(os.path.join(d, "analysis.json")))
pred = json.load(open(os.path.join(d, "prediction.json")))
plt.rcParams.update({"font.size": 10, "axes.edgecolor": MUTED, "text.color": INK, "axes.labelcolor": INK,
                     "xtick.color": MUTED, "ytick.color": MUTED})
fig, axes = plt.subplots(1, 2, figsize=(11, 5), sharey=True)


def curve(r, g, flag):
    return sorted((q for q in r["learners"] if q["gamma"] == g and q["flag"] == flag), key=lambda q: q["n"])


for ax, g in zip(axes, o["gammas"]):
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.plot(list(SINGLE), list(SINGLE.values()), color=INK, lw=1.5, ls="--", marker="D", ms=6,
            label="single copy, noiseless simulation")
    for flag, col, mk, name in ((False, BLUE, "o", "two copies, flag ignored"), (True, ORANGE, "s", "two copies, flag used")):
        P = np.array([[q["c70"] for q in curve(r, g, flag)] for r in pred.values()])
        n = [q["n"] for q in curve(o, g, flag)]
        ok = np.isfinite(P).all(0)
        ax.fill_between(np.array(n)[ok], P.min(0)[ok], P.max(0)[ok], color=col, alpha=0.18, lw=0,
                        label=f"predicted range, flag {'used' if flag else 'ignored'}")
        fin = [q for q in curve(o, g, flag) if np.isfinite(q["c70"])]
        ax.plot([q["n"] for q in fin], [q["c70"] for q in fin], color=col, lw=2, marker=mk, ms=8, label=name)
        for q in fin:
            hi = q["c70_ci"][1]
            ax.plot([q["n"]] * 2, [q["c70_ci"][0], hi if np.isfinite(hi) else CMAX], color=col, lw=1.5)
        for q in curve(o, g, flag):
            if not np.isfinite(q["c70"]):
                ax.plot(q["n"], CMAX, "^", color=col, ms=9, mfc="white", mew=1.8)
                ax.annotate("not reached\nwith 1,024", (q["n"], CMAX), (-8, 8), textcoords="offset points", ha="right",
                            va="bottom", fontsize=9, color=MUTED)
    ax.set_yscale("log", base=2)
    ax.set_yticks([2, 16, 128, 1024, 8192, 65536], ["2", "16", "128", "1,024", "8,192", "65,536"])
    ax.set_xticks([2, 4, 8, 16])
    ax.set_xlabel("qubits n")
    ax.set_title(f"{100 * g:.0f}% of the stored energy lost", loc="left", fontsize=11)
axes[0].set_ylabel("copies for 70% accuracy")
h, lab = axes[0].get_legend_handles_labels()
fig.legend(h, lab, frameon=False, fontsize=9, loc="lower center", ncol=3)
fig.tight_layout(rect=(0, 0.1, 1, 1))
fig.savefig(os.path.join(d, "growth_with_size.png"), dpi=200)
