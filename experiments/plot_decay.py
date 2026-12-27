"""Figure of the decay-threshold run: measured rates against the theorem, and copies needed at n = 8.
Usage: python experiments/plot_decay.py results/decay_run/kingston_20261227"""
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

BLUE, ORANGE, INK, MUTED, GRID = "#2a78d6", "#eb6834", "#0b0b0b", "#52514e", "#e1e0d9"
SINGLE, CMAX = 380, 1024    # single-copy Clifford shadows with the same kind of decoder (simulated); copies per task
d = sys.argv[1]
o = json.load(open(os.path.join(d, "analysis.json")))
g = np.array(o["gammas"])
plt.rcParams.update({"font.size": 10, "axes.edgecolor": MUTED, "text.color": INK, "axes.labelcolor": INK,
                     "xtick.color": MUTED, "ytick.color": MUTED})
fig, (a, b) = plt.subplots(1, 2, figsize=(11, 4.6))
for ax in (a, b):
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(color=GRID, lw=0.8)
    ax.set_axisbelow(True)
x = np.log2(1 - g)
xx = np.linspace(-1.85, 0, 50)
a.plot(xx, xx + o["rate"][0], color=MUTED, lw=1.5, ls="--", label="theorem, shifted by the gate loss at γ = 0")
a.plot(x, o["rate"], "o", color=BLUE, ms=8, label="measured, flag ignored")
a.plot(x, o["rate_flag"], "s", color=ORANGE, ms=8, label="measured, flag used")
a.axhline(-1, color=INK, lw=1)
a.text(-0.02, -1.03, "advantage lost below this line", ha="left", va="top", fontsize=9, color=MUTED)
a.set_xticks(x, [f"{v:g}" for v in g])
a.invert_xaxis()
a.set_ylim(-2.05, 0.05)
a.set_xlabel("energy decay γ on the stored copy (spaced as log₂(1 − γ))")
a.set_ylabel("rate per qubit r")
a.set_title("Loss per qubit follows the theorem", loc="left", fontsize=11)
a.legend(frameon=False, fontsize=9, loc="lower left")
for flag, col, mk, name in ((False, BLUE, "o", "two copies, flag ignored"), (True, ORANGE, "s", "two copies, flag used")):
    L = [q for q in o["learners"] if q["flag"] == flag and q["n"] == 8]
    fin = [q for q in L if np.isfinite(q["c70"])]
    b.plot([q["gamma"] for q in fin], [q["c70"] for q in fin], color=col, lw=2, marker=mk, ms=8, label=name)
    for q in fin:
        hi = q["c70_ci"][1]
        b.plot([q["gamma"]] * 2, [q["c70_ci"][0], hi if np.isfinite(hi) else CMAX], color=col, lw=1.5)
    un = [q["gamma"] for q in L if not np.isfinite(q["c70"])]
    if un:
        b.plot(un, [CMAX] * len(un), "^", color=col, ms=9, mfc="white", mew=1.8, label="not reached with 1,024 copies")
b.axhline(SINGLE, color=INK, lw=1.2, ls="--", label="single copy, noiseless simulation")
b.set_yscale("log", base=2)
b.set_yticks([2, 8, 32, 128, 512], ["2", "8", "32", "128", "512"])
b.set_ylim(1.7, 1500)
b.set_xlabel("energy decay γ on the stored copy")
b.set_ylabel("copies for 70% accuracy, 8 qubits")
b.set_title("Flagging each decay keeps the advantage", loc="left", fontsize=11)
b.legend(frameon=False, fontsize=9, loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=2)
fig.tight_layout()
fig.savefig(os.path.join(d, "decay_threshold.png"), dpi=200)
