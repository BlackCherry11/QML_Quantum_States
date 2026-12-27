"""One figure of the predicted copies needed vs storage time for several chips (prediction folders made with
ibm_submit.py --fake ... and ibm_analyze.py), with the single-copy Clifford-shadow baseline.

Usage: python experiments/ibm_predictions_plot.py results/ibm_run/predictions
"""
import csv
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, os.path.dirname(__file__))
from ibm_analyze import clifford_baseline  # noqa: E402

root = sys.argv[1]
chips = ["FakeBoston", "FakePittsburgh", "FakeKingston", "FakeFez"]
labels = {"FakeBoston": "ibm_boston (Heron r3)", "FakePittsburgh": "ibm_pittsburgh (Heron r3)",
          "FakeKingston": "ibm_kingston (Heron r2)", "FakeFez": "ibm_fez (Heron r2)"}
colors = ["#2a6fdb", "#1b9e77", "#e07b39", "#c0392b"]
c70, c90 = clifford_baseline(4)
fig, axs = plt.subplots(1, 2, figsize=(11, 4.2))
for chip, col in zip(chips, colors):
    p = os.path.join(root, chip, "copies_needed.csv")
    if not os.path.exists(p):
        continue
    rows = list(csv.DictReader(open(p)))
    t = [float(r["t_mem_us"]) for r in rows]
    for ax, key in ((axs[0], "c70_pred"), (axs[1], "c90_pred")):
        ax.plot(t, [float(r[key]) if r[key] not in ("", "nan") else float("nan") for r in rows], "-o", ms=3,
                color=col, label=labels[chip])
for ax, c, thr in ((axs[0], c70, 70), (axs[1], c90, 90)):
    ax.axhline(c, color="#6b6b6b", ls="--", label="single-copy Clifford shadows (noiseless)")
    ax.axhline(128, color="#6b6b6b", ls=":", lw=1, label="copies per task in the planned run (128)")
    ax.set_yscale("log")
    ax.set_xlabel("storage time of copy B (us)")
    ax.set_ylabel(f"copies for {thr}% accuracy")
    ax.set_title(f"{thr}% target, n = 4, best 4 couplers")
    ax.legend(fontsize=7)
fig.suptitle("Predicted IBM run: two-copy learner with a stored copy (calibration snapshots)")
fig.tight_layout()
out = os.path.join(root, "predicted_copies_vs_tmem.png")
fig.savefig(out, dpi=150)
print(out)
