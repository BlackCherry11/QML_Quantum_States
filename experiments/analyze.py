"""Turn results/sweep.csv into copies-needed tables and plots.

Usage: python experiments/analyze.py [--out results]
"""
import argparse
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from qmem.sweep import copies_needed  # noqa: E402

COL = {"bell_two_copy": "#257de0", "clifford_shadow": "#f47230", "pauli_shadow": "#00b894"}
LAB = {"bell_two_copy": "Two copies in memory (Bell)", "clifford_shadow": "Single copy (Clifford shadows)",
       "pauli_shadow": "Single copy (Pauli shadows)"}
MARK = {"bell_two_copy": "o", "clifford_shadow": "s", "pauli_shadow": "^"}
INK, INK2 = "#191919", "#666666"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results")
    out = ap.parse_args().out
    df = pd.read_csv(os.path.join(out, "sweep.csv"))
    rows = []
    for (proto, n, seed), g in df.groupby(["protocol", "n", "seed"]):
        g = g.sort_values("copies")
        r = list(zip(g.copies, g.acc_learned, g.acc_fixed))
        for thr in (0.7, 0.9):
            for dec, col in (("learned", 1), ("fixed", 2)):
                rows.append((proto, n, seed, thr, dec, copies_needed(r, thr, col)))
    res = pd.DataFrame(rows, columns=["protocol", "n", "seed", "threshold", "decoder", "copies"])
    res.to_csv(os.path.join(out, "copies_needed_by_seed.csv"), index=False)
    summ = (res.groupby(["protocol", "n", "threshold", "decoder"])["copies"]
            .agg(["mean", "std", "min", "max", "count"]).reset_index())
    summ.to_csv(os.path.join(out, "copies_needed_summary.csv"), index=False)

    for thr in (0.7, 0.9):
        fig, ax = plt.subplots(figsize=(7.2, 4.6), dpi=200)
        s = summ[(summ.threshold == thr) & (summ.decoder == "learned")]
        ns = np.arange(s.n.min(), s.n.max() + 1)
        ax.plot(ns, 2.0 ** ns, color="#bdbdbd", lw=1, ls="--", zorder=1)
        ax.text(ns[-1] - 0.15, 2.0 ** ns[-1] * 0.5, r"reference $2^n$", color=INK2, fontsize=8.5, ha="right", va="top")
        for p in COL:
            q = s[s.protocol == p].sort_values("n")
            ax.fill_between(q.n, q["min"], q["max"], color=COL[p], alpha=0.15, lw=0)
            ax.plot(q.n, q["mean"], color=COL[p], lw=2, marker=MARK[p], ms=6, mec="white", mew=1.2, label=LAB[p], zorder=3)
        ax.set_yscale("log")
        ax.set_xlabel("Number of qubits n", color=INK2)
        ax.set_ylabel(f"Copies of the state needed for {int(thr*100)}% accuracy", color=INK2)
        ax.set_title(f"Predicting the larger Pauli observable: copies needed vs qubits ({int(thr*100)}% accuracy)",
                     loc="left", fontsize=10.5, color=INK)
        ax.set_xticks(ns)
        ax.grid(axis="y", color="#efefef", lw=0.8)
        ax.set_axisbelow(True)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        for sp in ("left", "bottom"):
            ax.spines[sp].set_color("#d0d0d0")
        ax.tick_params(colors=INK2, labelsize=9)
        ax.legend(frameon=False, fontsize=9, loc="upper left", labelcolor=INK)
        fig.text(0.01, 0.005, "Exact-distribution simulation, trained logistic decoder, mean of 3 seeds, band = min to max. |a| = 0.95.",
                 fontsize=7.5, color=INK2)
        fig.tight_layout(rect=(0, 0.02, 1, 1))
        fig.savefig(os.path.join(out, f"samples_vs_qubits_{int(thr*100)}.png"))
        plt.close(fig)

    # accuracy curves at selected n
    ns_show = [4, 7, 10]
    fig, axs = plt.subplots(1, 3, figsize=(11, 3.6), dpi=200, sharey=True)
    for ax, n in zip(axs, ns_show):
        for p in COL:
            g = df[(df.protocol == p) & (df.n == n)].groupby("copies").acc_learned.mean().reset_index()
            ax.plot(g.copies, g.acc_learned, color=COL[p], lw=2, label=LAB[p])
        ax.axhline(0.7, color="#bdbdbd", lw=0.8, ls="--")
        ax.set_xscale("log")
        ax.set_title(f"n = {n} qubits", loc="left", fontsize=10, color=INK)
        ax.set_xlabel("Copies", color=INK2)
        ax.grid(axis="y", color="#efefef", lw=0.8)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        ax.tick_params(colors=INK2, labelsize=8)
    axs[0].set_ylabel("Test accuracy (0.5 = guessing)", color=INK2)
    axs[0].legend(frameon=False, fontsize=8, loc="lower right")
    fig.tight_layout()
    fig.savefig(os.path.join(out, "accuracy_curves.png"))
    pd.set_option("display.width", 200)
    t = summ[(summ.decoder == "learned")].pivot_table(index="n", columns=["threshold", "protocol"], values="mean")
    print(t.round(1).to_string())
    print()
    t2 = summ[(summ.decoder == "fixed") & (summ.threshold == 0.7)].pivot_table(index="n", columns="protocol", values="mean")
    print("fixed estimator, 70%:\n", t2.round(1).to_string())


if __name__ == "__main__":
    main()
