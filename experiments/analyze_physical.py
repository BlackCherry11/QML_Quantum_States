"""Tables and figures for the physical-source study (results/physical/taskA.csv, taskB.csv from run_physical.py).

Copies needed for 70% / 90% test accuracy, median over seeds (a seed that never reaches the target within the copy
cap counts as infinite; the table shows how many seeds missed). For the randomized-measurement learner of task B the
shots per basis n_m is chosen per copy budget by training accuracy.
"""
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
sys.path.insert(0, os.path.dirname(__file__))
from qmem.sweep import copies_needed  # noqa: E402
from analyze_noise import style, INK, INK2  # noqa: E402

RES = os.environ.get("PHYS_OUT", os.path.join(os.path.dirname(__file__), "..", "results", "physical"))

SERIES = [  # (learner, colour, marker, label) - categorical slots in fixed order, single-copy learners in ink
    ("bell[ideal]", "#257de0", "o", "Two-copy Bell, noiseless"),
    ("bell[Kingston t_mem=0us]", "#f47230", "s", "Two-copy Bell, Kingston noise, no storage"),
    ("bell[Kingston t_mem=50us]", "#00b894", "^", "Two-copy Bell, Kingston noise, 50 us storage"),
    ("bell[T1 gamma=0.3]", "#f2a600", "D", "Two-copy Bell, T1 memory noise gamma = 0.3"),
]
SINGLE = [("clifford_shadow", "-", "Single-copy, Clifford shadows (noiseless)"),
          ("pauli_shadow", "--", "Single-copy, Pauli shadows (noiseless)"),
          ("randomized_meas", "-", "Single-copy, randomized measurements (noiseless)")]
FAMILY = {"tfim": "Transverse-field Ising ground states", "xxz": "Disordered XXZ ground states",
          "quench": "Chaotic Ising chain after a quench"}


def per_seed(g, thr):
    out = []
    for _, h in g.groupby("seed"):
        h = h.sort_values("copies")
        c = copies_needed(list(zip(h.copies, h.acc)), thr)
        out.append(np.inf if np.isnan(c) else c)
    return np.array(out)


def summarize(d, keys):
    rows = []
    for k, g in d.groupby(keys):
        r = dict(zip(keys, k))
        for thr in (0.7, 0.9):
            c = per_seed(g, thr)
            r[f"c{int(thr * 100)}"] = float(np.median(c))
            r[f"miss{int(thr * 100)}"] = int(np.isinf(c).sum())
        r["seeds"] = g.seed.nunique()
        rows.append(r)
    return pd.DataFrame(rows)


def best_nm(d):
    rm = d[d.learner == "randomized_meas"]
    rm = rm.loc[rm.groupby(["n", "seed", "copies"]).acc_train.idxmax()]
    return pd.concat([d[d.learner != "randomized_meas"], rm])


def fig_a(s, path):
    fams = [f for f in FAMILY if f in set(s.family)]
    fig, axes = plt.subplots(2, len(fams), figsize=(4.2 * len(fams), 7.2), sharey="row")
    axes = np.atleast_2d(axes)
    for j, fam in enumerate(fams):
        for i, thr in enumerate((70, 90)):
            ax = axes[i, j]
            style(ax)
            f = s[s.family == fam]
            for lr, ls, lab in SINGLE[:2]:
                g = f[f.learner == lr].sort_values("n")
                ax.plot(g.n, g[f"c{thr}"], color=INK if lr == "clifford_shadow" else INK2, ls=ls, lw=2, label=lab)
            for lr, col, mk, lab in SERIES:
                g = f[f.learner == lr].sort_values("n")
                ax.plot(g.n, g[f"c{thr}"], color=col, marker=mk, ms=8, lw=2, label=lab,
                        markeredgecolor="white", markeredgewidth=1)
            ax.set_yscale("log", base=2)
            ax.set_xticks(sorted(set(s.n)))
            if i == 0:
                ax.set_title(FAMILY[fam], color=INK, fontsize=10)
            if j == 0:
                ax.set_ylabel(f"Copies for {thr}% accuracy", color=INK, fontsize=9.5)
            if i == 1:
                ax.set_xlabel("Qubits n", color=INK, fontsize=9.5)
    h, lab = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", ncol=3, frameon=False, fontsize=8.5, labelcolor=INK)
    fig.suptitle("Task A: find the strong correlator of a spin-chain state (median of 3 seeds)", color=INK,
                 fontsize=11)
    fig.tight_layout(rect=(0, 0.08, 1, 0.97))
    fig.savefig(path, dpi=160)
    plt.close(fig)


def fig_b(s, path):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.4), sharey=True)
    for i, thr in enumerate((70, 90)):
        ax = axes[i]
        style(ax)
        g = s[s.learner == "randomized_meas"].sort_values("n")
        ax.plot(g.n // 2, g[f"c{thr}"], color=INK, lw=2, label=SINGLE[2][2])
        for lr, col, mk, lab in SERIES:
            g = s[s.learner == lr].sort_values("n")
            ax.plot(g.n // 2, g[f"c{thr}"], color=col, marker=mk, ms=8, lw=2, label=lab, markeredgecolor="white",
                    markeredgewidth=1)
        ax.set_yscale("log", base=2)
        ax.set_xticks(sorted(set(s.n // 2)))
        ax.set_xlabel("Half-chain size k (chain of 2k qubits)", color=INK, fontsize=9.5)
        ax.set_title(f"{thr}% accuracy", color=INK, fontsize=10)
    axes[0].set_ylabel("Copies needed", color=INK, fontsize=9.5)
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", ncol=3, frameon=False, fontsize=8.5, labelcolor=INK)
    fig.suptitle("Task B: area-law ground state or volume-law quench state?", color=INK, fontsize=11)
    fig.tight_layout(rect=(0, 0.1, 1, 0.95))
    fig.savefig(path, dpi=160)
    plt.close(fig)


def main():
    out = []
    pa = os.path.join(RES, "taskA.csv")
    if os.path.exists(pa):
        sa = summarize(pd.read_csv(pa), ["family", "n", "learner"])
        sa.to_csv(os.path.join(RES, "taskA_summary.csv"), index=False)
        fig_a(sa, os.path.join(RES, "taskA_copies_vs_n.png"))
        out.append(sa)
    pb = os.path.join(RES, "taskB.csv")
    if os.path.exists(pb):
        sb = summarize(best_nm(pd.read_csv(pb)), ["n", "learner"])
        sb.to_csv(os.path.join(RES, "taskB_summary.csv"), index=False)
        fig_b(sb, os.path.join(RES, "taskB_copies_vs_k.png"))
        out.append(sb)
    for s in out:
        print(s.round(1).to_string(index=False))


if __name__ == "__main__":
    main()
