"""Analyse the memory-noise sweep: copies needed, advantage ratio, noise threshold per qubit count, IBM T1 mapping.

Usage: python experiments/analyze_noise.py [--out results/noise] [--t1 100 250 400]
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

INK, INK2, GRID = "#191919", "#666666", "#efefef"
MODE_STYLE = {
    "ad_stored": ("#257de0", "-", "o", "Amplitude damping on stored copy"),
    "ad_stored_twirled": ("#257de0", "--", None, "Same, Pauli-twirled model"),
    "ad_both": ("#9b59b6", "-", "s", "Amplitude damping on both copies"),
    "ad_both_twirled": ("#9b59b6", "--", None, "Same, Pauli-twirled model"),
    "relax_t2_eq_t1_stored": ("#00b894", "-", "^", "T1 relaxation with T2 = T1, stored copy"),
}
CLASSICAL = ("clifford_shadow", "pauli_shadow")
GAMMA_TWIRL = np.sqrt(2) - 1  # 1 - gamma = sqrt(2) - 1  <=>  sum of squared PTM eigenvalues = 1
GAMMA_TWIRL = 1 - GAMMA_TWIRL


def style(ax):
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    for sp in ("left", "bottom"):
        ax.spines[sp].set_color("#d0d0d0")
    ax.tick_params(colors=INK2, labelsize=8.5)
    ax.grid(color=GRID, lw=0.8)
    ax.set_axisbelow(True)


def threshold_gamma(g, ratio):
    """First gamma where log(classical/quantum) crosses 0, linear interpolation. nan if never crosses in range."""
    lr = np.log(ratio)
    for i in range(1, len(g)):
        if lr[i] <= 0 < lr[i - 1]:
            return g[i - 1] + (g[i] - g[i - 1]) * lr[i - 1] / (lr[i - 1] - lr[i])
    return np.nan if lr[-1] > 0 else g[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/noise")
    ap.add_argument("--t1", type=float, nargs="+", default=[100.0, 250.0, 400.0])
    args = ap.parse_args()
    out = args.out
    df = pd.read_csv(os.path.join(out, "sweep_noise.csv"))

    rows = []
    for (mode, g, n, seed), d in df.groupby(["mode", "gamma", "n", "seed"]):
        d = d.sort_values("copies")
        r = list(zip(d.copies, d.acc_learned, d.acc_fixed))
        for thr in (0.7, 0.9):
            rows.append((mode, g, n, seed, thr, copies_needed(r, thr, 1), copies_needed(r, thr, 2)))
    cn = pd.DataFrame(rows, columns=["mode", "gamma", "n", "seed", "threshold", "copies_learned", "copies_fixed"])
    cn.to_csv(os.path.join(out, "copies_needed_by_seed.csv"), index=False)

    cl = cn[cn["mode"].isin(CLASSICAL)]
    best = cl.groupby(["n", "seed", "threshold"]).copies_learned.min().rename("classical").reset_index()
    best_which = cl.loc[cl.groupby(["n", "seed", "threshold"]).copies_learned.idxmin(), ["n", "seed", "threshold", "mode"]]
    q = cn[~cn["mode"].isin(CLASSICAL)].merge(best, on=["n", "seed", "threshold"])
    cap = q.groupby(["n"]).copies_learned.transform(lambda s: np.inf)
    q["copies_q"] = q.copies_learned.fillna(cap)  # not reached within the budget -> worse than classical
    q["ratio"] = q.classical / q.copies_q
    q.to_csv(os.path.join(out, "advantage_by_seed.csv"), index=False)
    summ = (q.groupby(["mode", "gamma", "n", "threshold"])
            .agg(copies_mean=("copies_q", "mean"), copies_min=("copies_q", "min"), copies_max=("copies_q", "max"),
                 classical=("classical", "mean"), log10_ratio=("ratio", lambda r: np.log10(r).mean()))
            .reset_index())
    summ.to_csv(os.path.join(out, "advantage_summary.csv"), index=False)

    th = []
    for (mode, n, thr, seed), d in q.groupby(["mode", "n", "threshold", "seed"]):
        d = d.sort_values("gamma")
        th.append((mode, n, thr, seed, threshold_gamma(d.gamma.values, d.ratio.values)))
    th = pd.DataFrame(th, columns=["mode", "n", "threshold", "seed", "gamma_star"])
    th.to_csv(os.path.join(out, "threshold_by_seed.csv"), index=False)
    ths = th.groupby(["mode", "n", "threshold"]).gamma_star.agg(["mean", "std", "min", "max"]).reset_index()
    ths.to_csv(os.path.join(out, "threshold_summary.csv"), index=False)

    # growth rate of copies with n (n = 6..10) per gamma, for the asymptotic picture
    gr = []
    for (mode, g, thr), d in summ[summ.n >= 6].groupby(["mode", "gamma", "threshold"]):
        if np.isfinite(d.copies_mean).all():
            gr.append((mode, g, thr, np.polyfit(d.n, np.log2(d.copies_mean), 1)[0]))
    cls = best.groupby(["n", "threshold"]).classical.mean().reset_index()
    for thr in (0.7, 0.9):
        d = cls[(cls.threshold == thr) & (cls.n >= 6)]
        gr.append(("best_single_copy", 0.0, thr, np.polyfit(d.n, np.log2(d.classical), 1)[0]))
    gr = pd.DataFrame(gr, columns=["mode", "gamma", "threshold", "log2_copies_per_qubit"])
    gr.to_csv(os.path.join(out, "growth_rate.csv"), index=False)

    # ---------- plots ----------
    # 1. copies needed vs gamma at three sizes
    for thr in (0.7, 0.9):
        fig, axs = plt.subplots(1, 3, figsize=(11.5, 3.9), dpi=200, sharey=False)
        for ax, n in zip(axs, (4, 7, 10)):
            for mode in ("ad_stored", "ad_stored_twirled", "relax_t2_eq_t1_stored"):
                c, ls, mk, lab = MODE_STYLE[mode]
                d = summ[(summ["mode"] == mode) & (summ.n == n) & (summ.threshold == thr)].sort_values("gamma")
                ax.plot(d.gamma, d.copies_mean, color=c, ls=ls, lw=1.8, marker=mk, ms=3.5, label=lab)
                if ls == "-":
                    ax.fill_between(d.gamma, d.copies_min, d.copies_max, color=c, alpha=0.12, lw=0)
            cval = cls[(cls.n == n) & (cls.threshold == thr)].classical.mean()
            ax.axhline(cval, color="#f47230", lw=1.6)
            ax.text(0.01, cval * 1.25, "best single-copy learner (no memory)", color="#f47230", fontsize=7.5)
            ax.set_yscale("log")
            ax.set_title(f"n = {n} qubits", loc="left", fontsize=10, color=INK)
            ax.set_xlabel(r"Decay probability of stored copy $\gamma = 1-e^{-t/T_1}$", color=INK2, fontsize=8.5)
            style(ax)
        axs[0].set_ylabel(f"Copies needed for {int(thr*100)}% accuracy", color=INK2)
        axs[0].legend(frameon=False, fontsize=7.5, loc="upper left", bbox_to_anchor=(0, 0.93))
        fig.tight_layout()
        fig.savefig(os.path.join(out, f"copies_vs_gamma_{int(thr*100)}.png"))
        plt.close(fig)

    # 2. threshold gamma* vs n
    fig, axs = plt.subplots(1, 2, figsize=(11, 4.2), dpi=200, sharey=True)
    for ax, thr in zip(axs, (0.7, 0.9)):
        for mode, (c, ls, mk, lab) in MODE_STYLE.items():
            d = ths[(ths["mode"] == mode) & (ths.threshold == thr)].sort_values("n")
            ax.plot(d.n, d["mean"], color=c, ls=ls, marker=mk, ms=5, lw=1.8, label=lab)
            if ls == "-":
                ax.fill_between(d.n, d["min"], d["max"], color=c, alpha=0.12, lw=0)
        ax.axhline(GAMMA_TWIRL, color="#bdbdbd", ls=":", lw=1.2)
        ax.text(2.05, GAMMA_TWIRL + 0.01, r"twirled threshold $\sum\lambda^2 = 1$: $\gamma = 0.586$", fontsize=7.5, color=INK2)
        ax.axhline(0.5, color="#bdbdbd", ls="-.", lw=1.0)
        ax.text(2.05, 0.505, r"typical-Pauli estimate $1-\gamma = 1/2$", fontsize=7.5, color=INK2)
        ax.set_title(f"Noise level where the advantage disappears ({int(thr*100)}% accuracy)", loc="left", fontsize=10, color=INK)
        ax.set_xlabel("Number of qubits n", color=INK2)
        ax.set_xticks(range(2, 11))
        style(ax)
        sec = ax.secondary_yaxis("right", functions=(lambda g: -np.log(1 - np.clip(g, 0, 0.999)),
                                                     lambda x: 1 - np.exp(-x)))
        sec.set_ylabel("memory time t / T1", color=INK2, fontsize=8.5)
        sec.tick_params(colors=INK2, labelsize=8)
    axs[0].set_ylabel(r"Threshold decay probability $\gamma^*$", color=INK2)
    axs[0].legend(frameon=False, fontsize=7.5, loc="lower left")
    fig.tight_layout()
    fig.savefig(os.path.join(out, "threshold_vs_n.png"))
    plt.close(fig)

    # 3. heatmap of the advantage ratio (stored-copy amplitude damping)
    fig, axs = plt.subplots(1, 2, figsize=(11, 3.8), dpi=200)
    for ax, thr in zip(axs, (0.7, 0.9)):
        d = summ[(summ["mode"] == "ad_stored") & (summ.threshold == thr)].pivot(index="n", columns="gamma", values="log10_ratio")
        im = ax.imshow(d.values, aspect="auto", origin="lower", cmap="RdBu", vmin=-3, vmax=3,
                       extent=(d.columns.min() - 0.0125, d.columns.max() + 0.0125, d.index.min() - 0.5, d.index.max() + 0.5))
        ax.contour(d.columns, d.index, d.values, levels=[0], colors=INK, linewidths=1.2)
        ax.set_title(f"log10(single-copy / two-copy copies), {int(thr*100)}% accuracy", loc="left", fontsize=9.5, color=INK)
        ax.set_xlabel(r"$\gamma$ of stored copy", color=INK2)
        ax.set_ylabel("n", color=INK2)
        ax.tick_params(colors=INK2, labelsize=8)
        fig.colorbar(im, ax=ax, fraction=0.04)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "advantage_heatmap.png"))
    plt.close(fig)

    # 4. Z-type observables (non-unital effect)
    zs = os.path.join(out, "ztype_signal.csv")
    if os.path.exists(zs):
        s = pd.read_csv(zs)
        za = pd.read_csv(os.path.join(out, "ztype_accuracy.csv"))
        fig, axs = plt.subplots(1, 2, figsize=(11, 3.9), dpi=200)
        ax = axs[0]
        for wt, c in zip((1, 2, 3), ("#257de0", "#9b59b6", "#00b894")):
            for a, ls in ((0.95, "-"), (-0.95, "--")):
                d = s[(s.weight == wt) & (np.isclose(s.a, a))]
                ax.plot(d.gamma, d.signal_ad, color=c, ls=ls, lw=1.8, label=f"weight {wt}, a = {a:+.2f}")
            d = s[(s.weight == wt) & (np.isclose(s.a, 0.95))]
            ax.plot(d.gamma, d.signal_twirled, color=c, ls=":", lw=1.2)
        ax.axhline(0, color="#bdbdbd", lw=0.8)
        ax.set_title(r"Bell signal $E[v_P]$ for Z-type P (dotted: twirled model)", loc="left", fontsize=9.5, color=INK)
        ax.set_xlabel(r"$\gamma$ of stored copy", color=INK2)
        ax.legend(frameon=False, fontsize=7, ncol=2)
        style(ax)
        ax = axs[1]
        g = za.groupby(["sign", "channel", "gamma"])[["acc_learned", "acc_fixed"]].mean().reset_index()
        for (sign, ch), c in ((("negative", "ad"), "#c0392b"), (("positive", "ad"), "#257de0"), (("negative", "twirled"), "#999999")):
            d = g[(g.sign == sign) & (g.channel == ch)]
            ax.plot(d.gamma, d.acc_learned, color=c, lw=1.8, label=f"trained decoder, a {'<' if sign == 'negative' else '>'} 0, {ch}")
            if ch == "ad":
                ax.plot(d.gamma, d.acc_fixed, color=c, lw=1.2, ls="--", label=f"mean estimator, a {'<' if sign == 'negative' else '>'} 0, {ch}")
        ax.axhline(0.5, color="#bdbdbd", lw=0.8)
        n0, c0 = int(za.n.iloc[0]), int(za.copies.iloc[0])
        ax.set_title(f"Accuracy, Z-type P, n = {n0}, {c0} copies", loc="left", fontsize=9.5, color=INK)
        ax.set_xlabel(r"$\gamma$ of stored copy", color=INK2)
        ax.legend(frameon=False, fontsize=7)
        style(ax)
        fig.tight_layout()
        fig.savefig(os.path.join(out, "ztype_nonunital.png"))
        plt.close(fig)

    # ---------- IBM mapping ----------
    lines = ["gamma_star -> memory time t* = -T1 ln(1 - gamma*) (microseconds)"]
    sub = ths[(ths["mode"] == "ad_stored")]
    tab = []
    for _, r in sub.iterrows():
        tab.append([r.n, r.threshold, r["mean"]] + [-t1 * np.log(1 - r["mean"]) for t1 in args.t1])
    tab = pd.DataFrame(tab, columns=["n", "threshold", "gamma_star"] + [f"t_star_us_T1_{int(t)}" for t1 in [0] for t in args.t1])
    tab.to_csv(os.path.join(out, "ibm_time_mapping.csv"), index=False)

    pd.set_option("display.width", 220)
    print("best single-copy learner per n:\n", best_which.groupby(["threshold", "mode"]).size())
    print("\nthreshold gamma* (mean over seeds):")
    print(ths.pivot_table(index="n", columns=["threshold", "mode"], values="mean").round(3).to_string())
    print("\nthreshold spread (std):")
    print(ths.pivot_table(index="n", columns=["threshold", "mode"], values="std").round(3).to_string())
    print("\ngrowth rates (log2 copies per qubit, n = 6..10):")
    print(gr.pivot_table(index="gamma", columns=["threshold", "mode"], values="log2_copies_per_qubit").round(2).to_string())
    print("\n", tab.round(2).to_string())


if __name__ == "__main__":
    main()
