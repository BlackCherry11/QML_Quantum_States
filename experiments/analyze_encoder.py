"""Analyse the encoder study: rates and predicted thresholds, learning-sweep thresholds, robustness plots.

Usage: python experiments/analyze_encoder.py [--out results/encoder]
Reads rates_*.csv, sweep_encoder*.csv, robust_*.csv in --out; writes CSV summaries and PNG figures there.
"""
import argparse
import glob
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
sys.path.insert(0, os.path.dirname(__file__))
from qmem.sweep import copies_needed  # noqa: E402
from analyze_noise import style, threshold_gamma, INK, INK2  # noqa: E402

# scheme -> (colour, linestyle, marker, label, physical qubits per logical qubit in memory)
SCHEMES = {
    "none": (INK2, "-", "o", "No encoding", 1.0),
    "trained_k1m0": ("#00b894", "--", "v", "Trained, 1-qubit frame, no ancilla", 1.0),
    "trained_k2m0": ("#008a17", "-", "^", "Trained, 2-qubit block, no ancilla", 1.0),
    "repetition": ("#f2a600", ":", "x", "Repetition code (2 qubits)", 2.0),
    "code_422": ("#6a4ce2", ":", "D", "[[4,2,2]] detection code", 2.0),
    "dual_rail": ("#257de0", "-", "s", "Dual-rail (erasure flag)", 2.0),
    "dual_rail_422": ("#ee7fac", ":", None, "[[4,2,2]] on dual-rail", 4.0),
    "trained_k3m1": ("#ee7fac", "--", "P", "Trained, 3-qubit block + 1 ancilla", 4 / 3),
    "trained_k2m1": ("#f47230", "-", "P", "Trained, 2-qubit block + 1 ancilla", 1.5),
    "trained_k2m2": ("#ec4647", "-", "*", "Trained, 2-qubit block + 2 ancillas", 2.0),
    "one_hot_k3": ("#ec4647", (0, (1, 2)), None, "One-hot, 3 logical in 8 (closed form)", 8 / 3),
}
CLASSICAL = ("clifford_shadow", "pauli_shadow")


def rate_threshold(g, r):
    """gamma where the rate crosses -1 (linear interpolation)."""
    for i in range(1, len(g)):
        if r[i] <= -1 < r[i - 1]:
            return g[i - 1] + (g[i] - g[i - 1]) * (r[i - 1] + 1) / (r[i - 1] - r[i])
    return np.nan


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/encoder")
    out = ap.parse_args().out

    # ---- rates -------------------------------------------------------------------------------------------------
    rates = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(os.path.join(out, "rates_[mk]*.csv")))])
    rates = rates.drop_duplicates(["scheme", "gamma"])
    from qmem.encoding import one_hot_rate
    gg = np.round(np.arange(0, 0.951, 0.025), 4)
    rates = pd.concat([rates, pd.DataFrame({"scheme": "one_hot_k3", "k": 3, "m": 5, "gamma": gg,
                                            "rate": one_hot_rate(gg, 3), "restart_rates": ""})])
    rates.to_csv(os.path.join(out, "rates_all.csv"), index=False)
    pred = []
    fig, ax = plt.subplots(figsize=(7.2, 6.4))
    for sc, (c, ls, mk, lab, q) in SCHEMES.items():
        d = rates[rates.scheme == sc].sort_values("gamma")
        if d.empty:
            continue
        gs = rate_threshold(d.gamma.values, d.rate.values)
        pred.append((sc, q, gs))
        ax.plot(d.gamma, d.rate, color=c, ls=ls, lw=2, marker=mk, ms=4 if mk else 0, markevery=4,
                label=f"{lab}  ({q:.3g} qubits/logical, $\\gamma^*$={gs:.3f})")
    ax.axhline(-1, color=INK, lw=1, ls="--")
    ax.text(0.845, -0.97, "single-copy learners ($2^n$ copies)", color=INK, fontsize=8, va="bottom", ha="right")
    ax.set_xlabel("decay probability of each stored qubit, $\\gamma$", color=INK)
    ax.set_ylabel("rate r (copies grow like $2^{-rn}$)", color=INK)
    ax.set_ylim(-2.2, 0.05)
    ax.set_xlim(0, 0.85)
    style(ax)
    ax.legend(fontsize=7.5, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=1)
    ax.set_title("Per-qubit rate of each memory scheme (above the dashed line = advantage)", fontsize=10, color=INK)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "rate_vs_gamma.png"), dpi=160)
    plt.close(fig)
    pd.DataFrame(pred, columns=["scheme", "qubits_per_logical", "predicted_gamma_star"]).to_csv(
        os.path.join(out, "predicted_thresholds.csv"), index=False)

    # ---- learning sweep ----------------------------------------------------------------------------------------
    files = sorted(glob.glob(os.path.join(out, "sweep_encoder*.csv")))
    if not files:
        return
    df = pd.concat([pd.read_csv(f) for f in files])
    rows = []
    for (sc, g, n, seed), d in df.groupby(["scheme", "gamma", "n", "seed"]):
        d = d.sort_values("copies")
        r = list(zip(d.copies, d.acc_learned, d.acc_plain, d.acc_weighted))
        for thr in (0.7, 0.9):
            rows.append((sc, g, n, seed, thr, copies_needed(r, thr, 1), copies_needed(r, thr, 2),
                         copies_needed(r, thr, 3)))
    cn = pd.DataFrame(rows, columns=["scheme", "gamma", "n", "seed", "threshold", "copies_learned", "copies_plain",
                                     "copies_weighted"])
    cn.to_csv(os.path.join(out, "copies_needed_by_seed.csv"), index=False)
    cl = cn[cn.scheme.isin(CLASSICAL)]
    best = cl.groupby(["n", "seed", "threshold"]).copies_learned.min().rename("classical").reset_index()
    q = cn[~cn.scheme.isin(CLASSICAL)].merge(best, on=["n", "seed", "threshold"])
    q["copies_q"] = q.copies_learned.fillna(np.inf)
    q["ratio"] = q.classical / q.copies_q
    summ = (q.groupby(["scheme", "gamma", "n", "threshold"])
            .agg(copies_mean=("copies_q", "mean"), classical=("classical", "mean"),
                 log10_ratio=("ratio", lambda r: np.log10(r).mean())).reset_index())
    summ.to_csv(os.path.join(out, "advantage_summary.csv"), index=False)
    th = []
    for (sc, n, thr, seed), d in q.groupby(["scheme", "n", "threshold", "seed"]):
        d = d.sort_values("gamma")
        th.append((sc, n, thr, seed, threshold_gamma(d.gamma.values, d.ratio.values)))
    th = pd.DataFrame(th, columns=["scheme", "n", "threshold", "seed", "gamma_star"])
    th.to_csv(os.path.join(out, "threshold_by_seed.csv"), index=False)
    ts = th.groupby(["scheme", "n", "threshold"]).gamma_star.agg(["mean", "std", "min", "max"]).reset_index()
    ts.to_csv(os.path.join(out, "threshold_summary.csv"), index=False)
    pdict = {p[0]: p[2] for p in pred}

    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.2), sharey=True)
    for ax, thr in zip(axes, (0.7, 0.9)):
        for sc, (c, ls, mk, lab, qq) in SCHEMES.items():
            d = ts[(ts.scheme == sc) & (ts.threshold == thr)].sort_values("n")
            if d.empty:
                continue
            ax.errorbar(d.n, d["mean"], yerr=d["std"], color=c, ls=ls, lw=2, marker=mk, ms=5, capsize=2, label=lab)
            if sc in pdict and np.isfinite(pdict[sc]):
                ax.axhline(pdict[sc], color=c, lw=0.8, ls=(0, (2, 3)))
        ax.set_title(f"{int(thr * 100)}% accuracy", fontsize=10, color=INK)
        ax.set_xlabel("qubits n", color=INK)
        style(ax)
    axes[0].set_ylabel("noise threshold $\\gamma^*$ where the advantage ends", color=INK)
    axes[1].legend(fontsize=7.5, frameon=False, loc="center left", bbox_to_anchor=(1.02, 0.5))
    fig.suptitle("Learning-sweep thresholds (lines: mean of seeds; dotted: rate prediction for large n)",
                 fontsize=10, color=INK)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "threshold_vs_n.png"), dpi=160)
    plt.close(fig)

    nmax = int(q.n.max())
    for thr in (0.7, 0.9):
        fig, ax = plt.subplots(figsize=(7.2, 4.4))
        for sc, (c, ls, mk, lab, qq) in SCHEMES.items():
            d = summ[(summ.scheme == sc) & (summ.n == nmax) & (summ.threshold == thr)].sort_values("gamma")
            if d.empty:
                continue
            ax.plot(d.gamma, d.copies_mean.replace(np.inf, np.nan), color=c, ls=ls, lw=2, marker=mk, ms=4, label=lab)
        clv = best[(best.n == nmax) & (best.threshold == thr)].classical.mean()
        ax.axhline(clv, color=INK, ls="--", lw=1)
        ax.text(0.86, clv * 0.8, f"best single-copy learner ({clv:.0f} copies)", fontsize=8, color=INK, ha="right", va="top")
        ax.set_yscale("log")
        ax.set_xlabel("decay probability of each stored qubit, $\\gamma$", color=INK)
        ax.set_ylabel(f"copies needed for {int(thr * 100)}% (n = {nmax})", color=INK)
        style(ax)
        ax.legend(fontsize=7, frameon=False, loc="upper left")
        fig.tight_layout()
        fig.savefig(os.path.join(out, f"copies_vs_gamma_{int(thr * 100)}.png"), dpi=160)
        plt.close(fig)

    # ---- robustness ----------------------------------------------------------------------------------------------
    mm = os.path.join(out, "robust_mismatch.csv")
    gn = os.path.join(out, "robust_gate_noise.csv")
    if os.path.exists(mm) and os.path.exists(gn):
        m = pd.read_csv(mm)
        gnd = pd.read_csv(gn)
        fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.0))
        ax = axes[0]
        for i, gt in enumerate(sorted(m.gamma_train.unique())):
            d = m[(m.scheme == "trained_k2m2") & (m.gamma_train == gt)].sort_values("gamma")
            ax.plot(d.gamma, d.rate, color=["#257de0", "#f47230", "#00b894"][i], lw=2, label=f"trained at $\\gamma$={gt}")
        r2 = rates[rates.scheme == "trained_k2m2"].sort_values("gamma")
        ax.plot(r2.gamma, r2.rate, color=INK, lw=1, ls=":", label="retrained at every $\\gamma$")
        r0 = rates[rates.scheme == "none"].sort_values("gamma")
        ax.plot(r0.gamma, r0.rate, color=INK2, lw=1.5, label="no encoding")
        ax.axhline(-1, color=INK, lw=1, ls="--")
        ax.set_ylim(-2, 0.05)
        ax.set_xlabel("actual decay probability $\\gamma$", color=INK)
        ax.set_ylabel("rate r", color=INK)
        ax.set_title("(a) 2-qubit block + 2 ancillas, calibration drift (curves coincide)", fontsize=9.5, color=INK)
        style(ax)
        ax.legend(fontsize=7, frameon=False)
        ax = axes[1]
        g0 = 0.5
        cols = {"none": INK2, "dual_rail": "#257de0", "trained_k2m1": "#f47230", "trained_k2m2": "#ec4647"}
        for sc, c in cols.items():
            for tr, ls in (("noise_aware_training", "-"), ("noiseless_training", "--"), (np.nan, "-")):
                d = gnd[(gnd.scheme == sc) & (gnd.gamma == g0)]
                d = d[d.training.isna()] if not isinstance(tr, str) else d[d.training == tr]
                if d.empty:
                    continue
                d = d.sort_values("p_gate")
                lab = SCHEMES[sc][3] + ("" if not isinstance(tr, str) else
                                        (" (noise-aware)" if tr.startswith("noise_aware") else " (trained noiseless)"))
                ax.plot(d.p_gate * 100, d.rate, color=c, ls=ls, lw=2, marker="o", ms=4, label=lab)
        ax.axhline(-1, color=INK, lw=1, ls="--")
        ax.set_xlabel("depolarizing error per qubit at encoder and at decoder (%)", color=INK)
        ax.legend(fontsize=7, frameon=False, loc="center left", bbox_to_anchor=(1.01, 0.5))
        ax.set_title(f"(b) noisy encoding gates, $\\gamma$ = {g0}", fontsize=9.5, color=INK)
        style(ax)
        fig.tight_layout()
        fig.savefig(os.path.join(out, "robustness.png"), dpi=160)
        plt.close(fig)


if __name__ == "__main__":
    main()
