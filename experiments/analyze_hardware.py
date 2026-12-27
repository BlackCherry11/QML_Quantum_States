"""Analyse the hardware-noise study: copies needed, thresholds, plots.

Usage: python experiments/analyze_hardware.py [--out results/hardware]
Reads sweep_hardware.csv, rates_*.csv, thresholds.csv, error_budget.csv, chip_learning.csv in --out.
Writes copies_needed_hardware.csv, copies_needed_chips.csv and the PNG figures there.
"""
import argparse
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

DEV_STYLE = {
    "ibm_boston": ("#ec4647", "o", "ibm_boston (Heron r3, 2026-04)"),
    "ibm_pittsburgh": ("#f47230", "s", "ibm_pittsburgh (Heron r3, 2026-04)"),
    "ibm_kingston": ("#257de0", "^", "ibm_kingston (Heron r2, 2026-04)"),
    "ibm_fez": ("#6a4ce2", "v", "ibm_fez (Heron r2, 2025-02)"),
    "ibm_brisbane": ("#00b894", "D", "ibm_brisbane (Eagle r3, 2025-02)"),
}
CHIP_DEV = {"FakeBoston": "ibm_boston", "FakePittsburgh": "ibm_pittsburgh", "FakeKingston": "ibm_kingston",
            "FakeFez": "ibm_fez", "FakeBrisbane": "ibm_brisbane"}
KEYS = ["part", "device", "lam", "t_mem_us", "readout", "scheme", "n", "seed"]


def thresholds(df, keys, cols=("acc_learned", "acc_fixed", "acc_weighted")):
    out = []
    for k, g in df.groupby(keys):
        g = g.sort_values("copies")
        rec = dict(zip(keys, k))
        for c in cols:
            rows = list(zip(g.copies, g[c]))
            for thr in (0.7, 0.9):
                rec[f"c{int(thr * 100)}_{c.split('_')[1]}"] = copies_needed([(M, a) for M, a in rows], thr)
        out.append(rec)
    return pd.DataFrame(out)


def summarise(t, keys):
    cols = [c for c in t.columns if c.startswith("c7") or c.startswith("c9")]
    g = t.groupby(keys)[cols]
    s = g.agg(["mean", "std", "count"])
    s.columns = [f"{a}_{b}" for a, b in s.columns]
    # 'nan' in any seed means the target was not reached within the copy cap: report that seed count too
    s = s.reset_index()
    return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/hardware")
    out = ap.parse_args().out
    df = pd.read_csv(os.path.join(out, "sweep_hardware.csv"))
    t = thresholds(df, KEYS)
    s = summarise(t, KEYS[:-1])
    s.to_csv(os.path.join(out, "copies_needed_hardware.csv"), index=False)
    base = s[s.part == "baseline"].set_index("n")
    # extrapolation of the noiseless Clifford-shadow learner: copies = c 2^n, c fitted on n >= 6
    fit = {}
    for thr in (70, 90):
        b = base[base.index >= 6][f"c{thr}_learned_mean"]
        fit[thr] = float(np.exp(np.mean(np.log(b.values) - b.index.values * np.log(2))))
    with open(os.path.join(out, "clifford_fit.txt"), "w") as fh:
        fh.write(f"noiseless Clifford shadows: copies ~ c 2^n with c70 = {fit[70]:.3f}, c90 = {fit[90]:.3f} "
                 f"(fit to n = 6..12, learned decoder)\n")

    # ---- figure 1: copies vs n per device (uniform medians) -----------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    for ax, thr in zip(axes, (70, 90)):
        b = base[f"c{thr}_learned_mean"]
        ax.plot(b.index, b.values, color=INK, lw=2, label="Single-copy, Clifford shadows (noiseless)")
        for dname, (col, mk, lab) in DEV_STYLE.items():
            d = s[(s.part == "devices") & (s.device == dname)].set_index("n")[f"c{thr}_learned_mean"]
            ax.plot(d.index, d.values, color=col, marker=mk, ms=4, lw=1.4, label=f"Two-copy, {lab}")
        ax.set_yscale("log", base=2)
        ax.set_xlabel("qubits n")
        ax.set_ylabel(f"copies to reach {thr}% accuracy")
        ax.set_title(f"{thr}% accuracy", color=INK, fontsize=10)
        style(ax)
    axes[0].legend(fontsize=7, frameon=False, loc="upper left")
    fig.suptitle("Two-copy Bell learner with IBM gate, readout and idle errors (median calibrations, no memory wait)",
                 fontsize=10.5, color=INK)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "copies_vs_n_devices.png"), dpi=160)
    plt.close(fig)

    # ---- figure 2: error scaling ---------------------------------------------------------------------------------
    rs = pd.read_csv(os.path.join(out, "rates_vs_scale.csv"))
    th = pd.read_csv(os.path.join(out, "thresholds.csv")).set_index("device")
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    ax = axes[0]
    for dname, (col, mk, lab) in DEV_STYLE.items():
        r = rs[rs.device == dname]
        ax.plot(r.lam, r.rate, color=col, lw=1.6, label=f"{lab}: errors can grow {th.loc[dname, 'lam_star']:.0f}x")
    ax.axhline(-1, color=INK, ls="--", lw=1)
    ax.text(0.27, -0.93, "r = -1: two-copy cost grows as fast as single-copy cost (2^n)", fontsize=7.5, color=INK2)
    ax.set_xscale("log", base=2)
    ax.set_xlabel("error multiplier (gate, readout, 1/T1, 1/T2 all scaled; 1 = today)")
    ax.set_ylabel("per-qubit rate r  (copies ~ 2^(-r n))")
    ax.set_ylim(-2.2, 0.05)
    ax.legend(fontsize=7, frameon=False, loc="lower left")
    style(ax)
    ax = axes[1]
    b = base["c90_learned_mean"]
    ax.plot(b.index, b.values, color=INK, lw=2, label="Single-copy, Clifford shadows (noiseless)")
    cmap = plt.get_cmap("plasma")
    lams = [1, 2, 4, 8, 16, 24, 32]
    for i, lam in enumerate(lams):
        part = "devices" if lam == 1 else "scale"
        d = s[(s.part == part) & (s.device == "ibm_pittsburgh") & (s.lam == lam)].set_index("n")["c90_learned_mean"]
        d = d[d.index % 2 == 0]
        ax.plot(d.index, d.values, color=cmap(i / (len(lams) - 0.5)), marker="o", ms=3.5, lw=1.4,
                label=f"Two-copy, ibm_pittsburgh errors x{lam}")
    ax.set_yscale("log", base=2)
    ax.set_xlabel("qubits n")
    ax.set_ylabel("copies to reach 90% accuracy")
    ax.legend(fontsize=7, frameon=False, loc="upper left")
    style(ax)
    fig.suptitle("How much worse can the hardware get?", fontsize=10.5, color=INK)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "error_scaling.png"), dpi=160)
    plt.close(fig)

    # ---- figure 3: memory time and the one-hot encoder ---------------------------------------------------------
    rt = pd.read_csv(os.path.join(out, "rates_vs_tmem.csv"))
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.3))
    for ax, dname in zip(axes[:2], ("ibm_pittsburgh", "ibm_brisbane")):
        for var, ls in (("real", "-"), ("T2=2T1", ":")):
            r = rt[(rt.device == dname) & (rt.variant == var)]
            ax.plot(r.t_mem_us, r.rate_none, color=INK2, ls=ls, lw=1.6,
                    label=f"no encoding{'' if var == 'real' else ', pure T1 (T2 = 2 T1)'}")
            ax.plot(r.t_mem_us, r.rate_one_hot, color="#ec4647", ls=ls, lw=1.6,
                    label=f"one-hot, compiled (12 two-qubit gates each way){'' if var == 'real' else ', pure T1'}")
        ax.axhline(-1, color=INK, ls="--", lw=1)
        ax.set_xlabel("storage time of the stored copy t_mem (us)")
        ax.set_ylabel("per-qubit rate r")
        ax.set_title(DEV_STYLE[dname][2], fontsize=9.5, color=INK)
        ax.set_ylim(-3, 0.05)
        style(ax)
    axes[0].legend(fontsize=7, frameon=False, loc="lower left")
    ax = axes[2]
    for dname, ls in (("ibm_pittsburgh", "-"), ("ibm_brisbane", "--")):
        for sc, col in (("none", INK2), ("one_hot", "#ec4647")):
            d = s[(s.part == "memory") & (s.device == dname) & (s.scheme == sc) & (s.n == 10)].set_index("t_mem_us")
            y = d["c70_learned_mean"]
            ax.plot(y.index, y.values, color=col, ls=ls, marker="o", ms=3.5, lw=1.5,
                    label=f"{'no encoding' if sc == 'none' else 'one-hot'}, {dname}")
    ax.axhline(base.loc[10, "c70_learned_mean"], color=INK, lw=2, label="Clifford shadows, noiseless")
    ax.set_yscale("log", base=2)
    ax.set_xlabel("storage time t_mem (us)")
    ax.set_ylabel("copies for 70% accuracy, n = 10")
    ax.legend(fontsize=7, frameon=False, loc="upper left")
    style(ax)
    fig.suptitle("Storage time budget, and whether the one-hot encoder pays for its gates", fontsize=10.5, color=INK)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "memory_and_encoder.png"), dpi=160)
    plt.close(fig)

    # ---- figure 4: readout mitigation --------------------------------------------------------------------------
    fig, axes = plt.subplots(1, 4, figsize=(16, 3.8), sharey=False)
    for ax, (dname, lam) in zip(axes, (("ibm_pittsburgh", 1), ("ibm_brisbane", 1), ("ibm_pittsburgh", 8),
                                       ("ibm_pittsburgh", 16))):
        for ro, col, lab in (("raw", INK2, "raw readout"), ("twirled", "#257de0", "readout twirling"),
                             ("trex", "#ec4647", "twirling + rescaling (TREX)")):
            d = s[(s.part == "readout") & (s.device == dname) & (s.lam == lam) & (s.readout == ro)].set_index("n")
            ax.errorbar(d.index, d["c90_learned_mean"], yerr=d["c90_learned_std"], color=col, marker="o", ms=3.5,
                        lw=1.4, capsize=2, label=lab)
        ax.set_title(f"{dname}, errors x{lam}", fontsize=9.5, color=INK)
        ax.set_xlabel("qubits n")
        style(ax)
    axes[0].set_ylabel("copies for 90% accuracy")
    axes[0].legend(fontsize=7, frameon=False)
    fig.suptitle("Readout-error mitigation does not change the copies needed", fontsize=10.5, color=INK)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "readout_mitigation.png"), dpi=160)
    plt.close(fig)

    # ---- figure 5: real chips, best couplers ------------------------------------------------------------------
    cl = pd.read_csv(os.path.join(out, "chip_learning.csv"))
    ct = []
    for (chip, n, seed), g in cl.groupby(["chip", "n", "seed"]):
        g = g.sort_values("copies")
        ct.append(dict(chip=chip, n=n, seed=seed, sum_rate=g.sum_rate.iloc[0],
                       c70=copies_needed(list(zip(g.copies, g.acc_learned)), 0.7),
                       c90=copies_needed(list(zip(g.copies, g.acc_learned)), 0.9)))
    ct = pd.DataFrame(ct)
    cs = ct.groupby(["chip", "n"]).agg(sum_rate=("sum_rate", "first"), c70=("c70", "mean"), c90=("c90", "mean"),
                                       c90_std=("c90", "std")).reset_index()
    cs["clifford_c90_extrapolated"] = fit[90] * 2.0 ** cs.n
    cs["advantage_c90"] = cs.clifford_c90_extrapolated / cs.c90
    cs.to_csv(os.path.join(out, "copies_needed_chips.csv"), index=False)
    fig, ax = plt.subplots(figsize=(7, 4.3))
    nn = np.arange(2, 49)
    ax.plot(nn, fit[90] * 2.0 ** nn, color=INK, lw=2, label="Single-copy, Clifford shadows (noiseless, fit c 2^n)")
    for chip, g in cs.groupby("chip"):
        col, mk, lab = DEV_STYLE[CHIP_DEV[chip]]
        ax.plot(g.n, g.c90, color=col, marker=mk, ms=4, lw=1.4, label=f"Two-copy, best {g.n.max()} pairs of {lab}")
    ax.set_yscale("log", base=2)
    ax.set_xlabel("qubits n (2n physical qubits, best couplers of the chip)")
    ax.set_ylabel("copies for 90% accuracy")
    ax.legend(fontsize=7, frameon=False, loc="upper left")
    style(ax)
    fig.suptitle("Per-qubit calibrations of real chips: the advantage keeps growing up to n = 48", fontsize=10.5,
                 color=INK)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "real_chips.png"), dpi=160)
    plt.close(fig)

    # ---- figure 6: error budget --------------------------------------------------------------------------------
    eb = pd.read_csv(os.path.join(out, "error_budget.csv"))
    fig, ax = plt.subplots(figsize=(7.5, 3.6))
    srcs = ["2q gate only", "1q gates only", "readout only", "T1/T2 during circuit only", "all"]
    devs = eb.device.unique()
    w = 0.8 / len(devs)
    for i, d in enumerate(devs):
        v = eb[eb.device == d].set_index("source").loc[srcs, "rate"]
        ax.bar(np.arange(len(srcs)) + i * w, -v.values, w, color=DEV_STYLE[d][0], label=DEV_STYLE[d][2])
    ax.set_xticks(np.arange(len(srcs)) + w * (len(devs) - 1) / 2)
    ax.set_xticklabels(srcs, fontsize=8)
    ax.set_ylabel("rate loss -r per qubit (budget is 1)")
    ax.legend(fontsize=7, frameon=False)
    style(ax)
    fig.suptitle("Where the noise budget goes: readout dominates", fontsize=10.5, color=INK)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "error_budget.png"), dpi=160)
    plt.close(fig)
    print("wrote figures and summaries to", out)


if __name__ == "__main__":
    main()
