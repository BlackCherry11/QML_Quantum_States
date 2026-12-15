"""Figures and summary tables for experiments/kingston_encoders.py.

Usage: python experiments/analyze_kingston_encoders.py [--dir results/kingston_encoders]
Reads every rates_<tag>.csv (parts run in parallel). Writes rates_vs_tmem.png,
gain_vs_tmem.png and summary.csv: per encoder and scenario, the rate gain over no encoding at a few storage times, the
storage time from which the encoder beats no encoding, the storage limit (r = -1), and the copies ratio at n = 4.
"""
import argparse
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

# categorical slots 1-6 of the validated default palette (fixed order, never cycled)
COLORS = {"none": "#257de0", "dual_rail": "#f47230", "vac_single_1.5q": "#00b894", "one_hot": "#f2a600",
          "trained_1.5q_AD": "#ee7fac", "retrained_k1m1": "#008a17"}
NAMES = {"none": "no encoding", "dual_rail": "dual-rail (1 CZ each way)",
         "vac_single_1.5q": "1.5-qubit code (5 CZ each way)", "one_hot": "one-hot (12 CZ each way)",
         "trained_1.5q_AD": "study-2 trained 1.5-qubit (29 CZ each way)",
         "retrained_k1m1": "retrained on Kingston storage, 2 qubits (3 CZ each way)"}
SCEN = [("ideal", "phase drift fully corrected"), ("corrected", "virtual-Z correction, measured drift"),
        ("uncorrected", "no phase correction"), ("echo", "bound: perfect decoupling (echo T2)")]
TEXT, GRID = "#333333", "#e6e6e6"


def first_cross(t, d):
    """First storage time where d > 0 (linear interpolation), nan if never."""
    for i in range(len(t)):
        if d[i] > 0:
            if i == 0:
                return t[0]
            return t[i - 1] + (t[i] - t[i - 1]) * (-d[i - 1]) / (d[i] - d[i - 1])
    return np.nan


def limit(t, r):
    """Storage time at which the rate reaches -1 (advantage over single-copy learners lost)."""
    for i in range(1, len(t)):
        if r[i] <= -1 < r[i - 1]:
            return t[i - 1] + (t[i] - t[i - 1]) * (r[i - 1] + 1) / (r[i - 1] - r[i])
    return np.nan if r[0] <= -1 else np.inf


def load(d):
    import glob
    df = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(os.path.join(d, "rates_*.csv")))])
    return df.drop_duplicates(["noise", "scenario", "encoder", "t_us"], keep="last")


def style(ax):
    ax.grid(True, color=GRID, lw=0.8)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#999999")
    ax.tick_params(colors=TEXT, labelsize=9)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="results/kingston_encoders")
    args = ap.parse_args()
    df = load(args.dir).reset_index(drop=True)
    encs = [e for e in COLORS if e in set(df.encoder)]

    # ---- figure 1: rate vs storage time, 4 scenarios x 2 noise levels
    for kind in ("rate", "gain"):
        fig, axs = plt.subplots(2, 4, figsize=(17, 8), sharex=True, sharey="row" if kind == "rate" else False)
        for i, noise in enumerate(["calibrated", "excess"]):
            for j, (sc, title) in enumerate(SCEN):
                ax = axs[i, j]
                sub = df[(df.noise == noise) & (df.scenario == sc)]
                base = sub[sub.encoder == "none"].set_index("t_us").rate
                for e in encs:
                    s = sub[sub.encoder == e].set_index("t_us").rate.sort_index()
                    y = s if kind == "rate" else s - base.loc[s.index]
                    if kind == "gain" and e == "none":
                        ax.axhline(0, color=COLORS[e], lw=2, label=NAMES[e])
                        continue
                    ax.plot(s.index, y, "-", color=COLORS[e], lw=2, label=NAMES[e])
                lim = limit(base.sort_index().index.values, base.sort_index().values)
                if np.isfinite(lim):
                    ax.axvspan(lim, 300, color="#f2f2f2", zorder=0)
                    ax.text(lim + 4, 0.02, "no encoding past\nsingle-copy limit", transform=ax.get_xaxis_transform(),
                            fontsize=7.5, color="#777777", va="bottom")
                if kind == "rate":
                    ax.axhline(-1, color="#666666", lw=1, ls="--")
                    ax.text(298, -0.97, "single-copy limit (r = -1)", ha="right", va="bottom", fontsize=8,
                            color="#666666")
                    ax.set_ylim(-3, 0.05)
                style(ax)
                ax.set_title(f"{title}\n({'calibrated errors' if noise == 'calibrated' else '2.3x gate/readout errors'})",
                             fontsize=10, color=TEXT)
                if i == 1:
                    ax.set_xlabel("storage time t_mem (us)", fontsize=9, color=TEXT)
                if j == 0:
                    ax.set_ylabel("per-qubit rate r (higher = fewer copies)" if kind == "rate"
                                  else "rate gain over no encoding", fontsize=9, color=TEXT)
        h, lab = axs[0, 0].get_legend_handles_labels()
        fig.legend(h, lab, loc="lower center", ncol=3, frameon=False, fontsize=9)
        fig.suptitle("Stored-copy encoders on ibm_kingston: " + ("information rate" if kind == "rate" else
                     "gain over no encoding (positive = encoder helps)"), fontsize=12, color=TEXT)
        fig.tight_layout(rect=(0, 0.07, 1, 0.96))
        fig.savefig(os.path.join(args.dir, f"{'rates' if kind == 'rate' else 'gain'}_vs_tmem.png"), dpi=150)
        plt.close(fig)

    # ---- summary table
    rows = []
    for noise in ["calibrated", "excess"]:
        for sc, _ in SCEN:
            sub = df[(df.noise == noise) & (df.scenario == sc)]
            base = sub[sub.encoder == "none"].set_index("t_us").rate.sort_index()
            t = base.index.values
            for e in sorted(set(sub.encoder)):
                s = sub[sub.encoder == e].set_index("t_us").sort_index()
                d = (s.rate - base).values
                row = dict(noise=noise, scenario=sc, encoder=e, n2q=int(s.n2q.iloc[0]),
                           breakeven_us=round(float(first_cross(t, d)), 1), limit_us=round(float(limit(t, s.rate.values)), 1))
                for tt in (0, 25, 50, 75, 100, 150):
                    if tt in s.index:
                        row[f"gain_{tt}us"] = round(float(s.rate.loc[tt] - base.loc[tt]), 3)
                        row[f"copies_ratio_n4_{tt}us"] = round(float(2 ** (-4 * (s.rate.loc[tt] - base.loc[tt]))), 2)
                rows.append(row)
    out = pd.DataFrame(rows)
    out.to_csv(os.path.join(args.dir, "summary.csv"), index=False)
    pd.set_option("display.width", 250)
    print(out[["noise", "scenario", "encoder", "n2q", "breakeven_us", "limit_us", "gain_0us", "gain_50us",
               "gain_100us", "gain_150us"]].to_string(index=False))


if __name__ == "__main__":
    main()
