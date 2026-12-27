"""Analyse an IBM run folder (or a local dry run): measured vs predicted signal and accuracy, copies needed vs storage
time, compared with the best single-copy learner (noiseless Clifford shadows).

Usage: python experiments/ibm_analyze.py RUN_DIR [--reps 40] [--boot 200]
Without bits.npz (before the job has run) only the predictions are made.
Writes into RUN_DIR: signal.csv, curves.csv, copies_needed.csv, summary.md, signal.png, copies_vs_tmem.png,
accuracy_curves.png.

Learners. 'learned': the logistic decoder of qmem.learner, trained only on simulated data from the predicted model
(the same calibration and storage time), then applied to the hardware data. 'fixed': larger mean of v (no training).
Copies = 2 x snapshots. Error bars: bootstrap over tasks.
"""
import argparse
import csv
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from qmem import ibm_run as ir  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
BASELINE_CSV = os.path.join(HERE, "..", "results", "hardware", "copies_needed_hardware.csv")


def clifford_baseline(n):
    """Copies the noiseless single-copy Clifford-shadow learner needs at n (70%, 90%), from study 3's sweep."""
    with open(BASELINE_CSV) as f:
        for row in csv.DictReader(f):
            if row["part"] == "baseline" and int(row["n"]) == n:
                return float(row["c70_learned_mean"]), float(row["c90_learned_mean"])
    return float("nan"), float("nan")


def boot_copies(per_task, thr, which, rng, B):
    """Bootstrap over tasks of copies needed (which: 1 learned, 2 fixed). Returns (16th, 84th percentile)."""
    T = len(per_task[0][1])
    out = []
    for _ in range(B):
        i = rng.integers(0, T, T)
        rows = [dict(copies=p[0], acc=float(p[which][i].mean())) for p in per_task]
        out.append(ir.copies_at(rows, thr, "acc"))
    out = np.array(out)
    ok = np.isfinite(out)
    if ok.mean() < 0.5:
        return float("nan"), float("nan")
    return float(np.nanpercentile(out, 16)), float(np.nanpercentile(out, 84))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir")
    ap.add_argument("--reps", type=int, default=40)
    ap.add_argument("--boot", type=int, default=200)
    ap.add_argument("--pred-tasks", type=int, default=20000)
    args = ap.parse_args()
    d = args.run_dir
    cfg = json.load(open(os.path.join(d, "config.json")))
    pairs = [ir.PairCal.from_json(p) for p in json.load(open(os.path.join(d, "pairs.json")))]
    tk = np.load(os.path.join(d, "tasks.npz"))
    P, R, a = tk["P"], tk["R"], tk["a"]
    n, Nmax = cfg["n"], cfg["snapshots"]
    have_bits = os.path.exists(os.path.join(d, "bits.npz"))
    if have_bits:
        bits = np.load(os.path.join(d, "bits.npz"))
        U, W = bits["u"], bits["w"]
    c70_cl, c90_cl = clifford_baseline(n)
    rng = np.random.default_rng(12345)

    sig_rows, curve_rows, need_rows = [], [], []
    for k, (t_us, tu_us) in enumerate(zip(cfg["tmem_us"], cfg["tmem_used_us"])):
        proto = ir.model(pairs, tu_us * 1e-6)
        decs = {int(N): ir.train_decoder_on_model(proto, n, int(N), rng) for N in ir.snapshot_grid(Nmax)}
        pred = ir.predicted_curve(proto, n, Nmax, decs, rng, T=args.pred_tasks)
        s_pred = ir.predicted_signal(proto, P, a)
        srow = dict(t_mem_us=t_us, rate_pred=proto.rate(), signal_pred=float(s_pred.mean()))
        nrow = dict(t_mem_us=t_us, rate_pred=srow["rate_pred"],
                    c70_pred=ir.copies_at(pred, 0.7, "acc_learned"), c90_pred=ir.copies_at(pred, 0.9, "acc_learned"))
        for r in pred:
            curve_rows.append(dict(t_mem_us=t_us, kind="predicted", **r))
        if have_bits:
            u, w = U[k], W[k]
            vp = ir.v_values(P, u, w).mean(1)
            vr = ir.v_values(R, u, w).mean(1)
            srow.update(signal_meas=float(vp.mean()), signal_meas_se=float(vp.std() / np.sqrt(len(vp))),
                        decoy_meas=float(vr.mean()), decoy_meas_se=float(vr.std() / np.sqrt(len(vr))))
            per_task = []
            meas = ir.accuracy_curve_from_bits(P, R, u, w, decs, rng, reps=args.reps, per_task=per_task)
            for r in meas:
                curve_rows.append(dict(t_mem_us=t_us, kind="measured", **r))
            for thr, tag in ((0.7, "c70"), (0.9, "c90")):
                nrow[f"{tag}_meas_learned"] = ir.copies_at(meas, thr, "acc_learned")
                nrow[f"{tag}_meas_fixed"] = ir.copies_at(meas, thr, "acc_fixed")
                lo, hi = boot_copies(per_task, thr, 1, rng, args.boot)
                nrow[f"{tag}_meas_learned_lo"], nrow[f"{tag}_meas_learned_hi"] = lo, hi
        sig_rows.append(srow)
        need_rows.append(nrow)
        print(f"t_mem {t_us:6.1f} us: " + ", ".join(f"{k_}={v:.4g}" for k_, v in nrow.items() if k_ != "t_mem_us"),
              flush=True)

    def write(name, rows):
        keys = []
        for r in rows:
            keys += [k_ for k_ in r if k_ not in keys]
        with open(os.path.join(d, name), "w", newline="") as f:
            wr = csv.DictWriter(f, keys)
            wr.writeheader()
            wr.writerows(rows)

    write("signal.csv", sig_rows)
    write("curves.csv", curve_rows)
    write("copies_needed.csv", need_rows)
    plots(d, cfg, sig_rows, curve_rows, need_rows, c70_cl, c90_cl, have_bits)
    summary(d, cfg, pairs, sig_rows, need_rows, c70_cl, c90_cl, have_bits)


def crossing(need_rows, key, c_cl, available):
    """First storage time where copies needed reaches the single-copy baseline (linear interpolation in log copies).
    nan (target not reached within the copies available per task) counts as a crossing only if available >= c_cl."""
    t = np.array([r["t_mem_us"] for r in need_rows])
    c = np.array([r.get(key, np.nan) for r in need_rows], float)
    for i in range(1, len(t)):
        if np.isfinite(c[i - 1]) and c[i - 1] < c_cl and (not np.isfinite(c[i]) or c[i] >= c_cl):
            if not np.isfinite(c[i]):
                if available < c_cl:
                    return f"not resolved after {t[i - 1]:g} us (only {available} copies per task)"
                return f"between {t[i - 1]:g} and {t[i]:g} us"
            f = (np.log(c_cl) - np.log(c[i - 1])) / (np.log(c[i]) - np.log(c[i - 1]))
            return f"{t[i - 1] + f * (t[i] - t[i - 1]):.0f} us"
    if np.all(np.isfinite(c)) and np.all(c < c_cl):
        return f"none up to {t[-1]:g} us"
    return "below the first storage time"


def plots(d, cfg, sig_rows, curve_rows, need_rows, c70_cl, c90_cl, have_bits):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    t = [r["t_mem_us"] for r in sig_rows]
    blue, orange, grey = "#2a6fdb", "#e07b39", "#6b6b6b"

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(t, [r["signal_pred"] for r in sig_rows], "-", color=blue, label="predicted (model, same calibration)")
    if have_bits:
        ax.errorbar(t, [r["signal_meas"] for r in sig_rows], yerr=[r["signal_meas_se"] for r in sig_rows], fmt="o",
                    color=orange, label="measured, true Pauli P")
        ax.errorbar(t, [r["decoy_meas"] for r in sig_rows], yerr=[r["decoy_meas_se"] for r in sig_rows], fmt="s",
                    color=grey, ms=4, label="measured, decoy R")
    ax.axhline(0.95 ** 2, color=grey, ls=":", lw=1, label="noiseless a$^2$")
    ax.set_xlabel("storage time of copy B (us)")
    ax.set_ylabel("mean Bell estimate of tr(Q rho)$^2$")
    ax.set_title(f"{cfg['backend']}, n = {cfg['n']}: signal vs storage time")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(d, "signal.png"), dpi=150)
    plt.close(fig)

    fig, axs = plt.subplots(1, 2, figsize=(11, 4))
    for ax, tag, ccl, thr in ((axs[0], "c70", c70_cl, 70), (axs[1], "c90", c90_cl, 90)):
        ax.plot(t, [r[f"{tag}_pred"] for r in need_rows], "-", color=blue, label="two-copy, predicted")
        if have_bits:
            y = np.array([r[f"{tag}_meas_learned"] for r in need_rows], float)
            lo = np.array([r[f"{tag}_meas_learned_lo"] for r in need_rows], float)
            hi = np.array([r[f"{tag}_meas_learned_hi"] for r in need_rows], float)
            ax.errorbar(t, y, yerr=[np.clip(y - lo, 0, None), np.clip(hi - y, 0, None)], fmt="o", color=orange,
                        label="two-copy, measured (trained decoder)")
            ax.plot(t, [r[f"{tag}_meas_fixed"] for r in need_rows], "x", color=orange, alpha=0.6,
                    label="two-copy, measured (mean estimator)")
        ax.axhline(ccl, color=grey, ls="--", label="single-copy Clifford shadows (noiseless)")
        ax.axhline(2 * cfg["snapshots"], color=grey, ls=":", lw=1, label="copies available per task")
        ax.set_yscale("log")
        ax.set_xlabel("storage time of copy B (us)")
        ax.set_ylabel(f"copies for {thr}% accuracy")
        ax.set_title(f"{thr}% target")
        ax.legend(fontsize=7)
    fig.suptitle(f"{cfg['backend']}, n = {cfg['n']}")
    fig.tight_layout()
    fig.savefig(os.path.join(d, "copies_vs_tmem.png"), dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    cmap = plt.get_cmap("viridis")
    tms = sorted(set(r["t_mem_us"] for r in curve_rows))
    for i, tm in enumerate(tms):
        col = cmap(i / max(len(tms) - 1, 1))
        pr = [r for r in curve_rows if r["t_mem_us"] == tm and r["kind"] == "predicted"]
        ax.plot([r["copies"] for r in pr], [r["acc_learned"] for r in pr], "-", color=col, lw=1, label=f"{tm:g} us")
        me = [r for r in curve_rows if r["t_mem_us"] == tm and r["kind"] == "measured"]
        if me:
            ax.errorbar([r["copies"] for r in me], [r["acc_learned"] for r in me],
                        yerr=[r["se_learned"] for r in me], fmt="o", ms=3, color=col)
    ax.set_xscale("log")
    ax.axhline(0.7, color=grey, ls=":", lw=1)
    ax.axhline(0.9, color=grey, ls=":", lw=1)
    ax.set_xlabel("copies of rho")
    ax.set_ylabel("accuracy (trained decoder)")
    ax.set_title("lines: predicted, dots: measured")
    ax.legend(fontsize=7, title="storage", ncol=2)
    fig.tight_layout()
    fig.savefig(os.path.join(d, "accuracy_curves.png"), dpi=150)
    plt.close(fig)


def summary(d, cfg, pairs, sig_rows, need_rows, c70_cl, c90_cl, have_bits):
    L = [f"# Run {os.path.basename(os.path.normpath(d))}", "",
         f"Backend {cfg['backend']}{' (local noisy simulation of the calibration snapshot)' if cfg.get('fake') else ''}"
         f", n = {cfg['n']}, {cfg['tasks']} tasks x {cfg['snapshots']} snapshots per storage time, "
         f"dynamical decoupling {'on' if cfg.get('dd') else 'off'}. Estimated QPU time {cfg['est_qpu_s'] / 60:.1f} min.",
         "", "Qubit pairs (A, B = stored): " + ", ".join(f"{p.A.q}-{p.B.q}" for p in pairs), "",
         f"Single-copy baseline (noiseless Clifford shadows, n = {cfg['n']}): {c70_cl:.0f} copies for 70%, "
         f"{c90_cl:.0f} for 90%.", "",
         "| storage (us) | rate (pred) | signal pred | signal meas | c70 pred | c70 meas (68% CI) | c90 pred | c90 meas |",
         "|---|---|---|---|---|---|---|---|"]
    for s, r in zip(sig_rows, need_rows):
        sm = f"{s['signal_meas']:.3f} ± {s['signal_meas_se']:.3f}" if have_bits else "-"
        c70m = (f"{r['c70_meas_learned']:.1f} ({r['c70_meas_learned_lo']:.1f}-{r['c70_meas_learned_hi']:.1f})"
                if have_bits else "-")
        c90m = f"{r['c90_meas_learned']:.1f}" if have_bits else "-"
        L.append(f"| {s['t_mem_us']:g} | {s['rate_pred']:+.3f} | {s['signal_pred']:.3f} | {sm} | {r['c70_pred']:.1f} | "
                 f"{c70m} | {r['c90_pred']:.1f} | {c90m} |")
    L += ["", f"Predicted crossing with the single-copy baseline: 70%: {crossing(need_rows, 'c70_pred', c70_cl, 2 * cfg['snapshots'])}, "
              f"90%: {crossing(need_rows, 'c90_pred', c90_cl, 2 * cfg['snapshots'])}."]
    if have_bits:
        L += [f"Measured crossing (trained decoder): 70%: {crossing(need_rows, 'c70_meas_learned', c70_cl, 2 * cfg['snapshots'])}, "
              f"90%: {crossing(need_rows, 'c90_meas_learned', c90_cl, 2 * cfg['snapshots'])}."]
    L += ["", "nan = target not reached within the copies available per task "
              f"({2 * cfg['snapshots']})."]
    open(os.path.join(d, "summary.md"), "w").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
