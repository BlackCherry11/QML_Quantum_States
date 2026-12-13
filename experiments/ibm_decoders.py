"""Re-analyse IBM runs with decoders that know (or learn) what the stored qubits actually do. No QPU time.

For each query Q the decoders score the snapshots by a likelihood ratio, sum_k log(1 + s_Q v_Q,k), where s_Q is the
expected value of v_Q if Q were the unknown Pauli. They differ only in where s_Q comes from:

  mean        no model: larger mean of v (s_Q = small positive constant). The baseline.
  model       s_Q from the calibration-sheet model (qmem.ibm_run.model), no phase errors.
  ramsey      s_Q from the model plus the Ramsey calibration of the stored qubits: measured phase at that storage time
              (unless the run already corrected it) and measured contrast as the coherence decay. Uses no hardware labels.
  learned     s_Q = a^2 prod_i c_i(type of Q_i), with one factor per pair and Pauli type (Z or X/Y), fitted on
              hardware tasks with known answers by least squares, 5-fold cross-validation over tasks: every task is scored
              by factors fitted on the other 80%. The factors may be negative, so a phase that flips the sign of the
              signal is learned from data, as is extra decay (e.g. a beating qubit).

Usage: python experiments/ibm_decoders.py OUT_DIR --cal phase_cal.json LABEL=RUN_DIR[:corrected|:dd] ...
Writes OUT_DIR/decoders.csv (accuracy curves), decoders_copies.csv (copies for 70% / 90%), decoders.png, summary.
"""
import argparse
import csv
import json
import os
import sys

import numpy as np
from scipy.optimize import least_squares

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from qmem import ibm_run as ir  # noqa: E402
from ibm_analyze import clifford_baseline  # noqa: E402

A2 = ir.A_MAG ** 2


def type_index(Q):
    """0: I, 1: Z, 2: X or Y."""
    return np.where(Q == 0, 0, np.where(Q == 3, 1, 2))


def factor_signal(c, Q):
    """c: (n, 2) factors for (Z, X/Y) per pair. Q: (T, n). Returns a^2 prod over the support of c."""
    ti = type_index(Q)
    f = np.ones(Q.shape)
    for k in (1, 2):
        f = np.where(ti == k, c[None, :, k - 1], f)
    return A2 * f.prod(1)


def fit_factors(P, mP, c0):
    n = P.shape[1]

    def res(x):
        return factor_signal(x.reshape(n, 2), P) - mP

    return least_squares(res, np.clip(c0, -0.99, 0.99).ravel(), bounds=(-1.0, 1.0)).x.reshape(n, 2)


def model_signal(proto, Q):
    """E[v_Q] if Q were the unknown Pauli (|a| = 0.95)."""
    return ir.predicted_signal(proto, Q, np.full(Q.shape[0], ir.A_MAG))


def acc_curve(vP, vR, sP, sR, rng, reps=40):
    """Per-task accuracy vs N for the likelihood-ratio decoder with signals sP, sR (T,). Returns list of
    (copies, per-task accuracy (T,))."""
    T, Nmax = vP.shape
    sP = np.clip(sP, -0.995, 0.995)[:, None]
    sR = np.clip(sR, -0.995, 0.995)[:, None]
    lP = np.log1p(sP * vP)  # (T, Nmax)
    lR = np.log1p(sR * vR)
    out = []
    for N in ir.snapshot_grid(Nmax):
        acc = np.zeros((reps, T))
        for r in range(reps):
            idx = np.argsort(rng.random((T, Nmax)), axis=1)[:, :N]
            d = np.take_along_axis(lP, idx, 1).sum(1) - np.take_along_axis(lR, idx, 1).sum(1)
            acc[r] = np.where(d == 0, 0.5, d > 0)
        out.append((2 * int(N), acc.mean(0)))
    return out


def ramsey_at(cal, t_us):
    ct = np.array(cal["tmem_us"])
    unw = np.unwrap(np.array(cal["phase"]), axis=0)
    C = np.array(cal["contrast"])
    ph = np.array([np.interp(t_us, ct, unw[:, i]) for i in range(unw.shape[1])])
    r = np.array([np.interp(t_us, ct, C[:, i]) for i in range(C.shape[1])]) / np.maximum(C[0], 1e-3)
    r = np.clip(r, 1e-3, 0.999)
    T2 = [(-t_us * 1e-6 / np.log(x)) if t_us > 0 else None for x in r]
    return ph, T2


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--cal", required=True)
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--reps", type=int, default=40)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    cal = json.load(open(args.cal))
    rng = np.random.default_rng(7)
    curve_rows, need_rows = [], []
    c70_cl, c90_cl = clifford_baseline(4)
    for spec in args.runs:
        label, rest = spec.split("=", 1)
        d, _, kind = rest.partition(":")
        cfg = json.load(open(os.path.join(d, "config.json")))
        pairs = [ir.PairCal.from_json(p) for p in json.load(open(os.path.join(d, "pairs.json")))]
        tk = np.load(os.path.join(d, "tasks.npz"))
        b = np.load(os.path.join(d, "bits.npz"))
        P, R = tk["P"], tk["R"]
        T, n = P.shape
        folds = np.arange(T) % 5
        rng.shuffle(folds)
        for k, (t_us, tu_us) in enumerate(zip(cfg["tmem_us"], cfg["tmem_used_us"])):
            vP = ir.v_values(P, b["u"][k], b["w"][k]).astype(float)
            vR = ir.v_values(R, b["u"][k], b["w"][k]).astype(float)
            proto = ir.model(pairs, tu_us * 1e-6)
            sig = {"mean": (np.full(T, 0.05), np.full(T, 0.05)),
                   "model": (model_signal(proto, P), model_signal(proto, R))}
            if kind != "dd":  # the Ramsey calibration describes free storage, not decoupled storage
                ph, T2 = ramsey_at(cal, tu_us)
                if kind == "corrected":
                    ph = np.zeros_like(ph)
                pr = ir.model(pairs, tu_us * 1e-6, phases=ph, T2_mem=T2)
                sig["ramsey"] = (model_signal(pr, P), model_signal(pr, R))
            # learned: per-pair factors from the other folds' tasks
            sPl, sRl = np.zeros(T), np.zeros(T)
            c0 = np.stack([[model_signal(proto, np.eye(1, n, i, dtype=int) * q)[0] / A2
                            for q in (3, 1)] for i in range(n)])
            mP = vP.mean(1)
            for f in range(5):
                tr, te = folds != f, folds == f
                c = fit_factors(P[tr], mP[tr], c0)
                sPl[te], sRl[te] = factor_signal(c, P[te]), factor_signal(c, R[te])
            sig["learned"] = (sPl, sRl)
            for name, (sP, sR) in sig.items():
                cur = acc_curve(vP, vR, sP, sR, rng, args.reps)
                rows = [dict(copies=cp, acc=float(a.mean())) for cp, a in cur]
                for r in rows:
                    curve_rows.append(dict(run=label, t_mem_us=t_us, decoder=name, **r))
                need_rows.append(dict(run=label, t_mem_us=t_us, decoder=name,
                                      c70=ir.copies_at(rows, 0.7, "acc"), c90=ir.copies_at(rows, 0.9, "acc")))
            print(f"{label} t={t_us:g}: " + ", ".join(f"{r['decoder']} {r['c70']:.3g}/{r['c90']:.3g}"
                                                      for r in need_rows if r["run"] == label and
                                                      r["t_mem_us"] == t_us), flush=True)
    for name, rows in (("decoders.csv", curve_rows), ("decoders_copies.csv", need_rows)):
        with open(os.path.join(args.out, name), "w", newline="") as f:
            w = csv.DictWriter(f, list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    report(args.out, need_rows, c70_cl, c90_cl)


def crossing(rows, key, ccl, available=128):
    t = np.array([r["t_mem_us"] for r in rows])
    c = np.array([r[key] for r in rows], float)
    for i in range(1, len(t)):
        if np.isfinite(c[i - 1]) and c[i - 1] < ccl and (not np.isfinite(c[i]) or c[i] >= ccl):
            if not np.isfinite(c[i]):
                return float(t[i - 1]), float(t[i])
            f = (np.log(ccl) - np.log(c[i - 1])) / (np.log(c[i]) - np.log(c[i - 1]))
            x = t[i - 1] + f * (t[i] - t[i - 1])
            return float(x), float(x)
    if np.isfinite(c[0]) and c[0] >= ccl:
        return 0.0, 0.0
    return float(t[-1]), float("inf")


def report(out, need_rows, c70_cl, c90_cl):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    runs = list(dict.fromkeys(r["run"] for r in need_rows))
    decs = ["mean", "model", "ramsey", "learned"]
    cols = {"mean": "#6b6b6b", "model": "#2a6fdb", "ramsey": "#e07b39", "learned": "#1b9e77"}
    fig, axs = plt.subplots(len(runs), 2, figsize=(11, 3.3 * len(runs)), squeeze=False)
    lines = ["| run | decoder | 70% crossing (us) | 90% crossing (us) | copies 70% at 25 / 50 us |", "|---|---|---|---|---|"]
    for i, run in enumerate(runs):
        for j, (key, ccl) in enumerate((("c70", c70_cl), ("c90", c90_cl))):
            ax = axs[i, j]
            for dname in decs:
                rr = [r for r in need_rows if r["run"] == run and r["decoder"] == dname]
                if not rr:
                    continue
                ax.plot([r["t_mem_us"] for r in rr], [r[key] for r in rr], "-o", ms=3, color=cols[dname], label=dname)
            ax.axhline(ccl, color="black", ls="--", lw=1, label="Clifford shadows")
            ax.set_yscale("log")
            ax.set_title(f"{run}: copies for {key[1:]}%")
            ax.set_xlabel("storage time (us)")
            ax.legend(fontsize=7)
        for dname in decs:
            rr = [r for r in need_rows if r["run"] == run and r["decoder"] == dname]
            if not rr:
                continue
            def fmt(x):
                if x[1] == float("inf"):
                    return f"> {x[0]:.0f}"
                return f"{x[0]:.0f}" if x[0] == x[1] else f"{x[0]:.0f}-{x[1]:.0f}"
            c25 = next((r["c70"] for r in rr if r["t_mem_us"] == 25), np.nan)
            c50 = next((r["c70"] for r in rr if r["t_mem_us"] == 50), np.nan)
            lines.append(f"| {run} | {dname} | {fmt(crossing(rr, 'c70', c70_cl))} | {fmt(crossing(rr, 'c90', c90_cl))} "
                         f"| {c25:.1f} / {c50:.1f} |")
    fig.tight_layout()
    fig.savefig(os.path.join(out, "decoders.png"), dpi=130)
    txt = "\n".join(lines) + "\n\nnan: target not reached with 128 copies per task. A range a-b: crossing between two " \
                             "storage times where the later one is not resolved.\n"
    open(os.path.join(out, "decoders_summary.md"), "w").write(txt)
    print(txt)


if __name__ == "__main__":
    main()
