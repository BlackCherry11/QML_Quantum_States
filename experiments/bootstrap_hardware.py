"""Bootstrap error bars for every headline number of the IBM runs (no QPU). Resampling unit: the task (each task has its
own unknown Pauli and its own snapshots, so tasks are independent; snapshots of one task are not).

For each run and condition: measured signal E[v_P] and its ratio to the model, copies needed for 70% / 90% (learned
decoder trained on the model, and the fixed mean rule), and for the storage sweeps the storage time where the two-copy
learner needs as many copies as noiseless single-copy Clifford shadows (the 'crossing'), with the same resampled tasks at
every storage time. For the scaling runs also the per-pair signal loss (slope of log signal vs n) and its ratio to the
model. Intervals: 68% (16-84th percentile) and 95% (2.5-97.5th).

Usage: python experiments/bootstrap_hardware.py [--boot 1000] [--reps 30] [--out results/ibm_run/bootstrap]
"""
import argparse
import csv
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
sys.path.insert(0, os.path.dirname(__file__))
from qmem import ibm_run as ir  # noqa: E402
from qmem import noise_gap as ng  # noqa: E402
from ibm_analyze import clifford_baseline  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
RUNS = os.path.join(HERE, "..", "results", "ibm_run")
STORAGE = [("kingston main (no DD)", "kingston_20261213/main"), ("kingston DD", "kingston_20261213/dd"),
           ("kingston phase-corrected", "kingston_20261213/corrected"),
           ("kingston screened + corrected", "kingston_20261213/screened_corrected"),
           ("kingston 26 Dec screened + corrected", "kingston_20261226/storage")]
SCALING = [("kingston scaling", "kingston_20261213/scaling"), ("fez scaling", "fez_20261213/scaling"),
           ("kingston 26 Dec scaling", "kingston_20261226/scaling")]
CROSSTALK = [("kingston crosstalk", "kingston_20261213/crosstalk")]


def pct(x):
    x = np.asarray(x, float)
    ok = x[np.isfinite(x)]
    frac = len(ok) / len(x)
    if frac < 0.5:
        return dict(lo68=np.nan, hi68=np.nan, lo95=np.nan, hi95=np.nan, resolved=frac)
    return dict(lo68=np.percentile(ok, 16), hi68=np.percentile(ok, 84), lo95=np.percentile(ok, 2.5),
                hi95=np.percentile(ok, 97.5), resolved=frac)


def copies_from(per_task, idx, which, thr):
    rows = [dict(copies=p[0], acc=float(p[which][idx].mean())) for p in per_task]
    return ir.copies_at(rows, thr, "acc")


def crossing_time(ts, copies, c_cl):
    """First storage time where copies needed reaches c_cl (log-linear interpolation). nan if never resolved."""
    c = np.asarray(copies, float)
    if np.isfinite(c[0]) and c[0] >= c_cl:
        return ts[0]
    for i in range(1, len(ts)):
        if np.isfinite(c[i - 1]) and c[i - 1] < c_cl:
            if not np.isfinite(c[i]):
                return 0.5 * (ts[i - 1] + ts[i])  # not reached within the copies taken: crossed in between
            if c[i] >= c_cl:
                f = (np.log(c_cl) - np.log(c[i - 1])) / (np.log(c[i]) - np.log(c[i - 1]))
                return ts[i - 1] + f * (ts[i] - ts[i - 1])
    return np.inf if np.all(np.isfinite(c)) else np.nan


def condition_numbers(P, R, u, w, proto, n, Nmax, rng, reps, a):
    decs = {int(N): ir.train_decoder_on_model(proto, n, int(N), rng) for N in ir.snapshot_grid(Nmax)}
    per_task = []
    ir.accuracy_curve_from_bits(P, R, u, w, decs, rng, reps=reps, per_task=per_task)
    vp = ir.v_values(P, u, w).mean(1)
    sp = ir.predicted_signal(proto, P, a)
    return per_task, vp, sp


def row_for(label, cond, per_task, vp, sp, B_idx, c_cl):
    out = []
    T = len(vp)
    allidx = np.arange(T)
    r = dict(run=label, condition=cond, tasks=T)
    vals = dict(signal=lambda i: vp[i].mean(), signal_ratio_to_model=lambda i: vp[i].mean() / sp[i].mean())
    for thr in (0.7, 0.9):
        for which, nm in ((1, "learned"), (2, "fixed")):
            vals[f"c{int(thr * 100)}_{nm}"] = (lambda th, wh: (lambda i: copies_from(per_task, i, wh, th)))(thr, which)
    for k, f in vals.items():
        x0 = f(allidx)
        bs = [f(i) for i in B_idx]
        p = pct(bs)
        out.append(dict(r, quantity=k, value=x0, **p))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--boot", type=int, default=1000)
    ap.add_argument("--reps", type=int, default=30)
    ap.add_argument("--out", default=os.path.join(RUNS, "bootstrap"))
    ap.add_argument("--only", default=None, help="storage, scaling or crosstalk")
    ap.add_argument("--match", default="", help="only runs whose label contains this text (use with a separate --out)")
    args = ap.parse_args()
    for runs in (STORAGE, SCALING, CROSSTALK):
        runs[:] = [r for r in runs if args.match in r[0]]
    os.makedirs(args.out, exist_ok=True)
    rng = np.random.default_rng(777)
    rows, cross_rows = [], []

    if args.only in (None, "storage"):
        for label, sub in STORAGE:
            d = os.path.join(RUNS, sub)
            cfg = json.load(open(os.path.join(d, "config.json")))
            pairs = [ir.PairCal.from_json(p) for p in json.load(open(os.path.join(d, "pairs.json")))]
            tk, b = np.load(os.path.join(d, "tasks.npz")), np.load(os.path.join(d, "bits.npz"))
            P, R, a = tk["P"], tk["R"], tk["a"]
            n, N, T = cfg["n"], cfg["snapshots"], len(P)
            c70_cl, c90_cl = clifford_baseline(n)
            B_idx = [rng.integers(0, T, T) for _ in range(args.boot)]
            ts, pts = [], []
            for k, (t_us, tu) in enumerate(zip(cfg["tmem_us"], cfg["tmem_used_us"])):
                proto = ir.model(pairs, tu * 1e-6)
                per_task, vp, sp = condition_numbers(P, R, b["u"][k], b["w"][k], proto, n, N, rng, args.reps, a)
                rows += row_for(label, f"t_mem={t_us:g}us", per_task, vp, sp, B_idx, c70_cl)
                ts.append(t_us)
                pts.append(per_task)
                print(f"{label} t={t_us:g}: done", flush=True)
            for thr, ccl in ((0.7, c70_cl), (0.9, c90_cl)):
                def cr(i):
                    return crossing_time(ts, [copies_from(pt, i, 1, thr) for pt in pts], ccl)
                x0 = cr(np.arange(T))
                bs = np.array([cr(i) for i in B_idx])
                fin = bs[np.isfinite(bs)]
                cross_rows.append(dict(run=label, threshold=thr, clifford_copies=ccl, crossing_us=x0,
                                       lo68=np.percentile(fin, 16) if len(fin) else np.nan,
                                       hi68=np.percentile(fin, 84) if len(fin) else np.nan,
                                       lo95=np.percentile(fin, 2.5) if len(fin) else np.nan,
                                       hi95=np.percentile(fin, 97.5) if len(fin) else np.nan,
                                       frac_beyond_sweep=float(np.mean(bs == np.inf)),
                                       frac_unresolved=float(np.mean(np.isnan(bs)))))
                print(f"{label}: crossing {thr:.0%} = {x0} us", flush=True)
            write(os.path.join(args.out, "storage_ci.csv"), [r for r in rows if r["run"] in dict(STORAGE)])
            write(os.path.join(args.out, "crossings_ci.csv"), cross_rows)

    if args.only in (None, "scaling"):
        slope_rows = []
        for label, sub in SCALING:
            d = os.path.join(RUNS, sub)
            cfg = json.load(open(os.path.join(d, "config.json")))
            pairs = [ir.PairCal.from_json(p) for p in json.load(open(os.path.join(d, "pairs.json")))]
            tk, b = np.load(os.path.join(d, "tasks.npz")), np.load(os.path.join(d, "bits.npz"))
            T = cfg["tasks"]
            B_idx = [rng.integers(0, T, T) for _ in range(args.boot)]
            sig, sigp = {}, {}
            for n, N in zip(cfg["ns"], cfg["snapshots"]):
                P, R, a = tk[f"P{n}"], tk[f"R{n}"], tk[f"a{n}"]
                proto = ir.model(pairs[:n], 0.0)
                per_task, vp, sp = condition_numbers(P, R, b[f"u{n}"], b[f"w{n}"], proto, n, N, rng, args.reps, a)
                c70_cl, _ = clifford_baseline(n) if n <= 12 else (np.nan, np.nan)
                rows += row_for(label, f"n={n}", per_task, vp, sp, B_idx, c70_cl)
                sig[n], sigp[n] = vp, sp
                print(f"{label} n={n}: done", flush=True)
            # per-pair loss: slope of ln(signal) vs n (fit over all n), measured vs model, and its ratio
            ns = np.array(sorted(sig))

            def slopes(idxs):
                m = np.array([np.log(max(sig[n][idxs[j]].mean(), 1e-4)) for j, n in enumerate(ns)])
                p = np.array([np.log(sigp[n][idxs[j]].mean()) for j, n in enumerate(ns)])
                sm, sp_ = np.polyfit(ns, m, 1)[0], np.polyfit(ns, p, 1)[0]
                return sm, sp_, sm / sp_
            base = slopes([np.arange(T)] * len(ns))
            bs = np.array([slopes([rng.integers(0, T, T) for _ in ns]) for _ in range(args.boot)])
            for j, nm in enumerate(("ln_signal_per_pair_meas", "ln_signal_per_pair_model", "loss_ratio_meas_over_model")):
                slope_rows.append(dict(run=label, quantity=nm, value=base[j], **pct(bs[:, j])))
            print(f"{label}: slope meas {base[0]:.4f}, model {base[1]:.4f}, ratio {base[2]:.2f}", flush=True)
        write(os.path.join(args.out, "scaling_ci.csv"), [r for r in rows if r["run"] in dict(SCALING)])
        write(os.path.join(args.out, "scaling_slopes_ci.csv"), slope_rows)

    if args.only in (None, "crosstalk"):
        for label, sub in CROSSTALK:
            d = os.path.join(RUNS, sub)
            cfg = json.load(open(os.path.join(d, "config.json")))
            blocks = ng.load_blocks(d)
            T = cfg["tasks"]
            B_idx = [rng.integers(0, T, T) for _ in range(args.boot)]
            R = np.load(os.path.join(d, "tasks.npz"))["R"]
            for blk in blocks:
                proto = ir.model(blk["pairs"], 0.0)
                per_task, vp, sp = condition_numbers(blk["P"], R, blk["u"], blk["w"], proto, blk["n"],
                                                     cfg["snapshots"], rng, args.reps, blk["a"])
                rows += row_for(label, blk["label"], per_task, vp, sp, B_idx, np.nan)
            # packed - spread difference of the signal ratio (same tasks in both layouts: paired bootstrap)
            r_ = {}
            for blk in blocks:
                vp = ir.v_values(blk["P"], blk["u"], blk["w"]).mean(1)
                sp = ir.predicted_signal(ir.model(blk["pairs"], 0.0), blk["P"], blk["a"])
                r_[blk["label"]] = (vp, sp)

            def diff(i):
                return (r_["packed"][0][i].mean() / r_["packed"][1][i].mean()
                        - r_["spread"][0][i].mean() / r_["spread"][1][i].mean())
            rows.append(dict(run=label, condition="packed - spread", tasks=T, quantity="signal_ratio_difference",
                             value=diff(np.arange(T)), **pct([diff(i) for i in B_idx])))
        write(os.path.join(args.out, "crosstalk_ci.csv"), [r for r in rows if r["run"] in dict(CROSSTALK)])


def write(path, rows):
    if not rows:
        return
    keys = []
    for r in rows:
        keys += [k for k in r if k not in keys]
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, keys)
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()
