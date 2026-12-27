"""Explain the ~2x extra per-pair signal loss seen on ibm_kingston and ibm_fez, using only data already taken (no QPU).

Every pair in every shot is a known-answer test (see qmem.noise_gap). From the existing runs this script measures, per
pair, the three Bell contrasts c_X, c_Y, c_Z, their split into Bell-frame flip classes (u only, w only, both), error
asymmetry, free-bit bias, shot-to-shot memory, same-shot correlations between pairs, the dependence on the number of
simultaneous pairs (nested scaling runs) and the stability over two hours (pairs that appear in several runs). It then
asks which candidate effect, added to the calibrated pair model, can reproduce the loss *and* its fingerprint, fits the
surviving combination, and checks it out of sample (other chip, other runs).

Usage: python experiments/noise_gap.py [--boot 300] [--out results/noise_gap]
"""
import argparse
import csv
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from qmem import ibm_run as ir  # noqa: E402
from qmem import noise_gap as ng  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
RUNS = os.path.join(HERE, "..", "results", "ibm_run")
K = os.path.join(RUNS, "kingston_20261213")
F = os.path.join(RUNS, "fez_20261213")
BLUE, ORANGE, AQUA, YELLOW, GRAY, INK, INK2 = "#257de0", "#f47230", "#00b894", "#f2a600", "#8c8c8c", "#191919", "#666666"

# (label, folder, t index or None, chip, approx. UTC time of the job)
SOURCES = [("main", os.path.join(K, "main"), 0, "kingston", "12:15"),
           ("dd", os.path.join(K, "dd"), 0, "kingston", "12:20"),
           ("corrected", os.path.join(K, "corrected"), 0, "kingston", "13:02"),
           ("scaling", os.path.join(K, "scaling"), None, "kingston", "13:40"),
           ("screened", os.path.join(K, "screened_corrected"), 0, "kingston", "13:43"),
           ("crosstalk", os.path.join(K, "crosstalk"), None, "kingston", "14:15"),
           ("scaling", os.path.join(F, "scaling"), None, "fez", "14:40")]

CANDIDATES = [  # (name, effect key, lo, hi, what it stands for)
    ("readout under-reported (x k)", "ro_scale", 1.0, 40.0, "reported p10, p01 of every qubit times k"),
    ("extra symmetric readout flips", "ro_add", 0.0, 0.2, "probability added to p10 and p01 of every qubit"),
    ("CZ error under-reported (x k)", "e2_scale", 1.0, 200.0, "reported CZ error times k"),
    ("SX error under-reported (x k)", "e1_scale", 1.0, 2000.0, "reported SX error times k"),
    ("extra isotropic 2q error", "depol_add", 0.0, 0.5, "two-qubit depolarizing probability after the circuit"),
    ("extra dephasing", "deph_add", 0.0, 0.2, "Z-flip probability per qubit before the circuit"),
    ("extra bit flips", "flip_add", 0.0, 0.2, "X-flip probability per qubit before the circuit"),
    ("leakage (reads 1)", "leak", 0.0, 0.3, "probability per qubit of being leaked at readout"),
    ("CZ conditional-phase error", "cphase", 0.0, 3.0, "coherent ZZ angle after the CZ (rad)"),
    ("initialisation error (starts in |1>)", "init", 0.0, 0.2, "probability per qubit of starting in |1>"),
]


# ------------------------------------------------------------------------------------------------ data

class Block:
    def __init__(self, src, chip, time, blk):
        self.src, self.chip, self.time, self.b = src, chip, time, blk
        self.label = f"{chip} {src} {blk['label']}"
        self.n = blk["n"]
        self.pairs = blk["pairs"]
        self.cnt = ng.task_counts(blk)
        self.T = self.cnt["shots"].shape[0]
        self.st = ng.stats_from_counts(self.cnt)


_MODEL_CACHE = {}


def model_pair_stats(pc, **eff):
    key = (json.dumps(pc.to_json(), sort_keys=True), json.dumps(eff, sort_keys=True))
    if key not in _MODEL_CACHE:
        _MODEL_CACHE[key] = ng.model_stats(ng.pair_outcomes(pc, **eff))
    return _MODEL_CACHE[key]


def model_block(pairs, **eff):
    s = [model_pair_stats(pc, **eff) for pc in pairs]
    return {k: np.array([x[k] for x in s]) for k in s[0]}


def load_all():
    blocks = []
    for src, d, ti, chip, time in SOURCES:
        for blk in ng.load_blocks(d, ti):
            blocks.append(Block(src, chip, time, blk))
            print(f"loaded {blocks[-1].label}: {blocks[-1].T} tasks, n = {blocks[-1].n}", flush=True)
    return blocks


def boot_idx(T, B, rng):
    return [None] + [rng.integers(0, T, T) for _ in range(B)]


def ci(x):
    x = np.asarray(x, float)
    x0, xb = x[0], x[1:]
    xb = xb[np.isfinite(xb)]
    return dict(value=float(x0), lo68=float(np.percentile(xb, 16)), hi68=float(np.percentile(xb, 84)),
                lo95=float(np.percentile(xb, 2.5)), hi95=float(np.percentile(xb, 97.5)))


def fmt(c, d=4):
    return f"{c['value']:.{d}f} [{c['lo95']:.{d}f}, {c['hi95']:.{d}f}]"


# ------------------------------------------------------------------------------------------------ fingerprints

def fingerprint(st, mod):
    """Excess over the model, averaged over pairs: infidelity, flip classes, Z asymmetry (err0 - err1), free-bit bias,
    rate ratio, plus the across-pair correlation of the excess with reported readout and CZ error."""
    inf_m, inf_0 = 1 - st["c"].mean(1), 1 - mod["c"].mean(1)
    dq = ng.flip_classes(st["c"]) - ng.flip_classes(mod["c"])
    r_m = ng.pair_rate_from_contrasts(st["c"]).mean()
    r_0 = ng.pair_rate_from_contrasts(mod["c"]).mean()
    return dict(inf_meas=inf_m.mean(), inf_model=inf_0.mean(), excess=(inf_m - inf_0).mean(),
                excess_median=np.median(inf_m - inf_0), ratio=inf_m.mean() / inf_0.mean(),
                dq_u=dq[:, 0].mean(), dq_w=dq[:, 1].mean(), dq_uw=dq[:, 2].mean(),
                iso_share=3 * dq[:, 2].mean() / dq.sum(1).mean(),
                d_asym=((st["err0"] - st["err1"]) - (mod["err0"] - mod["err1"]))[:, 2].mean(),
                d_bias=(st["free_bias"] - mod["free_bias"]).mean(),
                rate_meas=r_m, rate_model=r_0, rate_ratio=r_m / r_0)


def boot_fingerprint(blk, mod, B, rng):
    out = []
    for idx in boot_idx(blk.T, B, rng):
        out.append(fingerprint(ng.stats_from_counts(blk.cnt, idx), mod))
    keys = out[0].keys()
    res = {k: ci([o[k] for o in out]) for k in keys}
    # correlation of per-pair excess with reported numbers
    ro = np.array([(pc.A.p10 + pc.A.p01 + pc.B.p10 + pc.B.p01) / 4 for pc in blk.pairs])
    e2 = np.array([pc.e2 for pc in blk.pairs])
    t2 = np.array([min(pc.A.T2, pc.B.T2) for pc in blk.pairs])
    inf0 = 1 - mod["c"].mean(1)
    for nm, v in (("readout", ro), ("cz", e2), ("t2", t2), ("model_inf", inf0)):
        cs = []
        for idx in boot_idx(blk.T, B, rng):
            ex = (1 - ng.stats_from_counts(blk.cnt, idx)["c"].mean(1)) - inf0
            cs.append(np.corrcoef(ex, v)[0, 1])
        res[f"corr_{nm}"] = ci(cs)
    return res


def solve_effect(pairs, key, lo, hi, target):
    """Magnitude of one candidate effect that makes the mean model infidelity over `pairs` equal `target`."""
    def f(x):
        return (1 - model_block(pairs, **{key: x})["c"].mean(1)).mean() - target
    flo, fhi = f(lo), f(hi)
    if flo > 0 or fhi < 0:
        return np.nan
    for _ in range(40):
        mid = 0.5 * (lo + hi)
        if f(mid) > 0:
            hi = mid
        else:
            lo = mid
    return 0.5 * (lo + hi)


def fit_two(pairs, target_single, target_uw, iters=4):
    """Global extra symmetric readout flip eps (single-bit part) + extra isotropic 2q error p (both-bit part) so that the
    model's mean excess (q_u + q_w) / 2 and q_uw match the data."""
    base = ng.flip_classes(model_block(pairs)["c"]).mean(0)
    eps, p = 0.0, 0.0
    for _ in range(iters):
        def g(e, pp):
            q = ng.flip_classes(model_block(pairs, ro_add=e, depol_add=pp)["c"]).mean(0) - base
            return np.array([(q[0] + q[1]) / 2 - target_single, q[2] - target_uw])
        g0 = g(eps, p)
        h = 1e-3
        J = np.stack([(g(eps + h, p) - g0) / h, (g(eps, p + h) - g0) / h], 1)
        step = np.linalg.solve(J, -g0)
        eps, p = max(eps + step[0], 0.0), max(p + step[1], 0.0)
    return float(eps), float(p)


# ------------------------------------------------------------------------------------------------ main

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--boot", type=int, default=300)
    ap.add_argument("--out", default=os.path.join(HERE, "..", "results", "noise_gap"))
    ap.add_argument("--replot", action="store_true", help="redraw the figures from the CSVs in --out")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    if args.replot:
        return replot(args.out)
    rng = np.random.default_rng(20261215)
    blocks = load_all()
    full = {chip: [b for b in blocks if b.chip == chip and b.src == "scaling"][-1] for chip in ("kingston", "fez")}

    # ---- per-pair table (every block)
    pair_rows = []
    for b in blocks:
        mod = model_block(b.pairs)
        q = ng.flip_classes(b.st["c"])
        for i, pc in enumerate(b.pairs):
            pair_rows.append(dict(chip=b.chip, run=b.src, block=b.b["label"], time_utc=b.time, n=b.n, A=pc.A.q, B=pc.B.q,
                                  ro_reported=(pc.A.p10 + pc.A.p01 + pc.B.p10 + pc.B.p01) / 4, cz_reported=pc.e2,
                                  cX=b.st["c"][i, 0], cY=b.st["c"][i, 1], cZ=b.st["c"][i, 2],
                                  cX_model=mod["c"][i, 0], cY_model=mod["c"][i, 1], cZ_model=mod["c"][i, 2],
                                  inf_meas=1 - b.st["c"][i].mean(), inf_model=1 - mod["c"][i].mean(),
                                  q_u=q[i, 0], q_w=q[i, 1], q_uw=q[i, 2], shots=int(b.st["shots"][i].sum())))
    write_csv(os.path.join(args.out, "pairs.csv"), pair_rows)

    # ---- 1. is the loss local to pairs? signal vs product of measured per-pair contrasts
    indep = []
    for b in blocks:
        meas, prod = ng.signal_check(b.b, b.st["c"])
        pred = ir.predicted_signal(ir.model(b.pairs, 0.0), b.b["P"], b.b["a"])
        rr = [ci([meas.mean() / prod.mean()] + [meas[i].mean() / prod[i].mean()
                                                for i in rng.integers(0, b.T, (args.boot, b.T))])]
        indep.append(dict(block=b.label, n=b.n, signal_meas=meas.mean(), signal_prod_pairs=prod.mean(),
                          signal_model=pred.mean(), ratio_meas_over_prod=rr[0]["value"], lo95=rr[0]["lo95"],
                          hi95=rr[0]["hi95"]))
    write_csv(os.path.join(args.out, "independence.csv"), indep)

    # ---- 2. simultaneity: same pair, more pairs running at once (nested scaling runs)
    simul, simul_rows = {}, []
    for chip in ("kingston", "fez"):
        sb = [b for b in blocks if b.chip == chip and b.src == "scaling"]
        nmax = max(b.n for b in sb)
        # contrast of pair i at each n, minus that pair's mean over the n it appears in; slope vs log2 n
        X, Y = [], []
        for i in range(nmax):
            pts = [(b.n, b.st["c"][i].mean()) for b in sb if b.n > i]
            if len(pts) < 2:
                continue
            m = np.mean([p[1] for p in pts])
            for nn, c in pts:
                X.append(np.log2(nn))
                Y.append(c - m)
                simul_rows.append(dict(chip=chip, pair=i, n=nn, contrast=c, contrast_minus_pair_mean=c - m))
        X, Y = np.array(X), np.array(Y)
        slope = np.polyfit(X, Y, 1)[0]
        # bootstrap: resample tasks inside each PUB
        bs = []
        for _ in range(args.boot):
            cs = {b.n: ng.stats_from_counts(b.cnt, rng.integers(0, b.T, b.T))["c"].mean(1) for b in sb}
            xx, yy = [], []
            for i in range(nmax):
                pts = [(nn, cs[nn][i]) for nn in cs if nn > i]
                if len(pts) < 2:
                    continue
                m = np.mean([p[1] for p in pts])
                xx += [np.log2(p[0]) for p in pts]
                yy += [p[1] - m for p in pts]
            bs.append(np.polyfit(xx, yy, 1)[0])
        simul[chip] = ci([slope] + bs)
    write_csv(os.path.join(args.out, "simultaneity.csv"), simul_rows)

    # ---- 3. temporal memory and same-shot correlations
    corr_rows = []
    for b in blocks:
        ec = ng.error_correlations(b.b)
        corr_rows.append(dict(block=b.label, n=b.n, p_err=ec["p_err"].mean(),
                              pair_ratio_mean=float(np.nanmean(ec["pair_ratio"])),
                              **{f"lag{L}": v for L, v in ec["lag_ratio"].items()},
                              err_after_ones=ec["err_after_1"], err_after_zeros=ec["err_after_0"]))
    write_csv(os.path.join(args.out, "correlations.csv"), corr_rows)

    # ---- 4. stability over time: pairs measured in several runs
    seen = {}
    for r in pair_rows:
        if r["chip"] != "kingston":
            continue
        seen.setdefault((r["A"], r["B"]), []).append(r)
    drift_rows = []
    for k, v in seen.items():
        if len({x["run"] for x in v}) < 2:
            continue
        for x in v:
            drift_rows.append(dict(A=k[0], B=k[1], run=x["run"], block=x["block"], time_utc=x["time_utc"],
                                   contrast=1 - x["inf_meas"], contrast_model=1 - x["inf_model"]))
    write_csv(os.path.join(args.out, "stability.csv"), drift_rows)

    # ---- 5. fingerprints of the data (all 48 pairs of each chip) and of every candidate effect
    fp = {chip: boot_fingerprint(full[chip], model_block(full[chip].pairs), args.boot, rng) for chip in full}
    cand_rows = []
    for chip, b in full.items():
        mod0 = model_block(b.pairs)
        target = fp[chip]["inf_meas"]["value"]
        d = fp[chip]
        cand_rows.append(dict(chip=chip, candidate="DATA", magnitude="", excess=d["excess"]["value"],
                              dq_u=d["dq_u"]["value"], dq_w=d["dq_w"]["value"], dq_uw=d["dq_uw"]["value"],
                              iso_share=d["iso_share"]["value"], d_asym=d["d_asym"]["value"],
                              d_bias=d["d_bias"]["value"], corr_with_reported=""))
        for name, key, lo, hi, _ in CANDIDATES:
            x = solve_effect(b.pairs, key, lo, hi, target)
            if not np.isfinite(x):
                cand_rows.append(dict(chip=chip, candidate=name, magnitude="cannot reach"))
                continue
            st = model_block(b.pairs, **{key: x})
            f = fingerprint(st, mod0)
            ex = (1 - st["c"].mean(1)) - (1 - mod0["c"].mean(1))
            ref = {"ro_scale": "readout", "e2_scale": "cz"}.get(key)
            cw = ""
            if ref:  # how well the effect's per-pair excess pattern matches the data's
                cw = float(np.corrcoef(ex, (1 - b.st["c"].mean(1)) - (1 - mod0["c"].mean(1)))[0, 1])
            cand_rows.append(dict(chip=chip, candidate=name, magnitude=x, excess=f["excess"], dq_u=f["dq_u"],
                                  dq_w=f["dq_w"], dq_uw=f["dq_uw"], iso_share=f["iso_share"], d_asym=f["d_asym"],
                                  d_bias=f["d_bias"], corr_with_reported=cw))
            print(f"{chip}: {name}: magnitude {x:.4g}", flush=True)
    write_csv(os.path.join(args.out, "candidates.csv"), cand_rows)

    # ---- 6. two-effect fit (extra readout flips + extra isotropic error) and out-of-sample checks
    fits = {}
    for chip, b in full.items():
        d = fp[chip]
        fits[chip] = fit_two(b.pairs, (d["dq_u"]["value"] + d["dq_w"]["value"]) / 2, d["dq_uw"]["value"])
        print(f"{chip}: fitted extra readout flips {fits[chip][0]:.4f}, extra isotropic error {fits[chip][1]:.4f}")
    # bootstrap the fit parameters cheaply (linearised: the map from targets to params is ~linear)
    fit_ci = {}
    for chip, b in full.items():
        mod0 = model_block(b.pairs)
        base = ng.flip_classes(mod0["c"]).mean(0)
        qs = ng.flip_classes(model_block(b.pairs, ro_add=1e-2)["c"]).mean(0) - base
        qd = ng.flip_classes(model_block(b.pairs, depol_add=1e-2)["c"]).mean(0) - base
        J = np.array([[(qs[0] + qs[1]) / 2, (qd[0] + qd[1]) / 2], [qs[2], qd[2]]]) / 1e-2
        ps = []
        for idx in boot_idx(b.T, args.boot, rng):
            q = ng.flip_classes(ng.stats_from_counts(b.cnt, idx)["c"]).mean(0) - base
            ps.append(np.linalg.solve(J, [(q[0] + q[1]) / 2, q[2]]))
        ps = np.array(ps)
        ps[0] = fits[chip]
        fit_ci[chip] = (ci(ps[:, 0]), ci(ps[:, 1]))

    closure = []
    for b in blocks:
        meas = ir.v_values(b.b["P"], b.b["u"], b.b["w"]).mean(1)
        row = dict(block=b.label, chip=b.chip, n=b.n, signal_meas=meas.mean(),
                   signal_meas_se=meas.std() / np.sqrt(b.T),
                   signal_model=ir.predicted_signal(ir.model(b.pairs, 0.0), b.b["P"], b.b["a"]).mean())
        for fchip, (eps, p) in fits.items():
            proto = ng.model_with_effects(b.pairs, 0.0, ro_add=eps, depol_add=p)
            row[f"signal_fit_{fchip}"] = ir.predicted_signal(proto, b.b["P"], b.b["a"]).mean()
        row["rate_meas"] = ng.pair_rate_from_contrasts(b.st["c"]).mean()
        row["rate_model"] = ng.pair_rate_from_contrasts(model_block(b.pairs)["c"]).mean()
        for fchip, (eps, p) in fits.items():
            row[f"rate_fit_{fchip}"] = ng.pair_rate_from_contrasts(model_block(b.pairs, ro_add=eps, depol_add=p)["c"]).mean()
        closure.append(row)
    write_csv(os.path.join(args.out, "closure.csv"), closure)

    # what a short in-situ pair test would buy: best half of the 48 pairs chosen by the model vs by measured contrast
    selection = {}
    for chip, b in full.items():
        rm = ng.pair_rate_from_contrasts(b.st["c"])
        r0 = ng.pair_rate_from_contrasts(model_block(b.pairs)["c"])
        h = len(rm) // 2
        selection[chip] = dict(half=h, by_model=float(rm[np.argsort(-r0)[:h]].mean()),
                               by_measured=float(rm[np.argsort(-rm)[:h]].mean()), all=float(rm.mean()))
    res = dict(selection=selection, fingerprint=fp, simultaneity_slope_per_doubling=simul, fits=fits,
               fit_ci={k: dict(ro_add=v[0], depol_add=v[1]) for k, v in fit_ci.items()})
    ir.save_json(os.path.join(args.out, "summary.json"), res)
    plots(args.out, blocks, full, pair_rows, indep, simul_rows, corr_rows, drift_rows, fp, cand_rows, closure, fits)
    report(args.out, fp, simul, indep, corr_rows, drift_rows, cand_rows, closure, fits, fit_ci, selection)


def read_csv(path):
    def conv(v):
        try:
            return int(v)
        except ValueError:
            try:
                return float(v)
            except ValueError:
                return v
    with open(path) as f:
        return [{k: conv(v) for k, v in r.items()} for r in csv.DictReader(f)]


def replot(out):
    blocks = load_all()
    full = {chip: [b for b in blocks if b.chip == chip and b.src == "scaling"][-1] for chip in ("kingston", "fez")}
    res = json.load(open(os.path.join(out, "summary.json")))
    rd = {k: read_csv(os.path.join(out, f"{k}.csv"))
          for k in ("pairs", "independence", "simultaneity", "correlations", "stability", "candidates", "closure")}
    plots(out, blocks, full, rd["pairs"], rd["independence"], rd["simultaneity"], rd["correlations"], rd["stability"],
          res["fingerprint"], rd["candidates"], rd["closure"], res["fits"])


def write_csv(path, rows):
    keys = []
    for r in rows:
        for k in r:
            if k not in keys:
                keys.append(k)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, keys)
        w.writeheader()
        w.writerows(rows)


# ------------------------------------------------------------------------------------------------ figures

def _style(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color("#bdbdbd")
    ax.tick_params(colors=INK2, labelsize=8)
    ax.grid(color="#ececec", lw=0.8)
    ax.set_axisbelow(True)
    ax.xaxis.label.set_color(INK)
    ax.yaxis.label.set_color(INK)


def plots(out, blocks, full, pair_rows, indep, simul_rows, corr_rows, drift_rows, fp, cand_rows, closure, fits):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    col = {"kingston": BLUE, "fez": ORANGE}

    # Figure 1: what the extra error looks like
    fig, axs = plt.subplots(1, 3, figsize=(14, 4.4))
    ax = axs[0]
    for chip, b in full.items():
        x = [r["inf_model"] for r in pair_rows if r["chip"] == chip and r["block"] == b.b["label"] and r["run"] == "scaling"]
        y = [r["inf_meas"] for r in pair_rows if r["chip"] == chip and r["block"] == b.b["label"] and r["run"] == "scaling"]
        ax.scatter(x, y, s=22, color=col[chip], edgecolor="white", lw=0.8, label=f"ibm_{chip}, 48 pairs", zorder=3)
    lim = [0, 0.16]
    ax.plot(lim, lim, color=GRAY, lw=1.2, ls="--", label="measured = model")
    ax.plot(lim, [2 * v for v in lim], color=GRAY, lw=1, ls=":", label="measured = 2 x model")
    ax.set_xlim(0, 0.075)
    ax.set_ylim(0, 0.17)
    ax.set_xlabel("pair infidelity 1 - c, model (live calibration)")
    ax.set_ylabel("pair infidelity 1 - c, measured")
    ax.set_title("A: extra error is additive, not a multiple of the reported one", fontsize=9, color=INK, loc="left")
    ax.legend(fontsize=8, frameon=False)
    _style(ax)

    ax = axs[1]
    labels = ["u only\nA readout,\nZ errors", "w only\nB readout,\nX errors", "both bits\nY or 2q,\nisotropic"]
    xs = np.arange(3)
    for k, chip in enumerate(("kingston", "fez")):
        d = fp[chip]
        vals = [d[q]["value"] for q in ("dq_u", "dq_w", "dq_uw")]
        lo = [d[q]["value"] - d[q]["lo95"] for q in ("dq_u", "dq_w", "dq_uw")]
        hi = [d[q]["hi95"] - d[q]["value"] for q in ("dq_u", "dq_w", "dq_uw")]
        ax.bar(xs + (k - 0.5) * 0.36, vals, 0.34, color=col[chip], label=f"ibm_{chip}", zorder=3)
        ax.errorbar(xs + (k - 0.5) * 0.36, vals, yerr=[lo, hi], fmt="none", ecolor=INK, lw=1, capsize=2, zorder=4)
    ax.set_xticks(xs, labels, fontsize=8)
    ax.set_ylabel("extra flip probability per pair (meas - model)")
    ax.set_title("B: extra flips by class (95% CI); isotropic error\n    gives equal bars, readout gives no 'both'",
                 fontsize=9, color=INK, loc="left")
    ax.legend(fontsize=8, frameon=False)
    _style(ax)

    ax = axs[2]
    for chip in ("kingston", "fez"):
        rows = [r for r in indep if r["block"].startswith(chip) and " scaling " in r["block"]]
        ns = [r["n"] for r in rows]
        ax.plot(ns, [r["signal_meas"] for r in rows], "o", color=col[chip], ms=6, label=f"ibm_{chip}, measured", zorder=3)
        ax.plot(ns, [r["signal_prod_pairs"] for r in rows], "-", color=col[chip], lw=2,
                label="product of pair contrasts", zorder=2)
        ax.plot(ns, [r["signal_model"] for r in rows], ":", color=col[chip], lw=1.5, label="calibrated model")
    ax.set_yscale("log")
    ax.set_xlabel("n (pairs running at once)")
    ax.set_ylabel("signal E[v_P]")
    ax.set_title("C: the signal is the product of independent pair\n    contrasts (no collective / correlated loss)",
                 fontsize=9, color=INK, loc="left")
    ax.legend(fontsize=7, frameon=False)
    _style(ax)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "gap_fingerprint.png"), dpi=150)
    plt.close(fig)

    # Figure 2: tests that rule effects out
    fig, axs = plt.subplots(1, 3, figsize=(14, 4.2))
    ax = axs[0]
    for chip in ("kingston", "fez"):
        rows = [r for r in simul_rows if r["chip"] == chip]
        ns = sorted({r["n"] for r in rows})
        for i in range(4):
            pts = [(r["n"], r["contrast"]) for r in rows if r["pair"] == i]
            ax.plot([p[0] for p in pts], [p[1] for p in pts], "-o", color=col[chip], lw=1, ms=3, alpha=0.8)
    ax.set_xscale("log", base=2)
    ax.set_xlabel("pairs running and read out at once (n)")
    ax.set_ylabel("contrast of one fixed pair (mean of X, Y, Z)")
    ax.set_title("D: first 4 pairs of each chip: flat from 4 to 96\n    measured qubits (no simultaneity crosstalk)",
                 fontsize=9, color=INK, loc="left")
    _style(ax)

    ax = axs[1]
    lags = [1, 2, 4, 8, 16, 32]
    for chip in ("kingston", "fez"):
        rows = [r for r in corr_rows if r["block"].startswith(chip)]
        arr = np.array([[r.get(f"lag{L}", np.nan) for L in lags] for r in rows])
        ax.plot(lags, np.nanmean(arr, 0), "-o", color=col[chip], lw=2, ms=5, label=f"ibm_{chip} (mean over runs)")
        se = np.nanstd(arr, 0) / np.sqrt(np.sum(np.isfinite(arr), 0))
        ax.fill_between(lags, np.nanmean(arr, 0) - 2 * se, np.nanmean(arr, 0) + 2 * se, color=col[chip], alpha=0.15, lw=0)
    ax.axhline(1, color=GRAY, ls="--", lw=1)
    ax.set_xscale("log", base=2)
    ax.set_ylim(0.6, 1.6)
    ax.set_xlabel("shots apart (same pair, same task)")
    ax.set_ylabel("P(error, error) / baseline")
    ax.set_title("E: no memory beyond the next shot (band: 2 SE over\n    runs; no persistent leakage or reset failure)",
                 fontsize=9, color=INK, loc="left")
    ax.legend(fontsize=8, frameon=False)
    _style(ax)

    ax = axs[2]
    tmap = {"12:15": 0, "12:20": 5, "13:02": 47, "13:40": 85, "13:43": 88, "14:15": 120}
    keys = sorted({(r["A"], r["B"]) for r in drift_rows})
    for (A, B) in keys:
        pts = sorted({(tmap[r["time_utc"]], r["contrast"]) for r in drift_rows if (r["A"], r["B"]) == (A, B)})
        bad = (A, B) == (94, 95)
        ax.plot([p[0] for p in pts], [np.mean([q[1] for q in pts if q[0] == p[0]]) for p in pts], "-o",
                color=ORANGE if bad else BLUE, lw=1.2 if bad else 0.8, ms=3, alpha=1 if bad else 0.6)
    ax.text(8, 0.755, "q94-q95: TLS episode,\nrecovers within ~1 h", color=INK2, fontsize=8)
    ax.set_xlabel("minutes after 12:15 UTC, 2026-12-13 (ibm_kingston)")
    ax.set_ylabel("pair contrast (mean of X, Y, Z)")
    ax.set_title("F: each pair keeps its own level for 2 h; the\n    reported calibration is the same all day",
                 fontsize=9, color=INK, loc="left")
    _style(ax)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "gap_ruled_out.png"), dpi=150)
    plt.close(fig)

    # Figure 3: closure
    fig, axs = plt.subplots(1, 2, figsize=(11, 4.2))
    for ax, chip in zip(axs, ("kingston", "fez")):
        rows = [r for r in closure if r["chip"] == chip and " scaling " in r["block"]]
        ns = [r["n"] for r in rows]
        other = "fez" if chip == "kingston" else "kingston"
        ax.errorbar(ns, [r["signal_meas"] for r in rows], yerr=[2 * r["signal_meas_se"] for r in rows], fmt="o",
                    color=INK, ms=5, label="measured (95% CI)", zorder=4)
        ax.plot(ns, [r["signal_model"] for r in rows], ":", color=GRAY, lw=2, label="calibrated model")
        ax.plot(ns, [r[f"signal_fit_{chip}"] for r in rows], "-", color=col[chip], lw=2,
                label=f"model + 2 extra errors fitted on {chip}")
        ax.plot(ns, [r[f"signal_fit_{other}"] for r in rows], "--", color=col[other], lw=1.5,
                label=f"model + 2 extra errors fitted on {other}")
        ax.set_yscale("log")
        ax.set_xlabel("n (pairs)")
        ax.set_ylabel("signal E[v_P]")
        ax.set_title(f"ibm_{chip}: closing the gap", fontsize=9, color=INK, loc="left")
        ax.legend(fontsize=7, frameon=False)
        _style(ax)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "gap_closure.png"), dpi=150)
    plt.close(fig)


# ------------------------------------------------------------------------------------------------ report

def report(out, fp, simul, indep, corr_rows, drift_rows, cand_rows, closure, fits, fit_ci, selection):
    L = ["# The ~2x extra per-pair loss on IBM hardware: what it is (generated by experiments/noise_gap.py)", ""]
    for chip, s in selection.items():
        L.append(f"- {chip}: mean measured per-qubit rate of the best {s['half']} of 48 pairs chosen by the calibrated model "
                 f"{s['by_model']:.3f}, chosen by measured contrast {s['by_measured']:.3f} (all 48: {s['all']:.3f})")
    L.append("")
    for chip in ("kingston", "fez"):
        d = fp[chip]
        L += [f"## ibm_{chip}, all 48 pairs of the n = 48 scaling run (95% bootstrap CI over tasks)", "",
              f"- pair infidelity 1 - c: measured {fmt(d['inf_meas'])}, model {d['inf_model']['value']:.4f}; "
              f"ratio {fmt(d['ratio'], 2)}",
              f"- excess per pair: mean {fmt(d['excess'])}, median {d['excess_median']['value']:.4f}",
              f"- per-qubit rate: measured {fmt(d['rate_meas'], 3)}, model {d['rate_model']['value']:.3f} "
              f"(ratio {fmt(d['rate_ratio'], 2)})",
              f"- extra flips: u only {fmt(d['dq_u'])}, w only {fmt(d['dq_w'])}, both {fmt(d['dq_uw'])}; "
              f"isotropic share {fmt(d['iso_share'], 2)}",
              f"- extra Z-basis asymmetry err0 - err1: {fmt(d['d_asym'])}; extra free-bit bias {fmt(d['d_bias'])}",
              f"- corr(excess, reported readout) {fmt(d['corr_readout'], 2)}; corr(excess, reported CZ) "
              f"{fmt(d['corr_cz'], 2)}; corr(excess, model infidelity) {fmt(d['corr_model_inf'], 2)}",
              f"- simultaneity: change of a fixed pair's contrast per doubling of n: "
              f"{fmt(simul[chip])}",
              f"- two-effect fit: extra symmetric readout flips {fmt(fit_ci[chip][0])}, extra isotropic 2q error "
              f"{fmt(fit_ci[chip][1])}", ""]
    L += ["## Candidate effects (each alone, sized to the measured mean infidelity of the 48 pairs)", "",
          "| chip | candidate | magnitude | extra u / w / both | isotropic share | d(err0-err1) | d(bias) | corr with data excess |",
          "|---|---|---|---|---|---|---|---|"]
    for r in cand_rows:
        if r.get("magnitude") == "cannot reach":
            L.append(f"| {r['chip']} | {r['candidate']} | cannot reach | | | | | |")
            continue
        mag = "" if r["candidate"] == "DATA" else f"{r['magnitude']:.4g}"
        cw = "" if r["corr_with_reported"] == "" else f"{r['corr_with_reported']:.2f}"
        L.append(f"| {r['chip']} | {r['candidate']} | {mag} | {r['dq_u']:.4f} / {r['dq_w']:.4f} / {r['dq_uw']:.4f} | "
                 f"{r['iso_share']:.2f} | {r['d_asym']:+.4f} | {r['d_bias']:+.4f} | {cw} |")
    L += ["", "## Independence (signal / product of measured pair contrasts)", "",
          "| block | n | measured | product of pairs | model | ratio (95% CI) |", "|---|---|---|---|---|---|"]
    for r in indep:
        L.append(f"| {r['block']} | {r['n']} | {r['signal_meas']:.4f} | {r['signal_prod_pairs']:.4f} | "
                 f"{r['signal_model']:.4f} | {r['ratio_meas_over_prod']:.3f} [{r['lo95']:.3f}, {r['hi95']:.3f}] |")
    L += ["", "## Memory and same-shot correlations", "",
          "| block | p_err | pair ratio | lag 1 | lag 2 | lag 4 | err after ones / zeros |", "|---|---|---|---|---|---|---|"]
    for r in corr_rows:
        L.append(f"| {r['block']} | {r['p_err']:.4f} | {r['pair_ratio_mean']:.3f} | {r.get('lag1', np.nan):.2f} | "
                 f"{r.get('lag2', np.nan):.2f} | {r.get('lag4', np.nan):.2f} | {r['err_after_ones']:.4f} / "
                 f"{r['err_after_zeros']:.4f} |")
    L += ["", "## Closure (signal; fitted = model + extra readout flips + extra isotropic error)", "",
          "| block | n | measured | model | fit kingston | fit fez | rate meas / model / fit (own chip) |",
          "|---|---|---|---|---|---|---|"]
    for r in closure:
        L.append(f"| {r['block']} | {r['n']} | {r['signal_meas']:.4f} ± {2 * r['signal_meas_se']:.4f} | "
                 f"{r['signal_model']:.4f} | {r['signal_fit_kingston']:.4f} | {r['signal_fit_fez']:.4f} | "
                 f"{r['rate_meas']:.3f} / {r['rate_model']:.3f} / {r['rate_fit_' + r['chip']]:.3f} |")
    open(os.path.join(out, "summary.md"), "w").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
