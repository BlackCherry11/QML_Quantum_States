"""Analytic per-qubit rates of the two-copy learner under device noise (no sampling; seconds to run).

r = (1/k) mean_Q log2 mu_Q (see qmem.hardware.HardwareBellTwoCopy.rate). Copies needed by the two-copy learner grow
like 2^(-r n), the best single-copy learner needs ~2^n, so the advantage grows with n iff r > -1.
Writes results/hardware/rates_*.csv.
"""
import csv
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from qmem.hardware import DEVICES, HardwareBellTwoCopy, encoded_tables, rate_unencoded  # noqa: E402

OUT = "results/hardware"


def rate(dev, t=0.0, scheme="none"):
    if scheme == "one_hot":
        return HardwareBellTwoCopy(encoded_tables(dev, t)).rate()
    return rate_unencoded(dev, t)


def solve(f, lo, hi, target=-1.0, it=40):
    """Bisection for f(x) = target with f decreasing in x on [lo, hi] (geometric). nan if not bracketed."""
    flo, fhi = f(lo), f(hi)
    if not (flo >= target >= fhi):
        return float("nan")
    for _ in range(it):
        mid = np.sqrt(lo * hi)
        if f(mid) >= target:
            lo = mid
        else:
            hi = mid
    return float(np.sqrt(lo * hi))


def write(name, header, rows):
    with open(os.path.join(OUT, name), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(header)
        w.writerows(rows)


def main():
    os.makedirs(OUT, exist_ok=True)
    lams = np.exp(np.linspace(np.log(0.25), np.log(64), 41))
    rows, thr = [], []
    for name, dev in DEVICES.items():
        for lam in lams:
            rows.append((name, f"{lam:.4g}", f"{rate(dev.scaled(lam)):.5f}"))
        lam_star = solve(lambda x: rate(dev.scaled(x)), 0.5, 200)
        t_star = solve(lambda t: rate(dev, t * 1e-6), 1e-3, 5000)
        t_star_oh = solve(lambda t: rate(dev, t * 1e-6, "one_hot"), 1e-3, 5000)
        be = solve(lambda t: rate(dev, t * 1e-6) - rate(dev, t * 1e-6, "one_hot"), 1e-2, 3000, target=0.0)
        thr.append((name, dev.two_qubit_gate, f"{rate(dev):.4f}", f"{lam_star:.3g}",
                    f"{dev.e2 * lam_star:.3g}", f"{(dev.p10 + dev.p01) / 2 * lam_star:.3g}",
                    f"{t_star:.4g}", f"{t_star_oh:.4g}", f"{be:.4g}" if np.isfinite(be) else "never",
                    f"{rate(dev, 0, 'one_hot'):.4f}"))
        print(thr[-1], flush=True)
    write("rates_vs_scale.csv", ["device", "lam", "rate"], rows)
    write("thresholds.csv", ["device", "gate", "rate_today", "lam_star", "e2_at_threshold", "readout_at_threshold",
                             "t_mem_star_us_none", "t_mem_star_us_one_hot", "encoder_breakeven_t_mem_us",
                             "rate_one_hot_t0"], thr)

    # memory time: none vs one-hot, real T2 and the pure-T1 limit (T2 = 2 T1), and at lam = 0.5 (2x better device)
    ts = [0, 5, 10, 20, 30, 45, 60, 80, 100, 130, 160, 200, 250, 300, 400]
    rows = []
    for name in ("ibm_pittsburgh", "ibm_boston", "ibm_brisbane"):
        base = DEVICES[name]
        variants = {"real": base, "T2=2T1": base.with_(T2=2 * base.T1), "lam0.5": base.scaled(0.5),
                    "gates_x0.25": base.with_(e1=base.e1 / 4, e2=base.e2 / 4)}
        for vname, dev in variants.items():
            for t in ts:
                rows.append((name, vname, t, f"{rate(dev, t * 1e-6):.5f}", f"{rate(dev, t * 1e-6, 'one_hot'):.5f}"))
        print(name, "memory done", flush=True)
    write("rates_vs_tmem.csv", ["device", "variant", "t_mem_us", "rate_none", "rate_one_hot"], rows)

    # error budget at today's figures: switch on one error source at a time
    rows = []
    for name in ("ibm_pittsburgh", "ibm_boston", "ibm_fez", "ibm_brisbane"):
        dev = DEVICES[name]
        off = dict(e1=0.0, e2=0.0, p10=0.0, p01=0.0, T1=1e3, T2=1e3)
        parts = {"all": {}, "2q gate only": dict(e2=dev.e2), "1q gates only": dict(e1=dev.e1),
                 "readout only": dict(p10=dev.p10, p01=dev.p01), "T1/T2 during circuit only": dict(T1=dev.T1, T2=dev.T2)}
        for label, on in parts.items():
            d = dev if label == "all" else dev.with_(**{**off, **on})
            rows.append((name, label, f"{rate(d):.5f}"))
    write("error_budget.csv", ["device", "source", "rate"], rows)


if __name__ == "__main__":
    main()
