"""Compare the ibm_kingston runs of 2026-12-13 and 2026-12-26: does the extra per-pair loss persist, and is it
initialisation error or gate error?

1. Fingerprint of the extra loss (see experiments/noise_gap.py) in the n = 48 block of each day's scaling run.
2. Same couplers on both days (the B/A roles may differ): correlation of their excess infidelity.
3. The heralded readout calibration gives the starting |1> population p of each qubit, so 2 (p_A + p_B) is the
   infidelity that initialisation can explain; the scaling run gives the measured excess of the very same pairs.
   The same is done for the readout error above IBM's reported value, on all 96 qubits.

Intervals: 95%, bootstrap over tasks (1, 2) and Poisson resampling of the herald counts (3).
Usage: python experiments/compare_days.py [--boot 300]
"""
import argparse
import csv
import json
import os
import sys

import numpy as np
from scipy.stats import spearmanr

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))
sys.path.insert(0, HERE)
from qmem import noise_gap as ng  # noqa: E402
from noise_gap import RUNS, Block, boot_fingerprint, ci, fmt, model_block  # noqa: E402

NEW = os.path.join(RUNS, "kingston_20261226")
DAYS = [("13 Dec", os.path.join(RUNS, "kingston_20261213", "scaling")), ("26 Dec", os.path.join(NEW, "scaling"))]


def excess(blk, mod, idx=None):
    return (1 - ng.stats_from_counts(blk.cnt, idx)["c"].mean(1)) - (1 - mod["c"].mean(1))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--boot", type=int, default=300)
    ap.add_argument("--out", default=os.path.join(NEW, "compare_days"))
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    rng = np.random.default_rng(1226)
    L = ["# ibm_kingston, 13 Dec vs 26 Dec 2026", ""]
    blocks, mods, fps = {}, {}, {}
    for day, d in DAYS:
        b = Block("scaling", "kingston", day, ng.load_blocks(d)[-1])
        blocks[day], mods[day] = b, model_block(b.pairs)
        fps[day] = boot_fingerprint(b, mods[day], args.boot, rng)
    names = dict(inf_meas="pair infidelity, measured", inf_model="pair infidelity, model", ratio="ratio",
                 rate_meas="per-qubit rate, measured", rate_model="per-qubit rate, model",
                 excess="extra error per pair, mean", excess_median="extra error per pair, median",
                 dq_u="extra flips, u only", dq_w="extra flips, w only", dq_uw="extra flips, both",
                 iso_share="isotropic share of the extra", corr_readout="correlation with reported readout error",
                 corr_cz="correlation with reported CZ error")
    L += ["n = 48 block of the scaling run, all 48 pairs:", "", "| | 13 Dec | 26 Dec |", "|---|---|---|"]
    L += [f"| {t} | {fmt(fps['13 Dec'][k])} | {fmt(fps['26 Dec'][k])} |" for k, t in names.items()]

    # same couplers
    pos = {day: {frozenset((p.A.q, p.B.q)): i for i, p in enumerate(b.pairs)} for day, b in blocks.items()}
    common = [k for k in pos["26 Dec"] if k in pos["13 Dec"]]
    i0, i1 = [pos["13 Dec"][k] for k in common], [pos["26 Dec"][k] for k in common]

    def both(boot):
        r = [rng.integers(0, blocks[d].T, blocks[d].T) if boot else None for d in ("13 Dec", "26 Dec")]
        return excess(blocks["13 Dec"], mods["13 Dec"], r[0])[i0], excess(blocks["26 Dec"], mods["26 Dec"], r[1])[i1]
    e0, e1 = both(False)
    cors = [np.corrcoef(e0, e1)[0, 1]] + [np.corrcoef(*both(True))[0, 1] for _ in range(args.boot)]
    L += ["", f"{len(common)} couplers appear on both days. Mean excess {e0.mean():.4f} (13 Dec) and {e1.mean():.4f} "
              f"(26 Dec); correlation of the per-pair excess between days {fmt(ci(cors), 2)}."]
    rows = [dict(pair="-".join(map(str, sorted(k))), excess_13dec=x, excess_26dec=y) for k, x, y in zip(common, e0, e1)]
    write(os.path.join(args.out, "common_pairs.csv"), rows)

    # out of sample: choose half of the common couplers by 13 Dec contrast, or by the 26 Dec calibration; score on 26 Dec
    m = len(common) // 2
    by_data = np.argsort(1 - blocks["13 Dec"].st["c"].mean(1)[i0])[:m]
    by_model = np.argsort(1 - mods["26 Dec"]["c"].mean(1)[i1])[:m]

    def rates(idx):
        r = ng.pair_rate_from_contrasts(ng.stats_from_counts(blocks["26 Dec"].cnt, idx)["c"])[i1]
        return r[by_data].mean(), r[by_model].mean(), r.mean(), r[by_data].mean() - r[by_model].mean()
    rb = np.array([rates(None)] + [rates(rng.integers(0, blocks["26 Dec"].T, blocks["26 Dec"].T)) for _ in range(args.boot)])
    L += [f"Rank correlation (Spearman): {spearmanr(e0, e1)[0]:.2f}.", "",
          f"Choosing {m} of these {len(common)} couplers, rate measured on 26 Dec: {fmt(ci(rb[:, 0]))} when chosen by the "
          f"13 Dec contrasts, {fmt(ci(rb[:, 1]))} when chosen by the 26 Dec calibration, {fmt(ci(rb[:, 2]))} for all. "
          f"Difference {fmt(ci(rb[:, 3]))} (couplers fixed, tasks resampled)."]
    rows = [dict(day=day, A=p.A.q, B=p.B.q, infidelity=1 - blocks[day].st["c"][i].mean(), excess=excess(blocks[day], mods[day])[i])
            for day in blocks for i, p in enumerate(blocks[day].pairs)]
    write(os.path.join(args.out, "all_pairs.csv"), rows)

    # initialisation error of the heralded pairs vs their measured excess
    ro = list(csv.DictReader(open(os.path.join(NEW, "readout", "readout_cal.csv"))))
    H = {int(r["qubit"]): r for r in ro if r["setting"] == "herald"}
    cfg = json.load(open(os.path.join(NEW, "readout", "config.json")))
    k_h = [i for i, it in enumerate(cfg["items"]) if it["setting"] == "herald"][0]
    shots = len(np.load(os.path.join(NEW, "readout", "preps.npz"))[f"p{k_h}"])
    b, mod = blocks["26 Dec"], mods["26 Dec"]
    sel = [i for i, p in enumerate(b.pairs) if p.A.q in H and p.B.q in H]
    L += ["", f"Heralded pairs that are also in the scaling run: {len(sel)} of {cfg['n_group']}.", ""]
    if sel:
        def init_loss(boot):  # 2 (p_A + p_B), p = P(first read 1) - p(1|0) after a 0 herald
            out = []
            for i in sel:
                s = 0.0
                for q in (b.pairs[i].A.q, b.pairs[i].B.q):
                    r = H[q]
                    f, p10, m = float(r["p_first1"]), float(r["p10"]), float(r["p10_shots"])
                    if boot:
                        f, p10 = rng.poisson(f * shots) / shots, rng.poisson(p10 * m) / m
                    s += 2 * (f - p10)
                out.append(s)
            return np.array(out)
        ex = excess(b, mod)[sel]
        il = init_loss(False)
        L += ["| pair | extra infidelity, measured | explained by initialisation, 2 (p_A + p_B) |", "|---|---|---|"]
        rows = []
        for j, i in enumerate(sel):
            p = b.pairs[i]
            L.append(f"| {p.A.q}-{p.B.q} | {ex[j]:.4f} | {il[j]:+.4f} |")
            rows.append(dict(pair=f"{p.A.q}-{p.B.q}", excess=ex[j], init_explains=il[j]))
        write(os.path.join(args.out, "herald_pairs.csv"), rows)
        cm = ci([ex.mean()] + [excess(b, mod, rng.integers(0, b.T, b.T))[sel].mean() for _ in range(args.boot)])
        ci_ = ci([il.mean()] + [init_loss(True).mean() for _ in range(args.boot)])
        L += ["", f"Mean over these pairs: measured {fmt(cm)}, explained by initialisation {fmt(ci_)}."]

    # readout error above the reported value (all 96 qubits read together), as contrast lost by each pair: flips q_A, q_B
    # cost c_X 2 q_A, c_Z 2 q_B and c_Y 2 (q_A + q_B), so 4/3 (q_A + q_B) on average
    dro = {int(r["qubit"]): (float(r["p10"]) + float(r["p01"]) - float(r["reported_p10"]) - float(r["reported_p01"])) / 2
           for r in ro if r["setting"] == "all"}
    sel = [i for i, p in enumerate(b.pairs) if p.A.q in dro and p.B.q in dro]
    ex = excess(b, mod)[sel]
    rl = np.array([4 / 3 * (dro[b.pairs[i].A.q] + dro[b.pairs[i].B.q]) for i in sel])
    L += ["", f"Readout above the reported values, all {len(dro)} qubits read together ({len(sel)} pairs): costs "
              f"{rl.mean():.4f} per pair on average (median {np.median(rl):.4f}) of the measured excess {ex.mean():.4f} "
              f"(median {np.median(ex):.4f}); correlation across pairs {np.corrcoef(ex, rl)[0, 1]:.2f}. Largest:", "",
          "| pair | extra infidelity, measured | explained by readout |", "|---|---|---|"]
    L += [f"| {b.pairs[sel[j]].A.q}-{b.pairs[sel[j]].B.q} | {ex[j]:.4f} | {rl[j]:.4f} |" for j in np.argsort(-rl)[:5]]
    open(os.path.join(args.out, "summary.md"), "w").write("\n".join(L) + "\n")
    print("\n".join(L))


def write(path, rows):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, list(rows[0]))
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()
