"""Learning sweep for encoded stored copies: copies needed vs n and gamma for every scheme, plus single-copy baselines.

Usage: python experiments/run_encoder_sweep.py [--seeds 3] [--step 0.05] [--gmax 0.85] [--procs 4]
Needs results/encoder/trained_main.npz from experiments/train_encoders.py.
Writes results/encoder/sweep_encoder.csv: scheme,gamma,n,seed,copies,acc_learned,acc_plain,acc_weighted.
Single-copy learners (no memory, no noise) are written with gamma = 0 and acc_plain = acc_weighted = hand estimator.
"""
import argparse
import csv
import os
import sys
from multiprocessing import Pool

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from qmem.encoding import bare, code_422, dual_rail, repetition, trained_instrument  # noqa: E402
from qmem.encoder_sweep import bracketed_curve  # noqa: E402
from qmem.protocols import FlaggedBellTwoCopy  # noqa: E402
from qmem import sweep as base_sweep  # noqa: E402

FIXED = {"none": bare, "dual_rail": dual_rail, "repetition": repetition, "code_422": code_422}
TRAINED = {"trained_k1m0": (1, 0), "trained_k2m0": (2, 0), "trained_k2m1": (2, 1), "trained_k2m2": (2, 2)}
BASELINES = ["clifford_shadow", "pauli_shadow"]
PARAMS = None


def instrument(scheme, gamma):
    if scheme in FIXED:
        return FIXED[scheme](gamma)
    k, m = TRAINED[scheme]
    th = PARAMS[f"k{k}m{m}_g{gamma:.4f}"]
    return trained_instrument(th, gamma, m, k)


def init(path):
    global PARAMS
    PARAMS = dict(np.load(path))


def task(args):
    scheme, gamma, n, seed = args
    keys = list(FIXED) + list(TRAINED) + BASELINES
    rng = np.random.default_rng(np.random.SeedSequence([seed, n, keys.index(scheme), int(round(gamma * 1000)), 77]))
    if scheme in BASELINES:
        rows = base_sweep.bracketed_curve(scheme, n, rng, t_train=2000, t_test=3000, max_copies_exp=8)
        return [(scheme, 0.0, n, seed, M, al, af, af) for M, al, af in rows]
    proto = FlaggedBellTwoCopy(instrument(scheme, gamma), name=scheme)
    rows = bracketed_curve(proto, n, rng, max_copies_exp=7)  # 128 x 2^n copies: far past the single-copy learners
    return [(scheme, gamma, n, seed, *r) for r in rows]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/encoder")
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--step", type=float, default=0.05)
    ap.add_argument("--gmax", type=float, default=0.85)
    ap.add_argument("--procs", type=int, default=4)
    ap.add_argument("--schemes", nargs="+", default=list(FIXED) + list(TRAINED))
    ap.add_argument("--tag", default="")
    ap.add_argument("--no-baselines", action="store_true")
    args = ap.parse_args()
    gammas = np.round(np.arange(0, args.gmax + 1e-9, args.step), 4)
    ns = [2, 4, 6, 8, 10]
    jobs = [] if args.no_baselines else [(b, 0.0, n, s) for b in BASELINES for n in ns for s in range(args.seeds)]
    jobs += [(sc, float(g), n, s) for n in ns[::-1] for sc in args.schemes for g in gammas for s in range(args.seeds)
             if n % (2 if sc in ("code_422",) or TRAINED.get(sc, (1,))[0] == 2 else 1) == 0]
    with Pool(args.procs, initializer=init, initargs=(os.path.join(args.out, "trained_main.npz"),)) as pool, \
            open(os.path.join(args.out, f"sweep_encoder{args.tag}.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["scheme", "gamma", "n", "seed", "copies", "acc_learned", "acc_plain", "acc_weighted"])
        for i, rows in enumerate(pool.imap_unordered(task, jobs, chunksize=2)):
            w.writerows(rows)
            f.flush()
            if i % 100 == 0:
                print(f"{i}/{len(jobs)}", rows[0][:4], flush=True)


if __name__ == "__main__":
    main()
