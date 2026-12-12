"""Sweep: accuracy versus number of copies for each protocol and qubit count, several seeds.

Usage: python experiments/run_sweep.py [--out results] [--seeds 3] [--nmin 2] [--nmax 10]
Writes results/sweep.csv with columns protocol,n,seed,copies,acc_learned,acc_fixed.
"""
import argparse
import csv
import os
import sys
from multiprocessing import Pool

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from qmem.sweep import accuracy_curve  # noqa: E402

PROTOCOLS = ["bell_two_copy", "clifford_shadow", "pauli_shadow"]


def task(args):
    protocol, n, seed = args
    rng = np.random.default_rng(np.random.SeedSequence([seed, n, PROTOCOLS.index(protocol)]))
    rows = accuracy_curve(protocol, n, rng)
    return [(protocol, n, seed, M, al, af) for M, al, af in rows]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results")
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--nmin", type=int, default=2)
    ap.add_argument("--nmax", type=int, default=10)
    ap.add_argument("--procs", type=int, default=4)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    jobs = [(p, n, s) for n in range(args.nmin, args.nmax + 1) for s in range(args.seeds) for p in PROTOCOLS]
    with Pool(args.procs) as pool, open(os.path.join(args.out, "sweep.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["protocol", "n", "seed", "copies", "acc_learned", "acc_fixed"])
        for rows in pool.imap_unordered(task, jobs):
            w.writerows(rows)
            f.flush()
            print(rows[0][:3], "copies up to", rows[-1][3], "final acc", rows[-1][4], flush=True)


if __name__ == "__main__":
    main()
