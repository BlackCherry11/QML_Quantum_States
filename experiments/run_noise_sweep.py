"""Memory-noise sweep: two-copy Bell learner with a relaxation channel on the stored copy, against single-copy learners.

Usage: python experiments/run_noise_sweep.py [--out results/noise] [--seeds 5] [--nmin 2] [--nmax 10]
Writes sweep_noise.csv with columns mode,gamma,n,seed,copies,acc_learned,acc_fixed.
Single-copy learners measure each copy at once, so they get no memory noise (mode clifford_shadow / pauli_shadow, gamma = 0).
"""
import argparse
import csv
import os
import sys
from multiprocessing import Pool

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from qmem.noise import amplitude_damping, thermal_relaxation  # noqa: E402
from qmem.protocols import NoisyBellTwoCopy  # noqa: E402
from qmem.sweep import bracketed_curve  # noqa: E402

# mode -> (noisy copies, T2/T1, twirled)
MODES = {
    "ad_stored": ("stored", 2.0, False),
    "ad_stored_twirled": ("stored", 2.0, True),
    "ad_both": ("both", 2.0, False),
    "ad_both_twirled": ("both", 2.0, True),
    "relax_t2_eq_t1_stored": ("stored", 1.0, False),
}
BASELINES = ["clifford_shadow", "pauli_shadow"]
T_TRAIN, T_TEST = 2000, 3000


def make_protocol(mode, gamma):
    noisy, r, tw = MODES[mode]
    ch = amplitude_damping(gamma) if r == 2.0 else thermal_relaxation(gamma, r)
    return NoisyBellTwoCopy(ch.twirled() if tw else ch, noisy, name=mode)


def task(args):
    mode, gamma, n, seed = args
    key = list(MODES) + BASELINES
    rng = np.random.default_rng(np.random.SeedSequence([seed, n, key.index(mode), int(round(gamma * 1000))]))
    if mode in BASELINES:
        rows = bracketed_curve(mode, n, rng, t_train=T_TRAIN, t_test=T_TEST, max_copies_exp=8)
    else:
        rows = bracketed_curve(make_protocol(mode, gamma), n, rng, t_train=T_TRAIN, t_test=T_TEST, max_copies_exp=15)
    return [(mode, gamma, n, seed, M, al, af) for M, al, af in rows]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/noise")
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--nmin", type=int, default=2)
    ap.add_argument("--nmax", type=int, default=10)
    ap.add_argument("--procs", type=int, default=4)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    gammas = np.round(np.arange(0, 0.701, 0.025), 3)
    ns = range(args.nmin, args.nmax + 1)
    jobs = [(m, 0.0, n, s) for m in BASELINES for n in ns for s in range(args.seeds)]
    jobs += [(m, float(g), n, s) for m in MODES for g in gammas for n in ns for s in range(args.seeds)]
    with Pool(args.procs) as pool, open(os.path.join(args.out, "sweep_noise.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["mode", "gamma", "n", "seed", "copies", "acc_learned", "acc_fixed"])
        for i, rows in enumerate(pool.imap_unordered(task, jobs, chunksize=4)):
            w.writerows(rows)
            f.flush()
            if i % 200 == 0:
                print(f"{i}/{len(jobs)}", rows[0][:4], flush=True)


if __name__ == "__main__":
    main()
