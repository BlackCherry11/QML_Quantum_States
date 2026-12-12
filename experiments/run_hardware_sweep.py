"""Learning sweep for the two-copy Bell learner under IBM device noise (qmem.hardware).

Usage: python experiments/run_hardware_sweep.py [--seeds 3] [--procs 4] [--parts devices scale readout memory baseline]
Writes results/hardware/sweep_hardware.csv with one row per accuracy-curve point:
    part,device,lam,t_mem_us,readout,scheme,n,seed,copies,acc_learned,acc_fixed,acc_weighted
acc_fixed is the hand estimator (larger mean of v, or the readout-rescaled mean for readout=trex); acc_weighted is the
flag-weighted mean (encoder runs only, else equal to acc_fixed). Baseline rows (noiseless Clifford shadows) have
part=baseline.
"""
import argparse
import csv
import functools
import os
import sys
import zlib
from multiprocessing import Pool

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from qmem import encoder_sweep as enc_sweep  # noqa: E402
from qmem import sweep as base_sweep  # noqa: E402
from qmem.hardware import (DEVICES, HardwareBellTwoCopy, encoded_tables, readout_scale,  # noqa: E402
                           unencoded_tables)

MAIN = "ibm_pittsburgh"
EAGLE = "ibm_brisbane"
NS_FULL = list(range(2, 13))
NS_EVEN = [2, 4, 6, 8, 10]
LAMS = [2, 4, 8, 16, 24, 32]
TMEMS = [0, 10, 30, 60, 100, 150, 200, 300]


@functools.lru_cache(maxsize=None)
def tables(dev_name, lam, t_mem_us, readout, scheme):
    dev = DEVICES[dev_name].scaled(lam) if lam != 1 else DEVICES[dev_name]
    ro = "twirled" if readout in ("twirled", "trex") else readout
    if scheme == "one_hot":
        return dev, encoded_tables(dev, t_mem_us * 1e-6, 2, ro)
    return dev, unencoded_tables(dev, t_mem_us * 1e-6, ro)


def task(job):
    part, dev_name, lam, t_mem_us, readout, scheme, n, seed = job
    rng = np.random.default_rng(np.random.SeedSequence(
        [seed, n, zlib.crc32(repr((part, dev_name, lam, t_mem_us, readout, scheme)).encode()), 2026]))
    if part == "baseline":
        rows = base_sweep.bracketed_curve("clifford_shadow", n, rng, t_train=2000, t_test=3000, max_copies_exp=8)
        return [(*job, M, al, af, af) for M, al, af in rows]
    dev, tb = tables(dev_name, lam, t_mem_us, readout, scheme)
    if scheme == "one_hot":
        proto = HardwareBellTwoCopy(tb)
        rows = enc_sweep.bracketed_curve(proto, n, rng, max_copies_exp=6)
        return [(*job, M, al, ap, aw) for M, al, ap, aw in rows]
    scale = readout_scale(dev, "twirled") if readout == "trex" else None
    proto = HardwareBellTwoCopy(tb, scale=scale)
    rows = base_sweep.bracketed_curve(proto, n, rng, t_train=2000, t_test=3000, max_copies_exp=6)
    return [(*job, M, al, af, af) for M, al, af in rows]


def jobs_for(parts, seeds):
    J = []
    S = range(seeds)
    if "baseline" in parts:
        J += [("baseline", "noiseless", 1, 0, "-", "clifford_shadow", n, s) for n in NS_FULL for s in S]
    if "devices" in parts:
        J += [("devices", d, 1, 0, "raw", "none", n, s) for d in DEVICES for n in NS_FULL for s in S]
    if "scale" in parts:
        J += [("scale", MAIN, lam, 0, "raw", "none", n, s) for lam in LAMS for n in [2, 4, 6, 8, 10, 12] for s in S]
    if "readout" in parts:
        for d, lam in ((MAIN, 1), (EAGLE, 1), (MAIN, 8), (MAIN, 16)):
            for ro in ("raw", "twirled", "trex"):
                J += [("readout", d, lam, 0, ro, "none", n, s) for n in NS_EVEN for s in S]
    if "memory" in parts:
        for d in (MAIN, EAGLE):
            for t in TMEMS:
                for sc in ("none", "one_hot"):
                    J += [("memory", d, 1, t, "raw", sc, n, s) for n in NS_EVEN for s in S]
    # expensive ones (one-hot at large n) first so the pool stays busy
    J.sort(key=lambda j: -(j[6] * (4 if j[5] == "one_hot" else 1)))
    return J


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/hardware")
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--procs", type=int, default=4)
    ap.add_argument("--parts", nargs="+", default=["baseline", "devices", "scale", "readout", "memory"])
    ap.add_argument("--tag", default="")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    jobs = jobs_for(args.parts, args.seeds)
    print(len(jobs), "jobs", flush=True)
    with Pool(args.procs) as pool, open(os.path.join(args.out, f"sweep_hardware{args.tag}.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["part", "device", "lam", "t_mem_us", "readout", "scheme", "n", "seed", "copies", "acc_learned",
                    "acc_fixed", "acc_weighted"])
        for i, rows in enumerate(pool.imap_unordered(task, jobs, chunksize=1)):
            w.writerows(rows)
            f.flush()
            if i % 50 == 0:
                print(f"{i}/{len(jobs)}", rows[0][:8], flush=True)
    print("done", flush=True)


if __name__ == "__main__":
    main()
