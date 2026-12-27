"""Two-copy learner on real per-qubit calibrations: pick the best n couplers of a chip and simulate the learner.

Usage: python experiments/real_chip_pairs.py [--seeds 3]
For each chip (qiskit-ibm-runtime calibration snapshots) every coupler gets its own pair channel (qmem.hardware.
pair_devices_from_backend), pairs are chosen best-first as a matching, and the learner runs with a different channel at
every position (HeteroBellTwoCopy). Writes results/hardware/chip_pairs.csv (per pair) and chip_learning.csv (curves).
"""
import argparse
import csv
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from qmem import sweep as base_sweep  # noqa: E402
from qmem.hardware import HeteroBellTwoCopy, pair_devices_from_backend, unencoded_tables  # noqa: E402

CHIPS = ["FakeBoston", "FakePittsburgh", "FakeKingston", "FakeFez", "FakeBrisbane"]
NS = [2, 3, 4, 6, 8, 12, 16, 24, 32, 40, 48]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--out", default="results/hardware")
    args = ap.parse_args()
    with open(os.path.join(args.out, "chip_pairs.csv"), "w", newline="") as fp_, \
            open(os.path.join(args.out, "chip_learning.csv"), "w", newline="") as fl:
        wp, wl = csv.writer(fp_), csv.writer(fl)
        wp.writerow(["chip", "rank", "qubits", "rate", "e2", "e1", "p10", "p01", "T1_us", "T2_us"])
        wl.writerow(["chip", "n", "seed", "sum_rate", "copies", "acc_learned", "acc_fixed"])
        for chip in CHIPS:
            pairs = pair_devices_from_backend(chip)
            for i, (r, key, d) in enumerate(pairs):
                wp.writerow([chip, i + 1, f"{key[0]}-{key[1]}", f"{r:.5f}", f"{d.e2:.4g}", f"{d.e1:.3g}", f"{d.p10:.4g}",
                             f"{d.p01:.4g}", f"{d.T1 * 1e6:.1f}", f"{d.T2 * 1e6:.1f}"])
            tabs = [unencoded_tables(d) for _, _, d in pairs]
            for n in NS:
                if n > len(pairs):
                    continue
                proto = HeteroBellTwoCopy(tabs[:n])
                s_rate = float(sum(p[0] for p in pairs[:n]))
                for seed in range(args.seeds):
                    rng = np.random.default_rng([seed, n, CHIPS.index(chip), 99])
                    # max_copies_exp is relative to 2^n: cap at 2^(n+6)/2 snapshots but never more than 2^17
                    exp = min(6, 17 - n) if n < 17 else 0
                    proto_n = proto
                    grid_cap = max(exp, 17 - n)
                    rows = base_sweep.bracketed_curve(proto_n, n, rng, t_train=2000, t_test=3000,
                                                      max_copies_exp=grid_cap)
                    for M, al, af in rows:
                        wl.writerow([chip, n, seed, f"{s_rate:.4f}", M, al, af])
                fl.flush()
                print(chip, n, f"sum_rate={s_rate:.3f}", flush=True)


if __name__ == "__main__":
    main()
