"""Where the non-unital part of amplitude damping matters: unknown Paulis made only of Z and I.

For a Z-type P of weight w, a stored copy that relaxed with probability gamma gives the Bell learner
    E[v_P] = a * (a (1-gamma)^w + gamma^w)        (amplitude damping)
    E[v_P] = a^2 (1-gamma)^w                      (its Pauli twirl)
so for a < 0 the signal vanishes at a ** sign-dependent ** gamma and changes sign after it, while the twirled model
predicts a smooth decay. This script writes the closed-form signal and a sampled accuracy check at a fixed budget.

Usage: python experiments/run_ztype.py [--out results/noise]
"""
import argparse
import csv
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from qmem.noise import amplitude_damping  # noqa: E402
from qmem.paulis import random_ztype_pair  # noqa: E402
from qmem.protocols import NoisyBellTwoCopy  # noqa: E402
from qmem.sweep import A_MAG, run_cell  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/noise")
    ap.add_argument("--n", type=int, default=3)
    ap.add_argument("--copies", type=int, default=64)
    ap.add_argument("--seeds", type=int, default=5)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    gammas = np.round(np.linspace(0, 0.95, 39), 4)

    with open(os.path.join(args.out, "ztype_signal.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["gamma", "weight", "a", "signal_ad", "signal_twirled"])
        for g in gammas:
            for wt in (1, 2, 3):
                P = np.zeros((1, wt), int) + 3
                for a in (A_MAG, -A_MAG):
                    ch = amplitude_damping(g)
                    s_ad = NoisyBellTwoCopy(ch).moments(a, P, P[:, ::-1] * 0 + 1)[0][0]
                    s_tw = NoisyBellTwoCopy(ch.twirled()).moments(a, P, P[:, ::-1] * 0 + 1)[0][0]
                    w.writerow([g, wt, a, s_ad, s_tw])

    with open(os.path.join(args.out, "ztype_accuracy.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["gamma", "n", "copies", "sign", "channel", "seed", "acc_learned", "acc_fixed"])
        for g in gammas:
            for sign_name, signs in (("positive", (1.0,)), ("negative", (-1.0,)), ("mixed", (-1.0, 1.0))):
                for chname in ("ad", "twirled"):
                    ch = amplitude_damping(g)
                    proto = NoisyBellTwoCopy(ch if chname == "ad" else ch.twirled())
                    for s in range(args.seeds):
                        rng = np.random.default_rng([s, int(g * 1e4), len(sign_name), len(chname)])
                        al, af, _ = run_cell(proto, args.n, args.copies // 2, rng, 3000, 4000,
                                             pair_sampler=random_ztype_pair, signs=signs)
                        w.writerow([g, args.n, args.copies, sign_name, chname, s, al, af])
    print("done")


if __name__ == "__main__":
    main()
