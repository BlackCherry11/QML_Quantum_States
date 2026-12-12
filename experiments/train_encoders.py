"""Train encoder/decoder pairs at every noise level and record the per-qubit rate r of each scheme.

Usage: python experiments/train_encoders.py [--configs 1,0 2,0 2,1 2,2] [--step 0.025] [--gmax 0.85] [--tag main]
Writes results/encoder/rates_<tag>.csv (scheme, k, m, gamma, rate, restarts' best rates) and trained_<tag>.npz
(parameters per scheme and gamma). Training at each gamma starts from the previous gamma's solution plus random restarts.
"""
import argparse
import csv
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from qmem.encoding import bare, code_422, dual_rail, repetition  # noqa: E402
from qmem.train_jax import train  # noqa: E402


def concat_dual_rail_422_rate(gamma):
    """[[4,2,2]] on top of dual-rail qubits: each physical qubit becomes a flagged erasure with probability gamma.

    A logical Pauli survives an erasure set e iff one of its 4 representatives is the identity on e.
    mu_L = sum_e p(e) [L survives e]; 4 physical dual-rail qubits = 8 transmons per 2 logical qubits.
    """
    from itertools import product
    import itertools
    stab = [(0, 0, 0, 0), (1, 1, 1, 1), (3, 3, 3, 3), (2, 2, 2, 2)]
    mult = {(0, c): c for c in range(4)}
    mult.update({(c, 0): c for c in range(4)})
    for a, b in itertools.permutations([1, 2, 3], 2):
        mult[(a, b)] = 6 - a - b
    for a in (1, 2, 3):
        mult[(a, a)] = 0

    def comm(p, q):
        return sum(1 for x, y in zip(p, q) if x and y and x != y) % 2 == 0

    logicals = [p for p in product(range(4), repeat=4) if all(comm(p, s) for s in stab)]
    classes, seen = [], set()
    for p in logicals:
        if p in seen:
            continue
        reps = [tuple(mult[(x, y)] for x, y in zip(p, s)) for s in stab]
        seen.update(reps)
        classes.append(reps)
    assert len(classes) == 16
    mus = []
    for reps in classes:
        mu = 0.0
        for e in product((0, 1), repeat=4):
            pe = np.prod([gamma if b else 1 - gamma for b in e])
            if any(all(r[i] == 0 for i in range(4) if e[i]) for r in reps):
                mu += pe
        mus.append(mu)
    return float(np.mean(np.log2(np.clip(mus, 1e-300, None))) / 2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--configs", nargs="+", default=["1,0", "2,0", "2,1", "2,2"])
    ap.add_argument("--step", type=float, default=0.025)
    ap.add_argument("--gmax", type=float, default=0.85)
    ap.add_argument("--restarts", type=int, default=4)
    ap.add_argument("--tag", default="main")
    ap.add_argument("--out", default="results/encoder")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    gammas = np.round(np.arange(0, args.gmax + 1e-9, args.step), 4)
    rows, params = [], {}
    for g in gammas:
        rows.append(("none", 1, 0, g, bare(g).rate(), ""))
        rows.append(("dual_rail", 1, 1, g, dual_rail(g).rate(), ""))
        rows.append(("repetition", 1, 1, g, repetition(g).rate(), ""))
        rows.append(("code_422", 2, 2, g, code_422(g).rate(), ""))
        rows.append(("dual_rail_422", 2, 6, g, concat_dual_rail_422_rate(g), ""))
    for cfg in args.configs:
        k, m = map(int, cfg.split(","))
        prev = None
        for i, g in enumerate(gammas):
            t = time.time()
            r = args.restarts if (i == 0 or k * (k + m) <= 6) else max(1, args.restarts // 2)
            ins, th, hist = train(float(g), k, m, restarts=r, seed=1000 * k + 10 * m + i, init=prev)
            prev = th
            params[f"k{k}m{m}_g{g:.4f}"] = th
            rows.append((f"trained_k{k}m{m}", k, m, g, ins.rate(), " ".join(f"{h:.4f}" for h in hist)))
            print(cfg, g, round(ins.rate(), 4), round(time.time() - t, 1), flush=True)
            with open(os.path.join(args.out, f"rates_{args.tag}.csv"), "w", newline="") as f:
                w = csv.writer(f)
                w.writerow(["scheme", "k", "m", "gamma", "rate", "restart_rates"])
                w.writerows(rows)
            np.savez(os.path.join(args.out, f"trained_{args.tag}.npz"), **params)


if __name__ == "__main__":
    main()
