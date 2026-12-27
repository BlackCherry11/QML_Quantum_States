"""Robustness of trained encoders (rate level): (a) noise-level mismatch, (b) noisy encoding/decoding gates.

(a) Encoders trained at gamma_train are evaluated at other gamma (calibration drift).
(b) Depolarizing noise p_gate on every physical qubit after the encoder and after the decoder. Each scheme is
    evaluated with its noiseless-trained parameters and also retrained with the gate noise in the loss.
Usage: python experiments/encoder_robustness.py   (reads results/encoder/trained_main.npz)
Writes results/encoder/robust_mismatch.csv and robust_gate_noise.csv.
"""
import csv
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from qmem.encoding import bare, dual_rail, trained_instrument  # noqa: E402
from qmem.train_jax import train  # noqa: E402

OUT = "results/encoder"


def main():
    P = dict(np.load(os.path.join(OUT, "trained_main.npz")))
    gam = np.round(np.arange(0, 0.851, 0.025), 4)
    with open(os.path.join(OUT, "robust_mismatch.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["scheme", "gamma_train", "gamma", "rate"])
        for k, m in [(2, 1), (2, 2)]:
            for gt in (0.3, 0.5, 0.65):
                th = P[f"k{k}m{m}_g{gt:.4f}"]
                for g in gam:
                    w.writerow([f"trained_k{k}m{m}", gt, g, trained_instrument(th, float(g), m, k).rate()])
    rows = []
    for g in (0.3, 0.5, 0.6):
        for p in (0.0, 0.001, 0.003, 0.01, 0.02, 0.05):
            rows.append(("none", g, p, "", bare(g).rate()))
            rows.append(("dual_rail", g, p, "", dual_rail(g, p).rate()))
            for k, m in [(2, 1), (2, 2)]:
                th = P[f"k{k}m{m}_g{g:.4f}"]
                rows.append((f"trained_k{k}m{m}", g, p, "noiseless_training", trained_instrument(th, g, m, k, p).rate()))
                ins, _, _ = train(g, k, m, restarts=1, seed=5, init=th, p_gate=p)
                rows.append((f"trained_k{k}m{m}", g, p, "noise_aware_training", ins.rate()))
            print(g, p, rows[-1], flush=True)
            with open(os.path.join(OUT, "robust_gate_noise.csv"), "w", newline="") as f:
                w = csv.writer(f)
                w.writerow(["scheme", "gamma", "p_gate", "training", "rate"])
                w.writerows(rows)


if __name__ == "__main__":
    main()
