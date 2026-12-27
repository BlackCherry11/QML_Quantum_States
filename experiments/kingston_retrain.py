"""Retrain stored-copy encoders on the ibm_kingston storage channel (T1 + free-decay dephasing, no detuning).

Usage: python experiments/kingston_retrain.py [--t-us 50 100 150] [--restarts 6]

Study 2 trained encoder/decoder unitaries against pure amplitude damping. Here the storage channel is thermal
relaxation with the Kingston pool's mean T1 and T2* (results/ibm_run/kingston_20261213, see kingston_encoders.py), on
every physical qubit. Gates are free (an upper bound on what any encoder can gain); the full compiled evaluation is
done by kingston_encoders.py. Configurations: (k, m) = (1, 1), (2, 1), (2, 2). Warm starts: the hand codes
(dual-rail, vacuum + single excitation, one-hot) and study 2's AD-trained parameters, plus random restarts.

Writes results/kingston_encoders/retrained.npz (best parameters per configuration, at the middle storage time) and
retrain.csv (storage-only rate of every scheme and storage time).
"""
import argparse
import csv
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from qmem import hardware as hw  # noqa: E402
from qmem import kingston_encoders as ke  # noqa: E402
from qmem.encoding import Instrument, instrument_tables, kron_all  # noqa: E402
from qmem.train_jax import train  # noqa: E402

import itertools  # noqa: E402


def storage_kraus(t, T1, T2, q):
    ks = hw.relax_kraus(t, T1, T2)
    return [kron_all(c) for c in itertools.product(ks, repeat=q)]


def storage_rate(U, V, k, m, kraus):
    """Rate of the storage step alone (perfect gates and Bell measurement), as in study 2."""
    q = k + m
    d = 2 ** q
    from qmem.encoding import pauli_strings
    P = pauli_strings(k)
    da = 2 ** m
    anc0 = np.zeros((da, da), complex)
    anc0[0, 0] = 1
    T = np.zeros((da, 4 ** k, 4 ** k))
    for j, s in enumerate(P):
        x = U @ np.kron(s, anc0) @ U.conj().T
        x = sum(K @ x @ K.conj().T for K in kraus)
        x = (V @ x @ V.conj().T).reshape(2 ** k, da, 2 ** k, da)
        for f in range(da):
            for i, s2 in enumerate(P):
                T[f, i, j] = np.real(np.trace(s2 @ x[:, f, :, f])) / 2 ** k
    return Instrument(T, k, "x").rate()


def unitary_to_params(U):
    """Parameters theta with unitary_from_params(theta) = U (principal log)."""
    w, v = np.linalg.eig(U)
    H = (v * np.angle(w)) @ np.linalg.inv(v)
    H = (H + H.conj().T) / 2
    d = U.shape[0]
    iu = np.triu_indices(d, 1)
    return np.concatenate([np.real(np.diag(H)), np.real(H[iu]), np.imag(H[iu])])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--t-us", nargs="+", type=float, default=[50, 100, 150])
    ap.add_argument("--restarts", type=int, default=6)
    ap.add_argument("--out", default="results/kingston_encoders")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    sys.path.insert(0, os.path.dirname(__file__))
    from kingston_encoders import load_pool
    pool, _, _, _ = load_pool()
    T1 = float(np.mean([p["T1"] for p in pool]))
    T2 = float(np.mean([p["T2star"] for p in pool]))
    print(f"storage channel: T1 {T1 * 1e6:.0f} us, T2* {T2 * 1e6:.0f} us", flush=True)
    hand = {(1, 1): ke.enc_dual_rail(), (2, 1): ke.enc_vacuum_single(), (2, 2): ke.enc_one_hot()}
    ad = np.load("results/encoder/trained_main.npz")
    rows, best_params = [], {}
    mid = args.t_us[len(args.t_us) // 2]
    for t in args.t_us:
        for (k, m) in [(1, 0), (1, 1), (2, 1), (2, 2)]:
            q = k + m
            kr = storage_kraus(t * 1e-6, T1, T2, q)
            if m == 0:
                r = storage_rate(np.eye(2), np.eye(2), 1, 0, kr)
                rows.append(dict(t_us=t, k=k, m=m, scheme="none", rate=r))
                continue
            Uh = hand[(k, m)].logical_unitary()
            rh = storage_rate(Uh, Uh.conj().T, k, m, kr)
            rows.append(dict(t_us=t, k=k, m=m, scheme=hand[(k, m)].label, rate=rh))
            init = np.concatenate([unitary_to_params(Uh), unitary_to_params(Uh.conj().T)])
            g = 1 - np.exp(-t * 1e-6 / T1)
            starts = [init]
            key_ad = f"k{k}m{m}_g{min(0.85, round(g / 0.025) * 0.025):.4f}"
            if key_ad in ad.files:
                starts.append(ad[key_ad])
            best = None
            for i, s0 in enumerate(starts):
                _, th, hist = train(g, k, m, restarts=args.restarts if i == 0 else 0, seed=int(t) + 10 * k + m,
                                    init=s0, kraus=kr, maxiter=1500)
                d = 2 ** q
                n = d * d
                from qmem.encoding import unitary_from_params
                U, V = unitary_from_params(th[:n], d), unitary_from_params(th[n:2 * n], d)
                r = storage_rate(U, V, k, m, kr)
                if best is None or r > best[0]:
                    best = (r, th)
            rows.append(dict(t_us=t, k=k, m=m, scheme=f"retrained_k{k}m{m}", rate=best[0]))
            if t == mid:
                best_params[f"k{k}m{m}"] = best[1]
            print(f"t {t:5.0f} us  k{k}m{m}: hand {rh:+.4f}  retrained {best[0]:+.4f}", flush=True)
            with open(os.path.join(args.out, "retrain.csv"), "w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(rows[0]))
                w.writeheader()
                w.writerows(rows)
    np.savez(os.path.join(args.out, "retrained.npz"), **best_params)
    with open(os.path.join(args.out, "retrain_meta.json"), "w") as f:
        json.dump(dict(T1_us=T1 * 1e6, T2star_us=T2 * 1e6, t_us=args.t_us, params_at_t_us=mid), f, indent=1)


if __name__ == "__main__":
    main()
