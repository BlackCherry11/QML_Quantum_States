"""Exact density-matrix checks of the encoded (flagged) two-copy learner.

The brute-force side builds the full state of fresh copy + encoded stored copy with ancillas, encodes with the block
unitary, applies amplitude-damping Kraus operators to every physical qubit of the stored copy one at a time, decodes,
and evaluates every (ancilla outcome, Bell outcome) probability with explicit projectors.
"""
import itertools

import numpy as np
import pytest

from qmem.encoding import (PM, ad_kraus, bare, code_422, code_422_unitary, dual_rail, instrument_tables, kron_all,
                           repetition, unitary_from_params, Instrument, _cnot)
from qmem.noise import amplitude_damping
from qmem.paulis import random_pauli_pair
from qmem.protocols import FlaggedBellTwoCopy, NoisyBellTwoCopy

BELL = [np.array(v) / np.sqrt(2) for v in ([1, 0, 0, 1], [1, 0, 0, -1], [0, 1, 1, 0], [0, 1, -1, 0])]


def permute(rho, perm):
    """Reorder qubits: new qubit i is old qubit perm[i]."""
    q = len(perm)
    t = rho.reshape([2] * (2 * q))
    return t.transpose(list(perm) + [p + q for p in perm]).reshape(2 ** q, 2 ** q)


def brute_joint(n, k, m, U, V, gamma, a, P, R):
    B = n // k
    nphys = B * (k + m)
    rhoA = (np.eye(2 ** n) + a * kron_all([PM[c] for c in P])) / 2 ** n
    anc = np.zeros((2 ** (B * m),) * 2)
    anc[0, 0] = 1
    # stored copy: [all data, all ancillas] -> block order [d_b1, a_b1, d_b2, a_b2, ...]
    st = np.kron(rhoA, anc)
    block_order = []
    for b in range(B):
        block_order += list(range(b * k, (b + 1) * k)) + list(range(n + b * m, n + (b + 1) * m))
    st = permute(st, block_order)
    Ut, Vt = kron_all([U] * B), kron_all([V] * B)
    st = Ut @ st @ Ut.conj().T
    for qb in range(nphys):
        st = sum(kron_all([K if j == qb else np.eye(2) for j in range(nphys)]) @ st
                 @ kron_all([K if j == qb else np.eye(2) for j in range(nphys)]).conj().T for K in ad_kraus(gamma))
    st = Vt @ st @ Vt.conj().T
    # back to [all data, all ancillas]
    inv = np.argsort(block_order)
    st = permute(st, list(inv))
    full = np.kron(rhoA, st)  # qubits: A (n), data (n), anc (B m)
    QP = kron_all([PM[c] for c in P])
    QR = kron_all([PM[c] for c in R])
    da = 2 ** (B * m)
    full = full.reshape(4 ** n, da, 4 ** n, da)
    table = {}
    for f in range(da):
        M = full[:, f, :, f]
        for idx in itertools.product(range(4), repeat=n):
            v = np.ones(1)
            for i in idx:
                v = np.kron(v, BELL[i])  # a1 d1 a2 d2 ...
            v = v.reshape([2] * (2 * n)).transpose([2 * i for i in range(n)] + [2 * i + 1 for i in range(n)]).reshape(-1)
            p = np.real(v.conj() @ M @ v)
            x = int(round(np.real(v.conj() @ np.kron(QP, QP) @ v)))
            y = int(round(np.real(v.conj() @ np.kron(QR, QR) @ v)))
            table[(f, x, y)] = table.get((f, x, y), 0) + p
    return table


def flag_index(f_anc, B, m, F):
    """Ancilla bit string (block-major) -> pattern index used by FlaggedBellTwoCopy (base F, block 0 first)."""
    return f_anc  # with F = 2^m and block-major ancilla order the two encodings coincide


def model_joint(proto, a, P, R):
    prob, mp, _, _ = proto.exact_table(a, P[None], R[None])
    table = {}
    for f in range(prob.shape[1]):
        for x in (1, -1):
            for y in (1, -1):
                table[(f, x, y)] = (prob[0, f] + x * mp[0, f]) / 4
    return table


def random_unitary(d, rng):
    return unitary_from_params(rng.normal(0, 1, d * d), d)


CASES = ["dual_rail", "repetition", "random_m1", "code_422", "random_k2m1", "random_k2m2"]


@pytest.mark.parametrize("case", CASES)
@pytest.mark.parametrize("gamma", [0.25, 0.6])
def test_flagged_joint_matches_exact(case, gamma):
    rng = np.random.default_rng(11)
    if case.startswith("random_k2"):
        k, m, n = 2, int(case[-1]), 2
        U, V = random_unitary(2 ** (k + m), rng), random_unitary(2 ** (k + m), rng)
    elif case == "code_422":
        k, m, U = 2, 2, code_422_unitary()
        V = U.conj().T
        n = 2
    else:
        k, m, n = 1, 1, 2
        if case == "dual_rail":
            U = _cnot(2, 0, 1) @ np.kron(np.eye(2), PM[1])
            V = U.conj().T
        elif case == "repetition":
            U = V = _cnot(2, 0, 1)
        else:
            U, V = random_unitary(4, rng), random_unitary(4, rng)
    ins = Instrument(instrument_tables(U, V, k, m, gamma), k, case, m)
    proto = FlaggedBellTwoCopy(ins)
    P, R = random_pauli_pair(n, 6, rng)
    P[0], R[0] = 3, 1  # Z-type P, where the non-unital part matters
    for t in range(len(P)):
        for a in (0.95, -0.95):
            ex = brute_joint(n, k, m, U, V, gamma, a, P[t], R[t])
            mo = model_joint(proto, a, P[t], R[t])
            for key in set(ex) | set(mo):
                assert abs(ex.get(key, 0) - mo.get(key, 0)) < 1e-10, (case, key, ex.get(key), mo.get(key))


def test_bare_matches_study1_channel():
    for g in (0.1, 0.5, 0.8):
        assert np.allclose(bare(g).T[0], amplitude_damping(g).ptm)
        assert np.isclose(bare(g).rate(), np.log2(1 - g))


def test_known_rates():
    for g in (0.2, 0.5):
        assert np.isclose(dual_rail(g).rate(), 0.75 * np.log2(1 - g))
        assert dual_rail(g).merged().rate() < bare(g).rate()


def test_bare_flagged_matches_noisy_bell_means():
    rng = np.random.default_rng(3)
    n, g = 3, 0.4
    P, R = random_pauli_pair(n, 50, rng)
    a = 0.95 * rng.choice([-1.0, 1.0], 50)
    old = NoisyBellTwoCopy(amplitude_damping(g), "stored").moments(a, P, R)[0]
    prob, mp, _, _ = FlaggedBellTwoCopy(bare(g)).exact_table(a, P, R)
    assert np.allclose(mp[:, 0], old) and np.allclose(prob, 1)


def test_one_hot_closed_form_and_trained_match():
    from qmem.encoding import one_hot, one_hot_rate
    for g in (0.2, 0.5, 0.7):
        assert np.isclose(one_hot(g, 1).rate(), one_hot_rate(g, 1))
        assert np.isclose(one_hot(g, 2).rate(), one_hot_rate(g, 2))
        assert np.isclose(dual_rail(g).rate(), one_hot_rate(g, 1))
