"""Exact density-matrix checks of the noisy-memory Bell learner (Kraus channel + explicit Bell projectors)."""
import itertools

import numpy as np
import pytest

from qmem.noise import amplitude_damping, identity, kraus_amplitude_damping, thermal_relaxation
from qmem.paulis import random_pauli_pair
from qmem.protocols import NoisyBellTwoCopy

PM = [np.eye(2), np.array([[0, 1], [1, 0]]), np.array([[0, -1j], [1j, 0]]), np.diag([1.0, -1.0])]
BELL = [np.array(v) / np.sqrt(2) for v in ([1, 0, 0, 1], [1, 0, 0, -1], [0, 1, 1, 0], [0, 1, -1, 0])]


def kron_all(ms):
    out = np.eye(1)
    for m in ms:
        out = np.kron(out, m)
    return out


def apply_local(rho, kraus, n):
    """Apply the same single-qubit channel (list of Kraus operators) to every qubit."""
    for k in range(n):
        new = np.zeros_like(rho)
        for K in kraus:
            full = kron_all([K if j == k else np.eye(2) for j in range(n)])
            new = new + full @ rho @ full.conj().T
        rho = new
    return rho


def relax_kraus(gamma, r):
    """Amplitude damping followed by extra dephasing so that X, Y decay as (1-gamma)^(1/r)."""
    f = (1 - gamma) ** (1 / r - 0.5)
    deph = [np.sqrt((1 + f) / 2) * np.eye(2), np.sqrt((1 - f) / 2) * PM[3]]
    return [D @ K for D in deph for K in kraus_amplitude_damping(gamma)]


def bell_vectors(n):
    """All 4^n pairwise Bell states in the ordering (copy A qubits, copy B qubits)."""
    out = []
    for idx in itertools.product(range(4), repeat=n):
        v = np.ones(1)
        for i in idx:
            v = np.kron(v, BELL[i])  # ordering a1 b1 a2 b2 ...
        t = v.reshape([2] * (2 * n))
        perm = [2 * k for k in range(n)] + [2 * k + 1 for k in range(n)]
        out.append(t.transpose(perm).reshape(-1))
    return out


def exact_joint(rhoA, rhoB, P, R, n):
    big = np.kron(rhoA, rhoB)
    QP = np.kron(kron_all([PM[c] for c in P]), kron_all([PM[c] for c in P]))
    QR = np.kron(kron_all([PM[c] for c in R]), kron_all([PM[c] for c in R]))
    joint = {}
    for v in bell_vectors(n):
        p = np.real(v.conj() @ big @ v)
        x = int(round(np.real(v.conj() @ QP @ v)))
        y = int(round(np.real(v.conj() @ QR @ v)))
        joint[(x, y)] = joint.get((x, y), 0) + p
    return joint


CASES = [("ad", 0.3, 2.0), ("ad", 0.8, 2.0), ("relax", 0.4, 1.0), ("relax", 0.6, 0.5)]


@pytest.mark.parametrize("n", [2, 3])
@pytest.mark.parametrize("noisy", ["stored", "both"])
@pytest.mark.parametrize("kind,gamma,r", CASES)
def test_joint_law_matches_exact(n, noisy, kind, gamma, r):
    rng = np.random.default_rng(7)
    ch = amplitude_damping(gamma) if kind == "ad" else thermal_relaxation(gamma, r)
    kraus = kraus_amplitude_damping(gamma) if kind == "ad" else relax_kraus(gamma, r)
    proto = NoisyBellTwoCopy(ch, noisy)
    P, R = random_pauli_pair(n, 12, rng)
    # make sure Z-type and identity-overlap cases are covered, where the non-unital part matters
    P[0], R[0] = 3, 3
    R[0, 0] = 0
    P[1] = 0
    P[1, 0] = 3
    R[1] = 3
    for t in range(len(P)):
        a = 0.95 * rng.choice([-1, 1])
        rho = (np.eye(2 ** n) + a * kron_all([PM[c] for c in P[t]])) / 2 ** n
        rhoB = apply_local(rho, kraus, n)
        rhoA = rhoB if noisy == "both" else rho
        ex = exact_joint(rhoA, rhoB, P[t], R[t], n)
        mp, mr, mpr = (m[0] for m in proto.moments(a, P[t:t + 1], R[t:t + 1]))
        for (x, y), p in ex.items():
            assert abs(p - (1 + x * mp + y * mr + x * y * mpr) / 4) < 1e-10, (P[t], R[t], x, y)


def test_ptm_matches_kraus():
    for g in (0.1, 0.5, 0.9):
        ch = amplitude_damping(g)
        for i in range(4):
            out = sum(K @ PM[i] @ K.conj().T for K in kraus_amplitude_damping(g))
            for j in range(4):
                assert abs(np.trace(PM[j] @ out).real / 2 - ch.ptm[j, i]) < 1e-12


def test_identity_channel_matches_noiseless_bell():
    rng = np.random.default_rng(3)
    P, R = random_pauli_pair(5, 2000, rng)
    proto = NoisyBellTwoCopy(identity(), "both")
    mp, mr, mpr = proto.moments(0.95, P, R)
    assert np.allclose(mp, 0.95 ** 2) and np.allclose(mr, 0) and np.allclose(mpr, 0)


def test_sampler_counts():
    rng = np.random.default_rng(4)
    P, R = random_pauli_pair(3, 4000, rng)
    P[:, :] = 3
    proto = NoisyBellTwoCopy(amplitude_damping(0.5), "both")
    N = 400
    st = proto.simulate(3, N, -0.95, P, R, rng)
    mp, mr, _ = proto.moments(-0.95, P, R)
    assert abs(st.s1_p.mean() / N - mp.mean()) < 4 * 1 / np.sqrt(N * len(P))
    assert abs(st.s1_r.mean() / N - mr.mean()) < 4 * 1 / np.sqrt(N * len(P))
