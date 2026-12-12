"""Checks that the fast samplers agree with brute-force simulation at small n."""
import itertools

import numpy as np
import pytest

from qmem.paulis import random_pauli_pair
from qmem.protocols import BellTwoCopy, CliffordShadow, PauliShadow

A = 0.95
PM = {0: np.eye(2), 1: np.array([[0, 1], [1, 0]]), 2: np.array([[0, -1j], [1j, 0]]), 3: np.diag([1.0, -1.0])}


def pauli_matrix(code):
    out = np.eye(1)
    for c in code:
        out = np.kron(out, PM[int(c)])
    return out


def test_bell_matches_exact_density_matrix():
    n = 2
    P = np.array([[1, 2]])  # X on qubit 1, Y on qubit 2
    rho = (np.eye(4) + A * pauli_matrix(P[0])) / 4
    big = np.kron(rho, rho)  # qubit order: copy A (q1,q2), copy B (q1',q2')

    def pair_op(op_code, qubit):
        mats = [np.eye(2)] * 4
        mats[qubit] = PM[op_code]
        mats[2 + qubit] = PM[op_code]
        out = np.eye(1)
        for m in mats:
            out = np.kron(out, m)
        return out

    exact = {}
    for u1, w1, u2, w2 in itertools.product([0, 1], repeat=4):
        proj = np.eye(16)
        for q, (u, w) in enumerate([(u1, w1), (u2, w2)]):
            proj = proj @ (np.eye(16) + (-1) ** u * pair_op(1, q)) / 2 @ (np.eye(16) + (-1) ** w * pair_op(3, q)) / 2
        exact[(u1, w1, u2, w2)] = np.trace(proj @ big).real
    assert abs(sum(exact.values()) - 1) < 1e-9
    rng = np.random.default_rng(0)
    N = 200000
    u, w = BellTwoCopy().sample_outcomes(n, N, A, P, rng)
    emp = {}
    for row_u, row_w in zip(u[0], w[0]):
        key = (row_u[0], row_w[0], row_u[1], row_w[1])
        emp[key] = emp.get(key, 0) + 1 / N
    tv = 0.5 * sum(abs(emp.get(k, 0) - v) for k, v in exact.items())
    assert tv < 0.01
    # the +-1 statistic s_P estimates a^2 and s_R (R != P) averages to zero
    R = np.array([[3, 3]])
    st = BellTwoCopy().simulate(n, N, A, P, R, rng)
    assert abs(st.s1_p[0] / N - A * A) < 0.01
    assert abs(st.s1_r[0] / N) < 0.01


def moments(vp, vr):
    return np.array([vp.mean(), vr.mean(), (vp ** 2).mean(), (vr ** 2).mean(), (vp * vr).mean(),
                     (vp != 0).mean(), (vr != 0).mean()])


def sem(vp, vr):
    cols = [vp, vr, vp ** 2, vr ** 2, vp * vr, (vp != 0).astype(float), (vr != 0).astype(float)]
    return np.array([c.std() / np.sqrt(len(c)) for c in cols])


@pytest.mark.parametrize("n", [2, 3])
def test_clifford_model_matches_stim(n):
    stim = pytest.importorskip("stim")
    rng = np.random.default_rng(1)
    T = 20000
    P, R = random_pauli_pair(n, T, rng)
    D = 2 ** n + 1
    vp, vr = np.zeros(T), np.zeros(T)

    def expval(ps, x):
        if any(ps[k] in (1, 2) for k in range(n)):
            return 0.0
        return ps.sign.real * (-1.0) ** sum(int(x[k]) for k in range(n) if ps[k] == 3)

    for t in range(T):
        C = stim.Tableau.random(n)
        Pp = C(stim.PauliString("".join("IXYZ"[c] for c in P[t])))
        Rp = C(stim.PauliString("".join("IXYZ"[c] for c in R[t])))
        xs = list(itertools.product([0, 1], repeat=n))
        probs = np.array([(1 + A * expval(Pp, x)) / 2 ** n for x in xs])
        x = xs[rng.choice(len(xs), p=probs)]
        vp[t], vr[t] = D * expval(Pp, x), D * expval(Rp, x)
    P2, R2 = random_pauli_pair(n, 200000, rng)
    st = CliffordShadow().simulate(n, 1, A, P2, R2, rng)
    mp, mr = st.s1_p, st.s1_r
    m1, m2 = moments(vp, vr), moments(mp, mr)
    s1, s2 = sem(vp, vr), sem(mp, mr)
    assert np.all(np.abs(m1 - m2) < 5 * np.sqrt(s1 ** 2 + s2 ** 2) + 1e-9), (m1, m2)


@pytest.mark.parametrize("n", [2, 3])
def test_pauli_shadow_model_matches_exact(n):
    rng = np.random.default_rng(2)
    T = 20000
    P, R = random_pauli_pair(n, T, rng)
    vp, vr = np.zeros(T), np.zeros(T)
    bases = {1: np.array([[1, 1], [1, -1]]) / np.sqrt(2), 2: np.array([[1, 1], [1j, -1j]]) / np.sqrt(2), 3: np.eye(2)}

    for t in range(T):
        rho = (np.eye(2 ** n) + A * pauli_matrix(P[t])) / 2 ** n
        b = rng.integers(1, 4, n)
        U = np.eye(1)
        for c in b:
            U = np.kron(U, bases[int(c)].conj().T)  # rows: basis vectors conjugated
        probs = np.real(np.diag(U @ rho @ U.conj().T))
        probs = probs / probs.sum()
        x = rng.choice(2 ** n, p=probs)
        bits = [(x >> (n - 1 - k)) & 1 for k in range(n)]
        for out, Q in ((vp, P[t]), (vr, R[t])):
            val = 1.0
            for k in range(n):
                if Q[k] != 0:
                    val *= 3.0 * (b[k] == Q[k]) * (-1.0) ** bits[k]
            out[t] = val
    P2, R2 = random_pauli_pair(n, 200000, rng)
    st = PauliShadow().simulate(n, 1, A, P2, R2, rng)
    m1, m2 = moments(vp, vr), moments(st.s1_p, st.s1_r)
    s1, s2 = sem(vp, vr), sem(st.s1_p, st.s1_r)
    assert np.all(np.abs(m1 - m2) < 5 * np.sqrt(s1 ** 2 + s2 ** 2) + 1e-9), (m1, m2)
