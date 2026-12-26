"""Checks of qmem.physical against direct density-matrix / sampling simulations at small n."""
import numpy as np
import pytest

from qmem import physical as ph
from qmem.hardware import DEVICES, pair_channel
from qmem.noise import kraus_amplitude_damping, thermal_relaxation

PM = ph.PAULI_DENSE


def pauli_op(codes):
    m = np.eye(1, dtype=complex)
    for c in codes:
        m = np.kron(m, PM[c])
    return m


def random_state(n, rng):
    v = rng.normal(size=2 ** n) + 1j * rng.normal(size=2 ** n)
    return v / np.linalg.norm(v)


def test_pauli_vector_matches_direct():
    rng = np.random.default_rng(0)
    n = 3
    psi = random_state(n, rng)
    a = ph.pauli_vector(psi)
    for idx in rng.integers(0, 4 ** n, 20):
        Q = ph.index_to_codes(idx, n)
        assert np.isclose(a.reshape(-1)[idx], np.real(psi.conj() @ pauli_op(Q) @ psi))


def test_product_phase():
    rng = np.random.default_rng(1)
    n = 3
    for _ in range(50):
        P, R = rng.integers(0, 4, (2, 1, n))
        S, c = ph.product_phase(P, R)
        prod = pauli_op(P[0]) @ pauli_op(R[0])
        if np.allclose(prod, prod.conj().T):
            assert np.allclose(prod, c[0] * pauli_op(S[0]))
        else:
            assert c[0] == 0


def _bell_two_pair_operator(L_pairs_superop, rho_two_copy, Q, n):
    """E[v_Q] by brute force: copy A on qubits 0..n-1, copy B on n..2n-1."""
    op = np.kron(pauli_op(Q), pauli_op(Q))
    return np.real(np.trace(op @ L_pairs_superop(rho_two_copy)))


def _ptm_to_superop_on_pairs(L, n):
    """Apply the pair PTM L (index 4 a + b) on every pair (A_i, B_i) of a 2n-qubit density matrix."""
    basis = [np.kron(PM[a], PM[b]) for a in range(4) for b in range(4)]

    def apply_pair(rho, i):
        # move qubits (i, n + i) to the front, act, move back
        d = 2 * n
        t = rho.reshape([2] * (2 * d))
        order = [i, n + i] + [j for j in range(d) if j not in (i, n + i)]
        t = t.transpose(order + [d + j for j in order]).reshape(4, 2 ** (d - 2), 4, 2 ** (d - 2))
        out = np.zeros_like(t)
        for jn, s in enumerate(basis):
            coef = np.einsum("ab,bxay->xy", s.conj().T, t) / 4  # partial trace with s on the pair
            for io, s2 in enumerate(basis):
                if L[io, jn] != 0:
                    out += L[io, jn] * np.einsum("ab,xy->axby", s2, coef)
        inv = np.argsort(order)
        out = out.reshape([2] * (2 * d)).transpose(list(inv) + [d + j for j in inv])
        return out.reshape(2 ** d, 2 ** d)

    def fn(rho):
        for i in range(n):
            rho = apply_pair(rho, i)
        return rho
    return fn


@pytest.mark.parametrize("which", ["kingston", "t1"])
def test_noisy_bell_expectations(which):
    rng = np.random.default_rng(2)
    n = 2
    psi = random_state(n, rng)
    rho = np.outer(psi, psi.conj())
    if which == "kingston":
        L = pair_channel(DEVICES["ibm_kingston"], 30e-6, "raw", False, False)
    else:
        L = ph.memory_pair_channel(thermal_relaxation(0.3).ptm)
    fn = _ptm_to_superop_on_pairs(L, n)
    big = np.kron(rho, rho)
    a = ph.pauli_vector(psi)
    Qs = np.array([[1, 3], [2, 2], [0, 3], [3, 0], [1, 1]])
    got = ph.bell_expectations(a, Qs, L)
    want = [_bell_two_pair_operator(fn, big, Q, n) for Q in Qs]
    assert np.allclose(got, want, atol=1e-10)
    # swap test on both pairs: SWAP_pair = (II + XX + YY + ZZ) / 2 on (A_i, B_i)
    sw = ph.swap_expectation(a, {0, 1}, L)
    want_sw = sum(_bell_two_pair_operator(fn, big, np.array([q1, q2]), n) for q1 in range(4) for q2 in range(4)) / 4
    assert np.isclose(sw, want_sw)


def test_t1_pair_channel_matches_kraus():
    rng = np.random.default_rng(3)
    n = 2
    psi = random_state(n, rng)
    rho = np.outer(psi, psi.conj())
    g = 0.4
    K = kraus_amplitude_damping(g)
    stored = sum(np.kron(k1, k2) @ rho @ np.kron(k1, k2).conj().T for k1 in K for k2 in K)
    a = ph.pauli_vector(psi)
    Qs = np.array([[3, 3], [1, 2], [0, 3]])
    got = ph.bell_expectations(a, Qs, ph.memory_pair_channel(thermal_relaxation(g).ptm))
    want = [np.real(np.trace(pauli_op(Q) @ rho)) * np.real(np.trace(pauli_op(Q) @ stored)) for Q in Qs]
    assert np.allclose(got, want)


def _data(n, P, R, psi):
    a = ph.pauli_vector(psi).reshape(-1)
    S, c = ph.product_phase(P, R)
    return ph.TaskData(n, P, R, a[ph.codes_to_index(P)], a[ph.codes_to_index(R)], c * a[ph.codes_to_index(S)], {})


def test_clifford_shadow_against_explicit_sampling():
    """Reduced Clifford sampler vs explicit random Cliffords (qiskit) at n = 2: means and covariance of the estimates."""
    qi = pytest.importorskip("qiskit.quantum_info")
    rng = np.random.default_rng(4)
    n = 2
    psi = random_state(n, rng)
    P, R = np.array([[1, 3]]), np.array([[1, 0]])   # commuting pair
    d = _data(n, P, R, psi)
    D = 2 ** n + 1
    N = 20000
    vp, vr = [], []
    for _ in range(N):
        C = qi.random_clifford(n, seed=int(rng.integers(1 << 31)))
        U = C.to_matrix()
        phi = U @ psi
        x = rng.choice(2 ** n, p=np.abs(phi) ** 2)
        e = np.zeros(2 ** n)
        e[x] = 1
        def est(Q):
            O = U @ pauli_op(Q[0]) @ U.conj().T
            return D * np.real(e @ O @ e)
        vp.append(est(P)), vr.append(est(R))
    vp, vr = np.array(vp), np.array(vr)
    st = [ph.PhysClifford().simulate(d, 1, rng) for _ in range(N)]
    sp_, sr = np.array([s.s1_p[0] for s in st]), np.array([s.s1_r[0] for s in st])
    for x, y in ((vp, sp_), (vr, sr), (vp * vr, sp_ * sr)):
        assert abs(x.mean() - y.mean()) < 5 * (x.std() + y.std()) / np.sqrt(N) + 1e-9


def test_pauli_shadow_means():
    rng = np.random.default_rng(5)
    n = 3
    psi = random_state(n, rng)
    P, R = np.array([[1, 0, 3]] * 4000), np.array([[1, 2, 0]] * 4000)
    d = _data(n, P, R, psi)
    st = ph.PhysPauli().simulate(d, 50, rng)
    assert abs((st.s1_p / 50).mean() - d.aP[0]) < 0.1
    assert abs((st.s1_r / 50).mean() - d.aR[0]) < 0.1


def test_randomized_measurement_purity_unbiased():
    rng = np.random.default_rng(6)
    psi = random_state(4, rng)
    aA = ph.half_chain_alpha(psi, 2)
    exact = (aA ** 2).sum() / 4
    probs = ph.basis_probabilities(aA)
    for nm in (2, 32):  # pairwise and counts code paths
        est = ph.rm_purity_estimates(probs, 2, 400, nm, 40, rng)
        assert abs(est.mean() - exact) < 4 * est.std() / np.sqrt(len(est)) + 1e-3
