import numpy as np
import pytest

from qmem import pair_states as ps

RNG = np.random.default_rng(0)


def mat(letters):
    M = np.eye(1)
    for l in letters:
        M = np.kron(M, ps.PAULI[l])
    return M


def test_marginals_uniform():
    pq = np.array([[4 * ps._mul(np.array(p // 4), np.array(q // 4)) + ps._mul(np.array(p % 4), np.array(q % 4))
                    for q in range(16)] for p in range(16)])
    assert np.allclose(ps.RULE.sum(1), 1)
    assert np.allclose(ps.RULE.mean(0), 1 / 16)
    assert np.allclose(np.bincount(pq.ravel(), (ps.RULE / 16).ravel(), 16), 1 / 16)


@pytest.mark.parametrize("n", [2, 4])
def test_ensemble_average_and_entanglement(n):
    """The random pure states average to rho = (I + aP)(I + bQ)/2^n; rho violates the witness bound and has a negative partial transpose."""
    P, Q, R, a, b = ps.sample_tasks(n, 6, RNG)
    N = 6000
    r = ps.sample_signs(P, Q, a, b, N, RNG)
    pre, post = ps.prep_angles(P, Q, r)
    cz = np.diag([1, 1, 1, -1])
    for t in range(6):
        rho = (np.eye(2 ** n) + a[t] * mat(P[t])) @ (np.eye(2 ** n) + b[t] * mat(Q[t])) / 2 ** n
        est = np.zeros_like(rho)
        _, idx, cnt = np.unique(r[t].reshape(N, -1), axis=0, return_index=True, return_counts=True)
        for s, c in zip(idx, cnt):
            psi = np.ones(1)
            for h in range(n // 2):
                q = [2 * h, 2 * h + 1]
                v = np.kron(*[ps._u(pre[t, s, x], 0, np.pi)[:, 0] for x in q])
                v = np.kron(*[ps._u(*post[t, s, x]) for x in q]) @ cz @ v
                psi = np.kron(psi, v)
            est += c / N * np.outer(psi, psi.conj())
        assert np.abs(est - rho).max() < 0.05
        anti = np.where((P[t] > 0) & (Q[t] > 0) & (P[t] != Q[t]))[0]
        x = rho.reshape([2] * (2 * n))
        x = np.swapaxes(x, anti[0], n + anti[0]).reshape(2 ** n, 2 ** n)   # cut: first site of one anticommuting pair
        assert np.linalg.eigvalsh(x).min() < -1e-3


def test_compiled_circuits():
    """Compiled two-copy circuit without noise: E[v_P] = a^2, v of an unrelated Pauli averages 0, known answers all +1;
    the single-copy circuit gives <P>, <Q>, <PQ>. The bilinear tables agree with direct simulation of the bound rows."""
    from qiskit_ibm_runtime.fake_provider import FakeKingston
    be = FakeKingston()
    lines, _ = ps.select_lines(be, 1)
    lm = ps.LineModel(be, lines[0])
    lm.noise._local_quantum_errors.clear()
    lm.C = [np.eye(2)] * 4
    blocks = [(2, 8, 400)]
    d = ps.make_design(RNG, 1, blocks, witness=[(2, 6, 300)])
    tab = [lm.table()]
    bits = ps.simulate(tab, d, 1, blocks, RNG)
    c = ps.pair_contrasts(d, bits, 1, blocks, np.ones(len(bits), bool))
    assert np.allclose(c, 1)
    o = ps.analyse(d, bits, 1, blocks)["learners"][0]
    assert abs(o["signal"] - 0.9025) < 0.03
    pre, post = ps.row_angles(d, 1, blocks)
    direct = lm.probabilities(ps.build_circuit(1), pre[:40], post[:40])
    k = np.arange(40)
    val = (bits[:40] * [8, 4, 2, 1]).sum(1)
    assert (direct[k, val] > 1e-6).all()
    w = ps.simulate_witness([lm.table(False)], d, 1, RNG)
    o = ps.analyse_witness(d, w, 1)[0]
    assert abs(o["W_mean"] - (0.95 * 2 + 0.9025)) < 0.05
    pre, post = ps.witness_angles(d, 1)
    direct = lm.probabilities(ps.build_circuit(1, False), pre[:40], post[:40])
    assert (direct[k, (w[:40] * [8, 4, 2, 1]).sum(1)] > 1e-6).all()


def test_noisy_table_is_bilinear():
    """With real noise, simulating a bound row directly equals the bilinear table."""
    from qiskit_ibm_runtime.fake_provider import FakeKingston
    be = FakeKingston()
    lines, _ = ps.select_lines(be, 1)
    lm = ps.LineModel(be, lines[0], extra_cz=0.02)
    d = ps.make_design(RNG, 1, [(2, 10, 1)])
    pre, post = ps.row_angles(d, 1, [(2, 10, 1)])
    direct = lm.probabilities(ps.build_circuit(1), pre, post)
    g = d["rows"][:, 1]
    P, Q = d["P0"][g], d["Q0"][g]
    wA, wB = (ps._weights(P, Q, d[f"r{c}0"][g, 0, 0].astype(int)) for c in "AB")
    p = np.einsum("ka,kb,abo->ko", wA, wB, lm.table())
    assert np.abs(p - direct).max() < 0.012   # preparation CZ errors differ slightly between Bell-type and product inputs


def test_witness_side_by_side():
    """Two lines carrying one 4-site state or two 2-site states: without noise every state gives W = 2 a + a^2."""
    from qiskit_ibm_runtime.fake_provider import FakeKingston
    be = FakeKingston()
    lm = ps.LineModel(be, ps.select_lines(be, 1)[0][0])
    lm.noise._local_quantum_errors.clear()
    lm.C = [np.eye(2)] * 4
    d = ps.make_design(RNG, 2, [(4, 2, 4)], witness=[(4, 5, 600), (2, 6, 600)])
    o = ps.analyse_witness(d, ps.simulate_witness([lm.table(False)] * 2, d, 2, RNG), 2)
    for x in o:
        assert np.all(np.abs(np.array(x["W"]) - 2.8025) < 5 * np.maximum(x["W_se"], 0.01))
