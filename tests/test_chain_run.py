"""Checks of the spin-chain hardware module: circuits against statevectors, frames, query sampler, noise prediction."""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from qmem import chain_run as cr  # noqa: E402
from qmem import physical as ph  # noqa: E402


def _bell_expect(probs_ab, Q):
    """E[v_Q] from a dict bitstring -> prob with key 'b_{n-1}..b_0 a_{n-1}..a_0'."""
    n = Q.shape[1]
    out = np.zeros(len(Q))
    for key, p in probs_ab.items():
        b, a = key.split()
        a = np.array([int(x) for x in a[::-1]])
        b = np.array([int(x) for x in b[::-1]])
        e = (((Q == 1) | (Q == 2)) * a + ((Q == 2) | (Q == 3)) * b + (Q == 2)).sum(1) % 2
        out += p * (1 - 2 * e)
    return out


def _run(qc, noise=None, shots=None, seed=1):
    from qiskit_aer import AerSimulator
    if noise is None:
        sim = AerSimulator(method="statevector")
        r = sim.run(qc, shots=shots, seed_simulator=seed).result().get_counts()
    else:
        sim = AerSimulator(method="density_matrix", noise_model=noise)
        r = sim.run(qc, shots=shots, seed_simulator=seed).result().get_counts()
    tot = sum(r.values())
    return {k: v / tot for k, v in r.items()}


@pytest.mark.parametrize("family", cr.FAMILIES)
def test_circuit_matches_statevector(family):
    """Noiseless two-copy circuit: E[v_Q] = <Q>^2 for every query, with local axes, for n = 4."""
    from qiskit import transpile
    rng = np.random.default_rng(3)
    st = cr.random_state(family, 4, rng)
    qc = cr.two_copy_circuit(family, 4)
    b = qc.assign_parameters(cr.bind_rows(qc, [st])[0])
    b = transpile(b, basis_gates=["cz", "rz", "sx", "x"], optimization_level=1)
    assert b.count_ops()["cz"] <= cr.cz_count(cr.family_ops(family, st["theta"]), 4)
    P, R, aP, aR, _ = cr.sample_queries(st, 30, rng)
    shots = 200000
    pr = _run(b, shots=shots)
    assert np.abs(_bell_expect(pr, P) - aP ** 2).max() < 5 / np.sqrt(shots)
    assert np.abs(_bell_expect(pr, R) - aR ** 2).max() < 5 / np.sqrt(shots)


def test_one_copy_circuit():
    rng = np.random.default_rng(5)
    from qiskit import transpile
    for family in cr.FAMILIES:
        st = cr.random_state(family, 4, rng)
        qc = cr.one_copy_circuit(family, 4)
        basis = rng.integers(1, 4, (1, 3, 4))
        rows = cr.bind_rows(qc, [st], basis)
        psi = cr.chain_state(family, st["theta"], 4)
        for row, b in zip(rows, basis[0]):
            r = _run(transpile(qc.assign_parameters(row), basis_gates=["cz", "rz", "sx", "x"]), shots=100000)
            for sup in ((1, 1, 1, 1), (1, 1, 0, 0), (0, 1, 0, 1)):
                Q = (b * np.array(sup))[None]
                q0, sg = cr.unframe(Q, st["frames"])
                got = sum(p * (-1) ** sum(int(k[::-1][i]) for i in range(4) if sup[i]) for k, p in r.items())
                assert abs(got - (sg * cr.expectations(psi, q0)[0])[0]) < 0.02


def test_expectations_and_strong_sampler():
    rng = np.random.default_rng(0)
    st = cr.random_state("quench", 5, rng)
    psi = cr.chain_state("quench", st["theta"], 5)
    a = ph.pauli_vector(psi).reshape(-1)
    Q = rng.integers(0, 4, (200, 5))
    assert np.allclose(cr.expectations(psi, Q)[0], a[ph.codes_to_index(Q)])
    P, _ = cr.sample_strong(psi, 3000, rng)
    idx = ph.codes_to_index(P)
    strong = np.where(np.abs(a) >= 0.5)[0]
    strong = strong[strong > 0]
    assert set(idx) <= set(strong)
    cnt = np.array([(idx == s).sum() for s in strong])
    exp = 3000 / len(strong)
    assert ((cnt - exp) ** 2 / exp).sum() < len(strong) + 5 * np.sqrt(2 * len(strong))


@pytest.mark.parametrize("family", cr.FAMILIES)
def test_noise_prediction_vs_aer(family):
    """Trajectory prediction against a density-matrix run of the compiled circuit with the same Pauli error rates."""
    from qiskit import transpile
    from qiskit_aer.noise import NoiseModel, ReadoutError, depolarizing_error, pauli_error
    rng = np.random.default_rng(8)
    n = 3 if family != "dimer" else 4
    st = cr.random_state(family, n, rng)
    qc = cr.two_copy_circuit(family, n)
    b = transpile(qc.assign_parameters(cr.bind_rows(qc, [st])[0]), basis_gates=["cz", "rz", "sx", "x"],
                  optimization_level=1)
    p2, ro = 0.01, 0.02
    nm = NoiseModel()
    nm.add_all_qubit_quantum_error(depolarizing_error(p2 * 16 / 15, 2), ["cz"])
    nm.add_all_qubit_readout_error(ReadoutError([[1 - ro, ro], [ro, 1 - ro]]))
    L = 2 * n
    nz = cr.Noise(np.full(L - 1, p2), np.zeros(L), np.full(L, ro), np.zeros(L), np.zeros(L), np.zeros(L))
    P, R, aP, _, _ = cr.sample_queries(st, 40, rng)
    shots = 200000
    pr = _run(b, noise=nm, shots=shots)
    (mp, mr), _ = cr.noisy_bell_moments(st, [P, R], nz, rng, traj=3000)
    got = _bell_expect(pr, P)
    # the compiler may save a CZ or two, so allow the chip to be slightly better than predicted
    assert np.abs(got - mp).max() < 0.04
    assert abs((got - mp).mean()) < 0.02
    assert (aP ** 2 - got).mean() > 0.05
    pauli_error([("I", 1.0)])
