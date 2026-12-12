"""Checks of the IBM run pipeline: preparation ensemble, circuit + parameter binding, bit-to-v mapping, predictions."""
import numpy as np
import pytest

from qmem import ibm_run as ir
from qmem.hardware import PM


def _state(c, s):
    return (np.eye(2) + (1 - 2 * s) * PM[c]) / 2


def test_prep_ensemble_and_angles_give_rho():
    rng = np.random.default_rng(0)
    n, N = 3, 40000
    for P, a in [((1, 0, 2), 0.95), ((3, 3, 1), -0.95), ((0, 2, 0), 0.95)]:
        P = np.array([P])
        basis, sign = ir.sample_product_states(P, np.array([a]), N, rng)
        th, ph = ir.angles(basis, sign)
        # Bloch vectors from the angles: U(th, ph)|0> -> (sin th cos ph, sin th sin ph, cos th)
        bloch = np.stack([np.sin(th) * np.cos(ph), np.sin(th) * np.sin(ph), np.cos(th)], -1)[0]  # (N, n, 3)
        # tr(P rho) = mean over states of prod_k <P_k>
        val = np.prod([bloch[:, k, P[0, k] - 1] if P[0, k] else np.ones(N) for k in range(n)], axis=0).mean()
        assert abs(val - a) < 0.02
        # every other non-identity Pauli has zero expectation
        for Q in [(3, 0, 0), (1, 1, 0), (0, 0, 3)]:
            if tuple(P[0]) == Q:
                continue
            v = np.prod([bloch[:, k, Q[k] - 1] if Q[k] else np.ones(N) for k in range(n)], axis=0).mean()
            assert abs(v) < 0.03


def test_ideal_circuit_reproduces_clean_learner():
    """Noiseless statevector run of the bound circuit: mean v_P = a^2, mean v_R = 0."""
    from qiskit_aer.primitives import SamplerV2
    rng = np.random.default_rng(1)
    n, T, N = 3, 6, 600
    P, R, a = ir.sample_tasks(n, T, rng)
    qc, _ = ir.build_circuit(n, 0.0)
    bA, sA = ir.sample_product_states(P, a, N, rng)
    bB, sB = ir.sample_product_states(P, a, N, rng)
    thA, phA = ir.angles(bA, sA)
    thB, phB = ir.angles(bB, sB)
    vals = ir.binding_array(qc, n, thA, phA, thB, phB)
    res = SamplerV2(seed=3).run([(qc, vals, 1)]).result()[0]
    u = res.data.a.to_bool_array(order="little").reshape(T, N, n).astype(np.int8)
    w = res.data.b.to_bool_array(order="little").reshape(T, N, n).astype(np.int8)
    vp = ir.v_values(P, u, w).mean(1)
    vr = ir.v_values(R, u, w).mean(1)
    assert np.allclose(vp, a * a, atol=0.12)
    assert np.allclose(vr, 0, atol=0.15)


def test_model_signal_decays_with_storage():
    from qiskit_ibm_runtime.fake_provider import FakeBoston
    pairs = ir.select_pairs(FakeBoston(), 2)
    P = np.array([[1, 3], [2, 2]])
    a = np.array([0.95, -0.95])
    s0 = ir.predicted_signal(ir.model(pairs, 0.0), P, a)
    s1 = ir.predicted_signal(ir.model(pairs, 150e-6), P, a)
    assert np.all(s0 > s1) and np.all(s0 < a * a) and np.all(s1 > 0)
