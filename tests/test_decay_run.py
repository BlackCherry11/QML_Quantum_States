"""Checks of the decay-threshold run: the gadget is amplitude damping, rates follow the theory, and the whole path from
parameter rows to analysed bits (parameter order, bit order, software flip) agrees with the exact outcome tables."""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from qmem import decay_run as dr  # noqa: E402


def _ideal_backend():
    from qiskit_ibm_runtime.fake_provider import FakeKingston
    return FakeKingston()


def test_gadget_is_amplitude_damping():
    from qiskit import QuantumCircuit
    from qiskit.quantum_info import DensityMatrix, Kraus, random_statevector
    for g in dr.GAMMAS:
        t = float(dr.theta(g))
        qc = QuantumCircuit(2)
        qc.ry(t, 1)
        qc.cx(0, 1)
        qc.ry(-t, 1)
        qc.cx(0, 1)
        qc.cx(1, 0)       # the flip of B when E = 1
        psi = random_statevector(2, seed=3)
        rho = \
            DensityMatrix.from_label("0").tensor(DensityMatrix(psi)).evolve(qc)
        from qiskit.quantum_info import partial_trace
        got = partial_trace(rho, [1]).data
        ad = Kraus([np.diag([1, np.sqrt(1 - g)]), np.array([[0, np.sqrt(g)], [0, 0]])])
        assert np.allclose(got, DensityMatrix(psi).evolve(ad).data, atol=1e-10)


def test_flagged_rate():
    assert abs(dr.flagged_rate(6 / 7) + 1) < 1e-6
    assert abs(dr.flagged_rate(0.0)) < 1e-12


def test_end_to_end_bits():
    """Two sites, noiseless: rows run through the compiled circuit give the theory's rates and signals."""
    from qiskit_aer.primitives import SamplerV2
    from qiskit_ibm_runtime.fake_provider import FakeKingston
    b = FakeKingston()
    triples, _ = dr.select_triples(b, 2)
    qc = dr.transpile_for(b, dr.build_circuit(2), triples)
    assert qc.count_ops()["cz"] == 6
    blocks = ((2, 40, 40),)
    gammas = (0.0, 0.5)
    rng = np.random.default_rng(4)
    d = dr.make_design(rng, blocks, gammas, m=2)
    r = SamplerV2(seed=5).run([(qc, dr.bindings(qc, d, gammas), 1)]).result()[0].data
    u, w, e = (getattr(r, k).to_bool_array(order="little").reshape(-1, 2).astype(np.int8) for k in "abe")
    for gi, g in enumerate(gammas):
        rows = np.where(d["gi"] == gi)[0]
        q = dr.pair_calibration(d, u, w, e, rows)
        c = q[3].sum(-1)
        want = np.array([1, np.sqrt(1 - g), np.sqrt(1 - g), 1 - g])
        assert np.abs(c - want).max() < 0.17      # about 180 shots per entry
        if g == 0:
            assert np.allclose(c, 1) and e[rows].sum() == 0
        else:
            assert abs(e[rows].mean() - g / 2) < 0.04


def test_tables_and_analysis():
    b = _ideal_backend()
    triples, _ = dr.select_triples(b)
    flat = [q for t in triples for q in t]
    assert len(set(flat)) == 24
    blocks = ((8, 20, 64), (4, 40, 64))
    d = dr.make_design(np.random.default_rng(0), blocks)
    T = dr.outcome_tables(b, triples)
    assert np.allclose(T.sum(-1), 1)
    u, w, e = dr.simulate_rows(T, d, np.random.default_rng(1))
    o = dr.analyse(d, u, w, e, blocks, boot=50, reps=3)
    assert abs(o["slope"] - 1) < 0.05
    assert o["rate_flag"][3] > o["rate"][3] + 0.4


@pytest.mark.parametrize("n", [2, 4])
def test_block_view_roundtrip(n):
    blocks = ((n, 8, 4),)
    d = dr.make_design(np.random.default_rng(2), blocks, (0.0, 0.5))
    sA, bA, _, sites = dr.block_view(d, d["sA"], d["bA"], d["bB"], 0, 1, n, 8, 4)
    P = d["P0"]
    assert ((bA == np.where(P > 0, P, 3)[:, None, :])).all()
    assert (bA == dr.block_view(d, d["sA"], d["bB"], d["bB"], 0, 1, n, 8, 4)[1]).all()
