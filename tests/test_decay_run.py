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


def test_helper_calibration():
    """Two sites, noiseless circuits plus injected helper readout errors: the realised decay comes back corrected."""
    from qiskit_aer.primitives import SamplerV2
    b = _ideal_backend()
    triples, _ = dr.select_triples(b, 2)
    rng = np.random.default_rng(5)
    rows, gammas = 3000, (0.2, 0.5)
    ctl = dict(bA=rng.integers(1, 4, (rows, 2)), sA=rng.integers(0, 2, (rows, 2)), gi=np.arange(rows) % 2)
    ctl.update(bB=ctl["bA"], sB=rng.integers(0, 2, (rows, 2)))
    qc = dr.transpile_for(b, dr.build_circuit(2, "helper"), triples)
    r = SamplerV2(seed=1).run([(qc, dr.bindings(qc, ctl, (0.0, 1.0)), 1)]).result()[0]
    ce = r.data.e.to_bool_array(order="little").reshape(-1, 2).astype(np.int8)
    assert (ce == ctl["gi"][:, None]).all()            # helper prepared in |0> / |1> as asked
    d = {k: rng.integers(0, 2, (60000, 2)) for k in ("sB", "gi")}
    d.update(bB=rng.integers(1, 4, (60000, 2)), gi=d["gi"][:, 0])
    true = np.array(gammas)[d["gi"]][:, None] * (d["sB"] == 1) * (d["bB"] == 3)
    e = (rng.random(true.shape) < true).astype(int)
    miss = lambda x: np.where(x == 1, rng.random(x.shape) > 0.05, rng.random(x.shape) < 0.01).astype(int)  # noqa: E731
    cd = dict(gi=np.arange(40000) % 2)
    g, p10, p01 = dr.realised_decay(d, miss(e), cd, miss(np.repeat(cd["gi"][:, None], 2, 1)), gammas)
    assert np.allclose(g, np.array(gammas)[:, None], atol=0.03)
    assert np.allclose(p10, 0.01, atol=0.004) and np.allclose(p01, 0.05, atol=0.008)
