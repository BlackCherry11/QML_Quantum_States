import numpy as np

from qmem import single_copy_run as sc


def test_noiseless_learner_matches_reference():
    rng = np.random.default_rng(1)
    blocks = [(2, 1200, 48), (4, 600, 192)]
    d = sc.make_design(rng, 8, blocks)
    b, s, m = sc.row_view(d, 8, blocks)
    bits = np.where(b == m, s, rng.integers(0, 2, b.shape)).astype(np.int8)
    o = sc.analyse(d, bits, 8, blocks)
    assert np.allclose(o["contrast"], 1)
    for x in o["learners"]:
        ref = sc.reference(x["n"], rng)
        assert 0.75 < x["c70"] / ref < 1.33, (x["n"], x["c70"], ref)


def test_circuit_signs():
    """Matching bases return the prepared sign with certainty in the compiled circuit; other bases give a coin."""
    from qiskit import transpile
    from qiskit.quantum_info import Statevector
    qc = transpile(sc.build_circuit(1).remove_final_measurements(inplace=False), basis_gates=["rz", "sx", "x"], optimization_level=1)
    for b in (1, 2, 3):
        for s in (0, 1):
            for m in (1, 2, 3):
                v = sc.bindings(qc, *(np.array([[x]]) for x in (b, s, m)))[0]
                p1 = Statevector(qc.assign_parameters(v)).probabilities()[1]
                assert np.isclose(p1, s if b == m else 0.5, atol=1e-9)
