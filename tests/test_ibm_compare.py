"""End to end through the local Sampler: compiled circuits, bindings, bit order, splitting into jobs."""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "experiments"))


@pytest.mark.parametrize("kind", ["single", "pairs"])
def test_local_sampler(kind):
    import ibm_compare as ic
    from qiskit_ibm_runtime import SamplerV2
    from qiskit_ibm_runtime.fake_provider import FakeKingston
    from qmem import pair_states as ps
    from qmem import single_copy_run as sc
    be, rng = FakeKingston(), np.random.default_rng(0)
    cfg = dict(kind=kind, parts=2)
    if kind == "single":
        cfg.update(qubits=[0, 2, 4, 6], sites=4, blocks=[(4, 4, 60), (2, 8, 30)])
        d = sc.make_design(rng, 4, cfg["blocks"])
    else:
        cfg.update(qubits=ps.select_lines(be, 2)[0], blocks=[(4, 4, 40), (2, 8, 20)], witness=[(4, 2, 20), (2, 4, 20)])
        d = ps.make_design(rng, 2, cfg["blocks"], cfg["witness"])
    circs = ic.circuits(be, cfg, d)
    bits = [np.zeros((len(p), 4 if kind == "single" else 8), np.int8) for _, _, p in circs]
    pubs = [(part, i, (qc, V[p == part], 1)) for part in (0, 1) for i, (qc, V, p) in enumerate(circs)]
    for (part, i, _), r in zip(pubs, SamplerV2(mode=be).run([x[2] for x in pubs]).result()):
        bits[i][circs[i][2] == part] = r.data.c.to_bool_array(order="little").reshape(-1, bits[i].shape[1])
    wb = bits[1] if kind == "pairs" else None
    if kind == "single":
        b, sg, m = sc.row_view(d, 4, cfg["blocks"])
        assert (bits[0] == sg)[b == m].mean() > 0.95
        assert abs((bits[0] == sg)[b != m].mean() - 0.5) < 0.1
    else:
        # pooled contrast of all known answers
        c = ps.pair_contrasts(d, bits[0], 2, cfg["blocks"], np.ones(len(bits[0]), bool))
        assert c[:, 1:].min() > 0.75
        for x in ps.analyse_witness(d, wb, 2):
            assert x["W_mean"] > 2.2
    one = ic.analyse(d, bits[0], wb, cfg, [1])      # a single finished part can be analysed
    assert [x["n"] for x in one["learners"]] == [4, 2]
