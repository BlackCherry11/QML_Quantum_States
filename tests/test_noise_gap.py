import json
import os
from dataclasses import replace

import numpy as np

from qmem import ibm_run as ir
from qmem import noise_gap as ng

HERE = os.path.dirname(__file__)
PAIRS = os.path.join(HERE, "..", "results", "ibm_run", "kingston_20261213", "main", "pairs.json")


def _pc():
    return ir.PairCal.from_json(json.load(open(PAIRS))[1])


def test_no_effect_matches_ibm_run_model():
    pc = _pc()
    for t in (0.0, 50e-6):
        assert np.abs(ng.pair_ptm(pc, t) - ir.pair_ptm(pc, t)).max() < 1e-12


def test_noiseless_pair_is_a_perfect_known_answer_test():
    pc = _pc()
    A = replace(pc.A, e1=0, p10=0, p01=0, T1=1e3, T2=1e3)
    B = replace(pc.B, e1=0, p10=0, p01=0, T1=1e3, T2=1e3)
    st = ng.model_stats(ng.pair_outcomes(ir.PairCal(A, B, 0.0, pc.t2q, pc.t1q, pc.gate)))
    assert np.allclose(st["c"], 1, atol=1e-8)


def test_fingerprints():
    pc = _pc()
    base = ng.flip_classes(ng.model_stats(ng.pair_outcomes(pc))["c"])
    ro = ng.flip_classes(ng.model_stats(ng.pair_outcomes(pc, ro_add=0.01))["c"]) - base
    dep = ng.flip_classes(ng.model_stats(ng.pair_outcomes(pc, depol_add=0.03))["c"]) - base
    ini = ng.flip_classes(ng.model_stats(ng.pair_outcomes(pc, init=0.01))["c"]) - base
    assert ro[2] < 0.1 * ro[0]                       # readout: no 'both' flips
    assert np.ptp(dep) < 0.1 * dep.mean()            # isotropic
    assert np.ptp(ini) < 0.1 * ini.mean()            # initialisation is isotropic too


def test_scaling_preparations_regenerate():
    d = os.path.join(HERE, "..", "results", "ibm_run", "kingston_20261213", "scaling")
    blk = ng.load_blocks(d)[0]  # asserts inside
    d_, ideal, _ = ng.parity_and_ideal(blk)
    assert (d_ ^ ideal).mean() < 0.05
