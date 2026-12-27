"""Checks of qmem.kingston_encoders: exact agreement with study 2's instrument tables (perfect gates, pure amplitude
damping), with qmem.hardware's unencoded and one-hot models (Kingston gates), the closed forms of the theorem section
(docs/theorem_section.tex, Corollaries 4 and 5), and the superoperator recorder against the DM simulator."""
import numpy as np
import pytest

pytest.importorskip("qiskit")

from qmem import encoding as en  # noqa: E402
from qmem import hardware as hw  # noqa: E402
from qmem import kingston_encoders as ke  # noqa: E402

DEV = hw.DEVICES["ibm_kingston"]
PERFECT = DEV.with_(e1=0.0, e2=0.0, p10=0.0, p01=0.0, T1=1e9, T2=2e9)
T1 = 300e-6


@pytest.mark.parametrize("enc,ref", [(ke.enc_none, lambda g: en.bare(g)), (ke.enc_dual_rail, None),
                                     (ke.enc_vacuum_single, None), (ke.enc_one_hot, None)])
def test_matches_study2_tables(enc, ref):
    e = enc()
    t = 100e-6
    g = 1 - np.exp(-t / T1)
    U = e.logical_unitary()
    T_ref = en.instrument_tables(U, U.conj().T, e.k, e.m, g)
    Tf = ke.stored_tables(ke.gate_stage(e, PERFECT), t, [ke.MemQubit("q", T1, 2 * T1)] * e.q)
    assert np.abs(Tf - T_ref).max() < 1e-10


def test_unencoded_matches_hardware_model():
    st = ke.gate_stage(ke.enc_none(), DEV)
    for t in (0.0, 50e-6, 150e-6):
        r = ke.block_rate(st, DEV, t, [ke.MemQubit("q", DEV.T1, DEV.T2)])
        assert abs(r - hw.rate_unencoded(DEV, t)) < 1e-10


def test_one_hot_matches_hardware_model():
    st = ke.gate_stage(ke.enc_one_hot(), DEV)
    assert st.n2q == 24
    r = ke.block_rate(st, DEV, 100e-6, [ke.MemQubit("q", DEV.T1, DEV.T2)] * 4)
    assert abs(r - hw.HardwareBellTwoCopy(hw.encoded_tables(DEV, 100e-6)).rate()) < 1e-10


@pytest.mark.parametrize("name,enc", [("none", ke.enc_none), ("dual_rail", ke.enc_dual_rail), ("one_hot", ke.enc_one_hot)])
def test_closed_forms(name, enc):
    e = enc()
    st = ke.gate_stage(e, PERFECT)
    for T2 in (150e-6, 350e-6, 600e-6):
        for t in (30e-6, 120e-6):
            Tf = ke.stored_tables(st, t, [ke.MemQubit("q", T1, T2)] * e.q)
            r = en.Instrument(Tf, e.k, name).rate()
            assert abs(r - ke.storage_rate_closed_form(t, T1, T2, name)) < 1e-9


def test_break_even_conditions():
    t = 80e-6
    f = ke.storage_rate_closed_form
    for ratio, dual_better, onehot_better in [(0.6, False, False), (1.0, False, True), (1.4, True, True)]:
        T2 = ratio * T1
        assert (f(t, T1, T2, "dual_rail") > f(t, T1, T2, "none")) == dual_better
        assert (f(t, T1, T2, "one_hot") > f(t, T1, T2, "none")) == onehot_better
    assert abs(f(t, T1, 4 / 3 * T1, "dual_rail") - f(t, T1, 4 / 3 * T1, "none")) < 1e-12
    assert abs(f(t, T1, 16 / 25 * T1, "one_hot") - f(t, T1, 16 / 25 * T1, "none")) < 1e-12


def test_coherent_phase_penalty():
    st = ke.gate_stage(ke.enc_none(), PERFECT)
    t, det = 50e-6, 3e3
    r0 = en.Instrument(ke.stored_tables(st, t, [ke.MemQubit("q", T1, 350e-6)]), 1, "x").rate()
    r1 = en.Instrument(ke.stored_tables(st, t, [ke.MemQubit("q", T1, 350e-6, det)]), 1, "x").rate()
    assert abs((r1 - r0) - np.log2(abs(np.cos(2 * np.pi * det * t)))) < 1e-10


def test_superop_recorder_matches_dm():
    rng = np.random.default_rng(0)
    gates = list(hw.compiled_bell("cz"))
    X = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
    out_dm = hw.run_noisy(hw.DM(X.copy(), 2), gates, DEV, 2)[0].matrix
    S = ke.superop_of(lambda r: hw.run_noisy(r, gates, DEV, 2)[0], 2)
    assert np.abs((S @ X.reshape(-1)).reshape(4, 4) - out_dm).max() < 1e-12
