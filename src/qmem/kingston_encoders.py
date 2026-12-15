"""Stored-copy encoders under ibm_kingston noise, including the measured coherent phase drifts.

Study 2 found that trained stored-copy encoders (dual-rail, a 1.5-qubit code, one-hot) beat no encoding by a wide
margin under pure amplitude damping with free gates. Study 3 added compiled gates with median calibration numbers and
found the one-hot encoder never helps on Heron r2. The Kingston runs then showed three things that neither study had:

* each stored qubit drifts by a few kHz from its drive frame (a coherent phase, corrected with a virtual Z),
* the relevant coherence time during storage is the free-decay T2* (Ramsey), not the echo T2,
* the whole learner loses about twice the signal per pair that the calibration predicts (gate/readout excess).

This module puts all of that into one model of the stored block and asks whether any encoder deserves hardware time.

Stored block, k logical + m ancilla physical qubits on a line:

    prep noise on the data qubits -> compiled noisy encoder -> idle t_mem (each physical qubit with its own T1, T2*
    and detuning, minus the virtual-Z correction) -> compiled noisy decoder -> ancilla readout with confusion errors

The gate part (encoder, decoder, readout) uses the device's median gate figures and the noise convention of
qmem.hardware.run_noisy. It is turned into superoperators once per (device, encoder); the idle part changes with every
qubit assignment and storage time and is cheap, so the Monte Carlo over real qubits is fast. The fresh copy and the Bell
measurement are the same as for the unencoded learner (qmem.hardware.pair_channel with no storage on B).

The figure of merit is the per-qubit information rate r of qmem.hardware.HardwareBellTwoCopy.rate (copies grow like
2^(-r n); the learner beats single-copy learners while r > -1, and a higher r means fewer copies).
"""
import functools
from dataclasses import dataclass, replace

import itertools

import numpy as np

from . import hardware as hw
from .encoding import pauli_strings, unitary_from_params

TWO_PI = 2 * np.pi


# ------------------------------------------------------------------------------------------------ stored qubits

@dataclass(frozen=True)
class MemQubit:
    """Storage figures of one physical qubit. T2 is the coherence time that applies during the idle (free-decay T2*
    without decoupling); detune_hz is the residual frequency offset from the frame after any virtual-Z correction."""
    name: str
    T1: float
    T2: float
    detune_hz: float = 0.0


def mem_kraus(t, q: MemQubit):
    """Thermal relaxation for time t (T1, T2) followed by the coherent phase RZ(2 pi detune t)."""
    ks = hw.relax_kraus(t, q.T1, min(q.T2, 2 * q.T1))
    if q.detune_hz and t > 0:
        ph = TWO_PI * q.detune_hz * t
        R = np.diag([np.exp(-0.5j * ph), np.exp(0.5j * ph)])
        ks = [R @ K for K in ks]
    return ks


# ------------------------------------------------------------------------------------------------ superoperators

class SuperDM:
    """Stand-in for qmem.hardware.DM that records the channel instead of applying it to one operator: the same
    apply/unitary calls (so qmem.hardware.run_noisy and prep_noise run unchanged) compose a superoperator S with
    vec(out) = S vec(in), row-major vec. Much faster than pushing 4^q basis operators through DM."""

    def __init__(self, q):
        self.q = q
        self.S = np.eye(4 ** q, dtype=complex)

    def apply(self, kraus, qubits):
        S1 = sum(np.kron(Ke, Ke.conj()) for Ke in (hw._embed(K, tuple(qubits), self.q) for K in kraus))
        self.S = S1 @ self.S
        return self

    def unitary(self, U, qubits):
        return self.apply([U], qubits)


def superop_of(fn, q):
    """Matrix S of a channel given as fn(DM-like) -> DM-like on q qubits, row-major vec: vec(fn(X)) = S vec(X)."""
    return fn(SuperDM(q)).S


def superop_kraus(kraus):
    return sum(np.kron(K, K.conj()) for K in kraus)


def idle_superop(t, qubits):
    """Product of per-qubit storage channels, as a superoperator on len(qubits) qubits (kron order)."""
    per = [mem_kraus(t, q) for q in qubits]
    S = np.eye(1)
    d = 1
    for ks in per:
        s1 = superop_kraus(ks)  # 4 x 4 on (row, col) of one qubit
        # combine (r_a, c_a) x (r_b, c_b) into ((r_a r_b), (c_a c_b)) ordering
        S4 = np.einsum("ijkl,mnop->imjnkolp", S.reshape(d, d, d, d), s1.reshape(2, 2, 2, 2))
        d *= 2
        S = S4.reshape(d * d, d * d)
    return S


# ------------------------------------------------------------------------------------------------ encoders

@dataclass
class Encoder:
    """Encoder on k data + m ancilla qubits (data first, kron order).

    Either a hand-built circuit, builder(pos) -> qiskit circuit with the roles (data..., ancillas...) on physical line
    positions pos (qmem.hardware qubit convention); the decoder is then the exact inverse of the compiled encoder, so
    routing cancels. Or general unitaries U (encoder) and V (decoder), compiled by generic synthesis."""
    label: str
    k: int
    m: int
    builder: object = None
    U: np.ndarray = None
    V: np.ndarray = None

    @property
    def q(self):
        return self.k + self.m

    def logical_unitary(self):
        if self.builder is not None:
            from qiskit.quantum_info import Operator
            return Operator(self.builder(tuple(range(self.q))).reverse_bits()).data  # kron order, qubit 0 first
        return self.U


def _dual_rail_circuit(pos):
    from qiskit import QuantumCircuit
    d, a = pos
    qc = QuantumCircuit(2)
    qc.x(a)
    qc.cx(d, a)
    return qc


def _vac_single_circuit(pos):
    from qiskit import QuantumCircuit
    d0, d1, a = pos
    qc = QuantumCircuit(3)
    qc.rccx(d0, d1, a)
    qc.cx(a, d0)
    qc.cx(a, d1)
    return qc


def enc_none():
    return Encoder("none", 1, 0, U=np.eye(2, dtype=complex))


def enc_dual_rail():
    """|0>|0> -> |01>, |1>|0> -> |10> (data, ancilla); decay leaves |00>, which the decoder flags. 1 CZ each way."""
    return Encoder("dual_rail", 1, 1, builder=_dual_rail_circuit)


def enc_vacuum_single():
    """1.5-qubit code: |l1 l2>|0> -> |000>, |010>, |100>, |001> (up to phases): vacuum + single excitation, the code
    space study 2's trained 2+1 encoder finds at low gamma, as a short circuit (relative-phase Toffoli + 2 CNOTs)."""
    return Encoder("vac_single_1.5q", 2, 1, builder=_vac_single_circuit)


def enc_one_hot():
    """k = 2 one-hot code (single excitation on one of 4 qubits), qmem.hardware's hand circuit (12 CZ on a line)."""
    return Encoder("one_hot", 2, 2, builder=hw.one_hot_logical_circuit)


def enc_trained(theta, k, m, label):
    d = 2 ** (k + m)
    n = d * d
    return Encoder(label, k, m, U=unitary_from_params(theta[:n], d), V=unitary_from_params(theta[n:2 * n], d))


# ------------------------------------------------------------------------------------------------ compiled gates

LINE = {2: [[0, 1], [1, 0]], 3: [[0, 1], [1, 0], [1, 2], [2, 1]],
        4: [[0, 1], [1, 0], [1, 2], [2, 1], [2, 3], [3, 2]]}
BASIS = ["rz", "sx", "x"]


def qubit_perm_matrix(perm, q):
    """Unitary that moves qubit i to position perm[i] (kron order)."""
    d = 2 ** q
    P = np.zeros((d, d))
    for b in range(d):
        bits = [(b >> (q - 1 - i)) & 1 for i in range(q)]
        out = [0] * q
        for i, j in enumerate(perm):
            out[j] = bits[i]
        P[int("".join(map(str, out)), 2), b] = 1
    return P


def _transpile(qc, q, gate, seed):
    from qiskit import transpile
    return transpile(qc, basis_gates=BASIS + [gate], coupling_map=LINE[q], initial_layout=list(range(q)),
                     optimization_level=3, seed_transpiler=seed)


def compile_unitary(M, q, gate="cz", seeds=3):
    """Native-gate circuit for the unitary M (kron order, qubit 0 most significant) on a line of q qubits.

    Routing can leave the qubits permuted at the end, so the circuit implements Pi M for a qubit permutation Pi.
    Returns (gate list, Pi), keeping the fewest two-qubit gates over a few transpiler seeds."""
    from qiskit import QuantumCircuit
    from qiskit.circuit.library import UnitaryGate
    if q == 1:
        return (), np.eye(2)
    qc = QuantumCircuit(q)
    qc.append(UnitaryGate(M), list(range(q))[::-1])  # qiskit is little-endian
    best = None
    for seed in range(seeds):
        t = _transpile(qc, q, gate, seed)
        key = (t.count_ops().get(gate, 0), t.depth())
        if best is None or key < best[0]:
            best = (key, t)
    gates = tuple(hw.to_gates(best[1]))
    Mc = hw.ideal_unitary(gates, q)
    for perm in itertools.permutations(range(q)):
        Pi = qubit_perm_matrix(perm, q)
        if abs(abs(np.vdot(Mc.reshape(-1), (Pi @ M).reshape(-1))) - 2 ** q) < 1e-6:
            return gates, Pi
    raise RuntimeError("compiled circuit is not the target unitary up to a qubit permutation")


def compile_builder(builder, q, gate="cz", seeds=3):
    """Best role assignment on the line for a hand circuit. Returns (encoder gates, decoder gates = exact inverse,
    role positions)."""
    best = None
    for pos in itertools.permutations(range(q)):
        for seed in range(seeds):
            t = _transpile(builder(pos), q, gate, seed)
            key = (t.count_ops().get(gate, 0), t.depth())
            if best is None or key < best[0]:
                best = (key, t, pos)
    _, t, pos = best
    return tuple(hw.to_gates(t)), tuple(hw.to_gates(t.inverse())), pos


@dataclass
class GateStage:
    """Superoperators of the noisy gate stages of one encoder on one device."""
    enc: Encoder
    S_enc: np.ndarray       # prep noise on data + noisy encoder
    S_dec: np.ndarray       # noisy decoder + ancilla readout confusion
    n2q: int                # two-qubit gates, encoder + decoder
    duration: float         # encoder + decoder duration (s)


def gate_stage(enc: Encoder, dev: hw.Device, cache=None):
    """Noisy encoder (with the data qubits' preparation noise) and decoder (with ancilla readout) as superoperators.
    Input and output are in (data..., ancillas...) order; inside, the roles sit on the chosen line positions."""
    key = (enc.label, dev)
    if cache is not None and key in cache:
        return cache[key]
    q = enc.q
    if enc.builder is not None and q > 1:
        genc, gdec, pos = compile_builder(enc.builder, q, dev.two_qubit_gate)
        place = qubit_perm_matrix(pos, q)   # role i -> physical position pos[i]
        undo = place.T
        data_phys = tuple(pos[:enc.k])
    else:
        genc, Pe = compile_unitary(enc.logical_unitary(), q, dev.two_qubit_gate)
        V = enc.V if enc.V is not None else enc.logical_unitary().conj().T
        gdec, Pd = compile_unitary(V @ Pe.T, q, dev.two_qubit_gate)  # decoder sees the encoder's routed output
        place, undo = np.eye(2 ** q), Pd.T  # ideal relabelling back; readout errors are the same on every qubit
        data_phys = tuple(range(enc.k))
    ro = hw.readout_kraus(dev.p10, dev.p01)
    roles = tuple(range(q))

    def f_enc(rho):
        rho.unitary(place, roles)
        hw.prep_noise(rho, data_phys, dev)
        if genc:
            hw.run_noisy(rho, list(genc), dev, q)
        return rho

    def f_dec(rho):
        if gdec:
            hw.run_noisy(rho, list(gdec), dev, q)
        rho.unitary(undo, roles)
        for i in range(enc.k, q):
            rho.apply(ro, (i,))
        return rho

    S_enc = superop_of(f_enc, q)
    S_dec = superop_of(f_dec, q)
    n2q = sum(1 for g in genc + gdec if len(g.qubits) == 2)
    dur = sum(hw.run_noisy(hw.DM(np.eye(2 ** q) / 2 ** q, q), list(g), dev, q)[1] for g in (genc, gdec) if g)
    st = GateStage(enc, S_enc, S_dec, n2q, dur)
    if cache is not None:
        cache[key] = st
    return st


# ------------------------------------------------------------------------------------------------ instrument tables

@functools.lru_cache(maxsize=None)
def _io_mats(k, m):
    """Input matrix (d^2 x 4^k): vec of P_j (x) |0><0|_anc; output map (F*4^k x d^2): T[f, i, j] = tr(P_i blk_f)/2^k."""
    q = k + m
    d, da, dk = 2 ** q, 2 ** m, 2 ** k
    P = pauli_strings(k)
    anc0 = np.zeros((da, da), complex)
    anc0[0, 0] = 1
    In = np.array([np.kron(s, anc0).reshape(-1) for s in P]).T
    F = da
    R = np.zeros((F * 4 ** k, d * d), complex)
    for f in range(F):
        for i, s in enumerate(P):
            # tr(s blk_f) with blk_f[a, b] = X[(a, f), (b, f)]
            M = np.zeros((d, d), complex)
            for a in range(dk):
                for b in range(dk):
                    M[a * da + f, b * da + f] = s[b, a]
            R[f * 4 ** k + i] = M.reshape(-1) / dk
    return In, R


def stored_tables(stage: GateStage, t_mem, qubits):
    """Flagged instrument tables T_f (F, 4^k, 4^k) of the stored block for physical storage qubits `qubits`."""
    enc = stage.enc
    In, R = _io_mats(enc.k, enc.m)
    S = stage.S_dec @ idle_superop(t_mem, qubits) @ stage.S_enc
    T = np.real(R @ (S @ In))
    return T.reshape(2 ** enc.m, 4 ** enc.k, 4 ** enc.k)


def tables_with_stored(Tf, k, dev, label):
    """BlockTables for k pairs whose B side is the stored block with flagged tables Tf, A side fresh (as in
    qmem.hardware.encoded_tables): G_f = Lambda^(x k) . (id_A (x) T_f)."""
    L = hw.pair_channel(dev, 0.0, "raw", True, False)
    Lk = np.eye(1)
    for _ in range(k):
        Lk = np.kron(Lk, L)
    nP = 4 ** k
    F = Tf.shape[0]
    idx = np.array([[hw._ab_index(k, A, B) for B in range(nP)] for A in range(nP)])
    Gf = np.zeros((F, 16 ** k, 16 ** k))
    for f in range(F):
        E = np.zeros((16 ** k, 16 ** k))
        for A in range(nP):
            E[np.ix_(idx[A], idx[A])] = Tf[f]
        Gf[f] = Lk @ E
    return hw.tables_from_pair_ptms(Gf, k, label)


def block_rate(stage, dev, t_mem, qubits):
    Tf = stored_tables(stage, t_mem, qubits)
    return hw.HardwareBellTwoCopy(tables_with_stored(Tf, stage.enc.k, dev, stage.enc.label)).rate()


# ------------------------------------------------------------------------------------------------ excess noise

def excess_device(dev, lam):
    """Gate and readout errors times lam, T1/T2 unchanged: models the ~2x per-pair loss measured on Kingston/Fez."""
    return replace(dev, name=f"{dev.name}_ex{lam:.2f}", e1=dev.e1 * lam, e2=dev.e2 * lam,
                   p10=min(dev.p10 * lam, 0.5), p01=min(dev.p01 * lam, 0.5))


def fit_excess(dev, target_rate, stage_none=None):
    """lam such that the unencoded learner's rate at t_mem = 0 equals target_rate (bisection on log lam)."""
    lo, hi = 0.0, np.log(20.0)
    q0 = MemQubit("x", dev.T1, dev.T2)
    for _ in range(40):
        mid = (lo + hi) / 2
        dv = excess_device(dev, np.exp(mid))
        r = block_rate(gate_stage(enc_none(), dv), dv, 0.0, [q0])
        if r > target_rate:
            lo = mid
        else:
            hi = mid
    return float(np.exp((lo + hi) / 2))


# ------------------------------------------------------------------------------------------------ analytic criteria

def storage_rate_closed_form(t, T1, T2, scheme):
    """Per-qubit rate of the storage step alone (perfect gates, no detuning, equal qubits), in bits.

    none:      ln2 r = -t/T1 - t/Tphi
    dual_rail: ln2 r = -(3/4) t/T1 - 2 t/Tphi
    one_hot:   ln2 r = -(15/32) t/T1 - (3/2) t/Tphi        (k = 2: 3 of 15 logical Paulis are diagonal)
    with 1/Tphi = 1/T2 - 1/(2 T1). Dual-rail beats none iff Tphi > 4 T1 (T2 > 4/3 T1); one-hot iff Tphi > 16/17 T1
    (T2 > 16/25 T1 = 0.64 T1)."""
    g = 1 / T2 - 1 / (2 * T1)
    if scheme == "none":
        v = -t / T1 - t * g
    elif scheme == "dual_rail":
        v = -0.75 * t / T1 - 2 * t * g
    elif scheme == "one_hot":
        v = -(15 / 32) * t / T1 - 1.5 * t * g
    else:
        raise ValueError(scheme)
    return v / np.log(2)
