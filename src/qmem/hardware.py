"""Hardware noise model for the two-copy Bell learner on IBM superconducting devices.

Physical circuit (one shot = one Bell snapshot = two copies of rho = (I + a P)/2^n):

    copy A (fresh)  : prepare a product state, (no wait), Bell measurement with B
    copy B (stored) : prepare a product state, idle for t_mem (memory), Bell measurement with A

State preparation. rho is a mixture of product states: on the support of P pick the eigenstate of P_k with sign s_k,
with uniformly random signs conditioned on prod_k s_k = sign, sign = +1 with probability (1 + a)/2, and a random
Z-basis state off the support. Averaged over the signs this is exactly (I + a P)/2^n, so every copy needs only one
layer of single-qubit gates (a different random product state every shot, sampled independently for A and B).
We charge each prepared qubit two SX pulses of error and duration (a generic U3), which is an upper bound.

Bell measurement. Qubit A_i and B_i are neighbours on the chip (a line A1 B1 A2 B2 ... on the heavy-hex lattice), and
the n pairs run in parallel, so the circuit depth does not grow with n. The ideal circuit is CX(A_i -> B_i), H(A_i), then
Z readout of both. It is compiled into the native gate set (CZ + RZ/SX/X on Heron, ECR + RZ/SX/X on Eagle) by qiskit.

Gate noise (same convention as qiskit-aer's device noise model): after every gate, thermal relaxation (T1, T2) of each
qubit it acts on for the gate duration, followed by depolarizing noise whose strength makes the total average gate
infidelity equal to the reported error per gate. Idle qubits relax (T1, T2) while the other qubit of the pair is busy.
RZ is virtual (no error, no time). Readout: asymmetric bit flips p(1|0), p(0|1) on every measured qubit.

Exact reduction. All noise is local to a pair (crosstalk is not modelled), so the whole noisy circuit is the ideal
Bell measurement preceded by a product of two-qubit channels Lambda on the pairs (A_i, B_i):
    Lambda = U_ideal^dag o Readout o NoisyCircuit o PrepNoise.
For a +-1 query value v_Q (eigenvalue of Q x Q on the Bell outcome),

    E[v_Q] = sum_{alpha, beta in {I, P}} tr(alpha rho) tr(beta rho) prod_i Lambda[Q_i Q_i, alpha_i beta_i],

with tr(I rho) = 1 and tr(P rho) = a. Lambda is a 16 x 16 Pauli transfer matrix (PTM), including its non-unital parts
(T1, asymmetric readout), so this is exact, not a Pauli-twirl approximation. As in qmem.protocols, the learner's data per
snapshot is (v_P, v_R), and its joint law is fixed by E[v_P], E[v_R] and E[v_P v_R] = (-1)^clash E[v_S], S = P R.

The stored copy can also be protected by an encoder (qmem.encoding): then the stored block becomes a flagged instrument
built from the *compiled, noisy* encoder and decoder circuits, and the flags are read out together with the Bell outcomes.
Everything is checked against an independent qiskit-aer density-matrix simulation of the full 2n-qubit circuit in
tests/test_hardware.py.
"""
import functools
import itertools
from dataclasses import dataclass, replace

import numpy as np

from .protocols import Protocol, Stats, _pauli_product

PM = [np.eye(2, dtype=complex), np.array([[0, 1], [1, 0]], dtype=complex),
      np.array([[0, -1j], [1j, 0]]), np.diag([1.0 + 0j, -1.0])]


# ------------------------------------------------------------------------------------------------ device parameters

@dataclass(frozen=True)
class Device:
    """Median calibration figures of one device. Errors are average gate infidelities (EPG), times in seconds."""
    name: str
    two_qubit_gate: str   # "cz" or "ecr"
    e1: float             # SX / X error
    e2: float             # two-qubit gate error
    p10: float            # P(read 1 | prepared 0)
    p01: float            # P(read 0 | prepared 1)
    T1: float
    T2: float
    t1q: float            # SX duration
    t2q: float            # two-qubit gate duration
    source: str = ""

    def scaled(self, lam):
        """All error rates times lam (gate errors, readout errors, 1/T1, 1/T2); durations unchanged.
        lam < 1 is better hardware. T2 is capped at 2 T1."""
        T1, T2 = self.T1 / lam, self.T2 / lam
        return replace(self, name=f"{self.name}x{lam:g}", e1=min(self.e1 * lam, 0.75), e2=min(self.e2 * lam, 0.9375),
                       p10=min(self.p10 * lam, 0.5), p01=min(self.p01 * lam, 0.5), T1=T1, T2=min(T2, 2 * T1))

    def with_(self, **kw):
        return replace(self, **kw)


_SNAP = "qiskit-ibm-runtime 0.52.1 fake-backend calibration snapshot"
# Medians over all qubits / couplers, read from the calibration snapshots shipped with qiskit-ibm-runtime
# (experiments/extract_calibrations.py regenerates them; results/hardware/calibrations.csv lists them all).
DEVICES = {
    "ibm_boston": Device("ibm_boston", "cz", 1.44e-4, 1.271e-3, 3.906e-3, 4.883e-3, 292.4e-6, 353.0e-6, 32e-9, 68e-9,
                         f"Heron r3, 156q; {_SNAP} dated 2026-04-17"),
    "ibm_pittsburgh": Device("ibm_pittsburgh", "cz", 1.99e-4, 1.539e-3, 2.686e-3, 5.859e-3, 299.0e-6, 317.1e-6, 32e-9,
                             88e-9, f"Heron r3, 156q; {_SNAP} dated 2026-04-17"),
    "ibm_kingston": Device("ibm_kingston", "cz", 2.30e-4, 1.804e-3, 8.789e-3, 1.1475e-2, 282.8e-6, 144.2e-6, 32e-9,
                           68e-9, f"Heron r2, 156q; {_SNAP} dated 2026-04-15"),
    "ibm_fez": Device("ibm_fez", "cz", 2.29e-4, 3.815e-3, 3.906e-3, 1.1475e-2, 144.9e-6, 88.0e-6, 24e-9, 84e-9,
                      f"Heron r2, 156q; {_SNAP} dated 2025-02-26"),
    "ibm_brisbane": Device("ibm_brisbane", "ecr", 2.43e-4, 7.676e-3, 2.0508e-2, 1.3184e-2, 232.0e-6, 150.0e-6, 60e-9,
                           660e-9, f"Eagle r3, 127q; {_SNAP} dated 2025-02-26"),
}
DEFAULT_DEVICE = "ibm_pittsburgh"


# ------------------------------------------------------------------------------------------------ channels

def relax_kraus(t, T1, T2):
    """Thermal relaxation to |0> for time t: amplitude damping gamma = 1 - exp(-t/T1), coherences decay as exp(-t/T2)."""
    if t <= 0:
        return [np.eye(2, dtype=complex)]
    g = 1 - np.exp(-t / T1)
    lam = np.exp(-t / T2) / np.sqrt(1 - g)  # extra pure dephasing factor on top of AD's sqrt(1-g)
    lam = min(lam, 1.0)
    ad = [np.array([[1, 0], [0, np.sqrt(1 - g)]], dtype=complex), np.array([[0, np.sqrt(g)], [0, 0]], dtype=complex)]
    deph = [np.sqrt((1 + lam) / 2) * PM[0], np.sqrt((1 - lam) / 2) * PM[3]]
    return [D @ K for D in deph for K in ad]


def _superop(kraus):
    return sum(np.kron(K, K.conj()) for K in kraus)


def _avg_infidelity(kraus, d):
    """Average gate infidelity of a channel w.r.t. identity."""
    f_pro = sum(abs(np.trace(K)) ** 2 for K in kraus) / d ** 2
    return 1 - (d * f_pro + 1) / (d + 1)


def depol_lambda(err, relax_kraus_list, d):
    """Depolarizing parameter so that relaxation (Kraus list on the gate's qubits) + depolarizing has average
    infidelity err (to first order the infidelities add, which is also how qiskit-aer builds device models)."""
    r = _avg_infidelity(relax_kraus_list, d)
    lam = max(err - r, 0.0) * d / (d - 1)
    return min(lam, d * d / (d * d - 1))


def _kron_kraus(*lists):
    out = []
    for ks in itertools.product(*lists):
        m = np.eye(1, dtype=complex)
        for k in ks:
            m = np.kron(m, k)
        out.append(m)
    return out


def depol_kraus(lam, q):
    """rho -> (1 - lam) rho + lam I/d on q qubits, as Pauli Kraus operators."""
    d2 = 4 ** q
    p_id = 1 - lam + lam / d2
    out = []
    for idx in itertools.product(range(4), repeat=q):
        m = np.eye(1, dtype=complex)
        for i in idx:
            m = np.kron(m, PM[i])
        w = p_id if not any(idx) else lam / d2
        if w > 0:
            out.append(np.sqrt(w) * m)
    return out


def readout_kraus(p10, p01):
    """Confusion channel before an ideal Z readout: K_{yx} = sqrt(p(y|x)) |y><x|."""
    P = np.array([[1 - p10, p01], [p10, 1 - p01]])  # P[y, x]
    out = []
    for y in range(2):
        for x in range(2):
            if P[y, x] > 0:
                K = np.zeros((2, 2), complex)
                K[y, x] = np.sqrt(P[y, x])
                out.append(K)
    return out


# ------------------------------------------------------------------------------------------------ small DM simulator

class DM:
    """Density matrix (or any operator) on q qubits, qubit 0 = most significant (kron order)."""

    def __init__(self, op, q):
        self.q = q
        self.t = np.asarray(op, complex).reshape([2] * (2 * q))

    @property
    def matrix(self):
        d = 2 ** self.q
        return self.t.reshape(d, d)

    def apply(self, kraus, qubits):
        """Apply a channel (Kraus list on len(qubits) qubits, kron order = order of `qubits`)."""
        k = len(qubits)
        q = self.q
        new = np.zeros_like(self.t)
        rows = list(qubits)
        cols = [q + j for j in qubits]
        letters = "abcdefghijklmnopqrstuvwxyz"
        src = list(letters[:2 * q])
        kin = [src[r] for r in rows]
        kout = list("ABCDEFGHIJKLMNOP"[:k])
        cin = [src[c] for c in cols]
        cout = list("QRSTUVWXYZ"[:k])
        dst = src.copy()
        for i, r in enumerate(rows):
            dst[r] = kout[i]
        for i, c in enumerate(cols):
            dst[c] = cout[i]
        expr = "".join(kout + kin) + "," + "".join(src) + "," + "".join(cout + cin) + "->" + "".join(dst)
        for K in kraus:
            Kt = K.reshape([2] * (2 * k))
            new = new + np.einsum(expr, Kt, self.t, Kt.conj(), optimize=True)
        self.t = new
        return self

    def unitary(self, U, qubits):
        return self.apply([U], qubits)


# ------------------------------------------------------------------------------------------------ compiled circuits

@dataclass
class Gate:
    name: str
    qubits: tuple
    U: np.ndarray  # kron order of `qubits`


def _gate_matrix(op, nq):
    from qiskit.quantum_info import Operator
    M = Operator(op).data
    if nq == 2:  # qiskit is little-endian: Operator acts on |q1 q0>; reorder to kron(q0, q1)
        M = M.reshape(2, 2, 2, 2).transpose(1, 0, 3, 2).reshape(4, 4)
    return M


def to_gates(qc):
    gates = []
    for ins in qc.data:
        op = ins.operation
        if op.name in ("barrier", "measure", "delay"):
            continue
        qs = tuple(qc.find_bit(b).index for b in ins.qubits)
        gates.append(Gate(op.name, qs, _gate_matrix(op, len(qs))))
    return gates


@functools.lru_cache(maxsize=None)
def compiled_bell(two_qubit_gate):
    """Native-gate Bell measurement on (A, B) = (0, 1): CX(A -> B), H(A). Returns the gate list."""
    from qiskit import QuantumCircuit, transpile
    qc = QuantumCircuit(2)
    qc.cx(0, 1)
    qc.h(0)
    t = transpile(qc, basis_gates=["rz", "sx", "x", two_qubit_gate], coupling_map=[[0, 1], [1, 0]],
                  initial_layout=[0, 1], optimization_level=3, seed_transpiler=0)
    return tuple(to_gates(t))


def gate_counts(gates):
    out = {}
    for g in gates:
        out[g.name] = out.get(g.name, 0) + 1
    return out


def run_noisy(rho, gates, dev, q, active=None):
    """Run compiled gates with the device noise model on a DM. ASAP schedule per qubit; a qubit that waits for its
    partner of a two-qubit gate relaxes in the meantime; at the end every qubit in `active` idles until the last one is
    done (all are read out together). Returns the DM and the total duration."""
    clock = np.zeros(q)
    active = list(range(q)) if active is None else list(active)
    for g in gates:
        if g.name == "rz":
            rho.unitary(g.U, g.qubits)
            continue
        dur = dev.t2q if len(g.qubits) == 2 else dev.t1q
        err = dev.e2 if len(g.qubits) == 2 else dev.e1
        start = max(clock[list(g.qubits)])
        for j in g.qubits:
            if start > clock[j]:
                rho.apply(relax_kraus(start - clock[j], dev.T1, dev.T2), (j,))
        rho.unitary(g.U, g.qubits)
        rk = [relax_kraus(dur, dev.T1, dev.T2) for _ in g.qubits]
        for j, ks in zip(g.qubits, rk):
            rho.apply(ks, (j,))
        lam = depol_lambda(err, _kron_kraus(*rk), 2 ** len(g.qubits))
        if lam > 0:
            rho.apply(depol_kraus(lam, len(g.qubits)), g.qubits)
        for j in g.qubits:
            clock[j] = start + dur
    end = clock[active].max()
    for j in active:
        if end > clock[j]:
            rho.apply(relax_kraus(end - clock[j], dev.T1, dev.T2), (j,))
    return rho, end


def prep_noise(rho, qubits, dev, pulses=2):
    """Error of the single-qubit preparation layer: `pulses` SX-equivalents of relaxation + depolarizing."""
    for _ in range(pulses):
        rk = relax_kraus(dev.t1q, dev.T1, dev.T2)
        lam = depol_lambda(dev.e1, rk, 2)
        for j in qubits:
            rho.apply(rk, (j,))
            if lam > 0:
                rho.apply(depol_kraus(lam, 1), (j,))
    return rho


def ideal_unitary(gates, q):
    U = DM(np.eye(2 ** q), q)
    # propagate the identity operator as a "state" with U . X (left multiplication only)
    M = np.eye(2 ** q, dtype=complex)
    for g in gates:
        full = _embed(g.U, g.qubits, q)
        M = full @ M
    return M


def _embed(U, qubits, q):
    k = len(qubits)
    rest = [j for j in range(q) if j not in qubits]
    order = list(qubits) + rest
    big = np.kron(U, np.eye(2 ** (q - k)))
    T = big.reshape([2] * (2 * q))
    inv = np.argsort(order)
    T = T.transpose(list(inv) + [q + i for i in inv])
    return T.reshape(2 ** q, 2 ** q)


def pauli_basis(q):
    out = []
    for idx in itertools.product(range(4), repeat=q):
        m = np.eye(1, dtype=complex)
        for i in idx:
            m = np.kron(m, PM[i])
        out.append(m)
    return out


def ptm_of(fn, q):
    """PTM T[i, j] = tr(s_i E(s_j)) / 2^q of a linear map fn(DM) -> DM on q qubits."""
    basis = pauli_basis(q)
    d = 2 ** q
    T = np.zeros((4 ** q, 4 ** q))
    for j, s in enumerate(basis):
        out = fn(DM(s, q)).matrix
        for i, s2 in enumerate(basis):
            T[i, j] = np.real(np.trace(s2 @ out)) / d
    return T


# ------------------------------------------------------------------------------------------------ pair channel

@functools.lru_cache(maxsize=4096)
def pair_channel(dev: Device, t_mem: float = 0.0, readout: str = "raw", prep_A=True, prep_B=True):
    """16 x 16 PTM of Lambda on (A, B), Pauli index 4 * a + b. readout: 'raw' (asymmetric confusion) or 'twirled'
    (readout twirling / TREX: a random X before readout, undone classically, symmetrises the confusion)."""
    gates = compiled_bell(dev.two_qubit_gate)
    U = ideal_unitary(gates, 2)
    if readout == "twirled":
        p = (dev.p10 + dev.p01) / 2
        ro = readout_kraus(p, p)
    elif readout == "raw":
        ro = readout_kraus(dev.p10, dev.p01)
    elif readout == "none":
        ro = [np.eye(2, dtype=complex)]
    else:
        raise ValueError(readout)

    def fn(rho):
        if prep_A:
            prep_noise(rho, (0,), dev)
        if prep_B:
            prep_noise(rho, (1,), dev)
        if t_mem > 0:
            rho.apply(relax_kraus(t_mem, dev.T1, dev.T2), (1,))
        run_noisy(rho, gates, dev, 2)
        rho.apply(ro, (0,))
        rho.apply(ro, (1,))
        rho.unitary(U.conj().T, (0, 1))
        return rho

    return ptm_of(fn, 2)


def bell_duration(dev):
    rho = DM(np.eye(4) / 4, 2)
    return 2 * dev.t1q + run_noisy(rho, compiled_bell(dev.two_qubit_gate), dev, 2)[1]


def readout_scale(dev, readout):
    """Per-qubit-code rescaling c(Q_i) that undoes the (symmetrised) readout damping of v_Q: X -> bit of A, Z -> bit of
    B, Y -> both. Only meaningful for readout='twirled' (TREX)."""
    p = (dev.p10 + dev.p01) / 2 if readout == "twirled" else 0.0
    f = 1 / (1 - 2 * p)
    return np.array([1.0, f, f * f, f])


# ------------------------------------------------------------------------------------------------ block tables

@dataclass
class BlockTables:
    """For a block of k pairs: G[f, Q, P, t] = sum over the four input terms t in (II, PI, IP, PP) of the flagged
    transfer entry <QQ| G_f |alpha beta>, alpha = I or P (copy A), beta = I or P (copy B). Q, P index the 4^k block
    Paulis. F = 1 means no flags (no encoding)."""
    G: np.ndarray  # (F, 4^k, 4^k, 4)
    k: int
    label: str
    physical_per_logical: float = 1.0   # stored-copy qubits per logical qubit
    extra_gates: dict = None


def _qq_index(k):
    """Index of Q x Q (A-block Pauli Q, B-block Pauli Q) in the 16^k pair-ordered PTM, for every block Pauli Q."""
    out = []
    for Q in range(4 ** k):
        codes = [(Q // 4 ** (k - 1 - i)) % 4 for i in range(k)]
        out.append(sum((5 * c) * 16 ** (k - 1 - i) for i, c in enumerate(codes)))
    return np.array(out)


def _ab_index(k, A, B):
    ca = [(A // 4 ** (k - 1 - i)) % 4 for i in range(k)]
    cb = [(B // 4 ** (k - 1 - i)) % 4 for i in range(k)]
    return sum((4 * x + y) * 16 ** (k - 1 - i) for i, (x, y) in enumerate(zip(ca, cb)))


def tables_from_pair_ptms(Gf, k, label, **kw):
    """Gf: (F, 16^k, 16^k) flagged PTMs on k pairs (pair-major Pauli order). Builds BlockTables."""
    F = Gf.shape[0]
    qq = _qq_index(k)
    nP = 4 ** k
    G = np.zeros((F, nP, nP, 4))
    for P in range(nP):
        cols = [_ab_index(k, 0, 0), _ab_index(k, P, 0), _ab_index(k, 0, P), _ab_index(k, P, P)]
        for t, c in enumerate(cols):
            G[:, :, P, t] = Gf[:, qq, c]
    return BlockTables(G, k, label, **kw)


def unencoded_tables(dev, t_mem=0.0, readout="raw"):
    L = pair_channel(dev, float(t_mem), readout)
    return tables_from_pair_ptms(L[None], 1, f"none[{dev.name}]")


# ------------------------------------------------------------------------------------------------ protocol

class HardwareBellTwoCopy(Protocol):
    """Two-copy Bell learner with the full device noise model (optionally an encoded stored copy with flags).

    simulate() returns plain sums of v_P, v_R (optionally rescaled by the readout-mitigation factors), so it plugs into
    qmem.sweep; simulate_flagged() also returns matched-filter sums for the flagged case (qmem.encoder_sweep style).
    """
    copies_per_snapshot = 2

    def __init__(self, tables: BlockTables, scale=None, name=None):
        self.tb = tables
        self.k = tables.k
        self.scale = scale  # per-code readout rescaling (length 4) or None
        self.name = name or f"hw_{tables.label}"

    def block_index(self, Q):
        n = Q.shape[1]
        if n % self.k:
            raise ValueError("n must be a multiple of the block size")
        Qb = Q.reshape(Q.shape[0], n // self.k, self.k)
        return (Qb * (4 ** np.arange(self.k - 1, -1, -1))).sum(-1)

    @staticmethod
    def _pattern_product(tab):
        T, B, F = tab.shape
        out = np.ones((T, 1))
        for b in range(B):
            out = (out[:, :, None] * tab[:, b, None, :]).reshape(T, -1)
        return out

    def expect(self, qb, pb, a):
        """E[v_Q 1{flags = f}] for every flag pattern f: (T, F^B). qb, pb: (T, B) block indices."""
        G = self.tb.G
        coef = [np.ones_like(a), a, a, a * a]
        out = 0
        for t in range(4):
            tab = np.moveaxis(G[:, qb, pb, t], 0, -1)  # (T, B, F)
            out = out + coef[t][:, None] * self._pattern_product(tab)
        return out

    def exact_table(self, a, P, R):
        a = np.broadcast_to(np.asarray(a, float), (P.shape[0],))
        S, clash = _pauli_product(P, R)
        pb, rb, sb = self.block_index(P), self.block_index(R), self.block_index(S)
        zero = np.zeros_like(pb)
        prob = self.expect(zero, pb, a)
        mp = self.expect(pb, pb, a)
        mr = self.expect(rb, pb, a)
        ms = self.expect(sb, pb, a) * ((-1.0) ** clash)[:, None]
        # matched-filter weights: conditional signal of query Q under the hypothesis "Q is the unknown Pauli", |a| = 0.95
        am = np.full_like(a, 0.95)
        with np.errstate(divide="ignore", invalid="ignore"):
            wp = np.nan_to_num(self.expect(pb, pb, am) / self.expect(zero, pb, am))
            wr = np.nan_to_num(self.expect(rb, rb, am) / self.expect(zero, rb, am))
        return prob, mp, mr, ms, wp, wr

    def moments(self, a, P, R):
        prob, mp, mr, ms, _, _ = self.exact_table(a, P, R)
        return mp.sum(1), mr.sum(1), ms.sum(1), prob.sum(1)

    def query_scale(self, Q):
        if self.scale is None:
            return np.ones(Q.shape[0])
        return np.prod(self.scale[Q], axis=1)

    def simulate(self, n, n_snap, a, P, R, rng):
        s = self.simulate_flagged(n, n_snap, a, P, R, rng)
        cp, cr = self.query_scale(P), self.query_scale(R)
        one = np.full(P.shape[0], float(n_snap))
        return Stats(s["p_plain"] * cp, one * cp * cp, s["r_plain"] * cr, one * cr * cr, n_snap)

    def simulate_flagged(self, n, n_snap, a, P, R, rng, table=None):
        prob, mp, mr, ms, wp, wr = self.exact_table(a, P, R) if table is None else table
        K = prob.shape[1]
        q = np.concatenate([(prob + mp + mr + ms), (prob + mp - mr - ms), (prob - mp + mr - ms),
                            (prob - mp - mr + ms)], axis=1) / 4
        q = np.clip(q, 0, None)
        q /= q.sum(1, keepdims=True)
        cnt = rng.multinomial(n_snap, q)
        c = [cnt[:, i * K:(i + 1) * K] for i in range(4)]
        xp = c[0] + c[1] - c[2] - c[3]
        xr = c[0] - c[1] + c[2] - c[3]
        return dict(p_plain=xp.sum(1).astype(float), p_w=(wp * xp).sum(1), r_plain=xr.sum(1).astype(float),
                    r_w=(wr * xr).sum(1))

    def rate(self):
        """Per-qubit information rate r = (1/k) mean_Q log2 mu_Q with mu_Q = sum_f G_f[QQ,QQ]^2 / G_f[II,II]
        (leading a^2 term). Copies grow like 2^(-r n); the advantage over single-copy learners (2^n) survives iff r > -1."""
        G = self.tb.G
        nP = G.shape[1]
        d = np.array([G[:, Q, Q, 3] for Q in range(nP)]).T  # (F, nP)
        p0 = G[:, 0, 0, 0][:, None]
        with np.errstate(divide="ignore", invalid="ignore"):
            mu = np.where(p0 > 1e-14, d ** 2 / p0, 0).sum(0)
        return float(np.mean(np.log2(np.clip(mu, 1e-300, None))) / self.k)


def rate_unencoded(dev, t_mem=0.0, readout="raw"):
    return HardwareBellTwoCopy(unencoded_tables(dev, t_mem, readout)).rate()


# ------------------------------------------------------------------------------------------------ encoded stored copy

def one_hot_logical_circuit(pos):
    """Logical one-hot encoder for k = 2: |l1 l2>|00> -> a single excitation on one of 4 qubits.

    pos = physical positions of (data0, data1, anc0, anc1). Circuit: a1 <- l1 AND l2 (relative-phase Toffoli; the phases
    are undone by the decoder, which is the exact inverse circuit), d0 <- l1 AND NOT l2, d1 <- l2 AND NOT l1 (CNOTs from
    a1), a0 <- NOT(d0 OR d1 OR a1) (X and three CNOTs). Each logical basis state ends with exactly one excitation."""
    from qiskit import QuantumCircuit
    d0, d1, a0, a1 = pos
    qc = QuantumCircuit(4)
    qc.rccx(d0, d1, a1)
    qc.cx(a1, d0)
    qc.cx(a1, d1)
    qc.x(a0)
    qc.cx(d0, a0)
    qc.cx(d1, a0)
    qc.cx(a1, a0)
    return qc


@functools.lru_cache(maxsize=None)
def compiled_one_hot(two_qubit_gate, k=2):
    """Native-gate one-hot encoder on a line of 4 qubits (k = 2 logical + 2 ancillas). Tries every assignment of roles
    to line positions and a few transpiler seeds, keeps the fewest two-qubit gates. Returns (encoder gates, decoder
    gates = exact inverse circuit, data positions, ancilla positions)."""
    from qiskit import transpile
    if k != 2:
        raise NotImplementedError("compiled one-hot encoder only for k = 2")
    cm = [[0, 1], [1, 0], [1, 2], [2, 1], [2, 3], [3, 2]]
    best = None
    for pos in itertools.permutations(range(4)):
        for seed in range(3):
            t = transpile(one_hot_logical_circuit(pos), basis_gates=["rz", "sx", "x", two_qubit_gate], coupling_map=cm,
                          initial_layout=[0, 1, 2, 3], optimization_level=3, seed_transpiler=seed)
            key = (t.count_ops().get(two_qubit_gate, 0), t.depth())
            if best is None or key < best[0]:
                best = (key, t, pos)
    _, t, pos = best
    return tuple(to_gates(t)), tuple(to_gates(t.inverse())), tuple(pos[:2]), tuple(pos[2:])


def _place(op_data, data_pos, anc_pos):
    """Operator on (data..., ancillas...) in kron order -> operator on physical qubits 0..q-1."""
    order = list(data_pos) + list(anc_pos)
    q = len(order)
    t = np.asarray(op_data).reshape([2] * (2 * q))
    inv = np.argsort(order)
    return t.transpose(list(inv) + [q + i for i in inv]).reshape(2 ** q, 2 ** q)


def _unplace(mat, data_pos, anc_pos):
    order = list(data_pos) + list(anc_pos)
    q = len(order)
    t = np.asarray(mat).reshape([2] * (2 * q))
    return t.transpose(order + [q + i for i in order]).reshape(2 ** q, 2 ** q)


def encoded_stored_instrument(dev, t_mem, k=2, readout="raw"):
    """Flagged instrument tables T_f (F, 4^k, 4^k) of the stored block: prep noise, compiled noisy one-hot encoder, idle
    t_mem, compiled noisy decoder (the exact inverse circuit, so routing permutations cancel), ancilla readout
    (read out at the end, together with the Bell outcomes, so no mid-circuit wait)."""
    enc, dec, dpos, apos = compiled_one_hot(dev.two_qubit_gate, k)
    m = len(apos)
    q = k + m
    ro = readout_kraus(dev.p10, dev.p01) if readout == "raw" else readout_kraus(*(2 * [(dev.p10 + dev.p01) / 2]))
    basis = pauli_basis(k)
    anc0 = np.zeros((2 ** m, 2 ** m), complex)
    anc0[0, 0] = 1
    F = 2 ** m
    T = np.zeros((F, 4 ** k, 4 ** k))
    for j, s in enumerate(basis):
        rho = DM(_place(np.kron(s, anc0), dpos, apos), q)
        prep_noise(rho, dpos, dev)
        run_noisy(rho, enc, dev, q)
        if t_mem > 0:
            for i in range(q):
                rho.apply(relax_kraus(t_mem, dev.T1, dev.T2), (i,))
        run_noisy(rho, dec, dev, q)
        for i in apos:
            rho.apply(ro, (i,))
        x = _unplace(rho.matrix, dpos, apos).reshape(2 ** k, F, 2 ** k, F)
        for f in range(F):
            blk = x[:, f, :, f]
            for i, s2 in enumerate(basis):
                T[f, i, j] = np.real(np.trace(s2 @ blk)) / 2 ** k
    return T, gate_counts(enc)


def encoded_tables(dev, t_mem, k=2, readout="raw"):
    """BlockTables for k pairs whose B side is the one-hot encoded stored block (flags F = 2^m), A side fresh."""
    Tf, counts = encoded_stored_instrument(dev, t_mem, k, readout)
    L = pair_channel(dev, 0.0, readout, True, False)  # B's prep noise is already inside Tf
    # Lambda on k pairs, in pair-major order: kron over pairs
    Lk = np.eye(1)
    for _ in range(k):
        Lk = np.kron(Lk, L)
    # embed T_f (acts on the B Paulis only) into pair-major order and compose: G_f = Lk . (id_A x T_f)
    nP = 4 ** k
    F = Tf.shape[0]
    Gf = np.zeros((F, 16 ** k, 16 ** k))
    idx = np.array([[_ab_index(k, A, B) for B in range(nP)] for A in range(nP)])  # (A, B) -> pair-major
    for f in range(F):
        E = np.zeros((16 ** k, 16 ** k))
        for A in range(nP):
            E[np.ix_(idx[A], idx[A])] = Tf[f]
        Gf[f] = Lk @ E
    return tables_from_pair_ptms(Gf, k, f"one_hot_k{k}[{dev.name}]", physical_per_logical=2 ** k / k,
                                 extra_gates=counts)


# ------------------------------------------------------------------------------------------------ real qubit choice

def pair_devices_from_backend(fake_name, n_pairs=None, readout="raw"):
    """Per-pair Device parameters for a real chip: every coupler (q, q') of the qiskit-ibm-runtime calibration snapshot
    `fake_name` (e.g. "FakePittsburgh") gets its own Device: the coupler's two-qubit error, and the mean over q, q' of the
    SX error, readout flips and T1, T2 (the noise model uses one value per pair for these). Couplers reported as broken
    (error >= 0.5) are dropped. Pairs are then chosen greedily, best per-pair rate first, as a matching (no qubit used
    twice): the Bell learner needs only A_i - B_i couplers, not a connected line, because the copies are prepared with
    single-qubit gates. Returns a list of (rate, (q, q'), Device), best first."""
    import warnings
    from qiskit_ibm_runtime import fake_provider as fp
    warnings.filterwarnings("ignore")
    b = getattr(fp, fake_name)()
    t = b.target
    two = [o for o in ("cz", "ecr", "cx") if o in t.operation_names][0]
    props = b.properties()
    qp = t.qubit_properties

    def q_err(i, name):
        try:
            return props.qubit_property(i, name)[0]
        except Exception:
            return None

    sx = {qs[0]: p.error for qs, p in t["sx"].items() if p is not None}
    seen, cands = set(), []
    for qs, p in t[two].items():
        if p is None or p.error is None or p.error >= 0.5:
            continue
        key = tuple(sorted(qs))
        if key in seen:
            continue
        seen.add(key)
        a, c = key
        vals = [q_err(i, "prob_meas1_prep0") for i in key] + [q_err(i, "prob_meas0_prep1") for i in key]
        if any(v is None for v in vals) or qp[a] is None or qp[c] is None or not (qp[a].t1 and qp[c].t1 and
                                                                                  qp[a].t2 and qp[c].t2):
            continue
        T1 = 2 / (1 / qp[a].t1 + 1 / qp[c].t1)
        T2 = min(2 / (1 / qp[a].t2 + 1 / qp[c].t2), 2 * T1)
        dev = Device(f"{b.name}:{a}-{c}", two, (sx.get(a, 3e-4) + sx.get(c, 3e-4)) / 2, p.error,
                     min((vals[0] + vals[1]) / 2, 0.5), min((vals[2] + vals[3]) / 2, 0.5), T1, T2,
                     np.median([x.duration for x in t["sx"].values() if x is not None]), p.duration or 7e-8,
                     f"{b.name} snapshot {props.last_update_date}")
        cands.append((rate_unencoded(dev, 0.0, readout), key, dev))
    cands.sort(key=lambda x: -x[0])
    used, out = set(), []
    for r, key, dev in cands:
        if used & set(key):
            continue
        used |= set(key)
        out.append((r, key, dev))
        if n_pairs is not None and len(out) == n_pairs:
            break
    return out


class HeteroBellTwoCopy(HardwareBellTwoCopy):
    """Unencoded learner with a different pair channel at every qubit position (real, non-uniform chips)."""

    def __init__(self, tables_per_position, name="hw_hetero"):
        super().__init__(tables_per_position[0], name=name)
        self.Gs = np.stack([tb.G for tb in tables_per_position])  # (n, F=1, 4, 4, 4)

    def expect(self, qb, pb, a):
        n = qb.shape[1]
        if n > self.Gs.shape[0]:
            raise ValueError("not enough pair tables for this n")
        coef = [np.ones_like(a), a, a, a * a]
        pos = np.arange(n)[None, :]
        out = 0
        for t in range(4):
            vals = self.Gs[pos, 0, qb, pb, t]  # (T, n)
            out = out + coef[t] * np.prod(vals, axis=1)
        return out[:, None]

    def rate(self):
        return float(np.mean([HardwareBellTwoCopy(BlockTables(G, 1, "p")).rate() for G in self.Gs]))
