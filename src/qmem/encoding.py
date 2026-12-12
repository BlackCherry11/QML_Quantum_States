"""Encoders and decoders that protect the stored copy, written as flagged instruments.

Setting. The stored copy of rho = (I + a P)/2^n is split into blocks of k logical qubits. Each block is encoded
with a unitary `U` on k data qubits plus m ancillas prepared in |0>, every physical qubit goes through amplitude
damping with decay probability gamma, then a decoder unitary `V` is applied and the m ancillas are measured in the
computational basis. The ancilla outcome f is a classical flag that the learner sees. The k data qubits go on to the
Bell measurement against the fresh (unencoded, noiseless) copy.

Per block and flag this gives a trace-non-increasing map N_f with (unnormalised) Pauli transfer table

    T_f[i, j] = tr(sigma_i N_f(sigma_j)) / 2^k,   i, j over the 4^k Pauli strings of the block,

so that for a block input (I + a sigma)/2^k:  prob(f) = T_f[0, 0] + a T_f[0, sigma]  and
tr(Q N_f(rho)) = T_f[Q, 0] + a T_f[Q, sigma]. No encoding is k = 1, m = 0, a single flag, T = PTM of the channel.

Figure of merit. Conditioned on flag f, a Bell snapshot carries signal c_f(Q) = T_f[Q, Q] / T_f[0, 0] about Q, and
the information it adds for small signals is p_f c_f(Q)^2. Summed over flags,

    mu_Q = sum_f T_f[Q, Q]^2 / T_f[0, 0]        (mu_I = 1, mu_Q <= 1).

For a random Pauli on n qubits these factors multiply over blocks, so the copies the two-copy learner needs grow like
2^(-r n) with the per-qubit rate

    r = (1/k) E_{Q uniform over the 4^k block Paulis} [log2 mu_Q].

The best single-copy learner (Clifford shadows) needs about 2^n copies, so the advantage survives while r > -1.
For bare amplitude damping r = log2(1 - gamma), which reproduces the gamma = 0.5 threshold found in study 1.
"""
import itertools
from dataclasses import dataclass

import numpy as np

PM = [np.eye(2, dtype=complex), np.array([[0, 1], [1, 0]], dtype=complex),
      np.array([[0, -1j], [1j, 0]]), np.diag([1.0 + 0j, -1.0])]


def kron_all(ms):
    out = np.eye(1, dtype=complex)
    for m in ms:
        out = np.kron(out, m)
    return out


def pauli_strings(k):
    """All 4^k Pauli strings on k qubits, index = base-4 number of the codes (first qubit most significant)."""
    return [kron_all([PM[c] for c in codes]) for codes in itertools.product(range(4), repeat=k)]


def ad_kraus(gamma):
    g = float(gamma)
    return [np.array([[1, 0], [0, np.sqrt(1 - g)]], dtype=complex), np.array([[0, np.sqrt(g)], [0, 0]], dtype=complex)]


def ad_all_qubits(q, gamma):
    """Kraus operators of amplitude damping on each of q qubits (2^q operators)."""
    ks = ad_kraus(gamma)
    return [kron_all([ks[i] for i in idx]) for idx in itertools.product(range(2), repeat=q)]


def unitary_from_params(theta, d):
    """exp(iH) for a Hermitian H built from d^2 real parameters (complete parametrisation of U(d))."""
    theta = np.asarray(theta, float)
    H = np.zeros((d, d), complex)
    iu = np.triu_indices(d, 1)
    nu = len(iu[0])
    H[np.diag_indices(d)] = theta[:d]
    H[iu] = theta[d:d + nu] + 1j * theta[d + nu:d + 2 * nu]
    H = H + np.triu(H, 1).conj().T
    w, v = np.linalg.eigh(H)
    return (v * np.exp(1j * w)) @ v.conj().T


@dataclass
class Instrument:
    """Flagged block channel: tables T of shape (F, 4^k, 4^k), block size k, and bookkeeping."""
    T: np.ndarray
    k: int
    label: str
    ancillas_per_block: int = 0

    @property
    def flags(self):
        return self.T.shape[0]

    def mu(self):
        """Information factor mu_Q for every block Pauli Q (length 4^k, mu_I = 1)."""
        d = np.einsum("fqq->fq", self.T)
        p0 = self.T[:, 0, 0][:, None]
        with np.errstate(divide="ignore", invalid="ignore"):
            r = np.where(p0 > 1e-14, d ** 2 / p0, 0.0)
        return r.sum(0)

    def rate(self):
        """Per-qubit rate r = (1/k) mean_Q log2 mu_Q. Advantage over single-copy learners needs r > -1."""
        mu = np.clip(self.mu(), 1e-300, None)
        return float(np.mean(np.log2(mu)) / self.k)

    def signal(self):
        """Conditional signal c_f(Q) = T_f[Q, Q] / T_f[0, 0], shape (F, 4^k); 0 for flags that never occur."""
        d = np.einsum("fqq->fq", self.T)
        p0 = self.T[:, 0, 0][:, None]
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.where(p0 > 1e-14, d / p0, 0.0)

    def merged(self):
        """The same encoder with the flags thrown away (decoder discards the ancillas)."""
        return Instrument(self.T.sum(0, keepdims=True), self.k, self.label + "_noflag", self.ancillas_per_block)


def depolarizing_all_qubits(q, p):
    """Kraus operators of single-qubit depolarizing noise rho -> (1 - p) rho + p I/2 (X, Y, Z each with probability p/4) on q qubits."""
    ks = [np.sqrt(1 - 3 * p / 4) * PM[0]] + [np.sqrt(p / 4) * PM[i] for i in (1, 2, 3)]
    return [kron_all([ks[i] for i in idx]) for idx in itertools.product(range(4), repeat=q)]


def instrument_tables(U, V, k, m, gamma, p_gate=0.0):
    """T_f for encoder U and decoder V on k data + m ancilla qubits (data first), AD(gamma) on all k + m qubits.

    p_gate > 0 models imperfect encoding and decoding circuits: depolarizing noise of strength p_gate on every
    physical qubit right after the encoder and right after the decoder (before the ancilla readout).
    """
    q = k + m
    d, da = 2 ** q, 2 ** m
    paulis = pauli_strings(k)
    anc0 = np.zeros((da, da), complex)
    anc0[0, 0] = 1
    kraus = ad_all_qubits(q, gamma)
    dep = depolarizing_all_qubits(q, p_gate) if p_gate > 0 else None
    T = np.zeros((da, 4 ** k, 4 ** k))
    for j, s in enumerate(paulis):
        x = U @ np.kron(s, anc0) @ U.conj().T
        if dep is not None:
            x = sum(K @ x @ K.conj().T for K in dep)
        x = sum(K @ x @ K.conj().T for K in kraus)
        x = V @ x @ V.conj().T
        if dep is not None:
            x = sum(K @ x @ K.conj().T for K in dep)
        x = x.reshape(2 ** k, da, 2 ** k, da)
        for f in range(da):
            blk = x[:, f, :, f]
            for i, s2 in enumerate(paulis):
                T[f, i, j] = np.real(np.trace(s2 @ blk)) / 2 ** k
    return T


def bare(gamma):
    return Instrument(instrument_tables(np.eye(2), np.eye(2), 1, 0, gamma), 1, "none", 0)


def _cnot(n, c, t):
    d = 2 ** n
    M = np.zeros((d, d), complex)
    for b in range(d):
        bits = [(b >> (n - 1 - i)) & 1 for i in range(n)]
        if bits[c]:
            bits[t] ^= 1
        M[int("".join(map(str, bits)), 2), b] = 1
    return M


def repetition(gamma, p_gate=0.0):
    """Two-qubit bit-flip repetition code |0> -> |00>, |1> -> |11>; flag = ZZ parity (decay of one excitation)."""
    U = _cnot(2, 0, 1)
    return Instrument(instrument_tables(U, U, 1, 1, gamma, p_gate), 1, "repetition", 1)


def dual_rail(gamma, p_gate=0.0):
    """Dual-rail encoding |0> -> |01>, |1> -> |10>. A decay leaves |00>, outside the code, so it is flagged (erasure)."""
    Xa = np.kron(np.eye(2), PM[1])
    U = _cnot(2, 0, 1) @ Xa
    return Instrument(instrument_tables(U, U.conj().T, 1, 1, gamma, p_gate), 1, "dual_rail", 1)


def code_422_unitary():
    """Unitary on 2 logical + 2 ancilla qubits mapping |l1 l2>|s> to E_s |l1 l2>_L of the [[4,2,2]] code.

    Codewords: |00>_L = |0000>+|1111>, |01>_L = |0011>+|1100>, |10>_L = |0101>+|1010>, |11>_L = |0110>+|1001>.
    Syndrome s labels the error E_s in {I, X1, Z1, X1 Z1}, so measuring the ancillas after U^dag is the
    measurement of the stabilisers XXXX and ZZZZ (error detection).
    """
    def ket(bits):
        v = np.zeros(16, complex)
        v[int(bits, 2)] = 1
        return v

    words = {(0, 0): ("0000", "1111"), (0, 1): ("0011", "1100"), (1, 0): ("0101", "1010"), (1, 1): ("0110", "1001")}
    errs = [np.eye(16), kron_all([PM[1], PM[0], PM[0], PM[0]]), kron_all([PM[3], PM[0], PM[0], PM[0]]),
            kron_all([PM[1] @ PM[3], PM[0], PM[0], PM[0]])]
    U = np.zeros((16, 16), complex)
    for (l1, l2), (b1, b2) in words.items():
        cw = (ket(b1) + ket(b2)) / np.sqrt(2)
        for s in range(4):
            U[:, (l1 * 2 + l2) * 4 + s] = errs[s] @ cw
    return U


def code_422(gamma, p_gate=0.0):
    U = code_422_unitary()
    return Instrument(instrument_tables(U, U.conj().T, 2, 2, gamma, p_gate), 2, "code_422", 1)


# ---- trained encoder / decoder ---------------------------------------------------------------------------------

def trained_instrument(theta, gamma, m, k=1, p_gate=0.0):
    d = 2 ** (k + m)
    n = d * d
    U = unitary_from_params(theta[:n], d)
    V = unitary_from_params(theta[n:2 * n], d)
    return Instrument(instrument_tables(U, V, k, m, gamma, p_gate), k, f"trained_k{k}m{m}", m / k)


def train_encoder(gamma, m, k=1, restarts=8, seed=0, flags=True, maxiter=400, init=None):
    """Variationally train encoder U and decoder V (both general unitaries on k + m qubits) to maximise the rate r.

    flags=False trains against the flag-merged instrument (decoder must throw the ancillas away).
    Gradient-based (L-BFGS, finite-difference gradients) with random restarts; returns (best instrument, params, history).
    """
    from scipy.optimize import minimize

    d = 2 ** (k + m)
    npar = 2 * d * d
    rng = np.random.default_rng(seed)

    def loss(th):
        ins = trained_instrument(th, gamma, m, k)
        if not flags:
            ins = ins.merged()
        mu = np.clip(ins.mu(), 1e-12, None)
        return -float(np.mean(np.log2(mu)) / k)

    starts = [rng.normal(0, 1.0, npar) for _ in range(restarts)]
    if init is not None:
        starts = [np.asarray(init, float)] + starts
    best, hist = None, []
    for th0 in starts:
        res = minimize(loss, th0, method="L-BFGS-B", options={"maxiter": maxiter})
        hist.append(-res.fun)
        if best is None or res.fun < best.fun:
            best = res
    ins = trained_instrument(best.x, gamma, m, k)
    if not flags:
        ins = ins.merged()
        ins.label = f"trained_m{m}_noflag"
    return ins, best.x, hist


# ---- single-excitation ("one-hot", multi-rail) codes ---------------------------------------------------------------

def one_hot_unitary(k):
    """Permutation unitary on k data + (2^k - k) ancillas: |l>|0...0> -> the 2^k-qubit basis state with a single 1 at
    position l. Dual-rail is k = 1 (up to relabelling). Decay of the excitation gives |0...0>, which the decoder maps to
    a non-zero ancilla string, so the loss is flagged (an erasure of the whole block)."""
    q = 2 ** k
    m = q - k
    d = 2 ** q
    targets = {l * 2 ** m: 1 << (q - 1 - l) for l in range(2 ** k)}
    used = set(targets.values())
    free = [i for i in range(d) if i not in used]
    srcs = [i for i in range(d) if i not in targets]
    targets.update(zip(srcs, free))
    U = np.zeros((d, d), complex)
    for s, t in targets.items():
        U[t, s] = 1
    return U, m


def one_hot(gamma, k=2, p_gate=0.0):
    """k logical qubits in the single-excitation subspace of 2^k physical qubits (k <= 2 is cheap to tabulate)."""
    U, m = one_hot_unitary(k)
    return Instrument(instrument_tables(U, U.conj().T, k, m, gamma, p_gate), k, f"one_hot_k{k}", m / k)


def one_hot_rate(gamma, k):
    """Closed form: the block is erased (flagged) with probability gamma and otherwise untouched, so mu_Q = 1 - gamma
    for every non-identity block Pauli and r = (1 - 4^-k) log2(1 - gamma) / k."""
    return (1 - 4.0 ** -k) * np.log2(1 - gamma) / k
