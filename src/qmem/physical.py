"""Quantum states from physical spin-chain sources, and the learners' data on them.

The earlier studies used the paper's synthetic states rho = (I + a P)/2^n. Here the copies come from small spin-chain
experiments instead (ground states and quenches, exact statevector), and the two learning tasks are posed on them:

Task A, strong correlator. Given copies of an unknown chain state and two candidate Pauli strings of the same weight,
say which one is a strong correlation of the state (|<Q>| >= 0.5) and which one is not (|<Q>| <= 0.1).

Task B, entanglement phase. Given copies of an unknown chain state, say whether its half chain is weakly entangled
(ground state, area law) or strongly entangled (late-time quench, volume law). The label is physical: the half-chain
Renyi-2 entropy.

Everything the learners see depends on the state only through its Pauli expectation vector alpha_Q = <psi|Q|psi>
(all 4^n of them, computed exactly), so each protocol has an exact per-snapshot law:

* Bell (two copies): v_Q in {+-1} is the eigenvalue of Q x Q on the Bell outcome. With a channel Lambda on every pair
  (memory noise on the stored copy, or the IBM gate/readout model of qmem.hardware), the 16 x 16 PTM gives
      E[v_Q] = sum_{S,T} alpha_S alpha_T prod_i Lambda[Q_i Q_i, S_i T_i],
  a bilinear form alpha^T (M_{Q_1} x ... x M_{Q_n}) alpha with 4 x 4 blocks M_q = Lambda[5 q, :].reshape(4, 4).
  The noiseless case is E[v_Q] = alpha_Q^2. The swap test on a block A is f_A = prod_{i in A} (1 + v_X + v_Y + v_Z)_i / 2
  (+-1, the swap eigenvalue), E[f_A] = alpha^T (x_i W_i) alpha with W = (M_I + M_X + M_Y + M_Z) / 2 on A and M_I off A,
  which is tr(rho_A sigma_A) without noise.
* Clifford shadows (one copy): conditional on C Q C^dag being Z-type, the readout is +-1 with mean alpha_Q, and the
  joint law with a second query R is fixed by alpha_P, alpha_R and the expectation of P R (phase included).
* Pauli shadows (one copy): a query is read out when the random local bases match it on its support (3^-weight).
* Local randomized measurements (one copy, Brydges et al. 2019 / classical shadows): N_U random Pauli bases on the
  half chain, N_M shots each, purity from the unbiased per-basis estimator. Used for task B.
"""
import functools

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import eigsh, expm_multiply

from .protocols import Stats, _pauli_product

SX = sp.csr_matrix(np.array([[0, 1], [1, 0]], dtype=complex))
SY = sp.csr_matrix(np.array([[0, -1j], [1j, 0]]))
SZ = sp.csr_matrix(np.diag([1.0 + 0j, -1.0]))
PAULI_DENSE = [np.eye(2, dtype=complex), np.array([[0, 1], [1, 0]], dtype=complex),
               np.array([[0, -1j], [1j, 0]]), np.diag([1.0 + 0j, -1.0])]


# ------------------------------------------------------------------------------------------------ Hamiltonians

def _site_op(op, i, n):
    return sp.kron(sp.kron(sp.identity(2 ** i, format="csr"), op), sp.identity(2 ** (n - i - 1), format="csr"),
                   format="csr")


@functools.lru_cache(maxsize=None)
def _site_ops(n):
    return ([_site_op(SX, i, n) for i in range(n)], [_site_op(SY, i, n) for i in range(n)],
            [_site_op(SZ, i, n) for i in range(n)])


def tfim(n, h, g=0.0):
    """H = -sum Z_i Z_{i+1} - h sum X_i - g sum Z_i, open chain."""
    X, _, Z = _site_ops(n)
    H = sum(-Z[i] @ Z[i + 1] for i in range(n - 1)) - h * sum(X) - g * sum(Z)
    return H.tocsr()


def xxz(n, delta, fields=None):
    """H = sum (X X + Y Y + delta Z Z) + sum_i f_i Z_i, open chain."""
    X, Y, Z = _site_ops(n)
    H = sum(X[i] @ X[i + 1] + Y[i] @ Y[i + 1] + delta * Z[i] @ Z[i + 1] for i in range(n - 1))
    if fields is not None:
        H = H + sum(f * Z[i] for i, f in enumerate(fields))
    return H.tocsr()


def mixed_field_ising(n, hx=0.9045, hz=0.809, J=1.0):
    """Chaotic Ising chain (Banuls, Cirac, Hastings 2011 parameters): H = J sum Z Z + hx sum X + hz sum Z."""
    X, _, Z = _site_ops(n)
    return (J * sum(Z[i] @ Z[i + 1] for i in range(n - 1)) + hx * sum(X) + hz * sum(Z)).tocsr()


def ground_state(H, seed=0):
    v0 = np.random.default_rng(seed).normal(size=H.shape[0]).astype(complex)
    w, v = eigsh(H, k=1, which="SA", v0=v0, tol=1e-10)
    psi = v[:, 0]
    return _fix_phase(psi)


def quench(H, psi0, t):
    return expm_multiply(-1j * t * H, psi0)


def product_state(bits):
    psi = np.zeros(2 ** len(bits), dtype=complex)
    psi[int("".join(map(str, bits)), 2)] = 1.0
    return psi


def _fix_phase(psi):
    k = np.argmax(np.abs(psi))
    return psi * np.exp(-1j * np.angle(psi[k]))


# ------------------------------------------------------------------------------------------------ Pauli vectors

# A[p, r, c] = sigma_p[c, r], so alpha_p = sum_{r,c} A[p, r, c] rho[r, c] = tr(sigma_p rho) on one qubit
_A = np.array([P.T for P in PAULI_DENSE])


def pauli_vector(psi_or_rho):
    """alpha[Q] = tr(Q rho) for every Pauli string Q, as an array of shape (4,) * n (qubit 0 first, codes 0=I,1=X,2=Y,3=Z).
    Accepts a statevector (2^n,) or a density matrix (2^n, 2^n)."""
    x = np.asarray(psi_or_rho)
    rho = np.outer(x, x.conj()) if x.ndim == 1 else x
    d = rho.shape[0]
    n = int(round(np.log2(d)))
    t = rho.reshape([2] * (2 * n))
    t = t.transpose([a for i in range(n) for a in (i, n + i)]).reshape([4] * n)
    A = _A.reshape(4, 4)
    for i in range(n):
        t = np.moveaxis(np.tensordot(A, t, axes=([1], [i])), 0, i)
    return np.real(t)


def codes_to_index(Q):
    n = Q.shape[-1]
    return (Q * (4 ** np.arange(n - 1, -1, -1))).sum(-1)


def index_to_codes(idx, n):
    idx = np.asarray(idx)
    return (idx[..., None] // (4 ** np.arange(n - 1, -1, -1))) % 4


def product_phase(P, R):
    """Real coefficient c with P R = c S for commuting P, R (S = per-qubit product code); 0 where P, R anticommute."""
    S, clash = _pauli_product(P, R)
    # per-qubit phase of p r: XY = iZ, YZ = iX, ZX = iY and the reverse order gives -i
    cyc = {(1, 2): 1, (2, 3): 1, (3, 1): 1, (2, 1): -1, (3, 2): -1, (1, 3): -1}
    ph = np.zeros(P.shape, dtype=int)  # exponent of i
    for (p, r), e in cyc.items():
        ph += e * ((P == p) & (R == r))
    tot = ph.sum(1) % 4
    commute = clash % 2 == 0
    return S, np.where(commute, np.where(tot == 0, 1.0, np.where(tot == 2, -1.0, 0.0)), 0.0)


# ------------------------------------------------------------------------------------------------ noisy Bell moments

def bell_blocks(L):
    """M[q] = Lambda[5 q, :].reshape(4, 4): the (S, T) coefficients of the measured Q x Q on one pair."""
    return np.stack([L[5 * q].reshape(4, 4) for q in range(4)])


def bilinear(alpha, blocks_per_site):
    """alpha^T (B_0 x B_1 x ... x B_{n-1}) alpha for one list of 4x4 blocks."""
    t = alpha
    for i, B in enumerate(blocks_per_site):
        t = np.moveaxis(np.tensordot(B, t, axes=([1], [i])), 0, i)
    return float(np.sum(alpha * t))


def bell_expectations(alpha, Qs, L=None):
    """E[v_Q] for a batch of query codes Qs (m, n) on the state with Pauli vector alpha, through pair channel L
    (16 x 16 PTM, None = noiseless)."""
    if L is None:
        return alpha.reshape(-1)[codes_to_index(Qs)] ** 2
    M = bell_blocks(L)
    return np.array([bilinear(alpha, [M[q] for q in Q]) for Q in Qs])


def swap_expectation(alpha, sites, L=None):
    """E[f_A], f_A = +-1 swap-test value on the block `sites`, through pair channel L (None = noiseless)."""
    n = alpha.ndim
    if L is None:
        L = np.eye(16)
    M = bell_blocks(L)
    W = M.sum(0) / 2
    return bilinear(alpha, [W if i in sites else M[0] for i in range(n)])


def memory_pair_channel(single_qubit_ptm):
    """Pair PTM for a noiseless fresh copy A and a stored copy B that went through a single-qubit channel (index 4a+b)."""
    return np.kron(np.eye(4), single_qubit_ptm)


# ------------------------------------------------------------------------------------------------ task A data

def _joint_pm1(n_snap, m1, m2, m12, rng):
    """N i.i.d. pairs (x, y) of +-1 variables with E x = m1, E y = m2, E xy = m12; returns (sum x, sum y)."""
    probs = np.stack([1 + m1 + m2 + m12, 1 + m1 - m2 - m12, 1 - m1 + m2 - m12, 1 - m1 - m2 + m12], 1) / 4
    probs = np.clip(probs, 0, None)
    probs /= probs.sum(1, keepdims=True)
    c = rng.multinomial(np.broadcast_to(n_snap, (len(m1),)), probs)
    return (c[:, 0] + c[:, 1] - c[:, 2] - c[:, 3]).astype(float), (c[:, 0] - c[:, 1] + c[:, 2] - c[:, 3]).astype(float)


class TaskData:
    """Trials of task A: for each trial the true strong Pauli P, the decoy R, and the moments every protocol needs."""

    def __init__(self, n, P, R, aP, aR, aS, bell_moments):
        self.n, self.P, self.R = n, P, R
        self.aP, self.aR, self.aS = aP, aR, aS   # alpha_P, alpha_R, c * alpha_S with P R = c S (0 if anticommuting)
        self.bell = bell_moments                 # dict label -> (E v_P, E v_R, E v_P v_R)

    def __len__(self):
        return len(self.aP)


class PhysBell:
    copies_per_snapshot = 2

    def __init__(self, label):
        self.label = label
        self.name = f"bell[{label}]"

    def simulate(self, d: TaskData, n_snap, rng):
        mp, mr, mpr = d.bell[self.label]
        s1p, s1r = _joint_pm1(n_snap, mp, mr, mpr, rng)
        one = np.full(len(d), float(n_snap))
        return Stats(s1p, one, s1r, one.copy(), n_snap)


class PhysClifford:
    """Global random Clifford, Z readout, one copy per snapshot (classical shadows)."""
    copies_per_snapshot = 1
    name = "clifford_shadow"

    def simulate(self, d: TaskData, n_snap, rng):
        n, T = d.n, len(d)
        D, m, K = 2.0 ** n + 1, 2.0 ** n - 1, 4.0 ** n - 1
        _, clash = _pauli_product(d.P, d.R)
        commute = clash % 2 == 0
        half = 4.0 ** n / 2
        # (C P C^dag, C R C^dag) is uniform over pairs of distinct non-identity Paulis with the same commutation
        pA = np.where(commute, m * (m - 1) / (K * (half - 2)), 0.0)
        pB = np.where(commute, m * (half - 2 - (m - 1)) / (K * (half - 2)), m / K)
        pr = np.clip(np.stack([pA, pB, pB, 1 - pA - 2 * pB], 1), 0, None)
        cnt = rng.multinomial(n_snap, pr / pr.sum(1, keepdims=True))
        nA, nB, nC = cnt[:, 0], cnt[:, 1], cnt[:, 2]
        xa, ya = _joint_pm1(nA, d.aP, d.aR, d.aS, rng)
        kB = rng.binomial(nB, np.clip((1 + d.aP) / 2, 0, 1))
        kC = rng.binomial(nC, np.clip((1 + d.aR) / 2, 0, 1))
        s1p = D * (xa + 2 * kB - nB)
        s1r = D * (ya + 2 * kC - nC)
        return Stats(s1p, (nA + nB) * D * D, s1r, (nA + nC) * D * D, n_snap)


class PhysPauli:
    """Random single-qubit Pauli bases, one copy per snapshot."""
    copies_per_snapshot = 1
    name = "pauli_shadow"

    def simulate(self, d: TaskData, n_snap, rng):
        P, R = d.P, d.R
        wP, wR = (P != 0).sum(1), (R != 0).sum(1)
        clash = ((P != 0) & (R != 0) & (P != R)).sum(1) > 0
        union = ((P != 0) | (R != 0)).sum(1)
        pA, pR = 3.0 ** -wP, 3.0 ** -wR
        pAB = np.where(clash, 0.0, 3.0 ** -union)
        nAB = rng.binomial(n_snap, pAB)
        rem = n_snap - nAB
        nPo = rng.binomial(rem, np.clip((pA - pAB) / (1 - pAB), 0, 1))
        nRo = rng.binomial(rem - nPo, np.clip((pR - pAB) / (1 - pA), 0, 1))
        # qubit-wise commuting P, R: P R = S exactly, so E[xy] = alpha_S (d.aS has coefficient +1 then)
        xa, ya = _joint_pm1(nAB, d.aP, d.aR, np.where(clash, 0.0, d.aS), rng)
        kP = rng.binomial(nPo, np.clip((1 + d.aP) / 2, 0, 1))
        kR = rng.binomial(nRo, np.clip((1 + d.aR) / 2, 0, 1))
        mP, mR = 3.0 ** wP, 3.0 ** wR
        nP, nR = nAB + nPo, nAB + nRo
        return Stats(mP * (xa + 2 * kP - nPo), nP * mP * mP, mR * (ya + 2 * kR - nRo), nR * mR * mR, n_snap)


def apply_single_qubit_ptm(alpha, T):
    """Pauli vector of E(rho) when the single-qubit channel with PTM T acts on every qubit."""
    t = alpha
    for i in range(alpha.ndim):
        t = np.moveaxis(np.tensordot(T, t, axes=([1], [i])), 0, i)
    return t


# ------------------------------------------------------------------------------------------------ task B helpers

def half_chain_alpha(psi, k):
    """Pauli vector (4,) * k of the reduced state of the first k qubits."""
    m = psi.reshape(2 ** k, -1)
    return pauli_vector(m @ m.conj().T)


def basis_probabilities(alpha_A):
    """Outcome distributions of all 3^k local Pauli bases on the k-qubit state with Pauli vector alpha_A.
    Returns (3^k, 2^k): row b (base 3, qubit 0 most significant; 0=X, 1=Y, 2=Z), column s (bit string, qubit 0 first).
    p(s | b) = 2^-k sum_{Q compatible with b} alpha_Q prod_i (-1)^{s_i [Q_i != I]}."""
    k = alpha_A.ndim
    G = np.zeros((3, 2, 4))
    for b in range(3):
        for s in range(2):
            G[b, s, 0] = 0.5
            G[b, s, b + 1] = 0.5 * (-1) ** s
    t = alpha_A
    for i in range(k):
        t = np.tensordot(G, t, axes=([2], [2 * i]))  # new axes (b, s) at front
        t = np.moveaxis(t, (0, 1), (2 * i, 2 * i + 1))
    t = t.transpose([2 * i for i in range(k)] + [2 * i + 1 for i in range(k)])
    p = np.clip(t.reshape(3 ** k, 2 ** k), 0, None)
    return p / p.sum(1, keepdims=True)


_POP = np.array([bin(i).count("1") for i in range(1 << 16)])


def rm_purity_estimates(probs, k, n_u, n_m, reps, rng, chunk=1 << 17):
    """Brydges et al. (Science 2019) purity estimator from n_u random local Pauli bases with n_m shots each,
    for `reps` independent experiments. Returns (reps,) estimates of tr(rho_A^2) (unbiased).
    Per basis: X = sum_{i != j} K(s_i, s_j) / (n_m (n_m - 1)), K(s, s') = 2^k (-2)^(-hamming(s, s'))."""
    nb, ds = probs.shape
    B = reps * n_u
    est = np.empty(B)
    cdf_all = np.cumsum(probs, 1)
    cdf_all[:, -1] = 1.0 + 1e-12
    use_pairs = n_m * n_m <= 2 * k * ds
    ker = np.array([[2.0, -1.0], [-1.0, 2.0]])
    for lo in range(0, B, chunk):
        hi = min(B, lo + chunk)
        m = hi - lo
        b = rng.integers(0, nb, m)
        off = np.arange(m)[:, None] * 2.0
        u = rng.random((m, n_m))
        s = np.searchsorted((cdf_all[b] + off).ravel(), (u + off).ravel(), side="right").reshape(m, n_m) - \
            np.arange(m)[:, None] * ds
        s = np.clip(s, 0, ds - 1)
        if use_pairs:
            d = _POP[s[:, :, None] ^ s[:, None, :]]
            tot = ((2.0 ** k) * (-2.0) ** (-d.astype(float))).sum((1, 2))
        else:
            c = np.zeros((m, ds))
            np.add.at(c, (np.repeat(np.arange(m), n_m), s.ravel()), 1.0)
            t = c.reshape([m] + [2] * k)
            for i in range(k):
                t = np.moveaxis(np.tensordot(ker, t, axes=([1], [i + 1])), 0, i + 1)
            tot = (t.reshape(m, ds) * c).sum(1)
        est[lo:hi] = (tot - n_m * 2.0 ** k) / (n_m * (n_m - 1))
    return est.reshape(reps, n_u).mean(1)
