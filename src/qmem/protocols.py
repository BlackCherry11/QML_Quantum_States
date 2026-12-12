"""Measurement protocols that turn copies of the state into per-query sufficient statistics.

State: rho = (I + a P) / 2^n with unknown non-identity Pauli P and a = +-0.95 (`a` may be a per-trial array).
A query is a pair (P, R) of Paulis. The learner will later be told only the unordered pair
and must say which one is the true P, so each protocol returns, for the true Pauli (p) and
for the decoy (r), the sum S1 = sum_i v_i and the sum of squares S2 = sum_i v_i^2 of its
per-snapshot estimates v_i of tr(Q rho) (single-copy protocols) or tr(Q rho)^2 (Bell).

All protocols share the interface of `Protocol`, so a different protocol (for example one that
puts a noise channel on the stored copy) can be added without touching the sweep or the decoder.
"""
from dataclasses import dataclass

import numpy as np

from .paulis import weight, xz_bits


@dataclass
class Stats:
    s1_p: np.ndarray
    s2_p: np.ndarray
    s1_r: np.ndarray
    s2_r: np.ndarray
    n_snap: int


class Protocol:
    name = "base"
    copies_per_snapshot = 1

    def simulate(self, n, n_snap, a, P, R, rng) -> Stats:
        raise NotImplementedError


class BellTwoCopy(Protocol):
    """Quantum-enhanced learner: two copies in memory, Bell-basis measurement on each qubit pair.

    p(b) = (1 + a^2 s_P(b)) / 4^n, and s_Q(b) is an unbiased +-1 estimate of tr(Q rho)^2 / a^2 in
    the sense E[s_P] = a^2, E[s_Q] = 0 for Q != P. Exact explicit sampling (no approximation).
    """
    name = "bell_two_copy"
    copies_per_snapshot = 2

    @staticmethod
    def _exponent(code, u, w):
        qx, qz = xz_bits(code)
        ny = (code == 2).sum(1)
        e = (np.einsum("tn,tkn->tk", qx.astype(np.int16), u.astype(np.int16))
             + np.einsum("tn,tkn->tk", qz.astype(np.int16), w.astype(np.int16)) + ny[:, None])
        return e % 2

    def sample_outcomes(self, n, n_snap, a, P, rng):
        """Bell outcome bits (u, w) of shape (T, N, n); (-1)^u, (-1)^w are the XX and ZZ eigenvalues."""
        T = P.shape[0]
        u = rng.integers(0, 2, (T, n_snap, n), dtype=np.int8)
        w = rng.integers(0, 2, (T, n_snap, n), dtype=np.int8)
        a = np.broadcast_to(np.asarray(a, float), (T,))
        target = (rng.random((T, n_snap)) >= ((1 + a * a) / 2)[:, None]).astype(np.int16)
        e = self._exponent(P, u, w)
        wrong = e != target
        j = (P != 0).argmax(1)
        t_idx, k_idx = np.nonzero(wrong)
        cj = P[t_idx, j[t_idx]]
        uo, wo = u[t_idx, k_idx, j[t_idx]], w[t_idx, k_idx, j[t_idx]]
        r = rng.integers(0, 2, len(t_idx), dtype=np.int8)
        un = np.where(cj == 1, 1 - uo, np.where(cj == 3, r, r))
        wn = np.where(cj == 1, r, np.where(cj == 3, 1 - wo, (uo + wo + 1 + r) % 2))
        u[t_idx, k_idx, j[t_idx]] = un
        w[t_idx, k_idx, j[t_idx]] = wn
        return u, w

    def simulate(self, n, n_snap, a, P, R, rng):
        u, w = self.sample_outcomes(n, n_snap, a, P, rng)
        vp = 1 - 2 * self._exponent(P, u, w)
        vr = 1 - 2 * self._exponent(R, u, w)
        one = np.full(P.shape[0], float(n_snap))
        return Stats(vp.sum(1).astype(float), one, vr.sum(1).astype(float), one.copy(), n_snap)


class CliffordShadow(Protocol):
    """Conventional learner: one copy per snapshot, random Clifford, computational-basis readout.

    By Clifford invariance (P, R) -> (C P C^dag, C R C^dag) is a uniform pair of distinct
    non-identity Paulis with random signs. The estimate (2^n + 1) <x|C Q C^dag|x> is nonzero only
    when C Q C^dag is Z-type. That reduces a snapshot to four categories (P Z-type?, R Z-type?),
    sampled exactly. The reduction is checked against stim in tests/test_validation.py.
    """
    name = "clifford_shadow"
    copies_per_snapshot = 1

    def simulate(self, n, n_snap, a, P, R, rng):
        T = P.shape[0]
        D = 2.0 ** n + 1
        m = 2.0 ** n - 1
        K = 4.0 ** n - 1
        denom = K * (K - 1)
        pA = m * (m - 1) / denom
        pB = m * (K - m) / denom
        cnt = rng.multinomial(n_snap, [pA, pB, pB, max(0.0, 1 - pA - 2 * pB)], size=T)
        nA, nB, nC = cnt[:, 0], cnt[:, 1], cnt[:, 2]
        pplus = (1 + np.broadcast_to(np.asarray(a, float), (T,))) / 2
        nP = nA + nB
        kP = rng.binomial(nP, pplus)
        nR = nA + nC
        kR = rng.binomial(nR, 0.5)
        s1p = D * (2 * kP - nP)
        s1r = D * (2 * kR - nR)
        return Stats(s1p.astype(float), nP * D * D, s1r.astype(float), nR * D * D, n_snap)


class PauliShadow(Protocol):
    """Conventional learner: one copy per snapshot, random single-qubit Pauli bases (3^weight cost)."""
    name = "pauli_shadow"
    copies_per_snapshot = 1

    def simulate(self, n, n_snap, a, P, R, rng):
        wP, wR = weight(P), weight(R)
        clash = ((P != 0) & (R != 0) & (P != R)).sum(1) > 0
        union = ((P != 0) | (R != 0)).sum(1)
        pA, pR = 3.0 ** -wP, 3.0 ** -wR
        pAB = np.where(clash, 0.0, 3.0 ** -union)
        nAB = rng.binomial(n_snap, pAB)
        rem = n_snap - nAB
        nPo = rng.binomial(rem, (pA - pAB) / (1 - pAB))
        rem2 = rem - nPo
        nRo = rng.binomial(rem2, (pR - pAB) / (1 - pA))
        pplus = (1 + np.broadcast_to(np.asarray(a, float), (len(P),))) / 2
        nP, nR = nAB + nPo, nAB + nRo
        kP = rng.binomial(nP, pplus)
        kR = rng.binomial(nR, 0.5)
        mP, mR = 3.0 ** wP, 3.0 ** wR
        return Stats(mP * (2 * kP - nP), nP * mP * mP, mR * (2 * kR - nR), nR * mR * mR, n_snap)


def _pauli_product(P, R):
    """Per-qubit product code S with P R = phase * S, and the number of anticommuting qubit positions."""
    px, pz = xz_bits(P)
    rx, rz = xz_bits(R)
    sx, sz = px ^ rx, pz ^ rz
    S = np.where(sx & sz, 2, np.where(sx, 1, np.where(sz, 3, 0)))
    clash = ((P != 0) & (R != 0) & (P != R)).sum(1)
    return S, clash


class NoisyBellTwoCopy(Protocol):
    """Two-copy learner whose stored copy (or both copies) went through a memory channel before the Bell measurement.

    One snapshot measures every qubit pair of rho_A x rho_B in the Bell basis. The +-1 value
    v_Q(b) = eigenvalue of Q x Q on outcome b has E[v_Q] = tr(rho_A Q) tr(rho_B Q). The learner only uses
    v_P and v_R, and their joint law is fixed by E[v_P], E[v_R] and E[v_P v_R] = (-1)^clash E[v_S]
    with S = P R up to phase. So each snapshot is one of four outcomes with probabilities
    (1 + x E[v_P] + y E[v_R] + x y E[v_P v_R]) / 4, x, y = +-1, and N snapshots are sampled as one
    multinomial draw. This is exact in distribution for the statistics the learner sees and costs
    nothing extra for large N. Checked against an explicit Kraus + Bell-projector simulation in tests.

    noisy = "stored": copy A is the fresh copy, copy B sat in memory (default, the physical setting).
    noisy = "both":   both copies went through the channel.
    """
    copies_per_snapshot = 2

    def __init__(self, channel, noisy="stored", name=None):
        if noisy not in ("stored", "both"):
            raise ValueError(noisy)
        self.channel = channel
        self.noisy = noisy
        self.name = name or f"bell_{noisy}_{channel.label}"

    def coefficients(self, Q, a, P):
        """s_Q = tr(E(rho) Q) for rho = (I + a P)/2^n, vectorised over trials. Q, P: (T, n) codes."""
        T = self.channel.ptm
        unital_part = np.prod(T[Q, 0], axis=1)
        return unital_part + a * np.prod(T[Q, P], axis=1)

    @staticmethod
    def clean_coefficients(Q, a, P):
        return (Q == 0).all(1) * 1.0 + a * (Q == P).all(1)

    def moments(self, a, P, R):
        a = np.broadcast_to(np.asarray(a, float), (P.shape[0],))
        S, clash = _pauli_product(P, R)
        first = self.coefficients if self.noisy == "both" else self.clean_coefficients
        m = [first(Q, a, P) * self.coefficients(Q, a, P) for Q in (P, R, S)]
        m[2] = m[2] * (-1.0) ** clash
        return m

    def simulate(self, n, n_snap, a, P, R, rng):
        mp, mr, mpr = self.moments(a, P, R)
        probs = []
        for x, y in ((1, 1), (1, -1), (-1, 1), (-1, -1)):
            probs.append(1 + x * mp + y * mr + x * y * mpr)
        probs = np.clip(np.stack(probs, 1) / 4, 0, None)
        probs /= probs.sum(1, keepdims=True)
        c = rng.multinomial(n_snap, probs)
        s1p = (c[:, 0] + c[:, 1] - c[:, 2] - c[:, 3]).astype(float)
        s1r = (c[:, 0] - c[:, 1] + c[:, 2] - c[:, 3]).astype(float)
        one = np.full(P.shape[0], float(n_snap))
        return Stats(s1p, one, s1r, one.copy(), n_snap)


PROTOCOLS = {c.name: c() for c in (BellTwoCopy, CliffordShadow, PauliShadow)}
