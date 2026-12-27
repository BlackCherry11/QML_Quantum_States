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


class FlaggedBellTwoCopy(Protocol):
    """Two-copy learner whose stored copy is protected by an encoder/decoder (see qmem.encoding.Instrument).

    The stored copy is encoded block by block, decays (amplitude damping on every physical qubit), is decoded, and the
    ancillas are measured, which gives one flag per block. Then the Bell measurement runs against the fresh copy.
    The fresh copy is not noisy, so E[v_R] = E[v_P v_R] = 0 and, given the flags f of all blocks,

        P(f, v_P = x, v_R = y) = (prob(f) + x m_P(f)) / 4,
        prob(f) = prod_b T_{f_b}[0, 0] + a prod_b T_{f_b}[0, P_b],
        m_P(f)  = a (prod_b T_{f_b}[P_b, 0] + a prod_b T_{f_b}[P_b, P_b]),

    with v_R a fair coin independent of v_P. N snapshots are one multinomial draw over the F^(n/k) x 2 outcomes per
    trial, exact in distribution. Checked against a full density-matrix simulation in tests/test_encoding.py.

    For every query Q it returns the plain sum of v_Q (what study 1 used) and the matched-filter sum
    sum_i w_Q(f_i) v_Q,i with w_Q(f) = prod_b c_{f_b}(Q_b), the conditional signal of the flags.
    """
    copies_per_snapshot = 2

    def __init__(self, instrument, name=None):
        self.ins = instrument
        self.name = name or f"flagged_{instrument.label}"
        self.k = instrument.k

    def block_index(self, Q):
        n = Q.shape[1]
        if n % self.k:
            raise ValueError("n must be a multiple of the block size")
        Qb = Q.reshape(Q.shape[0], n // self.k, self.k)
        return (Qb * (4 ** np.arange(self.k - 1, -1, -1))).sum(-1)

    @staticmethod
    def _pattern_product(tab):
        """tab: (T, B, F) -> (T, F^B) products over blocks, pattern index base F with block 0 most significant."""
        T, B, F = tab.shape
        out = np.ones((T, 1))
        for b in range(B):
            out = (out[:, :, None] * tab[:, b, None, :]).reshape(T, -1)
        return out

    def exact_table(self, a, P, R):
        """prob(f), m_P(f), w_P(f), w_R(f), each (T, F^B)."""
        Tt = self.ins.T  # (F, 4^k, 4^k)
        a = np.broadcast_to(np.asarray(a, float), (P.shape[0],))[:, None]
        pb, rb = self.block_index(P), self.block_index(R)
        c = self.ins.signal()  # (F, 4^k)
        g = lambda i, j: np.moveaxis(Tt[:, i, j], 0, -1)  # noqa: E731  -> (T, B, F)
        zero = np.zeros_like(pb)
        prob = self._pattern_product(g(zero, zero)) + a * self._pattern_product(g(zero, pb))
        mp = a * (self._pattern_product(g(pb, zero)) + a * self._pattern_product(g(pb, pb)))
        wp = self._pattern_product(np.moveaxis(c[:, pb], 0, -1))
        wr = self._pattern_product(np.moveaxis(c[:, rb], 0, -1))
        return prob, mp, wp, wr

    def simulate_flagged(self, n, n_snap, a, P, R, rng, table=None):
        """table: optional precomputed exact_table(a, P, R), reused when only n_snap changes."""
        prob, mp, wp, wr = self.exact_table(a, P, R) if table is None else table
        q = np.concatenate([(prob + mp) / 2, (prob - mp) / 2], axis=1)
        q = np.clip(q, 0, None)
        q /= q.sum(1, keepdims=True)
        K = prob.shape[1]
        T = q.shape[0]
        if n_snap < 2 * K:
            # few snapshots: draw each snapshot's outcome directly (inverse CDF), cheaper than a 2K-category multinomial
            cdf = np.cumsum(q, 1)
            cdf[:, -1] = 1.0
            off = np.arange(T)[:, None]
            u = rng.random((T, n_snap))
            idx = np.searchsorted((cdf + off).ravel(), (u + off).ravel(), side="right").reshape(T, n_snap) - off * 2 * K
            idx = np.minimum(idx, 2 * K - 1)
            pat, sgn = idx % K, np.where(idx < K, 1.0, -1.0)
            y = rng.choice([-1.0, 1.0], size=(T, n_snap))
            rows = np.arange(T)[:, None]
            return dict(p_plain=sgn.sum(1), p_w=(wp[rows, pat] * sgn).sum(1), r_plain=y.sum(1),
                        r_w=(wr[rows, pat] * y).sum(1))
        cnt = rng.multinomial(n_snap, q)
        cp, cm = cnt[:, :K], cnt[:, K:]
        nf = cp + cm
        yr = 2 * rng.binomial(nf, 0.5) - nf
        xp = cp - cm
        return dict(p_plain=xp.sum(1).astype(float), p_w=(wp * xp).sum(1), r_plain=yr.sum(1).astype(float),
                    r_w=(wr * yr).sum(1))

    def simulate(self, n, n_snap, a, P, R, rng):
        s = self.simulate_flagged(n, n_snap, a, P, R, rng)
        one = np.full(P.shape[0], float(n_snap))
        return Stats(s["p_plain"], one, s["r_plain"], one.copy(), n_snap)
