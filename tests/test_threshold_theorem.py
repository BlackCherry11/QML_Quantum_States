"""Fast checks of the identities used in docs/threshold_theorem.md (full checks: experiments/check_threshold_theorem.py)."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "experiments"))
import check_threshold_theorem as C  # noqa: E402
from qmem import encoding as E  # noqa: E402


def test_bare_ad_closed_forms():
    for g in (0.2, 0.5, 0.6, 0.8):
        T, k, N = C.scheme("none", g)
        al, be, cr, mu = C.table_factors(T)
        sld, half = C.quantum_factors(N, k)
        assert np.allclose(mu, [1, 1 - g, 1 - g, (1 - g) ** 2])
        q = np.sqrt((1 - g) / (1 + g))
        assert np.allclose(half, [1, q, q, q * q])
        assert np.all(mu <= sld + 1e-12) and np.all(sld <= half + 1e-12)
        assert C.rate(al, 1) <= -1 and C.rate(be, 1) <= -1


def test_erasure_memories_are_tight():
    for g in (0.3, 0.6):
        for name in ("dual_rail", "one_hot"):
            T, k, N = C.scheme(name, g)
            mu = C.table_factors(T)[3]
            half = C.quantum_factors(N, k)[1]
            assert np.allclose(mu[1:], 1 - g) and np.allclose(half[1:], 1 - g)


def test_chi2_identity_small():
    rng = np.random.default_rng(0)
    a = 0.95
    T, k, _ = C.scheme("none", 0.4)
    n, nb = 2, 2
    projs = C.bell_projectors(n)
    paulis = E.pauli_strings(1)
    al, be, cr, mu = C.table_factors(T)

    def dist(idx, amp):
        Q = E.kron_all([paulis[i] for i in idx])
        rho = (np.eye(4) + amp * Q) / 4
        Nr = C.block_apply([T[0], T[0]], 1, 2, rho)
        return np.array([np.trace(np.kron(Nr, rho) @ B).real for B in projs])
    p0 = dist((0, 0), 0.0)
    for idx in ((3, 3), (1, 3), (0, 2), (2, 1)):
        p = dist(idx, a)
        chi = np.sum((p - p0) ** 2 / p0)
        pred = a ** 2 * (np.prod(al[list(idx)]) + np.prod(be[list(idx)]) + 2 * a * np.prod(cr[list(idx)])
                         + a ** 2 * np.prod(mu[list(idx)]))
        assert abs(chi - pred) < 1e-12
