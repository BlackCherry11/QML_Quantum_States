"""Gradient training of encoder/decoder unitaries with exact gradients (JAX), same objective as encoding.train_encoder.

Loss = -r, the negative per-qubit rate r = (1/k) mean_Q log2 mu_Q, mu_Q = sum_f T_f[Q, Q]^2 / T_f[0, 0]
(see qmem.encoding). Both unitaries are general (exp of a Hermitian generator), so the search space is every
encoder on k data + m ancilla qubits and every decoder followed by a computational-basis ancilla measurement.
Optimised with L-BFGS from several random starts; the best start is kept.
"""
import numpy as np

import jax
import jax.numpy as jnp
from jax.scipy.linalg import expm

from .encoding import ad_all_qubits, depolarizing_all_qubits, pauli_strings, trained_instrument

jax.config.update("jax_enable_x64", True)


def _herm(theta, d):
    iu = np.triu_indices(d, 1)
    nu = len(iu[0])
    H = jnp.zeros((d, d), jnp.complex128)
    H = H.at[np.diag_indices(d)].set(theta[:d])
    H = H.at[iu].set(theta[d:d + nu] + 1j * theta[d + nu:d + 2 * nu])
    return H + jnp.triu(H, 1).conj().T


def make_loss(gamma, k, m, flags=True, p_gate=0.0, kraus=None):
    """kraus: optional Kraus list on all k + m qubits that replaces amplitude damping(gamma) as the storage channel
    (e.g. T1 + dephasing per qubit, qmem.kingston_encoders)."""
    q = k + m
    d, da = 2 ** q, 2 ** m
    S = np.stack(pauli_strings(k))
    anc0 = np.zeros((da, da))
    anc0[0, 0] = 1
    inp = jnp.asarray(np.stack([np.kron(s, anc0) for s in S]))
    Ks = jnp.asarray(np.stack(ad_all_qubits(q, gamma) if kraus is None else kraus))
    Sj = jnp.asarray(S)
    Dk = jnp.asarray(np.stack(depolarizing_all_qubits(q, p_gate))) if p_gate > 0 else None

    def dep(x):
        return x if Dk is None else jnp.einsum("kab,jbc,kdc->jad", Dk, x, Dk.conj())
    n = d * d

    def tables(theta):
        U = expm(1j * _herm(theta[:n], d))
        V = expm(1j * _herm(theta[n:2 * n], d))
        x = dep(U @ inp @ U.conj().T)
        x = jnp.einsum("kab,jbc,kdc->jad", Ks, x, Ks.conj())
        x = dep(V @ x @ V.conj().T)
        x = x.reshape(4 ** k, 2 ** k, da, 2 ** k, da)
        blk = jnp.einsum("jafbf->fjab", x)
        return jnp.real(jnp.einsum("iba,fjab->fij", Sj, blk)) / 2 ** k

    def loss(theta):
        T = tables(theta)
        if not flags:
            T = T.sum(0, keepdims=True)
        dg = jnp.einsum("fqq->fq", T)
        p0 = T[:, 0, 0][:, None]
        mu = jnp.sum(dg ** 2 / jnp.maximum(p0, 1e-12), 0)
        return -jnp.mean(jnp.log2(jnp.maximum(mu, 1e-12))) / k

    return jax.jit(jax.value_and_grad(loss)), n


def train(gamma, k, m, restarts=6, seed=0, maxiter=2000, init=None, flags=True, p_gate=0.0, kraus=None):
    """Returns (instrument, params, restart rates). With kraus given, the returned instrument is still built with
    amplitude damping(gamma); use the params with qmem.kingston_encoders to evaluate under the real channel."""
    from scipy.optimize import minimize

    vg, n = make_loss(gamma, k, m, flags, p_gate, kraus)
    rng = np.random.default_rng(seed)

    def f(th):
        v, g = vg(jnp.asarray(th))
        return float(v), np.asarray(g, float)

    starts = [rng.normal(0, 1.0, 2 * n) for _ in range(restarts)]
    if init is not None:
        starts = [np.asarray(init, float)] + starts
    best, hist = None, []
    for th0 in starts:
        res = minimize(f, th0, jac=True, method="L-BFGS-B", options={"maxiter": maxiter})
        hist.append(-res.fun)
        if best is None or res.fun < best.fun:
            best = res
    ins = trained_instrument(best.x, gamma, m, k, p_gate)
    if not flags:
        ins = ins.merged()
    return ins, best.x, hist
