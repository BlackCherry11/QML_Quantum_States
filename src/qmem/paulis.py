"""Pauli strings as integer code arrays: 0=I, 1=X, 2=Y, 3=Z."""
import numpy as np

I, X, Y, Z = 0, 1, 2, 3


def random_pauli_pair(n, trials, rng):
    """Uniform pairs (P, R) of distinct non-identity n-qubit Paulis, shape (trials, n) each."""
    P = rng.integers(0, 4, (trials, n))
    R = rng.integers(0, 4, (trials, n))

    def bad():
        return (P == 0).all(1) | (R == 0).all(1) | (P == R).all(1)

    m = bad()
    while m.any():
        k = int(m.sum())
        P[m] = rng.integers(0, 4, (k, n))
        R[m] = rng.integers(0, 4, (k, n))
        m = bad()
    return P, R


def xz_bits(code):
    """Symplectic (x, z) bits of Pauli codes: X=(1,0), Y=(1,1), Z=(0,1)."""
    return (code == X) | (code == Y), (code == Y) | (code == Z)


def weight(code):
    return (code != 0).sum(-1)


def random_ztype_pair(n, trials, rng):
    """P uniform over non-identity Z-type Paulis (I/Z only), R uniform over the other non-identity Paulis."""
    P = 3 * rng.integers(0, 2, (trials, n))
    R = rng.integers(0, 4, (trials, n))

    def bad():
        return (P == 0).all(1) | (R == 0).all(1) | (P == R).all(1)

    m = bad()
    while m.any():
        k = int(m.sum())
        P[m] = 3 * rng.integers(0, 2, (k, n))
        R[m] = rng.integers(0, 4, (k, n))
        m = bad()
    return P, R
