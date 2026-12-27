"""Copies a noiseless single-copy learner (random Clifford shadows, likelihood decoder that knows |a|) needs for 70% on the
paper's task: is the hidden Pauli P or R? A snapshot's basis contains a given Pauli with chance 1/(2^n + 1) and then
returns its sign with bias a; the two Paulis are treated as independent, which is accurate for these n.
Usage: python experiments/single_copy_reference.py"""
import numpy as np

A, T = 0.95, 200_000


def loglik(plus, hits):
    """Log-likelihood of `plus` +1 results in `hits`, for an unknown sign of the expectation value +-A."""
    minus = hits - plus
    return np.logaddexp(plus * np.log1p(A) + minus * np.log1p(-A), plus * np.log1p(-A) + minus * np.log1p(A))


def copies70(n, rng):
    p, prev = 1 / (2 ** n + 1), (1, 0.5)
    for m in np.unique(np.round(2 ** np.arange(1, 18, 0.25)).astype(int)):
        hp, hr = rng.binomial(m, p, T), rng.binomial(m, p, T)
        d = loglik(rng.binomial(hp, (1 + A) / 2), hp) - loglik(rng.binomial(hr, 0.5), hr)
        acc = np.where(abs(d) < 1e-12, 0.5, d > 0).mean()
        if acc >= 0.7:
            return prev[0] * (m / prev[0]) ** ((0.7 - prev[1]) / (acc - prev[1]))
        prev = (m, acc)
    return float("inf")


def proven_minimum(n, accuracy=0.7, a=A):
    """Copies any single-copy learner needs, adaptive or not: Huang et al. 2022, Theorem 7, for general a."""
    return (2 ** n + 1) * -np.log(1.5 - accuracy) / (-0.5 * np.log(1 - a ** 2))


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    for n in (2, 4, 8, 16):
        print(f"n = {n}: {copies70(n, rng):.3g} copies, proven minimum {proven_minimum(n):.5g}")
