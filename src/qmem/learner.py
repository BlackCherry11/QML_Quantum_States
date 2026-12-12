"""The trained step: a logistic-regression decoder over per-query statistics of the measurement data.

For each query Q the decoder sees [m, m^2, S2/N^2] where m = S1/N. The model input is the difference
of these features between the two queries (so decision values are odd under swapping the queries)
and there is no intercept. Training on labelled simulated experiments, it has to learn on its own
which statistic is informative for the protocol: the mean for Bell data, the debiased
U-statistic (m^2 minus S2/N^2) for shadow data.
"""
import numpy as np
from sklearn.linear_model import LogisticRegression


def query_features(s1, s2, n_snap):
    m = s1 / n_snap
    return np.stack([m, m ** 2, s2 / n_snap ** 2], axis=-1)


def pair_features(f_q1, f_q2):
    return f_q1 - f_q2


class LogisticDecoder:
    def __init__(self):
        self.model = LogisticRegression(fit_intercept=False, max_iter=2000)
        self.scale = None
        self.coef_ = None

    def fit(self, X, y):
        s = X.std(0)
        self.scale = np.where(s > 0, s, 1.0)
        if np.all(X == 0):
            self.coef_ = np.zeros(X.shape[1])
            return self
        self.model.fit(X / self.scale, y)
        self.coef_ = self.model.coef_[0] / self.scale
        return self

    def decide(self, X, rng):
        """True means 'first query is the true Pauli'. Exact ties are broken at random."""
        d = X @ self.coef_
        coin = rng.random(len(d)) < 0.5
        return np.where(d == 0, coin, d > 0)


def fixed_decide(X, rng, kind):
    """Hand-written estimators. 'mean': larger mean of v. 'ustat': larger unbiased estimate of tr(Q rho)^2."""
    d = X[:, 0] if kind == "mean" else X[:, 1] - X[:, 2]
    coin = rng.random(len(d)) < 0.5
    return np.where(d == 0, coin, d > 0)
