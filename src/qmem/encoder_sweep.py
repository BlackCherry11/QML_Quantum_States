"""Accuracy curves for the encoded two-copy learner (FlaggedBellTwoCopy), same task and decoder as the other sweeps.

Decoder features per query Q: [plain mean of v_Q, flag-weighted mean of v_Q] (the second is the matched filter
sum_i w_Q(f_i) v_Q,i / N built from the flags and the instrument's conditional signals). The logistic decoder sees the
difference of these between the two queries, no intercept, as in qmem.learner. Hand-written baselines: the plain mean
(ignores the flags, what study 1 used) and the weighted mean.
"""
import numpy as np

from .learner import LogisticDecoder
from .paulis import random_pauli_pair
from .sweep import A_MAG, snapshot_grid


def draw_experiments(proto, n, T, rng, a_mag=A_MAG, pair_sampler=random_pauli_pair):
    """Random (P, R, a) for T experiments and their exact outcome table (independent of the number of copies)."""
    P, R = pair_sampler(n, T, rng)
    a = a_mag * rng.choice([-1.0, 1.0], size=T)
    return P, R, a, proto.exact_table(a, P, R)


def run_cell(proto, n, n_snap, rng, t_train, t_test, experiments=None):
    """experiments: optional output of draw_experiments. Reusing it along one accuracy curve keeps the same unknown
    Paulis at every copy budget (fresh measurement data each time) and saves recomputing the exact table."""
    T = t_train + t_test
    P, R, a, table = experiments if experiments is not None else draw_experiments(proto, n, T, rng)
    s = proto.simulate_flagged(n, n_snap, a, P, R, rng, table=table)
    fp = np.stack([s["p_plain"], s["p_w"]], 1) / n_snap
    fr = np.stack([s["r_plain"], s["r_w"]], 1) / n_snap
    swap = rng.random(T) < 0.5
    X = np.where(swap[:, None], fr - fp, fp - fr)
    y = (~swap).astype(int)
    tr, te = slice(0, t_train), slice(t_train, T)
    dec = LogisticDecoder().fit(X[tr], y[tr])
    acc_learned = float(np.mean(dec.decide(X[te], rng) == y[te]))
    out = [acc_learned]
    for col in (0, 1):
        d = X[te, col]
        coin = rng.random(len(d)) < 0.5
        out.append(float(np.mean(np.where(d == 0, coin, d > 0) == y[te])))
    return out  # learned, plain mean, weighted mean


def bracketed_curve(proto, n, rng, t_train=2000, t_test=3000, max_copies_exp=15, lo_acc=0.6, hi_acc=0.95, coarse=4):
    """Walk the copies grid coarsely until the learned accuracy passes hi_acc, then fill in the fine grid around
    the 0.6 to 0.95 region (where copies_needed interpolates)."""
    cps = proto.copies_per_snapshot
    grid = snapshot_grid(int(2 ** (n + max_copies_exp)) // cps)
    done = {}
    exps = draw_experiments(proto, n, t_train + t_test, rng)

    def cell(i):
        if i not in done:
            done[i] = (int(grid[i]) * cps, *run_cell(proto, n, int(grid[i]), rng, t_train, t_test, exps))
        return done[i]

    idx = list(range(0, len(grid), coarse))
    if idx[-1] != len(grid) - 1:
        idx.append(len(grid) - 1)
    last_low, first_high = 0, len(grid) - 1
    for i in idx:
        r = cell(i)
        if r[1] < lo_acc:
            last_low = i
        if r[1] >= hi_acc:
            first_high = i
            break
    for i in range(last_low, first_high + 1):
        cell(i)
    return [done[i] for i in sorted(done)]
