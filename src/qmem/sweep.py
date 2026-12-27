"""Accuracy as a function of the number of copies, and the copies needed to reach a target accuracy."""
import numpy as np

from .learner import LogisticDecoder, fixed_decide, pair_features, query_features
from .paulis import random_pauli_pair
from .protocols import PROTOCOLS

A_MAG = 0.95


def snapshot_grid(max_snap):
    k = np.arange(0, 120)
    g = np.unique(np.round(2 ** (k / 2)).astype(int))
    return g[g <= max_snap]


def run_cell(protocol, n, n_snap, rng, t_train, t_test, a_mag=A_MAG, pair_sampler=random_pauli_pair,
             signs=(-1.0, 1.0)):
    """Train the decoder on t_train simulated experiments, evaluate on t_test fresh ones.

    pair_sampler(n, trials, rng) -> (P, R) can restrict the unknown Pauli to a class (e.g. Z-type).
    """
    proto = PROTOCOLS[protocol] if isinstance(protocol, str) else protocol
    T = t_train + t_test
    P, R = pair_sampler(n, T, rng)
    a = a_mag * rng.choice(np.asarray(signs, float), size=T)
    st = proto.simulate(n, n_snap, a, P, R, rng)
    swap = rng.random(T) < 0.5  # True: the first query is the decoy
    fp = query_features(st.s1_p, st.s2_p, n_snap)
    fr = query_features(st.s1_r, st.s2_r, n_snap)
    f1 = np.where(swap[:, None], fr, fp)
    f2 = np.where(swap[:, None], fp, fr)
    X = pair_features(f1, f2)
    y = (~swap).astype(int)
    tr, te = slice(0, t_train), slice(t_train, T)
    dec = LogisticDecoder().fit(X[tr], y[tr])
    acc_learned = float(np.mean(dec.decide(X[te], rng) == y[te]))
    kind = "mean" if proto.copies_per_snapshot == 2 else "ustat"
    acc_fixed = float(np.mean(fixed_decide(X[te], rng, kind) == y[te]))
    return acc_learned, acc_fixed, dec.coef_


def accuracy_curve(protocol, n, rng, t_train=2000, t_test=1000, max_copies_exp=7, stop_acc=0.98, **cell_kw):
    proto = PROTOCOLS[protocol] if isinstance(protocol, str) else protocol
    cps = proto.copies_per_snapshot
    grid = snapshot_grid(int(2 ** (n + max_copies_exp)) // cps)
    rows, hits = [], 0
    for N in grid:
        al, af, _ = run_cell(proto, n, int(N), rng, t_train, t_test, **cell_kw)
        rows.append((int(N) * cps, al, af))
        hits = hits + 1 if al >= stop_acc else 0
        if hits >= 2:
            break
    return rows


def copies_needed(rows, thr, col=1):
    """Smallest copies M with accuracy >= thr, interpolated linearly in (log M, accuracy). nan if never reached."""
    M = np.array([r[0] for r in rows], float)
    acc = np.array([r[col] for r in rows], float)
    ok = np.where(acc >= thr)[0]
    if len(ok) == 0:
        return float("nan")
    i = ok[0]
    if i == 0:
        return float(M[0])
    lo, hi = np.log(M[i - 1]), np.log(M[i])
    f = (thr - acc[i - 1]) / max(acc[i] - acc[i - 1], 1e-12)
    return float(np.exp(lo + f * (hi - lo)))


def bracketed_curve(protocol, n, rng, t_train=2000, t_test=1000, max_copies_exp=7, lo_acc=0.6, hi_acc=0.95,
                    coarse=4, **cell_kw):
    """Cheaper accuracy curve for long sweeps: walk the grid in coarse steps until accuracy >= hi_acc, then fill in
    the fine grid only where accuracy lies between lo_acc and hi_acc (the region copies_needed interpolates in)."""
    proto = PROTOCOLS[protocol] if isinstance(protocol, str) else protocol
    cps = proto.copies_per_snapshot
    grid = snapshot_grid(int(2 ** (n + max_copies_exp)) // cps)
    done = {}

    def cell(i):
        if i not in done:
            al, af, _ = run_cell(proto, n, int(grid[i]), rng, t_train, t_test, **cell_kw)
            done[i] = (int(grid[i]) * cps, al, af)
        return done[i]

    idx = list(range(0, len(grid), coarse))
    if idx[-1] != len(grid) - 1:
        idx.append(len(grid) - 1)
    last_low, first_high = 0, len(grid) - 1
    for i in idx:
        _, al, af = cell(i)
        if min(al, af) < lo_acc:
            last_low = i
        if min(al, af) >= hi_acc:
            first_high = i
            break
    for i in range(last_low, first_high + 1):
        cell(i)
    return [done[i] for i in sorted(done)]
