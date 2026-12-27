"""The learner without quantum memory, on the chip: every copy of rho = (I + aP)/2^n is measured on its own, in a random
Pauli basis on every qubit (classical shadows with local measurements).

No two-qubit gates are used, so gate errors hardly touch this learner. Global random Clifford measurements need fewer copies
without noise (`experiments/single_copy_reference.py`) but would need many two-qubit gates; both references are reported.

Tasks, copies and the question ("is the hidden Pauli P or R?") are those of the two-copy runs. The decoder is the
likelihood ratio, told |a| and each qubit's readout contrast from other tasks, the same help the two-copy decoder gets.
"""
import numpy as np

from . import ibm_run as ir
from .decay_run import copies_at, snapshot_grid

# U(theta, 0, lambda) turns the letter into Z. The lambda part is a virtual Z, so it is added to the preparation's phi and only
# theta is a parameter of its own after the barrier.
_MEAS = {1: (np.pi / 2, np.pi), 2: (np.pi / 2, np.pi / 2), 3: (0.0, 0.0)}


def make_design(rng, sites, blocks):
    """blocks: (n, tasks, copies per task). sites // n tasks sit side by side in a row; unused sites are measured but not used."""
    d, rows = {}, []
    for bi, (n, T, N) in enumerate(blocks):
        k = sites // n
        if T % k:
            raise ValueError(f"tasks of size {n} must be a multiple of {k}")
        P, R, a = ir.sample_tasks(n, T, rng)
        b, s = ir.sample_product_states(P, a, N, rng)
        d.update({f"P{bi}": P, f"R{bi}": R, f"a{bi}": a, f"b{bi}": b.astype(np.int8), f"s{bi}": s.astype(np.int8),
                  f"m{bi}": rng.integers(1, 4, (T, N, n)).astype(np.int8)})
        rows += [(bi, g, j) for g in range(T // k) for j in range(N)]
    d["rows"] = np.array(rows, dtype=np.int32)[rng.permutation(len(rows))]
    return d


def row_view(d, sites, blocks):
    """Per row and site: prepared basis, sign bit, measured basis (3, 0, 3 on unused sites)."""
    rows = d["rows"]
    out = [np.full((len(rows), sites), x, np.int8) for x in (3, 0, 3)]
    for bi, (n, T, N) in enumerate(blocks):
        k = sites // n
        sel = rows[:, 0] == bi
        for o, key in zip(out, "bsm"):
            x = d[f"{key}{bi}"].reshape(T // k, k, N, n).transpose(0, 2, 1, 3).reshape(T // k, N, k * n)
            o[np.ix_(sel, np.arange(k * n))] = x[rows[sel, 1], rows[sel, 2]]
    return out


def build_circuit(sites):
    from qiskit import ClassicalRegister, QuantumCircuit, QuantumRegister
    from qiskit.circuit import ParameterVector
    qc = QuantumCircuit(QuantumRegister(sites, "q"), ClassicalRegister(sites, "c"), name="local")
    th, ph, tm = (ParameterVector(x, sites) for x in ("th", "ph", "tm"))
    for q in range(sites):
        qc.u(th[q], ph[q], 0.0, q)
    qc.barrier()                        # the measurement must not be merged with the preparation
    for q in range(sites):
        qc.u(tm[q], 0.0, 0.0, q)
    qc.barrier()
    qc.measure(range(sites), range(sites))
    return qc


def bindings(qc_isa, b, s, m):
    th, ph = ir.angles(b, s)
    lut = np.array([(0, 0), _MEAS[1], _MEAS[2], _MEAS[3]])
    v = {}
    for q in range(b.shape[1]):
        v[f"th[{q}]"], v[f"ph[{q}]"] = th[:, q], ph[:, q] + lut[m[:, q], 1]
        v[f"tm[{q}]"] = lut[m[:, q], 0]
    return np.stack([v[p.name] for p in qc_isa.parameters], 1)


def simulate(backend, qubits, b, s, m, rng, init=0.0):
    """Outcome bits: the prepared sign where the bases agree, a coin otherwise; four SX gates (each flips the bit with at most its
    reported error), then readout flips."""
    out = np.where(b == m, s, rng.integers(0, 2, b.shape)).astype(np.int8)
    for j, q in enumerate(qubits):
        c = ir._qubit_cal(backend, q)
        flip = rng.random(len(out)) < 4 * c.e1 + init
        x = out[:, j] ^ flip
        out[:, j] = np.where(rng.random(len(out)) < np.where(x == 1, c.p01, c.p10), 1 - x, x)
    return out


def site_contrasts(b, s, m, bits, use):
    """(sites, 4): mean of prepared times read sign where the bases agree; 1 for the identity."""
    v = (1 - 2 * s[use].astype(int)) * (1 - 2 * bits[use].astype(int))
    c = np.ones((b.shape[1], 4))
    for l in (1, 2, 3):
        hit = (b[use] == l) & (m[use] == l)
        c[:, l] = np.where(hit.sum(0) > 20, (v * hit).sum(0) / np.maximum(hit.sum(0), 1), 1.0)
    return c


def analyse(d, bits, sites, blocks, seed=0, folds=2, boot=400, reps=10):
    rng = np.random.default_rng(seed)
    b, s, m = row_view(d, sites, blocks)
    rows, res = d["rows"], []
    for bi, (n, T, N) in enumerate(blocks):
        k = sites // n
        sel = np.where(rows[:, 0] == bi)[0]
        sel = sel[np.lexsort((rows[sel, 2], rows[sel, 1]))]
        O, M = (x[sel][:, :k * n].reshape(T // k, N, k, n).transpose(0, 2, 1, 3).reshape(T, N, n) for x in (bits, m))
        where = np.tile(np.arange(k * n).reshape(k, n), (T // k, 1))
        grp = np.arange(T) // k
        ks = snapshot_grid(N)
        acc = np.zeros((len(ks), T))
        hits = []
        for f in range(folds):
            te = grp % folds == f
            c = site_contrasts(b, s, m, bits, ~((rows[:, 0] == bi) & (rows[:, 1] % folds == f)))
            ll = []
            for Q in (d[f"P{bi}"], d[f"R{bi}"]):
                q = Q[te][:, None]
                hit = ((M[te] == q) | (q == 0)).all(2)
                v = np.where(q > 0, 1 - 2 * O[te].astype(int), 1).prod(2)
                x = ir.A_MAG * c[where[te], Q[te]].prod(1)[:, None] * v
                ll.append([np.where(hit, np.log1p(sg * x), 0.0) for sg in (1, -1)])
            hits.append(hit.mean())
            for _ in range(reps):
                o = np.argsort(rng.random(hit.shape), 1)
                y = [np.logaddexp(*[np.take_along_axis(z, o, 1).cumsum(1)[:, ks - 1] for z in pair]) for pair in ll]
                x = y[0] - y[1]
                acc[:, te] += np.where(np.abs(x) < 1e-9, 0.5, x > 0).T / reps
        cs = [copies_at(ks, acc[:, rng.integers(0, T, T)].mean(1)) for _ in range(boot)]
        res.append(dict(n=n, copies=ks.tolist(), acc=acc.mean(1).tolist(), c70=copies_at(ks, acc.mean(1)),
                        c70_ci=np.percentile(cs, [2.5, 97.5], method="nearest").tolist(), hit_rate=float(np.mean(hits))))
    c = site_contrasts(b, s, m, bits, np.ones(len(rows), bool))
    return dict(learners=res, contrast=c[:, 1:].tolist())


def reference(n, rng, thr=0.7, T=100_000, a=ir.A_MAG, method="local"):
    """Noiseless copies for accuracy `thr`. A snapshot reveals the sign of a Pauli of weight w with chance 3^-w (method "local")
    or 1/(2^n + 1) (global Clifford measurements); the two candidates are treated as independent."""
    def hit():
        L = rng.integers(0, 4, (T, n))
        L[(L == 0).all(1), 0] = 1
        return 3.0 ** -(L > 0).sum(1) if method == "local" else np.full(T, 1 / (2 ** n + 1))

    def ll(plus, h):
        x, y = np.log1p(a), np.log1p(-a)
        return np.logaddexp(plus * x + (h - plus) * y, plus * y + (h - plus) * x)
    p, r, prev = hit(), hit(), (1.0, 0.5)
    for N in np.unique(np.round(2 ** np.arange(0, 30, 0.25)).astype(np.int64)):
        hp, hr = rng.binomial(N, p), rng.binomial(N, r)
        x = ll(rng.binomial(hp, (1 + a) / 2), hp) - ll(rng.binomial(hr, 0.5), hr)
        acc = np.where(np.abs(x) < 1e-9, 0.5, x > 0).mean()
        if acc >= thr:
            return float(prev[0] * (N / prev[0]) ** ((thr - prev[1]) / (acc - prev[1])))
        prev = (N, acc)
    return float("inf")
