"""Test of the energy-decay threshold on a chip: a tunable T1 decay on the stored copy of the two-copy (Bell) learner.

Each site uses a line of three neighbouring qubits A - B - E: fresh copy, stored copy, helper. A decay of strength gamma
is applied to B by a circuit, so no storage time (and none of its phase drift) is involved:

    Ry(t) on E, CX(B -> E), Ry(-t) on E, CX(B -> E), t = arccos(sqrt(1 - gamma));  if E reads 1, flip B

This is exact amplitude damping: E = 1 is the event "the qubit decayed". The flip commutes through the Bell
measurement of (A, B) and is done in software. Reading the data without E is plain decay (theorem: rate
r = log2(1 - gamma), so the two-copy advantage ends at gamma = 1/2); using E as a flag is a decay the learner is told
about, for which the rule moves the threshold out.

All settings (gamma, task, preparation) are parameter rows of one circuit, in random order. A row of 8 sites carries
8/n independent learning experiments on n sites each.
"""
import numpy as np

from . import ibm_run as ir
from .chain_run import line_cost

SITES = 8
GAMMAS = (0.0, 0.2, 0.35, 0.5, 0.6, 0.7)
FLOOR = 1e-9


def theta(gamma):
    return np.arccos(np.sqrt(1 - np.asarray(gamma, float)))


def flagged_rate(gamma):
    """Large-n rate with the flag and ideal gates: mean over I, X, Y, Z of log2 sum_f T_f[Q, Q]^2 / p_f."""
    g = np.asarray(gamma, float)
    p1 = g / 2
    z = (1 - g / 2) ** 2 / (1 - p1) + np.where(g > 0, (g / 2) ** 2 / np.maximum(p1, 1e-300), 0)
    xy = (1 - g) / (1 - p1)
    return (2 * np.log2(xy) + np.log2(z)) / 4


# ------------------------------------------------------------------------------------------------ qubits, circuit

def select_triples(backend, m=SITES, excess=None):
    """m lines A - B - E, best first by expected error weight (2 CZ on B-E, 1 on A-B, three readouts, about 0.5 us of
    decoherence), no qubit of one line next to a qubit of another. excess: measured error per CZ above the reported one,
    {"default": x, "couplers": {"a-b": y}} with a < b, added to the reported errors;
    optional "exclude": qubits not to use."""
    qc, ec = line_cost(backend)
    nb = {}
    for a, b in backend.coupling_map.get_edges():
        nb.setdefault(a, set()).add(b)
        nb.setdefault(b, set()).add(a)

    def wq(q, bits):
        return 2 * bits * qc[q]["ro"] + 0.25e-6 * (1 / qc[q]["t1"] + 1 / qc[q]["t2"]) + 4 * qc[q]["sx"]
    if excess:
        ec = {(a, b): e + excess["couplers"].get(f"{min(a, b)}-{max(a, b)}", excess["default"])
              for (a, b), e in ec.items() if not {a, b} & set(excess.get("exclude", ()))}
    cand = []
    for (a, b), e in ec.items():
        for x in nb[b]:
            if x != a and (b, x) in ec:
                cand.append((wq(a, 1) + wq(b, 1) + wq(x, 1) + 1.25 * e + 2.5 * ec[(b, x)], (a, b, x)))
    cand.sort()
    used, out = set(), []
    for w, tr in cand:
        if used & set(tr):
            continue
        out.append((tr, w))
        for q in tr:
            used |= {q} | nb[q]
        if len(out) == m:
            return [t for t, _ in out], [float(w) for _, w in out]
    raise RuntimeError(f"only {len(out)} separated lines")


def build_circuit(m=SITES, decay=True):
    """decay: True (the experiment), False (no decay gates) or "helper" (E is prepared directly by Ry(2g), |1> for
    gamma = 1, to calibrate its readout). Line qubits 3i, 3i+1, 3i+2 = A_i, B_i, E_i. Parameters th, ph (per copy qubit: A_i -> 2i, B_i -> 2i+1), g."""
    from qiskit import ClassicalRegister, QuantumCircuit, QuantumRegister
    from qiskit.circuit import Parameter, ParameterVector
    qr = QuantumRegister(3 * m, "q")
    ca, cb, ce = (ClassicalRegister(m, k) for k in "abe")
    qc = QuantumCircuit(qr, ca, cb, ce, name="decay" if decay else "nodecay")
    th, ph, g = ParameterVector("th", 2 * m), ParameterVector("ph", 2 * m), Parameter("g")
    for i in range(m):
        qc.u(th[2 * i + 1], ph[2 * i + 1], 0.0, 3 * i + 1)
        if decay == "helper":
            qc.ry(2 * g, 3 * i + 2)
        elif decay:
            qc.ry(g, 3 * i + 2)
            qc.cx(3 * i + 1, 3 * i + 2)
            qc.ry(-g, 3 * i + 2)
            qc.cx(3 * i + 1, 3 * i + 2)
    qc.barrier()
    for i in range(m):
        qc.u(th[2 * i], ph[2 * i], 0.0, 3 * i)
    qc.barrier()
    for i in range(m):
        qc.cx(3 * i, 3 * i + 1)
        qc.h(3 * i)
    qc.barrier()
    for i in range(m):
        qc.measure(3 * i, ca[i])
        qc.measure(3 * i + 1, cb[i])
        qc.measure(3 * i + 2, ce[i])
    return qc


def transpile_for(backend, qc, triples):
    from qiskit.transpiler import generate_preset_pass_manager
    pm = generate_preset_pass_manager(backend=backend, optimization_level=1, seed_transpiler=0,
                                      initial_layout=[q for t in triples for q in t])
    return pm.run(qc)


# ------------------------------------------------------------------------------------------------ design

def make_design(rng, blocks=((8, 100, 256), (4, 200, 128), (2, 200, 64)), gammas=GAMMAS, m=SITES):
    """Rows of the experiment. blocks: (n, tasks per gamma, snapshots per task); tasks of size n fill m // n sites side
    by side. Returns a dict with per-row arrays (gamma index, block, task group, basis/sign of A and B) in random order
    and the tasks P, R, a per block (gamma, task, n). Every gamma gets the same tasks."""
    G = len(gammas)
    rows, tasks = [], []
    for b, (n, T, N) in enumerate(blocks):
        k = m // n
        if T % k:
            raise ValueError("tasks must fill the sites")
        P, R, a = ir.sample_tasks(n, T, rng)
        tasks.append((P, R, a))
        for gi in range(G):
            bA, sA = ir.sample_product_states(P, a, N, rng)
            bB, sB = ir.sample_product_states(P, a, N, rng)

            def pack(x):   # (T, N, n) -> (T/k, N, m)
                return x.reshape(T // k, k, N, n).transpose(0, 2, 1, 3).reshape(T // k * N, m)
            grp = np.repeat(np.arange(T // k), N)
            snap = np.tile(np.arange(N), T // k)
            rows.append((np.full(len(grp), gi), np.full(len(grp), b), grp, snap, *[pack(x) for x in (bA, sA, bB, sB)]))
    out = [np.concatenate([r[j] for r in rows]) for j in range(8)]
    order = rng.permutation(len(out[0]))
    names = ("gi", "block", "group", "snap", "bA", "sA", "bB", "sB")
    d = {k: v[order].astype(np.int32 if k in ("group", "snap") else np.int8) for k, v in zip(names, out)}
    for b, (P, R, a) in enumerate(tasks):
        d[f"P{b}"], d[f"R{b}"], d[f"a{b}"] = P, R, a
    return d


def merge_designs(designs, blocks, m=SITES):
    """Several designs with the same blocks and gammas, run as separate jobs, as one: tasks are appended. Returns the
    merged design and its blocks; bits are concatenated in the same order."""
    keys = ("gi", "block", "snap", "bA", "sA", "bB", "sB")
    out = {k: np.concatenate([d[k] for d in designs]) for k in keys}
    per = np.array([T // (m // n) for n, T, _ in blocks])
    out["group"] = np.concatenate([d["group"] + j * per[d["block"]] for j, d in enumerate(designs)])
    for b in range(len(blocks)):
        for k in "PRa":
            out[f"{k}{b}"] = np.concatenate([d[f"{k}{b}"] for d in designs])
    return out, tuple((n, T * len(designs), N) for n, T, N in blocks)


def bindings(qc_isa, d, gammas=GAMMAS):
    m = d["bA"].shape[1]
    thA, phA = ir.angles(d["bA"], d["sA"])
    thB, phB = ir.angles(d["bB"], d["sB"])
    vals = {"g": theta(np.asarray(gammas))[d["gi"]]}
    for i in range(m):
        vals[f"th[{2 * i}]"], vals[f"ph[{2 * i}]"] = thA[:, i], phA[:, i]
        vals[f"th[{2 * i + 1}]"], vals[f"ph[{2 * i + 1}]"] = thB[:, i], phB[:, i]
    return np.stack([vals[p.name] for p in qc_isa.parameters], 1)


# ------------------------------------------------------------------------------------------------ noisy simulation

def outcome_tables(backend, triples, gammas=GAMMAS, init=0.0, extra_cz=0.0, decay=True):
    """Exact outcome probabilities of every site under the backend's Aer noise model (the compiled circuit, one site at
    a time): (site, gamma, basis A, sign A, basis B, sign B, 8) with outcome 4 u + 2 w + e and basis code 1..3 -> 0..2.
    init: chance per qubit to start in |1>; extra_cz: extra depolarizing error probability after each CZ. By linearity
    only the four inputs Z+, Z-, X+, Y+ per qubit are simulated and the other two follow from them."""
    from qiskit import QuantumCircuit
    from qiskit_aer import AerSimulator
    from qiskit_aer.noise import NoiseModel, depolarizing_error, pauli_error
    noise = NoiseModel.from_backend(backend)
    inputs = [(3, 0), (3, 1), (1, 0), (2, 0)]
    qc0 = build_circuit(1, decay)
    circs = []
    for tr in triples:
        t = transpile_for(backend, qc0, [tr])
        small = QuantumCircuit(3)       # the compiled circuit on three qubits, with the noise added by hand
        if init:
            for j in range(3):
                small.append(pauli_error([("X", init), ("I", 1 - init)]).to_instruction(), [j])
        loc = {q: j for j, q in enumerate(tr)}
        for ins in t.data:
            op, qs = ins.operation, [t.find_bit(q).index for q in ins.qubits]
            if op.name in ("barrier", "measure"):
                continue
            small.append(op, [loc[q] for q in qs])
            err = noise._local_quantum_errors.get(op.name, {}).get(tuple(qs))
            if err is not None:
                small.append(err.to_instruction(), [loc[q] for q in qs])
            if op.name == "cz" and extra_cz:
                small.append(depolarizing_error(extra_cz * 16 / 15, 2).to_instruction(), [loc[q] for q in qs])
        small.save_probabilities()
        names = [p.name for p in small.parameters]
        for g in (gammas if decay else gammas[:1]):
            for ia in inputs:
                for ib in inputs:
                    (ta, pa), (tb, pb) = (ir._ANGLES[c][s] for c, s in (ia, ib))
                    v = {"th[0]": ta, "ph[0]": pa, "th[1]": tb, "ph[1]": pb, "g": float(theta(g))}
                    circs.append(small.assign_parameters([v[k] for k in names]))
    res = AerSimulator(method="density_matrix").run(circs).result()
    ng = len(gammas) if decay else 1
    p = np.array([res.data(k)["probabilities"] for k in range(len(circs))]).reshape(len(triples), ng, 4, 4, 2, 2, 2)
    p = p.transpose(0, 1, 2, 3, 6, 5, 4)      # qiskit order (E, B, A) -> (u of A, w of B, e of E)
    for s, tr in enumerate(triples):
        for ax, q in enumerate(tr):
            C = np.array(noise._local_readout_errors[(q,)].probabilities)     # C[true, read]
            p[s] = np.moveaxis(np.tensordot(p[s], C, axes=([3 + ax], [0])), -1, 3 + ax)
    p = p.reshape(len(triples), ng, 4, 4, 8)
    M = np.zeros((3, 2, 4))       # (basis, sign) state as a combination of Z+, Z-, X+, Y+
    M[2, 0, 0] = M[2, 1, 1] = 1
    M[0, 0, 2] = M[1, 0, 3] = 1
    M[0, 1] = [1, 1, -1, 0]
    M[1, 1] = [1, 1, 0, -1]
    out = np.einsum("asi,btj,xgijo->xgasbto", M, M, p)
    out = np.clip(out, 0, None)
    return out / out.sum(-1, keepdims=True)


def simulate_rows(tables, d, rng):
    """Outcome bits (rows, sites) u, w, e drawn from `outcome_tables`."""
    m = d["bA"].shape[1]
    out = np.zeros((len(d["gi"]), m), np.int8)
    for i in range(m):
        p = tables[i][d["gi"] % tables.shape[1], d["bA"][:, i] - 1, d["sA"][:, i], d["bB"][:, i] - 1, d["sB"][:, i]]
        out[:, i] = np.minimum((rng.random(len(p))[:, None] > np.cumsum(p, 1)).sum(1), 7)
    return (out >> 2) & 1, (out >> 1) & 1, out & 1


# ------------------------------------------------------------------------------------------------ analysis

def letter_values(u, w):
    """(..., 4): +-1 Bell value of I, X, Y, Z."""
    su, sw = 1 - 2 * u.astype(np.int8), 1 - 2 * w.astype(np.int8)
    return np.stack([np.ones_like(su), su, -su * sw, sw], -1)


def pair_calibration(d, u, w, e, sel):
    """Known-answer tables from the rows `sel` where A and B were prepared in the same basis (letter X, Y, Z), per site,
    letter and flag f = e: q[kind, site, letter, f] with kinds p = P(f), b = E[s_B 1_f], a = E[s_A v 1_f],
    ab = E[s_A s_B v 1_f]. v uses B corrected by the flag (w xor e). For letter I: p from all rows, others = p."""
    m = u.shape[1]
    v = letter_values(u[sel], w[sel] ^ e[sel])
    q = np.zeros((4, m, 4, 2))
    sA, sB = 1 - 2 * d["sA"][sel].astype(float), 1 - 2 * d["sB"][sel].astype(float)
    for i in range(m):
        for f in (0, 1):
            q[:, i, 0, f] = (e[sel, i] == f).mean()
        for l in (1, 2, 3):
            same = (d["bA"][sel, i] == l) & (d["bB"][sel, i] == l)
            onB = d["bB"][sel, i] == l
            onA = d["bA"][sel, i] == l
            for f in (0, 1):
                fl = e[sel, i] == f
                q[0, i, l, f] = q[0, i, 0, f]
                q[1, i, l, f] = (sB[onB, i] * fl[onB]).mean()
                q[2, i, l, f] = (sA[onA, i] * v[onA, i, l] * fl[onA]).mean()
                q[3, i, l, f] = (sA[same, i] * sB[same, i] * v[same, i, l] * fl[same]).mean()
    return q


def realised_decay(d, e, cd, ce, gammas):
    """Per gamma and site: the decay seen by the helper, P(E = 1 | B = 1), corrected with the helper's own readout
    errors from the "helper" calibration rows (cd, ce). Returns gamma (G, sites), p10, p01."""
    p10 = np.array([ce[cd["gi"] == 0].mean(0)])[0]
    p01 = 1 - ce[cd["gi"] == 1].mean(0)
    out = []
    for gi in range(len(gammas)):
        one = (d["bB"] == 3) & (d["sB"] == 1) & (d["gi"] == gi)[:, None]
        p = (e * one).sum(0) / one.sum(0)
        out.append((p - p10) / (1 - p10 - p01))
    return np.array(out), p10, p01


def rates(q):
    """Mean per-site rate from a calibration table: without the flag (squared pair contrast) and with it."""
    c = q[3].sum(-1)
    mu = np.clip(c ** 2, 1e-6, None)
    muf = np.clip((q[3] ** 2 / np.clip(q[0], 1e-6, None)).sum(-1), 1e-6, None)
    return np.log2(mu).mean(), np.log2(muf).mean(), c


def block_view(d, u, w, e, b, gi, n, T, N):
    """Bits of block type b at gamma index gi as (T, N, n) and the sites (T, n) of every task."""
    m = u.shape[1]
    k = m // n
    sel = np.where((d["block"] == b) & (d["gi"] == gi))[0]
    sel = sel[np.lexsort((d["snap"][sel], d["group"][sel]))]

    def un(x):
        return x[sel].reshape(T // k, N, k, n).transpose(0, 2, 1, 3).reshape(T, N, n)
    sites = np.tile(np.arange(m).reshape(k, n), (T // k, 1))
    return un(u), un(w), un(e), sites


def log_likelihoods(Q, a0, sites, u, w, e, q, flag):
    """Log-likelihood ratio (T, N) snapshots x two signs of 'the hidden Pauli is Q' against the maximally mixed state,
    for the known instrument q (pair_calibration)."""
    T, N, n = u.shape
    v = letter_values(u, w ^ e)
    vQ = np.take_along_axis(v, Q[:, None, :, None].repeat(N, 1).astype(int), 3)[..., 0].prod(2).astype(float)
    t = np.arange(T)[:, None, None], np.arange(N)[None, :, None], np.arange(n)[None, None, :]
    if flag:
        tab = [q[k][sites[:, None, :], Q[:, None, :], e] for k in range(4)]
        p = np.clip(tab[0], 1e-6, None)
        b, a, ab = [(tab[k] / p).prod(2) for k in (1, 2, 3)]
    else:
        b, a, ab = [q[k].sum(-1)[sites, Q].prod(1)[:, None].repeat(N, 1) for k in (1, 2, 3)]
    del t
    return np.stack([np.log(np.clip(1 + s * b + s * a * vQ + a0 * a0 * ab * vQ, 1e-3, None))
                     for s in (a0, -a0)], -1)


def _letters_with_identity(q):
    """For a site where Q has letter I the factor is 1 (or p_f / p_f)."""
    q = q.copy()
    q[1:, :, 0, :] = q[0, :, 0, :]
    return q


def snapshot_grid(N):
    g = np.unique(np.round(2 ** (np.arange(0, 80) / 4)).astype(int))
    return g[g <= N]


def learn(P, R, sites, u, w, e, q, flag, rng, reps=20):
    """Accuracy (tasks,) at every snapshot number of the grid, averaged over random snapshot subsets."""
    T, N, _ = u.shape
    q = _letters_with_identity(q)
    lp = log_likelihoods(P, ir.A_MAG, sites, u, w, e, q, flag)
    lr = log_likelihoods(R, ir.A_MAG, sites, u, w, e, q, flag)
    ks = snapshot_grid(N)
    acc = np.zeros((len(ks), T))
    for _ in range(reps):
        o = np.argsort(rng.random((T, N)), 1)[..., None]
        cp, cr = (np.take_along_axis(x, o, 1).cumsum(1)[:, ks - 1] for x in (lp, lr))
        dd = np.logaddexp(cp[..., 0], cp[..., 1]) - np.logaddexp(cr[..., 0], cr[..., 1])
        acc += np.where(np.abs(dd) < 1e-12, 0.5, dd > 0).T / reps
    return 2 * ks, acc


def copies_at(copies, acc, thr=0.7):
    """First crossing of thr by the running curve, interpolated in log copies; inf if never reached, copies[0] if the
    first point is already above."""
    acc = np.asarray(acc)
    ok = np.where(acc >= thr)[0]
    if len(ok) == 0:
        return np.inf
    k = ok[0]
    if k == 0:
        return float(copies[0])
    f = (thr - acc[k - 1]) / (acc[k] - acc[k - 1])
    return float(np.exp(np.log(copies[k - 1]) + f * (np.log(copies[k]) - np.log(copies[k - 1]))))


def analyse(d, u, w, e, blocks, gammas=GAMMAS, seed=0, folds=2, boot=400, reps=20):
    """Everything the write-up needs: per gamma the measured rates (with bootstrap over task groups) and, per n, the
    copies for 70% with and without the flag. The learner's calibration comes from the other fold's tasks only."""
    rng = np.random.default_rng(seed)
    out = dict(gammas=list(map(float, gammas)), rate=[], rate_flag=[], rate_ci=[], rate_flag_ci=[], contrasts=[],
               learners=[], flag_freq=[])
    for gi in range(len(gammas)):
        rows = np.where(d["gi"] == gi)[0]
        q = pair_calibration(d, u, w, e, rows)
        r, rf, c = rates(q)
        # bootstrap over chunks of rows (single shots are independent, rows of a task share only P)
        part = np.array_split(rng.permutation(rows), 40)
        qs = np.array([pair_calibration(d, u, w, e, p) for p in part])
        bs = np.array([rates(qs[rng.integers(0, 40, 40)].mean(0))[:2] for _ in range(boot)])
        out["rate"].append(float(r))
        out["rate_flag"].append(float(rf))
        out["rate_ci"].append(np.percentile(bs[:, 0], [2.5, 97.5]).tolist())
        out["rate_flag_ci"].append(np.percentile(bs[:, 1], [2.5, 97.5]).tolist())
        out["contrasts"].append(c.tolist())
        out["flag_freq"].append(e[rows].mean(0).tolist())
        for b, (n, T, N) in enumerate(blocks):
            U, W, E, sites = block_view(d, u, w, e, b, gi, n, T, N)
            P, R = d[f"P{b}"], d[f"R{b}"]
            grp = np.arange(T) // (u.shape[1] // n)
            vP = letter_values(U, W ^ E)
            sig = np.take_along_axis(vP, P[:, None, :, None].repeat(N, 1).astype(int), 3)[..., 0].prod(2).mean(1)
            for flag in (False, True):
                acc = None
                for f in range(folds):
                    te = grp % folds == f
                    hold = ~((d["block"] == b) & (d["group"] % folds == f))
                    qf = pair_calibration(d, u, w, e, np.where((d["gi"] == gi) & hold)[0])
                    cp, a = learn(P[te], R[te], sites[te], U[te], W[te], E[te], qf, flag, rng, reps)
                    acc = np.zeros((len(cp), T)) if acc is None else acc
                    acc[:, te] = a
                bi = rng.integers(0, T, (boot, T))
                cs = [copies_at(cp, acc[:, i].mean(1)) for i in bi]
                out["learners"].append(dict(
                    gamma=float(gammas[gi]), n=n, flag=flag, copies=cp.tolist(), acc=acc.mean(1).tolist(),
                    c70=copies_at(cp, acc.mean(1)), c70_ci=np.percentile(cs, [2.5, 97.5], method="nearest").tolist(),
                    signal=float(sig.mean()), signal_se=float(sig.std() / np.sqrt(T)),
                    signal_product=float(np.mean(ir.A_MAG ** 2 * np.prod(np.where(
                        P > 0, np.asarray(c)[sites, P], 1.0), 1)))))
    x = np.log2(1 - np.asarray(gammas))
    x = x - x[0]
    y = np.array(out["rate"]) - out["rate"][0]
    s = np.array([(h - lo) / 3.92 for lo, h in out["rate_ci"]])
    k = x < 0
    draws = [np.sum(x[k] * (y[k] + rng.normal(0, s[k]) - rng.normal(0, s[0]))) / np.sum(x[k] ** 2) for _ in range(2000)]
    out["slope"] = float(np.sum(x[k] * y[k]) / np.sum(x[k] ** 2))
    out["slope_ci"] = np.percentile(draws, [2.5, 97.5]).tolist()
    return out
