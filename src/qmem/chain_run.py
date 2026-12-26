"""Spin-chain states prepared on a chip for the two-copy (Bell) learner: circuits, layout, noise prediction, learners.

Two copies A, B of an n-site chain state sit on a line of 2n physical qubits, pair i on positions (2i, 2i + 1):

    config 0:  A0 B0 | B1 A1 | A2 B2 | B3 A3 ...      neighbours across pairs: B0-B1, A1-A2, B2-B3, ...
    config 1:  B0 A0 | A1 B1 | B2 A2 | A3 B3 ...      neighbours across pairs: A0-A1, B1-B2, A2-A3, ...

A heavy-hex lattice has no ladder, so the bonds of both copies cannot all be native at once. On this line config 0 gives
copy B its even bonds and copy A its odd bonds, and config 1 the other half. Swapping A_i with B_i inside every pair
(3 CZ) switches between them. A final swap is never needed because the Bell measurement of a pair does not care which
of its two qubits holds which copy.

State families (one copy):
  tfim    variational ground state of H = -sum Z Z - h sum X: |+>^n, one layer of exp(-i g/2 ZZ) on every bond, RX(b)
  dimer   ground state of the bond-alternating XXZ chain, H = sum_i J_i (XX + YY + Delta ZZ), J = 1, J', 1, J', ...:
          singlets on the strong bonds, then XXZ gates on the weak and on the strong bonds
  quench  kicked Ising chain: |+y>^n, then steps of exp(-i tau ZZ) on every bond, RX(2 tau hx), RZ(2 tau hz)

Hidden local axes. Each state also gets a random single-qubit Clifford on every site (the same on both copies). It costs
no two-qubit gates and keeps the entanglement and the physics, and without it the family's strong correlators are the
same strings for every state, so a learner could name them with no copies at all.
"""
from dataclasses import dataclass, field

import numpy as np

from . import physical as ph

X, Y, Z = ph.PAULI_DENSE[1:]
HX, HZ = 0.9045, 0.809
FAMILIES = ("tfim", "dimer", "quench")


# ------------------------------------------------------------------------------------------------ single-qubit Cliffords

def _clifford_table():
    """The 24 single-qubit Cliffords as (theta, phi, lam) of U3, their unitary, and their action on Paulis:
    C^dag s_q C = sign[q] s_perm[q] (q, perm codes 1..3)."""
    H = (X + Z) / np.sqrt(2)
    S = np.diag([1, 1j])
    seen, out, todo = set(), [], [np.eye(2, dtype=complex)]
    while todo:
        C = todo.pop(0)
        perm, sign = [0, 0, 0, 0], [1, 1, 1, 1]
        for q in (1, 2, 3):
            M = C.conj().T @ ph.PAULI_DENSE[q] @ C
            for r in (1, 2, 3):
                c = np.real(np.trace(M @ ph.PAULI_DENSE[r])) / 2
                if abs(c) > 0.5:
                    perm[q], sign[q] = r, int(np.sign(c))
        key = tuple(perm + sign)
        if key in seen:
            continue
        seen.add(key)
        out.append((C, perm, sign))
        todo += [H @ C, S @ C]
    ang = []
    for C, _, _ in out:
        th = 2 * np.arctan2(abs(C[1, 0]), abs(C[0, 0]))
        if abs(C[0, 0]) > 1e-9:
            D = C * np.exp(-1j * np.angle(C[0, 0]))
            phi = np.angle(D[1, 0]) if abs(D[1, 0]) > 1e-9 else 0.0
            lam = np.angle(-D[0, 1]) if abs(D[0, 1]) > 1e-9 else np.angle(D[1, 1])
        else:
            phi, lam = np.angle(C[1, 0] / -C[0, 1]), 0.0
        ang.append((th, phi, lam))
    return np.array([c[0] for c in out]), np.array([c[1] for c in out]), np.array([c[2] for c in out]), np.array(ang)


CLIFF_U, CLIFF_PERM, CLIFF_SIGN, CLIFF_ANGLES = _clifford_table()


def unframe(Q, frames):
    """Paulis Q (m, n) on the framed state -> (Q', sign) on the state without frames: <Q>_framed = sign <Q'>_bare."""
    f = np.asarray(frames)[None, :]
    return CLIFF_PERM[f, Q], CLIFF_SIGN[f, Q].prod(1)


def frame(Q0, frames):
    """Inverse of `unframe` on the codes: Paulis of the bare state -> Paulis of the framed state."""
    inv = np.argsort(CLIFF_PERM, 1)
    return inv[np.asarray(frames)[None, :], Q0]


# ------------------------------------------------------------------------------------------------ one-copy circuits

@dataclass
class Bonds:
    """One layer of two-qubit gates exp(-i/2 (a (XX + YY) + c ZZ)) on the bonds of one parity (bond i = sites i, i+1).
    kind: 'zz' (2 CZ), 'xxz' (3 CZ) or 'singlet' (1 CZ, acts on |00>). commutes: may be exchanged with the next layer."""
    parity: int
    kind: str
    a: object = 0.0
    c: object = 0.0
    commutes: bool = False


@dataclass
class Local:
    """The same single-qubit rotation on every site: name in {'h', 'yplus', 'rx', 'rz'}."""
    name: str
    angle: object = 0.0


def family_ops(family, theta):
    """List of layers for one copy. theta: numbers or qiskit Parameters, see n_params."""
    if family == "tfim":
        ops = [Local("h")]
        for l in range(len(theta) // 2):
            ops += [Bonds(0, "zz", 0.0, theta[2 * l], True), Bonds(1, "zz", 0.0, theta[2 * l]),
                    Local("rx", theta[2 * l + 1])]
        return ops
    if family == "dimer":
        ops = [Bonds(0, "singlet")]
        for l in range(len(theta) // 2):
            ops.append(Bonds((l + 1) % 2, "xxz", theta[2 * l], theta[2 * l + 1]))
        return ops
    if family == "quench":
        ops = [Local("yplus")]
        for l in range(len(theta) // 3):
            ops += [Bonds(0, "zz", 0.0, theta[3 * l], True), Bonds(1, "zz", 0.0, theta[3 * l]),
                    Local("rx", theta[3 * l + 1]), Local("rz", theta[3 * l + 2])]
        return ops
    raise ValueError(family)


def bond_unitary(b):
    if b.kind == "singlet":
        # |00> -> (|01> - |10>)/sqrt2, as X(0) H(0) X(1) CX(0, 1)
        H = (X + Z) / np.sqrt(2)
        CX = np.eye(4)[[0, 1, 3, 2]]
        return CX @ np.kron(H @ X, X)
    a, c = float(b.a), float(b.c)
    U = np.zeros((4, 4), complex)
    U[0, 0] = U[3, 3] = np.exp(-0.5j * c)
    U[1, 1] = U[2, 2] = np.exp(0.5j * c) * np.cos(a)
    U[1, 2] = U[2, 1] = -1j * np.exp(0.5j * c) * np.sin(a)
    return U


def local_unitary(l):
    if l.name == "h":
        return (X + Z) / np.sqrt(2)
    if l.name == "yplus":
        return np.diag([1, 1j]) @ (X + Z) / np.sqrt(2)
    t = float(l.angle)
    P = X if l.name == "rx" else Z
    return np.cos(t / 2) * np.eye(2) - 1j * np.sin(t / 2) * P


def bonds_of(parity, n):
    return list(range(parity, n - 1, 2))


def ap1(psi, U, i, n):
    t = psi.reshape(-1, 2 ** i, 2, 2 ** (n - i - 1))
    return np.einsum("ab,txbz->txaz", U, t).reshape(psi.shape)


def ap2(psi, U, i, n):
    t = psi.reshape(-1, 2 ** i, 4, 2 ** (n - i - 2))
    return np.einsum("ab,txbz->txaz", U, t).reshape(psi.shape)


def apply_op(psi, op, n):
    if isinstance(op, Local):
        U = local_unitary(op)
        for i in range(n):
            psi = ap1(psi, U, i, n)
        return psi
    U = bond_unitary(op)
    for i in bonds_of(op.parity, n):
        psi = ap2(psi, U, i, n)
    return psi


def chain_state(family, theta, n):
    psi = np.zeros((1, 2 ** n), complex)
    psi[0, 0] = 1
    for op in family_ops(family, theta):
        psi = apply_op(psi, op, n)
    return psi[0]


def hamiltonian(family, n, info):
    if family == "tfim":
        return ph.tfim(n, info["h"])
    if family == "dimer":
        Xo, Yo, Zo = ph._site_ops(n)
        return sum((1.0 if i % 2 == 0 else info["j"]) * (Xo[i] @ Xo[i + 1] + Yo[i] @ Yo[i + 1]
                                                        + info["delta"] * Zo[i] @ Zo[i + 1]) for i in range(n - 1)).tocsr()
    raise ValueError(family)


def optimise(family, n, info, layers):
    """Variational parameters that minimise the energy (exact statevector). Returns theta, energy."""
    from scipy.optimize import minimize
    H = hamiltonian(family, n, info)

    def energy(t):
        q = chain_state(family, t, n)
        return np.vdot(q, H @ q).real
    starts = ([np.tile([-0.4, -0.7], layers)] if family == "tfim" else
              [np.array([0.1, 0.1, 0.4, 0.4] * ((layers + 1) // 2))[:2 * layers]])
    best = min((minimize(energy, x0, method="BFGS") for x0 in starts), key=lambda r: r.fun)
    return best.x, best.fun


LAYERS = {"tfim": 1, "dimer": 2, "quench": 2}
N_OPT = 8   # variational angles are optimised on 8 sites and used at every n (bulk angles depend weakly on n)


def random_state(family, n, rng, layers=None):
    """One unknown state: random physical parameters, circuit angles, random local axes."""
    layers = layers or LAYERS[family]
    if family == "tfim":
        info = dict(h=float(rng.uniform(1.0, 1.6)))
        theta, _ = optimise(family, min(n, N_OPT), info, layers)
    elif family == "dimer":
        info = dict(j=float(rng.uniform(0.2, 0.6)), delta=float(rng.uniform(0.5, 1.5)))
        theta, _ = optimise(family, min(n, N_OPT), info, layers)
    else:
        tau = float(rng.uniform(0.2, 0.45))
        info = dict(tau=tau)
        theta = np.tile([2 * tau, 2 * tau * HX, 2 * tau * HZ], layers)
    return dict(family=family, n=n, info=info, theta=np.asarray(theta, float),
                frames=rng.integers(0, 24, n))


# ------------------------------------------------------------------------------------------------ two-copy schedule

@dataclass
class Step:
    """One physical step of the two-copy circuit: 'swap' (kwarg cz per pair) or an op on copy 'A' or 'B'."""
    what: str
    op: object = None
    cz: int = 0


def schedule(ops):
    """Order the layers of both copies on the line. In config c copy A has the bonds of parity 1 - c native, copy B
    those of parity c. Greedy: run everything that is native, then swap."""
    queue = {"A": list(ops), "B": list(ops)}
    touched = {"A": False, "B": False}
    steps, c = [], 0
    while queue["A"] or queue["B"]:
        for w in ("A", "B"):
            native = 1 - c if w == "A" else c
            q = queue[w]
            while q:
                if isinstance(q[0], Local) or q[0].parity == native:
                    k = 0
                elif q[0].commutes and len(q) > 1 and isinstance(q[1], Bonds) and q[1].parity == native:
                    k = 1
                else:
                    break
                op = q.pop(k)
                if k == 1:   # the skipped layer stays first, and must not be exchanged with what follows it
                    q[0] = Bonds(q[0].parity, q[0].kind, q[0].a, q[0].c, False)
                steps.append(Step(w, op))
                touched[w] = True
        if queue["A"] or queue["B"]:
            # moving a register that is still |0>^n needs 2 CX instead of 3
            steps.append(Step("swap", None, 3 if touched["A"] and touched["B"] else 2))
            c = 1 - c
    return steps


CZ_COST = {"zz": 2, "xxz": 3, "singlet": 1}


def cz_count(ops, n):
    """Two-qubit gates of the whole two-copy circuit, Bell measurement included."""
    tot = n
    for s in schedule(ops):
        if s.what == "swap":
            tot += s.cz * n
        elif isinstance(s.op, Bonds):
            tot += CZ_COST[s.op.kind] * len(bonds_of(s.op.parity, n))
    return tot


def cz_depth(ops):
    """Layers of CZ gates (gates of the two copies that act on different qubits run in parallel)."""
    d = {"A": 0, "B": 0}
    for s in schedule(ops):
        if s.what == "swap":
            d["A"] = d["B"] = max(d.values()) + s.cz
        elif isinstance(s.op, Bonds):
            d[s.what] += CZ_COST[s.op.kind]
    return max(d.values()) + 1


def position(w, i, c):
    """Place on the line of the qubit that holds copy w of site i in config c."""
    a_first = (i + c) % 2 == 0
    return 2 * i + (0 if (w == "A") == a_first else 1)


# ------------------------------------------------------------------------------------------------ qiskit circuits

def _q_local(qc, l, q):
    if l.name == "h":
        qc.h(q)
    elif l.name == "yplus":
        qc.h(q)
        qc.s(q)
    elif l.name == "rx":
        qc.rx(l.angle, q)
    else:
        qc.rz(l.angle, q)


def _q_bond(qc, b, q0, q1):
    if b.kind == "singlet":
        qc.x(q0)
        qc.h(q0)
        qc.x(q1)
        qc.cx(q0, q1)
    elif b.kind == "zz":
        qc.cx(q0, q1)
        qc.rz(b.c, q1)
        qc.cx(q0, q1)
    else:  # exp(-i/2 (a XX + a YY + c ZZ)) with 3 CX (Vatan, Williams 2004)
        qc.rz(-np.pi / 2, q1)
        qc.cx(q1, q0)
        qc.rz(np.pi / 2 + b.c, q0)
        qc.ry(-b.a - np.pi / 2, q1)
        qc.cx(q0, q1)
        qc.ry(np.pi / 2 + b.a, q1)
        qc.cx(q1, q0)
        qc.rz(np.pi / 2, q0)


def n_params(family, layers):
    return (3 if family == "quench" else 2) * layers


def two_copy_circuit(family, n, layers=None):
    """Parametrised circuit on 2n line qubits: t[k] the family angles, f[3i..3i+2] the U3 angles of the local axes of
    site i. Registers a, b: Bell bits, (-1)^a = X x X, (-1)^b = Z x Z of pair i."""
    from qiskit import ClassicalRegister, QuantumCircuit, QuantumRegister
    from qiskit.circuit import ParameterVector
    layers = layers or LAYERS[family]
    qr, ca, cb = QuantumRegister(2 * n, "q"), ClassicalRegister(n, "a"), ClassicalRegister(n, "b")
    qc = QuantumCircuit(qr, ca, cb, name=f"{family}{n}")
    t, f = ParameterVector("t", n_params(family, layers)), ParameterVector("f", 3 * n)
    c, touched = 0, {"A": False, "B": False}
    for s in schedule(family_ops(family, list(t))):
        if s.what == "swap":
            for i in range(n):
                a, b = position("A", i, c), position("B", i, c)
                if touched["A"] and touched["B"]:
                    qc.cx(a, b)
                    qc.cx(b, a)
                    qc.cx(a, b)
                else:
                    src, dst = (a, b) if touched["A"] else (b, a)
                    qc.cx(src, dst)
                    qc.cx(dst, src)
            c = 1 - c
        else:
            touched[s.what] = True
            if isinstance(s.op, Local):
                for i in range(n):
                    _q_local(qc, s.op, position(s.what, i, c))
            else:
                for i in bonds_of(s.op.parity, n):
                    _q_bond(qc, s.op, position(s.what, i, c), position(s.what, i + 1, c))
    for i in range(n):
        for w in "AB":
            qc.u(f[3 * i], f[3 * i + 1], f[3 * i + 2], position(w, i, c))
    for i in range(n):
        a, b = position("A", i, c), position("B", i, c)
        qc.cx(a, b)
        qc.h(a)
    qc.barrier()
    for i in range(n):
        qc.measure(position("A", i, c), ca[i])
        qc.measure(position("B", i, c), cb[i])
    return qc


def one_copy_circuit(family, n, layers=None):
    """One copy on a line of n qubits, measured in a per-site Pauli basis. The parameters f are the U3 angles of
    (basis change) x (local axes), so the same circuit serves every basis. Register b: the bits."""
    from qiskit import ClassicalRegister, QuantumCircuit, QuantumRegister
    from qiskit.circuit import ParameterVector
    layers = layers or LAYERS[family]
    qr, cb = QuantumRegister(n, "q"), ClassicalRegister(n, "b")
    qc = QuantumCircuit(qr, cb, name=f"{family}{n}_single")
    t, f = ParameterVector("t", n_params(family, layers)), ParameterVector("f", 3 * n)
    for op in family_ops(family, list(t)):
        if isinstance(op, Local):
            for i in range(n):
                _q_local(qc, op, i)
        else:
            for i in bonds_of(op.parity, n):
                _q_bond(qc, op, i, i + 1)
    for i in range(n):
        qc.u(f[3 * i], f[3 * i + 1], f[3 * i + 2], i)
    qc.barrier()
    qc.measure(range(n), range(n))
    return qc


# Clifford that maps the measured Pauli to Z: index in the table, for basis code 1..3
def _basis_cliffords():
    out = [0]
    for b in (1, 2, 3):   # C^dag Z C = + b
        out.append(next(k for k in range(24) if CLIFF_PERM[k][3] == b and CLIFF_SIGN[k][3] == 1))
    return out


BASIS_CLIFF = _basis_cliffords()


def _compose(k2, k1):
    """Index of the Clifford C2 C1."""
    U = CLIFF_U[k2] @ CLIFF_U[k1]
    ov = np.abs(np.einsum("kab,ab->k", CLIFF_U.conj(), U))
    return int(np.argmax(ov))


COMPOSE = np.array([[_compose(a, b) for b in range(24)] for a in range(24)])


def bind_rows(qc_isa, states, bases=None):
    """Parameter rows in the circuit's own parameter order. bases: optional (S, M, n) Pauli bases for the one-copy
    circuit; the result then has shape (S * M, params), else (S, params)."""
    names = [p.name for p in qc_isa.parameters]
    rows = []
    for s, st in enumerate(states):
        fr = st["frames"]
        sets = [fr] if bases is None else COMPOSE[np.array(BASIS_CLIFF)[bases[s]], fr[None, :]]
        for g in sets:
            ang = CLIFF_ANGLES[g].reshape(-1)
            vals = {f"f[{k}]": v for k, v in enumerate(ang)}
            vals.update({f"t[{k}]": v for k, v in enumerate(st["theta"])})
            rows.append([vals[m] for m in names])
    return np.array(rows)


# ------------------------------------------------------------------------------------------------ layout

def line_cost(backend, e2_floor=5e-4):
    """Per-qubit and per-coupler costs (approximate error weights) from the backend's calibration."""
    t = backend.target
    gate = [o for o in ("cz", "ecr", "cx") if o in t.operation_names][0]
    qc, ec = {}, {}
    for q in range(t.num_qubits):
        m, sx, qp = t["measure"].get((q,)), t["sx"].get((q,)), t.qubit_properties[q]
        if m is None or m.error is None or sx is None or sx.error is None or qp is None or not qp.t1 or not qp.t2:
            continue
        if m.error > 0.05 or sx.error > 5e-3 or qp.t1 < 40e-6 or qp.t2 < 20e-6:
            continue
        qc[q] = dict(ro=float(m.error), sx=float(sx.error), t1=float(qp.t1), t2=float(qp.t2))
    for (a, b), p in t[gate].items():
        if p is None or p.error is None or p.error > 0.02 or a not in qc or b not in qc:
            continue
        ec[(a, b)] = ec[(b, a)] = max(float(p.error), e2_floor)
    return qc, ec


def best_line(backend, length, cz_inside, cz_across, depth_s, starts=None, beam=400):
    """Beam search for the line of `length` qubits with the smallest expected error weight. cz_inside / cz_across:
    average number of two-qubit gates on a coupler inside a pair / between pairs; depth_s: circuit duration."""
    qc, ec = line_cost(backend)
    adj = {}
    for (a, b) in ec:
        adj.setdefault(a, []).append(b)

    def wq(q):
        c = qc[q]
        return 2 * c["ro"] + depth_s * (0.5 / c["t1"] + 0.5 / c["t2"]) + 6 * c["sx"]
    paths = [(wq(q), (q,)) for q in (starts or adj)]
    for k in range(1, length):
        new = []
        g = cz_inside if k % 2 == 1 else cz_across
        for w, p in paths:
            for b in adj[p[-1]]:
                if b not in p:
                    new.append((w + wq(b) + 1.25 * g * ec[(p[-1], b)], p + (b,)))
        new.sort(key=lambda x: x[0])
        # keep the beam diverse: at most a few paths per end point
        cnt, paths = {}, []
        for w, p in new:
            if cnt.get(p[-1], 0) < max(4, beam // 100):
                cnt[p[-1]] = cnt.get(p[-1], 0) + 1
                paths.append((w, p))
        if not paths:
            raise RuntimeError("no line of that length")
    return list(paths[0][1]), float(paths[0][0])


# ------------------------------------------------------------------------------------------------ noise prediction

@dataclass
class Noise:
    """Pauli error rates of the chip as seen on the line (positions 0..2n-1).
    p2[j]: error probability per CZ on the coupler (j, j+1); p1: per single-qubit gate; ro[j]: readout flip;
    init[j]: chance to start in |1>; idle[j]: (px + py + pz) per CZ-layer time, split between T1 and T2."""
    p2: np.ndarray
    p1: np.ndarray
    ro: np.ndarray
    init: np.ndarray
    idle_xy: np.ndarray
    idle_z: np.ndarray

    @staticmethod
    def from_backend(backend, line, init=0.0, extra_cz=0.0, scale=1.0, layer_s=130e-9):
        qc, ec = line_cost(backend)
        L = len(line)
        p2 = np.array([1.25 * scale * (ec[(line[j], line[j + 1])] + extra_cz) for j in range(L - 1)])
        t1 = np.array([qc[q]["t1"] for q in line])
        t2 = np.minimum(np.array([qc[q]["t2"] for q in line]), 2 * t1)
        return Noise(p2, np.array([1.5 * scale * qc[q]["sx"] for q in line]),
                     np.array([scale * qc[q]["ro"] for q in line]), np.full(L, init),
                     scale * layer_s / (2 * t1), scale * np.clip(layer_s / (2 * t2) - layer_s / (4 * t1), 0, None))


SX_PER_CZ = 1.0    # single-qubit pulses charged to each qubit per CZ


def _error_sites(steps, n, nz):
    """All places where a Pauli error can enter: list of (step index, kind, sites, prob). An error on a pair inside a
    swap can hit both copies; a depolarizing error on a gate's own qubits can be moved to the end of that gate."""
    out = []
    c = 0
    clock = np.zeros(2 * n)

    def one(k, w, i, p):
        if p > 0:
            out.append((k, "1", ((w, i),), p))

    def idle(k, w, i, layers):
        j = position(w, i, c)
        if layers > 0:
            out.append((k, "xy", ((w, i),), nz.idle_xy[j] * layers))
            out.append((k, "z", ((w, i),), nz.idle_z[j] * layers))
    for i in range(n):
        for w in "AB":
            out.append((-1, "x", ((w, i),), nz.init[position(w, i, 0)]))
    for k, s in enumerate(steps):
        if s.what == "swap":
            for i in range(n):
                a, b = 2 * i, 2 * i + 1
                t0 = max(clock[a], clock[b])
                for w in "AB":
                    idle(k - 1, w, i, t0 - clock[position(w, i, c)])
                    one(k, w, i, SX_PER_CZ * s.cz * nz.p1[a])
                out.append((k, "2", (("A", i), ("B", i)), s.cz * nz.p2[a]))
                clock[a] = clock[b] = t0 + s.cz
            c = 1 - c
        elif isinstance(s.op, Local):
            for i in range(n):
                one(k, s.what, i, 2 * nz.p1[position(s.what, i, c)])
        else:
            m = CZ_COST[s.op.kind]
            for i in bonds_of(s.op.parity, n):
                a, b = sorted((position(s.what, i, c), position(s.what, i + 1, c)))
                assert b == a + 1, "bond is not native"
                t0 = max(clock[a], clock[b])
                for j in (i, i + 1):
                    idle(k - 1, s.what, j, t0 - clock[position(s.what, j, c)])
                    one(k, s.what, j, SX_PER_CZ * m * nz.p1[a])
                out.append((k, "2", ((s.what, i), (s.what, i + 1)), m * nz.p2[a]))
                clock[a] = clock[b] = t0 + m
    last = len(steps) - 1
    end = clock.max()
    for i in range(n):
        for w in "AB":
            idle(last, w, i, end - clock[position(w, i, c)])
            one(last, w, i, 3 * nz.p1[position(w, i, c)])
        out.append((last, "2", (("A", i), ("B", i)), nz.p2[2 * i]))
    return out, c


def _apply_pauli(psi, code, i, n):
    return ap1(psi, ph.PAULI_DENSE[code], i, n) if code else psi


def _masks(Q):
    n = Q.shape[1]
    b = 2 ** np.arange(n - 1, -1, -1)
    return ((Q == 1) | (Q == 2)) @ b, ((Q == 2) | (Q == 3)) @ b, (Q == 2).sum(1)


_PAR = None


def expectations(psi, Q):
    """<psi|Q|psi> for a batch of states psi (T, 2^n) and codes Q (m, n): (T, m)."""
    global _PAR
    psi = np.atleast_2d(psi)
    d = psi.shape[1]
    if _PAR is None or len(_PAR) < d:
        p = np.array([0], dtype=np.int8)
        while len(p) < d:
            p = np.concatenate([p, 1 - p])
        _PAR = p
    xm, zm, ny = _masks(Q)
    idx = np.arange(d)
    out = np.empty((psi.shape[0], len(Q)))
    for k in range(len(Q)):
        s = 1.0 - 2.0 * _PAR[idx & zm[k]]
        # Q|i> = i^ny (-1)^{z.i} |i ^ x>
        v = np.einsum("ti,ti,i->t", psi[:, idx ^ xm[k]].conj(), psi, s)
        out[:, k] = np.real((1j ** ny[k]) * v)
    return out


def noisy_bell_moments(state, Qs, nz, rng, traj=400):
    """E[v_Q] of the two-copy circuit under stochastic Pauli noise, for a list of query arrays Qs on the framed state.
    Every gate between the copies is a swap, so with Pauli errors each trajectory stays a product |psi_A>|psi_B> and
    E[v_Q | trajectory] = <Q>_A <Q>_B; readout flips multiply in. The error-free trajectory is counted exactly and
    `traj` samples cover the rest."""
    n, ops = state["n"], family_ops(state["family"], state["theta"])
    steps = schedule(ops)
    sites, c = _error_sites(steps, n, nz)
    prob = np.array([s[3] for s in sites])
    log0 = np.log1p(-prob).sum()
    p_clean = np.exp(log0)
    Q0 = [unframe(Q, state["frames"])[0] for Q in Qs]
    flat = np.concatenate(Q0)
    raw = np.concatenate(Qs)
    clean = chain_state(state["family"], state["theta"], n)
    a0 = expectations(clean, flat)[0]
    tot = p_clean * a0 ** 2
    if traj and p_clean < 1:
        # sample error patterns conditioned on at least one error
        pats = []
        while len(pats) < traj:
            hit = rng.random((4 * traj, len(prob))) < prob
            hit = hit[hit.any(1)]
            pats += list(hit[:traj - len(pats)])
        acc = np.zeros(len(flat))
        for hit in pats:
            errs = {}
            for j in np.where(hit)[0]:
                k, kind, where, _ = sites[j]
                if kind == "x":
                    codes = (1,)
                elif kind == "z":
                    codes = (3,)
                elif kind == "xy":
                    codes = (int(rng.integers(1, 3)),)
                elif kind == "1":
                    codes = (int(rng.integers(1, 4)),)
                else:
                    r = int(rng.integers(1, 16))
                    codes = (r // 4, r % 4)
                errs.setdefault(k, []).append((where, codes))
            val = np.ones(len(flat))
            for w in "AB":
                mine = {}
                for k, lst in errs.items():
                    for where, codes in lst:
                        for (ww, i), cd in zip(where, codes):
                            if ww == w and cd:
                                mine.setdefault(k, []).append((i, cd))
                if not mine:
                    val = val * a0
                    continue
                psi = np.zeros((1, 2 ** n), complex)
                psi[0, 0] = 1
                for i, cd in mine.get(-1, []):
                    psi = _apply_pauli(psi, cd, i, n)
                for k, s in enumerate(steps):
                    if s.what == w:
                        psi = apply_op(psi, s.op, n)
                    for i, cd in mine.get(k, []):
                        psi = _apply_pauli(psi, cd, i, n)
                val = val * expectations(psi, flat)[0]
            acc += val
        tot = tot + (1 - p_clean) * acc / traj
    # readout: X x X from the bit of A, Z x Z from the bit of B, Y x Y from both
    pa = np.array([position("A", i, c) for i in range(n)])
    pb = np.array([position("B", i, c) for i in range(n)])
    fa, fb = 1 - 2 * nz.ro[pa], 1 - 2 * nz.ro[pb]
    xa, zb = (raw == 1) | (raw == 2), (raw == 2) | (raw == 3)
    tot = tot * np.where(xa, fa[None], 1.0).prod(1) * np.where(zb, fb[None], 1.0).prod(1)
    cuts = np.cumsum([len(q) for q in Qs])[:-1]
    return np.split(tot, cuts), p_clean


# ------------------------------------------------------------------------------------------------ queries

def sample_strong(psi, m, rng, thr=0.5):
    """m Pauli strings drawn uniformly from {Q != I : |<Q>| >= thr} (repeats allowed when there are few). Proposal:
    Bell sampling, prob <Q>^2 / 2^n, by its X part and then its Z part; uniform after accepting with (thr / <Q>)^2."""
    d = len(psi)
    n = int(np.log2(d))
    p = np.abs(psi) ** 2

    def wht(v):
        v = v.copy()
        for i in range(n):
            t = v.reshape(2 ** i, 2, -1)
            v = np.stack([t[:, 0] + t[:, 1], t[:, 0] - t[:, 1]], 1).reshape(-1)
        return v
    px = np.clip(wht(wht(p) ** 2) / d, 0, None)
    px /= px.sum()
    idx = np.arange(d)
    out, vals, cache, tries = [], [], {}, 0
    while len(out) < m:
        tries += 1
        if tries > 400 * m:
            return None, None
        x = int(rng.choice(d, p=px))
        if x not in cache:
            row = np.abs(wht(psi[idx ^ x].conj() * psi)) if np.isrealobj(psi) else np.abs(wht(psi[idx ^ x].conj() * psi))
            cache[x] = row
        a = cache[x]
        q = a ** 2
        z = int(rng.choice(d, p=q / q.sum()))
        if (x == 0 and z == 0) or a[z] < thr or rng.random() > (thr / a[z]) ** 2:
            continue
        xb = (x >> np.arange(n - 1, -1, -1)) & 1
        zb = (z >> np.arange(n - 1, -1, -1)) & 1
        out.append(np.where(xb & zb, 2, np.where(xb, 1, np.where(zb, 3, 0))))
        vals.append(a[z])
    return np.array(out), np.array(vals)


def sample_queries(state, m, rng, strong=0.5, weak=0.1):
    """m query pairs on the framed state: P a strong correlator, R a weak one with the same weight. Returns P, R and the
    exact values alpha_P, alpha_R, c alpha_S (P R = c S), or None if the state has no strong correlator."""
    n = state["n"]
    psi = chain_state(state["family"], state["theta"], n)
    P0, _ = sample_strong(psi, m, rng, strong)
    if P0 is None:
        return None
    w = (P0 != 0).sum(1)
    R0 = np.zeros_like(P0)
    todo = np.arange(m)
    for _ in range(400):
        cand = np.zeros((len(todo), n), int)
        for r, k in enumerate(todo):
            cand[r, rng.permutation(n)[:w[k]]] = rng.integers(1, 4, w[k])
        ok = np.abs(expectations(psi, cand)[0]) <= weak
        R0[todo[ok]] = cand[ok]
        todo = todo[~ok]
        if len(todo) == 0:
            break
    if len(todo):
        return None
    P, R = frame(P0, state["frames"]), frame(R0, state["frames"])
    S, c = ph.product_phase(P, R)

    def val(Q):
        q0, sg = unframe(Q, state["frames"])
        return sg * expectations(psi, q0)[0]
    return P, R, val(P), val(R), c * val(S)


# ------------------------------------------------------------------------------------------------ shot-level simulation

def _wht(v, n):
    for i in range(n):
        t = v.reshape(2 ** i, 2, -1)
        v = np.stack([t[:, 0] + t[:, 1], t[:, 0] - t[:, 1]], 1).reshape(-1)
    return v


def _pick(p, rng):
    c = np.cumsum(p)
    return int(min(np.searchsorted(c, rng.random() * c[-1], side="right"), len(p) - 1))


def _bits(x, n):
    return (x >> np.arange(n - 1, -1, -1)) & 1


def _bell_outcomes(pa, pb, k, n, rng, rows=None):
    """k Bell outcomes (u, w) of the product state pa x pb, one Bell measurement per site. The w bits (Z x Z) say where
    the two bit strings differ, the u bits follow from a Walsh-Hadamard transform of pa[i] pb[i ^ w]."""
    d = 2 ** n
    rows = {} if rows is None else rows
    if "p" not in rows:
        rows["p"] = np.clip(_wht(_wht(np.abs(pa) ** 2, n) * _wht(np.abs(pb) ** 2, n), n), 0, None)
    u, w = np.zeros((k, n), np.int8), np.zeros((k, n), np.int8)
    idx = np.arange(d)
    for s in range(k):
        x = _pick(rows["p"], rng)
        if x not in rows:
            rows[x] = np.abs(_wht(pa * pb[idx ^ x], n)) ** 2
        w[s], u[s] = _bits(x, n), _bits(_pick(rows[x], rng), n)
    return u, w


def framed_state(state):
    n = state["n"]
    psi = chain_state(state["family"], state["theta"], n)[None]
    for i in range(n):
        psi = ap1(psi, CLIFF_U[state["frames"][i]], i, n)
    return psi[0]


def sample_bell_shots(state, K, rng, nz=None):
    """K shots (u, w), each (K, n), of the noisy two-copy circuit; every shot draws its own Pauli errors."""
    n, ops = state["n"], family_ops(state["family"], state["theta"])
    steps = schedule(ops)
    psi0 = framed_state(state)
    if nz is None:
        return _bell_outcomes(psi0, psi0, K, n, rng)
    sites, c = _error_sites(steps, n, nz)
    prob = np.array([s[3] for s in sites])
    hit = rng.random((K, len(prob))) < prob
    bad = hit.any(1)
    u, w = np.zeros((K, n), np.int8), np.zeros((K, n), np.int8)
    good = np.where(~bad)[0]
    u[good], w[good] = _bell_outcomes(psi0, psi0, len(good), n, rng)
    for s in np.where(bad)[0]:
        errs = {"A": {}, "B": {}}
        for j in np.where(hit[s])[0]:
            k, kind, where, _ = sites[j]
            if kind == "2":
                r = int(rng.integers(1, 16))
                codes = (r // 4, r % 4)
            else:
                codes = ({"x": 1, "z": 3, "xy": int(rng.integers(1, 3)), "1": int(rng.integers(1, 4))}[kind],)
            for (ww, i), cd in zip(where, codes):
                if cd:
                    errs[ww].setdefault(k, []).append((i, cd))
        st = []
        for ww in "AB":
            if not errs[ww]:
                st.append(psi0)
                continue
            psi = np.zeros((1, 2 ** n), complex)
            psi[0, 0] = 1
            for i, cd in errs[ww].get(-1, []):
                psi = _apply_pauli(psi, cd, i, n)
            for k, stp in enumerate(steps):
                if stp.what == ww:
                    psi = apply_op(psi, stp.op, n)
                for i, cd in errs[ww].get(k, []):
                    psi = _apply_pauli(psi, cd, i, n)
            for i in range(n):
                psi = ap1(psi, CLIFF_U[state["frames"][i]], i, n)
            st.append(psi[0])
        a, b = _bell_outcomes(st[0], st[1], 1, n, rng)
        u[s], w[s] = a[0], b[0]
    pa = np.array([position("A", i, c) for i in range(n)])
    pb = np.array([position("B", i, c) for i in range(n)])
    u ^= (rng.random(u.shape) < nz.ro[pa]).astype(np.int8)
    w ^= (rng.random(w.shape) < nz.ro[pb]).astype(np.int8)
    return u, w


def sample_pauli_shots(state, K, rng):
    """K noiseless single-copy shots, each in its own random Pauli basis: bases (K, n) codes 1..3, bits (K, n)."""
    n = state["n"]
    psi0 = framed_state(state)
    bases = rng.integers(1, 4, (K, n))
    bits = np.zeros((K, n), np.int8)
    for s in range(K):
        psi = psi0[None]
        for i in range(n):
            psi = ap1(psi, CLIFF_U[BASIS_CLIFF[bases[s, i]]], i, n)
        bits[s] = _bits(_pick(np.abs(psi[0]) ** 2, rng), n)
    return bases, bits


# ------------------------------------------------------------------------------------------------ learners

def v_bell(Q, u, w):
    """+-1 Bell values (m, K) for queries Q (m, n) on shots u, w (K, n)."""
    Q = np.asarray(Q)
    e = ((Q == 1) | (Q == 2)).astype(int) @ u.T.astype(int) + ((Q == 2) | (Q == 3)).astype(int) @ w.T.astype(int) + \
        (Q == 2).sum(1)[:, None]
    return 1 - 2 * (e % 2)


def v_pauli(Q, bases, bits):
    """Pauli-shadow estimates (m, K): 3^weight x sign where the basis matches Q on its support, else 0."""
    out = np.zeros((len(Q), len(bases)))
    for k, q in enumerate(Q):
        s = q > 0
        ok = (bases[:, s] == q[s]).all(1)
        out[k, ok] = 3.0 ** s.sum() * (1 - 2 * (bits[ok][:, s].sum(1) % 2))
    return out


class FamilyModel:
    """What a learner knows if it is told the family and its parameters, but not the local axes: the state without
    them, and the resulting law of neighbouring sites. Used to find the axes from data (composite likelihood of
    neighbouring pairs, exact maximum over 24^n axis choices by dynamic programming) and then to answer queries."""

    def __init__(self, family, theta, n, damp=1.0):
        self.n = n
        self.psi = chain_state(family, theta, n)
        two = []
        for i in range(n - 1):
            Q = np.zeros((16, n), int)
            Q[:, i], Q[:, i + 1] = np.arange(16) // 4, np.arange(16) % 4
            two.append(expectations(self.psi, Q)[0].reshape(4, 4))
        self.two = np.array(two)
        self.damp = damp

    @staticmethod
    def _viterbi(score):
        m, k, _ = score.shape
        best, back = np.zeros(k), []
        for i in range(m):
            t = best[:, None] + score[i]
            back.append(t.argmax(0))
            best = t.max(0)
        f = [int(best.argmax())]
        for b in back[::-1]:
            f.append(int(b[f[-1]]))
        return np.array(f[::-1])

    def axes_from_pauli(self, bases, bits):
        n, P, S = self.n, CLIFF_PERM, CLIFF_SIGN
        score = np.zeros((n - 1, 24, 24))
        for i in range(n - 1):
            for s in range(len(bases)):
                a, b = bases[s, i], bases[s, i + 1]
                sa, sb = (1 - 2 * bits[s, i]) * S[:, a], (1 - 2 * bits[s, i + 1]) * S[:, b]
                t = self.two[i]
                e = 1 + sa[:, None] * t[P[:, a], 0][:, None] + sb[None] * t[0, P[:, b]][None] + \
                    sa[:, None] * sb[None] * t[P[:, a][:, None], P[:, b][None]]
                score[i] += np.log(np.clip(e, 0, None) + 1e-3)
        return self._viterbi(score)

    def axes_from_bell(self, u, w):
        n = self.n
        g = np.zeros((len(u), n, 4))     # v of I, X, Y, Z on each site
        su, sw = 1 - 2 * u.astype(int), 1 - 2 * w.astype(int)
        g[..., 0], g[..., 1], g[..., 3], g[..., 2] = 1, su, sw, -su * sw
        # signs of the axes do not matter for Bell data: one representative per permutation
        rep = {tuple(CLIFF_PERM[k]): k for k in range(24)}
        ks = np.array(list(rep.values()))
        P = CLIFF_PERM[ks]
        damp = self.damp ** ((np.arange(4) > 0).astype(int)[:, None] + (np.arange(4) > 0).astype(int)[None])
        score = np.zeros((n - 1, len(ks), len(ks)))
        for i in range(n - 1):
            t = self.two[i] ** 2 * damp
            for x in range(len(ks)):
                for y in range(len(ks)):
                    T = t[P[x][:, None], P[y][None]]
                    p = np.einsum("sa,ab,sb->s", g[:, i], T, g[:, i + 1])
                    score[i, x, y] = np.log(np.clip(p, 0, None) + 1e-3).sum()
        return ks[self._viterbi(score)]

    def answer(self, axes, P, R, rng):
        """True where P is judged the stronger correlator."""
        a = np.abs(expectations(self.psi, unframe(P, axes)[0])[0])
        b = np.abs(expectations(self.psi, unframe(R, axes)[0])[0])
        return np.where(np.abs(a - b) < 1e-9, rng.random(len(a)) < 0.5, a > b)


def grid(kmax):
    g = np.unique(np.round(2 ** (np.arange(0, 60) / 2)).astype(int))
    return g[g <= kmax]
