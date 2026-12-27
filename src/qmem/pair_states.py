"""Entangled hidden states for the two-copy learner, and their circuits on lines of four qubits.

States: rho = (I + a P)(I + b Q)/2^n with commuting Paulis P, Q and a, b = +-0.95. The sites form pairs (1,2), (3,4), ...
On each pair P and Q either anticommute on both sites or commute on both. Across any cut that separates the two sites of
exactly one anticommuting pair, P and Q each split into anticommuting halves, so up to local unitaries on the two sides rho is
a Bell pair of fidelity (1 + |a|)(1 + |b|)/4 = 0.95 next to maximally mixed qubits: it is entangled, and
|<P>| + |<Q>| + |<PQ>| <= 1 for every state separable across that cut (`witness bound`).

Distribution: P uniform; Q given P pair by pair as in `_pair_rule`, which makes P, Q and PQ *each* uniform over the 16
Paulis of every pair. Conditioned on at least one anticommuting pair. The candidate answer P is thus as hard to guess as in the
product-state task: uniform up to the conditioning.

A shot prepares a pure joint eigenstate: a Bell-type state on every anticommuting pair, a product state on the others,
with random signs that multiply to the drawn eigenvalues of P and Q. One circuit covers all cases: Clifford angles
before and after one CZ per pair.

Line of four qubits: q0 q1 q2 q3 = A1 A2 B1 B2; CZ(A1 A2), CZ(B1 B2), SWAP(q1, q2), Bell measurements of (A1, B1) on
(q0, q1) and (A2, B2) on (q2, q3).
"""
import itertools

import numpy as np

from . import ibm_run as ir
from .chain_run import line_cost

A_MAG = ir.A_MAG
PAULI = np.array([np.eye(2), [[0, 1], [1, 0]], [[0, -1j], [1j, 0]], [[1, 0], [0, -1]]], complex)


# ------------------------------------------------------------------------------------------------ tasks

def _pair_rule():
    """(16, 16) table: chance of Q on a pair given P on it (index 4 l1 + l2)."""
    M = np.zeros((16, 16))
    for p in range(16):
        p1, p2 = divmod(p, 4)
        for q in range(16):
            q1, q2 = divmod(q, 4)
            anti = [x and y and x != y for x, y in ((p1, q1), (p2, q2))]
            if p1 == 0 and p2 == 0:
                M[p, q] = (q1 > 0 and q2 > 0) / 9
            elif p1 == 0 or p2 == 0:
                # Q is any letter where P is I, and I or P's letter where P is not
                a, b, x = (q1, q2, p2) if p1 == 0 else (q2, q1, p1)
                M[p, q] = (a > 0 and b in (0, x)) / 6
            elif all(anti):
                M[p, q] = 4 / 9 / 4
            elif not any(anti):
                M[p, q] = (1 / 9 if (q1 > 0) == (q2 > 0) else 1 / 6)
    return M


RULE = _pair_rule()


def _mul(a, b):
    """Letters of the product of two Paulis (I X Y Z = 0 1 2 3), phase dropped."""
    x = lambda l: (l == 1) | (l == 2)  # noqa: E731
    z = lambda l: (l == 2) | (l == 3)  # noqa: E731
    X, Z = x(a) ^ x(b), z(a) ^ z(b)
    return np.where(X & Z, 2, np.where(X, 1, np.where(Z, 3, 0)))


def sample_tasks(n, T, rng):
    """P, Q (hidden pair), R (decoy, uniform over what P can be, not in {P, Q, PQ}), signs a, b. All arrays (T, n) or (T,)."""
    if n % 2:
        raise ValueError("n must be even")

    def draw(size):
        P = rng.integers(0, 16, (size, n // 2))
        Q = (rng.random((size, n // 2, 1)) > np.cumsum(RULE, 1)[P]).sum(-1).clip(max=15)
        P, Q = (np.stack(divmod(x, 4), -1).reshape(size, n) for x in (P, Q))
        anti = (P > 0) & (Q > 0) & (P != Q)
        ok = anti.any(1)
        return P[ok], Q[ok]
    P = np.zeros((0, n), int)
    Q = P.copy()
    while len(P) < 2 * T:
        p, q = draw(8 * T + 64)
        P, Q = np.concatenate([P, p]), np.concatenate([Q, q])
    R, P, Q = P[T:2 * T].copy(), P[:T], Q[:T]
    PQ = _mul(P, Q)
    while True:
        bad = np.where((R == P).all(1) | (R == Q).all(1) | (R == PQ).all(1))[0]
        if not len(bad):
            break
        p, _ = draw(64 * len(bad) + 64)
        R[bad] = p[:len(bad)]
    a, b = (A_MAG * rng.choice([-1.0, 1.0], T) for _ in range(2))
    return P, Q, R, a, b


def pair_generators(P, Q):
    """Per pair: g1, g2 (letters on the two sites, (..., n/2, 2)) that stabilise the prepared state up to signs, whether
    the pair is Bell-type, and the 2 x 2 binary maps giving the sign bits of P and Q from those of g1, g2."""
    p, q = P.reshape(*P.shape[:-1], -1, 2), Q.reshape(*Q.shape[:-1], -1, 2)
    bell = ((p > 0) & (q > 0) & (p != q)).any(-1)
    L = np.where(p > 0, p, np.where(q > 0, q, 3))
    g1 = np.where(bell[..., None], p, np.stack([L[..., 0], 0 * L[..., 0]], -1))
    g2 = np.where(bell[..., None], q, np.stack([0 * L[..., 1], L[..., 1]], -1))
    mp = np.where(bell[..., None], [1, 0], p > 0).astype(int)
    mq = np.where(bell[..., None], [0, 1], q > 0).astype(int)
    return g1, g2, bell, mp, mq


def sample_signs(P, Q, a, b, N, rng):
    """Sign bits r (T, N, n/2, 2) of g1, g2: uniform given the eigenvalues of P and Q, which are +1 with chance
    (1 + a)/2 and (1 + b)/2."""
    _, _, _, mp, mq = pair_generators(P, Q)
    T, n = P.shape
    want = np.stack([rng.random((T, N)) >= ((1 + x) / 2)[:, None] for x in (a, b)], -1).astype(int)
    r = rng.integers(0, 2, (T, N, n // 2, 2))
    while True:
        got = np.stack([(r * m[:, None]).sum((2, 3)) % 2 for m in (mp, mq)], -1)
        t, s = np.where((got != want).any(-1))
        if not len(t):
            return r
        r[t, s] = rng.integers(0, 2, (len(t), n // 2, 2))


# ------------------------------------------------------------------------------------------------ gate angles

def _u(th, ph, la):
    return np.array([[np.cos(th / 2), -np.exp(1j * la) * np.sin(th / 2)],
                     [np.exp(1j * ph) * np.sin(th / 2), np.exp(1j * (ph + la)) * np.cos(th / 2)]])


def _clifford_angles():
    """{(x image, sign, z image, sign): (theta, phi, lambda)} for the 24 single-qubit Cliffords."""
    out = {}
    h = np.pi / 2
    for i, j, k in itertools.product(range(3), range(4), range(4)):
        U = _u(i * h, j * h, k * h)
        im = []
        for s in (1, 3):
            V = U @ PAULI[s] @ U.conj().T
            c = [np.trace(V @ PAULI[l]).real / 2 for l in (1, 2, 3)]
            l = int(np.argmax(np.abs(c)))
            im += [l + 1, int(c[l] < 0)]
        out.setdefault(tuple(im), (i * h, j * h, k * h))
    return out


CLIFF = _clifford_angles()
_POST = np.full((4, 2, 4, 2, 3), np.nan)
for (_x, _sx, _z, _sz), _v in CLIFF.items():
    _POST[_x, _sx, _z, _sz] = _v
_ANY = {1: 2, 2: 3, 3: 1}   # a letter different from the key


def prep_angles(P, Q, r):
    """Angles of one copy: pre (..., n) theta of the gate U(theta, 0, pi) before the CZ (pi/2 = H for Bell-type pairs, 0 otherwise, where
    U(0, 0, pi) = Z does nothing to |0>), post (..., n, 3) after it. P, Q: (T, n); r: (T, N, n/2, 2)."""
    g1, g2, bell, _, _ = pair_generators(P, Q)
    T, N, h, _ = r.shape
    bell = np.broadcast_to(bell[:, None], (T, N, h))
    g1, g2 = (np.broadcast_to(g[:, None], (T, N, h, 2)) for g in (g1, g2))
    pre = np.repeat(np.where(bell, np.pi / 2, 0.0)[..., None], 2, -1)
    # Bell type: CZ|++> has stabilisers XZ, ZX. First site X -> g1[0], Z -> g2[0]; second site Z -> +-g1[1], X -> +-g2[1].
    # Product type: first site Z -> +-g1[0], second site Z -> +-g2[1].
    anyx = np.array([0, _ANY[1], _ANY[2], _ANY[3]])
    x0 = np.where(bell, g1[..., 0], anyx[g1[..., 0]])
    z0 = np.where(bell, g2[..., 0], g1[..., 0])
    s0 = np.where(bell, 0, r[..., 0])
    x1 = np.where(bell, g2[..., 1], anyx[g2[..., 1]])
    z1 = np.where(bell, g1[..., 1], g2[..., 1])
    sx1 = np.where(bell, r[..., 1], 0)
    sz1 = np.where(bell, r[..., 0], r[..., 1])
    post = np.stack([_POST[x0, 0, z0, s0], _POST[x1, sx1, z1, sz1]], -2)
    return pre.reshape(T, N, 2 * h), post.reshape(T, N, 2 * h, 3)


def basis_after(post, basis):
    """Angles of (rotation of `basis` letters to Z) after U(post): what a single-copy measurement needs."""
    rot = {1: _u(np.pi / 2, 0, np.pi), 2: _u(np.pi / 2, 0, np.pi) @ np.diag([1, -1j]), 3: np.eye(2)}
    flat = np.round(np.concatenate([post.reshape(-1, 3) / (np.pi / 2), basis.reshape(-1, 1)], 1)).astype(int)
    key, inv = np.unique(flat, axis=0, return_inverse=True)
    ang = np.zeros((len(key), 3))
    for i, (t, p, l, b) in enumerate(key):
        U = rot[int(b)] @ _u(*(np.array([t, p, l]) * np.pi / 2))
        im = []
        for s in (1, 3):
            V = U @ PAULI[s] @ U.conj().T
            c = [np.trace(V @ PAULI[m]).real / 2 for m in (1, 2, 3)]
            m = int(np.argmax(np.abs(c)))
            im += [m + 1, int(c[m] < 0)]
        ang[i] = CLIFF[tuple(im)]
    return ang[inv.reshape(-1)].reshape(post.shape)


# ------------------------------------------------------------------------------------------------ circuits

# line position -> (copy, site of the pair), before the swap
SLOT = ((0, 0), (0, 1), (1, 0), (1, 1))


def build_circuit(m, two_copy=True):
    """m lines of four. Parameters: pre[4 i + j], and th, ph, la [4 i + j] for position j of line i. Classical bits c[4 i + j]:
    two_copy: u1, w1, u2, w2 (Bell bits of site 1 and site 2); else the four single-copy outcomes A1 A2 B1 B2."""
    from qiskit import ClassicalRegister, QuantumCircuit, QuantumRegister
    from qiskit.circuit import ParameterVector
    k = 4 * m
    qc = QuantumCircuit(QuantumRegister(k, "q"), ClassicalRegister(k, "c"), name="bell" if two_copy else "single")
    pre, th, ph, la = (ParameterVector(x, k) for x in ("pre", "th", "ph", "la"))
    for q in range(k):
        qc.u(pre[q], 0, np.pi, q)
    for i in range(0, k, 2):
        qc.cz(i, i + 1)
    for q in range(k):
        qc.u(th[q], ph[q], la[q], q)
    if two_copy:
        qc.barrier()
        for i in range(0, k, 4):
            qc.swap(i + 1, i + 2)
        for i in range(0, k, 2):
            qc.cx(i, i + 1)
            qc.h(i)
    qc.barrier()
    qc.measure(range(k), range(k))
    return qc


def transpile_for(backend, qc, lines):
    from qiskit.transpiler import generate_preset_pass_manager
    return generate_preset_pass_manager(backend=backend, optimization_level=1, seed_transpiler=0,
                                        initial_layout=[q for ln in lines for q in ln]).run(qc)


def select_lines(backend, m, excess=None):
    """m lines of four neighbouring qubits, no two lines adjacent, best first by expected error weight: outer couplers
    carry 2 CZ, the middle one 3. excess as in decay_run.select_triples."""
    qc, ec = line_cost(backend)
    nb = {}
    for a, b in backend.coupling_map.get_edges():
        nb.setdefault(a, set()).add(b)
        nb.setdefault(b, set()).add(a)
    if excess:
        ec = {(a, b): e + excess["couplers"].get(f"{min(a, b)}-{max(a, b)}", excess["default"])
              for (a, b), e in ec.items() if not {a, b} & set(excess.get("exclude", ()))}
    wq = {q: 2 * c["ro"] + 0.4e-6 * (1 / c["t1"] + 1 / c["t2"]) + 5 * c["sx"] for q, c in qc.items()}
    cand = []
    for (b, c), e in ec.items():
        for a in nb[b] - {c}:
            for d in nb[c] - {b}:
                if (a, b) in ec and (c, d) in ec and a < d:
                    cand.append((sum(wq[q] for q in (a, b, c, d)) + 2.5 * (ec[(a, b)] + ec[(c, d)]) + 3.75 * e, (a, b, c, d)))
    cand.sort()
    used, out = set(), []
    for w, ln in cand:
        if used & set(ln):
            continue
        out.append((ln, float(w)))
        for q in ln:
            used |= {q} | nb[q]
        if len(out) == m:
            return [x for x, _ in out], [w for _, w in out]
    raise RuntimeError(f"only {len(out)} separated lines")


# ------------------------------------------------------------------------------------------------ design

def make_design(rng, m, blocks, witness=()):
    """blocks: (n, tasks, snapshots). A row holds m lines = 2 m sites; k = 2 m // n tasks of size n sit side by side.
    Two-copy rows: arrays per row and pair (= line) of P, Q letters and sign bits of copies A and B. witness: the same triples
    (n, tasks, shots per setting) for the rows where both copies are measured in the letters of P, Q or PQ. Returns a dict."""
    out = {}
    rows = []
    for bi, (n, T, N) in enumerate(blocks):
        k = 2 * m // n
        if T % k:
            raise ValueError("tasks must fill the lines")
        P, Q, R, a, b = sample_tasks(n, T, rng)
        for x, v in zip("PQRab", (P, Q, R, a, b)):
            out[f"{x}{bi}"] = v
        for copy in "AB":
            out[f"r{copy}{bi}"] = sample_signs(P, Q, a, b, N, rng).astype(np.int8)
        rows += [(bi, g, s) for g in range(T // k) for s in range(N)]
    rows = np.array(rows)[rng.permutation(len(rows))]
    out["rows"] = rows.astype(np.int32)
    wrows = []
    for j, (n, T, N) in enumerate(witness):
        k = 2 * m // n
        if T % k:
            raise ValueError("witness tasks must fill the lines")
        P, Q, _, a, b = sample_tasks(n, T, rng)
        out.update({f"wP{j}": P, f"wQ{j}": Q, f"wa{j}": a, f"wb{j}": b,
                    f"wr{j}": np.stack([sample_signs(P, Q, a, b, 3 * N, rng) for _ in range(2)], 2).astype(np.int8)})
        wrows += [(j, g, s) for g in range(T // k) for s in range(3 * N)]
    if wrows:
        out["wrows"] = np.array(wrows)[rng.permutation(len(wrows))].astype(np.int32)
    return out


def _site_view(x, k):
    """(T, N, n, ...) -> (T/k, N, k n, ...)."""
    T, N, n = x.shape[:3]
    return np.moveaxis(x.reshape(T // k, k, N, n, *x.shape[3:]), 1, 2).reshape(T // k, N, k * n, *x.shape[3:])


def row_angles(d, m, blocks):
    """pre (rows, 4 m), post (rows, 4 m, 3) of the two-copy rows, line positions as in SLOT."""
    rows = d["rows"]
    pre, post = np.zeros((len(rows), 4 * m)), np.zeros((len(rows), 4 * m, 3))
    for bi, (n, T, N) in enumerate(blocks):
        sel = rows[:, 0] == bi
        g, s = rows[sel, 1], rows[sel, 2]
        for c, copy in enumerate("AB"):
            a, p = prep_angles(d[f"P{bi}"], d[f"Q{bi}"], d[f"r{copy}{bi}"].astype(int))
            a, p = (_site_view(x, 2 * m // n)[g, s] for x in (a, p))
            for j in range(2):
                pos = 4 * np.arange(m) + 2 * c + j
                pre[np.ix_(sel, pos)], post[np.ix_(sel, pos)] = a[:, j::2], p[:, j::2]
    return pre, post


def _witness_view(d, m):
    """Per witness row, over its 2 m sites: letters of P and Q, sign bits (rows, 2, 2 m) of both copies, measured letters."""
    w, g, s = d["wrows"].T
    P, Q, B = (np.zeros((len(w), 2 * m), int) for _ in range(3))
    r = np.zeros((len(w), 2, 2 * m), int)
    j = 0
    while f"wP{j}" in d:
        i = w == j
        p, q = d[f"wP{j}"], d[f"wQ{j}"]
        k = 2 * m // p.shape[1]
        P[i], Q[i], pq = (x.reshape(-1, 2 * m)[g[i]] for x in (p, q, _mul(p, q)))
        B[i] = np.stack([P[i], Q[i], pq])[s[i] % 3, np.arange(i.sum())]
        x = d[f"wr{j}"]                                     # (T, 3 N, 2, n / 2, 2)
        x = x.reshape(len(p) // k, k, x.shape[1], 2, -1).transpose(0, 2, 3, 1, 4).reshape(len(p) // k, x.shape[1], 2, 2 * m)
        r[i] = x[g[i], s[i]]
        j += 1
    return P, Q, r, np.where(B > 0, B, 3)


def witness_angles(d, m):
    """Angles of the witness rows. Setting = shot index mod 3: P, Q, PQ."""
    P, Q, r, basis = _witness_view(d, m)
    pre, post = np.zeros((len(P), 4 * m)), np.zeros((len(P), 4 * m, 3))
    for c in range(2):
        a, p = (x[:, 0] for x in prep_angles(P, Q, r[:, c].reshape(-1, 1, m, 2)))
        p = basis_after(p, basis)
        for j in range(2):
            pos = 4 * np.arange(m) + 2 * c + j
            pre[:, pos], post[:, pos] = a[:, j::2], p[:, j::2]
    return pre, post


def bindings(qc_isa, pre, post):
    v = {}
    for q in range(pre.shape[1]):
        v[f"pre[{q}]"] = pre[:, q]
        for j, x in enumerate(("th", "ph", "la")):
            v[f"{x}[{q}]"] = post[:, q, j]
    return np.stack([v[p.name] for p in qc_isa.parameters], 1)


# ------------------------------------------------------------------------------------------------ noisy simulation

class LineModel:
    """Exact noisy outcome probabilities of one line, two-copy and single-copy circuit, for the backend's Aer noise."""

    def __init__(self, backend, line, init=0.0, extra_cz=0.0, noise=None):
        from qiskit_aer.noise import NoiseModel
        self.noise = noise if noise is not None else NoiseModel.from_backend(backend)
        self.backend, self.line, self.init, self.extra = backend, line, init, extra_cz
        self.C = [np.array(self.noise._local_readout_errors[(q,)].probabilities) for q in line]

    def _noisy(self, qc):
        """The compiled circuit on the line's four qubits with its noise written in (measurements dropped), as two circuits:
        copy preparation, and what follows the first barrier."""
        from qiskit import QuantumCircuit
        from qiskit_aer import AerSimulator
        from qiskit_aer.noise import depolarizing_error, pauli_error
        t = transpile_for(self.backend, qc, [self.line])
        small, prep = QuantumCircuit(4), None
        if self.init:
            for j in range(4):
                small.append(pauli_error([("X", self.init), ("I", 1 - self.init)]).to_instruction(), [j])
        loc = {q: j for j, q in enumerate(self.line)}
        for ins in t.data:
            op, qs = ins.operation, tuple(t.find_bit(q).index for q in ins.qubits)
            if op.name == "barrier" and prep is None:
                prep, small = small, QuantumCircuit(4)
            if op.name in ("barrier", "measure"):
                continue
            small.append(op, [loc[q] for q in qs])
            err = self.noise._local_quantum_errors.get(op.name, {}).get(qs)
            if err is not None:
                small.append(err.to_instruction(), [loc[q] for q in qs])
            if op.name == "cz" and self.extra:
                small.append(depolarizing_error(self.extra * 16 / 15, 2).to_instruction(), [loc[q] for q in qs])
        return prep, small

    def _read(self, p):
        """Readout flips and qubit order: (rows, 16) in qiskit order -> outcome = sum bit_j 2^(3 - j)."""
        p = p.reshape(-1, 2, 2, 2, 2).transpose(0, 4, 3, 2, 1)
        for j in range(4):
            p = np.moveaxis(np.tensordot(p, self.C[j], axes=([1 + j], [0])), -1, 1 + j)
        p = np.clip(p.reshape(-1, 16), 0, None)
        return p / p.sum(1, keepdims=True)

    def table(self, two_copy=True):
        """(16, 16, 16) outcome law for every pair of product inputs of copies A and B: the copies are independent until the barrier,
        so 16 preparations and one superoperator are enough."""
        from qiskit_aer import AerSimulator
        prep, rest = self._noisy(build_circuit(1, two_copy))
        prep.save_density_matrix([0, 1], label="A")
        prep.save_density_matrix([2, 3], label="B")
        ang = _in_angles()
        V = bindings(prep, np.zeros((16, 4)), np.array([ang[[a, b, a, b]] for a, b in _IN]))
        res = AerSimulator(method="density_matrix").run(
            [prep.assign_parameters(dict(zip(prep.parameters, v))) for v in V]).result()
        A, B = (np.array([np.asarray(res.data(i)[k]) for i in range(16)]) for k in "AB")
        rho = np.einsum("bij,akl->abikjl", B, A).reshape(256, 16, 16)
        if len(rest.data):
            rest.save_superop()
            S = np.asarray(AerSimulator(method="superop").run(rest).result().data(0)["superop"])
        else:
            S = np.eye(256)
        diag = S[np.arange(16) * 17]                         # column-stacked vec: entries (i, i)
        p = (rho.transpose(0, 2, 1).reshape(256, 256) @ diag.T).real
        return self._read(p).reshape(16, 16, 16)

    def probabilities(self, qc, pre, post):
        """(rows, 16) outcome probabilities, outcome = sum bit_j 2^(3 - j), for distinct angle rows."""
        from qiskit_aer import AerSimulator
        prep, rest = self._noisy(qc)
        small = prep.compose(rest)
        small.save_probabilities()
        V = bindings(small, pre, post)
        res = AerSimulator(method="density_matrix").run(
            [small.assign_parameters(dict(zip(small.parameters, v))) for v in V]).result()
        return self._read(np.array([res.data(i)["probabilities"] for i in range(len(V))]))


# The gate errors do not depend on the angles, so the outcome law is bilinear in the two ideal copy states. Each pair state is
# a combination of 16 fixed product states, so 256 input pairs per line give every case.
_IN = [(a, b) for a in range(4) for b in range(4)]          # each site: Z+, Z-, X+, Y+


def _in_angles():
    base = [CLIFF[k] for k in ((1, 0, 3, 0), (1, 0, 3, 1), (2, 0, 1, 0), (1, 0, 2, 0))]   # Z image: Z+, Z-, X+, Y+
    return np.array(base)


def _weights(P2, Q2, r):
    """(K, 16): coefficients of the pair states with letters P2, Q2 (K, 2), signs r (K, 2) in the 16 product inputs."""
    g1, g2 = (g[:, 0] for g in pair_generators(P2, Q2)[:2])
    # Pauli coordinates (I, X, Y, Z) of the inputs, columns Z+, Z-, X+, Y+
    M = np.array([[1, 1, 1, 1], [0, 0, 1, 0], [0, 0, 0, 1], [1, -1, 0, 0]], float)
    Mi = np.linalg.inv(np.kron(M, M))
    K = len(P2)
    t = np.zeros((K, 16))
    t[:, 0] = 1
    k = np.arange(K)
    s1, s2 = 1 - 2 * r[:, 0], 1 - 2 * r[:, 1]
    t[k, 4 * g1[:, 0] + g1[:, 1]] = s1
    t[k, 4 * g2[:, 0] + g2[:, 1]] = s2
    g3 = np.stack([_mul(g1[:, j], g2[:, j]) for j in range(2)], -1)
    ph = np.array([np.trace(PAULI[x] @ PAULI[u] @ PAULI[z]) / 2 * np.trace(PAULI[y] @ PAULI[v] @ PAULI[w]) / 2
                   for (x, y), (u, v), (z, w) in zip(g1, g2, g3)]).real
    t[k, 4 * g3[:, 0] + g3[:, 1]] = s1 * s2 * np.round(ph)
    return t @ Mi.T


def simulate(tables, d, m, blocks, rng):
    """Bits (rows, 4 m) of the two-copy rows from the per-line `LineModel.table`s."""
    rows = d["rows"]
    out = np.zeros((len(rows), 4 * m), np.int8)
    for bi, (n, T, N) in enumerate(blocks):
        k = 2 * m // n
        sel = np.where(rows[:, 0] == bi)[0]
        g, s = rows[sel, 1], rows[sel, 2]
        P, Q = (np.broadcast_to(d[f"{x}{bi}"][:, None], (T, N, n)) for x in "PQ")
        P, Q = (_site_view(x, k)[g, s] for x in (P, Q))
        r = [_site_view(d[f"r{c}{bi}"].reshape(T, N, n), k)[g, s].astype(int) for c in "AB"]
        for i in range(m):
            j = slice(2 * i, 2 * i + 2)
            key = np.concatenate([P[:, j], Q[:, j], r[0][:, j], r[1][:, j]], 1)
            uq, inv = np.unique(key, axis=0, return_inverse=True)
            wA, wB = (_weights(uq[:, :2], uq[:, 2:4], uq[:, c:c + 2]) for c in (4, 6))
            p = np.clip(np.einsum("ka,kb,abo->ko", wA, wB, tables[i]), 0, None)
            p = (p / p.sum(1, keepdims=True))[inv.reshape(-1)]
            o = np.minimum((rng.random(len(p))[:, None] > np.cumsum(p, 1)).sum(1), 15)
            for b in range(4):
                out[sel, 4 * i + b] = (o >> (3 - b)) & 1
    return out


def simulate_witness(tables, d, m, rng):
    """Bits (rows, 4 m) of the witness rows. tables: per line, `LineModel.table(two_copy=False)`; a measured letter is
    obtained by rotating the input states, which is exact for errors that do not depend on the angles."""
    P, Q, rows_r, basis = _witness_view(d, m)
    out = np.zeros((len(P), 4 * m), np.int8)
    for i in range(m):
        for c in range(2):
            j = [2 * i, 2 * i + 1]
            key = np.concatenate([P[:, j], Q[:, j], rows_r[:, c][:, j], basis[:, j]], 1)
            uq, inv = np.unique(key, axis=0, return_inverse=True)
            w = _weights_rotated(uq[:, :2], uq[:, 2:4], uq[:, 4:6], uq[:, 6:8])
            tab = tables[i].reshape(16, 16, 4, 4)
            law = tab[:, 0].sum(-1) if c == 0 else tab[0].sum(1)
            p = np.clip(w @ law, 0, None)
            p = (p / p.sum(1, keepdims=True))[inv.reshape(-1)]
            o = np.minimum((rng.random(len(p))[:, None] > np.cumsum(p, 1)).sum(1), 3)
            out[:, 4 * i + 2 * c], out[:, 4 * i + 2 * c + 1] = o >> 1, o & 1
    return out


def _weights_rotated(P2, Q2, r, basis):
    """Input coefficients of the pair state after the letters `basis` are rotated to Z on each site."""
    M = np.array([[1, 1, 1, 1], [0, 0, 1, 0], [0, 0, 0, 1], [1, -1, 0, 0]], float)
    t = _weights(P2, Q2, r) @ np.kron(M, M).T
    t = t.reshape(-1, 4, 4)
    k = np.arange(len(t))
    # only the diagonal part matters for a Z measurement
    z = np.zeros((len(t), 4, 4))
    z[:, 0, 0] = t[:, 0, 0]
    z[:, 3, 0] = t[k, basis[:, 0], 0]
    z[:, 0, 3] = t[k, 0, basis[:, 1]]
    z[:, 3, 3] = t[k, basis[:, 0], basis[:, 1]]
    return z.reshape(-1, 16) @ np.linalg.inv(np.kron(M, M)).T


# ------------------------------------------------------------------------------------------------ analysis

def site_values(bits):
    """(rows, 2 m, 4): +-1 Bell value of I, X, Y, Z on every site; bits (rows, 4 m) = u1 w1 u2 w2 per line."""
    b = bits.reshape(len(bits), -1, 2)
    su, sw = 1 - 2 * b[..., 0].astype(np.int8), 1 - 2 * b[..., 1].astype(np.int8)
    return np.stack([np.ones_like(su), su, -su * sw, sw], -1)


def pair_contrasts(d, bits, m, blocks, use):
    """Known-answer contrasts (m, 16): mean of s_A s_B v over the rows `use` in which both copies are eigenstates of the pair Pauli
    (index 4 l1 + l2). Paulis not seen get the mean of the others; index 0 is 1."""
    num, den = np.zeros((m, 16)), np.zeros((m, 16))
    v = site_values(bits)
    rows = d["rows"]
    for bi, (n, T, N) in enumerate(blocks):
        k = 2 * m // n
        sel = np.where((rows[:, 0] == bi) & use)[0]
        g, s = rows[sel, 1], rows[sel, 2]
        P, Q = (_site_view(np.broadcast_to(d[f"{x}{bi}"][:, None], (T, N, n)), k)[g, s] for x in "PQ")
        g1, g2, _, _, _ = pair_generators(P, Q)
        rA, rB = (_site_view(d[f"r{c}{bi}"].reshape(T, N, n), k)[g, s].reshape(-1, m, 2) for c in "AB")
        x = 1 - 2 * (rA ^ rB)
        g3 = np.stack([_mul(g1[..., j], g2[..., j]) for j in range(2)], -1)
        for G, sg in ((g1, x[..., 0]), (g2, x[..., 1]), (g3, x[..., 0] * x[..., 1])):
            val = np.take_along_axis(v[sel], G.reshape(len(sel), 2 * m)[..., None], 2)[..., 0]
            val = val.reshape(len(sel), m, 2).prod(2) * sg
            for i in range(m):
                idx = 4 * G[:, i, 0] + G[:, i, 1]
                num[i] += np.bincount(idx, val[:, i], 16)
                den[i] += np.bincount(idx, minlength=16)
    c = np.where(den > 0, num / np.maximum(den, 1), np.nan)
    c = np.where(den >= 50, c, (num[:, 1:].sum(1) / den[:, 1:].sum(1))[:, None])
    c[:, 0] = 1
    return c


def decide(vP, vR, cP, cR, rng, reps=20):
    """Copies grid and per-task accuracy: likelihood ratio with 1 + a^2 c v per snapshot, over random subsets.
    vP, vR: (T, N) +-1 values, cP, cR: (T,) contrasts."""
    from .decay_run import snapshot_grid
    T, N = vP.shape
    lp, lr = (np.log(np.clip(1 + A_MAG ** 2 * c[:, None] * v, 1e-3, None)) for v, c in ((vP, cP), (vR, cR)))
    ks = snapshot_grid(N)
    acc = np.zeros((len(ks), T))
    for _ in range(reps):
        o = np.argsort(rng.random((T, N)), 1)
        x = (np.take_along_axis(lp, o, 1) - np.take_along_axis(lr, o, 1)).cumsum(1)[:, ks - 1]
        acc += np.where(np.abs(x) < 1e-9, 0.5, x > 0).T / reps
    return 2 * ks, acc


def analyse(d, bits, m, blocks, seed=0, folds=2, boot=400):
    from .decay_run import copies_at
    rng = np.random.default_rng(seed)
    rows, v = d["rows"], site_values(bits)
    out = []
    for bi, (n, T, N) in enumerate(blocks):
        k = 2 * m // n
        sel = np.where(rows[:, 0] == bi)[0]
        sel = sel[np.lexsort((rows[sel, 2], rows[sel, 1]))]
        V = v[sel].reshape(T // k, N, k, n, 4).transpose(0, 2, 1, 3, 4).reshape(T, N, n, 4)
        P, R = d[f"P{bi}"], d[f"R{bi}"]
        vP, vR = (np.take_along_axis(V, x[:, None, :, None].repeat(N, 1), 3)[..., 0].prod(2) for x in (P, R))
        lines = np.tile(np.arange(m).reshape(k, n // 2), (T // k, 1))
        grp = np.arange(T) // k
        cP, cR, acc = np.zeros(T), np.zeros(T), None
        for f in range(folds):
            te = grp % folds == f
            c = pair_contrasts(d, bits, m, blocks, ~((rows[:, 0] == bi) & (rows[:, 1] % folds == f)))
            for q, tgt in ((P, cP), (R, cR)):
                tgt[te] = c[lines[te], 4 * q[te, ::2] + q[te, 1::2]].prod(1)
            cp, a = decide(vP[te], vR[te], cP[te], cR[te], rng)
            acc = np.zeros((len(cp), T)) if acc is None else acc
            acc[:, te] = a
        cs = [copies_at(cp, acc[:, rng.integers(0, T, T)].mean(1)) for _ in range(boot)]
        out.append(dict(n=n, copies=cp.tolist(), acc=acc.mean(1).tolist(), c70=copies_at(cp, acc.mean(1)),
                        c70_ci=np.percentile(cs, [2.5, 97.5], method="nearest").tolist(), c90=copies_at(cp, acc.mean(1), 0.9),
                        signal=float(vP.mean()), signal_se=float(vP.mean(1).std() / np.sqrt(T)),
                        signal_product=float(A_MAG ** 2 * cP.mean()), signal_wrong=float(vR.mean())))
    c = pair_contrasts(d, bits, m, blocks, np.ones(len(rows), bool))
    return dict(learners=out, contrast=c.tolist(), rate=float(np.log2(np.clip(c ** 2, 1e-6, None)).mean() / 2))


def analyse_witness(d, bits, m):
    """Per state size, task and copy: <P>, <Q>, <PQ> as measured by single-qubit readout, no correction. W = |P| + |Q| + |PQ| <= 1
    for states separable across the cut described in the module docstring; F = (1 + W)/4 is the fidelity of the encoded Bell pair.
    The signs are those the preparation should give, so W is a linear, unbiased estimate."""
    w, g, s = d["wrows"].T
    res, j = [], 0
    val0 = 1 - 2 * bits.reshape(len(bits), m, 2, 2).transpose(0, 2, 1, 3).reshape(len(bits), 2, 2 * m).astype(int)
    while f"wP{j}" in d:
        P, Q = d[f"wP{j}"], d[f"wQ{j}"]
        T, n = P.shape
        k = 2 * m // n
        PQ = _mul(P, Q)
        ph = np.round([np.prod([np.trace(PAULI[x] @ PAULI[y] @ PAULI[z]) / 2 for x, y, z in zip(*abc)]).real
                       for abc in zip(P, Q, PQ)])           # P Q = ph * (letters of PQ)
        a, b = np.sign(d[f"wa{j}"]), np.sign(d[f"wb{j}"])
        sg, L = np.stack([a, b, a * b * ph]), np.stack([P, Q, PQ]) > 0
        W, V = np.zeros((T, 2)), np.zeros((T, 2))
        for x in range(T):
            i = np.where((w == j) & (g == x // k))[0]
            v = val0[i][:, :, n * (x % k):n * (x % k) + n]
            for q in range(3):
                y = v[s[i] % 3 == q][:, :, L[q, x]].prod(2) * sg[q, x]
                W[x] += y.mean(0)
                V[x] += y.var(0) / len(y)
        res.append(dict(n=n, W=W.tolist(), W_se=np.sqrt(V).tolist(), W_mean=float(W.mean()), W_min=float(W.min()),
                        fidelity_mean=float((1 + W.mean()) / 4), states=2 * T, states_above_bound_3se=int((W - 3 * np.sqrt(V) > 1).sum())))
        j += 1
    return res
