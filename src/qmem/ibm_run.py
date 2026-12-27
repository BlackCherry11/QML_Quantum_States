"""IBM hardware run of the two-copy Bell learner with a stored copy (n qubits, storage time sweep).

One shot = one Bell snapshot = two copies of rho = (I + a P)/2^n, a = +-0.95:

    copy B (stored): U(theta, phi) on each qubit (a random product state of the rho ensemble), then idle t_mem
    copy A (fresh) : U(theta, phi) right before the Bell measurement
    Bell measurement of every pair (A_i, B_i): CX(A_i -> B_i), H(A_i), Z readout of both.

The product-state ensemble (qmem.hardware docstring) averages to rho exactly, but every shot needs a *different* random
product state for A and for B. So each storage time is one circuit with 4n parameters (theta, phi per qubit), and the
Sampler PUB binds T * N parameter rows with shots = 1 (T tasks, N snapshots per task). The same tasks (P, R, a) are used
at every storage time; the random preparations are drawn afresh for each one.

Physical qubits: n couplers (A_i, B_i) chosen from the backend's *current* calibration as a matching (no shared qubits),
best predicted information rate at a reference storage time first. Inside a coupler the qubit with the longer T2 holds
the stored copy B. Bell outcome bits: u_i = bit of A_i ((-1)^u is the X x X eigenvalue), w_i = bit of B_i (Z x Z).

Predictions use the exact pair-channel model of qmem.hardware, with each pair's own calibration: the stored qubit's own
T1, T2 for the storage time, each qubit's own readout flips and SX error, the coupler's two-qubit error.
"""
import json
import warnings
from dataclasses import asdict, dataclass

import numpy as np

from . import hardware as hw
from .learner import LogisticDecoder, fixed_decide, pair_features, query_features
from .paulis import random_pauli_pair
from .protocols import BellTwoCopy
from .sweep import copies_needed

A_MAG = 0.95
DEFAULT_TMEM_US = (0, 25, 50, 75, 100, 125, 150, 175, 200, 225, 250, 275, 300)
REF_TMEM_US = 100.0  # pairs are ranked by their predicted rate at this storage time (T2 matters, not just readout)

# (theta, phi) of U(theta, phi, 0)|0> for the six Pauli eigenstates; index [basis code 1..3][sign 0:+, 1:-]
_ANGLES = {1: ((np.pi / 2, 0.0), (np.pi / 2, np.pi)),
           2: ((np.pi / 2, np.pi / 2), (np.pi / 2, -np.pi / 2)),
           3: ((0.0, 0.0), (np.pi, 0.0))}


# ------------------------------------------------------------------------------------------------ calibration

@dataclass
class QubitCal:
    q: int
    e1: float
    p10: float
    p01: float
    T1: float
    T2: float


@dataclass
class PairCal:
    A: QubitCal
    B: QubitCal
    e2: float
    t2q: float
    t1q: float
    gate: str

    def device(self, which="pair"):
        """hw.Device for the gates of the pair (mean of the two qubits, as in qmem.hardware), or of one qubit."""
        if which == "A" or which == "B":
            c = getattr(self, which)
            return hw.Device(f"q{c.q}", self.gate, c.e1, self.e2, c.p10, c.p01, c.T1, min(c.T2, 2 * c.T1),
                             self.t1q, self.t2q)
        A, B = self.A, self.B
        T1 = 2 / (1 / A.T1 + 1 / B.T1)
        T2 = min(2 / (1 / A.T2 + 1 / B.T2), 2 * T1)
        return hw.Device(f"q{A.q}-q{B.q}", self.gate, (A.e1 + B.e1) / 2, self.e2, (A.p10 + B.p10) / 2,
                         (A.p01 + B.p01) / 2, T1, T2, self.t1q, self.t2q)

    def to_json(self):
        return asdict(self)

    @staticmethod
    def from_json(d):
        return PairCal(QubitCal(**d["A"]), QubitCal(**d["B"]), d["e2"], d["t2q"], d["t1q"], d["gate"])


def _qubit_cal(backend, q):
    t = backend.target
    props = backend.properties()

    def prop(name):
        try:
            return props.qubit_property(q, name)[0]
        except Exception:
            return None

    p10, p01 = prop("prob_meas1_prep0"), prop("prob_meas0_prep1")
    if p10 is None or p01 is None:  # fall back to the symmetric readout error
        m = t["measure"].get((q,))
        p10 = p01 = (m.error if m is not None and m.error is not None else None)
    qp = t.qubit_properties[q] if t.qubit_properties else None
    sx = t["sx"].get((q,))
    if None in (p10, p01) or qp is None or not qp.t1 or not qp.t2 or sx is None or sx.error is None:
        return None
    return QubitCal(q, float(sx.error), float(min(p10, 0.5)), float(min(p01, 0.5)), float(qp.t1), float(qp.t2))


def candidate_pairs(backend):
    """Every working coupler as a PairCal, stored copy on the qubit with the longer T2."""
    warnings.filterwarnings("ignore")
    t = backend.target
    gate = [o for o in ("cz", "ecr", "cx") if o in t.operation_names][0]
    t1q = float(np.median([p.duration for p in t["sx"].values() if p is not None and p.duration]))
    seen, out, qcache = set(), [], {}
    for qs, p in t[gate].items():
        if p is None or p.error is None or p.error >= 0.5:
            continue
        key = tuple(sorted(qs))
        if key in seen:
            continue
        seen.add(key)
        cals = []
        for q in key:
            if q not in qcache:
                qcache[q] = _qubit_cal(backend, q)
            cals.append(qcache[q])
        if any(c is None for c in cals):
            continue
        A, B = sorted(cals, key=lambda c: c.T2)  # B: longer T2
        out.append(PairCal(A, B, float(p.error), float(p.duration or 7e-8), t1q, gate))
    return out


# ------------------------------------------------------------------------------------------------ prediction model

def pair_ptm(pc: PairCal, t_mem, phase=0.0, T2_mem=None):
    """16 x 16 PTM of the pair channel: prep noise (each qubit its own SX error), storage relaxation of B with B's own
    T1, T2, the compiled noisy Bell circuit (pair-mean T1, T2 as in qmem.hardware), each qubit's own readout flips.
    phase: an extra coherent RZ(phase) on B after storage (a measured phase error); T2_mem: replaces B's T2 for the
    storage step (e.g. a measured free-decay T2*)."""
    dA, dB, dP = pc.device("A"), pc.device("B"), pc.device("pair")
    gates = hw.compiled_bell(pc.gate)
    U = hw.ideal_unitary(gates, 2)
    roA, roB = hw.readout_kraus(dA.p10, dA.p01), hw.readout_kraus(dB.p10, dB.p01)

    def fn(rho):
        hw.prep_noise(rho, (0,), dA)
        hw.prep_noise(rho, (1,), dB)
        if t_mem > 0:
            rho.apply(hw.relax_kraus(t_mem, dB.T1, min(T2_mem or dB.T2, 2 * dB.T1)), (1,))
        if phase:
            rho.unitary(np.diag([np.exp(-0.5j * phase), np.exp(0.5j * phase)]), (1,))
        hw.run_noisy(rho, gates, dP, 2)
        rho.apply(roA, (0,))
        rho.apply(roB, (1,))
        rho.unitary(U.conj().T, (0, 1))
        return rho

    return hw.ptm_of(fn, 2)


def pair_tables(pc: PairCal, t_mem, phase=0.0, T2_mem=None):
    return hw.tables_from_pair_ptms(pair_ptm(pc, t_mem, phase, T2_mem)[None], 1, f"q{pc.A.q}-q{pc.B.q}")


def model(pairs, t_mem, phases=None, T2_mem=None):
    """Prediction model. phases / T2_mem: optional per-pair coherent phase and storage T2 (from a calibration)."""
    ph = phases if phases is not None else [0.0] * len(pairs)
    t2 = T2_mem if T2_mem is not None else [None] * len(pairs)
    return hw.HeteroBellTwoCopy([pair_tables(pc, t_mem, float(p), t) for pc, p, t in zip(pairs, ph, t2)],
                                name=f"pred_t{t_mem * 1e6:g}us")


def pair_rate(pc, t_mem):
    return hw.HardwareBellTwoCopy(pair_tables(pc, t_mem)).rate()


def select_pairs(backend, n, ref_tmem_us=REF_TMEM_US, exclude=()):
    """Best n couplers as a matching, ranked by predicted per-qubit rate at the reference storage time."""
    cands = [(pair_rate(pc, ref_tmem_us * 1e-6), pc) for pc in candidate_pairs(backend)
             if pc.A.q not in exclude and pc.B.q not in exclude]
    cands.sort(key=lambda x: -x[0])
    used, out = set(), []
    for r, pc in cands:
        if used & {pc.A.q, pc.B.q}:
            continue
        used |= {pc.A.q, pc.B.q}
        out.append(pc)
        if len(out) == n:
            break
    if len(out) < n:
        raise RuntimeError(f"only {len(out)} usable couplers on {backend.name}")
    return out


# ------------------------------------------------------------------------------------------------ circuits

def _delay(qc, qubits, t_mem, dt, granularity):
    if t_mem <= 0:
        return 0.0
    if dt:
        samples = int(round(t_mem / dt / granularity)) * granularity
        if samples > 0:
            for j in qubits:
                qc.delay(samples, j, unit="dt")
        return samples * dt
    for j in qubits:
        qc.delay(t_mem, j, unit="s")
    return t_mem


def build_circuit(n, t_mem, dt=None, granularity=16, extra_z=None):
    """Virtual circuit on 2n qubits: A_i = 2i, B_i = 2i + 1. Parameters th[0..2n), ph[0..2n) (same index order).
    The delay is rounded to a multiple of `granularity` samples of dt (IBM timing constraint). extra_z: optional n
    angles of a (virtual) RZ applied to each stored qubit B_i right after the delay, used to undo a calibrated phase
    error (see qmem.ibm_run.ramsey_phases). Returns (qc, t_mem actually used)."""
    from qiskit import ClassicalRegister, QuantumCircuit, QuantumRegister
    from qiskit.circuit import ParameterVector
    qr = QuantumRegister(2 * n, "q")
    ca, cb = ClassicalRegister(n, "a"), ClassicalRegister(n, "b")
    qc = QuantumCircuit(qr, ca, cb, name=f"bell_mem_{t_mem * 1e6:g}us")
    th, ph = ParameterVector("th", 2 * n), ParameterVector("ph", 2 * n)
    A = [2 * i for i in range(n)]
    B = [2 * i + 1 for i in range(n)]
    for j in B:
        qc.u(th[j], ph[j], 0.0, j)
    used = _delay(qc, B, t_mem, dt, granularity)
    if extra_z is not None:
        for i, j in enumerate(B):
            if extra_z[i] != 0:
                qc.rz(float(extra_z[i]), j)
    qc.barrier()
    for j in A:
        qc.u(th[j], ph[j], 0.0, j)
    qc.barrier()
    for i in range(n):
        qc.cx(A[i], B[i])
        qc.h(A[i])
    for i in range(n):
        qc.measure(A[i], ca[i])
        qc.measure(B[i], cb[i])
    return qc, used


def build_ramsey(n, t_mem, dt=None, granularity=16, extra_z=None):
    """Phase calibration of the stored qubits in the same setting as the experiment: each B_i is prepared in |+> with
    the same U gate, waits t_mem while every A_i idles in |0> (as in the experiment), then is measured in the basis
    cos(beta_i) X + sin(beta_i) Y (parameter mb[i]; beta = 0 for X, pi/2 for Y). extra_z as in build_circuit (used here
    only to inject a known phase in simulation tests). Classical register 'b' holds the B bits."""
    from qiskit import ClassicalRegister, QuantumCircuit, QuantumRegister
    from qiskit.circuit import ParameterVector
    qr = QuantumRegister(2 * n, "q")
    cb = ClassicalRegister(n, "b")
    qc = QuantumCircuit(qr, cb, name=f"ramsey_{t_mem * 1e6:g}us")
    mb = ParameterVector("mb", n)
    B = [2 * i + 1 for i in range(n)]
    for j in B:
        qc.u(np.pi / 2, 0.0, 0.0, j)
    used = _delay(qc, B, t_mem, dt, granularity)
    if extra_z is not None:
        for i, j in enumerate(B):
            if extra_z[i] != 0:
                qc.rz(float(extra_z[i]), j)
    qc.barrier()
    for i, j in enumerate(B):
        qc.rz(-mb[i], j)
        qc.h(j)
        qc.measure(j, cb[i])
    return qc, used


def ramsey_phases(bits_x, bits_y):
    """bits_*: (shots, n) bools from the X and Y settings. Returns <X>, <Y>, phase = atan2(<Y>, <X>) (the RZ angle the
    stored qubit picked up), contrast = sqrt(<X>^2 + <Y>^2), and the standard error of the phase."""
    ex = 1 - 2 * bits_x.mean(0)
    ey = 1 - 2 * bits_y.mean(0)
    S = bits_x.shape[0]
    ph = np.arctan2(ey, ex)
    c = np.hypot(ex, ey)
    se = np.sqrt(np.clip(1 - ex ** 2, 0, None) * ey ** 2 + np.clip(1 - ey ** 2, 0, None) * ex ** 2) / np.sqrt(S) / \
        np.maximum(c ** 2, 1e-9)
    return ex, ey, ph, c, se


def physical_layout(pairs):
    lay = []
    for pc in pairs:
        lay += [pc.A.q, pc.B.q]
    return lay


def transpile_for(backend, qc, pairs):
    from qiskit.transpiler import generate_preset_pass_manager
    pm = generate_preset_pass_manager(backend=backend, optimization_level=1, initial_layout=physical_layout(pairs),
                                      seed_transpiler=0)
    return pm.run(qc)


def param_order(qc_isa):
    """Names of the ISA circuit's parameters in qiskit's (sorted) order, to build binding arrays."""
    return [p.name for p in qc_isa.parameters]


# ------------------------------------------------------------------------------------------------ tasks and preparations

def sample_tasks(n, T, rng):
    P, R = random_pauli_pair(n, T, rng)
    a = A_MAG * rng.choice([-1.0, 1.0], size=T)
    return P, R, a


def sample_product_states(P, a, N, rng):
    """For each task and snapshot, one product state of the rho ensemble: basis code (1..3) and sign bit (0:+, 1:-)
    per qubit, shape (T, N, n). On supp(P): basis P_k, signs uniform with product = sign (sign +1 w.p. (1 + a)/2).
    Off supp(P): Z basis, uniform sign."""
    T, n = P.shape
    sup = P != 0
    basis = np.where(sup, P, 3)[:, None, :].repeat(N, 1)
    s = rng.integers(0, 2, (T, N, n))
    neg = (rng.random((T, N)) >= ((1 + a) / 2)[:, None]).astype(int)  # 1 means the product of signs is -1
    last = (np.arange(n)[None, :] == (n - 1 - np.argmax(sup[:, ::-1], axis=1))[:, None])  # last support qubit
    par_others = ((s * (sup & ~last)[:, None, :]).sum(-1)) % 2
    fix = (neg + par_others) % 2
    s = np.where(last[:, None, :], fix[:, :, None], s)
    return basis, s


def angles(basis, sign):
    th = np.zeros(basis.shape)
    ph = np.zeros(basis.shape)
    for c in (1, 2, 3):
        for sg in (0, 1):
            m = (basis == c) & (sign == sg)
            th[m], ph[m] = _ANGLES[c][sg]
    return th, ph


def binding_array(qc_isa, n, thA, phA, thB, phB):
    """Rows of parameter values for the ISA circuit. th*/ph*: (T, N, n) for copies A and B. Returns (T*N, 4n)."""
    T, N, _ = thA.shape
    vals = {}
    for i in range(n):
        vals[f"th[{2 * i}]"], vals[f"ph[{2 * i}]"] = thA[..., i], phA[..., i]
        vals[f"th[{2 * i + 1}]"], vals[f"ph[{2 * i + 1}]"] = thB[..., i], phB[..., i]
    cols = [vals[name].reshape(T * N) for name in param_order(qc_isa)]
    return np.stack(cols, axis=1)


# ------------------------------------------------------------------------------------------------ analysis

def v_values(Q, u, w):
    """+-1 estimates v_Q per snapshot from Bell bits u, w (T, N, n)."""
    return 1 - 2 * BellTwoCopy._exponent(Q, u, w)


def features_from_v(vp, vr, idx):
    """Features from the snapshots `idx` (T, N') of each task."""
    sp = np.take_along_axis(vp, idx, 1)
    sr = np.take_along_axis(vr, idx, 1)
    Np = idx.shape[1]
    fp = query_features(sp.sum(1).astype(float), (sp ** 2).sum(1).astype(float), Np)
    fr = query_features(sr.sum(1).astype(float), (sr ** 2).sum(1).astype(float), Np)
    return fp, fr


def snapshot_grid(N):
    g = np.unique(np.round(2 ** (np.arange(0, 40) / 2)).astype(int))
    return g[g <= N]


def train_decoder_on_model(proto, n, N, rng, t_train=4000):
    """The ML step: logistic decoder trained only on simulated experiments of the predicted model (as in the paper,
    the learner is trained on simulation and then applied to hardware data)."""
    P, R, a = sample_tasks(n, t_train, rng)
    st = proto.simulate(n, N, a, P, R, rng)
    fp = query_features(st.s1_p, st.s2_p, N)
    fr = query_features(st.s1_r, st.s2_r, N)
    swap = rng.random(t_train) < 0.5
    X = pair_features(np.where(swap[:, None], fr, fp), np.where(swap[:, None], fp, fr))
    return LogisticDecoder().fit(X, (~swap).astype(int))


def accuracy_curve_from_bits(P, R, u, w, decoders, rng, reps=40, boot=200, per_task=None):
    """Accuracy vs copies (2 per snapshot) on measured data. For each N, `reps` random subsets of N snapshots per task
    and a random query order; reports the mean over reps and a bootstrap-over-tasks standard error.
    decoders: dict N -> LogisticDecoder (or None for the fixed mean estimator only). If per_task is a list, the
    per-task accuracies (copies, learned (T,), fixed (T,)) are appended to it (for bootstrapping copies needed)."""
    T, Nmax, n = u.shape
    vp, vr = v_values(P, u, w), v_values(R, u, w)
    rows = []
    for N in snapshot_grid(Nmax):
        accL = np.zeros((reps, T))
        accF = np.zeros((reps, T))
        for r in range(reps):
            idx = np.argsort(rng.random((T, Nmax)), axis=1)[:, :N]
            fp, fr = features_from_v(vp, vr, idx)
            swap = rng.random(T) < 0.5
            X = pair_features(np.where(swap[:, None], fr, fp), np.where(swap[:, None], fp, fr))
            y = ~swap
            accF[r] = fixed_decide(X, rng, "mean") == y
            dec = decoders.get(int(N)) if decoders else None
            accL[r] = (dec.decide(X, rng) == y) if dec is not None else accF[r]
        per_task_L, per_task_F = accL.mean(0), accF.mean(0)
        if per_task is not None:
            per_task.append((2 * int(N), per_task_L, per_task_F))
        bi = rng.integers(0, T, (boot, T))
        rows.append(dict(copies=2 * int(N), acc_learned=float(per_task_L.mean()),
                         se_learned=float(per_task_L[bi].mean(1).std()), acc_fixed=float(per_task_F.mean()),
                         se_fixed=float(per_task_F[bi].mean(1).std())))
    return rows


def predicted_curve(proto, n, Nmax, decoders, rng, T=20000):
    """Predicted accuracy vs copies for the model, same grid and decoders as the measured curve."""
    rows = []
    for N in snapshot_grid(Nmax):
        P, R, a = sample_tasks(n, T, rng)
        st = proto.simulate(n, int(N), a, P, R, rng)
        fp = query_features(st.s1_p, st.s2_p, N)
        fr = query_features(st.s1_r, st.s2_r, N)
        swap = rng.random(T) < 0.5
        X = pair_features(np.where(swap[:, None], fr, fp), np.where(swap[:, None], fp, fr))
        y = ~swap
        accF = float(np.mean(fixed_decide(X, rng, "mean") == y))
        dec = decoders.get(int(N)) if decoders else None
        accL = float(np.mean(dec.decide(X, rng) == y)) if dec is not None else accF
        rows.append(dict(copies=2 * int(N), acc_learned=accL, acc_fixed=accF))
    return rows


def copies_at(rows, thr, key):
    return copies_needed([(r["copies"], r[key]) for r in rows], thr)


def predicted_signal(proto, P, a):
    """Model E[v_P] for each task (T,)."""
    pb = proto.block_index(P)
    return proto.expect(pb, pb, np.asarray(a, float))[:, 0]


def save_json(path, obj):
    with open(path, "w") as f:
        json.dump(obj, f, indent=1, default=lambda o: o.tolist() if isinstance(o, np.ndarray) else str(o))
