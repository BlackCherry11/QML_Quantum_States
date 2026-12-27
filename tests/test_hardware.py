"""Checks of the hardware noise model (qmem.hardware) against an independent qiskit-aer density-matrix simulation of the
full 2n-qubit circuit: rho x rho, preparation noise, memory idle, every compiled native gate of every pair with
relaxation + depolarizing noise, idle relaxation while waiting, asymmetric readout errors applied to the exact outcome
distribution, then the learner's statistics v_P, v_R computed from the outcome bits."""
import itertools

import numpy as np
import pytest

qiskit_aer = pytest.importorskip("qiskit_aer")
from qiskit import QuantumCircuit  # noqa: E402
from qiskit.circuit.library import UnitaryGate  # noqa: E402
from qiskit.quantum_info import DensityMatrix  # noqa: E402
from qiskit_aer import AerSimulator  # noqa: E402
from qiskit_aer.noise import NoiseModel, depolarizing_error, thermal_relaxation_error  # noqa: E402

from qmem.hardware import (DEVICES, HardwareBellTwoCopy, compiled_bell, compiled_one_hot,  # noqa: E402
                           depol_lambda, encoded_tables, relax_kraus, unencoded_tables)
from qmem.paulis import random_pauli_pair  # noqa: E402

PM = [np.eye(2), np.array([[0, 1], [1, 0]]), np.array([[0, -1j], [1j, 0]]), np.diag([1.0, -1.0])]


def kron_all(ms):
    out = np.eye(1)
    for m in ms:
        out = np.kron(out, m)
    return out


def rho_of(P, a):
    n = len(P)
    return (np.eye(2 ** n) + a * kron_all([PM[c] for c in P])) / 2 ** n


class AerModel:
    """Builds the noisy circuit gate by gate with labelled identity / unitary instructions carrying Aer errors."""

    def __init__(self, dev):
        self.dev = dev
        self.nm = NoiseModel(basis_gates=["unitary"])
        self.labels = {}
        rk1 = relax_kraus(dev.t1q, dev.T1, dev.T2)
        self.l1 = depol_lambda(dev.e1, rk1, 2)
        r2 = relax_kraus(dev.t2q, dev.T1, dev.T2)
        rk2 = [np.kron(a, b) for a in r2 for b in r2]
        self.l2 = depol_lambda(dev.e2, rk2, 4)

    def _relax(self, t):
        return thermal_relaxation_error(self.dev.T1, self.dev.T2, t)

    def label(self, kind, err, nq):
        if kind not in self.labels:
            self.labels[kind] = nq
            self.nm.add_all_qubit_quantum_error(err, [kind])
        return kind

    def idle(self, qc, q, t):
        if t <= 0:
            return
        lab = f"idle_{t:.3e}"
        self.label(lab, self._relax(t), 1)
        qc.append(UnitaryGate(np.eye(2), label=lab), [q])

    def sx_noise(self, qc, q):
        err = self._relax(self.dev.t1q).compose(depolarizing_error(self.l1, 1))
        self.label("prep", err, 1)
        qc.append(UnitaryGate(np.eye(2), label="prep"), [q])

    def gate(self, qc, g, qubits):
        """g: qmem.hardware.Gate on local qubits (0 = A, 1 = B); qubits = physical (A, B)."""
        phys = [qubits[i] for i in g.qubits]
        if g.name == "rz":
            qc.append(UnitaryGate(g.U), phys)
            return
        if len(phys) == 1:
            err = self._relax(self.dev.t1q).compose(depolarizing_error(self.l1, 1))
            lab = "g1"
            self.label(lab, err, 1)
            qc.append(UnitaryGate(g.U, label=lab), phys)
        else:
            r = self._relax(self.dev.t2q)
            err = r.tensor(r).compose(depolarizing_error(self.l2, 2))
            lab = "g2"
            self.label(lab, err, 2)
            # UnitaryGate is little-endian: matrix acts on |phys[1] phys[0]>; g.U is in kron order (phys[0], phys[1])
            U = g.U.reshape(2, 2, 2, 2).transpose(1, 0, 3, 2).reshape(4, 4)
            qc.append(UnitaryGate(U, label=lab), phys)


def schedule_pair(model, qc, gates, qubits, dev):
    """ASAP schedule with idle relaxation, written independently of qmem.hardware.run_noisy."""
    clock = {0: 0.0, 1: 0.0}
    for g in gates:
        if g.name == "rz":
            model.gate(qc, g, qubits)
            continue
        dur = dev.t2q if len(g.qubits) == 2 else dev.t1q
        start = max(clock[j] for j in g.qubits)
        for j in g.qubits:
            model.idle(qc, qubits[j], start - clock[j])
        model.gate(qc, g, qubits)
        for j in g.qubits:
            clock[j] = start + dur
    end = max(clock.values())
    for j in (0, 1):
        model.idle(qc, qubits[j], end - clock[j])


def aer_outcome_probs(dev, n, P, a, t_mem):
    model = AerModel(dev)
    q = 2 * n
    qc = QuantumCircuit(q)
    rho = np.kron(rho_of(P, a), rho_of(P, a))  # kron order A1..An B1..Bn
    # qiskit little-endian: reverse qubit order of the density matrix
    rt = rho.reshape([2] * (2 * q))
    rt = rt.transpose(list(range(q))[::-1] + [q + i for i in range(q)][::-1]).reshape(2 ** q, 2 ** q)
    qc.set_density_matrix(DensityMatrix(rt))
    for j in range(q):
        model.sx_noise(qc, j)
        model.sx_noise(qc, j)
    for i in range(n):
        model.idle(qc, n + i, t_mem)
    gates = compiled_bell(dev.two_qubit_gate)
    for i in range(n):
        schedule_pair(model, qc, gates, (i, n + i), dev)
    qc.save_probabilities()
    sim = AerSimulator(method="density_matrix", noise_model=model.nm)
    probs = sim.run(qc).result().data()["probabilities"]
    # readout confusion, applied classically and independently on every bit
    C = np.array([[1 - dev.p10, dev.p01], [dev.p10, 1 - dev.p01]])
    pt = np.asarray(probs).reshape([2] * q)  # axes: qubit q-1 ... qubit 0
    for ax in range(q):
        pt = np.moveaxis(np.tensordot(C, pt, axes=([1], [ax])), 0, ax)
    return pt  # pt[b_{q-1}, ..., b_0]


def v_values(pt, n, Q):
    q = 2 * n
    ev = 0.0
    for bits in itertools.product(range(2), repeat=q):
        b = bits[::-1]  # b[j] = bit of qubit j
        v = 1
        for i in range(n):
            u, w = b[i], b[n + i]
            c = Q[i]
            v *= [1, (-1) ** u, -(-1) ** (u + w), (-1) ** w][c]
        ev += v * pt[bits]
    return ev


@pytest.mark.parametrize("devname,n,t_mem", [("ibm_pittsburgh", 2, 0.0), ("ibm_brisbane", 2, 20e-6),
                                             ("ibm_fez", 3, 5e-6)])
def test_unencoded_matches_aer(devname, n, t_mem):
    dev = DEVICES[devname].scaled(5.0)  # amplify the noise so that differences would show
    rng = np.random.default_rng(1)
    proto = HardwareBellTwoCopy(unencoded_tables(dev, t_mem))
    for _ in range(3):
        P, R = random_pauli_pair(n, 1, rng)
        a = np.array([0.95 * rng.choice([-1, 1])])
        mp, mr, ms, prob = proto.moments(a, P, R)
        pt = aer_outcome_probs(dev, n, P[0], a[0], t_mem)
        vp = v_values(pt, n, P[0])
        vr = v_values(pt, n, R[0])
        # E[v_P v_R] from the outcome distribution directly
        q = 2 * n
        vpr = 0.0
        for bits in itertools.product(range(2), repeat=q):
            b = bits[::-1]
            x = y = 1
            for i in range(n):
                u, w = b[i], b[n + i]
                x *= [1, (-1) ** u, -(-1) ** (u + w), (-1) ** w][P[0][i]]
                y *= [1, (-1) ** u, -(-1) ** (u + w), (-1) ** w][R[0][i]]
            vpr += x * y * pt[bits]
        assert prob[0] == pytest.approx(1.0, abs=1e-9)
        assert mp[0] == pytest.approx(vp, abs=1e-6)
        assert mr[0] == pytest.approx(vr, abs=1e-6)
        assert ms[0] == pytest.approx(vpr, abs=1e-6)


def test_product_ensemble_is_rho():
    """The single-qubit-gate preparation: mixture of product eigenstates with constrained signs equals (I + a P)/2^n."""
    rng = np.random.default_rng(0)
    for n in (2, 3):
        P, _ = random_pauli_pair(n, 1, rng)
        P = P[0]
        a = 0.95
        acc = np.zeros((2 ** n, 2 ** n), complex)
        for signs in itertools.product((-1, 1), repeat=n):
            sup = [i for i in range(n) if P[i] != 0]
            prod = np.prod([signs[i] for i in sup]) if sup else 1
            w_sign = (1 + a * prod) / 2 / 2 ** (len(sup) - 1) if sup else 1.0
            off = 2.0 ** -(n - len(sup))  # off-support signs pick a uniformly random Z eigenstate
            w = w_sign * off
            state = kron_all([(np.eye(2) + signs[i] * PM[P[i] if P[i] else 3]) / 2 for i in range(n)])
            acc += w * state
        assert np.allclose(acc, rho_of(P, a))


def test_ideal_device_gives_clean_learner():
    dev = DEVICES["ibm_pittsburgh"].with_(e1=0, e2=0, p10=0, p01=0, T1=1e9, T2=1e9)
    rng = np.random.default_rng(2)
    P, R = random_pauli_pair(4, 50, rng)
    a = 0.95 * rng.choice([-1.0, 1.0], 50)
    mp, mr, ms, prob = HardwareBellTwoCopy(unencoded_tables(dev)).moments(a, P, R)
    assert np.allclose(mp, a * a, atol=1e-6) and np.allclose(mr, 0, atol=1e-6)


def test_one_hot_encoder_compiles_and_matches_aer():
    """Encoded stored copy at n = 2 (one block): compare E[v_Q 1{flag}] against Aer on 2 (A) + 4 (B block) qubits."""
    dev = DEVICES["ibm_pittsburgh"].scaled(3.0)
    t_mem = 30e-6
    enc, dec, dpos, apos = compiled_one_hot(dev.two_qubit_gate, 2)
    proto = HardwareBellTwoCopy(encoded_tables(dev, t_mem))
    rng = np.random.default_rng(3)
    model = AerModel(dev)
    for _ in range(2):
        P, R = random_pauli_pair(2, 1, rng)
        a = 0.95 * rng.choice([-1.0, 1.0])
        # qubits: A1=0, A2=1, B block = physical 2..5 with data at 2 + dpos, ancillas at 2 + apos
        q = 6
        order = [0, 1] + [2 + j for j in dpos] + [2 + j for j in apos]
        rho = np.kron(np.kron(rho_of(P[0], a), rho_of(P[0], a)), np.diag([1.0, 0, 0, 0]))
        t6 = rho.reshape([2] * 12)
        inv = list(np.argsort(order))
        rho = t6.transpose(inv + [6 + i for i in inv]).reshape(64, 64)
        rt = rho.reshape([2] * (2 * q))
        rt = rt.transpose(list(range(q))[::-1] + [q + i for i in range(q)][::-1]).reshape(2 ** q, 2 ** q)
        qc = QuantumCircuit(q)
        qc.set_density_matrix(DensityMatrix(rt))
        for j in [0, 1, 2 + dpos[0], 2 + dpos[1]]:
            model.sx_noise(qc, j)
            model.sx_noise(qc, j)
        blk = (2, 3, 4, 5)

        def run_block(gs):
            clock = {j: 0.0 for j in range(4)}
            for g in gs:
                phys = [blk[i] for i in g.qubits]
                if g.name == "rz":
                    qc.append(UnitaryGate(g.U), phys)
                    continue
                dur = dev.t2q if len(phys) == 2 else dev.t1q
                start = max(clock[j] for j in g.qubits)
                for j in g.qubits:
                    model.idle(qc, blk[j], start - clock[j])
                model.gate(qc, g, {i: blk[i] for i in range(4)})
                for j in g.qubits:
                    clock[j] = start + dur
            end = max(clock.values())
            for j in range(4):
                model.idle(qc, blk[j], end - clock[j])

        run_block(enc)
        for j in blk:
            model.idle(qc, j, t_mem)
        run_block(dec)
        gates = compiled_bell(dev.two_qubit_gate)
        for i in range(2):
            schedule_pair(model, qc, gates, (i, 2 + dpos[i]), dev)
        qc.save_probabilities()
        sim = AerSimulator(method="density_matrix", noise_model=model.nm)
        probs = np.asarray(sim.run(qc).result().data()["probabilities"])
        C = np.array([[1 - dev.p10, dev.p01], [dev.p10, 1 - dev.p01]])
        pt = probs.reshape([2] * q)
        for ax in range(q):
            pt = np.moveaxis(np.tensordot(C, pt, axes=([1], [ax])), 0, ax)
        # E[v_P 1{flag = f}] for each ancilla flag f = (bit4, bit5)
        prob, mp, mr, ms, _, _ = proto.exact_table(np.array([a]), P, R)
        for f in range(4):
            e_p = e_0 = 0.0
            for bits in itertools.product(range(2), repeat=q):
                b = bits[::-1]
                if b[2 + apos[0]] * 2 + b[2 + apos[1]] != f:
                    continue
                v = 1
                for i in range(2):
                    u, w = b[i], b[2 + dpos[i]]
                    v *= [1, (-1) ** u, -(-1) ** (u + w), (-1) ** w][P[0][i]]
                e_p += v * pt[bits]
                e_0 += pt[bits]
            assert prob[0, f] == pytest.approx(e_0, abs=1e-6)
            assert mp[0, f] == pytest.approx(e_p, abs=1e-6)
