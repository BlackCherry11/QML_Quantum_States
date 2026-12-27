"""Where does the extra per-pair loss on IBM hardware come from? Per-pair diagnostics from data we already have.

Every shot of the two-copy learner prepares copy A_i and copy B_i of pair i in the *same* Pauli basis (on supp(P): basis
P_i; off supp(P): Z), as random eigenstates with known signs. For a product of two eigenstates of the same basis the
ideal Bell measurement has one deterministic parity:

    basis Z: w            = sA xor sB        (Z x Z eigenvalue)
    basis X: u            = sA xor sB        (X x X eigenvalue)
    basis Y: u xor w      = sA xor sB xor 1  (Y x Y = - (X x X)(Z x Z))

and the other bit is ideally uniform. So every pair in every shot is a known-answer test of the whole pair channel
(preparation, compiled Bell circuit, readout), with ~10^4 to 10^5 shots per pair and basis in each run. From the bits we
get, per pair, the three contrasts c_X, c_Y, c_Z = E[(-1)^(parity xor ideal)] that set the learner's signal
(E[v_P] = a^2 prod_i c_{P_i, i} for independent pairs), the error asymmetry, the bias of the free bit, shot-to-shot
correlations (leakage / heating / TLS), cross-pair correlations in the same shot (crosstalk), and, in the nested
scaling run, how one pair's contrast changes as more pairs run at the same time.

The same quantities are computed exactly in the pair model of qmem.ibm_run (live calibration saved with each run) and in
variants of it that add one candidate effect each (scaled readout error, scaled gate error, leakage, ...).

Fingerprints used to tell the effects apart (meas / model ratios r_X, r_Y, r_Z of the contrasts):
    extra readout flips on the A bit (u)       : r_X = r_Y < 1, r_Z = 1
    extra readout flips on the B bit (w)       : r_Z = r_Y < 1, r_X = 1
    extra readout flips on both, independent   : r_Y = r_X r_Z
    extra two-qubit depolarizing in the gate   : r_X = r_Y = r_Z
    extra dephasing (Z errors) in the circuit  : hits X and Y, not Z
    simultaneous-operation crosstalk           : contrast of a fixed pair falls as more pairs run at once
    correlated events (leakage bursts, cosmic) : errors correlated between pairs / consecutive shots
"""
import json
import os

import numpy as np

from . import hardware as hw
from . import ibm_run as ir

BASES = {1: "X", 2: "Y", 3: "Z"}


# ------------------------------------------------------------------------------------------------ loading runs

def regenerate_preps(P, a, N, rng):
    bA, sA = ir.sample_product_states(P, a, N, rng)
    bB, sB = ir.sample_product_states(P, a, N, rng)
    return bA, sA, bB, sB


def load_blocks(run_dir, t_index=None):
    """List of blocks (dict) with u, w, basis, sA, sB (T, N, n), the pairs, P, a and a label, from one run folder.

    Runs of ibm_submit.py save the preparations; ibm_scaling.py and ibm_crosstalk.py draw them from a seeded generator,
    so they are regenerated here (and checked against the saved tasks)."""
    cfg = json.load(open(os.path.join(run_dir, "config.json")))
    tk = np.load(os.path.join(run_dir, "tasks.npz"))
    b = np.load(os.path.join(run_dir, "bits.npz"))
    out = []
    if "basisA" in tk.files:  # ibm_submit.py run: (n_t, T, N, n)
        pairs = [ir.PairCal.from_json(p) for p in json.load(open(os.path.join(run_dir, "pairs.json")))]
        ts = cfg["tmem_used_us"] if "tmem_used_us" in cfg else cfg["tmem_us"]
        idx = range(len(ts)) if t_index is None else [t_index]
        for k in idx:
            assert np.array_equal(tk["basisA"][k], tk["basisB"][k])
            out.append(dict(u=b["u"][k], w=b["w"][k], basis=tk["basisA"][k], sA=tk["signA"][k], sB=tk["signB"][k],
                            pairs=pairs, P=tk["P"], a=tk["a"], t_us=float(ts[k]), n=len(pairs),
                            label=f"t={ts[k]:g}us"))
    elif "ns" in cfg:  # ibm_scaling.py
        pairs = [ir.PairCal.from_json(p) for p in json.load(open(os.path.join(run_dir, "pairs.json")))]
        rng = np.random.default_rng(cfg["seed"])
        for n, N in zip(cfg["ns"], cfg["snapshots"]):
            P, R, a = ir.sample_tasks(n, cfg["tasks"], rng)
            assert np.array_equal(P, tk[f"P{n}"]) and np.array_equal(a, tk[f"a{n}"]), "preparations do not regenerate"
            bA, sA, bB, sB = regenerate_preps(P, a, N, rng)
            assert np.array_equal(bA, bB)
            out.append(dict(u=b[f"u{n}"], w=b[f"w{n}"], basis=bA, sA=sA, sB=sB, pairs=pairs[:n], P=P, a=a, t_us=0.0,
                            n=n, label=f"n={n}"))
    else:  # ibm_crosstalk.py
        lay = {k: [ir.PairCal.from_json(p) for p in v]
               for k, v in json.load(open(os.path.join(run_dir, "layouts.json"))).items()}
        rng = np.random.default_rng(cfg.get("seed", 2028))
        n, T, N = cfg["n"], cfg["tasks"], cfg["snapshots"]
        P, R, a = ir.sample_tasks(n, T, rng)
        assert np.array_equal(P, tk["P"]), "preparations do not regenerate"
        for name in ("packed", "spread"):
            bA, sA, bB, sB = regenerate_preps(P, a, N, rng)
            out.append(dict(u=b[f"u_{name}"], w=b[f"w_{name}"], basis=bA, sA=sA, sB=sB, pairs=lay[name], P=P, a=a,
                            t_us=0.0, n=n, label=name))
    return out


# ------------------------------------------------------------------------------------------------ data statistics

def parity_and_ideal(blk):
    """Deterministic parity d and its ideal value (T, N, n), and the free bit f (ideally uniform; for Y: u)."""
    u, w, bs = blk["u"].astype(np.int8), blk["w"].astype(np.int8), blk["basis"]
    ideal = (blk["sA"] ^ blk["sB"]).astype(np.int8)
    d = np.where(bs == 1, u, np.where(bs == 3, w, u ^ w))
    ideal = np.where(bs == 2, ideal ^ 1, ideal)
    f = np.where(bs == 3, u, w)  # free bit: u for Z, w for X; for Y, w (u is then also free)
    return d, ideal, f


def error_indicator(blk):
    d, ideal, _ = parity_and_ideal(blk)
    return (d ^ ideal).astype(np.int8)


def task_counts(blk):
    """Per task, pair and basis (X, Y, Z): shots, errors, shots / errors with ideal parity 0 and 1, and free-bit ones.
    Arrays of shape (T, n, 3). Tasks are the independent unit for bootstrapping."""
    d, ideal, f = parity_and_ideal(blk)
    e = d ^ ideal
    bs = blk["basis"]
    out = {k: np.zeros(e.shape[:1] + e.shape[2:] + (3,)) for k in ("shots", "err", "shots0", "err0", "shots1", "err1", "ones")}
    for j, b in enumerate((1, 2, 3)):
        m = bs == b
        out["shots"][..., j] = m.sum(1)
        out["err"][..., j] = (e * m).sum(1)
        out["shots0"][..., j] = (m & (ideal == 0)).sum(1)
        out["err0"][..., j] = (e * m * (ideal == 0)).sum(1)
        out["shots1"][..., j] = (m & (ideal == 1)).sum(1)
        out["err1"][..., j] = (e * m * (ideal == 1)).sum(1)
        out["ones"][..., j] = (f * m).sum(1)
    return out


def stats_from_counts(cnt, idx=None):
    """Contrasts c (n, 3), err0, err1 and free-bit bias from task counts, summed over tasks idx (all if None)."""
    s = {k: (v if idx is None else v[idx]).sum(0) for k, v in cnt.items()}
    with np.errstate(invalid="ignore", divide="ignore"):
        return dict(c=1 - 2 * s["err"] / s["shots"], err0=s["err0"] / s["shots0"], err1=s["err1"] / s["shots1"],
                    free_bias=1 - 2 * s["ones"] / s["shots"], shots=s["shots"])


def flip_classes(c):
    """Bell-frame flip probabilities from the three contrasts (..., 3): q_u (u only), q_w (w only), q_uw (both).
    For a Pauli error channel in front of the Bell measurement: 1 - c_X = 2 (q_u + q_uw), 1 - c_Z = 2 (q_w + q_uw),
    1 - c_Y = 2 (q_u + q_w). Readout flips of A / B and Z / X errors on the inputs give q_u / q_w; q_uw needs a Y error
    or a correlated two-qubit error (independent readout flips give only q_u q_w ~ 1e-4). Isotropic (depolarizing) errors
    give q_u = q_w = q_uw."""
    x, y, z = (1 - c[..., 0]), (1 - c[..., 1]), (1 - c[..., 2])
    return np.stack([(x + y - z) / 4, (y + z - x) / 4, (x + z - y) / 4], -1)


def pair_rate_from_contrasts(c):
    """Per-qubit information rate of qmem.hardware (leading term): r = (1/4) sum_{Q in X, Y, Z} log2 c_Q^2 (I gives 0)."""
    return 0.25 * np.log2(np.clip(c, 1e-12, None) ** 2).sum(-1)


def signal_check(blk, c):
    """Measured E[v_P] per task vs the independent-pairs prediction a^2 prod_{i in supp P} c_{P_i, i} from the measured
    per-pair contrasts c (n, 3). Returns two arrays (T,)."""
    P = blk["P"]
    meas = ir.v_values(P, blk["u"], blk["w"]).mean(1)
    n = P.shape[1]
    cP = np.where(P != 0, c[np.arange(n)[None, :], np.clip(P - 1, 0, 2)], 1.0).prod(1)
    return meas, blk["a"] ** 2 * cP


def error_correlations(blk, lags=(1, 2, 4, 8, 16, 32)):
    """Same-shot cross-pair error correlation and shot-to-shot memory of the deterministic-parity errors.

    pair_ratio: P(errors on pairs i and j in the same shot) / (p_i p_j), averaged over pairs (1 = independent).
    lag_ratio[L]: P(error at shot s and s+L, same pair, same task) / baseline, where the baseline pairs shots of the
    same task that are >= 16 apart (so differences in error rate between bases / tasks cancel). Shots of one task are
    consecutive rows of the binding array. prev_bit: error rate after the pair's previous raw bits were 1 vs 0 (a
    reset / initialisation error would make the current shot depend on the last measured state)."""
    e = error_indicator(blk).astype(float)
    T, N, n = e.shape
    flat = e.reshape(T * N, n)
    p = flat.mean(0)
    both = (flat.T @ flat) / flat.shape[0]
    iu = np.triu_indices(n, 1)
    pair_ratio = (both / np.outer(p, p))[iu] if n > 1 else np.array([np.nan])

    def co(L):
        return (e[:, L:, :] * e[:, :-L, :]).sum((0, 1)), (T * (N - L))

    far = [L for L in range(16, N // 2)]
    num_far = sum(co(L)[0] for L in far)
    den_far = sum(co(L)[1] for L in far)
    base = num_far / den_far
    lag_ratio = {L: float(np.mean(co(L)[0] / co(L)[1] / base)) for L in lags if L < N}
    u = blk["u"].reshape(T * N, n)
    w = blk["w"].reshape(T * N, n)
    prev_any = (u[:-1] | w[:-1]).astype(bool)
    return dict(p_err=p, pair_ratio=pair_ratio, lag_ratio=lag_ratio,
                err_after_1=float(flat[1:][prev_any].mean()), err_after_0=float(flat[1:][~prev_any].mean()))


# ------------------------------------------------------------------------------------------------ model statistics

def _state(basis, sign):
    v = {1: np.array([1, 1]) / np.sqrt(2), 2: np.array([1, 1j]) / np.sqrt(2), 3: np.array([1, 0])}[basis]
    if sign:
        v = {1: np.array([1, -1]) / np.sqrt(2), 2: np.array([1, -1j]) / np.sqrt(2), 3: np.array([0, 1])}[basis]
    return np.outer(v, v.conj())


# Candidate effects (all zero / one = the calibrated model of qmem.ibm_run):
#   ro_scale    multiply every reported readout flip probability (p10, p01) of A and B ("readout under-reported")
#   ro_add      add a symmetric readout flip probability to A and B
#   e2_scale    multiply the reported CZ error                          ("gate error under-reported")
#   e1_scale    multiply the reported SX error
#   depol_add   extra two-qubit depolarizing probability after the Bell circuit (isotropic gate-like error)
#   deph_add    extra Z-flip probability on each qubit before the Bell circuit (dephasing, e.g. ZZ from spectators)
#   flip_add    extra X-flip probability on each qubit before the Bell circuit
#   leak        probability that each qubit is leaked at readout (a leaked qubit reads 1; the partner is untouched)
#   cphase      coherent conditional-phase error of the CZ, radians (exp(-i cphase/4 Z x Z) after the CZ)
#   init        probability that each qubit starts in |1> instead of |0> (residual thermal excitation / imperfect
#               reset). The preparation gate then makes the opposite eigenstate in every basis, which is a Bloch-vector
#               shrink 1 - 2 init of the prepared state: isotropic, like depolarizing, but before the circuit.
NO_EFFECT = dict(ro_scale=1.0, ro_add=0.0, e2_scale=1.0, e1_scale=1.0, depol_add=0.0, deph_add=0.0, flip_add=0.0,
                 leak=0.0, cphase=0.0, init=0.0)


def _pair_fn(pc, t_mem=0.0, **eff):
    """The noisy pair circuit up to (and including) readout flips, as a map DM -> DM, with candidate effects."""
    from dataclasses import replace
    e = dict(NO_EFFECT, **eff)
    dA, dB, dP = pc.device("A"), pc.device("B"), pc.device("pair")
    dP = replace(dP, e2=min(dP.e2 * e["e2_scale"], 0.7), e1=dP.e1 * e["e1_scale"])
    dA = replace(dA, e1=dA.e1 * e["e1_scale"])
    dB = replace(dB, e1=dB.e1 * e["e1_scale"])
    gates = list(hw.compiled_bell(pc.gate))
    if e["cphase"]:
        k = [i for i, g in enumerate(gates) if len(g.qubits) == 2][0]
        zz = np.diag(np.exp(-0.25j * e["cphase"] * np.array([1, -1, -1, 1])))
        gates.insert(k + 1, hw.Gate("rz", gates[k].qubits, zz))  # zero-duration (like a virtual RZ)

    def ro(c):
        return hw.readout_kraus(min(c.p10 * e["ro_scale"] + e["ro_add"], .5), min(c.p01 * e["ro_scale"] + e["ro_add"], .5))

    roA, roB = ro(dA), ro(dB)
    pz, px, L = e["deph_add"], e["flip_add"], e["leak"]
    leakK = [np.sqrt(1 - L) * np.eye(2), np.sqrt(L) * np.array([[0, 0], [1, 0]]), np.sqrt(L) * np.array([[0, 0], [0, 1]])]

    def fn(rho):
        if e["init"]:
            for j in (0, 1):
                rho.apply(hw.depol_kraus(min(2 * e["init"], 1.0), 1), (j,))
        hw.prep_noise(rho, (0,), dA)
        hw.prep_noise(rho, (1,), dB)
        if t_mem > 0:
            rho.apply(hw.relax_kraus(t_mem, dB.T1, min(dB.T2, 2 * dB.T1)), (1,))
        for j in (0, 1):
            if pz:
                rho.apply([np.sqrt(1 - pz) * hw.PM[0], np.sqrt(pz) * hw.PM[3]], (j,))
            if px:
                rho.apply([np.sqrt(1 - px) * hw.PM[0], np.sqrt(px) * hw.PM[1]], (j,))
        hw.run_noisy(rho, gates, dP, 2)
        if e["depol_add"]:
            rho.apply(hw.depol_kraus(e["depol_add"], 2), (0, 1))
        if L:
            rho.apply(leakK, (0,))
            rho.apply(leakK, (1,))
        rho.apply(roA, (0,))
        rho.apply(roB, (1,))
        return rho

    return fn, gates


def pair_outcomes(pc, t_mem=0.0, **eff):
    """p(u, w) of the pair model for each basis (1..3) and signs (sA, sB): array (4, 2, 2, 4), last index 2 u + w."""
    fn, _ = _pair_fn(pc, t_mem, **eff)
    out = np.zeros((4, 2, 2, 4))
    for b in (1, 2, 3):
        for sa in (0, 1):
            for sb in (0, 1):
                p = np.clip(np.real(np.diag(fn(hw.DM(np.kron(_state(b, sa), _state(b, sb)), 2)).matrix)), 0, None)
                out[b, sa, sb] = p / p.sum()
    return out


def pair_ptm(pc, t_mem=0.0, **eff):
    """16 x 16 PTM (Bell frame, as qmem.ibm_run.pair_ptm) of the pair model with candidate effects."""
    fn, gates = _pair_fn(pc, t_mem, **eff)
    U = hw.ideal_unitary(list(hw.compiled_bell(pc.gate)), 2)
    return hw.ptm_of(lambda rho: fn(rho).unitary(U.conj().T, (0, 1)), 2)


def model_with_effects(pairs, t_mem=0.0, **eff):
    """qmem.hardware.HeteroBellTwoCopy for the pairs with candidate effects (same API as qmem.ibm_run.model)."""
    tabs = [hw.tables_from_pair_ptms(pair_ptm(pc, t_mem, **eff)[None], 1, f"q{pc.A.q}-q{pc.B.q}") for pc in pairs]
    return hw.HeteroBellTwoCopy(tabs, name="model+effects")


def model_stats(po):
    """Contrasts (3,), err0 (3,), err1 (3,), free-bit bias (3,) (X, Y, Z) from pair_outcomes, signs averaged."""
    c, e0, e1, fb = np.zeros(3), np.zeros(3), np.zeros(3), np.zeros(3)
    for j, b in enumerate((1, 2, 3)):
        cs, z0, z1, f = [], [], [], []
        for sa in (0, 1):
            for sb in (0, 1):
                p = po[b, sa, sb].reshape(2, 2)  # [u, w]
                ideal = sa ^ sb ^ (1 if b == 2 else 0)
                if b == 1:
                    pd, pf = p.sum(1), p.sum(0)
                elif b == 3:
                    pd, pf = p.sum(0), p.sum(1)
                else:
                    pd, pf = np.array([p[0, 0] + p[1, 1], p[0, 1] + p[1, 0]]), p.sum(0)
                err = pd[1 - ideal]
                cs.append(1 - 2 * err)
                (z0 if ideal == 0 else z1).append(err)
                f.append(pf[0] - pf[1])
        c[j], e0[j], e1[j], fb[j] = np.mean(cs), np.mean(z0), np.mean(z1), np.mean(f)
    return dict(c=c, err0=e0, err1=e1, free_bias=fb)
