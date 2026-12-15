"""Two-copy (Bell) vs single-copy learners on states from physical spin-chain sources (qmem.physical).

Task A (strong correlator): families tfim (ground states, h ~ U[0.5, 1.5]), xxz (ground states, Delta ~ U[0.5, 1.5],
random fields U[-0.5, 0.5]) and quench (chaotic Ising chain, |+y>^n evolved for t ~ U[0.5, 2]). Train and test use
different states. Learners: Bell (noiseless, T1 memory noise on the stored copy, IBM Kingston gate/readout/idle
model), Clifford shadows and Pauli shadows (both noiseless).

Task B (entanglement phase): area-law states (tfim / xxz ground states) vs volume-law states (chaotic quench,
t ~ U[6, 12]); half-chain swap test (Bell) vs local randomized measurements (Brydges et al.), noiseless single copy.

Usage: python experiments/run_physical.py --task A|B [--seeds 3] [--procs 4]
Writes results/physical/task{A,B}.csv (one row per accuracy-curve point).
"""
import argparse
import csv
import functools
import os
import sys
import zlib
from multiprocessing import Pool

import numpy as np
from sklearn.linear_model import LogisticRegression

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from qmem import physical as ph  # noqa: E402
from qmem.hardware import DEVICES, pair_channel  # noqa: E402
from qmem.learner import LogisticDecoder, pair_features, query_features  # noqa: E402
from qmem.noise import thermal_relaxation  # noqa: E402
from qmem.sweep import copies_needed, snapshot_grid  # noqa: E402

OUT = os.environ.get("PHYS_OUT", os.path.join(os.path.dirname(__file__), "..", "results", "physical"))
STRONG, WEAK = 0.5, 0.1
GAMMAS = [0.1, 0.3, 0.5]
KINGSTON_TMEM_US = [0, 50, 100]


def yplus(n):
    v = np.array([1, 1j]) / np.sqrt(2)
    psi = v
    for _ in range(n - 1):
        psi = np.kron(psi, v)
    return psi


def make_state(family, n, rng):
    if family == "tfim":
        h = rng.uniform(0.5, 1.5)
        return ph.ground_state(ph.tfim(n, h), seed=int(rng.integers(1 << 30))), dict(h=h)
    if family == "xxz":
        d = rng.uniform(0.5, 1.5)
        f = rng.uniform(-0.5, 0.5, n)
        return ph.ground_state(ph.xxz(n, d, f), seed=int(rng.integers(1 << 30))), dict(delta=d)
    if family == "quench":
        t = rng.uniform(0.5, 2.0)
        return ph.quench(ph.mixed_field_ising(n), yplus(n), t), dict(t=t)
    if family == "thermalized":
        t = rng.uniform(6.0, 12.0)
        return ph.quench(ph.mixed_field_ising(n), yplus(n), t), dict(t=t)
    raise ValueError(family)


# ------------------------------------------------------------------------------------------------ noise settings

def noise_settings(n):
    """label -> ("ptm1", single-qubit PTM on the stored copy) or ("pair", 16x16 pair PTM)."""
    out = {"ideal": None}
    for g in GAMMAS:
        out[f"T1 gamma={g}"] = ("ptm1", thermal_relaxation(g).ptm)
    if n <= 8:
        dev = DEVICES["ibm_kingston"]
        for t in KINGSTON_TMEM_US:
            out[f"Kingston t_mem={t}us"] = ("pair", pair_channel(dev, t * 1e-6, "raw", False, False))
        out["Kingston x2 t_mem=0us"] = ("pair", pair_channel(dev.scaled(2), 0.0, "raw", False, False))
    return out


# ------------------------------------------------------------------------------------------------ task A

def sample_queries(alpha, per_state, rng):
    n = alpha.ndim
    f = alpha.reshape(-1)
    idx = np.arange(1, 4 ** n)
    strong = idx[np.abs(f[1:]) >= STRONG]
    weak = idx[np.abs(f[1:]) <= WEAK]
    ws, ww = (ph.index_to_codes(strong, n) != 0).sum(1), (ph.index_to_codes(weak, n) != 0).sum(1)
    ok = np.isin(ws, ww)
    strong, ws = strong[ok], ws[ok]
    if len(strong) == 0:
        return None
    P = rng.choice(strong, per_state)
    wP = (ph.index_to_codes(P, n) != 0).sum(1)
    R = np.array([rng.choice(weak[ww == x]) for x in wP])
    return ph.index_to_codes(P, n), ph.index_to_codes(R, n)


def build_task_a(n, family, n_states, per_state, rng, settings):
    Ps, Rs, aP, aR, aS = [], [], [], [], []
    bell = {k: ([], [], []) for k in settings}
    for _ in range(n_states):
        q = None
        while q is None:   # a state with no strong correlator of a weight that also has weak ones is redrawn
            psi, _ = make_state(family, n, rng)
            alpha = ph.pauli_vector(psi)
            q = sample_queries(alpha, per_state, rng)
        P, R = q
        S, c = ph.product_phase(P, R)
        _, clash = ph._pauli_product(P, R)
        flat = alpha.reshape(-1)
        ap, ar, as_ = flat[ph.codes_to_index(P)], flat[ph.codes_to_index(R)], c * flat[ph.codes_to_index(S)]
        Ps.append(P), Rs.append(R), aP.append(ap), aR.append(ar), aS.append(as_)
        sgn = (-1.0) ** clash
        for k, s in settings.items():
            if s is None:
                mp, mr, ms = ap ** 2, ar ** 2, flat[ph.codes_to_index(S)] ** 2
            elif s[0] == "ptm1":
                st = ph.apply_single_qubit_ptm(alpha, s[1]).reshape(-1)
                mp = ap * st[ph.codes_to_index(P)]
                mr = ar * st[ph.codes_to_index(R)]
                ms = flat[ph.codes_to_index(S)] * st[ph.codes_to_index(S)]
            else:
                mp = ph.bell_expectations(alpha, P, s[1])
                mr = ph.bell_expectations(alpha, R, s[1])
                ms = ph.bell_expectations(alpha, S, s[1])
            bell[k][0].append(mp), bell[k][1].append(mr), bell[k][2].append(sgn * ms)
    cat = np.concatenate
    return ph.TaskData(n, cat(Ps), cat(Rs), cat(aP), cat(aR), cat(aS),
                       {k: tuple(cat(x) for x in v) for k, v in bell.items()})


def cell_a(proto, train, test, n_snap, rng):
    def feats(d):
        st = proto.simulate(d, n_snap, rng)
        swap = rng.random(len(d)) < 0.5
        fp = query_features(st.s1_p, st.s2_p, n_snap)
        fr = query_features(st.s1_r, st.s2_r, n_snap)
        X = pair_features(np.where(swap[:, None], fr, fp), np.where(swap[:, None], fp, fr))
        return X, (~swap).astype(int)
    Xtr, ytr = feats(train)
    Xte, yte = feats(test)
    dec = LogisticDecoder().fit(Xtr, ytr)
    return float(np.mean(dec.decide(Xte, rng) == yte))


def curve_a(proto, train, test, n, rng, max_snap):
    rows, hits = [], 0
    for N in snapshot_grid(max_snap):
        acc = cell_a(proto, train, test, int(N), rng)
        rows.append((int(N) * proto.copies_per_snapshot, acc))
        hits = hits + 1 if acc >= 0.97 else 0
        if hits >= 2:
            break
    return rows


def job_a(args):
    n, family, seed = args
    rng = np.random.default_rng(np.random.SeedSequence([seed, n, zlib.crc32(family.encode()), 11]))
    settings = noise_settings(n)
    train = build_task_a(n, family, 24, 100, rng, settings)
    test = build_task_a(n, family, 24, 100, rng, settings)
    protos = [ph.PhysBell(k) for k in settings] + [ph.PhysClifford(), ph.PhysPauli()]
    out = []
    for p in protos:
        max_snap = 2 ** 13 if p.copies_per_snapshot == 2 else int(min(2 ** (n + 8), 2 ** 21))
        for M, acc in curve_a(p, train, test, n, rng, max_snap):
            out.append(dict(task="A", family=family, n=n, seed=seed, learner=p.name, copies=M, acc=acc))
    print("done", n, family, seed, flush=True)
    return out


# ------------------------------------------------------------------------------------------------ task B

def b_noise(k):
    out = {"ideal": None}
    for g in GAMMAS:
        out[f"T1 gamma={g}"] = ph.memory_pair_channel(thermal_relaxation(g).ptm)
    dev = DEVICES["ibm_kingston"]
    for t in KINGSTON_TMEM_US:
        out[f"Kingston t_mem={t}us"] = pair_channel(dev, t * 1e-6, "raw", False, False)
    out["Kingston x2 t_mem=0us"] = pair_channel(dev.scaled(2), 0.0, "raw", False, False)
    return out


COPY_GRID_B = [2 ** j for j in range(2, 17)]
NM_GRID = [2, 4, 8, 16, 32, 64]


def _fit_score(lst):
    """lst: list of (split, label, estimates). Logistic regression on the scalar estimate; returns train, test acc."""
    def xy(split):
        X = np.concatenate([e for s, _, e in lst if s == split])[:, None]
        y = np.concatenate([np.full(len(e), lab) for s, lab, e in lst if s == split])
        return X, y
    Xtr, ytr = xy("train")
    Xte, yte = xy("test")
    sc = Xtr.std() or 1.0
    clf = LogisticRegression().fit(Xtr / sc, ytr)
    return float(clf.score(Xtr / sc, ytr)), float(clf.score(Xte / sc, yte))


def job_b(args):
    n, seed = args
    k = n // 2
    rng = np.random.default_rng(np.random.SeedSequence([seed, n, 22]))
    noise = b_noise(k)
    reps = 25
    states, purities = [], []
    for split in ("train", "test"):
        for label, fams in ((0, ("tfim", "xxz")), (1, ("thermalized",))):
            for i in range(20):
                fam = fams[i % len(fams)]
                psi, _ = make_state(fam, n, rng)
                aA = ph.half_chain_alpha(psi, k)
                purities.append(dict(n=n, seed=seed, split=split, family=fam, label=label,
                                     purity=float((aA ** 2).sum() / 2 ** k)))
                swap = {key: ph.swap_expectation(aA, set(range(k)), L) for key, L in noise.items()}
                states.append((split, label, swap, ph.basis_probabilities(aA)))
    out = []
    learners = [(f"bell[{key}]", 0) for key in noise] + [("randomized_meas", nm) for nm in NM_GRID]
    for learner, nm in learners:
        hits = 0
        for M in COPY_GRID_B:
            lst = []
            for split, label, swap, probs in states:
                if nm == 0:
                    N = M // 2
                    e = swap[learner[5:-1]]
                    est = (2 * rng.binomial(N, np.clip((1 + e) / 2, 0, 1), size=reps) - N) / N
                else:
                    if M // nm < 1:
                        break
                    est = ph.rm_purity_estimates(probs, k, M // nm, nm, reps, rng)
                lst.append((split, label, est))
            if len(lst) < len(states):
                continue
            a_tr, a_te = _fit_score(lst)
            out.append(dict(task="B", n=n, seed=seed, learner=learner, copies=M, n_m=nm, acc_train=a_tr, acc=a_te))
            hits = hits + 1 if a_tr >= 0.99 else 0
            if hits >= 2:
                break
    print("done B", n, seed, flush=True)
    return out, purities


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", choices=["A", "B"], required=True)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--procs", type=int, default=4)
    ap.add_argument("--ns", type=int, nargs="*")
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    with Pool(a.procs) as pool:
        if a.task == "A":
            ns = a.ns or [4, 6, 8, 10]
            jobs = [(n, f, s) for n in ns for f in ("tfim", "xxz", "quench") for s in range(a.seeds)]
            jobs.sort(key=lambda j: -j[0])
            rows = [r for res in pool.imap_unordered(job_a, jobs) for r in res]
            path = os.path.join(OUT, "taskA.csv")
        else:
            ns = a.ns or [4, 6, 8, 10, 12, 14]
            jobs = sorted([(n, s) for n in ns for s in range(a.seeds)], key=lambda j: -j[0])
            res = list(pool.imap_unordered(job_b, jobs))
            rows = [r for o, _ in res for r in o]
            pur = [p for _, ps in res for p in ps]
            with open(os.path.join(OUT, "taskB_purities.csv"), "w", newline="") as fh:
                w = csv.DictWriter(fh, fieldnames=list(pur[0]))
                w.writeheader()
                w.writerows(pur)
            path = os.path.join(OUT, "taskB.csv")
    keys = sorted({k for r in rows for k in r}, key=lambda k: list(rows[0]).index(k) if k in rows[0] else 99)
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    print("wrote", path)


if __name__ == "__main__":
    functools.partial  # noqa: B018
    main()
