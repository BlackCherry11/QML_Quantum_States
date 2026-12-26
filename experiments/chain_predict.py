"""Prediction for the two-copy learner on spin-chain states prepared on a chip (qmem.chain_run), simulation only.

For each family and size: random states with hidden local axes, 100 query pairs per state (a strong correlator,
|<Q>| >= 0.5, against a weak one, <= 0.1, of the same weight), and the accuracy against copies used of
  bell            two-copy, shot-level simulation of the compiled circuit with the chip's noise; logistic decoder
  clifford, pauli single-copy shadows, noiseless (not told the family)
  axes_pauli      single copy, noiseless, told the family and its parameters: finds the hidden local axes from random
                  Pauli shots and then computes which correlator is strong
  axes_bell       the same knowledge, used on the noisy two-copy shots
  prior           no copies at all: ranks a query by its mean |<Q>| over the training states
Every learned step is trained on one half of the states and tested on the other half.

Usage: python experiments/chain_predict.py [--ns 4 8 12] [--states 24] [--init 0.008] [--backend FakeKingston]
"""
import argparse
import csv
import os
import sys
from multiprocessing import Pool

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from qmem import chain_run as cr  # noqa: E402
from qmem import physical as ph  # noqa: E402
from qmem.learner import LogisticDecoder, pair_features, query_features  # noqa: E402
from qmem.sweep import copies_needed  # noqa: E402

OUT = os.path.join(os.path.dirname(__file__), "..", "results", "chain")
M = 100       # query pairs per state
REPS = 6      # random shot subsets per state and copy number


def noises(backend, line, init):
    return {"ideal": None, "calibration": cr.Noise.from_backend(backend, line),
            "calibration+init": cr.Noise.from_backend(backend, line, init=init),
            "calibration+cz": cr.Noise.from_backend(backend, line, extra_cz=0.024)}


def feats(vp, vr, idx):
    fp = query_features(vp[:, idx].sum(1).astype(float), (vp[:, idx] ** 2).sum(1).astype(float), len(idx))
    fr = query_features(vr[:, idx].sum(1).astype(float), (vr[:, idx] ** 2).sum(1).astype(float), len(idx))
    return pair_features(fp, fr)


def decoder_accuracy(train, test, k, rng):
    """train / test: lists of (vp, vr) per state. Features are odd under exchange, so half the training rows are
    flipped and the test accuracy is P(decision = P) with P always first (ties by coin)."""
    X = np.concatenate([feats(vp, vr, rng.choice(vp.shape[1], k, False)) for vp, vr in train for _ in range(2)])
    y = rng.random(len(X)) < 0.5
    dec = LogisticDecoder().fit(np.where(y[:, None], X, -X), y.astype(int))
    acc = [dec.decide(feats(vp, vr, rng.choice(vp.shape[1], k, False)), rng).mean()
           for vp, vr in test for _ in range(REPS)]
    return float(np.mean(acc))


def cell(job):
    family, n, a = job
    from qiskit_ibm_runtime import fake_provider as fp
    backend = getattr(fp, a.backend)()
    rng = np.random.default_rng([a.seed, n, cr.FAMILIES.index(family)])
    states, queries = [], []
    redraw = 0
    while len(states) < a.states:
        st = cr.random_state(family, n, rng)
        q = cr.sample_queries(st, M, rng)
        if q is None:
            redraw += 1
            if redraw > 5 * a.states:
                return []
            continue
        states.append(st)
        queries.append(q)
    half = a.states // 2
    ops = cr.family_ops(family, states[0]["theta"])
    swaps = sum(s.cz for s in cr.schedule(ops))
    line, _ = cr.best_line(backend, 2 * n, swaps + 1, 3, cr.cz_depth(ops) * 130e-9)
    rows = []

    def add(learner, noise, copies, acc):
        rows.append(dict(family=family, n=n, learner=learner, noise=noise, copies=int(copies), acc=round(float(acc), 4)))

    # no copies: mean |<Q>| over the training states
    tr = [(cr.chain_state(s["family"], s["theta"], n), s["frames"]) for s in states[:half]]

    def prior(Q):
        return np.mean([np.abs(cr.expectations(psi, cr.unframe(Q, f)[0])[0]) for psi, f in tr], 0)
    ok = []
    for q in queries[half:]:
        a1, a2 = prior(q[0]), prior(q[1])
        ok.append(np.where(np.abs(a1 - a2) < 1e-9, 0.5, a1 > a2).mean())
    add("prior", "ideal", 0, np.mean(ok))

    # two-copy
    for lab, nz in noises(backend, line, a.init).items():
        shots = [cr.sample_bell_shots(s, a.shots, rng, nz) for s in states]
        v = [(cr.v_bell(q[0], *sh), cr.v_bell(q[1], *sh)) for q, sh in zip(queries, shots)]
        add("signal", lab, 0, np.mean([x[0].mean() for x in v]))
        for k in cr.grid(a.shots // 2):
            add("bell", lab, 2 * k, decoder_accuracy(v[:half], v[half:], k, rng))
        for k in [x for x in cr.grid(128) if x >= 2]:
            acc = []
            for s, q, (u, w) in zip(states[half:], queries[half:], shots[half:]):
                fm = cr.FamilyModel(family, s["theta"], n, damp=1.0 if nz is None else 0.95)
                for _ in range(2):
                    i = rng.choice(len(u), k, False)
                    acc.append(fm.answer(fm.axes_from_bell(u[i], w[i]), q[0], q[1], rng).mean())
            add("axes_bell", lab, 2 * k, np.mean(acc))
    # single copy, told the family
    kmax = 256
    ps = [cr.sample_pauli_shots(s, 2 * kmax, rng) for s in states[half:]]
    for k in [x for x in cr.grid(kmax) if x >= 2]:
        acc = []
        for s, q, (b, x) in zip(states[half:], queries[half:], ps):
            fm = cr.FamilyModel(family, s["theta"], n)
            for _ in range(2):
                i = rng.choice(2 * kmax, k, False)
                acc.append(fm.answer(fm.axes_from_pauli(b[i], x[i]), q[0], q[1], rng).mean())
        add("axes_pauli", "ideal", k, np.mean(acc))
    # single copy shadows, not told the family (exact snapshot laws of qmem.physical)
    cat = [np.concatenate([q[j] for q in queries]) for j in range(5)]
    data = ph.TaskData(n, *cat, {})
    tr_rows = np.arange(len(data)) < half * M
    for proto in (ph.PhysClifford(), ph.PhysPauli()):
        hits = 0
        for k in cr.grid(2 ** min(n + 8, 20)):
            st = proto.simulate(data, int(k), rng)
            X = pair_features(query_features(st.s1_p, st.s2_p, k), query_features(st.s1_r, st.s2_r, k))
            y = rng.random(len(X)) < 0.5
            dec = LogisticDecoder().fit(np.where(y[:, None], X, -X)[tr_rows], y[tr_rows].astype(int))
            acc = dec.decide(X[~tr_rows], rng).mean()
            add(proto.name, "ideal", k, acc)
            hits = hits + 1 if acc > 0.97 else 0
            if hits >= 2:
                break
    print("done", family, n, flush=True)
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ns", type=int, nargs="*", default=[4, 8, 12])
    ap.add_argument("--families", nargs="*", default=list(cr.FAMILIES))
    ap.add_argument("--states", type=int, default=24)
    ap.add_argument("--shots", type=int, default=512)
    ap.add_argument("--init", type=float, default=0.008, help="chance per qubit to start in |1> (2026-12-13 runs)")
    ap.add_argument("--backend", default="FakeKingston")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--procs", type=int, default=4)
    ap.add_argument("--out", default=OUT)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    jobs = sorted([(f, n, a) for f in a.families for n in a.ns], key=lambda j: -j[1])
    with Pool(a.procs) as p:
        rows = [r for x in p.imap_unordered(cell, jobs) for r in x]
    with open(os.path.join(a.out, "predict.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    table = []
    for key in sorted({(r["family"], r["n"], r["learner"], r["noise"]) for r in rows}):
        rr = sorted([(r["copies"], r["acc"]) for r in rows
                     if (r["family"], r["n"], r["learner"], r["noise"]) == key])
        d = dict(zip(("family", "n", "learner", "noise"), key))
        if key[2] in ("prior", "signal"):
            d.update(value=rr[0][1], c70="", c90="")
        else:
            d.update(value="", c70=round(copies_needed(rr, 0.7), 1), c90=round(copies_needed(rr, 0.9), 1))
        table.append(d)
    with open(os.path.join(a.out, "predict_summary.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, list(table[0]))
        w.writeheader()
        w.writerows(table)
    for d in table:
        print(d["family"], d["n"], d["learner"], d["noise"], d["value"], d["c70"], d["c90"])


if __name__ == "__main__":
    main()
