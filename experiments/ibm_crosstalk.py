"""Crosstalk test (preliminary): the two-copy learner with n pairs packed together vs n pairs spread apart, no storage.

Both layouts are drawn from the same chip's best couplers (by predicted rate with no storage). 'spread': no qubit of one
pair is a neighbour of, or shares a neighbour with, a qubit of another pair. 'packed': every new pair touches a qubit
already chosen. If the extra loss on hardware (measured vs predicted) comes from crosstalk between simultaneous pairs,
'packed' should lose more than 'spread' relative to its own prediction. Per-pair factors are also fitted from the data
(as the 'learned' decoder in ibm_decoders.py does) and compared with the model.

Usage
  python experiments/ibm_crosstalk.py --backend ibm_kingston --submit
  python experiments/ibm_crosstalk.py --fetch RUN_DIR
  python experiments/ibm_crosstalk.py --fake FakeKingston --tasks 40 --snapshots 16 --run-local
"""
import argparse
import csv
import datetime as _dt
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
sys.path.insert(0, os.path.dirname(__file__))
from qmem import ibm_run as ir  # noqa: E402
from ibm_submit import estimate_qpu_seconds, get_backend  # noqa: E402
from ibm_decoders import factor_signal, fit_factors  # noqa: E402

LAYOUTS = ("packed", "spread")


def neighbours(backend):
    nb = {}
    for a, b in backend.coupling_map.get_edges():
        nb.setdefault(a, set()).add(b)
        nb.setdefault(b, set()).add(a)
    return nb


def choose_layouts(backend, n, pool=None):
    cands = [(ir.pair_rate(pc, 0.0), pc) for pc in ir.candidate_pairs(backend)]
    cands.sort(key=lambda x: -x[0])
    cands = cands[:pool] if pool else cands
    nb = neighbours(backend)

    def qs(pc):
        return {pc.A.q, pc.B.q}

    def halo(pc):
        h = set(qs(pc))
        for q in qs(pc):
            h |= nb.get(q, set())
        return h

    spread, blocked = [], set()
    for r, pc in cands:
        if halo(pc) & blocked:
            continue
        spread.append(pc)
        blocked |= halo(pc)
        for q in qs(pc):  # no shared neighbours either: block the second shell too
            for x in nb.get(q, set()):
                blocked |= nb.get(x, set())
        if len(spread) == n:
            break
    best = None
    for r0, seed in cands[:20]:
        packed, used = [seed], set(qs(seed))
        while len(packed) < n:
            touch = set()
            for q in used:
                touch |= nb.get(q, set())
            nxt = [(r, pc) for r, pc in cands if not (qs(pc) & used) and (qs(pc) & touch)]
            if not nxt:
                break
            packed.append(nxt[0][1])
            used |= qs(nxt[0][1])
        if len(packed) == n:
            s = sum(ir.pair_rate(pc, 0.0) for pc in packed)
            if best is None or s > best[0]:
                best = (s, packed)
    if len(spread) < n or best is None:
        raise RuntimeError("could not build both layouts")
    return {"packed": best[1], "spread": spread}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--backend", default=None)
    ap.add_argument("--fake", default=None)
    ap.add_argument("--instance", default=None)
    ap.add_argument("--n", type=int, default=8)
    ap.add_argument("--tasks", type=int, default=250)
    ap.add_argument("--snapshots", type=int, default=64)
    ap.add_argument("--seed", type=int, default=2028)
    ap.add_argument("--max-seconds", type=float, default=12)
    ap.add_argument("--submit", action="store_true")
    ap.add_argument("--run-local", action="store_true")
    ap.add_argument("--fetch", default=None)
    ap.add_argument("--analyse", default=None)
    ap.add_argument("--out", default="runs")
    args = ap.parse_args()
    if args.fetch:
        return fetch(args)
    if args.analyse:
        return analyse(args.analyse)
    if args.backend is None and args.fake is None:
        args.backend = "auto"
    backend, _ = get_backend(args)
    lay = choose_layouts(backend, args.n)
    rng = np.random.default_rng(args.seed)
    n, T, N = args.n, args.tasks, args.snapshots
    P, R, a = ir.sample_tasks(n, T, rng)  # same tasks for both layouts
    pubs, store = [], dict(P=P, R=R, a=a)
    for name in LAYOUTS:
        qc, _ = ir.build_circuit(n, 0.0)
        qc = ir.transpile_for(backend, qc, lay[name])
        bA, sA = ir.sample_product_states(P, a, N, rng)
        bB, sB = ir.sample_product_states(P, a, N, rng)
        thA, phA = ir.angles(bA, sA)
        thB, phB = ir.angles(bB, sB)
        pubs.append((qc, ir.binding_array(qc, n, thA, phA, thB, phB), 1))
        print(f"{name}: pairs {[(pc.A.q, pc.B.q) for pc in lay[name]]}, predicted rate sum "
              f"{sum(ir.pair_rate(pc, 0.0) for pc in lay[name]):+.3f}")
    secs = 2.0 + sum(estimate_qpu_seconds(backend, [p[0]], T * N)[0] - 2.0 for p in pubs)
    print(f"estimated QPU time {secs:.1f} s")
    stamp = _dt.datetime.now(_dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    d = os.path.join(args.out, f"crosstalk_{backend.name}_{stamp}")
    os.makedirs(d, exist_ok=True)
    np.savez_compressed(os.path.join(d, "tasks.npz"), **store)
    ir.save_json(os.path.join(d, "layouts.json"), {k: [pc.to_json() for pc in v] for k, v in lay.items()})
    cfg = dict(backend=backend.name, fake=args.fake, n=n, tasks=T, snapshots=N, est_qpu_s=secs, created_utc=stamp)
    ir.save_json(os.path.join(d, "config.json"), cfg)
    if args.fake and args.run_local:
        from qiskit_aer import AerSimulator
        from qiskit_aer.primitives import SamplerV2 as AerSampler
        from qiskit.transpiler import generate_preset_pass_manager
        sim = AerSimulator.from_backend(backend)
        pm = generate_preset_pass_manager(target=backend.target, optimization_level=0, scheduling_method="alap")
        sampler = AerSampler(options=dict(backend_options=dict(noise_model=sim.options.noise_model),
                                          run_options=dict(seed_simulator=9)))
        save_bits(d, cfg, sampler.run([(pm.run(qc), v, s) for qc, v, s in pubs]).result())
        return analyse(d)
    if not args.submit:
        print(f"not submitted; folder {d}")
        return
    if secs > args.max_seconds:
        raise SystemExit(f"estimated {secs:.1f} s > --max-seconds {args.max_seconds}")
    from qiskit_ibm_runtime import SamplerV2
    sampler = SamplerV2(mode=backend)
    sampler.options.default_shots = 1
    sampler.options.dynamical_decoupling.enable = False
    sampler.options.twirling.enable_gates = False
    sampler.options.twirling.enable_measure = False
    job = sampler.run(pubs)
    cfg["job_ids"] = [job.job_id()]
    ir.save_json(os.path.join(d, "config.json"), cfg)
    print(f"submitted job {job.job_id()}; then: python experiments/ibm_crosstalk.py --fetch {d}")


def save_bits(d, cfg, results):
    out = {}
    for name, r in zip(LAYOUTS, results):
        out[f"u_{name}"] = r.data.a.to_bool_array(order="little").reshape(cfg["tasks"], cfg["snapshots"], cfg["n"]).astype(np.int8)
        out[f"w_{name}"] = r.data.b.to_bool_array(order="little").reshape(cfg["tasks"], cfg["snapshots"], cfg["n"]).astype(np.int8)
    np.savez_compressed(os.path.join(d, "bits.npz"), **out)


def fetch(args):
    d = args.fetch
    cfg = json.load(open(os.path.join(d, "config.json")))
    from qiskit_ibm_runtime import QiskitRuntimeService
    kw = {}
    if os.environ.get("QISKIT_IBM_TOKEN"):
        kw.update(channel="ibm_quantum_platform", token=os.environ["QISKIT_IBM_TOKEN"])
    if args.instance or os.environ.get("QISKIT_IBM_INSTANCE"):
        kw["instance"] = args.instance or os.environ["QISKIT_IBM_INSTANCE"]
    job = QiskitRuntimeService(**kw).job(cfg["job_ids"][0])
    st = getattr(job.status(), "name", job.status())
    print(f"job {cfg['job_ids'][0]}: {st}")
    if str(st) != "DONE":
        return
    save_bits(d, cfg, job.result())
    try:
        cfg["qpu_usage_s"] = job.usage()
    except Exception:  # noqa: BLE001
        pass
    ir.save_json(os.path.join(d, "config.json"), cfg)
    analyse(d)


def analyse(d):
    cfg = json.load(open(os.path.join(d, "config.json")))
    lay = {k: [ir.PairCal.from_json(p) for p in v] for k, v in json.load(open(os.path.join(d, "layouts.json"))).items()}
    tk = np.load(os.path.join(d, "tasks.npz"))
    b = np.load(os.path.join(d, "bits.npz"))
    P, R, a = tk["P"], tk["R"], tk["a"]
    n, T = cfg["n"], cfg["tasks"]
    rng = np.random.default_rng(1)
    rows, pair_rows = [], []
    for name in LAYOUTS:
        pairs = lay[name]
        u, w = b[f"u_{name}"], b[f"w_{name}"]
        proto = ir.model(pairs, 0.0)
        vp = ir.v_values(P, u, w).mean(1)
        sp = ir.predicted_signal(proto, P, a)
        decs = {int(m): ir.train_decoder_on_model(proto, n, int(m), rng) for m in ir.snapshot_grid(cfg["snapshots"])}
        meas = ir.accuracy_curve_from_bits(P, R, u, w, decs, rng, reps=30)
        # boot over tasks for the measured / predicted ratio
        bi = rng.integers(0, T, (500, T))
        ratio = vp[bi].mean(1) / sp[bi].mean(1)
        c0 = np.stack([[ir.predicted_signal(proto, np.eye(1, n, i, dtype=int) * q, np.array([ir.A_MAG]))[0] / ir.A_MAG ** 2
                        for q in (3, 1)] for i in range(n)])
        c = fit_factors(P, vp, c0)
        rows.append(dict(layout=name, signal_meas=float(vp.mean()), signal_se=float(vp.std() / np.sqrt(T)),
                         signal_pred=float(sp.mean()), ratio=float(vp.mean() / sp.mean()),
                         ratio_lo=float(np.percentile(ratio, 16)), ratio_hi=float(np.percentile(ratio, 84)),
                         per_pair_loss=float((vp.mean() / sp.mean()) ** (1 / n)),
                         c70=ir.copies_at(meas, 0.7, "acc_learned"), c90=ir.copies_at(meas, 0.9, "acc_learned"),
                         pred_rate_sum=float(sum(ir.pair_rate(pc, 0.0) for pc in pairs))))
        for i, pc in enumerate(pairs):
            pair_rows.append(dict(layout=name, A=pc.A.q, B=pc.B.q, c_Z_fit=c[i, 0], c_Z_model=c0[i, 0],
                                  c_XY_fit=c[i, 1], c_XY_model=c0[i, 1]))
        r = rows[-1]
        print(f"{name}: signal {r['signal_meas']:.3f} ± {r['signal_se']:.3f} vs predicted {r['signal_pred']:.3f} "
              f"(ratio {r['ratio']:.3f}, 68% {r['ratio_lo']:.3f}-{r['ratio_hi']:.3f}; per pair {r['per_pair_loss']:.4f});"
              f" copies 70% {r['c70']:.3g}, 90% {r['c90']:.3g}")
    for fn, rr in (("crosstalk.csv", rows), ("crosstalk_pairs.csv", pair_rows)):
        with open(os.path.join(d, fn), "w", newline="") as f:
            wr = csv.DictWriter(f, list(rr[0]))
            wr.writeheader()
            wr.writerows(rr)
    print(f"wrote {d}/crosstalk.csv")


if __name__ == "__main__":
    main()
