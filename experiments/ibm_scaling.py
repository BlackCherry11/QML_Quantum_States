"""Scaling run: the two-copy learner at several sizes n on one chip, no storage, one job (one PUB per n).

The pairs are nested: the best n_max couplers (as a matching, ranked by predicted rate with no storage) are chosen once
and size n uses the first n of them. Each PUB binds tasks x snapshots rows with shots = 1, as in ibm_submit.py.

Usage
  python experiments/ibm_scaling.py --backend ibm_kingston                       # cost only
  python experiments/ibm_scaling.py --backend ibm_kingston --submit
  python experiments/ibm_scaling.py --fetch RUN_DIR                              # download, then analyse
  python experiments/ibm_scaling.py --analyse RUN_DIR
  python experiments/ibm_scaling.py --fake FakeKingston --ns 2,4 --tasks 50 --run-local   # local test
"""
import argparse
import csv
import datetime as _dt
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
sys.path.insert(0, os.path.dirname(__file__))
from qmem import ibm_run as ir  # noqa: E402
from ibm_submit import estimate_qpu_seconds, get_backend  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
BASELINE_CSV = os.path.join(HERE, "..", "results", "hardware", "copies_needed_hardware.csv")


def clifford_curve():
    """Simulated noiseless Clifford-shadow copies (70%, 90%) for n = 2..12 (study 3) and the fitted 2^n law."""
    rows = {}
    with open(BASELINE_CSV) as f:
        for r in csv.DictReader(f):
            if r["part"] == "baseline":
                rows[int(r["n"])] = (float(r["c70_learned_mean"]), float(r["c90_learned_mean"]))
    ns = np.array(sorted(rows))
    big = ns >= 6
    k70 = np.exp(np.mean(np.log([rows[n][0] / 2 ** n for n in ns[big]])))
    k90 = np.exp(np.mean(np.log([rows[n][1] / 2 ** n for n in ns[big]])))
    return rows, k70, k90


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--backend", default=None)
    ap.add_argument("--fake", default=None)
    ap.add_argument("--instance", default=None)
    ap.add_argument("--ns", default="2,4,6,8,12,16,24,32,48")
    ap.add_argument("--tasks", type=int, default=300)
    ap.add_argument("--snapshots", default="64,64,64,64,64,64,64,128,128", help="per n")
    ap.add_argument("--seed", type=int, default=2027)
    ap.add_argument("--submit", action="store_true")
    ap.add_argument("--run-local", action="store_true")
    ap.add_argument("--max-seconds", type=float, default=90)
    ap.add_argument("--fetch", default=None)
    ap.add_argument("--analyse", default=None)
    ap.add_argument("--out", default="runs")
    args = ap.parse_args()
    if args.fetch:
        fetch(args)
        return
    if args.analyse:
        analyse(args.analyse)
        return
    if args.backend is None and args.fake is None:
        args.backend = "auto"
    backend, _ = get_backend(args)
    ns = [int(x) for x in args.ns.split(",")]
    snaps = [int(x) for x in args.snapshots.split(",")]
    if len(snaps) == 1:
        snaps = snaps * len(ns)
    pairs = ir.select_pairs(backend, max(ns), ref_tmem_us=0.0)
    rng = np.random.default_rng(args.seed)
    circuits, pubs, tasks = [], [], {}
    for n, N in zip(ns, snaps):
        qc, _ = ir.build_circuit(n, 0.0)
        qc = ir.transpile_for(backend, qc, pairs[:n])
        P, R, a = ir.sample_tasks(n, args.tasks, rng)
        bA, sA = ir.sample_product_states(P, a, N, rng)
        bB, sB = ir.sample_product_states(P, a, N, rng)
        thA, phA = ir.angles(bA, sA)
        thB, phB = ir.angles(bB, sB)
        pubs.append((qc, ir.binding_array(qc, n, thA, phA, thB, phB), 1))
        circuits.append(qc)
        tasks[f"P{n}"], tasks[f"R{n}"], tasks[f"a{n}"] = P, R, a
    secs = 2.0
    for qc, N in zip(circuits, snaps):
        s, _, _ = estimate_qpu_seconds(backend, [qc], args.tasks * N)
        secs += s - 2.0
    print(f"backend {backend.name}: n = {ns}, {sum(args.tasks * N for N in snaps)} executions, "
          f"estimated QPU time {secs:.0f} s")
    stamp = _dt.datetime.now(_dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    d = os.path.join(args.out, f"scaling_{backend.name}_{stamp}")
    os.makedirs(d, exist_ok=True)
    np.savez_compressed(os.path.join(d, "tasks.npz"), **tasks)
    ir.save_json(os.path.join(d, "pairs.json"), [pc.to_json() for pc in pairs])
    cfg = dict(backend=backend.name, fake=args.fake, ns=ns, snapshots=snaps, tasks=args.tasks, seed=args.seed,
               est_qpu_s=secs, created_utc=stamp, layout=ir.physical_layout(pairs))
    ir.save_json(os.path.join(d, "config.json"), cfg)
    if args.fake and args.run_local:
        from qiskit_aer import AerSimulator
        from qiskit_aer.primitives import SamplerV2 as AerSampler
        from qiskit.transpiler import generate_preset_pass_manager
        sim = AerSimulator.from_backend(backend)
        pm = generate_preset_pass_manager(target=backend.target, optimization_level=0, scheduling_method="alap")
        sampler = AerSampler(options=dict(backend_options=dict(noise_model=sim.options.noise_model),
                                          run_options=dict(seed_simulator=3)))
        res = sampler.run([(pm.run(qc), v, s) for qc, v, s in pubs]).result()
        save_bits(d, cfg, res)
        analyse(d)
        return
    if not args.submit:
        print(f"not submitted; folder {d}")
        return
    if secs > args.max_seconds:
        raise SystemExit(f"estimated {secs:.0f} s > --max-seconds {args.max_seconds}")
    from qiskit_ibm_runtime import SamplerV2
    sampler = SamplerV2(mode=backend)
    sampler.options.default_shots = 1
    sampler.options.dynamical_decoupling.enable = False
    sampler.options.twirling.enable_gates = False
    sampler.options.twirling.enable_measure = False
    job = sampler.run(pubs)
    cfg["job_ids"] = [job.job_id()]
    ir.save_json(os.path.join(d, "config.json"), cfg)
    print(f"submitted job {job.job_id()}; then: python experiments/ibm_scaling.py --fetch {d}")


def save_bits(d, cfg, results):
    out = {}
    for n, N, r in zip(cfg["ns"], cfg["snapshots"], results):
        out[f"u{n}"] = r.data.a.to_bool_array(order="little").reshape(cfg["tasks"], N, n).astype(np.int8)
        out[f"w{n}"] = r.data.b.to_bool_array(order="little").reshape(cfg["tasks"], N, n).astype(np.int8)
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
    pairs = [ir.PairCal.from_json(p) for p in json.load(open(os.path.join(d, "pairs.json")))]
    tk = np.load(os.path.join(d, "tasks.npz"))
    b = np.load(os.path.join(d, "bits.npz"))
    rng = np.random.default_rng(99)
    cl, k70, k90 = clifford_curve()
    rows = []
    for n, N in zip(cfg["ns"], cfg["snapshots"]):
        P, R, a = tk[f"P{n}"], tk[f"R{n}"], tk[f"a{n}"]
        u, w = b[f"u{n}"], b[f"w{n}"]
        proto = ir.model(pairs[:n], 0.0)
        decs = {int(m): ir.train_decoder_on_model(proto, n, int(m), rng) for m in ir.snapshot_grid(N)}
        per = []
        meas = ir.accuracy_curve_from_bits(P, R, u, w, decs, rng, reps=30, per_task=per)
        pred = ir.predicted_curve(proto, n, N, decs, rng, T=4000)
        vp = ir.v_values(P, u, w).mean(1)
        cc = cl.get(n, (k70 * 2 ** n, k90 * 2 ** n))
        row = dict(n=n, qubits=2 * n, signal_meas=float(vp.mean()), signal_se=float(vp.std() / np.sqrt(len(vp))),
                   signal_pred=float(ir.predicted_signal(proto, P, a).mean()),
                   c70_meas=ir.copies_at(meas, 0.7, "acc_learned"), c90_meas=ir.copies_at(meas, 0.9, "acc_learned"),
                   c70_meas_fixed=ir.copies_at(meas, 0.7, "acc_fixed"), c90_meas_fixed=ir.copies_at(meas, 0.9, "acc_fixed"),
                   c70_pred=ir.copies_at(pred, 0.7, "acc_learned"), c90_pred=ir.copies_at(pred, 0.9, "acc_learned"),
                   c70_clifford=cc[0], c90_clifford=cc[1], clifford_simulated=n in cl,
                   acc_at_max=meas[-1]["acc_learned"], copies_max=meas[-1]["copies"])
        rows.append(row)
        print(f"n={n:2d}: signal {row['signal_meas']:.3f} (pred {row['signal_pred']:.3f}); copies 70% "
              f"{row['c70_meas']:.3g} (pred {row['c70_pred']:.3g}), 90% {row['c90_meas']:.3g} "
              f"(pred {row['c90_pred']:.3g}); Clifford {cc[0]:.3g} / {cc[1]:.3g}", flush=True)
    with open(os.path.join(d, "scaling.csv"), "w", newline="") as f:
        wr = csv.DictWriter(f, list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axs = plt.subplots(1, 2, figsize=(11, 4.2))
    ns = np.array([r["n"] for r in rows])
    nn = np.arange(2, max(ns) + 1)
    for ax, k, kk, thr in ((axs[0], "c70", k70, 70), (axs[1], "c90", k90, 90)):
        ax.plot(ns, [r[f"{k}_pred"] for r in rows], "-", color="#2a6fdb", label="two-copy, predicted")
        ax.plot(ns, [r[f"{k}_meas"] for r in rows], "o", color="#e07b39", label=f"two-copy, {cfg['backend']}")
        sim = sorted(cl)
        ax.plot(sim, [cl[n][0 if thr == 70 else 1] for n in sim], "s", color="#6b6b6b", ms=4,
                label="single-copy Clifford shadows (noiseless sim.)")
        ax.plot(nn, kk * 2.0 ** nn, "--", color="#6b6b6b", lw=1, label=f"{kk:.2f} x 2^n (fit, extrapolated)")
        ax.set_yscale("log")
        ax.set_xlabel("n (qubits per copy; 2n physical qubits)")
        ax.set_ylabel(f"copies for {thr}% accuracy")
        ax.legend(fontsize=7)
    fig.suptitle(f"{cfg['backend']}: two-copy learner vs size, no storage")
    fig.tight_layout()
    fig.savefig(os.path.join(d, "scaling.png"), dpi=150)
    print(f"wrote {d}/scaling.csv, scaling.png")


if __name__ == "__main__":
    main()
