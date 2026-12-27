"""Prepare, cost and (optionally) submit the IBM hardware run of the two-copy Bell learner with a stored copy.

Without --submit nothing is sent to IBM: the script picks the qubits from the backend's current calibration, builds and
transpiles one circuit per storage time, draws all tasks and random preparations, writes them to the run folder with the
model predictions, and prints the estimated QPU time.

Examples
  # dry run end to end on a local noisy simulator of a calibration snapshot (no account needed)
  python experiments/ibm_submit.py --fake FakeBoston --tasks 300 --snapshots 64 --run-local

  # cost a real backend (needs a saved account or QISKIT_IBM_TOKEN), nothing submitted
  python experiments/ibm_submit.py --backend ibm_boston

  # submit (one job, one PUB per storage time); then fetch with experiments/ibm_fetch.py
  python experiments/ibm_submit.py --backend ibm_boston --submit

The run folder (runs/<backend>_<UTC time>/) holds config.json, tasks.npz (P, R, a, preparations), pairs.json
(calibration of the chosen qubits at submit time), predictions.json and, after the run, bits.npz.
"""
import argparse
import datetime as _dt
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from qmem import ibm_run as ir  # noqa: E402


def get_backend(args):
    if args.fake:
        from qiskit_ibm_runtime import fake_provider as fp
        return getattr(fp, args.fake)(), None
    from qiskit_ibm_runtime import QiskitRuntimeService
    kw = {}
    if os.environ.get("QISKIT_IBM_TOKEN"):
        kw.update(channel="ibm_quantum_platform", token=os.environ["QISKIT_IBM_TOKEN"])
    if args.instance or os.environ.get("QISKIT_IBM_INSTANCE"):
        kw["instance"] = args.instance or os.environ["QISKIT_IBM_INSTANCE"]
    service = QiskitRuntimeService(**kw)
    if args.backend == "auto":
        return pick_backend(service, args), service
    return service.backend(args.backend), service


def pick_backend(service, args):
    """Among the operational QPUs this account can use, the one with the best predicted rate at the reference storage
    time for n pairs."""
    best = None
    for b in service.backends(simulator=False, operational=True):
        try:
            pairs = ir.select_pairs(b, args.n)
            r = float(np.mean([ir.pair_rate(pc, ir.REF_TMEM_US * 1e-6) for pc in pairs]))
        except Exception as e:  # noqa: BLE001
            print(f"  skip {b.name}: {e}")
            continue
        print(f"  {b.name}: mean pair rate at {ir.REF_TMEM_US:g} us = {r:+.3f}")
        if best is None or r > best[0]:
            best = (r, b)
    if best is None:
        raise RuntimeError("no usable backend")
    return best[1]


def estimate_qpu_seconds(backend, isa_circuits, executions_per_pub, rep_delay=None):
    """IBM's baseline estimate: ~2 s per sub-job + (rep_delay + circuit duration) per execution (shots x bindings)."""
    rep = rep_delay if rep_delay is not None else (getattr(backend, "default_rep_delay", None) or 250e-6)
    from qiskit.transpiler import generate_preset_pass_manager
    pm = generate_preset_pass_manager(target=backend.target, optimization_level=0, scheduling_method="alap")
    total, durs = 2.0, []
    for qc in isa_circuits:
        d = pm.run(qc).estimate_duration(backend.target)
        durs.append(d)
        total += (rep + d) * executions_per_pub
    return total, durs, rep


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--backend", default="auto", help="IBM backend name, or 'auto' (best predicted among available)")
    ap.add_argument("--fake", default=None, help="fake backend class for a local dry run, e.g. FakeBoston")
    ap.add_argument("--instance", default=None, help="IBM Cloud instance CRN or name (else the saved default)")
    ap.add_argument("--n", type=int, default=4, help="qubits per copy (pairs)")
    ap.add_argument("--tasks", type=int, default=300)
    ap.add_argument("--snapshots", type=int, default=64, help="Bell snapshots per task (2 copies each)")
    ap.add_argument("--tmem-us", default=",".join(str(t) for t in ir.DEFAULT_TMEM_US))
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--dd", action="store_true", help="dynamical decoupling on the stored copy (off in the model)")
    ap.add_argument("--max-minutes", type=float, default=8.0, help="refuse to submit above this estimated QPU time")
    ap.add_argument("--submit", action="store_true", help="really submit to IBM hardware")
    ap.add_argument("--run-local", action="store_true", help="with --fake: run on the local noisy simulator")
    ap.add_argument("--job-per-tmem", action="store_true",
                    help="one job per storage time instead of one job with all PUBs (if the payload is too large)")
    ap.add_argument("--ref-tmem-us", type=float, default=ir.REF_TMEM_US,
                    help="rank couplers by their predicted rate at this storage time (0 for a no-storage scaling run)")
    ap.add_argument("--pairs-from", default=None, help="reuse the qubits of an earlier run or calibration folder")
    ap.add_argument("--phase-cal", default=None,
                    help="phase_cal.json from ibm_phase_cal.py: undo the measured phase of each stored qubit with a "
                         "virtual RZ after the delay (uses that calibration's qubits)")
    ap.add_argument("--inject-khz", default=None, help="local tests only: detuning added to each stored qubit")
    ap.add_argument("--out", default="runs")
    args = ap.parse_args()

    backend, _ = get_backend(args)
    print(f"backend: {backend.name}")
    tmems = [float(x) * 1e-6 for x in args.tmem_us.split(",")]
    rng = np.random.default_rng(args.seed)

    cal = None
    if args.phase_cal:
        cal = json.load(open(args.phase_cal))
        args.pairs_from = args.pairs_from or os.path.dirname(os.path.abspath(args.phase_cal))
    if args.pairs_from:
        pairs = [ir.PairCal.from_json(p) for p in json.load(open(os.path.join(args.pairs_from, "pairs.json")))]
        if cal is not None and [pc.B.q for pc in pairs] != cal["stored_qubits"]:
            raise SystemExit("--pairs-from and --phase-cal use different qubits")
    else:
        pairs = ir.select_pairs(backend, args.n, ref_tmem_us=args.ref_tmem_us)
    if len(pairs) != args.n:
        raise SystemExit(f"{len(pairs)} pairs but --n {args.n}")
    inj = np.array([float(x) for x in args.inject_khz.split(",")]) * 1e3 if args.inject_khz else None
    if inj is not None and not args.fake:
        raise SystemExit("--inject-khz is for local tests only")
    print("pairs (A, B=stored):")
    for pc in pairs:
        print(f"  {pc.A.q:3d}-{pc.B.q:3d}  e2={pc.e2:.2e}  ro_A={(pc.A.p10 + pc.A.p01) / 2:.3%} "
              f"ro_B={(pc.B.p10 + pc.B.p01) / 2:.3%}  T1_B={pc.B.T1 * 1e6:.0f}us  T2_B={pc.B.T2 * 1e6:.0f}us  "
              f"rate@0={ir.pair_rate(pc, 0):+.3f}  rate@{ir.REF_TMEM_US:g}us={ir.pair_rate(pc, ir.REF_TMEM_US * 1e-6):+.3f}")

    dt = getattr(backend, "dt", None) or backend.target.dt
    try:
        gran = backend.target.timing_constraints().granularity
    except Exception:  # noqa: BLE001
        gran = 16
    circuits, used, corr = [], [], []
    for t in tmems:
        ez = np.zeros(args.n)
        if cal is not None:
            ct = np.array(cal["tmem_us"]) * 1e-6
            if t > ct.max() + 2e-6:
                raise SystemExit(f"phase calibration does not reach {t * 1e6:g} us")
            unwrapped = np.unwrap(np.array(cal["phase"]), axis=0)
            ph = np.array([np.interp(t, ct, unwrapped[:, i]) for i in range(args.n)])
            ez = ez - ph
            corr.append(ph.tolist())
        if inj is not None:
            ez = ez + 2 * np.pi * inj * t
        qc, tu = ir.build_circuit(args.n, t, dt=dt, granularity=gran, extra_z=ez if np.any(ez) else None)
        circuits.append(ir.transpile_for(backend, qc, pairs))
        used.append(tu)
    ops = circuits[0].count_ops()
    print(f"ISA circuit (t=0): {dict(ops)}, parameters {len(circuits[0].parameters)}")

    T, N, n = args.tasks, args.snapshots, args.n
    P, R, a = ir.sample_tasks(n, T, rng)
    preps = []
    for _ in tmems:
        bA, sA = ir.sample_product_states(P, a, N, rng)
        bB, sB = ir.sample_product_states(P, a, N, rng)
        preps.append((bA, sA, bB, sB))

    execs = T * N
    secs, durs, rep = estimate_qpu_seconds(backend, circuits, execs)
    print(f"executions: {execs} per storage time x {len(tmems)} = {execs * len(tmems)}")
    print("circuit durations (us): " + ", ".join(f"{d * 1e6:.1f}" for d in durs))
    print(f"estimated QPU time: {secs:.0f} s = {secs / 60:.2f} min (rep_delay {rep * 1e6:.0f} us); "
          f"IBM quick rule 2 + 0.00035 x executions = {2 + 0.00035 * execs * len(tmems):.0f} s + storage time")

    stamp = _dt.datetime.now(_dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run_dir = os.path.join(args.out, f"{backend.name}_{stamp}")
    os.makedirs(run_dir, exist_ok=True)
    np.savez_compressed(os.path.join(run_dir, "tasks.npz"), P=P, R=R, a=a,
                        basisA=np.stack([p[0] for p in preps]), signA=np.stack([p[1] for p in preps]),
                        basisB=np.stack([p[2] for p in preps]), signB=np.stack([p[3] for p in preps]))
    ir.save_json(os.path.join(run_dir, "pairs.json"), [pc.to_json() for pc in pairs])
    preds = []
    for t, tu in zip(tmems, used):
        proto = ir.model(pairs, tu)
        sig = ir.predicted_signal(proto, P, a)
        preds.append(dict(t_mem_us=round(t * 1e6, 6), t_mem_used_us=round(tu * 1e6, 6), rate=proto.rate(), mean_signal=float(sig.mean())))
    ir.save_json(os.path.join(run_dir, "predictions.json"), preds)
    cfg = dict(backend=backend.name, fake=args.fake, n=n, tasks=T, snapshots=N, tmem_us=[round(t * 1e6, 6) for t in tmems],
               tmem_used_us=[round(t * 1e6, 6) for t in used], seed=args.seed, dd=args.dd, layout=ir.physical_layout(pairs),
               est_qpu_s=secs, rep_delay_s=rep, circuit_durations_s=durs, created_utc=stamp,
               ops=dict(ops), phase_cal=args.phase_cal, phase_correction_rad=corr or None,
               inject_khz=None if inj is None else (inj / 1e3).tolist())
    ir.save_json(os.path.join(run_dir, "config.json"), cfg)
    print(f"run folder: {run_dir}")

    pubs = []
    for qc, (bA, sA, bB, sB) in zip(circuits, preps):
        thA, phA = ir.angles(bA, sA)
        thB, phB = ir.angles(bB, sB)
        pubs.append((qc, ir.binding_array(qc, n, thA, phA, thB, phB), 1))

    if args.fake and args.run_local:
        run_local(backend, pubs, run_dir, T, N, n)
        return
    if not args.submit:
        print("not submitted (pass --submit to run on IBM hardware)")
        return
    if args.fake:
        raise SystemExit("--submit needs a real backend")
    if secs / 60 > args.max_minutes:
        raise SystemExit(f"estimated {secs / 60:.1f} min > --max-minutes {args.max_minutes}; reduce --tasks/--snapshots")
    from qiskit_ibm_runtime import SamplerV2
    sampler = SamplerV2(mode=backend)
    sampler.options.default_shots = 1
    sampler.options.dynamical_decoupling.enable = bool(args.dd)
    if args.dd:
        sampler.options.dynamical_decoupling.sequence_type = "XpXm"
    sampler.options.twirling.enable_gates = False
    sampler.options.twirling.enable_measure = False
    groups = [[p] for p in pubs] if args.job_per_tmem else [pubs]
    cfg["job_ids"] = []
    for g in groups:
        job = sampler.run(g)
        cfg["job_ids"].append(job.job_id())
        ir.save_json(os.path.join(run_dir, "config.json"), cfg)  # saved after every job, in case a later one fails
        print(f"submitted job {job.job_id()} ({len(g)} PUBs)")
    print(f"fetch the results later with: python experiments/ibm_fetch.py {run_dir}")


def run_local(backend, pubs, run_dir, T, N, n):
    """Local noisy simulation of the exact PUBs (qiskit-aer noise model built from the fake backend's calibration,
    with thermal relaxation during delays)."""
    from qiskit_aer import AerSimulator
    from qiskit_aer.primitives import SamplerV2 as AerSampler
    from qiskit.transpiler import generate_preset_pass_manager
    sim = AerSimulator.from_backend(backend)
    # Aer applies relaxation on delays only to scheduled circuits
    pm = generate_preset_pass_manager(target=backend.target, optimization_level=0, scheduling_method="alap")
    sampler = AerSampler(options=dict(backend_options=dict(noise_model=sim.options.noise_model, method="density_matrix"),
                                      run_options=dict(seed_simulator=7)))
    U, W = [], []
    t0 = time.time()
    for k, (qc, vals, shots) in enumerate(pubs):
        sq = pm.run(qc)
        res = sampler.run([(sq, vals, shots)]).result()[0]
        U.append(res.data.a.to_bool_array(order="little").reshape(T, N, n).astype(np.int8))
        W.append(res.data.b.to_bool_array(order="little").reshape(T, N, n).astype(np.int8))
        print(f"  local PUB {k + 1}/{len(pubs)} done ({time.time() - t0:.0f} s)", flush=True)
    np.savez_compressed(os.path.join(run_dir, "bits.npz"), u=np.stack(U), w=np.stack(W))
    print(f"local results saved; analyse with: python experiments/ibm_analyze.py {run_dir}")


if __name__ == "__main__":
    main()
