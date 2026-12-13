"""Ramsey screen: choose stored qubits by how well they hold a phase, not by reported T2.

The best K couplers (as a matching, by predicted rate at 100 us) are each tried in both orientations: the stored qubit
waits in |+> while its partner idles in |0>, as in the experiment, and is read along X and Y (ibm_run.build_ramsey).
Score of a (coupler, orientation): the smallest Ramsey contrast over 50-150 us, which penalises beating qubits; the
phase must also be linear in time (residual below --max-resid rad). The best n are written to CHOSEN/pairs.json, with
the stored qubit as B, ready for ibm_phase_cal.py --pairs-from and ibm_submit.py.

Usage
  python experiments/ibm_screen.py --backend ibm_kingston --submit
  python experiments/ibm_screen.py --fetch SCREEN_DIR
  python experiments/ibm_screen.py --fake FakeKingston --run-local      # local test
"""
import argparse
import datetime as _dt
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
sys.path.insert(0, os.path.dirname(__file__))
from qmem import ibm_run as ir  # noqa: E402
from ibm_submit import estimate_qpu_seconds, get_backend  # noqa: E402


def swapped(pc):
    return ir.PairCal(pc.B, pc.A, pc.e2, pc.t2q, pc.t1q, pc.gate)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--backend", default=None)
    ap.add_argument("--fake", default=None)
    ap.add_argument("--instance", default=None)
    ap.add_argument("--candidates", type=int, default=16)
    ap.add_argument("--n", type=int, default=4)
    ap.add_argument("--tmem-us", default=",".join(f"{x:g}" for x in np.arange(0, 150.1, 12.5)))
    ap.add_argument("--shots", type=int, default=300)
    ap.add_argument("--max-resid", type=float, default=0.2)
    ap.add_argument("--submit", action="store_true")
    ap.add_argument("--run-local", action="store_true")
    ap.add_argument("--max-seconds", type=float, default=20)
    ap.add_argument("--fetch", default=None)
    ap.add_argument("--out", default="runs")
    args = ap.parse_args()
    if args.fetch:
        fetch(args)
        return
    if args.backend is None and args.fake is None:
        args.backend = "auto"
    backend, _ = get_backend(args)
    base = ir.select_pairs(backend, args.candidates)
    orient = [base, [swapped(pc) for pc in base]]
    tmems = [float(x) * 1e-6 for x in args.tmem_us.split(",")]
    dt = getattr(backend, "dt", None) or backend.target.dt
    K = len(base)
    vals = np.array([[0.0] * K, [np.pi / 2] * K])
    pubs, used = [], []
    for o in range(2):
        for t in tmems:
            qc, tu = ir.build_ramsey(K, t, dt=dt)
            pubs.append((ir.transpile_for(backend, qc, orient[o]), vals, args.shots))
            if o == 0:
                used.append(tu)
    secs = 2.0 + sum(estimate_qpu_seconds(backend, [p[0]], 2 * args.shots)[0] - 2.0 for p in pubs)
    print(f"backend {backend.name}: {K} couplers x 2 orientations, {len(tmems)} storage times, estimated {secs:.0f} s")
    stamp = _dt.datetime.now(_dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    d = os.path.join(args.out, f"screen_{backend.name}_{stamp}")
    os.makedirs(d, exist_ok=True)
    ir.save_json(os.path.join(d, "pairs.json"), [pc.to_json() for pc in base])
    cfg = dict(backend=backend.name, fake=args.fake, K=K, n=args.n, shots=args.shots,
               tmem_used_us=[round(t * 1e6, 6) for t in used], est_qpu_s=secs, created_utc=stamp,
               max_resid=args.max_resid)
    ir.save_json(os.path.join(d, "config.json"), cfg)
    if args.fake and args.run_local:
        from qiskit_aer import AerSimulator
        from qiskit_aer.primitives import SamplerV2 as AerSampler
        from qiskit.transpiler import generate_preset_pass_manager
        sim = AerSimulator.from_backend(backend)
        pm = generate_preset_pass_manager(target=backend.target, optimization_level=0, scheduling_method="alap")
        sampler = AerSampler(options=dict(backend_options=dict(noise_model=sim.options.noise_model),
                                          run_options=dict(seed_simulator=5)))
        res = sampler.run([(pm.run(qc), v, s) for qc, v, s in pubs]).result()
        np.savez_compressed(os.path.join(d, "bits.npz"), b=np.stack([r.data.b.to_bool_array(order="little")
                                                                     for r in res]))
        analyse(d)
        return
    if not args.submit:
        print(f"not submitted; folder {d}")
        return
    if secs > args.max_seconds:
        raise SystemExit(f"estimated {secs:.0f} s > --max-seconds {args.max_seconds}")
    from qiskit_ibm_runtime import SamplerV2
    sampler = SamplerV2(mode=backend)
    sampler.options.dynamical_decoupling.enable = False
    sampler.options.twirling.enable_gates = False
    sampler.options.twirling.enable_measure = False
    job = sampler.run(pubs)
    cfg["job_ids"] = [job.job_id()]
    ir.save_json(os.path.join(d, "config.json"), cfg)
    print(f"submitted job {job.job_id()}; then: python experiments/ibm_screen.py --fetch {d}")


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
    np.savez_compressed(os.path.join(d, "bits.npz"), b=np.stack([r.data.b.to_bool_array(order="little")
                                                                 for r in job.result()]))
    try:
        cfg["qpu_usage_s"] = job.usage()
    except Exception:  # noqa: BLE001
        pass
    ir.save_json(os.path.join(d, "config.json"), cfg)
    analyse(d)


def analyse(d):
    cfg = json.load(open(os.path.join(d, "config.json")))
    base = [ir.PairCal.from_json(p) for p in json.load(open(os.path.join(d, "pairs.json")))]
    bits = np.load(os.path.join(d, "bits.npz"))["b"]  # (2 * T, 2, shots, K)
    t = np.array(cfg["tmem_used_us"])
    T = len(t)
    cands = []
    for o in range(2):
        PH, C = [], []
        for k in range(T):
            _, _, ph, c, _ = ir.ramsey_phases(bits[o * T + k, 0], bits[o * T + k, 1])
            PH.append(ph)
            C.append(c)
        PH, C = np.unwrap(np.array(PH), axis=0), np.array(C)
        win = (t >= 50) & (t <= 150)
        for i, pc in enumerate(base):
            p = pc if o == 0 else swapped(pc)
            coef = np.polyfit(t, PH[:, i], 1)
            resid = float(np.sqrt(np.mean((PH[:, i] - np.polyval(coef, t)) ** 2)))
            cands.append(dict(i=i, o=o, stored=p.B.q, partner=p.A.q, min_contrast=float(C[win, i].min()),
                              contrast_150=float(C[-1, i]), detuning_khz=float(coef[0] / (2 * np.pi) * 1e3),
                              resid=resid, pair=p))
    cands.sort(key=lambda c: -c["min_contrast"])
    chosen, used = [], set()
    for c in cands:
        if c["i"] in used or c["resid"] > cfg["max_resid"]:
            continue
        used.add(c["i"])
        chosen.append(c)
        if len(chosen) == cfg["n"]:
            break
    print("stored  partner  min contrast 50-150us  detuning kHz  phase resid")
    for c in cands:
        mark = "*" if c in chosen else " "
        print(f"{mark} {c['stored']:4d}  {c['partner']:4d}     {c['min_contrast']:.2f}               "
              f"{c['detuning_khz']:+6.2f}       {c['resid']:.2f}")
    out = os.path.join(d, "chosen")
    os.makedirs(out, exist_ok=True)
    ir.save_json(os.path.join(out, "pairs.json"), [c["pair"].to_json() for c in chosen])
    ir.save_json(os.path.join(d, "screen.json"), [{k: v for k, v in c.items() if k != "pair"} for c in cands])
    print(f"chosen stored qubits {[c['stored'] for c in chosen]} -> {out}/pairs.json")


if __name__ == "__main__":
    main()
