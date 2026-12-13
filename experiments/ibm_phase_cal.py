"""Phase calibration of the stored qubits (Ramsey-type), to undo the coherent phase they pick up while waiting.

Each stored qubit B_i of the chosen pairs is put in |+> with the same gate as in the experiment, waits t (the A qubits
idle in |0>, as in the experiment), and is read out along X and along Y. The angle atan2(<Y>, <X>) is the phase the
qubit picked up; the length sqrt(<X>^2 + <Y>^2) is the remaining contrast (free decay, T2*). ibm_submit.py --phase-cal
then adds a virtual RZ(-phase) on B_i right after the delay, which costs no pulse and no time.

Usage
  # same qubits as an earlier run; cost only
  python experiments/ibm_phase_cal.py --backend ibm_kingston --pairs-from RUN_DIR
  # submit / fetch + analyse
  python experiments/ibm_phase_cal.py --backend ibm_kingston --pairs-from RUN_DIR --submit
  python experiments/ibm_phase_cal.py --fetch CAL_DIR
  # local test with an injected detuning (kHz per stored qubit)
  python experiments/ibm_phase_cal.py --fake FakeKingston --pairs-from RUN_DIR --run-local --inject-khz 3,-6,8,5

Writes CAL_DIR/phase_cal.json (per storage time: phase, contrast, standard error per stored qubit; per qubit: fitted
detuning and T2*), phase_cal.csv and phase_cal.png.
"""
import argparse
import datetime as _dt
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from qmem import ibm_run as ir  # noqa: E402
from ibm_submit import get_backend, estimate_qpu_seconds  # noqa: E402

DEFAULT_T = ",".join(f"{x:g}" for x in np.arange(0, 300.1, 12.5))


def load_pairs(run_dir):
    return [ir.PairCal.from_json(p) for p in json.load(open(os.path.join(run_dir, "pairs.json")))]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--backend", default=None)
    ap.add_argument("--fake", default=None)
    ap.add_argument("--instance", default=None)
    ap.add_argument("--pairs-from", default=None, help="run folder whose qubits to calibrate (else choose afresh)")
    ap.add_argument("--n", type=int, default=4)
    ap.add_argument("--tmem-us", default=DEFAULT_T)
    ap.add_argument("--shots", type=int, default=500)
    ap.add_argument("--inject-khz", default=None, help="local tests only: detuning added to each stored qubit")
    ap.add_argument("--submit", action="store_true")
    ap.add_argument("--run-local", action="store_true")
    ap.add_argument("--fetch", default=None, help="calibration folder of a submitted job: download and analyse")
    ap.add_argument("--max-seconds", type=float, default=60)
    ap.add_argument("--out", default="runs")
    args = ap.parse_args()
    if args.fetch:
        fetch(args)
        return
    if args.backend is None and args.fake is None:
        args.backend = "auto"
    backend, _ = get_backend(args)
    pairs = load_pairs(args.pairs_from) if args.pairs_from else ir.select_pairs(backend, args.n)
    n = len(pairs)
    tmems = [float(x) * 1e-6 for x in args.tmem_us.split(",")]
    inj = np.array([float(x) for x in args.inject_khz.split(",")]) * 1e3 if args.inject_khz else None
    if inj is not None and not args.fake:
        raise SystemExit("--inject-khz is for local tests only")
    dt = getattr(backend, "dt", None) or backend.target.dt
    circuits, used = [], []
    for t in tmems:
        ez = None if inj is None else 2 * np.pi * inj * t
        qc, tu = ir.build_ramsey(n, t, dt=dt, extra_z=ez)
        circuits.append(ir.transpile_for(backend, qc, pairs))
        used.append(tu)
    vals = np.array([[0.0] * n, [np.pi / 2] * n])  # X setting, Y setting
    secs, durs, rep = estimate_qpu_seconds(backend, circuits, 2 * args.shots)
    print(f"backend {backend.name}, stored qubits {[pc.B.q for pc in pairs]}, {len(tmems)} storage times, "
          f"{2 * args.shots} executions each; estimated QPU time {secs:.0f} s")
    stamp = _dt.datetime.now(_dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    d = os.path.join(args.out, f"phasecal_{backend.name}_{stamp}")
    os.makedirs(d, exist_ok=True)
    ir.save_json(os.path.join(d, "pairs.json"), [pc.to_json() for pc in pairs])
    cfg = dict(backend=backend.name, fake=args.fake, n=n, shots=args.shots, tmem_us=[round(t * 1e6, 6) for t in tmems],
               tmem_used_us=[round(t * 1e6, 6) for t in used], est_qpu_s=secs, created_utc=stamp,
               inject_khz=None if inj is None else (inj / 1e3).tolist(), layout=ir.physical_layout(pairs))
    ir.save_json(os.path.join(d, "config.json"), cfg)
    pubs = [(qc, vals, args.shots) for qc in circuits]
    if args.fake and args.run_local:
        from qiskit_aer import AerSimulator
        from qiskit_aer.primitives import SamplerV2 as AerSampler
        from qiskit.transpiler import generate_preset_pass_manager
        sim = AerSimulator.from_backend(backend)
        pm = generate_preset_pass_manager(target=backend.target, optimization_level=0, scheduling_method="alap")
        sampler = AerSampler(options=dict(backend_options=dict(noise_model=sim.options.noise_model,
                                                               method="density_matrix"),
                                          run_options=dict(seed_simulator=11)))
        res = sampler.run([(pm.run(qc), v, s) for qc, v, s in pubs]).result()
        bits = np.stack([r.data.b.to_bool_array(order="little") for r in res])  # (T, 2, shots, n)
        np.savez_compressed(os.path.join(d, "bits.npz"), b=bits)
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
    print(f"submitted job {job.job_id()}; then: python experiments/ibm_phase_cal.py --fetch {d}")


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
    bits = np.stack([r.data.b.to_bool_array(order="little") for r in job.result()])
    np.savez_compressed(os.path.join(d, "bits.npz"), b=bits)
    try:
        cfg["qpu_usage_s"] = job.usage()
    except Exception:  # noqa: BLE001
        pass
    ir.save_json(os.path.join(d, "config.json"), cfg)
    analyse(d)


def analyse(d):
    cfg = json.load(open(os.path.join(d, "config.json")))
    pairs = load_pairs(d)
    bits = np.load(os.path.join(d, "bits.npz"))["b"]
    t = np.array(cfg["tmem_used_us"])
    rows = []
    PH, C, SE = [], [], []
    for k in range(len(t)):
        ex, ey, ph, c, se = ir.ramsey_phases(bits[k, 0], bits[k, 1])
        PH.append(ph)
        C.append(c)
        SE.append(se)
        for i, pc in enumerate(pairs):
            rows.append(dict(t_mem_us=t[k], qubit=pc.B.q, ex=ex[i], ey=ey[i], phase=ph[i], contrast=c[i], se=se[i]))
    PH, C, SE = np.array(PH), np.array(C), np.array(SE)
    unwrapped = np.unwrap(PH, axis=0)
    per_q = []
    for i, pc in enumerate(pairs):
        ok = C[:, i] > 0.15
        w = 1 / np.maximum(SE[ok, i], 1e-3) ** 2
        A = np.stack([np.ones(ok.sum()), t[ok]], 1)
        coef = np.linalg.lstsq(A * np.sqrt(w)[:, None], unwrapped[ok, i] * np.sqrt(w), rcond=None)[0]
        resid = float(np.sqrt(np.mean((unwrapped[ok, i] - A @ coef) ** 2)))
        # contrast decay: C(t) = C0 exp(-t / T2*) fitted on log C where the contrast is clear of the noise
        okc = C[:, i] > 0.1
        cc = np.polyfit(t[okc], np.log(C[okc, i]), 1) if okc.sum() >= 3 else [np.nan, np.nan]
        T2s = float(-1 / cc[0]) if cc[0] < 0 else float("inf")
        per_q.append(dict(qubit=pc.B.q, detuning_khz=float(coef[1] / (2 * np.pi) * 1e3), phase0=float(coef[0]),
                          fit_resid_rad=resid, T2star_us=T2s, contrast0=float(np.exp(cc[1])),
                          T2_echo_us=pc.B.T2 * 1e6, T1_us=pc.B.T1 * 1e6))
        print(f"  stored qubit {pc.B.q}: detuning {per_q[-1]['detuning_khz']:+.2f} kHz (linear-fit residual "
              f"{resid:.2f} rad), free-decay T2* {T2s:.0f} us vs echo T2 {pc.B.T2 * 1e6:.0f} us")
    out = dict(backend=cfg["backend"], stored_qubits=[pc.B.q for pc in pairs], tmem_us=t.tolist(),
               phase=PH.tolist(), contrast=C.tolist(), phase_se=SE.tolist(), per_qubit=per_q)
    ir.save_json(os.path.join(d, "phase_cal.json"), out)
    import csv
    with open(os.path.join(d, "phase_cal.csv"), "w", newline="") as f:
        wr = csv.DictWriter(f, list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axs = plt.subplots(1, 2, figsize=(11, 4))
    cols = ["#2a6fdb", "#e07b39", "#1b9e77", "#c0392b"]
    for i, pc in enumerate(pairs):
        q = per_q[i]
        axs[0].errorbar(t, unwrapped[:, i], yerr=SE[:, i], fmt="o", ms=3, color=cols[i % 4],
                        label=f"q{pc.B.q}: {q['detuning_khz']:+.1f} kHz")
        axs[0].plot(t, q["phase0"] + 2 * np.pi * q["detuning_khz"] * 1e-3 * t, "-", color=cols[i % 4], lw=1)
        axs[1].plot(t, C[:, i], "o", ms=3, color=cols[i % 4], label=f"q{pc.B.q}: T2* {q['T2star_us']:.0f} us "
                                                                    f"(echo {q['T2_echo_us']:.0f})")
        axs[1].plot(t, q["contrast0"] * np.exp(-t / q["T2star_us"]), "-", color=cols[i % 4], lw=1)
    axs[0].set_ylabel("phase picked up (rad, unwrapped)")
    axs[1].set_ylabel("Ramsey contrast")
    for ax in axs:
        ax.set_xlabel("storage time (us)")
        ax.legend(fontsize=7)
    fig.suptitle(f"{cfg['backend']}: stored-qubit phase calibration")
    fig.tight_layout()
    fig.savefig(os.path.join(d, "phase_cal.png"), dpi=150)
    print(f"wrote {d}/phase_cal.json")


if __name__ == "__main__":
    main()
