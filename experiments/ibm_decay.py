"""Decay-threshold test on an IBM chip (qmem.decay_run): cost, submit, fetch, analyse. Nothing is sent without --submit.

  python experiments/ibm_decay.py --fake FakeKingston --init 0.008          # rehearsal: compiled circuits + noise model
  python experiments/ibm_decay.py --backend ibm_kingston                    # cost, qubits and prediction, nothing sent
  python experiments/ibm_decay.py --run RUN_DIR --submit                    # send exactly the prepared folder
  python experiments/ibm_decay.py --run RUN_DIR --fetch                     # download (when done) and analyse

A run folder holds config.json, design.npz, prediction.json (written before the submission) and later bits.npz and
analysis.json. A folder that already has a job id is never submitted again.
"""
import argparse
import datetime as _dt
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
sys.path.insert(0, os.path.dirname(__file__))
from qmem import decay_run as dr  # noqa: E402
from qmem.ibm_run import save_json  # noqa: E402

CLIFFORD70 = {2: 8, 4: 26, 8: 416}   # noiseless single-copy Clifford shadows (simulated, studies 1-3)


LEVELS = [("calibration", 0.0, 0.0), ("calibration + 0.8% wrong start", 0.008, 0.0), ("calibration + 3% per CZ", 0.0, 0.03)]


def parse_blocks(s):
    return tuple(tuple(int(x) for x in b.split("x")) for b in s.split(","))


def load(d):
    cfg = json.load(open(os.path.join(d, "config.json")))
    z = np.load(os.path.join(d, "design.npz"))
    return cfg, {k: z[k] for k in z.files}


def service_kw(instance=None):
    kw = {}
    if os.environ.get("QISKIT_IBM_TOKEN"):
        kw.update(channel="ibm_quantum_platform", token=os.environ["QISKIT_IBM_TOKEN"])
    if instance or os.environ.get("QISKIT_IBM_INSTANCE"):
        kw["instance"] = instance or os.environ["QISKIT_IBM_INSTANCE"]
    return kw


def control_design(rng, rows, m=dr.SITES, helper=False):
    """Random known-answer preparations for the circuit without decay gates: same basis on A and B."""
    b = rng.integers(1, 4, (rows, m))
    return dict(bA=b, bB=b, sA=rng.integers(0, 2, (rows, m)), sB=rng.integers(0, 2, (rows, m)),
                gi=np.arange(rows) % 2 if helper else np.zeros(rows, int))


def report(o, title):
    print(f"\n{title}\nslope of r(gamma) - r(0) against log2(1 - gamma): {o['slope']:.3f} "
          f"[{o['slope_ci'][0]:.3f}, {o['slope_ci'][1]:.3f}]")
    for k, g in enumerate(o["gammas"]):
        print(f"  gamma {g:.2f}: r = {o['rate'][k]:+.3f}, r - r(0) = {o['rate'][k] - o['rate'][0]:+.3f} "
              f"(theory {np.log2(1 - g):+.3f}), with flag r = {o['rate_flag'][k]:+.3f}")
    for f in (False, True):
        print("  copies for 70%, " + ("flag used" if f else "flag ignored"))
        for g in o["gammas"]:
            line = [x for x in o["learners"] if x["flag"] == f and x["gamma"] == g]
            print(f"    gamma {g:.2f}: " + "   ".join(
                f"n={x['n']}: {x['c70']:.3g} [{x['c70_ci'][0]:.3g}, {x['c70_ci'][1]:.3g}]" for x in line))


def analyse_bits(d, cfg, ds, u, w, e):
    blocks = [tuple(b) for b in cfg["blocks"]]
    o = dr.analyse(ds, u, w, e, blocks, cfg["gammas"])
    return o


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--backend", default=None)
    ap.add_argument("--fake", default=None)
    ap.add_argument("--instance", default=None)
    ap.add_argument("--blocks", default="8x100x256,4x200x128,2x200x64", help="n x tasks x snapshots, per gamma")
    ap.add_argument("--control-rows", type=int, default=8000)
    ap.add_argument("--rows-per-pub", type=int, default=50000)
    ap.add_argument("--seed", type=int, default=2028)
    ap.add_argument("--init", type=float, default=0.0, help="simulation: chance per qubit to start in |1>")
    ap.add_argument("--extra-cz", type=float, default=0.0, help="simulation: extra error per CZ")
    ap.add_argument("--excess", default=None, help="json with measured extra error per coupler, for the qubit choice")
    ap.add_argument("--gammas", default=",".join(str(g) for g in dr.GAMMAS))
    ap.add_argument("--sites", type=int, default=dr.SITES)
    ap.add_argument("--helper-cal", action="store_true", help="control rows calibrate the helper's readout instead")
    ap.add_argument("--qubits-from", default=None, help="use the lines of an earlier run folder")
    ap.add_argument("--merge", nargs="*", default=None, help="analyse several finished run folders as one experiment")
    ap.add_argument("--run", default=None, help="prepared run folder")
    ap.add_argument("--submit", action="store_true")
    ap.add_argument("--fetch", action="store_true")
    ap.add_argument("--max-seconds", type=float, default=150, help="refuse to submit above this estimate")
    ap.add_argument("--out", default="runs")
    a = ap.parse_args()
    from ibm_submit import estimate_qpu_seconds, get_backend

    if a.merge:
        merge(a.merge, a.out)
        return

    if a.run and a.fetch:
        cfg, ds = load(a.run)
        from qiskit_ibm_runtime import QiskitRuntimeService
        job = QiskitRuntimeService(**service_kw(a.instance)).job(cfg["job_id"])
        st = str(getattr(job.status(), "name", job.status()))
        print(f"job {cfg['job_id']}: {st}")
        if st != "DONE":
            return
        res = job.result()
        m = cfg["sites"]

        def bits(rs, k):
            return np.concatenate([getattr(r.data, k).to_bool_array(order="little").reshape(-1, m)
                                   for r in rs]).astype(np.int8)
        u, w, e = (bits(res[:-1], k) for k in "abe")
        cu, cw, ce = (bits(res[-1:], k) for k in "abe")
        np.savez_compressed(os.path.join(a.run, "bits.npz"), u=u, w=w, e=e, cu=cu, cw=cw, ce=ce)
        try:
            cfg["qpu_usage_s"] = job.usage()
        except Exception:  # noqa: BLE001
            pass
        save_json(os.path.join(a.run, "config.json"), cfg)
        finish(a.run, cfg, ds, u, w, e, cu, cw, ce)
        return

    if a.run and a.submit:
        cfg, ds = load(a.run)
        if cfg.get("job_id") or cfg["fake"]:
            raise SystemExit("already submitted, or a rehearsal folder")
        if not os.path.exists(os.path.join(a.run, "prediction.json")):
            raise SystemExit("no prediction.json: write the prediction first")
        a.backend = cfg["backend"]
        backend, _ = get_backend(a)
        triples = [tuple(t) for t in cfg["triples"]]
        pubs, circs = make_pubs(backend, triples, ds, cfg)
        secs = estimate(backend, circs, pubs, estimate_qpu_seconds)
        if secs > a.max_seconds:
            raise SystemExit(f"estimated {secs:.0f} s > --max-seconds {a.max_seconds}")
        from qiskit_ibm_runtime import SamplerV2
        s = SamplerV2(mode=backend)
        s.options.default_shots = 1
        s.options.dynamical_decoupling.enable = False
        s.options.twirling.enable_gates = False
        s.options.twirling.enable_measure = False
        job = s.run(pubs)
        cfg.update(job_id=job.job_id(), est_qpu_s=secs)
        save_json(os.path.join(a.run, "config.json"), cfg)
        print(f"submitted {job.job_id()}, estimate {secs:.0f} s")
        return

    if (a.backend is None) == (a.fake is None):
        raise SystemExit("give --backend or --fake (or --run with --submit / --fetch)")
    backend, _ = get_backend(a)
    blocks = parse_blocks(a.blocks)
    triples, weights = dr.select_triples(backend, a.sites, excess=json.load(open(a.excess)) if a.excess else None)
    if a.qubits_from:
        old = json.load(open(os.path.join(a.qubits_from, "config.json")))
        triples, weights = [tuple(t) for t in old["triples"]], old["weights"]
    rng = np.random.default_rng(a.seed)
    gammas = tuple(float(x) for x in a.gammas.split(","))
    ds = dr.make_design(rng, blocks, gammas, a.sites)
    ctl = control_design(rng, a.control_rows, a.sites, a.helper_cal)
    ds.update({f"c_{k}": v for k, v in ctl.items()})
    stamp = _dt.datetime.now(_dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    cfg = dict(backend=backend.name, fake=a.fake, triples=triples, weights=weights, blocks=blocks, gammas=gammas,
               sites=a.sites, helper_cal=a.helper_cal, rows_per_pub=a.rows_per_pub, seed=a.seed, created_utc=stamp, init=a.init,
               extra_cz=a.extra_cz, excess=a.excess)
    pubs, circs = make_pubs(backend, triples, ds, cfg)
    cfg["est_qpu_s"] = estimate(backend, circs, pubs, estimate_qpu_seconds)
    print(f"backend {backend.name}, lines A-B-E: {triples}\n{len(ds['gi'])} + {a.control_rows} executions, "
          f"estimated {cfg['est_qpu_s']:.0f} s (billed about 1.2x); gates {dict(circs[0].count_ops())}")
    d = os.path.join(a.out, f"decay_{backend.name}_{stamp}")
    os.makedirs(d)
    np.savez_compressed(os.path.join(d, "design.npz"), **ds)
    save_json(os.path.join(d, "config.json"), cfg)
    # prediction: the compiled circuits under the chip's current noise model, at two levels of unreported error
    pred = {}
    levels = LEVELS
    if a.fake:
        levels = [("rehearsal", a.init, a.extra_cz)]
    for lab, i, c in levels:
        T = dr.outcome_tables(backend, triples, gammas, init=i, extra_cz=c)
        u, w, e = dr.simulate_rows(T, ds, np.random.default_rng(a.seed + 1))
        pred[lab] = analyse_bits(d, cfg, ds, u, w, e)
        report(pred[lab], f"prediction, {lab}")
    save_json(os.path.join(d, "prediction.json"), pred)
    print(f"\nprepared {d}; nothing submitted")


def make_pubs(backend, triples, ds, cfg):
    qc = dr.transpile_for(backend, dr.build_circuit(cfg["sites"]), triples)
    qn = dr.transpile_for(backend, dr.build_circuit(cfg["sites"], "helper" if cfg.get("helper_cal") else False), triples)
    V = dr.bindings(qc, ds, cfg["gammas"])
    k = cfg["rows_per_pub"]
    pubs = [(qc, V[i:i + k], 1) for i in range(0, len(V), k)]
    ctl = {x: ds[f"c_{x}"] for x in ("bA", "bB", "sA", "sB", "gi")}
    pubs.append((qn, dr.bindings(qn, ctl, (0.0, 1.0)), 1))
    return pubs, [qc, qn]


def estimate(backend, circs, pubs, est):
    s1, _, _ = est(backend, [circs[0]], sum(len(p[1]) for p in pubs[:-1]))
    s2, _, _ = est(backend, [circs[1]], len(pubs[-1][1]))
    return float(s1 + s2 - 2.0)


def merge(dirs, out):
    """Joint analysis; the prediction is the same analysis of simulated bits for the same rows."""
    cfgs, designs = zip(*[load(d) for d in dirs])
    if len({json.dumps([c["triples"], c["blocks"], c["gammas"]]) for c in cfgs}) != 1:
        raise SystemExit("the runs differ in qubits, blocks or gammas")
    ds, blocks = dr.merge_designs(designs, [tuple(b) for b in cfgs[0]["blocks"]], cfgs[0]["sites"])
    cfg = dict(cfgs[0], blocks=blocks, merged=list(dirs), job_id=[c.get("job_id") for c in cfgs],
               qpu_usage_s=[c.get("qpu_usage_s") for c in cfgs])
    os.makedirs(out, exist_ok=True)
    save_json(os.path.join(out, "config.json"), cfg)
    if all(os.path.exists(os.path.join(d, "bits.npz")) for d in dirs):
        bits = [np.load(os.path.join(d, "bits.npz")) for d in dirs]
        for k in ("bA", "bB", "sA", "sB", "gi"):
            ds[f"c_{k}"] = np.concatenate([x[f"c_{k}"] for x in designs])
        finish(out, cfg, ds, *[np.concatenate([b[k] for b in bits]) for k in ("u", "w", "e", "cu", "cw", "ce")])
        return
    from ibm_submit import get_backend
    backend, _ = get_backend(argparse.Namespace(fake=cfg["fake"], backend=cfg["backend"], instance=None))
    pred = {}
    for lab, i, c in LEVELS:
        T = dr.outcome_tables(backend, [tuple(t) for t in cfg["triples"]], cfg["gammas"], init=i, extra_cz=c)
        pred[lab] = analyse_bits(out, cfg, ds, *dr.simulate_rows(T, ds, np.random.default_rng(cfg["seed"] + 1)))
        report(pred[lab], f"prediction, {lab}")
    save_json(os.path.join(out, "prediction.json"), pred)


def finish(d, cfg, ds, u, w, e, cu, cw, ce):
    o = analyse_bits(d, cfg, ds, u, w, e)
    ctl = {x: ds[f"c_{x}"] for x in ("bA", "bB", "sA", "sB", "gi")}
    if cfg.get("helper_cal"):
        g, p10, p01 = dr.realised_decay(ds, e, ctl, ce, cfg["gammas"])
        o.update(realised_gamma=g.tolist(), helper_p10=p10.tolist(), helper_p01=p01.tolist())
    else:
        q = dr.pair_calibration(ctl, cu, cw, np.zeros_like(ce), np.arange(len(cu)))
        o["control_rate_no_decay_gates"] = float(dr.rates(q)[0])
    save_json(os.path.join(d, "analysis.json"), o)
    report(o, f"measured on {cfg['backend']}")
    if cfg.get("helper_cal"):
        print(f"helper readout errors {np.mean(p10):.4f} (0 -> 1), {np.mean(p01):.4f} (1 -> 0); realised gamma "
              + ", ".join(f"{x:.4f}" for x in g.mean(1)))
    else:
        print(f"rate without the decay gates: {o['control_rate_no_decay_gates']:+.3f}")


if __name__ == "__main__":
    main()
