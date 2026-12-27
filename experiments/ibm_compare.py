"""Two chip runs that go with the growth-with-size run (experiments/ibm_decay.py). Nothing is sent without --submit.

  single   the learner without quantum memory, measured on the chip (qmem.single_copy_run)
  pairs    entangled hidden states for the two-copy learner, with an entanglement witness (qmem.pair_states)

  python experiments/ibm_compare.py single --fake FakeKingston                      # rehearsal
  python experiments/ibm_compare.py pairs --backend ibm_kingston --excess E.json    # qubits, cost, prediction; nothing sent
  python experiments/ibm_compare.py --run RUN_DIR --submit 0                        # send part 0 of the prepared folder
  python experiments/ibm_compare.py --run RUN_DIR --fetch                           # download finished parts and analyse them

The rows of a run are split into parts (jobs) by whole tasks, so any finished part can be analysed alone. A part that already has a
job id is never sent again.
"""
import argparse
import datetime as _dt
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
sys.path.insert(0, os.path.dirname(__file__))
from ibm_decay import service_kw  # noqa: E402
from ibm_submit import estimate_qpu_seconds, get_backend  # noqa: E402
from qmem import decay_run as dr  # noqa: E402
from qmem import pair_states as ps  # noqa: E402
from qmem import single_copy_run as sc  # noqa: E402
from qmem.ibm_run import save_json  # noqa: E402

BLOCKS = {"single": "8x192x2048,6x192x768,4x288x192,2x288x64", "pairs": "32x64x768,16x160x256,8x160x128,4x128x64,2x128x64"}
# extra error: chance of a flipped bit per qubit for "single", depolarizing error per CZ for "pairs"
LEVELS = {"single": [("calibration", 0.0), ("calibration + 1% flips per qubit", 0.01)],
          "pairs": [("calibration", 0.0), ("calibration + 1.5% per CZ", 0.015), ("calibration + 3% per CZ", 0.03)]}


def group_size(kind, cfg, n):
    return (cfg["sites"] if kind == "single" else 2 * len(cfg["qubits"])) // n


def part_of(d, cfg):
    """Job number of every row, and of every witness row: consecutive pairs of task groups go round the parts, so each part has both folds."""
    r = (d["rows"][:, 1] // 2) % cfg["parts"]
    return r, (d["wrows"][:, 1] % cfg["parts"] if "wrows" in d else np.zeros(0, int))


def subset(d, bits, wbits, cfg, parts):
    """Design and blocks restricted to finished parts, with tasks renumbered."""
    kind = cfg["kind"]
    rp, wp = part_of(d, cfg)
    out, blocks, rows = {}, [], d["rows"].copy()
    for bi, (n, T, N) in enumerate(cfg["blocks"]):
        k = group_size(kind, cfg, n)
        g = np.arange(T // k)
        keep = g[np.isin((g // 2) % cfg["parts"], parts)]
        new = np.full(T // k, -1)
        new[keep] = np.arange(len(keep))
        sel = rows[:, 0] == bi
        rows[sel, 1] = new[rows[sel, 1]]
        tasks = (keep[:, None] * k + np.arange(k)).ravel()
        for key in d:
            if key[-1] == str(bi) and key[0] != "w":
                out[key] = d[key][tasks]
        blocks.append((n, len(tasks), N))
    ok = np.isin(rp, parts)
    out["rows"] = rows[ok]
    if len(wp):
        wr = d["wrows"].copy()
        for j, (n, T, N) in enumerate(cfg["witness"]):
            k = group_size(kind, cfg, n)
            g = np.arange(T // k)
            keep = g[np.isin(g % cfg["parts"], parts)]
            sel = wr[:, 0] == j
            wr[sel, 1] = np.searchsorted(keep, wr[sel, 1])
            tasks = (keep[:, None] * k + np.arange(k)).ravel()
            out.update({f"{x}{j}": d[f"{x}{j}"][tasks] for x in ("wP", "wQ", "wa", "wb", "wr")})
        kw = np.isin(wp, parts)
        out["wrows"], wbits = wr[kw], wbits[kw]
    return out, bits[ok], wbits, blocks


def analyse(d, bits, wbits, cfg, parts=None):
    if parts is not None and len(parts) < cfg["parts"]:
        d, bits, wbits, blocks = subset(d, bits, wbits, cfg, parts)
    else:
        blocks = [tuple(b) for b in cfg["blocks"]]
    if cfg["kind"] == "single":
        return sc.analyse(d, bits, cfg["sites"], blocks)
    m = len(cfg["qubits"])
    o = ps.analyse(d, bits, m, blocks)
    if "wrows" in d:
        o["witness"] = ps.analyse_witness(d, wbits, m)
    return o


def report(o, title):
    print(f"\n{title}")
    for x in o["learners"]:
        more = f"   signal {x['signal']:.3f} +- {x['signal_se']:.3f} (product of contrasts {x['signal_product']:.3f})" if "signal" in x else ""
        print(f"  n = {x['n']:2d}: copies for 70% {x['c70']:.4g} [{x['c70_ci'][0]:.4g}, {x['c70_ci'][1]:.4g}], "
              f"accuracy {x['acc'][-1]:.3f} at {x['copies'][-1]} copies{more}")
    for w in o.get("witness", ()):
        print(f"  witness, n = {w['n']}: |<P>| + |<Q>| + |<PQ>| mean {w['W_mean']:.3f}, lowest {w['W_min']:.3f} (separable: at most 1); "
              f"{w['states_above_bound_3se']} of {w['states']} states above by 3 standard errors")


def circuits(backend, cfg, d):
    """[(circuit, bindings, job number of each row)]"""
    rp, wp = part_of(d, cfg)
    if cfg["kind"] == "single":
        from qiskit.transpiler import generate_preset_pass_manager
        qc = generate_preset_pass_manager(backend=backend, optimization_level=1, seed_transpiler=0,
                                          initial_layout=cfg["qubits"]).run(sc.build_circuit(cfg["sites"]))
        return [(qc, sc.bindings(qc, *sc.row_view(d, cfg["sites"], [tuple(b) for b in cfg["blocks"]])), rp)]
    m = len(cfg["qubits"])
    out = []
    for two, ang, part in ((True, ps.row_angles(d, m, [tuple(b) for b in cfg["blocks"]]), rp),
                           (False, ps.witness_angles(d, m), wp)):
        qc = ps.transpile_for(backend, ps.build_circuit(m, two), cfg["qubits"])
        out.append((qc, ps.bindings(qc, *ang), part))
    return out


def seconds(backend, circs, part):
    return float(2 + sum(estimate_qpu_seconds(backend, [qc], int((p == part).sum()))[0] - 2 for qc, _, p in circs))


def predict(backend, noise, cfg, d, x):
    """The analysis of simulated bits for the rows of the design at extra-error level x."""
    blocks, rng = [tuple(b) for b in cfg["blocks"]], np.random.default_rng(cfg["seed"] + 1)
    if cfg["kind"] == "single":
        return analyse(d, sc.simulate(backend, cfg["qubits"], *sc.row_view(d, cfg["sites"], blocks), rng, init=x), None, cfg)
    models = [ps.LineModel(backend, ln, extra_cz=x, noise=noise) for ln in cfg["qubits"]]
    bits = ps.simulate([m.table() for m in models], d, len(models), blocks, rng)
    return analyse(d, bits, ps.simulate_witness([m.table(False) for m in models], d, len(models), rng), cfg)


def prepare(a):
    a.parts = a.parts or {"single": 2, "pairs": 4}[a.kind]
    backend, _ = get_backend(a)
    excess = json.load(open(a.excess)) if a.excess else None
    blocks = [tuple(int(x) for x in b.split("x")) for b in (a.blocks or BLOCKS[a.kind]).split(",")]
    cfg = dict(kind=a.kind, backend=backend.name, fake=a.fake, blocks=blocks, parts=a.parts, seed=a.seed, excess=a.excess,
               created_utc=_dt.datetime.now(_dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ"), jobs={})
    rng = np.random.default_rng(a.seed)
    if a.kind == "single":
        if a.qubits_from:
            tr = json.load(open(os.path.join(a.qubits_from, "config.json")))["triples"]
        else:
            tr, _ = dr.select_triples(backend, a.lines or 16, excess)
        # sites run over all fresh-copy qubits, then all stored-copy qubits, then the helpers
        cfg.update(qubits=[int(t[j]) for j in range(3) for t in tr], sites=3 * len(tr))
    else:
        cfg["qubits"], cfg["weights"] = ps.select_lines(backend, a.lines or 16, excess)
    for n, T, _ in blocks:
        k = group_size(a.kind, cfg, n)
        if T % (2 * k * a.parts):
            raise SystemExit(f"n = {n}: tasks must be a multiple of {2 * k * a.parts}")
    if a.kind == "single":
        d = sc.make_design(rng, cfg["sites"], blocks)
    else:
        cfg["witness"] = [tuple(int(x) for x in b.split("x")) for b in a.witness.split(",")]
        for n, T, _ in cfg["witness"]:
            if T % (group_size(a.kind, cfg, n) * a.parts):
                raise SystemExit("witness tasks must fill the lines in every part")
        d = ps.make_design(rng, len(cfg["qubits"]), blocks, cfg["witness"])
    circs = circuits(backend, cfg, d)
    cfg["est_qpu_s"] = [seconds(backend, circs, p) for p in range(a.parts)]
    mb = max(sum((p == j).sum() * V.shape[1] * 8 for _, V, p in circs) for j in range(a.parts)) / 1e6
    print(f"{a.kind} on {backend.name}: qubits {cfg['qubits']}\n{sum(len(V) for _, V, _ in circs)} executions in {a.parts} jobs, estimated "
          f"{', '.join(f'{x:.0f}' for x in cfg['est_qpu_s'])} s, bindings up to {mb:.0f} MB per job; gates "
          f"{[dict(c.count_ops()) for c, _, _ in circs]}")
    folder = os.path.join(a.out, f"{a.kind}_{backend.name}_{cfg['created_utc']}_s{a.seed}")
    os.makedirs(folder)
    np.savez_compressed(os.path.join(folder, "design.npz"), **d)
    save_json(os.path.join(folder, "config.json"), cfg)
    noise = None
    if a.kind == "pairs":
        from qiskit_aer.noise import NoiseModel
        noise = NoiseModel.from_backend(backend)
    pred = {lab: predict(backend, noise, cfg, d, x) for lab, x in LEVELS[a.kind]}
    for lab, o in pred.items():
        report(o, f"prediction, {lab}")
    save_json(os.path.join(folder, "prediction.json"), pred)
    print(f"\nprepared {folder}; nothing submitted")


def load(folder):
    z = np.load(os.path.join(folder, "design.npz"))
    return json.load(open(os.path.join(folder, "config.json"))), {k: z[k] for k in z.files}


def submit(a):
    cfg, d = load(a.run)
    part = a.submit
    if cfg["fake"]:
        raise SystemExit("this is a rehearsal folder")
    if str(part) in cfg["jobs"] or not 0 <= part < cfg["parts"]:
        raise SystemExit("part already sent, or no such part")
    if not os.path.exists(os.path.join(a.run, "prediction.json")):
        raise SystemExit("no prediction.json: write the prediction first")
    a.backend = cfg["backend"]
    backend, _ = get_backend(a)
    circs = circuits(backend, cfg, d)
    secs = seconds(backend, circs, part)
    if secs > a.max_seconds:
        raise SystemExit(f"estimated {secs:.0f} s > --max-seconds {a.max_seconds}")
    from qiskit_ibm_runtime import SamplerV2
    s = SamplerV2(mode=backend)
    s.options.default_shots = 1
    s.options.dynamical_decoupling.enable = False
    s.options.twirling.enable_gates = False
    s.options.twirling.enable_measure = False
    job = s.run([(qc, V[p == part], 1) for qc, V, p in circs])
    cfg["jobs"][str(part)] = dict(id=job.job_id(), est_qpu_s=secs)
    save_json(os.path.join(a.run, "config.json"), cfg)
    print(f"submitted {job.job_id()} (part {part}), estimate {secs:.0f} s")


def fetch(a):
    cfg, d = load(a.run)
    from qiskit_ibm_runtime import QiskitRuntimeService
    service = QiskitRuntimeService(**service_kw(a.instance))
    width = cfg["sites"] if cfg["kind"] == "single" else 4 * len(cfg["qubits"])
    parts = part_of(d, cfg)
    bits = [np.zeros((len(p), width), np.int8) for p in parts]
    done = []
    for part, j in sorted(cfg["jobs"].items()):
        job = service.job(j["id"])
        st = str(getattr(job.status(), "name", job.status()))
        print(f"part {part}, job {j['id']}: {st}")
        if st != "DONE":
            continue
        for i, r in enumerate(job.result()):
            bits[i][parts[i] == int(part)] = r.data.c.to_bool_array(order="little").reshape(-1, width)
        done.append(int(part))
        try:
            j["qpu_usage_s"] = job.usage()
        except Exception:  # noqa: BLE001
            pass
    save_json(os.path.join(a.run, "config.json"), cfg)
    if not done:
        return
    np.savez_compressed(os.path.join(a.run, "bits.npz"), bits=bits[0], wbits=bits[1], parts=done)
    o = analyse(d, bits[0], bits[1], cfg, done)
    o["parts"] = done
    save_json(os.path.join(a.run, "analysis.json"), o)
    report(o, f"measured on {cfg['backend']}, parts {done} of {cfg['parts']}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("kind", nargs="?", choices=["single", "pairs"])
    ap.add_argument("--backend", default=None)
    ap.add_argument("--fake", default=None)
    ap.add_argument("--instance", default=None)
    ap.add_argument("--blocks", default=None, help="n x tasks x snapshots, comma separated")
    ap.add_argument("--witness", default="32x8x300,16x16x300", help="pairs: n x tasks x shots per setting")
    ap.add_argument("--parts", type=int, default=None, help="number of jobs (single 2, pairs 4)")
    ap.add_argument("--lines", type=int, default=None, help="A-B-E lines (single, 16) or lines of four (pairs, 16)")
    ap.add_argument("--excess", default=None, help="json with measured extra error per coupler, for the qubit choice")
    ap.add_argument("--qubits-from", default=None, help="single: use the qubits of this ibm_decay run folder")
    ap.add_argument("--seed", type=int, default=2051)
    ap.add_argument("--run", default=None)
    ap.add_argument("--submit", type=int, default=None, metavar="PART")
    ap.add_argument("--fetch", action="store_true")
    ap.add_argument("--max-seconds", type=float, default=45)
    ap.add_argument("--out", default="runs")
    a = ap.parse_args()
    if a.run and a.fetch:
        fetch(a)
    elif a.run and a.submit is not None:
        submit(a)
    elif a.kind and (a.backend is None) != (a.fake is None):
        prepare(a)
    else:
        raise SystemExit("give a kind with --backend or --fake, or --run with --submit PART or --fetch")


if __name__ == "__main__":
    main()
