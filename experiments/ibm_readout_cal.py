"""Readout-only calibration: are readout errors larger than IBM reports, and do they grow when qubits are read together?

No two-qubit gates. Every qubit is prepared in |0> or |1> (a random bit per shot, RX(0) or RX(pi)) and measured. The
same qubits are read in four settings, one PUB each:

  single   one qubit at a time (one PUB per qubit, the others are idle in |0> and not measured)
  pair     both qubits of one learner pair at a time (A and B are neighbours; one PUB per pair)
  group    all qubits of the first --n-group pairs together
  all      all qubits of all --n-all pairs together (96 qubits for 48 pairs, as in the n = 48 scaling run)
  herald   the 'group' qubits: a first measurement before the RX (mid-circuit), then RX and the usual measurement.
           P(first = 1) is the qubit's starting population in |1> (residual thermal excitation / imperfect reset) plus
           its p(1|0) readout error; the second measurement, kept only when the first read 0, gives the readout error
           of a qubit known to start in |0>. Starting in |1> would act on the learner as an isotropic error (it flips
           the prepared eigenstate in every basis), which is what the existing runs show (results/noise_gap).

From the bits: p(1|0) and p(0|1) per qubit and setting, with 95% binomial intervals, against the reported values; the
probability that both qubits of a pair flip in the same shot (correlated readout errors) against the product; and the
dependence of a qubit's error on the state of its pair partner (state-dependent readout crosstalk). The Bell-frame flip
rates these errors cause (q_u from A, q_w from B, see qmem.noise_gap) are compared with the extra flips measured in the
learner runs (results/noise_gap): if 'all' matches 'single' and the reported values, readout is not the missing error.

Qubits: by default the pairs of the n = 48 Kingston scaling run (results/ibm_run/kingston_20261213/scaling), so the
readout numbers line up with Bell data we already have. Use --pairs-from DIR (any folder with pairs.json) for others, or
--choose to rank couplers on the live calibration of --backend.

The IBM key is read from the environment only (never pass it on the command line or write it to a file):
  export QISKIT_IBM_TOKEN=...            # IBM Cloud API key
  export QISKIT_IBM_INSTANCE=crn:v1:...  # instance CRN (not the name)

Usage
  python experiments/ibm_readout_cal.py --backend ibm_kingston                 # cost only, nothing sent
  python experiments/ibm_readout_cal.py --backend ibm_kingston --submit
  python experiments/ibm_readout_cal.py --fetch RUN_DIR                        # download + analyse
  python experiments/ibm_readout_cal.py --fake FakeKingston --run-local       # local test (no account)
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

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_PAIRS = os.path.join(HERE, "..", "results", "ibm_run", "kingston_20261213", "scaling")


def build(nq, herald=False):
    """nq qubits, each RX(theta_i) then measured into register 'm'; with herald, first measured into register 'h'."""
    from qiskit import ClassicalRegister, QuantumCircuit, QuantumRegister
    from qiskit.circuit import ParameterVector
    regs = [QuantumRegister(nq, "q")]
    if herald:
        regs.append(ClassicalRegister(nq, "h"))
    regs.append(ClassicalRegister(nq, "m"))
    qc = QuantumCircuit(*regs, name=f"ro_{nq}{'_h' if herald else ''}")
    th = ParameterVector("th", nq)
    if herald:
        qc.measure(range(nq), qc.cregs[0])
    for i in range(nq):
        qc.rx(th[i], i)
    qc.measure(range(nq), qc.cregs[-1])
    return qc


def isa(backend, qc, phys):
    from qiskit.transpiler import generate_preset_pass_manager
    pm = generate_preset_pass_manager(backend=backend, optimization_level=1, initial_layout=list(phys),
                                      seed_transpiler=0)
    return pm.run(qc)


def bindings(qc_isa, prep):
    """prep: (shots, nq) bits -> (shots, nq) parameter rows in the ISA circuit's parameter order."""
    names = [p.name for p in qc_isa.parameters]
    col = {f"th[{i}]": i for i in range(prep.shape[1])}
    return np.stack([np.pi * prep[:, col[nm]] for nm in names], 1).astype(float)


def plan(pairs, n_group, n_all):
    """List of (setting, label, physical qubits)."""
    out = []
    for pc in pairs[:n_group]:
        for q in (pc.A.q, pc.B.q):
            out.append(("single", f"q{q}", [q]))
    for pc in pairs[:n_group]:
        out.append(("pair", f"q{pc.A.q}-q{pc.B.q}", [pc.A.q, pc.B.q]))
    out.append(("group", f"{n_group} pairs", ir.physical_layout(pairs[:n_group])))
    if n_all > n_group:
        out.append(("all", f"{n_all} pairs", ir.physical_layout(pairs[:n_all])))
    out.append(("herald", f"{n_group} pairs, heralded", ir.physical_layout(pairs[:n_group])))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--backend", default=None)
    ap.add_argument("--fake", default=None)
    ap.add_argument("--instance", default=None)
    ap.add_argument("--pairs-from", default=DEFAULT_PAIRS, help="folder with pairs.json (qubits to calibrate)")
    ap.add_argument("--choose", action="store_true", help="pick the best --n-all couplers on the live calibration")
    ap.add_argument("--n-group", type=int, default=8, help="pairs read one qubit / one pair at a time, and as a group")
    ap.add_argument("--n-all", type=int, default=48, help="pairs read all together")
    ap.add_argument("--shots-single", type=int, default=1000, help="shots per qubit (single) and per pair (pair)")
    ap.add_argument("--shots-group", type=int, default=4000, help="shots for 'group' and for 'all'")
    ap.add_argument("--seed", type=int, default=2029)
    ap.add_argument("--max-seconds", type=float, default=20)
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
        raise SystemExit("give --backend NAME (or --fake FakeKingston for a local test)")
    backend, _ = get_backend(args)
    if args.choose:
        pairs = ir.select_pairs(backend, args.n_all, ref_tmem_us=0.0)
    else:
        saved = [ir.PairCal.from_json(p) for p in json.load(open(os.path.join(args.pairs_from, "pairs.json")))]
        # refresh the reported numbers from the live calibration, same qubits
        live = {(pc.A.q, pc.B.q): pc for pc in ir.candidate_pairs(backend)}
        pairs = []
        for pc in saved[:max(args.n_all, args.n_group)]:
            lp = live.get((pc.A.q, pc.B.q)) or live.get((pc.B.q, pc.A.q))
            if lp is None:
                raise SystemExit(f"coupler {pc.A.q}-{pc.B.q} is not usable on {backend.name} now; use --choose")
            if lp.A.q != pc.A.q:  # keep the run's roles (A, B)
                lp = ir.PairCal(lp.B, lp.A, lp.e2, lp.t2q, lp.t1q, lp.gate)
            pairs.append(lp)
    n_all = min(args.n_all, len(pairs))
    items = plan(pairs, args.n_group, n_all)
    rng = np.random.default_rng(args.seed)
    pubs, preps, circuits, execs = [], [], [], []
    for setting, label, phys in items:
        S = args.shots_single if setting in ("single", "pair") else args.shots_group
        qc = isa(backend, build(len(phys), herald=setting == "herald"), phys)
        prep = rng.integers(0, 2, (S, len(phys))).astype(np.int8)
        pubs.append((qc, bindings(qc, prep), 1))
        preps.append(prep)
        circuits.append(qc)
        execs.append(S)
    secs = 2.0 + sum(estimate_qpu_seconds(backend, [qc], S)[0] - 2.0 for qc, S in zip(circuits, execs))
    print(f"{backend.name}: {len(pubs)} PUBs ({sum(execs)} executions); estimated QPU time {secs:.1f} s")
    stamp = _dt.datetime.now(_dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    d = os.path.join(args.out, f"readout_{backend.name}_{stamp}")
    os.makedirs(d, exist_ok=True)
    np.savez_compressed(os.path.join(d, "preps.npz"), **{f"p{k}": p for k, p in enumerate(preps)})
    ir.save_json(os.path.join(d, "pairs.json"), [pc.to_json() for pc in pairs])
    cfg = dict(backend=backend.name, fake=args.fake, items=[dict(setting=s, label=l, qubits=q) for s, l, q in items],
               n_group=args.n_group, n_all=n_all, est_qpu_s=secs, created_utc=stamp, seed=args.seed)
    ir.save_json(os.path.join(d, "config.json"), cfg)
    if args.fake and args.run_local:
        from qiskit_aer import AerSimulator
        from qiskit_aer.primitives import SamplerV2 as AerSampler
        sim = AerSimulator.from_backend(backend)
        sampler = AerSampler(options=dict(backend_options=dict(noise_model=sim.options.noise_model),
                                          run_options=dict(seed_simulator=5)))
        save_bits(d, sampler.run(pubs).result())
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
    print(f"submitted job {job.job_id()}; then: python experiments/ibm_readout_cal.py --fetch {d}")


def save_bits(d, results):
    out = {}
    for k, r in enumerate(results):
        out[f"m{k}"] = r.data.m.to_bool_array(order="little").reshape(-1, r.data.m.num_bits).astype(np.int8)
        if hasattr(r.data, "h"):
            out[f"h{k}"] = r.data.h.to_bool_array(order="little").reshape(-1, r.data.h.num_bits).astype(np.int8)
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
    save_bits(d, job.result())
    try:
        cfg["qpu_usage_s"] = job.usage()
    except Exception:  # noqa: BLE001
        pass
    ir.save_json(os.path.join(d, "config.json"), cfg)
    analyse(d)


def wilson(k, n, z=1.96):
    if n == 0:
        return np.nan, np.nan
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return c - h, c + h


def analyse(d):
    cfg = json.load(open(os.path.join(d, "config.json")))
    pairs = [ir.PairCal.from_json(p) for p in json.load(open(os.path.join(d, "pairs.json")))]
    rep = {}
    for pc in pairs:
        rep[pc.A.q], rep[pc.B.q] = (pc.A.p10, pc.A.p01), (pc.B.p10, pc.B.p01)
    prep = np.load(os.path.join(d, "preps.npz"))
    bits = np.load(os.path.join(d, "bits.npz"))
    rows, corr_rows = [], []
    for k, it in enumerate(cfg["items"]):
        x, y = prep[f"p{k}"], bits[f"m{k}"]
        err = (x != y)
        h = bits[f"h{k}"] if f"h{k}" in bits.files else None
        for j, q in enumerate(it["qubits"]):
            r = dict(setting=it["setting"], label=it["label"], qubit=q, reported_p10=rep[q][0], reported_p01=rep[q][1])
            keep = np.ones(len(x), bool)
            if h is not None:
                kk, nn = int(h[:, j].sum()), len(h)
                lo, hi = wilson(kk, nn)
                r.update(p_first1=kk / nn, p_first1_lo95=lo, p_first1_hi95=hi)
                keep = h[:, j] == 0
            for s, nm in ((0, "p10"), (1, "p01")):
                m = (x[:, j] == s) & keep
                kk, nn = int(err[m, j].sum()), int(m.sum())
                lo, hi = wilson(kk, nn)
                r.update({nm: kk / max(nn, 1), f"{nm}_lo95": lo, f"{nm}_hi95": hi, f"{nm}_shots": nn})
            rows.append(r)
        # correlated errors and partner-state dependence, for the learner pairs inside this setting
        pos = {q: j for j, q in enumerate(it["qubits"])}
        for pc in pairs:
            if pc.A.q in pos and pc.B.q in pos:
                a, b = pos[pc.A.q], pos[pc.B.q]
                pa, pb = err[:, a].mean(), err[:, b].mean()
                both = (err[:, a] & err[:, b]).mean()
                row = dict(setting=it["setting"], A=pc.A.q, B=pc.B.q, err_A=pa, err_B=pb, both=both,
                           both_over_product=both / max(pa * pb, 1e-12))
                for who, me, other in (("A", a, b), ("B", b, a)):
                    row[f"err_{who}_partner1"] = err[x[:, other] == 1, me].mean()
                    row[f"err_{who}_partner0"] = err[x[:, other] == 0, me].mean()
                # Bell-frame flips caused by readout alone: q_u from A's bit, q_w from B's bit
                row["q_u_readout"], row["q_w_readout"] = pa, pb
                corr_rows.append(row)
    write(os.path.join(d, "readout_cal.csv"), rows)
    write(os.path.join(d, "readout_pairs.csv"), corr_rows)
    # summary per setting (qubits present in 'single')
    single_q = [r["qubit"] for r in rows if r["setting"] == "single"]
    L = [f"# Readout calibration on {cfg['backend']} ({cfg['created_utc']})", "",
         "Mean over the qubits read in 'single' mode (same qubits in every setting):", "",
         "| setting | p(1|0) | p(0|1) | mean | reported mean |", "|---|---|---|---|---|"]
    for s in ("single", "pair", "group", "all", "herald"):
        rr = [r for r in rows if r["setting"] == s and r["qubit"] in single_q]
        if rr:
            p10, p01 = np.mean([r["p10"] for r in rr]), np.mean([r["p01"] for r in rr])
            rp = np.mean([(r["reported_p10"] + r["reported_p01"]) / 2 for r in rr])
            L.append(f"| {s} | {p10:.4f} | {p01:.4f} | {(p10 + p01) / 2:.4f} | {rp:.4f} |")
    rh = [r for r in rows if r["setting"] == "herald"]
    if rh:
        pf = np.mean([r["p_first1"] for r in rh])
        p10h = np.mean([r["p10"] for r in rh])
        L += ["", f"Heralded: P(first read = 1) = {pf:.4f} (mean); readout p(1|0) after a 0 herald = {p10h:.4f}; so the "
              f"starting |1> population is about {max(pf - p10h, 0):.4f} per qubit. An initialisation error p per qubit "
              f"costs a pair about 2 (p_A + p_B) of contrast: {4 * max(pf - p10h, 0):.4f} here, against the extra "
              "0.023 (Kingston) / 0.036 (Fez) median per pair in results/noise_gap."]
    ra = [r for r in rows if r["setting"] == "all"]
    if ra:
        L += ["", f"All {len(ra)} qubits read together: mean error {np.mean([(r['p10'] + r['p01']) / 2 for r in ra]):.4f}"
              f" vs reported {np.mean([(r['reported_p10'] + r['reported_p01']) / 2 for r in ra]):.4f}."]
    cr = [r for r in corr_rows if r["setting"] in ("all", "group")]
    if cr:
        L += [f"Pairs read together: P(both flip) / product = {np.median([r['both_over_product'] for r in cr]):.2f} "
              f"(median); error with partner in |1> vs |0>: "
              f"{np.mean([r['err_A_partner1'] + r['err_B_partner1'] for r in cr]) / 2:.4f} vs "
              f"{np.mean([r['err_A_partner0'] + r['err_B_partner0'] for r in cr]) / 2:.4f}."]
        L += ["", "Readout alone causes Bell-frame flips q_u ~ err_A and q_w ~ err_B per pair (mean over pairs read in "
              f"'all'/'group': q_u {np.mean([r['q_u_readout'] for r in cr]):.4f}, q_w "
              f"{np.mean([r['q_w_readout'] for r in cr]):.4f}). The learner runs (results/noise_gap/summary.md) show no "
              "single-bit (readout-like) excess beyond the reported readout; if these numbers match the reported ones, "
              "that is confirmed directly."]
    open(os.path.join(d, "summary.md"), "w").write("\n".join(L) + "\n")
    print("\n".join(L))
    plot(d, rows)


def plot(d, rows):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    q = [r["qubit"] for r in rows if r["setting"] == "single"]
    colors = {"single": "#257de0", "pair": "#f47230", "group": "#00b894", "all": "#f2a600", "herald": "#ee7fac"}
    fig, ax = plt.subplots(figsize=(max(6, 0.45 * len(q)), 3.8))
    x = np.arange(len(q))
    rep = [(r["reported_p10"] + r["reported_p01"]) / 2 for r in rows if r["setting"] == "single"]
    ax.scatter(x, rep, marker="_", s=200, color="#191919", label="reported", zorder=4)
    for k, s in enumerate(("single", "pair", "group", "all", "herald")):
        v = {r["qubit"]: (r["p10"] + r["p01"]) / 2 for r in rows if r["setting"] == s}
        ys = [v.get(qq, np.nan) for qq in q]
        ax.scatter(x + (k - 2) * 0.14, ys, s=18, color=colors[s], label=s, zorder=3)
    ax.set_xticks(x, [str(qq) for qq in q], fontsize=7)
    ax.set_xlabel("physical qubit")
    ax.set_ylabel("readout error (p10 + p01) / 2")
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(fontsize=7, frameon=False, ncol=5)
    fig.tight_layout()
    fig.savefig(os.path.join(d, "readout_cal.png"), dpi=150)
    plt.close(fig)


def write(path, rows):
    if not rows:
        return
    keys = []
    for r in rows:
        keys += [k for k in r if k not in keys]
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, keys)
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()
