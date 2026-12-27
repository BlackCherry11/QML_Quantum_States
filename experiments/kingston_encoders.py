"""Do stored-copy encoders beat no encoding under ibm_kingston noise, with the measured phase drifts?

Usage: python experiments/kingston_encoders.py [--out results/kingston_encoders] [--draws 400]

Qubit pool: the 8 stored-qubit calibrations measured on ibm_kingston on 2026-12-13 (two Ramsey calibrations,
results/ibm_run/kingston_20261213/phase_cal{,_screened}): each qubit's T1, free-decay T2*, echo T2 and detuning.
Every physical qubit of a stored block is drawn from this pool (distinct qubits), and the rate is averaged over draws.

Gate and readout figures: means over the 8 couplers used in those runs (their pairs.json calibrations). "excess": gate
and readout errors scaled so that the unencoded learner's rate at t = 0 matches the -0.13 measured in the Kingston
scaling run (about 2x the calibration's loss, cause not yet known).

Phase scenarios during storage (no decoupling, so the coherence time is T2*):
  uncorrected  each qubit keeps its measured detuning (no virtual-Z correction)
  corrected    virtual-Z correction from a calibration taken ~20-40 min earlier: residual detuning ~ N(0, sigma),
               sigma = rms change of the measured detunings between the two calibrations (q21, q95; 40 min apart)
  ideal        no residual detuning
and one optimistic bound:
  echo         perfect dynamical decoupling: coherence time = echo T2, no detuning, no pulse errors

Encoders: none; dual-rail (1 CZ each way); vacuum + single-excitation 1.5-qubit code (hand circuit); one-hot k = 2
(12 CZ each way); study 2's trained 2+1 encoder (general unitaries, generic synthesis); and encoders retrained on the
Kingston storage channel (experiments/kingston_retrain.py writes them; included when the file exists).

Writes rates_<tag>.csv (scenario, noise, encoder, t_us, rate mean, sd over draws, CZ count), summary.md, and figures.
"""
import argparse
import csv
import itertools
import json
import os
import sys
import time
from dataclasses import replace

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from qmem import hardware as hw  # noqa: E402
from qmem import kingston_encoders as ke  # noqa: E402

KDIR = "results/ibm_run/kingston_20261213"
MEASURED_RATE_T0 = -0.13   # Kingston scaling run (n = 2..48, t_mem = 0), docs/ibm_run.md
T_US = np.arange(0, 300.1, 12.5)


def load_pool():
    pool, pairs_all = [], []
    for sub in ("phase_cal", "phase_cal_screened"):
        cal = json.load(open(os.path.join(KDIR, sub, "phase_cal.json")))
        pairs = json.load(open(os.path.join(KDIR, sub, "pairs.json")))
        pairs_all += pairs
        for pq in cal["per_qubit"]:
            pool.append(dict(qubit=pq["qubit"], cal=sub, T1=pq["T1_us"] * 1e-6, T2star=pq["T2star_us"] * 1e-6,
                             T2echo=pq["T2_echo_us"] * 1e-6, detune_hz=pq["detuning_khz"] * 1e3))
    # detuning drift between the two calibrations, for qubits measured in both
    by = {}
    for p in pool:
        by.setdefault(p["qubit"], []).append(p["detune_hz"])
    drifts = [v[1] - v[0] for v in by.values() if len(v) == 2]
    sigma = float(np.sqrt(np.mean(np.square(drifts))))
    return pool, pairs_all, drifts, sigma


def gate_device(pairs):
    """Mean calibration of the couplers used in the Kingston runs (gate/readout errors), Kingston durations."""
    base = hw.DEVICES["ibm_kingston"]
    qs = [p[x] for p in pairs for x in ("A", "B")]
    return replace(base, name="kingston_runs", e1=float(np.mean([q["e1"] for q in qs])),
                   e2=float(np.mean([p["e2"] for p in pairs])), p10=float(np.mean([q["p10"] for q in qs])),
                   p01=float(np.mean([q["p01"] for q in qs])), T1=float(np.mean([q["T1"] for q in qs])),
                   T2=float(np.mean([min(q["T2"], 2 * q["T1"]) for q in qs])))


def mem_qubit(p, scenario, rng, sigma):
    if scenario == "echo":
        return ke.MemQubit(str(p["qubit"]), p["T1"], p["T2echo"], 0.0)
    if scenario == "uncorrected":
        det = p["detune_hz"]
    elif scenario == "corrected":
        det = rng.normal(0, sigma)
    else:
        det = 0.0
    return ke.MemQubit(str(p["qubit"]), p["T1"], p["T2star"], det)


def draws_for(q, pool, n_draws, rng):
    """Ordered tuples of q pool entries on distinct physical qubits: all of them if few, else a random sample."""
    combos = [c for c in itertools.permutations(range(len(pool)), q)
              if len({pool[i]["qubit"] for i in c}) == q]
    if len(combos) <= n_draws:
        return combos
    idx = rng.choice(len(combos), n_draws, replace=False)
    return [combos[i] for i in idx]


def encoders(args):
    out = [ke.enc_none(), ke.enc_dual_rail(), ke.enc_vacuum_single(), ke.enc_one_hot()]
    tr = np.load("results/encoder/trained_main.npz")
    out.append(ke.enc_trained(tr["k2m1_g0.2500"], 2, 1, "trained_1.5q_AD"))
    if os.path.exists(args.retrained):
        rt = np.load(args.retrained)
        for key in rt.files:
            k, m = int(key[1]), int(key[3])
            out.append(ke.enc_trained(rt[key], k, m, f"retrained_{key}"))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/kingston_encoders")
    ap.add_argument("--draws", type=int, default=400)
    ap.add_argument("--retrained", default="results/kingston_encoders/retrained.npz")
    ap.add_argument("--only", nargs="*", default=None, help="encoder labels to run (default all)")
    ap.add_argument("--noise", nargs="*", default=["calibrated", "excess"])
    ap.add_argument("--tag", default="main", help="output file rates_<tag>.csv (run parts in parallel)")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    rng = np.random.default_rng(20261215)
    pool, pairs, drifts, sigma = load_pool()
    dev0 = gate_device(pairs)
    t0 = time.time()
    lam = ke.fit_excess(dev0, MEASURED_RATE_T0)
    devs = {"calibrated": dev0, "excess": ke.excess_device(dev0, lam)}
    meta = dict(pool=pool, detuning_drifts_hz=drifts, sigma_residual_hz=sigma, gate_device=dev0.__dict__,
                excess_factor=lam, measured_rate_t0=MEASURED_RATE_T0)
    print(f"pool {len(pool)} qubits, residual detuning sigma {sigma:.0f} Hz, excess factor {lam:.2f} "
          f"({time.time() - t0:.0f} s)", flush=True)
    encs = encoders(args)
    if args.only:
        encs = [e for e in encs if e.label in args.only]
    rows = []
    scen = ["uncorrected", "corrected", "ideal", "echo"]
    for nname, dev in [(k, v) for k, v in devs.items() if k in args.noise]:
        for enc in encs:
            t1 = time.time()
            st = ke.gate_stage(enc, dev)
            meta.setdefault("gates", {})[enc.label] = dict(n2q=st.n2q, duration_us=st.duration * 1e6)
            combos = draws_for(enc.q, pool, args.draws, rng)
            for sc in scen:
                # one residual-detuning draw per (combo, qubit), fixed across storage times; for the random
                # 'corrected' scenario, repeat small combo sets so every encoder averages >= --draws phase draws
                reps = int(np.ceil(args.draws / len(combos))) if sc == "corrected" else 1
                mqs = [[mem_qubit(pool[i], sc, rng, sigma) for i in c] for c in combos for _ in range(reps)]
                for t in T_US:
                    r = np.array([ke.block_rate(st, dev, t * 1e-6, mq) for mq in mqs])
                    rows.append(dict(noise=nname, scenario=sc, encoder=enc.label, k=enc.k, m=enc.m, t_us=float(t),
                                     rate=float(r.mean()), sd=float(r.std()), draws=len(mqs), n2q=st.n2q))
            print(f"{nname:10s} {enc.label:22s} CZ {st.n2q:3d}  {len(combos)} draws  {time.time() - t1:.0f} s",
                  flush=True)
            with open(os.path.join(args.out, f"rates_{args.tag}.csv"), "w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(rows[0]))
                w.writeheader()
                w.writerows(rows)
    with open(os.path.join(args.out, f"meta_{args.tag}.json"), "w") as f:
        json.dump(meta, f, indent=1, default=float)


if __name__ == "__main__":
    main()
