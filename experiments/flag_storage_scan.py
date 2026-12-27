"""Is there any place on the chip where detecting natural energy decay during storage beats storing the copy bare?

Study 4 (docs/kingston_encoders.md) used averages over eight good stored qubits. Here every coupler (dual-rail) and every
three-qubit line (1.5-qubit code) of a calibration snapshot is tried with its own T1, T2 and errors, under the most
favourable assumption: a perfect echo, so that the reported echo T2 applies and no phase error is left. The control is
the bare copy on the best qubits of the chip, or on the best qubit of the same block.

  python experiments/flag_storage_scan.py --fakes FakeKingston FakeFez FakeMarrakesh --n 4
"""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from qmem import hardware as hw  # noqa: E402
from qmem import kingston_encoders as ke  # noqa: E402
from qmem.chain_run import line_cost  # noqa: E402

TIMES = np.array([50, 100, 150, 200, 250, 300]) * 1e-6


def disjoint(cands, n, k):
    """Greedy choice of blocks with no common qubit until n logical qubits are covered."""
    used, out = set(), []
    for c in sorted(cands, key=lambda c: -c["score"]):
        if used & set(c["q"]):
            continue
        used |= set(c["q"])
        out.append(c)
        if len(out) * k >= n:
            break
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--fakes", nargs="+", default=["FakeKingston", "FakeFez", "FakeMarrakesh"])
    ap.add_argument("--n", type=int, default=4)
    ap.add_argument("--excess", type=float, nargs="+", default=[1.0, 2.3], help="factors on gate and readout errors")
    ap.add_argument("--shortlist", type=int, default=60, help="blocks per code kept after the perfect-gate ranking")
    ap.add_argument("--out", default="results/flag_storage")
    a = ap.parse_args()
    from qiskit_ibm_runtime import fake_provider as fp
    os.makedirs(a.out, exist_ok=True)
    res = []
    for name in a.fakes:
        b = getattr(fp, name)()
        qc, ec = line_cost(b)
        nb = {}
        for (x, y) in ec:
            nb.setdefault(x, set()).add(y)
        mq = {q: ke.MemQubit(str(q), c["t1"], min(c["t2"], 2 * c["t1"])) for q, c in qc.items()}
        free = {q: np.array([ke.storage_rate_closed_form(t, m.T1, m.T2, "none") for t in TIMES]) for q, m in mq.items()}

        def device(qs, lam):
            e2 = np.mean([ec[(x, y)] for x, y in zip(qs, qs[1:])]) if len(qs) > 1 else np.mean(
                [ec[(qs[0], y)] for y in nb[qs[0]]])
            ro = np.mean([qc[q]["ro"] for q in qs])
            T1 = len(qs) / sum(1 / qc[q]["t1"] for q in qs)
            T2 = min(len(qs) / sum(1 / qc[q]["t2"] for q in qs), 2 * T1)
            d = hw.Device("b", "cz", np.mean([qc[q]["sx"] for q in qs]), float(e2), ro, ro, T1, T2, 32e-9, 70e-9)
            return ke.excess_device(d, lam)
        codes = {"dual_rail": (ke.enc_dual_rail(), 1, [(x, y) for x, y in ec if x < y]),
                 "vac_single_1.5q": (ke.enc_vacuum_single(), 2, [(x, m, y) for m in nb for x in nb[m] for y in nb[m] if x < y])}
        ratio = {q: m.T2 / m.T1 for q, m in mq.items()}
        print(f"\n{name}: couplers whose two qubits both have T2 > 4/3 T1 (needed for dual-rail even with perfect gates): "
              f"{sum(min(ratio[x], ratio[y]) > 4 / 3 for x, y in ec if x < y)} of {len(ec) // 2}")
        for lam in a.excess:
            bare = {q: np.array([ke.block_rate(ke.gate_stage(ke.enc_none(), device((q,), lam)), device((q,), lam), t, [m])
                                 for t in TIMES]) for q, m in mq.items() if q in nb}
            for ti, t in enumerate(TIMES):
                top = np.mean(sorted((r[ti] for r in bare.values()), reverse=True)[:a.n])
                row = dict(chip=name, errors=lam, t_us=t * 1e6, bare_best=float(top))
                for c, (enc, k, blocks) in codes.items():
                    # rank by the storage times of the block, then compute the short list exactly
                    pre = sorted(blocks, key=lambda qs: -np.mean([free[q][ti] for q in qs]))[:a.shortlist]
                    cand = []
                    for qs in pre:
                        dv = device(qs, lam)
                        key = (enc.label, qs, lam)
                        if key not in CACHE:
                            CACHE[key] = ke.gate_stage(enc, dv)
                        r = ke.block_rate(CACHE[key], dv, t, [mq[q] for q in qs])
                        own = max(bare[q][ti] for q in qs)
                        cand.append(dict(q=qs, rate=r, own=own, score=r))
                    best = disjoint(cand, a.n, k)
                    gain = disjoint([dict(x, score=x["rate"] - x["own"]) for x in cand], a.n, k)
                    row[c] = float(np.mean([x["rate"] for x in best]))
                    row[c + "_gain_same_block"] = float(np.mean([x["rate"] - x["own"] for x in gain]))
                res.append(row)
                print("  " + "  ".join(f"{x}={v:.3f}" if isinstance(v, float) else f"{x}={v}" for x, v in row.items()))
    json.dump(res, open(os.path.join(a.out, "scan.json"), "w"), indent=1)


CACHE = {}
if __name__ == "__main__":
    main()
