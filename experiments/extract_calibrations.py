"""Median calibration figures of IBM devices from the calibration snapshots shipped with qiskit-ibm-runtime.

Usage: python experiments/extract_calibrations.py   (needs qiskit-ibm-runtime; tested with 0.52.1)
Writes results/hardware/calibrations.csv. The presets in qmem.hardware.DEVICES are copied from this table.
"""
import csv
import os
import warnings

import numpy as np
from qiskit_ibm_runtime import fake_provider as fp

warnings.filterwarnings("ignore")
NAMES = ["FakeBoston", "FakePittsburgh", "FakeAachen", "FakeKingston", "FakeMarrakesh", "FakeFez", "FakeTorino",
         "FakeNighthawk", "FakeBrisbane", "FakeSherbrooke", "FakeKyiv"]


def row(name):
    b = getattr(fp, name)()
    t = b.target
    two = [o for o in ("cz", "ecr", "cx") if o in t.operation_names][0]

    def vals(op, attr):
        return np.array([getattr(p, attr) for p in t[op].values() if p is not None and getattr(p, attr) is not None])

    e2 = vals(two, "error")
    e2 = e2[e2 < 0.5]  # drop couplers reported as broken (error 1)
    props = b.properties()
    p10 = [props.qubit_property(i, "prob_meas1_prep0")[0] for i in range(b.num_qubits)]
    p01 = [props.qubit_property(i, "prob_meas0_prep1")[0] for i in range(b.num_qubits)]
    qp = [x for x in t.qubit_properties if x is not None]
    return dict(backend=b.name, qubits=b.num_qubits, snapshot=str(props.last_update_date), two_qubit_gate=two,
                e2_median=np.median(e2), e2_mean=e2.mean(), e1_sx_median=np.median(vals("sx", "error")),
                readout_median=np.median(vals("measure", "error")), p_meas1_prep0_median=np.median(p10),
                p_meas0_prep1_median=np.median(p01), T1_us_median=np.median([x.t1 for x in qp if x.t1]) * 1e6,
                T2_us_median=np.median([x.t2 for x in qp if x.t2]) * 1e6,
                t2q_ns=np.median(vals(two, "duration")) * 1e9, t1q_ns=np.median(vals("sx", "duration")) * 1e9,
                readout_ns=np.median(vals("measure", "duration")) * 1e9)


def main():
    os.makedirs("results/hardware", exist_ok=True)
    rows = [row(n) for n in NAMES]
    with open("results/hardware/calibrations.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        for r in rows:
            w.writerow({k: (f"{v:.6g}" if isinstance(v, float) else v) for k, v in r.items()})
    for r in rows:
        print(r["backend"], r["snapshot"], r["two_qubit_gate"], f"e2={r['e2_median']:.2e}", f"ro={r['readout_median']:.2e}")


if __name__ == "__main__":
    main()
