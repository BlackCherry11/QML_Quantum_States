"""Fetch the results of a submitted IBM run into RUN_DIR/bits.npz, then analyse with experiments/ibm_analyze.py.

Usage: python experiments/ibm_fetch.py RUN_DIR [--instance CRN]
Uses the saved account (or QISKIT_IBM_TOKEN / QISKIT_IBM_INSTANCE). Prints the job status and the QPU usage if the
job is not finished yet.
"""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from qmem import ibm_run as ir  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir", nargs="?")
    ap.add_argument("--fetch", metavar="RUN_DIR", help="same as RUN_DIR, as in the other scripts")
    ap.add_argument("--instance", default=None)
    args = ap.parse_args()
    args.run_dir = args.run_dir or args.fetch
    if args.run_dir is None:
        ap.error("give RUN_DIR")
    cfg = json.load(open(os.path.join(args.run_dir, "config.json")))
    from qiskit_ibm_runtime import QiskitRuntimeService
    kw = {}
    if os.environ.get("QISKIT_IBM_TOKEN"):
        kw.update(channel="ibm_quantum_platform", token=os.environ["QISKIT_IBM_TOKEN"])
    if args.instance or os.environ.get("QISKIT_IBM_INSTANCE"):
        kw["instance"] = args.instance or os.environ["QISKIT_IBM_INSTANCE"]
    service = QiskitRuntimeService(**kw)
    T, N, n = cfg["tasks"], cfg["snapshots"], cfg["n"]
    U, W, usage = [], [], []
    for jid in cfg["job_ids"]:
        job = service.job(jid)
        st = job.status()
        st = getattr(st, "name", st)
        print(f"job {jid}: {st}")
        if str(st) not in ("DONE", "JobStatus.DONE"):
            print("not finished yet; run this again later")
            return
        try:
            usage.append(job.usage())
        except Exception:  # noqa: BLE001
            usage.append(None)
        for pub in job.result():
            U.append(pub.data.a.to_bool_array(order="little").reshape(T, N, n).astype(np.int8))
            W.append(pub.data.b.to_bool_array(order="little").reshape(T, N, n).astype(np.int8))
    if len(U) != len(cfg["tmem_us"]):
        raise SystemExit(f"expected {len(cfg['tmem_us'])} PUB results, got {len(U)}")
    np.savez_compressed(os.path.join(args.run_dir, "bits.npz"), u=np.stack(U), w=np.stack(W))
    cfg["qpu_usage_s"] = usage
    ir.save_json(os.path.join(args.run_dir, "config.json"), cfg)
    print(f"saved bits.npz; QPU usage (s): {usage}")
    print(f"next: python experiments/ibm_analyze.py {args.run_dir}")


if __name__ == "__main__":
    main()
