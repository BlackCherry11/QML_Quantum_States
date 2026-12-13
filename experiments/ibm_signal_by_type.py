"""Signal vs storage time split by the type of the unknown Pauli, for one or more run folders, against the model.

Usage: python experiments/ibm_signal_by_type.py OUT.png LABEL=RUN_DIR [LABEL=RUN_DIR ...]
'Z-type': P has only I and Z (the stored state is a Z eigenstate on every qubit, insensitive to phase errors).
'with X/Y': at least one X or Y in P. Also writes OUT.csv.
"""
import csv
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from qmem import ibm_run as ir  # noqa: E402

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

out = sys.argv[1]
runs = [a.split("=", 1) for a in sys.argv[2:]]
fig, axs = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
rows = []
styles = ["o", "s", "^", "D"]
cols = ["#e07b39", "#2a6fdb", "#1b9e77", "#c0392b"]
pred_done = False
for (label, d), mk, col in zip(runs, styles, cols):
    cfg = json.load(open(os.path.join(d, "config.json")))
    pairs = [ir.PairCal.from_json(p) for p in json.load(open(os.path.join(d, "pairs.json")))]
    tk = np.load(os.path.join(d, "tasks.npz"))
    b = np.load(os.path.join(d, "bits.npz"))
    P, a = tk["P"], tk["a"]
    zt = np.all((P == 0) | (P == 3), 1)
    t = np.array(cfg["tmem_us"])
    for ax, m, name in ((axs[0], zt, "Z-type P"), (axs[1], ~zt, "P with X or Y")):
        meas, se, pred = [], [], []
        for k, tu in enumerate(cfg["tmem_used_us"]):
            vp = ir.v_values(P[m], b["u"][k][m], b["w"][k][m]).mean(1)
            meas.append(vp.mean())
            se.append(vp.std() / np.sqrt(len(vp)))
            pred.append(ir.predicted_signal(ir.model(pairs, tu * 1e-6), P[m], a[m]).mean())
            rows.append(dict(run=label, subset=name, tasks=int(m.sum()), t_mem_us=t[k], signal_meas=meas[-1],
                             se=se[-1], signal_pred=pred[-1]))
        if not pred_done:
            ax.plot(t, pred, "-", color="#6b6b6b", label="model prediction")
        ax.errorbar(t, meas, yerr=se, fmt=mk, color=col, ms=4, label=f"{label} (measured)")
        ax.set_title(f"{name} ({int(m.sum())} tasks)")
        ax.set_xlabel("storage time of copy B (us)")
    pred_done = True
axs[0].set_ylabel("mean Bell estimate of tr(P rho)$^2$")
for ax in axs:
    ax.axhline(0, color="#999999", lw=0.8)
    ax.legend(fontsize=8)
fig.suptitle(f"{cfg['backend']}, n = {cfg['n']}: measured signal by Pauli type")
fig.tight_layout()
fig.savefig(out, dpi=150)
with open(out.replace(".png", ".csv"), "w", newline="") as f:
    w = csv.DictWriter(f, list(rows[0]))
    w.writeheader()
    w.writerows(rows)
print(out)
