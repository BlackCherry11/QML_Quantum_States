"""Realised decay of the growth-with-size run: P(helper = 1 | B prepared in |1>), corrected with the helper's measured
readout errors, with bootstrap intervals. Usage: python experiments/realised_decay.py RUN_DIR [RUN_DIR ...]"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from qmem import decay_run as dr  # noqa: E402

dirs = sys.argv[1:]
ds = [np.load(os.path.join(d, "design.npz")) for d in dirs]
bt = [np.load(os.path.join(d, "bits.npz")) for d in dirs]
gammas = json.load(open(os.path.join(dirs[0], "config.json")))["gammas"]


def cat(files, k):
    return np.concatenate([f[k] for f in files])


d, c_gi = {k: cat(ds, k) for k in ("bB", "sB", "gi")}, cat(ds, "c_gi")
e, ce = cat(bt, "e"), cat(bt, "ce")
rng, out = np.random.default_rng(0), []
for t in range(200):
    i = rng.integers(0, len(e), len(e)) if t else np.arange(len(e))
    j = rng.integers(0, len(ce), len(ce)) if t else np.arange(len(ce))
    g, p10, p01 = dr.realised_decay({k: v[i] for k, v in d.items()}, e[i], {"gi": c_gi[j]}, ce[j], gammas)
    x = np.log2(1 - g)
    out.append([*g.mean(1), (x[-1] - x[0]).mean() / np.log2((1 - gammas[-1]) / (1 - gammas[0])), p10.mean(), p01.mean()])
out = np.array(out)
lo, hi = np.percentile(out[1:], [2.5, 97.5], 0)
for k, name in enumerate([f"realised gamma, set {g:g}" for g in gammas]
                         + ["slope this decay implies", "helper 0 read as 1", "helper 1 read as 0"]):
    print(f"{name}: {out[0, k]:.4f} [{lo[k]:.4f}, {hi[k]:.4f}]")
