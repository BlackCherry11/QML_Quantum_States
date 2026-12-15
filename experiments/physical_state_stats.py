"""Weights and sizes of the strong correlators the task-A queries are drawn from, per family and n.
Writes results/physical/strong_correlators.csv."""
import os
import sys

import warnings

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
sys.path.insert(0, os.path.dirname(__file__))
from qmem import physical as ph  # noqa: E402
from run_physical import OUT, STRONG, make_state  # noqa: E402

warnings.simplefilter("ignore", RuntimeWarning)  # quench states with no strong correlator give empty means
rows = []
rng = np.random.default_rng(7)
for n in (4, 6, 8, 10):
    for fam in ("tfim", "xxz", "quench"):
        for _ in range(10):
            a = ph.pauli_vector(make_state(fam, n, rng)[0]).reshape(-1)
            idx = np.arange(1, 4 ** n)
            c = ph.index_to_codes(idx[np.abs(a[1:]) >= STRONG], n)
            w = (c != 0).sum(1)
            ztype = np.isin(c, (0, 3)).all(1)
            rows.append(dict(family=fam, n=n, n_strong=len(w), mean_weight=w.mean(), frac_weight_gt_half=(w > n / 2).mean(),
                             frac_ztype=ztype.mean(), mean_abs=np.abs(a[1:][np.abs(a[1:]) >= STRONG]).mean()))
d = pd.DataFrame(rows).groupby(["family", "n"]).mean().round(3)
d.to_csv(os.path.join(OUT, "strong_correlators.csv"))
print(d.to_string())
