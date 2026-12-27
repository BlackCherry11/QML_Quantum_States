# Testing the energy-decay threshold on ibm_kingston

This section up to "Result" was written and pushed before the job was submitted.

## Question

The threshold theorem says how much energy decay (T1) the stored copy may suffer before the two-copy learner loses its
exponential advantage: the copies needed grow as 2^(-r n), with r = log2(1 - gamma) per qubit, against 2^n for learners
without quantum memory. The advantage ends at gamma = 1/2. If every decay is flagged, the threshold moves to gamma = 6/7.
The theorem is proved. What the chip can test is whether its assumptions hold on a real device: independent pairs, a loss
that multiplies from site to site, and a flag that is good enough to use.

## Circuit

Eight lines of three neighbouring qubits A - B - E (fresh copy, stored copy, helper). Decay of strength gamma acts on B by
Ry(t) on E, CX(B, E), Ry(-t) on E, CX(B, E) with t = arccos(sqrt(1 - gamma)), then a flip of B if E reads 1, done in
software. This is exact amplitude damping (`tests/test_decay_run.py`). It uses 2 CZ, the Bell measurement one more. There
is no storage time, so the phase drift that limited the storage runs plays no part.

States are the product-state ensemble of rho = (I + aP)/2^n, a = +-0.95, as in the earlier runs.

## Fixed design

- gamma = 0, 0.2, 0.35, 0.5, 0.6, 0.7: parameters of one circuit, all rows in random order.
- Per gamma: n = 8, 150 tasks x 512 snapshots; n = 4, 200 x 128; n = 2, 200 x 64. In all 556,800 single shots.
- Control: 8,000 shots of the same circuit without the decay gates.
- Qubits: `decay_run.select_triples` on the calibration at preparation time (lowest expected error, no two lines adjacent),
  adding the extra error measured per coupler in the scaling run of 2026-12-26 (`results/decay_run/coupler_excess_20261226.json`;
  couplers it did not measure get its mean, 3.2%) and leaving out qubits whose measured readout error was above 2.5%. This rule was changed before submission, when those numbers arrived.
- Learner: likelihood ratio between the two candidate Paulis. The per-site tables it needs come from other tasks only
  (two folds). The same shots are decoded twice, ignoring E and using E.
- r(gamma) comes from known-answer shots (A and B prepared in the same basis), 95% intervals by bootstrap.
- Estimated 145 s of QPU time, about 175 s billed. One job, no repeat (changed after the job failed, see below).

## Prediction

Compiled circuits under the live noise model, at three levels of error (as reported; plus 0.8% of qubits starting in |1>;
plus 3% error per CZ). The last two bracket the unexplained loss of the 2026-12-13 runs.

| gamma | r - r(0) | n = 8 copies for 70%, flag ignored | n = 8, flag used |
|---|---|---|---|
| 0 | 0 | 2 / 3 / 6 | 2 / 3 / 5 |
| 0.2 | -0.32 | 11 / 15 / 26 | 3 / 4 / 7 |
| 0.35 | -0.62 | 46 / 99 / 223 | 5 / 7 / 13 |
| 0.5 | -1.00 | 225 / 431 / >1024 | 8 / 13 / 23 |
| 0.6 | -1.32 | 897 / >1024 / >1024 | 16 / 21 / 42 |
| 0.7 | -1.74 | >1024 | 24 / 38 / 70 |

r(0) = -0.10 / -0.20 / -0.32. Single-copy Clifford shadows need 416 copies at n = 8 and 26 at n = 4 (noiseless simulation).

1. The slope of r(gamma) - r(0) against log2(1 - gamma) is 1.
2. The learner's signal at n = 8 equals the product of the per-site contrasts.
3. With the flag ignored, the two-copy learner beats 416 copies at gamma = 0.35 and loses at 0.6.
4. With the flag used, it stays below 100 copies up to gamma = 0.7.

**What would count against it.** A slope more than 0.05 from 1 with an interval that excludes 1; a signal that differs
from the product by more than 3 standard errors at two or more settings; a loss to 416 copies at gamma = 0.35 or a win at
0.6 with the flag ignored; more than 416 copies at gamma = 0.6 with the flag used. **Inconclusive** if r(0) is below -0.5.

Added before submission: today's heralded readout puts the wrong-start rate near 0.06%, so the third column (3% per CZ) is now
the expected one. The control without decay gates measures what the two extra CZ cost.

## Change after a failed first job (before any data)

The first job (dco5o1kf4m3s73cleu0g, 2026-12-27) was cancelled by IBM with error 1305, "ran longer than maximum execution
time", after 116 s of circuits. It returned no data and was billed 139 s, so 215 s were left. IBM documents a limit of three hours, so the real cause is
unknown. The largest job that had finished that day ran 104 s. The run is therefore repeated as three separate jobs of about
38 s each, on the same qubits, 137 s billed expected. Each job holds all settings; together per gamma: n = 8, 120 tasks x 512; n = 4, 108 x 128; n = 2, 108 x 64;
control 8,100 shots. If a job fails, no replacement is sent and the finished ones are analysed.

Predicted copies for 70% at n = 8 for this smaller design (same three noise levels; `results/decay_run/kingston_20261227/prediction.json`):
flag ignored 71 / 119 / 298 at gamma = 0.35, 432 / 598 / >1024 at 0.5, >1024 at 0.6; flag used 17 / 26 / 38 at 0.6 and
30 / 47 / 74 at 0.7. The four predictions and the criteria above stay as they are.

## Limits

- The decay is applied by gates, not suffered in storage. This tests the rule, not the chip's own memory.
- The helper qubit is the environment that a naturally decaying qubit loses its photon to. Reading it stands in for an
  erasure code; the test shows what a flag is worth, not how to obtain one.
- Single-copy costs are simulated and noiseless, which favours the single-copy side.
- Eight sites do not show the large-n limit directly.
- "Threshold at 1/2" is for ideal gates. Gate error adds r(0) to every rate, so the raw crossing on the chip is earlier.
