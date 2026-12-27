# Readout calibration on ibm_kingston (20261226T235058Z)

Mean over the qubits read in 'single' mode (same qubits in every setting):

| setting | p(1|0) | p(0|1) | mean | reported mean |
|---|---|---|---|---|
| single | 0.0026 | 0.0087 | 0.0056 | 0.0051 |
| pair | 0.0041 | 0.0082 | 0.0062 | 0.0051 |
| group | 0.0034 | 0.0086 | 0.0060 | 0.0051 |
| all | 0.0039 | 0.0087 | 0.0063 | 0.0051 |
| herald | 0.0018 | 0.0078 | 0.0048 | 0.0051 |

Heralded: P(first read = 1) = 0.0024 (mean); readout p(1|0) after a 0 herald = 0.0018; so the starting |1> population is about 0.0006 per qubit. An initialisation error p per qubit costs a pair about 2 (p_A + p_B) of contrast: 0.0023 here, against the extra 0.023 (Kingston) / 0.036 (Fez) median per pair in results/noise_gap.

All 96 qubits read together: mean error 0.0119 vs reported 0.0086.
Pairs read together: P(both flip) / product = 0.00 (median); error with partner in |1> vs |0>: 0.0110 vs 0.0112.

Readout alone causes Bell-frame flips q_u ~ err_A and q_w ~ err_B per pair (mean over pairs read in 'all'/'group': q_u 0.0102, q_w 0.0119). The learner runs (results/noise_gap/summary.md) show no single-bit (readout-like) excess beyond the reported readout; if these numbers match the reported ones, that is confirmed directly.
