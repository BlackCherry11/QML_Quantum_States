# Run screened_corrected

Backend ibm_kingston, n = 4, 300 tasks x 64 snapshots per storage time, dynamical decoupling off. Estimated QPU time 0.8 min.

Qubit pairs (A, B = stored): 20-21, 29-28, 39-33, 94-95

Single-copy baseline (noiseless Clifford shadows, n = 4): 26 copies for 70%, 69 for 90%.

| storage (us) | rate (pred) | signal pred | signal meas | c70 pred | c70 meas (68% CI) | c90 pred | c90 meas |
|---|---|---|---|---|---|---|---|
| 0 | -0.059 | 0.831 | 0.793 ± 0.005 | 2.0 | 2.0 (2.0-2.1) | 7.5 | 8.8 |
| 25 | -0.204 | 0.682 | 0.579 ± 0.010 | 2.5 | 3.6 (3.4-3.8) | 11.9 | 19.7 |
| 50 | -0.349 | 0.562 | 0.445 ± 0.011 | 3.5 | 5.7 (5.4-6.1) | 19.6 | 39.2 |
| 75 | -0.494 | 0.464 | 0.337 ± 0.013 | 5.2 | 10.0 (9.2-10.9) | 31.3 | 104.8 |
| 100 | -0.639 | 0.385 | 0.253 ± 0.013 | 7.7 | 17.5 (15.0-20.8) | 49.0 | nan |
| 125 | -0.784 | 0.320 | 0.231 ± 0.012 | 10.9 | 24.0 (21.5-28.1) | 76.6 | nan |
| 150 | -0.929 | 0.268 | 0.188 ± 0.012 | 16.6 | 41.5 (31.3-50.5) | 118.8 | nan |

Predicted crossing with the single-copy baseline: 70%: none up to 150 us, 90%: 119 us.
Measured crossing (trained decoder): 70%: 129 us, 90%: 64 us.

nan = target not reached within the copies available per task (128).
