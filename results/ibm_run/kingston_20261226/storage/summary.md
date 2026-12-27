# Run ibm_kingston_20261226T234003Z

Backend ibm_kingston, n = 4, 500 tasks x 64 snapshots per storage time, dynamical decoupling off. Estimated QPU time 1.7 min.

Qubit pairs (A, B = stored): 13-14, 126-127, 95-94, 36-21

Single-copy baseline (noiseless Clifford shadows, n = 4): 26 copies for 70%, 69 for 90%.

| storage (us) | rate (pred) | signal pred | signal meas | c70 pred | c70 meas (68% CI) | c90 pred | c90 meas |
|---|---|---|---|---|---|---|---|
| 0 | -0.103 | 0.780 | 0.732 ± 0.004 | 2.0 | 2.3 (2.2-2.3) | 8.5 | 10.4 |
| 25 | -0.291 | 0.602 | 0.544 ± 0.006 | 3.2 | 3.7 (3.6-3.9) | 16.4 | 21.5 |
| 50 | -0.479 | 0.467 | 0.427 ± 0.007 | 5.1 | 5.9 (5.7-6.2) | 29.4 | 39.0 |
| 75 | -0.667 | 0.365 | 0.322 ± 0.007 | 8.1 | 11.4 (10.6-12.3) | 52.7 | 68.8 |
| 100 | -0.855 | 0.287 | 0.242 ± 0.007 | 12.7 | 19.6 (18.4-21.0) | 92.8 | nan |
| 125 | -1.043 | 0.227 | 0.183 ± 0.008 | 22.2 | 38.4 (34.6-43.6) | nan | nan |
| 150 | -1.231 | 0.181 | 0.145 ± 0.008 | 34.1 | 77.9 (62.9-96.4) | nan | nan |
| 175 | -1.420 | 0.145 | 0.107 ± 0.007 | 59.7 | nan (nan-nan) | nan | nan |
| 200 | -1.608 | 0.117 | 0.077 ± 0.007 | 103.7 | nan (nan-nan) | nan | nan |

Predicted crossing with the single-copy baseline: 70%: 135 us, 90%: 87 us.
Measured crossing (trained decoder): 70%: 111 us, 90%: between 75 and 100 us.

nan = target not reached within the copies available per task (128).
