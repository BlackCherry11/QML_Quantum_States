# Run fake_boston_20261212T165938Z

Backend fake_boston (local noisy simulation of the calibration snapshot), n = 4, 300 tasks x 64 snapshots per storage time, dynamical decoupling off. Estimated QPU time 1.7 min.

Qubit pairs (A, B = stored): 54-55, 99-115, 19-35, 21-20

Single-copy baseline (noiseless Clifford shadows, n = 4): 26 copies for 70%, 69 for 90%.

| storage (us) | rate (pred) | signal pred | signal meas | c70 pred | c70 meas (68% CI) | c90 pred | c90 meas |
|---|---|---|---|---|---|---|---|
| 0 | -0.032 | 0.863 | 0.865 ± 0.004 | 2.0 | 2.0 (2.0-2.0) | 6.7 | 6.6 |
| 25 | -0.147 | 0.737 | 0.737 ± 0.005 | 2.3 | 2.3 (2.2-2.4) | 10.2 | 10.0 |
| 50 | -0.262 | 0.631 | 0.622 ± 0.007 | 2.9 | 3.1 (2.9-3.2) | 14.9 | 15.3 |
| 75 | -0.378 | 0.542 | 0.535 ± 0.009 | 4.1 | 4.0 (3.8-4.2) | 21.3 | 22.1 |
| 100 | -0.493 | 0.467 | 0.463 ± 0.008 | 5.4 | 5.1 (4.9-5.4) | 30.8 | 29.7 |
| 125 | -0.608 | 0.403 | 0.393 ± 0.009 | 7.0 | 7.6 (7.1-8.1) | 43.7 | 43.1 |
| 150 | -0.723 | 0.348 | 0.352 ± 0.010 | 9.5 | 9.4 (8.5-10.4) | 66.3 | 69.5 |
| 175 | -0.838 | 0.302 | 0.310 ± 0.009 | 13.4 | 11.1 (10.2-12.0) | 95.1 | 80.0 |
| 200 | -0.953 | 0.263 | 0.258 ± 0.010 | 16.6 | 16.2 (14.7-17.8) | nan | 117.5 |
| 225 | -1.068 | 0.229 | 0.224 ± 0.011 | 23.0 | 24.0 (20.4-27.4) | nan | nan |
| 250 | -1.183 | 0.201 | 0.199 ± 0.010 | 30.0 | 33.7 (26.3-38.7) | nan | nan |
| 275 | -1.299 | 0.176 | 0.180 ± 0.010 | 43.4 | 34.9 (29.7-43.1) | nan | nan |
| 300 | -1.414 | 0.155 | 0.156 ± 0.010 | 64.5 | 50.5 (41.2-67.4) | nan | nan |

Predicted crossing with the single-copy baseline: 70%: 237 us, 90%: 153 us.
Measured crossing (trained decoder): 70%: 231 us, 90%: 150 us.

nan = target not reached within the copies available per task (128).
