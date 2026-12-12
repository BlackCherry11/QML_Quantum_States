# Run fake_fez_20261212T170233Z

Backend fake_fez (local noisy simulation of the calibration snapshot), n = 4, 300 tasks x 256 snapshots per storage time, dynamical decoupling off. Estimated QPU time 6.7 min.

Qubit pairs (A, B = stored): 2-1, 14-13, 4-3, 36-21

Single-copy baseline (noiseless Clifford shadows, n = 4): 26 copies for 70%, 69 for 90%.

| storage (us) | rate (pred) | signal pred | signal meas | c70 pred | c70 meas (68% CI) | c90 pred | c90 meas |
|---|---|---|---|---|---|---|---|
| 0 | -0.063 | 0.829 | - | 2.0 | - | 7.6 | - |
| 25 | -0.302 | 0.598 | - | 3.1 | - | 16.0 | - |
| 50 | -0.542 | 0.435 | - | 6.3 | - | 36.4 | - |
| 75 | -0.782 | 0.319 | - | 11.4 | - | 77.6 | - |
| 100 | -1.022 | 0.237 | - | 20.1 | - | 163.0 | - |
| 125 | -1.262 | 0.178 | - | 38.1 | - | 345.5 | - |
| 150 | -1.502 | 0.136 | - | 79.1 | - | nan | - |
| 175 | -1.742 | 0.104 | - | 155.6 | - | nan | - |
| 200 | -1.982 | 0.082 | - | 301.7 | - | nan | - |
| 225 | -2.221 | 0.065 | - | nan | - | nan | - |
| 250 | -2.461 | 0.052 | - | nan | - | nan | - |
| 275 | -2.701 | 0.043 | - | nan | - | nan | - |
| 300 | -2.941 | 0.036 | - | nan | - | nan | - |

Predicted crossing with the single-copy baseline: 70%: 110 us, 90%: 71 us.

nan = target not reached within the copies available per task (512).
