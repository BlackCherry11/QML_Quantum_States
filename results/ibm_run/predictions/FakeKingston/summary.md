# Run fake_kingston_20261212T170151Z

Backend fake_kingston (local noisy simulation of the calibration snapshot), n = 4, 300 tasks x 256 snapshots per storage time, dynamical decoupling off. Estimated QPU time 6.7 min.

Qubit pairs (A, B = stored): 151-150, 94-95, 55-59, 49-50

Single-copy baseline (noiseless Clifford shadows, n = 4): 26 copies for 70%, 69 for 90%.

| storage (us) | rate (pred) | signal pred | signal meas | c70 pred | c70 meas (68% CI) | c90 pred | c90 meas |
|---|---|---|---|---|---|---|---|
| 0 | -0.070 | 0.819 | - | 2.0 | - | 7.7 | - |
| 25 | -0.202 | 0.684 | - | 2.4 | - | 12.3 | - |
| 50 | -0.333 | 0.573 | - | 3.6 | - | 18.5 | - |
| 75 | -0.464 | 0.482 | - | 4.8 | - | 28.0 | - |
| 100 | -0.596 | 0.406 | - | 6.5 | - | 41.7 | - |
| 125 | -0.727 | 0.343 | - | 9.2 | - | 66.3 | - |
| 150 | -0.859 | 0.291 | - | 13.4 | - | 98.1 | - |
| 175 | -0.990 | 0.247 | - | 20.5 | - | 147.2 | - |
| 200 | -1.122 | 0.211 | - | 28.6 | - | 225.1 | - |
| 225 | -1.253 | 0.181 | - | 36.2 | - | 355.7 | - |
| 250 | -1.385 | 0.155 | - | 55.6 | - | nan | - |
| 275 | -1.516 | 0.134 | - | 76.6 | - | nan | - |
| 300 | -1.648 | 0.116 | - | 119.1 | - | nan | - |

Predicted crossing with the single-copy baseline: 70%: 193 us, 90%: 127 us.

nan = target not reached within the copies available per task (512).
