# Run fake_boston_20261212T170024Z

Backend fake_boston (local noisy simulation of the calibration snapshot), n = 4, 300 tasks x 256 snapshots per storage time, dynamical decoupling off. Estimated QPU time 6.7 min.

Qubit pairs (A, B = stored): 54-55, 99-115, 19-35, 21-20

Single-copy baseline (noiseless Clifford shadows, n = 4): 26 copies for 70%, 69 for 90%.

| storage (us) | rate (pred) | signal pred | signal meas | c70 pred | c70 meas (68% CI) | c90 pred | c90 meas |
|---|---|---|---|---|---|---|---|
| 0 | -0.032 | 0.863 | - | 2.0 | - | 6.7 | - |
| 25 | -0.147 | 0.737 | - | 2.3 | - | 10.0 | - |
| 50 | -0.262 | 0.631 | - | 3.1 | - | 15.9 | - |
| 75 | -0.378 | 0.542 | - | 4.1 | - | 21.4 | - |
| 100 | -0.493 | 0.467 | - | 5.2 | - | 31.0 | - |
| 125 | -0.608 | 0.403 | - | 6.7 | - | 43.7 | - |
| 150 | -0.723 | 0.348 | - | 9.3 | - | 63.9 | - |
| 175 | -0.838 | 0.302 | - | 11.7 | - | 96.4 | - |
| 200 | -0.953 | 0.263 | - | 17.4 | - | 143.5 | - |
| 225 | -1.068 | 0.229 | - | 23.1 | - | 208.5 | - |
| 250 | -1.183 | 0.201 | - | 32.2 | - | 340.8 | - |
| 275 | -1.299 | 0.176 | - | 46.6 | - | 487.1 | - |
| 300 | -1.414 | 0.155 | - | 54.9 | - | nan | - |

Predicted crossing with the single-copy baseline: 70%: 235 us, 90%: 155 us.

nan = target not reached within the copies available per task (512).
