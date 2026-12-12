# Run fake_pittsburgh_20261212T170108Z

Backend fake_pittsburgh (local noisy simulation of the calibration snapshot), n = 4, 300 tasks x 256 snapshots per storage time, dynamical decoupling off. Estimated QPU time 6.7 min.

Qubit pairs (A, B = stored): 74-75, 150-151, 61-60, 127-126

Single-copy baseline (noiseless Clifford shadows, n = 4): 26 copies for 70%, 69 for 90%.

| storage (us) | rate (pred) | signal pred | signal meas | c70 pred | c70 meas (68% CI) | c90 pred | c90 meas |
|---|---|---|---|---|---|---|---|
| 0 | -0.032 | 0.863 | - | 2.0 | - | 6.6 | - |
| 25 | -0.139 | 0.746 | - | 2.2 | - | 9.8 | - |
| 50 | -0.245 | 0.646 | - | 2.9 | - | 14.4 | - |
| 75 | -0.351 | 0.561 | - | 3.6 | - | 20.6 | - |
| 100 | -0.458 | 0.488 | - | 5.0 | - | 27.9 | - |
| 125 | -0.564 | 0.425 | - | 6.3 | - | 38.4 | - |
| 150 | -0.670 | 0.371 | - | 8.9 | - | 53.8 | - |
| 175 | -0.777 | 0.325 | - | 10.2 | - | 78.0 | - |
| 200 | -0.883 | 0.285 | - | 13.6 | - | 105.0 | - |
| 225 | -0.990 | 0.250 | - | 19.9 | - | 162.0 | - |
| 250 | -1.096 | 0.221 | - | 24.9 | - | 209.9 | - |
| 275 | -1.202 | 0.195 | - | 30.1 | - | 347.0 | - |
| 300 | -1.309 | 0.173 | - | 42.4 | - | 464.7 | - |

Predicted crossing with the single-copy baseline: 70%: 257 us, 90%: 167 us.

nan = target not reached within the copies available per task (512).
