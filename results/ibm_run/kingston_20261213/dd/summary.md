# Run ibm_kingston_20261213T122009Z

Backend ibm_kingston, n = 4, 300 tasks x 64 snapshots per storage time, dynamical decoupling on. Estimated QPU time 1.7 min.

Qubit pairs (A, B = stored): 148-149, 15-14, 94-95, 20-21

Single-copy baseline (noiseless Clifford shadows, n = 4): 26 copies for 70%, 69 for 90%.

| storage (us) | rate (pred) | signal pred | signal meas | c70 pred | c70 meas (68% CI) | c90 pred | c90 meas |
|---|---|---|---|---|---|---|---|
| 0 | -0.052 | 0.839 | 0.782 ± 0.006 | 2.0 | 2.0 (2.0-2.0) | 7.2 | 8.4 |
| 25 | -0.182 | 0.703 | 0.256 ± 0.011 | 2.4 | 16.1 (14.8-19.0) | 11.3 | nan |
| 50 | -0.311 | 0.591 | 0.020 ± 0.009 | 3.4 | nan (nan-nan) | 17.7 | nan |
| 75 | -0.440 | 0.497 | -0.011 ± 0.010 | 4.7 | nan (nan-nan) | 26.9 | nan |
| 100 | -0.570 | 0.420 | -0.010 ± 0.012 | 6.5 | nan (nan-nan) | 39.7 | nan |
| 125 | -0.699 | 0.356 | -0.005 ± 0.010 | 9.1 | nan (nan-nan) | 61.8 | nan |
| 150 | -0.829 | 0.302 | 0.001 ± 0.009 | 12.8 | nan (nan-nan) | 87.1 | nan |
| 175 | -0.958 | 0.257 | 0.015 ± 0.008 | 17.5 | nan (nan-nan) | nan | nan |
| 200 | -1.088 | 0.220 | 0.014 ± 0.008 | 24.2 | nan (nan-nan) | nan | nan |
| 225 | -1.217 | 0.189 | 0.009 ± 0.007 | 35.9 | nan (nan-nan) | nan | nan |
| 250 | -1.347 | 0.163 | 0.014 ± 0.007 | 47.3 | nan (nan-nan) | nan | nan |
| 275 | -1.476 | 0.141 | 0.005 ± 0.008 | 68.6 | nan (nan-nan) | nan | nan |
| 300 | -1.605 | 0.122 | 0.006 ± 0.007 | 111.7 | nan (nan-nan) | nan | nan |

Predicted crossing with the single-copy baseline: 70%: 205 us, 90%: 133 us.
Measured crossing (trained decoder): 70%: between 25 and 50 us, 90%: between 0 and 25 us.

nan = target not reached within the copies available per task (128).
