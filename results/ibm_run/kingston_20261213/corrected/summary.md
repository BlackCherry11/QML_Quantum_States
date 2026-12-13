# Run corrected

Backend ibm_kingston, n = 4, 300 tasks x 64 snapshots per storage time, dynamical decoupling off. Estimated QPU time 1.7 min.

Qubit pairs (A, B = stored): 148-149, 15-14, 94-95, 20-21

Single-copy baseline (noiseless Clifford shadows, n = 4): 26 copies for 70%, 69 for 90%.

| storage (us) | rate (pred) | signal pred | signal meas | c70 pred | c70 meas (68% CI) | c90 pred | c90 meas |
|---|---|---|---|---|---|---|---|
| 0 | -0.052 | 0.839 | 0.801 ± 0.005 | 2.0 | 2.0 (2.0-2.0) | 7.2 | 7.9 |
| 25 | -0.182 | 0.703 | 0.555 ± 0.011 | 2.4 | 3.7 (3.5-4.0) | 11.3 | 22.5 |
| 50 | -0.311 | 0.591 | 0.252 ± 0.014 | 3.4 | 21.8 (19.4-29.1) | 17.7 | nan |
| 75 | -0.440 | 0.497 | 0.148 ± 0.015 | 4.7 | nan (nan-nan) | 26.9 | nan |
| 100 | -0.570 | 0.420 | 0.105 ± 0.016 | 6.5 | nan (nan-nan) | 39.7 | nan |
| 125 | -0.699 | 0.356 | 0.069 ± 0.016 | 9.1 | nan (nan-nan) | 61.8 | nan |
| 150 | -0.829 | 0.302 | 0.031 ± 0.014 | 12.8 | nan (nan-nan) | 87.1 | nan |
| 175 | -0.958 | 0.257 | 0.041 ± 0.013 | 17.5 | nan (nan-nan) | nan | nan |
| 200 | -1.088 | 0.220 | 0.040 ± 0.011 | 24.2 | nan (nan-nan) | nan | nan |
| 225 | -1.217 | 0.189 | 0.053 ± 0.010 | 35.9 | nan (nan-nan) | nan | nan |
| 250 | -1.347 | 0.163 | 0.045 ± 0.009 | 47.3 | nan (nan-nan) | nan | nan |
| 275 | -1.476 | 0.141 | 0.048 ± 0.010 | 68.6 | nan (nan-nan) | nan | nan |
| 300 | -1.605 | 0.122 | 0.039 ± 0.009 | 111.7 | nan (nan-nan) | nan | nan |

Predicted crossing with the single-copy baseline: 70%: 205 us, 90%: 133 us.
Measured crossing (trained decoder): 70%: between 50 and 75 us, 90%: between 25 and 50 us.

nan = target not reached within the copies available per task (128).
