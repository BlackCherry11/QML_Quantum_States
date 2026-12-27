# ibm_kingston, 13 Dec vs 26 Dec 2026

n = 48 block of the scaling run, all 48 pairs:

| | 13 Dec | 26 Dec |
|---|---|---|
| pair infidelity, measured | 0.0598 [0.0592, 0.0604] | 0.0619 [0.0614, 0.0624] |
| pair infidelity, model | 0.0305 [0.0305, 0.0305] | 0.0302 [0.0302, 0.0302] |
| ratio | 1.9623 [1.9430, 1.9807] | 2.0536 [2.0351, 2.0702] |
| per-qubit rate, measured | -0.1347 [-0.1360, -0.1334] | -0.1396 [-0.1408, -0.1383] |
| per-qubit rate, model | -0.0673 [-0.0673, -0.0673] | -0.0665 [-0.0665, -0.0665] |
| extra error per pair, mean | 0.0293 [0.0288, 0.0299] | 0.0318 [0.0312, 0.0323] |
| extra error per pair, median | 0.0226 [0.0218, 0.0246] | 0.0298 [0.0284, 0.0315] |
| extra flips, u only | 0.0077 [0.0074, 0.0082] | 0.0072 [0.0069, 0.0077] |
| extra flips, w only | 0.0064 [0.0060, 0.0067] | 0.0078 [0.0075, 0.0082] |
| extra flips, both | 0.0079 [0.0075, 0.0083] | 0.0088 [0.0084, 0.0091] |
| isotropic share of the extra | 1.0734 [1.0123, 1.1331] | 1.1055 [1.0503, 1.1564] |
| correlation with reported readout error | -0.1826 [-0.2044, -0.1621] | 0.0078 [-0.0193, 0.0316] |
| correlation with reported CZ error | -0.0663 [-0.0839, -0.0506] | 0.1512 [0.1278, 0.1737] |

27 couplers appear on both days. Mean excess 0.0321 (13 Dec) and 0.0318 (26 Dec); correlation of the per-pair excess between days 0.88 [0.86, 0.89].
Rank correlation (Spearman): 0.72.

Choosing 13 of these 27 couplers, rate measured on 26 Dec: -0.0912 [-0.0933, -0.0888] when chosen by the 13 Dec contrasts, -0.1119 [-0.1141, -0.1098] when chosen by the 26 Dec calibration, -0.1354 [-0.1371, -0.1336] for all. Difference 0.0207 [0.0182, 0.0231] (couplers fixed, tasks resampled).

Heralded pairs that are also in the scaling run: 8 of 8.

| pair | extra infidelity, measured | explained by initialisation, 2 (p_A + p_B) |
|---|---|---|
| 68-67 | 0.0182 | +0.0005 |
| 45-44 | 0.0438 | -0.0052 |
| 20-21 | 0.0104 | +0.0034 |
| 55-59 | 0.0130 | +0.0104 |
| 148-149 | 0.0074 | +0.0005 |
| 117-105 | 0.0293 | -0.0019 |
| 19-15 | 0.0088 | +0.0090 |
| 79-93 | 0.0347 | +0.0016 |

Mean over these pairs: measured 0.0207 [0.0196, 0.0216], explained by initialisation 0.0023 [-0.0001, 0.0048].

Readout above the reported values, all 96 qubits read together (48 pairs): costs 0.0087 per pair on average (median 0.0047) of the measured excess 0.0318 (median 0.0298); correlation across pairs 0.72. Largest:

| pair | extra infidelity, measured | explained by readout |
|---|---|---|
| 81-80 | 0.1175 | 0.0970 |
| 137-147 | 0.1244 | 0.0845 |
| 65-77 | 0.0335 | 0.0490 |
| 14-13 | 0.0147 | 0.0400 |
| 133-132 | 0.0748 | 0.0233 |
